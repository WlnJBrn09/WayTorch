"""Opt-in GPU hang locator for training runs where py-spy / ptrace is unavailable.

WayTorch launches every kernel asynchronously, so when one CUDA kernel never finishes the
host thread only blocks at the next synchronization point (for example a Triton autotune
benchmark), which can be dozens of modules later. The last Triton cache write then points at
an innocent kernel.

When enabled, this module synchronizes the GPU at labelled checkpoints in the forward AND
backward pass of every WayTorch layer, MoE stage and attention call. A watchdog thread
reports the first checkpoint whose synchronization takes longer than the timeout, together
with the last checkpoint that completed, and prints the Python stack of every thread
(read in-process, so it works where py-spy cannot attach). The hung kernel was launched between those two checkpoints.

Enable it without code changes:

    WAYTORCH_DEBUG_SYNC=1 WAYTORCH_DEBUG_SYNC_TIMEOUT=120 python train.py

or from Python:

    from waytorch_ling.debug import enable_sync_debug
    enable_sync_debug(timeout_s=120, verbose=True)

Synchronizing after every stage is slow; use it only to localize a stall. When disabled,
every hook below is a single boolean check.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from typing import Optional, TextIO

import torch

_TRUTHY = {"1", "true", "yes", "on"}

_lock = threading.Lock()
_enabled = False
_timeout_s = 300.0
_verbose = False
_stream: TextIO = sys.stderr

# Watchdog state (guarded by `_lock`)
_pending_label: Optional[str] = None
_pending_since = 0.0
_pending_reported_at = 0.0
_last_done_label: Optional[str] = None
_watchdog: Optional[threading.Thread] = None
# Wakes a sleeping watchdog when settings change, so re-enabling with a shorter timeout applies immediately.
_wake = threading.Event()

# Indirection so tests can exercise the watchdog without a GPU.
_device_available = torch.cuda.is_available
_synchronize = torch.cuda.synchronize


def _write(msg: str) -> None:
    try:
        _stream.write(msg + "\n")
        _stream.flush()
    except Exception:  # pragma: no cover - never let diagnostics crash training
        pass


def _format_all_stacks() -> str:
    """Python stacks of every thread (works without ptrace, unlike py-spy)."""
    names = {t.ident: t.name for t in threading.enumerate()}
    parts = []
    for ident, frame in sys._current_frames().items():
        if ident == threading.get_ident():
            continue  # the watchdog itself
        parts.append(f"--- thread {names.get(ident, '?')} ({ident}) ---\n")
        parts.extend(traceback.format_stack(frame))
    return "".join(parts)


def _watchdog_loop() -> None:
    global _pending_reported_at
    while True:
        _wake.clear()
        with _lock:
            enabled = _enabled
            timeout = _timeout_s
            label = _pending_label
            since = _pending_since
            reported_at = _pending_reported_at
            last_done = _last_done_label
        if not enabled:
            return
        now = time.monotonic()
        report = False
        if label is not None and now - since >= timeout and now - reported_at >= timeout:
            with _lock:
                # Re-check under the lock: the sync may have finished meanwhile.
                if _pending_label == label and _pending_since == since:
                    _pending_reported_at = now
                    report = True
        if report:
            if reported_at == 0.0:
                _write(
                    f"[waytorch-debug] GPU STALL: GPU work queued before checkpoint '{label}' has not "
                    f"finished after {now - since:.1f}s.\n"
                    f"[waytorch-debug] Last checkpoint that completed: '{last_done or '<none>'}'.\n"
                    "[waytorch-debug] The kernel that never finishes was launched between these two "
                    "checkpoints. Python stacks of all threads follow.\n"
                    + _format_all_stacks()
                )
            else:
                _write(f"[waytorch-debug] still stalled after {now - since:.1f}s at checkpoint '{label}'.")
        _wake.wait(max(0.05, min(5.0, timeout / 4.0)))


def enable_sync_debug(
    timeout_s: float = 300.0,
    verbose: bool = False,
    stream: Optional[TextIO] = None,
) -> None:
    """Synchronize at every WayTorch checkpoint and report checkpoints that exceed `timeout_s`.

    Args:
        timeout_s: seconds a single checkpoint may wait for the GPU before it is reported.
        verbose: also print every checkpoint with its synchronization time.
        stream: where to write reports (defaults to `sys.stderr`).
    """
    global _enabled, _timeout_s, _verbose, _stream, _watchdog
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    with _lock:
        _timeout_s = float(timeout_s)
        _verbose = bool(verbose)
        _stream = stream if stream is not None else sys.stderr
        _enabled = True
        need_thread = _watchdog is None or not _watchdog.is_alive()
    _wake.set()
    if need_thread:
        _watchdog = threading.Thread(target=_watchdog_loop, name="waytorch-sync-watchdog", daemon=True)
        _watchdog.start()


def disable_sync_debug() -> None:
    """Turn checkpoints back into no-ops and stop the watchdog thread."""
    global _enabled, _pending_label
    with _lock:
        _enabled = False
        _pending_label = None
    _wake.set()


def sync_debug_enabled() -> bool:
    return _enabled


def last_completed_checkpoint() -> Optional[str]:
    """Label of the most recent checkpoint whose GPU synchronization finished."""
    return _last_done_label


def debug_checkpoint(label: str) -> None:
    """Block until all queued GPU work finishes, under the watchdog. No-op unless enabled."""
    global _pending_label, _pending_since, _pending_reported_at, _last_done_label
    if not _enabled or not _device_available():
        return
    start = time.monotonic()
    with _lock:
        _pending_label = label
        _pending_since = start
        _pending_reported_at = 0.0
    _synchronize()
    elapsed = time.monotonic() - start
    with _lock:
        reported = _pending_reported_at != 0.0
        _pending_label = None
        _last_done_label = label
        verbose = _verbose
    if reported:
        _write(f"[waytorch-debug] checkpoint '{label}' finished after {elapsed:.1f}s (slow, not hung).")
    elif verbose:
        _write(f"[waytorch-debug] {elapsed * 1e3:9.2f} ms  {label}")


class _SyncMarkFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t: torch.Tensor, label: str) -> torch.Tensor:
        ctx.label = label
        debug_checkpoint(f"forward: {label}")
        # Clone (debug mode only) so downstream in-place kernels never modify a custom-Function view.
        return t.clone()

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        debug_checkpoint(f"backward: {ctx.label}")
        return grad, None


def debug_mark(t: Optional[torch.Tensor], label: str) -> Optional[torch.Tensor]:
    """Checkpoint in forward now and in backward once `t`'s gradient is ready.

    Returns `t` unchanged when disabled. In backward, the checkpoint runs after every backward
    kernel of the ops that consumed `t`, and before any backward kernel of the ops that produced it.
    """
    if not _enabled or t is None or not isinstance(t, torch.Tensor):
        return t
    if t.requires_grad and torch.is_grad_enabled():
        return _SyncMarkFn.apply(t, label)
    debug_checkpoint(f"forward: {label}")
    return t


def _enable_from_env() -> None:
    if os.environ.get("WAYTORCH_DEBUG_SYNC", "").strip().lower() not in _TRUTHY:
        return
    try:
        timeout = float(os.environ.get("WAYTORCH_DEBUG_SYNC_TIMEOUT", "300"))
    except ValueError:
        timeout = 300.0
    verbose = os.environ.get("WAYTORCH_DEBUG_SYNC_VERBOSE", "").strip().lower() in _TRUTHY
    enable_sync_debug(timeout_s=timeout, verbose=verbose)
    _write(f"[waytorch-debug] GPU sync checkpoints enabled (timeout {timeout:.0f}s).")


_enable_from_env()
