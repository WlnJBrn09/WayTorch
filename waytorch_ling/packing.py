"""Sequence packing utilities for zero-padding, exact-gradient SFT on Ling 3.0 Tiny."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass
class PackedBatch:
    """A packed microbatch containing multiple sequences concatenated without padding.

    Every tensor has batch dimension 1 (shape `[1, T]`) except `cu_seqlens` (`[N + 1]`).
    Sequence boundaries are strictly isolated:
      - `position_ids` resets to `0..L_i-1` for every sequence.
      - `cu_seqlens` marks exact `[start, end)` boundaries for KDA, ShortConv1d, and MLA FA3/FA2.
      - `labels` has `-100` at the final token of each sequence? Wait: in causal LM shift
        (`logits[:-1]` predicts `labels[1:]`), setting `labels[start_of_seq_i] = -100`
        ensures that the last token of sequence `i-1` NEVER predicts the first token of
        sequence `i`!
    """

    input_ids: object  # torch.LongTensor [1, T] or list[int]
    labels: object  # torch.LongTensor [1, T] or list[int]
    position_ids: object  # torch.LongTensor [1, T] or list[int]
    cu_seqlens: object  # torch.IntTensor [num_seqs + 1] or list[int]
    max_seqlen: int
    num_valid_tokens: int
    valid_label_indices: object = None  # Precomputed torch.LongTensor of shifted indices where labels[1:] != -100


def pack_sequences_lists(
    sequences: Sequence[Tuple[Sequence[int], Sequence[int]]],
    ignore_index: int = -100,
) -> Tuple[List[int], List[int], List[int], List[int], int, int]:
    """Pure-Python sequence packer producing exact boundary-isolated packed arrays.

    In standard HuggingFace causal LM loss (`shift_logits = logits[:, :-1]`,
    `shift_labels = labels[:, 1:]`):
      - Position `end_i - 1` (the last token of sequence `i`) would predict
        `labels[end_i]` (the first token of sequence `i + 1`) unless `labels[end_i]`
        is set to `ignore_index` (-100).
      - Setting `labels[start_i] = ignore_index` for every sequence `i > 0`
        (and note `labels[0]` is never predicted anyway after the shift) guarantees
        100% exact causal LM loss equivalence to running each sequence separately!
    """
    input_ids: List[int] = []
    labels: List[int] = []
    position_ids: List[int] = []
    cu_seqlens: List[int] = [0]
    max_seqlen = 0

    for seq_idx, (ids, lbls) in enumerate(sequences):
        seq_len = len(ids)
        if seq_len == 0:
            continue
        if len(lbls) != seq_len:
            raise ValueError(f"Mismatched input_ids ({seq_len}) and labels ({len(lbls)}) lengths.")

        input_ids.extend(ids)
        seq_labels = list(lbls)
        if seq_idx > 0:
            # Prevent the last token of sequence (seq_idx - 1) from predicting token 0 of seq_idx.
            seq_labels[0] = ignore_index
        labels.extend(seq_labels)
        position_ids.extend(range(seq_len))
        cu_seqlens.append(len(input_ids))
        if seq_len > max_seqlen:
            max_seqlen = seq_len

    # Count valid shifted labels (labels[1:] != ignore_index)
    num_valid_tokens = sum(1 for lbl in labels[1:] if lbl != ignore_index)
    return input_ids, labels, position_ids, cu_seqlens, max_seqlen, num_valid_tokens


def pack_sequences(
    sequences: Sequence[Tuple[Sequence[int], Sequence[int]]],
    device: object = None,
    ignore_index: int = -100,
) -> PackedBatch:
    """Pack variable-length `(input_ids, labels)` pairs into a single GPU-ready PackedBatch."""
    import torch

    ids, lbls, pos, cu, max_sl, n_valid = pack_sequences_lists(sequences, ignore_index=ignore_index)
    valid_idx_list = [i for i, lbl in enumerate(lbls[1:]) if lbl != ignore_index]
    return PackedBatch(
        input_ids=torch.tensor([ids], dtype=torch.long, device=device),
        labels=torch.tensor([lbls], dtype=torch.long, device=device),
        position_ids=torch.tensor([pos], dtype=torch.long, device=device),
        cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=device),
        max_seqlen=max_sl,
        num_valid_tokens=n_valid,
        valid_label_indices=torch.tensor(valid_idx_list, dtype=torch.long, device=device),
    )


def greedy_pack_into_bins(
    lengths: Sequence[int],
    max_tokens_per_batch: int,
) -> List[List[int]]:
    """First-Fit-Decreasing bin packing of sequence indices into fixed-token microbatches.

    Maximizes Hopper H100 compute utilization by keeping every microbatch near
    `max_tokens_per_batch` (e.g. 16384 or 24576 tokens) with zero padding.
    """
    indexed = sorted(enumerate(lengths), key=lambda x: x[1], reverse=True)
    bins: List[List[int]] = []
    bin_totals: List[int] = []

    for idx, length in indexed:
        if length > max_tokens_per_batch:
            bins.append([idx])
            bin_totals.append(length)
            continue
        placed = False
        for b_idx, total in enumerate(bin_totals):
            if total + length <= max_tokens_per_batch:
                bins[b_idx].append(idx)
                bin_totals[b_idx] = total + length
                placed = True
                break
        if not placed:
            bins.append([idx])
            bin_totals.append(length)
    return bins
