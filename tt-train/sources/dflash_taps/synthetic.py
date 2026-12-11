"""Synthetic tap data for transport tests: a deterministic pattern per (seq, tap, row) that the receiver can check
byte for byte, and token ids per sequence. Pure numpy."""

from __future__ import annotations

import numpy as np

from .transport import SeqMeta, TapsConfig


def fill_tap(buf: np.ndarray, seq_id: int, tap_idx: int) -> None:
    """``buf`` ``[C, H]`` uint16: element (r, c) = hash(seq, tap, r) + c, mod 2**16. Cheap and position-sensitive: a
    misplaced row, block, tap or sequence shows up as a mismatch."""
    c, h = buf.shape
    key = (seq_id * 1_000_003 + tap_idx * 7919) & 0xFFFFFFFF
    row = (np.arange(c, dtype=np.uint32) * 2_654_435_761 + key) & 0xFFFF
    np.add(row[:, None].astype(np.uint16), np.arange(h, dtype=np.uint16)[None, :], out=buf)


def fill_tap_finite(buf: np.ndarray, seq_id: int, tap_idx: int) -> None:
    """``fill_tap``, then each element made a finite bf16 of magnitude in [0.25, 0.5) with the pattern's sign and low
    mantissa bits: trainable data, deterministic per (seq, tap)."""
    fill_tap(buf, seq_id, tap_idx)
    np.bitwise_and(buf, 0x807F, out=buf)
    np.bitwise_or(buf, 0x3E80, out=buf)


def tokens(seq_id: int, cfg: TapsConfig) -> np.ndarray:
    return ((np.arange(cfg.context, dtype=np.int64) * 31 + seq_id * 977) % 163840).astype(np.int32)


def meta(seq_id: int, cfg: TapsConfig) -> SeqMeta:
    """Every 3rd sequence is short (padding rows), to exercise valid_rows."""
    valid = cfg.context - (seq_id % 3) * 100
    return SeqMeta(dataset_index=10_000 + seq_id, valid_rows=valid, slot_id=seq_id % 4)


def check_micro_batch(mb, cfg: TapsConfig) -> None:
    """Raise if any byte of ``mb`` differs from what the synthetic senders send."""
    want = np.empty((cfg.context, cfg.hidden), np.uint16)
    for i, n in enumerate(mb.seq_ids):
        m = meta(int(n), cfg)
        assert mb.valid_rows[i] == m.valid_rows and mb.dataset_index[i] == m.dataset_index, (n, mb.valid_rows[i])
        tok = tokens(int(n), cfg)
        assert np.array_equal(mb.tokens[i, : m.valid_rows], tok[: m.valid_rows]), f"seq {n}: tokens differ"
        assert not mb.tokens[i, m.valid_rows :].any(), f"seq {n}: padding tokens not zero"
        for t in range(cfg.num_taps):
            fill_tap(want, int(n), t)
            if not np.array_equal(mb.taps[i, t], want):
                bad = np.argwhere(mb.taps[i, t] != want)[0]
                raise AssertionError(f"seq {n} tap {t}: first mismatch at row {bad[0]} col {bad[1]}")
