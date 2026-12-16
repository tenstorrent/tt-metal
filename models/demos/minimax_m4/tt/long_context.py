# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 1M-context sizing for prefill (reports/1m/prefill_plan.md): the user-facing context limit, the cache
length that holds it, the prefix-resume rule and the per-chip DRAM fit that sets the prefill slot count.

Limit (t4 2026-12-14, both sides): prompt + output <= M4_MAX_CONTEXT = 1,048,576 tokens (decode's layout maximum,
PERF_GAPS D12). The cache is the limit rounded UP to a whole number of chunks AND of DRAM-bank stripes: paging needs
every slot of both caches (latent: max_seq / SP rows per chip; pooled keys: max_seq / (pool * SP)) to start on bank 0,
i.e. rows per chip a multiple of 8 banks x 32 tokens (common/prefill/runners/kv_bank_alignment.py). At C 5120, SP8,
pool 4 the quantum is lcm(5120, 8192) = 40,960 and the cache is 1,064,960 (208 chunks; P1 on silicon refused
1,049,600). The rows past the limit are never written because every chunk end is checked against the limit.

Resume: a chunk may start on any multiple of START_ALIGN = 128 (the block-cyclic SP layout places a rotated chunk
via update_padded_kv_cache's local_cache_offset; the tokens arrive rotated by their start, d-gen's
ring_sdpa_reshuffle / chunk_layout.rotate_chunk_tokens). A prefix hit of `cached` tokens resumes at
floor(cached / 128) * 128 and recomputes at most 127 tokens, rewriting the same KV rows.

    python -m models.demos.minimax_m4.tt.long_context --chunk 5120      # PREFILL_MAX_SEQ_LEN + fit table
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass

MAX_CONTEXT = 1 << 20  # 1,048,576: prompt + output, prefill and decode (t4 2026-12-14)
GB = 1e9
# Prefill slots at the full 1M depth: measured on silicon (P1 2026-12-14, worst-case 6-layer rank L62-67, c03u08): 36 slots
# leave 3.53 GB free per chip (2.84 GB contiguous) after compile and a full 1,048,576-token request. t4 agreed: N_pf = 36.
# The ChipBudget model below is the pessimistic pre-silicon bound (17).
PREFILL_SLOTS_1M = 36


def max_context() -> int:
    """M4_MAX_CONTEXT (default 1,048,576). Never above the model's 1M position range."""
    v = int(os.getenv("M4_MAX_CONTEXT", str(MAX_CONTEXT)))
    if not 0 < v <= MAX_CONTEXT:
        raise ValueError(f"M4_MAX_CONTEXT={v} outside (0, {MAX_CONTEXT}]")
    return v


DRAM_BANKS, BANK_TOKENS, POOL_RATIO = (
    8,
    32,
    4,
)  # Blackhole DRAM banks; kv_bank_alignment's tokens per bank; cfg.pool_ratio


def cache_quantum(chunk_size: int, sp: int = 8, pool: int = POOL_RATIO) -> int:
    """Cache lengths must be whole chunks and give bank-aligned rows per chip for the latent AND pooled-key caches."""
    return math.lcm(chunk_size, sp * pool * DRAM_BANKS * BANK_TOKENS)


def cache_len(chunk_size: int, context: int | None = None, sp: int = 8) -> int:
    """Smallest valid cache (cache_quantum) that holds `context` tokens: the PREFILL_MAX_SEQ_LEN to launch with."""
    context = max_context() if context is None else context
    q = cache_quantum(chunk_size, sp)
    return -(-context // q) * q


def check_chunk_end(actual_end: int, context: int | None = None) -> None:
    """Refuse a chunk that would put the request past the context limit (nothing larger than the limit is served)."""
    context = max_context() if context is None else context
    if actual_end > context:
        raise ValueError(f"chunk ends at {actual_end}: past the {context}-token context limit (prompt + output)")


START_ALIGN = 128  # pooled index keys: a chunk's key rows start at start / 4, which must be tile-aligned (32 rows)


def check_start(start: int) -> None:
    """Refuse a chunk start the caches cannot hold: any multiple of START_ALIGN is fine (block-cyclic rotation)."""
    if start < 0 or start % START_ALIGN:
        raise ValueError(f"chunk start {start} is not a multiple of {START_ALIGN} (pooled index keys are tile rows)")


def populated_slabs(start: int, chunk_size: int) -> int:
    """Slabs of the slot touched up to the end of a chunk at `start` (a rotated chunk spans two slabs)."""
    return -(-(start + chunk_size) // chunk_size)


def resume_start(cached_tokens: int, chunk_size: int | None = None) -> int:
    """Where to resume a request whose first `cached_tokens` are already in the slot: the START_ALIGN boundary at or
    below it (recompute the partial tail; the rows rewritten are identical). `chunk_size` is accepted for the old
    signature and ignored: chunks no longer need to start on a chunk boundary."""
    if cached_tokens < 0:
        raise ValueError(f"cached_tokens {cached_tokens} < 0")
    return cached_tokens // START_ALIGN * START_ALIGN


# ---------------------------------------------------------------------------------------------- DRAM fit (estimate)
LATENT_B = 256  # fp8_e4m3 [V192 | rope64] row
KEY_B = 128 * 1.0625 / 4  # bfp8 pooled index key, 4:1 pooling
KV_B_PER_TOKEN_LAYER = LATENT_B + KEY_B  # 290 B


@dataclass(frozen=True)
class ChipBudget:
    """Per-chip DRAM of the heaviest prefill rank (6 MoE layers, [8,1] SP8). GB = 1e9 B. Estimates from
    reports/1m/prefill_plan.md section 2, the pessimistic end of each range; P1 on silicon replaces them."""

    dram: float = 31.9
    weights: float = 23.0  # 6 x (routed bf4 EP8 + replicated attention/indexer/shared): 21-23
    activations: float = 2.0  # C 5120 (640 tokens/chip): residual planes, Q, MoE dispatch
    headroom: float = 2.0  # fragmentation + allocator slack kept free


def kv_bytes_per_slot(layers: int, seq_len: int, sp: int = 8) -> float:
    """One slot's latent + pooled-key cache on one chip: layers x seq_len/sp rows."""
    return layers * seq_len / sp * KV_B_PER_TOKEN_LAYER


def transient_bytes(seq_len: int, chunk_size: int = 5120, sp: int = 8, block: int = 16, pool: int = 4) -> float:
    """Per-chip transients of one chunk at a full-length prefix: gathered latent + keys (persistent), reordered keys
    (bf16), head-max scores [cl, G] and block scores [cl, nb] (bf16)."""
    cl, g, nb = chunk_size // sp, seq_len // pool, seq_len // block
    return seq_len * LATENT_B + g * 128 * 1.0625 + g * 128 * 2 + cl * g * 2 + cl * nb * 2


def max_slots(
    seq_len: int, layers: int = 6, chunk_size: int = 5120, sp: int = 8, budget: ChipBudget = ChipBudget()
) -> int:
    """Prefill slots of `seq_len` that fit the heaviest rank with the budget's headroom left free."""
    free = (budget.dram - budget.weights - budget.activations - budget.headroom) * GB
    free -= transient_bytes(seq_len, chunk_size, sp)
    return max(0, int(free // kv_bytes_per_slot(layers, seq_len, sp)))


def fit_table(chunk_size: int = 5120, layers: int = 6, budget: ChipBudget = ChipBudget()) -> list[tuple]:
    seq = cache_len(chunk_size)
    rows = []
    for n in (16, 17, 24, 47):
        kv = n * kv_bytes_per_slot(layers, seq) / GB
        total = budget.weights + budget.activations + transient_bytes(seq, chunk_size) / GB + kv
        rows.append((n, kv, total, total + budget.headroom <= budget.dram))
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chunk", type=int, default=5120)
    ap.add_argument("--layers", type=int, default=6, help="layers on the heaviest rank")
    a = ap.parse_args(argv)
    seq = cache_len(a.chunk)
    print(f"PREFILL_MAX_SEQ_LEN={seq}  (context limit {max_context()}, {seq // a.chunk} chunks of {a.chunk})")
    print(f"PREFILL_NUM_USERS={PREFILL_SLOTS_1M}  (measured, P1 2026-12-14)")
    print(
        f"KV per 1M slot per chip: {kv_bytes_per_slot(a.layers, seq) / GB:.3f} GB; transients {transient_bytes(seq, a.chunk) / GB:.2f} GB"
    )
    print(
        f"max prefill slots at full depth (heaviest rank, headroom {ChipBudget().headroom} GB): {max_slots(seq, a.layers, a.chunk)}"
    )
    for n, kv, total, ok in fit_table(a.chunk, a.layers):
        print(
            f"  {n:3d} slots: KV {kv:5.2f} GB/chip, total {total:5.2f} of {ChipBudget().dram} GB  {'fits' if ok else 'DOES NOT FIT'}"
        )


if __name__ == "__main__":
    main()
