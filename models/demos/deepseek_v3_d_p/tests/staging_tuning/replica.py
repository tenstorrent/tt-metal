# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Python replica of sparse_sdpa's KV staging plan (scaled FP8 KV), for checking device runs and sweeping offline.

It mirrors, for one chip's call:
- the host's plan (``select_plan`` in sparse_sdpa_program_factory.cpp): split-K and the cores that get work, the K
  FIFO depth traded against the staging capacity, the staging CB pages, the staged block size (``kv_stage::block_shift``);
- the per-core work split (``create_descriptor``) and the token each sampler core samples (``kv_stage::sample_row``);
- the kernels: ``sample_picks``, ``BlockPlan::plan`` (8-bit saturating counts, blocks per count, the copy/miss cost with
  integer arithmetic, the staged list in first-sampled order) and the forced override (``TT_SPARSE_SDPA_STAGE=<N>``);
- the gathers: which of each core's picks read staged rows (``KvStage::staged_row``).

The plan's knobs are read from sparse_sdpa_tuning.hpp of this checkout, so a constant changed there is followed here.
Only the configuration the case runner uses is covered: interleaved kv (no block-cyclic remap), no attention sink.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
KERNELS_DIR = REPO_ROOT / "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels"

INDEX_SENTINEL = 0xFFFFFFFF
FORCE_AUTO = 0xFFFFFFFF  # kv_stage::FORCE_AUTO

# kv_stage constants (sparse_sdpa_common.hpp).
MAX_BLOCKS = 1024
NOT_STAGED = 0xFF
MAX_STAGED_BLOCKS = NOT_STAGED - 1
PAST_BLOCKS = 0xFFFF
BLOCK_ID_BYTES = 2
COUNTS = 256  # BlockPlan::COUNTS: 8-bit sample counts 0..255

# Op constants (sparse_sdpa_common.hpp, sparse_sdpa_program_factory.cpp).
TILE = 32
SCALE_BLOCK_WIDTH = 128
CB_PAGE_ALIGNMENT = 16
CB_DOUBLE_BUFFER_DEPTH = 2
STAGE_L1_HEADROOM_BYTES = 16 * 1024
STAGE_PAGE_STEP = 32
STAGE_MIN_ROWS = 16 * 1024
LONG_CACHE_FACTOR = 8
GATHER_MESSAGE_BYTES = 5 * 4  # gather_request::Message
CONTROL_MESSAGE_WORDS = 4

# Tile sizes (bytes) of the CB formats the op uses.
TILE_BF16 = 2048
TILE_BFP8 = 1024 + 64
TILE_UINT16 = 2048
TILE_FP32 = 4096


@dataclass(frozen=True)
class Knobs:
    """sparse_sdpa_tuning.hpp constants the plan uses."""

    SAMPLER_STRIDE: int
    SAMPLES: int
    BLOCK_SHIFT: int
    COPY_COST_PER_1K_CORE: int
    MISS_COST: int
    KNEE_PCT: int
    MAX_RUN_ROWS: int


@lru_cache(maxsize=None)
def read_knobs(path: Path = KERNELS_DIR / "sparse_sdpa_tuning.hpp") -> Knobs:
    """The knobs of this checkout's sparse_sdpa_tuning.hpp."""
    text = Path(path).read_text()
    values = {m[1]: int(m[2]) for m in re.finditer(r"constexpr uint32_t (\w+) = (\d+);", text)}
    return Knobs(**{name: values[name] for name in Knobs.__dataclass_fields__})


@dataclass(frozen=True)
class Hardware:
    """Device constants the plan depends on (Blackhole defaults; the device run reports what it used)."""

    l1_alignment: int = 16
    dram_alignment: int = 64
    dram_banks: int = 8


def _div_up(a: int, b: int) -> int:
    return -(-a // b)


def _round_up(a: int, b: int) -> int:
    return _div_up(a, b) * b


# ---- kv_stage geometry (sparse_sdpa_common.hpp) ----


def block_shift(kv_rows: int, knobs: Knobs) -> int:
    """kv_stage::block_shift: BLOCK_SHIFT, grown until the cache's blocks, the partial one and the sentinel entry fit
    the 1024-entry table."""
    s = knobs.BLOCK_SHIFT
    while (kv_rows >> s) + 2 > MAX_BLOCKS:
        s += 1
    return s


def run_rows(num_banks: int, knobs: Knobs) -> int:
    """kv_stage::run_rows for an interleaved (not block-cyclic) cache."""
    return knobs.MAX_RUN_ROWS


def stage_supported(num_banks: int, knobs: Knobs) -> bool:
    group = num_banks * run_rows(num_banks, knobs)
    return group > 0 and (1 << knobs.BLOCK_SHIFT) % group == 0


def sample_slot_bytes(hw: Hardware, knobs: Knobs) -> int:
    return _round_up(4 + knobs.SAMPLES * BLOCK_ID_BYTES, hw.l1_alignment)


def sampling_cores(num_cores: int, knobs: Knobs) -> int:
    return _div_up(num_cores, knobs.SAMPLER_STRIDE)


def meta_bytes(num_cores: int, hw: Hardware, knobs: Knobs) -> int:
    list_offset = (sampling_cores(num_cores, knobs) + 1) * sample_slot_bytes(hw, knobs)
    return _round_up(list_offset + MAX_STAGED_BLOCKS * BLOCK_ID_BYTES, hw.dram_alignment)


def core_rows(pages: int, slot_bytes: int, num_cores: int, run: int, hw: Hardware, knobs: Knobs) -> int:
    if pages == 0 or slot_bytes == 0 or run == 0:
        return 0
    meta_pages = _div_up(meta_bytes(num_cores, hw, knobs), slot_bytes)
    return (pages - meta_pages) // run * run if pages > meta_pages else 0


def cap_blocks(pages: int, slot_bytes: int, num_cores: int, run: int, shift: int, hw: Hardware, knobs: Knobs) -> int:
    """kv_stage::cap_blocks: whole blocks the staging CBs of all cores hold."""
    b = (core_rows(pages, slot_bytes, num_cores, run, hw, knobs) * num_cores) >> shift
    return min(b, MAX_STAGED_BLOCKS)


# ---- the host plan (sparse_sdpa_program_factory.cpp) ----


@dataclass(frozen=True)
class OpShape:
    """One chip's sparse_sdpa call: scaled FP8 KV, BF16 q, no attention sink, interleaved kv."""

    H: int  # heads
    S: int  # query rows on the chip
    topk: int
    k_chunk: int
    num_cores: int
    kv_rows: int  # kv's T
    k_dim: int = 576
    v_dim: int = 512

    @property
    def n_chunks(self) -> int:
        return self.topk // self.k_chunk

    @property
    def Sqt(self) -> int:
        return self.H // TILE

    def packed_page_bytes(self, hw: Hardware) -> int:
        """kv's aligned page: FP8 latent, FP32 scale per 128 columns, BF16 RoPE (packed_kv_payload_bytes)."""
        payload = self.v_dim + (self.v_dim // SCALE_BLOCK_WIDTH) * 4 + (self.k_dim - self.v_dim) * 2
        return _round_up(payload, hw.dram_alignment)


def cb_footprint(shape: OpShape, split_k: bool, k_slabs: int, stage_pages: int, hw: Hardware) -> int:
    """L1 bytes of make_cbs (scaled FP8 KV, fused dequant, BF16 q), each CB rounded to the DRAM alignment."""
    Sqt, Skt = shape.Sqt, shape.k_chunk // TILE
    DHt, vDHt = shape.k_dim // TILE, shape.v_dim // TILE
    page = shape.packed_page_bytes(hw)
    sizes = [
        shape.k_dim * 2 * TILE,  # cb_q_rm
        TILE_BF16 * Sqt * DHt,  # cb_q_in
        page * TILE * k_slabs,  # cb_k_rm (+ the cb_k_rope_rm alias)
        TILE_BFP8 * Skt * vDHt,  # cb_k_in
        TILE_BF16,  # cb_neginf
        TILE_BF16,  # cb_mask_part
        TILE_BF16,  # cb_scale
        TILE_BF16 * Sqt * Skt,  # cb_qk_im
        *[TILE_BF16 * Sqt] * 4,  # cb_max_a/b, cb_sum_a/b
        *[TILE_BF16 * Sqt * vDHt] * 2,  # cb_out_a/b
        TILE_BF16 * Sqt,  # cb_corr
        TILE_BF16 * vDHt,  # cb_out_rm
        shape.topk * 4,  # cb_idx
        _round_up(CONTROL_MESSAGE_WORDS * 4, CB_PAGE_ALIGNMENT) * CB_DOUBLE_BUFFER_DEPTH,  # cb_ctrl
        TILE_BF16,  # cb_col_identity
        TILE_BF16,  # cb_recip_scratch
        _round_up(GATHER_MESSAGE_BYTES, CB_PAGE_ALIGNMENT) * CB_DOUBLE_BUFFER_DEPTH,  # cb_kreq
        CB_PAGE_ALIGNMENT * CB_DOUBLE_BUFFER_DEPTH,  # cb_kack
        TILE_UINT16 * (shape.v_dim // SCALE_BLOCK_WIDTH) * k_slabs,  # cb_k_scale_bcast (FP16 for fused dequant)
        TILE_BF16 * Skt * (DHt - vDHt),  # cb_k_rope_tile
    ]
    if split_k:
        sizes += [TILE_BF16 * Sqt * vDHt, TILE_BF16 * Sqt, TILE_BF16 * Sqt]  # cb_recv_out/max/sum
        sizes += [_round_up(CONTROL_MESSAGE_WORDS * 4, CB_PAGE_ALIGNMENT)]  # cb_merge_ctrl
        sizes += [CB_PAGE_ALIGNMENT, CB_PAGE_ALIGNMENT]  # cb_head_ready, cb_head_ack
    if stage_pages > 0:
        sizes.append(page * stage_pages)
    return sum(_round_up(s, hw.dram_alignment) for s in sizes)


@dataclass(frozen=True)
class HostPlan:
    split_k: bool
    num_used: int
    k_slabs: int
    stage_pages: int
    block_shift: int  # 0 when nothing is staged
    cap: int  # stage_cap_blocks (0 when nothing is staged)


def select_plan(
    shape: OpShape, free_l1: int, hw: Hardware = Hardware(), knobs: Knobs | None = None, stage_off: bool = False
) -> HostPlan:
    """SparseSDPAProgramFactory::select_plan for scaled FP8 KV without sink. stage_off: TT_SPARSE_SDPA_STAGE=off."""
    knobs = knobs or read_knobs()
    S, n_chunks, num_cores = shape.S, shape.n_chunks, shape.num_cores
    split_k_ok = shape.Sqt <= 4 and n_chunks > 1
    split_k, num_used = split_k_ok and S > num_cores and S % num_cores != 0, num_cores
    if split_k_ok and S < num_cores:
        units = S * n_chunks

        def valid(m: int) -> bool:
            for i in range(m):
                b0, b1 = units * i // m, units * (i + 1) // m
                if b1 == b0 or (b0 % n_chunks != 0 and b1 < (b0 // n_chunks + 1) * n_chunks):
                    return False
            return True

        for m in range(min(num_cores, 2 * S), S, -1):
            if valid(m):
                split_k, num_used = True, m
                break
    min_slabs = CB_DOUBLE_BUFFER_DEPTH
    if split_k and cb_footprint(shape, True, min_slabs, 0, hw) > free_l1:
        split_k, num_used = False, num_cores
    slot_bytes = shape.packed_page_bytes(hw)
    run = run_rows(hw.dram_banks, knobs)
    shift = block_shift(shape.kv_rows, knobs)
    can_stage = not stage_off and stage_supported(hw.dram_banks, knobs)

    def blocks_for(pages: int) -> int:
        return cap_blocks(pages, slot_bytes, num_cores, run, shift, hw, knobs)

    def stage_pages_for(used: int) -> int:
        reserved = used + STAGE_L1_HEADROOM_BYTES + hw.dram_alignment
        pages = (free_l1 - reserved) // slot_bytes if free_l1 > reserved else 0
        pages = pages // STAGE_PAGE_STEP * STAGE_PAGE_STEP
        return pages if can_stage and blocks_for(pages) > 0 else 0

    want = min(max(STAGE_MIN_ROWS >> shift, 1), shape.kv_rows >> shift) if can_stage else 0
    chunk_slabs = shape.k_chunk // TILE
    depths, slabs = [], chunk_slabs
    while slabs > min_slabs:
        if chunk_slabs % slabs == 0:
            depths.append(slabs)
        slabs //= 2
    depths.append(min_slabs)
    k_slabs, stage_pages = min_slabs, 0
    have_plan, settled, plan_blocks = False, False, 0
    for slabs in depths:
        used = cb_footprint(shape, split_k, slabs, 0, hw)
        if used > free_l1 and slabs != min_slabs:
            continue
        pages = stage_pages_for(used)
        blocks = blocks_for(pages)
        if settled:
            if (
                plan_blocks > 0
                and blocks >= 2 * plan_blocks
                and shape.kv_rows > LONG_CACHE_FACTOR * (plan_blocks << shift)
            ):
                k_slabs, stage_pages = slabs, pages
            break
        if not have_plan or blocks >= want:
            k_slabs, stage_pages, plan_blocks, have_plan = slabs, pages, blocks, True
        settled = blocks >= want
    staged = stage_pages > 0
    return HostPlan(
        split_k=split_k,
        num_used=num_used,
        k_slabs=k_slabs,
        stage_pages=stage_pages,
        block_shift=shift if staged else 0,
        cap=blocks_for(stage_pages) if staged else 0,
    )


@dataclass(frozen=True)
class CoreWork:
    """One core's runtime args (split_rt_arg): HEAD (token tok_start - 1, chunks [head_c0, n)), FULL tokens, TAIL
    (token tok_start + tok_count, chunks [0, tail_c1))."""

    tok_start: int
    tok_count: int
    head_c0: int
    tail_c1: int

    @property
    def first_tok(self) -> int:
        return self.tok_start - (1 if self.head_c0 else 0)

    @property
    def end_tok(self) -> int:
        return self.tok_start + self.tok_count + (1 if self.tail_c1 else 0)

    def segments(self, n_chunks: int) -> list[tuple[int, int, int]]:
        """(token, first chunk, end chunk) in the reader's order."""
        segs = [(self.tok_start - 1, self.head_c0, n_chunks)] if self.head_c0 else []
        segs += [(self.tok_start + f, 0, n_chunks) for f in range(self.tok_count)]
        if self.tail_c1:
            segs.append((self.tok_start + self.tok_count, 0, self.tail_c1))
        return segs


def core_work(shape: OpShape, plan: HostPlan) -> list[CoreWork]:
    """create_descriptor's per-core work split."""
    S, n_chunks, num_cores = shape.S, shape.n_chunks, shape.num_cores
    base, extra, total_units = S // num_cores, S % num_cores, S * n_chunks
    out = []
    for i in range(num_cores):
        tok_start, tok_count = i * base + min(i, extra), base + (1 if i < extra else 0)
        head_c0 = tail_c1 = 0
        if plan.split_k and i >= plan.num_used:
            tok_start = tok_count = 0
        elif plan.split_k:
            b0, b1 = total_units * i // plan.num_used, total_units * (i + 1) // plan.num_used
            t0, c0, t1, c1 = b0 // n_chunks, b0 % n_chunks, b1 // n_chunks, b1 % n_chunks
            head_c0 = c0
            tok_start = t0 + 1 if c0 else t0
            tok_count = t1 - tok_start
            tail_c1 = c1
        out.append(CoreWork(tok_start, tok_count, head_c0, tail_c1))
    return out


# ---- the kernels (sparse_sdpa_gather.hpp, sparse_sdpa_reader.cpp) ----


def valid_keys(row: np.ndarray) -> int:
    """count_valid_keys: index of the first sentinel (a contiguous tail), at least 1."""
    lo, hi = 0, len(row)
    while lo < hi:
        mid = (lo + hi) >> 1
        if int(row[mid]) == INDEX_SENTINEL:
            hi = mid
        else:
            lo = mid + 1
    return lo if lo else 1


def sample_step(topk: int, knobs: Knobs) -> int:
    """kv_stage::sample_step: the stride between a sampler's picks."""
    return max(topk // knobs.SAMPLES, 1)


def sample_offset(core: int, topk: int, knobs: Knobs) -> int:
    """kv_stage::sample_offset: sampler k = core / SAMPLER_STRIDE starts k * OFFSET_MUL steps' worth into its row,
    OFFSET_MUL = step * 5 / 8 | 1 (odd, so coprime with a power-of-two step: the offsets then reach every position
    of it)."""
    step = sample_step(topk, knobs)
    return (core // knobs.SAMPLER_STRIDE) * ((step * 5 // 8) | 1) % step


def sample_picks(row: np.ndarray, shift: int, knobs: Knobs, offset: int = 0) -> list[int]:
    """sample_picks: blocks of up to SAMPLES evenly spaced picks of one token from position `offset`, clamped to
    PAST_BLOCKS, stopping at the first sentinel."""
    topk = len(row)
    step = sample_step(topk, knobs)
    blocks = []
    for k in range(offset, topk, step):
        if len(blocks) >= knobs.SAMPLES:
            break
        v = int(row[k])
        if v == INDEX_SENTINEL:
            break
        blocks.append(min(v >> shift, PAST_BLOCKS))
    return blocks


def sample_row(core: int, first_tok: int, rows: int, knobs: Knobs) -> int:
    """kv_stage::sample_row: row (core / SAMPLER_STRIDE) mod SAMPLER_STRIDE from the sampler's first token."""
    return min(first_tok + (core // knobs.SAMPLER_STRIDE) % knobs.SAMPLER_STRIDE, rows - 1)


def copy_cost_per_1k(num_cores: int, knobs: Knobs) -> int:
    """kv_stage::copy_cost_per_1k: the plan's copy cost per 1K rows on num_cores cores."""
    return knobs.COPY_COST_PER_1K_CORE // num_cores


def sampler_slots(indices: np.ndarray, work: list[CoreWork], shift: int, knobs: Knobs) -> list[list[int]]:
    """Each sampler core's slot (every SAMPLER_STRIDE-th core, in core order): its sampled token's blocks (none for a
    core without tokens)."""
    slots = []
    for core in range(0, len(work), knobs.SAMPLER_STRIDE):
        w = work[core]
        row = sample_row(core, w.first_tok, len(indices), knobs)
        off = sample_offset(core, indices.shape[1], knobs)
        slots.append(sample_picks(indices[row], shift, knobs, off) if w.first_tok < w.end_tok else [])
    return slots


@dataclass
class PlanTrace:
    """BlockPlan::plan's result and the state it decided from (for diagnostics)."""

    staged: list[int]
    total: int = 0  # all samples, past-cache ones included
    counts: dict[int, int] = field(default_factory=dict)  # block -> saturated count (sink: MAX_BLOCKS)
    best_level: int = 0
    costs: list[tuple[int, int, int]] = field(default_factory=list)  # (level, taken, cost) of the auto search


def block_plan(
    slots: list[list[int]],
    nblocks: int,
    cap: int,
    shift: int,
    num_cores: int,
    knobs: Knobs | None = None,
    force: int = FORCE_AUTO,
) -> PlanTrace:
    """BlockPlan::plan (with the forced override) of an op on num_cores cores: the staged block list."""
    knobs = knobs or read_knobs()
    copy_cost = copy_cost_per_1k(num_cores, knobs)
    if nblocks == 0:
        return PlanTrace(staged=[])
    counts: dict[int, int] = {}
    seen: list[int] = []
    total = 0
    for slot in slots:
        total += len(slot)
        for b in slot:
            i = b if b < nblocks else MAX_BLOCKS
            v = counts.get(i, 0)
            if v == 0:
                seen.append(i)
            counts[i] = v + (v != 255)

    level = [0] * COUNTS  # blocks per sample count; the searches start at the top count
    top = 0
    for i in seen:
        if i != MAX_BLOCKS:
            level[counts[i]] += 1
            top = max(top, counts[i])

    def list_blocks(cut: int, blocks: int) -> list[int]:
        out: list[int] = []
        for above in (True, False):  # above the cut level, then the cut level
            for b in seen:
                if len(out) >= blocks:
                    break
                if b != MAX_BLOCKS and (counts[b] > cut if above else counts[b] == cut):
                    out.append(b)
        return out

    trace = PlanTrace(staged=[], total=total, counts=counts)
    if force != FORCE_AUTO:
        want = min(force, cap, nblocks)
        taken, best_level = 0, COUNTS
        for v in range(top, 0, -1):
            if taken >= want:
                break
            if level[v] == 0:
                continue
            taken += level[v]
            best_level = v
        staged = list_blocks(best_level, min(taken, want))
        for b in range(nblocks):
            if len(staged) >= want:
                break
            if counts.get(b, 0) == 0:
                staged.append(b)
        trace.staged, trace.best_level = staged, best_level
        return trace
    u32 = 0xFFFFFFFF
    knee = knobs.KNEE_PCT * total
    best_cost, best_level, best_blocks = knobs.MISS_COST * knee, COUNTS, 0
    taken = covered = 0
    for v in range(top, 0, -1):
        if taken >= cap:
            break
        take = min(level[v], cap - taken)
        if take == 0:
            continue
        taken += take
        covered += take * v
        cov = covered * 100
        miss = knee - cov if cov < knee else 0
        cost = (copy_cost * (taken << shift) // 1024) * total + knobs.MISS_COST * miss
        assert cost <= u32, "the kernel's cost is a uint32"
        trace.costs.append((v, taken, cost))
        if cost < best_cost:
            best_cost, best_level, best_blocks = cost, v, taken
    trace.staged, trace.best_level = list_blocks(best_level, best_blocks), best_level
    return trace


def core_hits(
    indices: np.ndarray, work: list[CoreWork], shape: OpShape, staged: list[int], shift: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per core: (picks gathered, picks read from staged rows), as the reader and writer gather them together."""
    table = np.full(MAX_BLOCKS, False)
    table[np.asarray(staged, dtype=np.int64)] = True
    rows = indices.astype(np.uint64)
    staged_pick = (
        table[((rows >> np.uint64(shift)) & np.uint64(MAX_BLOCKS - 1)).astype(np.int64)]
        if staged
        else (np.zeros(rows.shape, dtype=bool))
    )
    nv = np.array([valid_keys(r) for r in indices])
    picks = np.zeros(len(work), dtype=np.int64)
    hits = np.zeros(len(work), dtype=np.int64)
    for c, w in enumerate(work):
        for tok, c_lo, c_hi in w.segments(shape.n_chunks):
            n_active = _div_up(int(nv[tok]), shape.k_chunk)
            seg_hi = min(c_hi, n_active)
            if seg_hi <= c_lo:
                continue
            lo, hi = c_lo * shape.k_chunk, min(int(nv[tok]), seg_hi * shape.k_chunk)
            picks[c] += hi - lo
            hits[c] += int(staged_pick[tok, lo:hi].sum())
    return picks, hits


@dataclass
class CallReplica:
    """The replica's prediction for one call and one staging mode."""

    plan: HostPlan
    mode: str
    staged: list[int]
    picks: np.ndarray  # per core
    hits: np.ndarray  # per core
    nblocks: int = 0  # whole blocks of the cache (0 when nothing is staged)
    trace: PlanTrace | None = None

    @property
    def n(self) -> int:
        return len(self.staged)


def replicate_call(
    indices: np.ndarray, shape: OpShape, free_l1: int, mode: str, hw: Hardware = Hardware(), knobs: Knobs | None = None
) -> CallReplica:
    """One call under mode 'off', 'auto' or a forced block count ('<N>')."""
    knobs = knobs or read_knobs()
    assert indices.shape == (shape.S, shape.topk), f"indices {indices.shape} for S={shape.S}, topk={shape.topk}"
    plan = select_plan(shape, free_l1, hw, knobs, stage_off=mode == "off")
    work = core_work(shape, plan)
    trace = None
    staged: list[int] = []
    shift, nblocks = plan.block_shift, 0
    if plan.stage_pages > 0:
        nblocks = shape.kv_rows >> shift
        slots = sampler_slots(indices, work, shift, knobs)
        force = FORCE_AUTO if mode == "auto" else int(mode)
        trace = block_plan(slots, nblocks, plan.cap, shift, shape.num_cores, knobs, force)
        staged = trace.staged
    picks, hits = core_hits(indices, work, shape, staged, shift)
    return CallReplica(plan=plan, mode=mode, staged=staged, picks=picks, hits=hits, nblocks=nblocks, trace=trace)
