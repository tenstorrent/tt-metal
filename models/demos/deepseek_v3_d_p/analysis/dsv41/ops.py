# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Blackhole per-chip prefill work for the contracts in graph.md and reuse.md.

One read/write per external DRAM tensor under the stated placement. No capacity
slack, launch time, redundant reads, core reservations or link overhead. Times
are continuous resource floors for these assumptions. Untimed counts and gaps
must travel with them. No calibrated latency or kernel eligibility implied. DJ refers to 554541d6bae
and main capability sources to c2ef87409a1. See reuse.md for source roots.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Sequence


def _check(*values: int, minimum: int = 1) -> None:
    if any(type(v) is not int or v < minimum for v in values):
        raise ValueError(f"expected integers >= {minimum}, got {values}")


@dataclass(frozen=True)
class Bounds:
    fpu_ns: float
    dram_ns: float
    fabric_ns: float

    @property
    def ideal_ns(self) -> float:
        """Perfect overlap of modeled resources within this call."""
        return max(self.fpu_ns, self.dram_ns, self.fabric_ns)


@dataclass(frozen=True)
class Work:
    """One call. fabric_bytes crosses one directed cut, e.g. receiver ingress.

    Missing-only operations have no estimate. Work() represents a true no-op.
    untimed contains named primitive counts excluded from the FPU term.
    """

    flops: int = 0
    read_bytes: int = 0
    write_bytes: int = 0
    fabric_bytes: int = 0
    fidelity: int = 1
    missing: tuple[str, ...] = ()
    untimed: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _check(self.flops, self.read_bytes, self.write_bytes, self.fabric_bytes, minimum=0)
        _check(self.fidelity)
        if self.fidelity > 4:
            raise ValueError("fidelity is LoFi (1) or HiFi2/3/4")
        for _, count in self.untimed:
            _check(count, minimum=0)

    def bounds(self, cores: int = 120, ghz: float = 1.35, links: int = 2) -> Bounds | None:
        """Use links in the SAME direction across the charged cut.

        DJ tt/moe_block_v2_adapter.py documents 12x10 available workers (110
        matmul scheduling cap is a separate scenario). RA.1_roofline.py uses
        1.35 GHz from WD.4. tech_reports/CCLs/CCL_bandwidth.md:87,205 gives
        512 GB/s DRAM and 25 GB/s per direction per Galaxy link (B/ns).
        SDPA sdpa_perf_model.cpp:18 and ttnn/api/ttnn/operation.hpp:133
        give 4096 LoFi FLOP/cycle/worker divided by fidelity passes.
        """
        _check(cores, links)
        if type(ghz) not in (float, int) or not isfinite(ghz) or ghz <= 0:
            raise ValueError("expected positive finite GHz")
        if (self.missing or self.untimed) and not any(
            (self.flops, self.read_bytes, self.write_bytes, self.fabric_bytes)
        ):
            return None
        return Bounds(
            self.flops * self.fidelity / (4096 * cores * ghz),
            (self.read_bytes + self.write_bytes) / 512,
            self.fabric_bytes / (25 * links),
        )


def _tiles(m: int, n: int, dtype: str = "bf16") -> int:
    # 32x32 tiles. Block floats include 64 shared exponent bytes per tile.
    sizes = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
    if not isinstance(dtype, str) or dtype not in sizes:
        raise ValueError(f"unsupported tile format {dtype}")
    return ((m + 31) // 32) * ((n + 31) // 32) * sizes[dtype]


def dense(
    m: int,
    k: int,
    n: int,
    *,
    groups: int = 1,
    x: str = "bfp8",
    weight: str = "bfp8",
    out: str = "bf16",
    fidelity: int = 2,
) -> Work:
    """Independent groups of [m,k] @ [k,n], each with its own input and weights."""
    _check(m, k, n, groups)
    return Work(
        2 * groups * m * k * n,
        groups * (_tiles(m, k, x) + _tiles(k, n, weight)),
        groups * _tiles(m, n, out),
        fidelity=fidelity,
    )


H = 5120
I = 2304
ROW = 2 * H


def mhc(rows: int, *, residual: bool = False) -> Work:
    """Fused mix/collapse + RMS, optionally after updating four BF16 streams.

    FP32 TILE weights (DJ tt/mhc.py), scale (tt/norm.py), incoming
    pre and outgoing mixes (tt/host_alloc.py). Incoming pre shares the
    previous mix tile. For a residual-only boundary charge streams and
    branch separately instead of calling this with residual=True.
    """
    _check(rows)
    if type(residual) is not bool:
        raise ValueError("expected residual flag")
    stream = _tiles(rows, 4 * H)
    branch = _tiles(rows, H)
    # Each FP32 tile occupies two BF16 tiles worth of bytes.
    weight = 2 * _tiles(4 * H, 24)
    scale = 2 * _tiles(1, H)
    mixes = 2 * _tiles(rows, 24)
    return Work(
        2 * rows * 4 * H * 24,
        stream + weight + scale + mixes + (branch if residual else 0),
        branch + mixes + (stream if residual else 0),
        fidelity=2,
        missing=("mix transforms, coefficient reuse, residual and RMS arithmetic",),
        untimed=(
            ("collapse mul", 4 * rows * H),
            ("collapse add", 3 * rows * H),
            ("RMS rsqrt", 2 * rows),
            ("sigmoid", 8 * rows),
            ("mix exp", 16 * rows),
        ),
    )


def cache(kv_rows: int, key_rows: int) -> Work:
    """Served writes only, fused producer. Pass replicated counts per chip."""
    _check(kv_rows, key_rows, minimum=0)
    return Work(
        write_bytes=1024 * kv_rows + 192 * key_rows,
        missing=("conversion and address generation",) if kv_rows or key_rows else (),
    )


def unpack_keys(rows: int) -> Work:
    """Decode 192 B served records to tiled BFP8 keys."""
    _check(rows, minimum=0)
    return Work(
        read_bytes=192 * rows,
        write_bytes=_tiles(rows, 128, "bfp8"),
        missing=("FP8 scaling and BFP8 packing",) if rows else (),
    )


def history(local_rows: int, peers: int) -> Work:
    """Equal shards, pack BF16 directly into gathered 320 B BFP4 records.

    Includes this rank in peers. Charge receive demand, one DRAM write of
    the full table. Staged local packing needs extra intermediate traffic.
    """
    _check(local_rows, minimum=0)
    _check(peers)
    return Work(
        read_bytes=1024 * local_rows,
        write_bytes=320 * local_rows * peers,
        fabric_bytes=320 * local_rows * (peers - 1),
        missing=("packing, forwarding and gather synchronization",) if local_rows else (),
    )


def sdpa(rows: int, start: int, *, sparse: bool, heads: int = 64, unique_rows: int | None = None) -> Work:
    """Contiguous queries at absolute start. BF16 Q, output and tiled window.

    Shared K=V. Default maximal cross-query reuse of history. unique_rows
    supplies the distinct selected union. Re-reading every pick would cost
    320 B per selected pair instead. Include row-major uint32 index lists.
    """
    _check(rows, heads)
    _check(start, minimum=0)
    if type(sparse) is not bool or heads > 64:
        raise ValueError("expected sparse flag and at most 64 heads")
    positions = range(start + 1, start + rows + 1)
    window = sum(min(p, 128) for p in positions)
    picks = sum(min(p // 2, 512) for p in positions) if sparse else 0
    visible = (start + rows) // 2 if sparse else 0
    least = min(visible, 512)
    if unique_rows is None:
        unique_rows = least
    _check(unique_rows, minimum=0)
    if not least <= unique_rows <= min(visible, picks):
        raise ValueError("impossible selected union")
    pairs = heads * (window + picks)
    q = rows * heads * 1024  # BF16 row-major
    indices = 4 * rows * (640 if sparse else 128)
    return Work(
        2048 * pairs,
        q + _tiles(rows + min(start, 127), 512) + 2 * heads + indices + 320 * unique_rows,
        q,
        fidelity=2,
        missing=("softmax, index construction and conversions",),
        untimed=(("softmax exp including sink", pairs + rows * heads), ("selected KV pairs", picks)),
    )


def selection(
    rows: int, start: int, *, ring: int = 8, keys: int | None = None, two_level: bool | None = None
) -> dict[str, Work]:
    """LoFi score + top-k. keys covers the whole chunk, start is rank-local.

    Equal ring shards padded up to whole tiles. Count local reads and remote
    ingress assuming streaming. Materialize rectangular BF16 logits up to
    keys, independent of causal FLOPs. DJ tt/indexer.py BSEL_MIN_AUTO
    single-request threshold. Override for packed or non-default runs.
    """
    _check(rows, ring)
    _check(start, minimum=0)
    visible = (start + rows) // 2
    if keys is None:
        keys = visible
    _check(keys)
    if keys < visible:
        raise ValueError("key extent truncates visible history")
    if two_level is None:
        two_level = keys >= 262144
    if type(two_level) is not bool or (two_level and keys < 16384):
        raise ValueError("two-level needs at least 512 blocks of 32 keys")
    pairs = sum(p // 2 for p in range(start + 1, start + rows + 1))
    shard = _tiles((keys + ring - 1) // ring, 128, "bfp8")
    logits = _tiles(rows, keys)
    maxima = rows * ((keys + 31) // 32) * 2 if two_level else 0
    candidates = rows * 16384 * 2 if two_level else logits
    return {
        "ring_indexer_score": Work(
            8192 * pairs,
            shard + rows * _tiles(32, 128, "bfp4") + _tiles(rows, 32),
            logits + maxima,
            shard * (ring - 1),
            missing=("ring scratch, block maxima and head reduction time",),
            untimed=(("relu", 32 * pairs), ("weighted mul", 32 * pairs), ("head add", 31 * pairs)),
        ),
        "topk_large_indices": Work(
            read_bytes=maxima + candidates, write_bytes=rows * 512 * 4, missing=("comparisons, sorting and masking",)
        ),
    }


def moe(
    rows: int, loads: Sequence[int], *, tp: int = 4, remote_out: int, remote_in: int, dispatch_in: int | None = None
) -> dict[str, Work]:
    """One whole-row rank. loads counts assignments per local expert.

    remote_out/in count assignments from/to this rank at dispatch. dispatch_in
    counts distinct received tokens, default one per remote assignment.
    Report ingress for multicast dispatch, max of ingress/egress for unicast
    combine. Use equal directional widths. Topology and relays belong to the
    caller. See DJ ttnn/ttnn/bringup/ds41/moe_block/{sparse_dispatch_2d,
    routed_experts_combine}/README.md for in-place dispatch, L1 returns and
    32-byte trailers. No extra combine DRAM round trip.

    Head starts after FFN_FEED or the equivalent all-to-all. Assume RA.1
    LoFi, shared TP intermediate split, router split over H, head all-gather
    and reduce-scatter, fused owner tail. No expert TP. Weights read once
    per active expert, without scheduled assignment padding.
    """
    _check(rows, tp)
    _check(remote_out, remote_in, *loads, minimum=0)
    if tp not in (1, 2, 4, 8) or not 1 <= len(loads) <= 384:
        raise ValueError("unsupported TP or empty/oversized expert set")
    assigned = sum(loads)
    local = rows * 6 - remote_out
    if local < 0 or assigned != local + remote_in:
        raise ValueError("assignment imbalance")
    if dispatch_in is None:
        dispatch_in = remote_in
    _check(dispatch_in, minimum=0)
    # Distinct experts per token. Lower bound on the number of local tokens
    # touching a local expert, allowing for a skewed busiest expert.
    fanout = min(6, len(loads))
    local_tokens = max((local + fanout - 1) // fanout, max(loads) - dispatch_in)
    if (
        not dispatch_in <= remote_in <= dispatch_in * fanout
        or local_tokens > rows
        or sum(max(0, n - dispatch_in) for n in loads) > local
        or sum(max(0, n - rows) for n in loads) > remote_in
    ):
        raise ValueError("infeasible token multiplicity")
    width = H // tp
    group_rows = rows * tp
    active = sum(n > 0 for n in loads)
    shared = 3 * _tiles(H, I // tp, "bfp8")
    routed = 3 * active * _tiles(H, I, "bfp4")
    x = _tiles(group_rows, width)
    y = rows * ROW
    return {
        "moe_head": Work(
            2 * rows * H * (3 * I + 384),
            x + shared + _tiles(width, 384),
            x + y,
            2 * y * (tp - 1),
            missing=("router selection, planning, reductions, route metadata",),
            untimed=(("SiLU", rows * I),),
        ),
        "sparse_dispatch_2d": Work(
            read_bytes=((remote_out + 5) // 6) * ROW,
            write_bytes=dispatch_in * ROW,
            fabric_bytes=dispatch_in * ROW,
            missing=("multicast forwarding, route words, exact sending token set",),
        ),
        "routed_experts_combine": Work(
            6 * assigned * H * I,
            routed + (dispatch_in + local_tokens) * ROW,
            y,
            max(remote_in, remote_out) * (ROW + 32),
            missing=("snap, clamp, gating and exact local token set",),
            untimed=(("SiLU", assigned * I), ("combine mul", 6 * rows * H), ("combine add", 5 * rows * H)),
        ),
        "moe_tail": Work(
            read_bytes=x + y,
            write_bytes=_tiles(rows, H),
            fabric_bytes=y * (tp - 1) // tp,
            untimed=(("shared add", rows * H),),
        ),
    }
