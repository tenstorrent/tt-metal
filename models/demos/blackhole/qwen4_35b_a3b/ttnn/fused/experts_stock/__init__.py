# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""B2-EXPERTS: Qwen4-35B-A3B routed experts on ONE chip with stock ``ttnn.experimental.moe_compute`` (local-output path).

One chip of the EP4 layout: ``geo.local_experts`` of ``geo.global_experts`` experts resident (BFP4 by default), the 32
decode tokens replicated, ``cluster_axis=0`` on a 1x1 mesh (extent 1: no combine kernels, no fabric), output = the
weighted full-hidden partial [1,1,32,H] (the sub-block all-reduce is NOT part of this package).  Pattern copied from
main ``qwen38_flash_next/ttnn/moe.py`` (``_moe_compute``, local combine + ``deepseek_moe_fast_reduce_nc_fused``) and
the 1x1 explicit-axis case of ``tests/ttnn/nightly/unit_tests/operations/experimental/test_moe_compute_single_card.py``.

Geometry comes from ``Qwen4Config`` (``moe_layout``/``chip_slice``), the reference is the PKG-SKELETON oracle
``tt/moe.py`` (``Moe._routed`` restricted to this chip's experts and intermediate slice), routing scores use
``reference.router_topk``.

Measured on chip 1 (trace replay, median; EP4, 64 experts, A = 41 active, BFP4, commit bd9506dc403; report in
$PROGRAM/b2/b2-experts/RESULT.md): P0 (main's block) op 196.8 us / block 323.2 us; P1 best (``tail="lean"``,
``route="pinned"``, ``sharded_out=True``, ``ohsd=8``, ``fp32_dest_acc_en=True``) op 190.3 us / block 217.2 us, i.e. 83.8 % /
73.4 % of the 455 GB/s bound (74.5 % / 65.3 % of the 511.5 GB/s custom peak).  Op time = ~29 us + 3.97 us x A.  Only BFP4
weights work (the ring program's weight CB is hard-coded Bfp4_b: bfp8 gives garbage without an error), the combine buffer
must be zero-filled every call (the fast reduce does not mask unowned k slots), and ``fp32_dest_acc_en=True`` removes the
+4.5 % output gain of the default bf16 accumulation for ~0 us.

P3 (chip 0, A = 44.8 busiest chip, trace median, block + the shared-expert add): production recipe (HiFi4 + fp32 acc, fill, stock
reduce) 250.4 us; LoFi + gain trim 1/0.991 + fused tail ``ttnn/fused/experts_tail`` (``block_fused``: no fill, ownership mask from idx,
shared add folded) 221.7 us.  LoFi's output gain is 0.9910 (srcB mantissa-LSB truncation, 3 matmul inputs), HiFi4 1.0000: the trim
recovers 1.000 at LoFi cost.  ``fill=False`` / ``score_trim`` / ``mask_scores`` emulate what a router tail could emit for the stock
reduce (R0: block 228.0 us at A=45 vs 246.2).
"""

from __future__ import annotations

import functools
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.reference import router_topk
from models.demos.blackhole.qwen4_35b_a3b.tt.moe import Moe, MoeRouting, MoeWeights
from ttnn.experimental.moe_compute_utils import (
    auto_output_width_shard_dim,
    get_weight_core_shard_maps,
    get_weight_mem_configs,
    prepare_w0_w1_tensor_for_moe_compute,
    prepare_w2_tensor_for_moe_compute,
)
from ttnn.operations.ccl import MoEActivationFunction

TOKENS = 32  # decode batch B (a product choice, not a config field)
SNAPSHOT_CONFIG = os.environ.get(
    "QWEN4_CONFIG",
    str(
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920/config.json"
    ),
)


@functools.cache
def load_config() -> Qwen4Config:
    return Qwen4Config.from_json(SNAPSHOT_CONFIG)


@dataclass(frozen=True)
class Geo:
    """One chip's expert block: experts [local_lo, local_lo + local_experts) of ``global_experts``, each holding the
    intermediate columns [inter_lo, inter_lo + inter) of ``full_inter``."""

    cfg: Qwen4Config = field(repr=False)
    local_experts: int
    local_lo: int
    inter: int
    inter_lo: int
    tokens: int = TOKENS

    @classmethod
    def from_config(cls, cfg: Qwen4Config, ep: int, chip: int, chips: int = 4, tokens: int = TOKENS) -> "Geo":
        (e_lo, e_hi), (i_lo, i_hi) = cfg.moe_layout(chips, ep).chip_slice(chip)
        return cls(cfg, e_hi - e_lo, e_lo, i_hi - i_lo, i_lo, tokens)

    @property
    def hidden(self) -> int:
        return self.cfg.hidden_size

    @property
    def top_k(self) -> int:
        return self.cfg.top_k

    @property
    def global_experts(self) -> int:
        return self.cfg.num_experts

    @property
    def full_inter(self) -> int:
        return self.cfg.expert_intermediate_size

    @property
    def expert_range(self) -> tuple[int, int]:
        return self.local_lo, self.local_lo + self.local_experts

    @property
    def inter_range(self) -> tuple[int, int]:
        return self.inter_lo, self.inter_lo + self.inter

    @property
    def expert_bytes_bfp4(self) -> int:
        return 3 * self.hidden * self.inter // 1024 * 576  # w0, w1, w2 tiles x 576 B

    @property
    def expected_rows(self) -> int:  # routed (token, local expert) pairs per call under uniform routing
        return self.tokens * self.top_k * self.local_experts // self.global_experts

    @property
    def expected_active(self) -> float:  # E[#local experts with >= 1 token] = E (1 - (1 - K/G)^T)
        return self.local_experts * (1 - (1 - self.top_k / self.global_experts) ** self.tokens)


def ep4(chip: int = 1) -> Geo:
    """Whole experts, 64 per chip (chip 1 owns experts 64..127)."""
    return Geo.from_config(load_config(), ep=4, chip=chip)


def ep2tp2(chip: int = 0) -> Geo:
    """EP2 x TP2: the TP2 half (intermediate 256 = 8 tiles) of each of the 128 experts of one EP group."""
    return Geo.from_config(load_config(), ep=2, chip=chip)


# ------------------------------------------------------------------ routing (host)


def _scores_from_logits(logits: torch.Tensor, k: int, norm: bool = True):
    """softmax over all experts, top-k, renormalise: the oracle's ``router_topk`` (norm_topk_prob=True)."""
    scores, idx = router_topk(logits, k, norm)
    return idx.to(torch.int32), scores.to(torch.bfloat16)


def route_random(gen: torch.Generator, geo: Geo, hot_bias: dict[int, float] | None = None, spread: float = 0.0):
    """Router-like draw: random logits (+ optional per-expert bias; ``spread`` adds a persistent popularity skew)."""
    logits = torch.randn(geo.tokens, geo.global_experts, generator=gen)
    if spread:
        logits = logits + spread * torch.randn(1, geo.global_experts, generator=gen)
    for e, b in (hot_bias or {}).items():
        logits[:, e] += b
    return _scores_from_logits(logits, geo.top_k, geo.cfg.norm_topk_prob)


def route_all_on(geo: Geo, gen: torch.Generator, experts_used: int | None = None):
    """Edge case: every token selects the same top_k local experts."""
    n = experts_used or geo.top_k
    idx = (geo.local_lo + torch.arange(n, dtype=torch.int32)).repeat(geo.tokens, 1)
    return idx, _scores_from_logits(torch.randn(geo.tokens, n, generator=gen), n)[1]


def route_active(gen: torch.Generator, geo: Geo, active: int):
    """Exactly ``active`` distinct local experts are routed, ``geo.expected_rows`` local (token, expert) pairs in total
    (each active expert >= 1 row), the remaining slots of each token on distinct non-local experts."""
    rows = min(max(geo.expected_rows, active), active * geo.tokens)  # an expert holds at most `tokens` rows
    assert 1 <= active <= geo.local_experts and active <= rows <= geo.tokens * geo.top_k
    locals_ = geo.local_lo + torch.randperm(geo.local_experts, generator=gen)[:active]
    counts = torch.ones(active, dtype=torch.long)
    for _ in range(rows - active):  # spread the extra rows at random, an expert holds at most `tokens` rows
        while True:
            j = int(torch.randint(active, (1,), generator=gen))
            if counts[j] < geo.tokens:
                counts[j] += 1
                break
    per_token = [[] for _ in range(geo.tokens)]
    for e, c in zip(locals_.tolist(), counts.tolist()):  # place on the tokens with the fewest local picks (random ties)
        order = sorted(range(geo.tokens), key=lambda t: (len(per_token[t]), float(torch.rand(1, generator=gen))))
        for t in [t for t in order if len(per_token[t]) < geo.top_k][:c]:
            per_token[t].append(e)
    nonlocal_ = torch.tensor(
        [e for e in range(geo.global_experts) if not geo.local_lo <= e < geo.local_lo + geo.local_experts]
    )
    idx = torch.empty(geo.tokens, geo.top_k, dtype=torch.int32)
    for t in range(geo.tokens):
        fill = nonlocal_[torch.randperm(len(nonlocal_), generator=gen)[: geo.top_k - len(per_token[t])]].tolist()
        row = per_token[t] + fill
        idx[t] = torch.tensor(row)[torch.randperm(geo.top_k, generator=gen)]
    return idx, _scores_from_logits(torch.randn(geo.tokens, geo.top_k, generator=gen), geo.top_k)[1]


def active_local(idx: torch.Tensor, geo: Geo) -> int:
    local = idx[(idx >= geo.local_lo) & (idx < geo.local_lo + geo.local_experts)]
    return int(torch.unique(local).numel())


def routed_rows(idx: torch.Tensor, geo: Geo) -> int:
    return int(((idx >= geo.local_lo) & (idx < geo.local_lo + geo.local_experts)).sum())


# ------------------------------------------------------------------ reference (host)


def make_weights(geo: Geo, seed: int = 0):
    """Random expert weights of std 1/sqrt(fan_in) at the FULL intermediate width, torch layout [1, E, K, N] (what the
    moe_compute packers take); the chip's TP slice is ``slice_weights``."""
    g = torch.Generator().manual_seed(seed)
    e, h, n = geo.local_experts, geo.hidden, geo.full_inter
    w0 = (torch.randn(1, e, h, n, generator=g) * h**-0.5).to(torch.bfloat16)
    w1 = (torch.randn(1, e, h, n, generator=g) * h**-0.5).to(torch.bfloat16)
    w2 = (torch.randn(1, e, n, h, generator=g) * n**-0.5).to(torch.bfloat16)
    return w0, w1, w2


def slice_weights(geo: Geo, w0, w1, w2):
    a, b = geo.inter_range
    return w0[..., a:b].contiguous(), w1[..., a:b].contiguous(), w2[:, :, a:b, :].contiguous()


def quantize_like_device(w: torch.Tensor, dtype) -> torch.Tensor:
    """What the device holds: the host round trip through the tile format (isolates kernel error from format error)."""
    if dtype == ttnn.bfloat16:
        return w
    return ttnn.to_torch(ttnn.from_torch(w, dtype=dtype, layout=ttnn.TILE_LAYOUT)).to(torch.bfloat16)


class OracleSource:
    """Serves the HF-layout expert tensors the oracle reads (``gate_up_proj [E, 2I, H]`` = gate rows then up rows,
    ``down_proj [E, H, I]``) for the resident experts only, in fp32, from the [1, E, K, N] test weights."""

    def __init__(self, geo: Geo, w0, w1, w2):
        self.geo, self.w0, self.w1, self.w2 = geo, w0, w1, w2

    def tensor_slice(self, name: str, selection) -> torch.Tensor:
        e = selection[0].start - self.geo.local_lo
        assert 0 <= e < self.geo.local_experts, f"oracle asked for expert {selection[0].start} this chip does not hold"
        if name.endswith("gate_up_proj"):
            return torch.cat([self.w0[0, e].T, self.w1[0, e].T], dim=0).float()[None]
        if name.endswith("down_proj"):
            return self.w2[0, e].T.float()[None]
        raise KeyError(name)


def reference_partial(x, idx, scores, w0, w1, w2, geo: Geo) -> torch.Tensor:
    """The oracle's routed output over this chip's experts and intermediate slice, fp32: [tokens, hidden].  ``w*`` are
    the FULL-width weights (``make_weights`` / ``quantize_like_device`` of them)."""
    moe = Moe(MoeWeights(OracleSource(geo, w0, w1, w2), geo.cfg, "oracle"))
    routing = MoeRouting(None, scores.float(), idx.long())
    return moe._routed(x.float(), routing, experts=geo.expert_range, inter=geo.inter_range)


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


# ------------------------------------------------------------------ device block


def reduce_scores(idx: torch.Tensor, scores: torch.Tensor, geo: "Geo", trim: float = 1.0, mask: bool = False):
    """The scores the weighted reduce should read: x ``trim``, slots whose expert is not on this chip zeroed (``mask``).
    bf16, as the router tail would write them (a custom front kernel does both for free)."""
    s = scores.float() * trim
    if mask:
        s = s * ((idx >= geo.local_lo) & (idx < geo.local_lo + geo.local_experts))
    return s.to(torch.bfloat16)


class StockExperts:
    """Weights + persistent buffers + the traced block of one chip (1x1 mesh)."""

    fill, score_trim, mask_scores = True, 1.0, False  # class defaults: subclasses with their own __init__ (FileExperts)
    poison_scale = 0.0  # test hook, see ``enable_poison``
    _poison_n = 0

    def enable_poison(self, scale: float = 100.0):
        """No-fill stress: before every call ``poison()`` fills the whole combine buffer with a large FINITE constant (+scale,
        -scale/3 alternating), so any stale row that is not multiplied by an exact 0 score shows up as an error (natural
        staleness is much milder).  Same op as the production fill, so no extra L1."""
        self.poison_scale = scale

    def poison(self):
        if self.poison_scale:
            self._poison_n += 1
            v = self.poison_scale if self._poison_n % 2 else -self.poison_scale / 3
            ttnn.fill(self.out, float(v), output_tensor=self.out)
            ttnn.synchronize_device(self.mesh)

    def __init__(
        self,
        mesh,
        geo: Geo,
        wdtype=ttnn.bfloat4_b,
        seed: int = 0,
        weights=None,
        math_fidelity=ttnn.MathFidelity.LoFi,
        fp32_dest_acc_en: bool = False,
        tail: str = "legacy",
        route: str = "copy",
        sharded_out: bool = False,
        ohsd: int = 1,
        fill: bool = True,
        score_trim: float = 1.0,
        mask_scores: bool = False,
    ):
        """fill / score_trim / mask_scores (P3 R0, host emulation of what the router tail would emit): ``fill=False`` drops the
        7.4 us zero-fill and needs ``mask_scores=True`` (scores of slots whose expert is NOT on this chip are zeroed, so the
        reduce multiplies the stale FINITE rows by 0); ``score_trim`` scales the scores the reduce reads (1/0.991 undoes the
        LoFi gain bias).  Both only touch the reduce's DRAM scores, ``set_inputs`` applies them.
        tail: legacy = fill + 4-D to_layout (P0, as main); lean = fill + 2-D tilize of [k*T, H] + view (the fill stays:
        the fast reduce does NOT mask unowned k slots, a stale row of an earlier routing would be summed: PCC 0.4-0.8).  route: copy = DRAM routing -> L1 shards inside
        the block (P0); pinned = shards prepared outside (the router tail writes them in the layer).  sharded_out: the
        [k,T,H] combine buffer is a HEIGHT_SHARDED L1 tensor, one 32-row shard per core, tilized sharded."""
        assert tail in ("legacy", "lean") and route in ("copy", "pinned")
        if (
            wdtype != ttnn.bfloat4_b
        ):  # measured: the ring program's weight CB is Bfp4_b, bfp8 weights give PCC ~0 and NaN
            warnings.warn(
                f"moe_compute is BFP4-only: {wdtype} weights silently compute garbage (b2-experts NEG result)"
            )
        assert fill or mask_scores, "fill=False is only correct with mask_scores=True (stale rows x score 0)"
        self.fill, self.score_trim, self.mask_scores = fill, score_trim, mask_scores
        self.tail, self.route, self.sharded_out, self.ohsd = tail, route, sharded_out, ohsd
        self.mesh, self.geo, self.wdtype = mesh, geo, wdtype
        self.math_fidelity, self.fp32_dest_acc_en = math_fidelity, fp32_dest_acc_en
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self._rep = rep
        h, n, e = geo.hidden, geo.inter, geo.local_experts
        self.w0, self.w1, self.w2 = weights if weights is not None else make_weights(geo, seed)  # full width
        dev_w0, dev_w1, dev_w2 = slice_weights(geo, self.w0, self.w1, self.w2)
        w01_map, w2_map, dram_crs = get_weight_core_shard_maps(mesh, h, n)
        self.ring = len(w01_map)
        w01_cfg, w2_cfg, _, _ = get_weight_mem_configs(1, e, h, n, w01_map, w2_map, dram_crs, has_bias=False)
        p01 = prepare_w0_w1_tensor_for_moe_compute(dev_w0, dev_w1, 1, e, h, n, w01_map)
        self.tt_w01 = ttnn.from_torch(
            p01, dtype=wdtype, device=mesh, layout=ttnn.TILE_LAYOUT, memory_config=w01_cfg, mesh_mapper=rep
        )
        del p01
        p2 = prepare_w2_tensor_for_moe_compute(dev_w2, 1, e, n, h, w2_map, w01_map)
        self.tt_w2 = ttnn.from_torch(
            p2, dtype=wdtype, device=mesh, layout=ttnn.TILE_LAYOUT, memory_config=w2_cfg, mesh_mapper=rep
        )
        del p2
        # global expert -> owning device (linearised mesh coord 0 = this chip); anything else = "another chip"
        mapping = torch.ones(1, geo.global_experts, dtype=torch.int32)
        mapping[0, geo.local_lo : geo.local_lo + e] = 0
        self.mapping = ttnn.from_torch(
            mapping,
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        drain = ttnn.experimental.get_moe_tilize_drain_core(mesh, ohsd, auto_output_width_shard_dim(h), h)
        self.routing_l1 = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)}),
                [geo.tokens, geo.top_k],
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
        # persistent inputs (DRAM) and the local-combine output
        t, k = geo.tokens, geo.top_k
        self.x = self._up(torch.zeros(1, t, h), ttnn.bfloat16)
        self.idx = self._up(torch.zeros(1, 1, t, k, dtype=torch.int32), ttnn.uint16)
        self.scores = self._up(
            torch.zeros(t, 1, 1, k), ttnn.bfloat16
        )  # [t,1,1,k]: the fast reduce reads dim 0 as tokens
        self.out_mem = ttnn.DRAM_MEMORY_CONFIG
        self.tile_mem = ttnn.L1_MEMORY_CONFIG
        if sharded_out:
            shards = k * t // 32
            width = 8  # <= 8 shard cores per row: T=32 keeps (0..7, 0); T=64 (16 shards) = 8 x 2 (a 16-wide row does not exist on the 12-wide grid)
            rows, rem = divmod(shards, width)
            ranges = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(width - 1, rows - 1))] if rows else []
            if rem:
                ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, rows), ttnn.CoreCoord(rem - 1, rows)))
            grid = ttnn.CoreRangeSet(ranges)
            self.out_mem = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(grid, [32, h], ttnn.ShardOrientation.ROW_MAJOR),
            )
            self.tile_mem = self.out_mem  # one k slot = one [32, H] tile row = one shard
        self.out = ttnn.from_torch(
            torch.zeros(k, t, h),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=self.out_mem,
            mesh_mapper=rep,
        )
        self.last = None
        self._reduce_ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

    def _up(self, torch_tensor, dtype, device=True):
        return ttnn.from_torch(
            torch_tensor,
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh if device else None,
            memory_config=ttnn.DRAM_MEMORY_CONFIG if device else None,
            mesh_mapper=self._rep,
        )

    def set_inputs(self, x, idx, scores):
        """Refresh the persistent input tensors in place (trace-safe: same buffers, new bytes)."""
        g = self.geo
        sc = reduce_scores(idx, scores, g, self.score_trim, self.mask_scores)
        for dst, src, dt in (
            (self.x, x.reshape(1, g.tokens, g.hidden), ttnn.bfloat16),
            (self.idx, idx.reshape(1, 1, g.tokens, g.top_k), ttnn.uint16),
            (self.scores, sc.reshape(g.tokens, 1, 1, g.top_k), ttnn.bfloat16),
        ):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(src, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep), dst
            )
        self.last = (x, idx, scores)
        if self.route == "pinned":
            self.pin_l1_routing()

    # one routed call on the persistent L1 routing shards
    def _moe_compute(self, idx_l1, scores_l1):
        g = self.geo
        outs = ttnn.experimental.moe_compute(
            self.x,
            idx_l1,
            scores_l1,
            self.mapping,
            self.tt_w01,
            self.tt_w2,
            layer_id=0,
            output_height_shard_dim=self.ohsd,
            intermediate_size=g.inter,
            has_bias=False,
            cluster_axis=0,
            topology=None,
            num_links=None,
            mux_core_range_set=None,
            output_memory_config=self.out_mem,
            optional_output_tensor=self.out,
            optional_cross_device_semaphore=None,
            activation_type=MoEActivationFunction.SILU,
            compute_only=False,
            num_shared_experts_per_device=0,
            math_fidelity=self.math_fidelity,
            fp32_dest_acc_en=self.fp32_dest_acc_en,
        )
        for o in (outs[0], outs[1], outs[2], outs[4]):  # slots 3/4 alias one L1 buffer
            ttnn.deallocate(o)
        return outs[5]

    def block(self, with_reduce: bool = True):
        """[fill] + [routing to L1] + moe_compute (+ weighted reduce): the unit the layer would run.  Returns [1,1,T,H]
        (or the [k,T,H] combine buffer when ``with_reduce`` is False)."""
        g = self.geo
        if (
            self.fill
        ):  # unowned k slots must be exactly 0 unless their scores are 0 (mask_scores): the reduce sums all k slots
            ttnn.fill(self.out, 0.0, output_tensor=self.out)
        if self.route == "copy":
            idx_l1 = ttnn.to_memory_config(ttnn.reshape(self.idx, (1, g.tokens, g.top_k)), self.routing_l1)
            scores_l1 = ttnn.to_memory_config(ttnn.reshape(self.scores, (1, g.tokens, g.top_k)), self.routing_l1)
        else:
            idx_l1, scores_l1 = self._idx_l1, self._scores_l1
        combine = self._moe_compute(idx_l1, scores_l1)
        if self.route == "copy":
            ttnn.deallocate(idx_l1)
            ttnn.deallocate(scores_l1)
        if not with_reduce:
            return combine
        if self.tail == "legacy":
            stack = ttnn.to_layout(
                ttnn.unsqueeze(combine, dim=1), ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG, pad_value=0.0
            )
        else:
            flat = ttnn.reshape(combine, (g.top_k * g.tokens, g.hidden))
            tiled = ttnn.tilize(flat, memory_config=self.tile_mem, use_multicore=True)
            stack = ttnn.experimental.view(tiled, (g.top_k, 1, g.tokens, g.hidden))
        red = ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
            stack,
            self.idx,
            self.mapping,
            reduce_dim=0,
            split_size=g.hidden,
            cluster_axis=0,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            scores_tensor=self.scores,
            num_shared_experts=0,
            shared_expert_scale=1.0,
            compute_kernel_config=self._reduce_ckc,
        )
        if self.tail == "legacy":
            ttnn.deallocate(stack)
        return red[0]

    def block_fused(self, tail, shared=None):
        """P3 R1 block: moe_compute + sharded tilize + ONE fused tail op (``experts_tail.RoutedTail``: ownership mask from idx, gain
        trim, weighted sum over the k slots, + the shared-expert partial) instead of fill + fast reduce + combine add.  No fill:
        the tail multiplies slots this chip does not own by an exact 0.  Needs ``tail="lean"``-style sharded tilize inputs
        (``sharded_out=True``), the pinned L1 routing and a combine buffer that is zero-initialised ONCE (it is, at construction).
        Returns the tail's persistent [1,1,T,H] output (routed + shared)."""
        g = self.geo
        combine = self._moe_compute(self._idx_l1, self._scores_l1)
        flat = ttnn.reshape(combine, (g.top_k * g.tokens, g.hidden))
        if getattr(tail, "fold_live", 0):  # F-MOE b-fold: the tail's reader builds the act tiles from the RM rows
            return tail(flat, self._idx_l1, self._scores_l1, shared)
        tiled = ttnn.tilize(flat, memory_config=self.tile_mem, use_multicore=True)
        return tail(tiled, self._idx_l1, self._scores_l1, shared)

    def op_only(self):
        """moe_compute alone on pre-placed L1 routing (the raw op cost)."""
        return self._moe_compute(self._idx_l1, self._scores_l1)

    def pin_l1_routing(self):
        g = self.geo
        self._idx_l1 = ttnn.to_memory_config(ttnn.reshape(self.idx, (1, g.tokens, g.top_k)), self.routing_l1)
        self._scores_l1 = ttnn.to_memory_config(ttnn.reshape(self.scores, (1, g.tokens, g.top_k)), self.routing_l1)

    def read(self, t) -> torch.Tensor:
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1, self.geo.hidden)[: self.geo.tokens]


# ------------------------------------------------------------------ measurement


def time_trace(mesh, fn, reps: int = 10, windows: int = 12, inner: int = 5, keep_trace: bool = False):
    """First (compile) call separate; then one trace of ``reps`` back-to-back calls, ``windows`` windows of ``inner``
    replays; returns (first_ms, median_us, min_us, max_us) per call.  ``keep_trace`` also returns (trace id, the
    traced calls' outputs) for a replay-correctness check; the caller releases the trace."""
    t0 = time.perf_counter()
    first = fn()
    ttnn.synchronize_device(mesh)
    first_ms = (time.perf_counter() - t0) * 1e3
    del first  # not deallocate(): op_only returns the persistent combine buffer
    fn()  # second warm call: sharded-L1 outputs land at new addresses once the first result is freed, cache that program too
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    outs = [fn() for _ in range(reps)]
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    wins = []
    for _ in range(windows):
        t0 = time.perf_counter()
        for _ in range(inner):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / (inner * reps) * 1e6)
    wins.sort()
    stats = (first_ms, wins[len(wins) // 2], wins[0], wins[-1])
    if keep_trace:
        return stats, tid, outs
    ttnn.release_trace(mesh, tid)
    return stats


def routing_cases(geo: Geo, seed: int = 1):
    """The PCC routings: 4 router-like draws, skewed (3 hot experts; persistent popularity skew), edge (all 32 tokens on
    8 experts), and the realistic ~41-active draw.  [(name, idx, scores)]"""
    g = torch.Generator().manual_seed(seed)
    hot = [geo.local_lo + 3, geo.local_lo + 17, geo.local_lo + 40]
    cases = [(f"random{i}",) + route_random(g, geo) for i in range(4)]
    cases.append(("hot3",) + route_random(g, geo, hot_bias={e: 6.0 for e in hot}))
    cases.append(("skew",) + route_random(g, geo, spread=1.5))
    cases.append(("all32_on_8",) + route_all_on(geo, g))
    cases.append(("active_exp",) + route_active(g, geo, round(geo.expected_active)))
    return cases


def soak_cases(geo: Geo, n: int, seed: int = 21):
    """n varied routings for the trace-replay soak: random, active-count sweep (8..64), skew, hot experts, the all-on-8 edge."""
    g = torch.Generator().manual_seed(seed)
    hot = {geo.local_lo + 3: 6.0, geo.local_lo + 17: 6.0, geo.local_lo + 40: 6.0}
    out = []
    for i in range(n):
        kind = i % 6
        if kind == 0:
            idx, sc = route_random(g, geo)
        elif kind == 1:
            idx, sc = route_active(g, geo, int(torch.randint(8, geo.local_experts + 1, (1,), generator=g)))
        elif kind == 2:
            idx, sc = route_random(g, geo, spread=1.5)
        elif kind == 3:
            idx, sc = route_random(g, geo, hot_bias=hot)
        elif kind == 4:
            idx, sc = route_active(g, geo, round(geo.expected_active))
        else:
            idx, sc = route_all_on(geo, g) if i % 12 == 5 else route_random(g, geo)
        out.append((f"soak{i}_k{kind}", idx, sc))
    return out


def run_pcc(se: StockExperts, cases, repeats: int = 2, with_reduce: bool = True, post=None):
    """Eager calls: for every routing, fresh x, ``repeats`` consecutive calls, PCC vs (a) the plain-torch expert MLP on
    the original bf16 weights and (b) the same MLP on the weights as the device holds them.  Returns rows."""
    geo = se.geo
    q = [quantize_like_device(w, se.wdtype) for w in (se.w0, se.w1, se.w2)]
    g = torch.Generator().manual_seed(7)
    rows = []
    for name, idx, scores in cases:
        x = torch.randn(geo.tokens, geo.hidden, generator=g).to(torch.bfloat16)
        se.set_inputs(x, idx, scores)
        ref_full = reference_partial(x, idx, scores, se.w0, se.w1, se.w2, geo)
        ref_q = reference_partial(x, idx, scores, *q, geo)
        for r in range(repeats):
            se.poison()
            out = se.block(with_reduce)
            if post is not None:  # e.g. the block's combine add with the fused gain trim
                out = post(out)
            ttnn.synchronize_device(se.mesh)
            got = se.read(out)
            if with_reduce:
                ttnn.deallocate(out)
            rows.append(
                dict(
                    case=name,
                    call=r,
                    active=active_local(idx, geo),
                    rows=routed_rows(idx, geo),
                    pcc_orig=pcc(got, ref_full),
                    pcc_dev_weights=pcc(got, ref_q),
                    gain=float((got * ref_q).sum() / (ref_q * ref_q).sum().clamp_min(1e-30)),
                    finite=bool(torch.isfinite(got).all()),
                    rel_l2_dev_weights=float((got - ref_q).norm() / ref_q.norm().clamp_min(1e-30)),
                )
            )
    return rows


def run_trace_pcc(se: StockExperts, cases):
    """One captured block, replayed after in-place input updates with DIFFERENT routings: the trace must follow the data."""
    geo = se.geo
    q = [quantize_like_device(w, se.wdtype) for w in (se.w0, se.w1, se.w2)]
    g = torch.Generator().manual_seed(11)
    first = cases[0]
    se.set_inputs(torch.randn(geo.tokens, geo.hidden, generator=g).to(torch.bfloat16), first[1], first[2])
    ttnn.deallocate(se.block())  # compile
    ttnn.synchronize_device(se.mesh)
    tid = ttnn.begin_trace_capture(se.mesh, cq_id=0)
    out = se.block()
    ttnn.end_trace_capture(se.mesh, tid, cq_id=0)
    ttnn.synchronize_device(se.mesh)
    rows = []
    for name, idx, scores in cases:
        x = torch.randn(geo.tokens, geo.hidden, generator=g).to(torch.bfloat16)
        se.set_inputs(x, idx, scores)
        ref_q = reference_partial(x, idx, scores, *q, geo)
        for r in range(2):
            se.poison()
            ttnn.execute_trace(se.mesh, tid, cq_id=0, blocking=True)
            got = se.read(out)
            rows.append(
                dict(
                    case=name,
                    replay=r,
                    pcc_dev_weights=pcc(got, ref_q),
                    gain=float((got * ref_q).sum() / (ref_q * ref_q).sum().clamp_min(1e-30)),
                    active=active_local(idx, geo),
                    finite=bool(torch.isfinite(got).all()),
                )
            )
    ttnn.release_trace(se.mesh, tid)
    return rows
