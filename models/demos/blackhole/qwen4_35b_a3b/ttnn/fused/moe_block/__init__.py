# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""B2-MOEBLOCK: the whole Qwen4-35B-A3B MoE sub-block of ONE chip (stock ttnn ops only).

    x [1,1,32,2048] (post-norm, replicated, TILE bf16)
      -> router: DRAM-sharded matmul [2048->256] -> topk(8) on the bf16 logits -> softmax over the 8 selected logits
         (== softmax over 256, top-8, renormalised: the normaliser cancels) -> RM scores / uint16 indices
      -> routed experts: merged package ``ttnn/fused/experts_stock`` (moe_compute EP4, zero-fill, lean tail)
      -> shared expert, this chip's 128 of 512 intermediate: gate/up [2048->128], silu*mul, down [128->2048],
         times sigmoid(scalar gate [2048->1] . x)
      -> combine = routed partial + shared partial = ONE [1,1,32,2048] bf16 partial that feeds the sub-block all-reduce.

The all-reduce itself and the HC write after it are NOT here.  The router outputs everything ``moe_compute`` needs on
device (indices / scores in the drain-core L1 shards, the DRAM forms for the weighted reduce, the expert->device mapping
is a constant of ``StockExperts``), no host round trip.  Prior art: main ``qwen38_flash_next/ttnn/moe.py`` (``_route``,
``_shared_partial``) and ``fused/router_tail`` / ``fused/shared_expert`` (generic_op kernels, not used here).
Findings that shape the code are in $PROGRAM/b2/b2-moeblock/RESULT.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.reference import router_topk
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_front as mf
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import block as xb
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import (
    DTYPES,
    dm,
)  # dm = main's decode_matmul.py, loaded in place
from models.demos.blackhole.qwen4_35b_a3b.tt.moe import Moe, MoeRouting, MoeWeights

TILE = 32


# ------------------------------------------------------------------ weights


@dataclass
class BlockWeights:
    """HF-layout tensors of one MoE layer (the router and the full shared expert; the chip takes its slice)."""

    router: torch.Tensor  # [E, H]
    sh_gate: torch.Tensor  # [S, H]
    sh_up: torch.Tensor  # [S, H]
    sh_down: torch.Tensor  # [H, S]
    sh_sg: torch.Tensor  # [1, H] scalar gate

    @classmethod
    def random(cls, cfg, seed: int = 0, router_scale: float = 1.0):
        g = torch.Generator().manual_seed(seed)
        h, e, s = cfg.hidden_size, cfg.num_experts, cfg.shared_expert_intermediate_size

        def w(*shape):
            return (torch.randn(*shape, generator=g) * shape[-1] ** -0.5).to(torch.bfloat16)

        return cls(w(e, h) * router_scale, w(s, h), w(s, h), w(h, s), w(1, h))

    @classmethod
    def from_checkpoint(cls, ck, layer: int):
        from models.demos.blackhole.qwen4_35b_a3b.checkpoint import LM

        p = f"{LM}.layers.{layer}.mlp"
        t = ck.tensor
        return cls(
            t(f"{p}.gate.weight"),
            t(f"{p}.shared_expert.gate_proj.weight"),
            t(f"{p}.shared_expert.up_proj.weight"),
            t(f"{p}.shared_expert.down_proj.weight"),
            t(f"{p}.shared_expert_gate.weight"),
        )

    def device_view(self, shared_dtype=ttnn.bfloat8_b, router_dtype=ttnn.bfloat16) -> "BlockWeights":
        """The weights as the device holds them (tile-format round trip): isolates kernel error from format error."""
        q = es.quantize_like_device
        return BlockWeights(
            q(self.router, router_dtype),
            q(self.sh_gate, shared_dtype),
            q(self.sh_up, shared_dtype),
            q(self.sh_down, shared_dtype),
            q(self.sh_sg, shared_dtype),
        )


STREAM_MAX_ROWS = 8  # D-253: the K2 stream path is a rows <= 8 (B = 4) lever only: at rows 16 (NBLK 2) it is correct but slower than the stock block (-12.3 us / layer on real routing)


@dataclass(frozen=True)
class BlockOpts:
    router_dtype: str = "bf16"  # router weights (bf8 flips ~near-tie experts: see RESULT.md)
    shared_dtype: str = "bf8"  # shared gate / up / down / scalar gate
    shared_fidelity: str = (
        "HiFi4"  # HiFi2 / LoFi truncate the bf8 weights: -0.3 % gain per matmul (PCC does not see it)
    )
    act_cores: int = 16  # L1 storage cores of x (K = 2048): 4 tiles each
    ibw: int = 8  # in0_block_w of the K = 2048 matmuls
    readers: int = 3  # workers per DRAM bank of the multi-core pipeline
    merge: str = "none"  # none | all (router|gate|up|scalar-gate in ONE matmul + slices)
    x_sharded: bool = False  # True: x already arrives in the matmul activation shard (the HC read emits it)
    gate_mode: str = "scale_out"  # scale_out: down output * sigmoid(s) ; scale_mid: (silu*up) * sigmoid(s), then down
    fused_front: bool = (
        False  # router + shared expert (+ x rows) as ONE program (ttnn/fused/moe_front); False = the stock chain
    )
    front_xrm: bool = True  # fused front: also write moe_compute's row-major x (False: the stock untilize stays)
    front_partial: str = "bf16"  # fused front: dtype of the partial tiles the workers send (bf16 | fp32)
    front_spin_limit: int = 2_000_000  # fused front: total polls of one flag wait (a lost flag ends the kernel in ms)
    front_part_delay_us: float = 2.5  # fused front: worker wait before its first partial send (trace-replay clear race)
    r1: bool = False  # b2-experts R1: ONE fused routed tail (ownership mask, trim, weighted sum, + the shared partial) instead of fill + reduce + combine add; needs LoFi experts
    r1_trim: float = 1 / 0.9910  # undoes LoFi's 0.991 output gain (b2-experts P3.3)
    r1_fold: int = 0  # F-MOE b-fold: B live rows (1..8) = the R1 reader builds its act tiles from the RM combine rows, no tilize op; 0 = off (needs r1)
    front_keep_stock: bool = True  # fused front: keep the stock chain built (the ``use_front`` fallback); False: do not upload its weights (DRAM x1, not x2)
    stream: bool = False  # K2: the stream experts (``experts_stream/block.py``) replace moe_compute + tilize + the R1 tail (+ the front's x_rows); needs the fused front. DEFAULT OFF: audit + in-situ A/B before any default-on
    stream_drop_xrm: bool = False  # stream: the front does not write moe_compute's x rows (the stock fallback then runs the untilize op): False keeps the front IDENTICAL to the shipped one (the in-situ A/B), True = the final config
    stream_only: bool = False  # stream: the moe_compute weights are not uploaded (``FileExperts(stream_only)``): the stream copy is the only one; ``use_stream`` cannot be turned off
    stream_off_rows: int = 0  # the stream was requested for this many live rows (> STREAM_MAX_ROWS) and is OFF (D-253): the stock block runs; read by the effective-flag print only
    stream32: bool = False  # K-M (``QWEN4_MOE32``, default OFF): stream_rows = 32 runs the row-group kernel (``cmm`` rows 32); without it rows > STREAM_MAX_ROWS is refused
    tiles: int = 1  # K-V (D-796, QWEN4_K7_ROWS): 32-row tiles of the round; > 1 needs stream32: the front runs per tile (``MoeFrontTiles``) and the experts as ``tiles`` row-group calls on ONE weight copy (``StreamExpertsTiles``); driven by ``MoeBlock.block_tiles``
    stream_rows: int = 8  # live rows the stream ops compute, (k + 1) B in {2, 4, 8, 16}; the rows >= stream_rows of the block partial hold only the shared partial


def _fidelity(dtype_name: str, name: str | None = None):
    return getattr(ttnn.MathFidelity, name or {"bf16": "HiFi4", "bf8": "HiFi2"}[dtype_name])


def _ckc(dev, fid):
    return ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


class Lin:
    """One stock DRAM-sharded decode linear, M = 32: weight [K, N] in the bank layout, multi-core pipeline."""

    def __init__(
        self, dev, w_kn: torch.Tensor, dtype_name: str, nc: int, ibw: int, readers: int = 3, fidelity: str | None = None
    ):
        k, n = w_kn.shape
        self.k, self.n = k, n
        self.w = ttnn.from_torch(
            w_kn.reshape(1, 1, k, n).to(torch.bfloat16),
            dtype=DTYPES[dtype_name],
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=dm.dram_sharded_weight_memory_config(dev, k, n),
        )
        self.act_mc, pc0 = dm.dram_sharded_matmul_configs(dev, k, n, num_cores=nc)
        self.pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=ibw,
            per_core_M=1,
            per_core_N=pc0.per_core_N,
            fused_activation=None,
            num_workers_per_dram_bank=readers,
            use_multicore_pipeline=True,
        )
        self.ckc = _ckc(dev, _fidelity(dtype_name, fidelity))

    def __call__(self, xs):
        return ttnn.linear(
            xs,
            self.w,
            program_config=self.pc,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            compute_kernel_config=self.ckc,
        )


# ------------------------------------------------------------------ the block


class MoeBlock:
    """Router + shared expert + combine around a ``StockExperts`` (the routed experts) on one chip (1x1 mesh)."""

    stream = None  # K2 (``BlockOpts.stream``): the ``StreamExperts``; class defaults so a block built without ``__init__`` (host-test fakes) is a stock block
    use_stream = False

    def __init__(
        self,
        mesh,
        experts: es.StockExperts,
        w: BlockWeights,
        chip: int,
        opts: BlockOpts = BlockOpts(),
        routed_weights=None,
    ):
        """``routed_weights`` = (w0, w1, w2) ``[E, H, I]`` / ``[E, I, H]`` of THIS chip's slice for ``opts.stream``, or a ``experts_stream.cache.StreamWeights`` (default: the host weights of ``experts``)."""
        if (
            opts.stream and opts.stream_rows > STREAM_MAX_ROWS and not (opts.stream32 and opts.stream_rows == 32)
        ):  # before anything is built: the model never builds the NBLK = 2 program (D-253)
            raise ValueError(
                f"BlockOpts.stream with {opts.stream_rows} rows: the stream path is a rows <= {STREAM_MAX_ROWS} lever only (D-253: rows 16 loses to the stock block); "
                "moe_front_flag.block_opts turns it off for such builds"
            )
        self.mesh, self.se, self.opts, self.chip = mesh, experts, opts, chip
        g = experts.geo
        cfg = g.cfg
        self.geo, self.cfg = g, cfg
        self.share = cfg.shared_expert_intermediate_size // 4  # TP4 over the 4 chips of the mesh
        a, b = chip * self.share, (chip + 1) * self.share
        self.shared_range = (a, b)
        h, e, k = g.hidden, g.global_experts, g.top_k
        assert (h, e, k) == (2048, 256, 8), "constants below follow the Qwen4-35B-A3B geometry"
        o = opts
        wr = w.router.T.contiguous()  # [H, E]
        wg, wu = w.sh_gate[a:b].T.contiguous(), w.sh_up[a:b].T.contiguous()  # [H, share]
        wd = w.sh_down[:, a:b].T.contiguous()  # [share, H]
        wsg = (
            w.sh_sg.T.contiguous()
        )  # [H, 1] scalar gate: logical width 1 (stored as one bank-padded tile) so it broadcasts
        nc, ibw, rd = o.act_cores, o.ibw, o.readers
        if not o.fused_front or o.front_keep_stock:  # the stock chain's weights (the fused front uploads its own copy)
            if o.merge == "all":
                self.m_lin = Lin(mesh, torch.cat([wr, wg, wu, wsg], dim=1), o.router_dtype, nc, ibw, rd)
                self.act_mc = self.m_lin.act_mc
            else:
                self.r_lin = Lin(mesh, wr, o.router_dtype, nc, ibw, rd)
                self.g_lin = Lin(mesh, wg, o.shared_dtype, nc, ibw, rd, o.shared_fidelity)
                self.u_lin = Lin(mesh, wu, o.shared_dtype, nc, ibw, rd, o.shared_fidelity)
                self.sg_lin = Lin(mesh, wsg, o.shared_dtype, nc, ibw, rd, o.shared_fidelity)
                self.act_mc = self.r_lin.act_mc
            down_nc = 4  # K = 128 = 4 tiles: one per core, the same grid / shard the gate and up outputs land on
            self.d_lin = Lin(mesh, wd, o.shared_dtype, down_nc, 8, rd, o.shared_fidelity)
            self.mid_mc = self.d_lin.act_mc
        self.ckc_sm = _ckc(
            mesh, ttnn.MathFidelity.HiFi4
        )  # softmax over 8 values: fp32 acc (bf16 dest: 0.012 abs error)
        self.last_routing = None
        self.tail = (
            et.RoutedTail(mesh, g, trim=o.r1_trim, with_shared=True, fold_live=o.r1_fold if o.r1 else 0)
            if o.r1
            else None
        )  # persistent ``out``: never deallocate
        self.front = None  # the stock chain above stays built: it is the known-good fallback (``use_front`` switches)
        if o.fused_front:
            fo = mf.FrontOpts(
                do_xrm=o.front_xrm and not (o.stream and o.stream_drop_xrm),  # the stream path reads the TILE x itself
                router_dtype=o.router_dtype,
                shared_dtype=o.shared_dtype,
                partial_dtype=o.front_partial,
                spin_limit=o.front_spin_limit,
                part_delay_us=o.front_part_delay_us,
                shared_fidelity=o.shared_fidelity,
            )
            weights = mf.upload_weights(mesh, w.router, w.sh_gate[a:b], w.sh_up[a:b], w.sh_sg, w.sh_down[:, a:b], fo)
            self.front = mf.MoeFront(mesh, weights, experts.routing_l1, fo)
        self.use_front = self.front is not None
        self.front_tiles = self.stream_tiles = None
        if (
            o.tiles > 1
        ):  # K-V: 64 / 128-row rounds = one front + one row-group call per 32-row tile, sharing the weights (all flag-gated: tiles == 1 builds nothing extra)
            assert (
                o.fused_front and o.stream and o.stream32 and o.stream_rows == 32
            ), "BlockOpts.tiles > 1 needs the fused front and the 32-row row-group stream (QWEN4_MOE32)"
            self.front_tiles = mf.MoeFrontTiles(mesh, weights, experts.routing_l1, o.tiles, fo)
            if routed_weights is not None:
                rw = routed_weights if isinstance(routed_weights, tuple) else (routed_weights,)
                self.stream_tiles = xb.StreamExpertsTiles(mesh, g, *rw, tiles=o.tiles, trim=o.r1_trim)
            else:
                self.stream_tiles = xb.StreamExpertsTiles.from_stock(mesh, experts, tiles=o.tiles, trim=o.r1_trim)
        self.stream = None
        if o.stream:
            assert o.fused_front, "BlockOpts.stream needs the fused front (the routing L1 shards are its outputs)"
            if routed_weights is not None:
                rw = (
                    routed_weights if isinstance(routed_weights, tuple) else (routed_weights,)
                )  # (w0, w1, w2) or one StreamWeights
                self.stream = xb.StreamExperts(mesh, g, *rw, rows=o.stream_rows, trim=o.r1_trim)
            else:
                self.stream = xb.StreamExperts.from_stock(mesh, experts, rows=o.stream_rows, trim=o.r1_trim)
        self.use_stream = (
            self.stream is not None
        )  # False at run time = the shipped stock experts (the in-situ A/B switch; the model A/B is one PROCESS per arm)
        assert not o.stream_only or o.stream, "stream_only needs stream"

    def set_dead_live(self, n: int) -> bool:
        """Dead-row fold: the fused front routes the tokens >= ``n`` like token 0 (``n`` = 32: off).  True when it applies (the fused front is built and in use),
        False when the stock chain runs: the caller then keeps its 0/1 fill matmul."""
        if self.front is None or not self.use_front:
            return False
        if self.use_stream and n < 32:  # n = 32 is "off" (the undo of a fold), not a count of live rows
            assert n <= self.stream.rows, f"live rows {n} > the {self.stream.rows} rows the stream ops compute"
        self.front.set_live_tokens(n)
        return True

    # --- pieces (each one timed alone by the bench)
    def reshard_x(self, x):
        return ttnn.to_memory_config(x, self.act_mc)

    def x_rows(self, x):
        """moe_compute's activation: ROW_MAJOR [1,32,2048] in DRAM (the tilized HC-read output untilized once)."""
        rm = ttnn.untilize(x, use_multicore=True, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.reshape(rm, (1, self.geo.tokens, self.geo.hidden))

    def route_logits(self, xs):
        """bf16 logits [1,1,32,256], interleaved L1 (the stock topk wants interleaved)."""
        return ttnn.to_memory_config(self.r_lin(xs), ttnn.L1_MEMORY_CONFIG)

    def topk_softmax(self, logits):
        """-> (scores bf16 TILE [1,1,32,8], indices uint16 TILE): top-8 of the logits, softmax over the 8 of them."""
        vals, idx = ttnn.topk(logits, k=self.geo.top_k, dim=-1, largest=True, sorted=True)
        probs = ttnn.softmax(vals, dim=-1, numeric_stable=True, compute_kernel_config=self.ckc_sm)
        ttnn.deallocate(vals)
        return probs, idx

    def routing_forms(self, probs, idx):
        """Everything moe_compute / the weighted reduce read, built on device: RM scores+indices (untilize), the
        drain-core L1 shards, the [T,1,1,k] scores of the fast reduce."""
        g = self.geo
        s_rm = ttnn.untilize(probs, use_multicore=True)  # [1,1,32,8] bf16 RM
        i_rm = ttnn.untilize(idx, use_multicore=True)  # uint16
        s3, i3 = ttnn.reshape(s_rm, (1, g.tokens, g.top_k)), ttnn.reshape(i_rm, (1, g.tokens, g.top_k))
        scores_l1 = ttnn.to_memory_config(s3, self.se.routing_l1)
        idx_l1 = ttnn.to_memory_config(i3, self.se.routing_l1)
        return dict(
            idx=i_rm,
            scores=ttnn.reshape(s_rm, (g.tokens, 1, 1, g.top_k)),
            idx_l1=idx_l1,
            scores_l1=scores_l1,
            keep=(s_rm,),
        )

    def projections(self, xs):
        """The matmuls on x: -> (logits interleaved L1 [1,1,32,256] bf16, gate, up, scalar-gate logit s [1,1,32,1])."""
        if self.opts.merge == "all":  # one matmul [2048 -> 256|128|128|1(32)], then four slices
            y = self.m_lin(xs)
            n0 = self.geo.global_experts
            sl = lambda a, b: ttnn.slice(y, [0, 0, 0, a], [1, 1, TILE, b], memory_config=ttnn.L1_MEMORY_CONFIG)
            out = (
                sl(0, n0),
                sl(n0, n0 + self.share),
                sl(n0 + self.share, n0 + 2 * self.share),
                sl(n0 + 2 * self.share, n0 + 2 * self.share + 1),
            )
            ttnn.deallocate(y)
            return out
        return (
            self.route_logits(xs),
            self.g_lin(xs),
            self.u_lin(xs),
            ttnn.to_memory_config(self.sg_lin(xs), ttnn.L1_MEMORY_CONFIG),
        )

    def route(self, logits):
        probs, idx = self.topk_softmax(logits)
        r = self.routing_forms(probs, idx)
        ttnn.deallocate(probs)
        ttnn.deallocate(idx)
        return r

    def shared_partial(self, g, u, s):
        """sigmoid(x . wsg) * (silu(x Wg) * (x Wu)) Wd for this chip's 128 intermediate columns: [1,1,32,2048] bf16 L1."""
        h = ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=self.mid_mc)
        ttnn.deallocate(g)
        ttnn.deallocate(u)
        if self.opts.gate_mode == "scale_mid":
            h2 = ttnn.multiply(h, s, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], memory_config=self.mid_mc)
            ttnn.deallocate(h)
            ttnn.deallocate(s)
            out = self.d_lin(h2)
            ttnn.deallocate(h2)
            return ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG)
        p = self.d_lin(h)
        ttnn.deallocate(h)
        out = ttnn.multiply(
            p, s, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], memory_config=ttnn.L1_MEMORY_CONFIG
        )
        ttnn.deallocate(p)
        ttnn.deallocate(s)
        return out

    def routed(self, x_rows, r):
        """The merged experts package on the device-built routing."""
        se = self.se
        se.x, se.idx, se.scores, se._idx_l1, se._scores_l1 = x_rows, r["idx"], r["scores"], r["idx_l1"], r["scores_l1"]
        return se.block()

    def routed_fused(self, x_rows, r, shared):
        """R1: the experts package + the fused tail (routed + shared in one op) on the device-built routing -> the tail's persistent output."""
        se = self.se
        se.x, se.idx, se.scores, se._idx_l1, se._scores_l1 = x_rows, r["idx"], r["scores"], r["idx_l1"], r["scores_l1"]
        return se.block_fused(self.tail, shared)

    def combine(self, routed, shared):
        return ttnn.add(routed, shared, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16)

    def block(self, x, keep_routing: bool = False, red=None):
        """x: [1,1,32,2048] TILE bf16 (DRAM or L1 interleaved).  -> the chip's partial [1,1,32,2048] bf16 DRAM.
        ``red`` given: skip the experts and add that persistent routed partial instead (times the overhead alone)."""
        if self.use_front:
            return self._block_fused(x, keep_routing, red)
        xs = x if self.opts.x_sharded else self.reshard_x(x)
        logits, g, u, s = self.projections(xs)
        r = self.route(logits)
        ttnn.deallocate(logits)
        sh = self.shared_partial(g, u, s)
        x_rows = self.x_rows(x)  # moe_compute's RM activation: part of the overhead even when the experts are skipped
        if red is None and self.tail is not None:
            out = self.routed_fused(x_rows, r, sh)
            own = (x_rows,)
        else:
            if red is None:
                red = self.routed(x_rows, r)
                own = (red, x_rows)
            else:
                own = (x_rows,)
            out = self.combine(red, sh)
        if keep_routing:
            self.last_routing = (
                ttnn.to_torch(r["idx"]).reshape(-1, self.geo.top_k).to(torch.int64),
                ttnn.to_torch(r["scores"]).reshape(-1, self.geo.top_k).float(),
            )
        for t in (sh, r["idx_l1"], r["scores_l1"], r["idx"]) + tuple(r["keep"]) + own:
            ttnn.deallocate(t)
        if not self.opts.x_sharded:
            ttnn.deallocate(xs)
        return out

    def block_tiles(self, xs):
        """K-V (``BlockOpts.tiles`` > 1): ``xs`` = the ``tiles`` block-input tiles ``[1,1,32,H]`` -> the per-tile block partials (``StreamExpertsTiles.outs``).  Tile t is the 32-row ``_block_fused`` stream path on tile t."""
        assert self.front_tiles is not None, "built without BlockOpts.tiles > 1"
        fs = self.front_tiles(xs)
        return self.stream_tiles(xs, [f["shared"] for f in fs], [f["idx_l1"] for f in fs], [f["scores_l1"] for f in fs])

    def set_dead_live_rows(self, rows: int) -> bool:
        """``set_dead_live`` of a multi-tile round (``rows`` = the live compact rows, per-tile fold in ``MoeFrontTiles.set_live_rows``)."""
        if self.front_tiles is None:
            return False
        self.front_tiles.set_live_rows(rows)
        return True

    def _block_fused(self, x, keep_routing: bool, red):
        """The fused front: ONE program for router + shared (+ x rows); its outputs are persistent tensors (not deallocated)."""
        f = self.front(x)
        if (
            self.use_stream and red is None
        ):  # K2: gate|up + down on the L1 routing shards, the shared partial folded in: no moe_compute / tilize / tail
            out = self.stream(x, f["shared"], f["idx_l1"], f["scores_l1"])
            if keep_routing:
                self.last_routing = (
                    ttnn.to_torch(f["idx"]).reshape(-1, self.geo.top_k).to(torch.int64),
                    ttnn.to_torch(f["scores"]).reshape(-1, self.geo.top_k).float(),
                )
            return out
        x_rows = f["x_rows"] if self.front.opts.do_xrm else self.x_rows(x)
        r = dict(idx=f["idx"], scores=f["scores"], idx_l1=f["idx_l1"], scores_l1=f["scores_l1"])
        own = ()
        if red is None and self.tail is not None:
            out = self.routed_fused(x_rows, r, f["shared"])
        else:
            if red is None:
                red = self.routed(x_rows, r)
                own = (red,)
            out = self.combine(red, f["shared"])
        if keep_routing:
            self.last_routing = (
                ttnn.to_torch(r["idx"]).reshape(-1, self.geo.top_k).to(torch.int64),
                ttnn.to_torch(r["scores"]).reshape(-1, self.geo.top_k).float(),
            )
        for t in own + (() if self.front.opts.do_xrm else (x_rows,)):
            ttnn.deallocate(t)
        return out


# ------------------------------------------------------------------ oracle (host)


class _Source:
    """Serves one layer's router / shared tensors (HF layout) and the resident experts of the chip to ``MoeWeights``."""

    def __init__(self, w: BlockWeights, geo: es.Geo, w0, w1, w2):
        self.w, self.eo = w, es.OracleSource(geo, w0, w1, w2)

    def tensor(self, name: str):
        w = self.w
        key = name.split("mlp.")[-1] if "mlp." in name else name.split("oracle.")[-1]
        return {
            "gate.weight": w.router,
            "shared_expert.gate_proj.weight": w.sh_gate,
            "shared_expert.up_proj.weight": w.sh_up,
            "shared_expert.down_proj.weight": w.sh_down,
            "shared_expert_gate.weight": w.sh_sg,
        }[key].float()

    def tensor_slice(self, name, selection):
        return self.eo.tensor_slice(name, selection)


def oracle_partial(x, w: BlockWeights, geo: es.Geo, chip: int, w0, w1, w2, routing: MoeRouting | None = None):
    """The oracle's partial of ``chip``: routed over its experts + sigmoid(gate) * its shared slice, fp32 [32, H], and the
    routing used (the oracle's own router on x, fp32 logits, unless ``routing`` is given).  ``w0..w2`` = the chip's expert
    weights [1, E_local, K, N] (what ``StockExperts`` holds, FULL intermediate width)."""
    moe = Moe(MoeWeights(_Source(w, geo, w0, w1, w2), geo.cfg, "oracle"))
    flat = x.float().reshape(-1, geo.hidden)
    if routing is None:
        routing = moe.route(flat)
    share = geo.cfg.shared_expert_intermediate_size // 4
    scalar = torch.sigmoid(F.linear(flat, w.sh_sg.float()))
    routed = moe._routed(flat, routing, experts=geo.expert_range, inter=geo.inter_range)
    shared = moe._shared(flat, inter=(chip * share, (chip + 1) * share))
    return routed + scalar * shared, routing


def oracle_routing(x, router_w, top_k: int, bf16_logits: bool):
    """The oracle router: fp32 softmax -> top-k -> renormalise; logits in bf16 (HF modeling code: bf16 F.linear) or fp32."""
    flat = x.float().reshape(-1, x.shape[-1])
    logits = F.linear(flat, router_w.float())
    if bf16_logits:
        logits = logits.to(torch.bfloat16)
    scores, idx = router_topk(logits, top_k, True)
    return logits, scores, idx


def match_top8(dev_idx: torch.Tensor, ref_logits: torch.Tensor, ref_idx: torch.Tensor):
    """-> (exact_tokens, tie_tokens, real_mismatch_tokens): id-SET equality per token; a token whose sets differ is a tie
    if the reference's 8th and 9th largest logits are equal (any order of the tied pair is a valid top-8)."""
    top9 = torch.topk(ref_logits, 9, dim=-1).values
    tie = top9[:, 7] == top9[:, 8]
    same = torch.tensor([set(a.tolist()) == set(b.tolist()) for a, b in zip(dev_idx, ref_idx)])
    return int(same.sum()), int((~same & tie).sum()), int((~same & ~tie).sum())
