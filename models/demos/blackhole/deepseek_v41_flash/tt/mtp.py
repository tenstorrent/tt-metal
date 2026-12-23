# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSpark drafter (checkpoint ``mtp.0..2``) on the 4x8 mesh. See docs/superpowers/specs/2026-10-02-dsv41-spec-decode-design.md section 0.1.

One draft pass per user = 3 stacked blocks (mHC + window attention + 128-expert top-3 MoE + shared expert) over a block of 5 positions
``[t, noise x4]``, then the backbone's tied LM head (stage-2 norm) with a sequential markov-bigram bias that yields the 5 draft tokens.

Row layouts (per mesh row, U users):
  * draft rows ``T_d = 5 * U``: block-index-major, row ``i * U + u`` (block index i of user u): the markov step i is a contiguous slice.
  * verify rows (``write_main``): user-major ``u * n + j`` like the backbone verify step (n = 1 + k).
Stage KV cache (paged, one page per user, L_d = 192 slots): ring slots [0, 160) with slot = pos % 160 (128 + margin >= k), block slots [160, 165) for the 5
draft rows' own K/V (non-causal inside the block). The ring holds ``main_kv`` of every position the backbone verified (rejected positions beyond the
frontier are masked by the frontier-dependent mask and overwritten later).
"""

import copy
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as _DF
from models.demos.blackhole.deepseek_v41_flash.tt import draftf as _DFF
from models.demos.blackhole.deepseek_v41_flash.tt import fzd as _FZD
from models.demos.blackhole.deepseek_v41_flash.tt.attention import HEAD_DIM, NH, PAD_HEADS, WINDOW, DSV41Attention
from models.demos.blackhole.deepseek_v41_flash.tt.ckpt_stamp import ensure_stamp
from models.demos.blackhole.deepseek_v41_flash.tt.device_head import embed_lookup as _embed_lookup
from models.demos.blackhole.deepseek_v41_flash.tt.layer import DSV41Layer
from models.demos.blackhole.deepseek_v41_flash.tt.loader import _fp8, rope_freqs
from models.demos.blackhole.deepseek_v41_flash.tt.mhc import DSV41MHC, _odd_t
from models.demos.blackhole.deepseek_v41_flash.tt.moe_weights import (
    HIDDEN,
    INTER,
    WEIGHT_CACHE,
    _fp4_expert,
    _fp8_linear,
    _Shards,
)
from models.demos.blackhole.deepseek_v41_flash.tt.rope_compact import CompactRope, compact_enabled
from models.demos.blackhole.deepseek_v41_flash.tt.router import ROUTED_GAIN
from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert_v2 import DSV41SharedExpertV2 as DSV41SharedExpert
from models.demos.blackhole.deepseek_v41_flash.tt.spec_attention import _PagedMixin

BLOCK = 5  # dspark_block_size
NOISE_ID = 128799
N_ROUTED, TOPK = 128, 3
RING = 160  # 128 + margin (k <= 5 needs 133)
L_D = 192  # ring 160 + 32 block slots (k_chunk 64)
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "deepseek_v41_flash.yaml"


def _l1v(md, tag):
    """DSV41_L1_DIAG=1: L1 allocator reading (debug the static-CB clash)."""
    if os.environ.get("DSV41_L1_DIAG") == "1":
        ttnn.synchronize_device(md)
        mv = ttnn.get_memory_view(md, ttnn.BufferType.L1)
        print(
            f"L1V {tag:36s} allocated/bank {mv.total_bytes_allocated_per_bank:8d} largest_free {mv.largest_contiguous_bytes_free_per_bank:8d}",
            flush=True,
        )


# ---------------------------------------------------------------------------------------------------- weights
def mtp_cache_dir(stage):
    ensure_stamp(WEIGHT_CACHE)
    return (
        os.path.join(
            WEIGHT_CACHE,
            f"mtp_{stage}{os.environ.get('MOE_COMPUTE_RING') and '_r' + os.environ['MOE_COMPUTE_RING'] or ''}",
        )
        if WEIGHT_CACHE and WEIGHT_CACHE != "0"
        else None
    )


def _cache_warm(stage):
    d = mtp_cache_dir(stage)
    tag = "bfp8" if os.environ.get("MOE_COMPUTE_BFP8_WEIGHTS", "0") != "0" else "bfp4"
    return bool(d) and all(
        os.path.exists(os.path.join(d, f))
        for f in (f"moe_w0_w1_{tag}.tensorbin", f"moe_w2_{tag}.tensorbin", f"moe_meta_{tag}.json")
    )


def load_mtp_moe(stage, sh, dtype=torch.bfloat16):
    p = f"mtp.{stage}.ffn."
    warm = _cache_warm(stage)
    w0 = w1 = w2 = None
    if not warm:
        w0, w1 = (torch.zeros(1, N_ROUTED, HIDDEN, INTER, dtype=dtype) for _ in range(2))
        w2 = torch.zeros(1, N_ROUTED, INTER, HIDDEN, dtype=dtype)

        def one(e):
            ep = f"{p}experts.{e}."
            w0[0, e] = _fp4_expert(sh, ep + "w1", dtype)
            w1[0, e] = _fp4_expert(sh, ep + "w3", dtype)
            w2[0, e] = _fp4_expert(sh, ep + "w2", dtype)

        with ThreadPoolExecutor(max_workers=int(os.environ.get("DSV41_LOAD_THREADS", "24"))) as ex:
            list(ex.map(one, range(N_ROUTED)))
    sp = p + "shared_experts."
    return {
        "gate_weight": sh.get(p + "gate.weight").T.contiguous().to(torch.float32),  # [hidden, 128]
        "gate_bias": sh.get(p + "gate.bias").to(torch.float32),
        "w0": w0,
        "w1": w1,
        "w2": w2,
        "cache_dir": mtp_cache_dir(stage),
        "shared": (
            _fp8_linear(sh, sp + "w1", dtype)[None, None],
            _fp8_linear(sh, sp + "w3", dtype)[None, None],
            _fp8_linear(sh, sp + "w2", dtype)[None, None],
        ),
    }


def load_mtp_stage(stage, sh=None, with_moe=True):
    sh = sh or _Shards()
    p = f"mtp.{stage}."
    attn = {
        "wq_a": _fp8(sh, p + "attn.wq_a"),
        "q_norm": sh.get(p + "attn.q_norm.weight").float(),
        "wq_b": _fp8(sh, p + "attn.wq_b"),
        "wkv": _fp8(sh, p + "attn.wkv"),
        "kv_norm": sh.get(p + "attn.kv_norm.weight").float(),
        "wo_a": _fp8(sh, p + "attn.wo_a"),
        "wo_b": _fp8(sh, p + "attn.wo_b"),
        "attn_sink": sh.get(p + "attn.attn_sink").float(),
    }
    out = {
        "attn": attn,
        "norms": {
            "attn_norm": sh.get(p + "attn_norm.weight").float(),
            "ffn_norm": sh.get(p + "ffn_norm.weight").float(),
        },
        "mhc": {
            n: (
                sh.get(p + f"hc_{n}_fn").float(),
                sh.get(p + f"hc_{n}_base").float(),
                sh.get(p + f"hc_{n}_scale").float(),
            )
            for n in ("attn", "ffn")
        },
    }
    if with_moe:
        out["moe"] = load_mtp_moe(stage, sh)
    if stage == 0:
        out["main_proj"] = _fp8(sh, p + "main_proj")  # [5120, 15360]
        out["main_norm"] = sh.get(p + "main_norm.weight").float()
    if stage == 2:
        out["norm"] = sh.get(p + "norm.weight").float()
        out["markov_embed"] = sh.get(p + "markov_head.embed.weight")  # [129280, 256] bf16
        out["markov_head"] = sh.get(p + "markov_head.head.weight")  # [129280, 256] bf16
        out["conf"] = sh.get(p + "confidence_head.proj.weight").float()  # [1, 5376]
    return out


# ---------------------------------------------------------------------------------------------------- router / MoE (128 experts, top-3)
class DraftGate:
    """Exact fp32 router (``DSV41Gate._forward_exact_fast2`` maths) for 128 experts, top-3: no bf16 kernel path, no bias shift needed."""

    def __init__(self, md, gate_weight, gate_bias, k=TOPK, scale=1.5):
        E = gate_bias.numel()
        self.k, self.E, self.scale = k, E, scale
        rep = ttnn.ReplicateTensorToMesh(md)
        c = lambda t, dt=ttnn.float32: ttnn.from_torch(
            t, device=md, dtype=dt, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep
        )
        self._w = c(gate_weight.to(torch.bfloat16).reshape(1, 1, -1, E), ttnn.bfloat16)
        self._bias = c(gate_bias.reshape(1, 1, 1, E))
        self._zero = c(torch.zeros(1, 1, 1, E))
        self._arange = c(torch.arange(E, dtype=torch.float32).reshape(1, 1, 1, E))
        self._arange_col = c(torch.arange(E, dtype=torch.float32).reshape(1, 1, E, 1))
        self._ones_k = c(torch.ones(1, 1, k, k))
        self.ckc = ttnn.init_device_compute_kernel_config(
            md.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

    def idle_arg(self):
        """DSV41_RFL_IDLEMASK_D=1 (call time, default off): (pos_v, U, n, T_d) set by the drafter around its stages (``_idle_d``) for the
        idle-row remap of router_select; None when off or not set"""
        if os.environ.get("DSV41_RFL_IDLEMASK_D", "0") != "1":
            return None
        return getattr(self, "_idle_d", None)

    def forward(self, tt_x):
        T, E, k = tt_x.shape[2], self.E, self.k
        mc = ttnn.L1_MEMORY_CONFIG
        U, UT = ttnn.UnaryWithParam, ttnn.UnaryOpType
        acts = [U(UT.SOFTPLUS, 1.0, 20.0), U(UT.SQRT)]
        logits = None
        if _DF.flag("DSV41_XMM_GATE"):
            # (default off, bit-identical: HiFi4 / fp32 / no L1 acc is the spill path, the same fp32 sum for any K blocking; see draft_fused.xmm_spill)
            logits = _DF.xmm_spill("draft_gate", tt_x, self._w, self.ckc, ttnn.float32, memory_config=mc)
        if logits is None:
            logits = ttnn.matmul(
                tt_x,
                self._w,
                compute_kernel_config=self.ckc,
                dtype=ttnn.float32,
                core_grid=ttnn.CoreGrid(y=1, x=4),
                memory_config=mc,
            )
        if _DF.flag("DSV41_DRAFT_ROUTER_PRE") and _DF.router_pre_ok(logits, self._zero, self._bias):
            score, rank = _DF.router_pre(
                logits, self._zero, self._bias, beta=1.0, threshold=20.0
            )  # the two adds below as one program
            ttnn.deallocate(logits)
        else:
            score = ttnn.add(logits, self._zero, input_tensor_a_activations=acts, memory_config=mc)
            ttnn.deallocate(logits)
            rank = ttnn.add(score, self._bias, memory_config=mc)
        if os.environ.get("DSV41_DRAFT_ROUTER", "fused") == "fused":
            # ONE JIT program (one scalar core per token row) = topk + one-hot select + normalise + layout chain (~13 ops), same maths as DSV41Gate._forward_fused
            from models.demos.blackhole.deepseek_v41_flash.tt.router_select import router_select

            w, idx = router_select(rank, score, k, 1e-20, self.scale / ROUTED_GAIN, idle=self.idle_arg())
            ttnn.deallocate(rank)
            ttnn.deallocate(score)
            return w, idx
        _, idx = ttnn.topk(rank, k=k, dim=-1, largest=True, sorted=True, memory_config=mc)
        ttnn.deallocate(rank)
        idxf = ttnn.typecast(idx, ttnn.float32, memory_config=mc)
        div_kw = dict(
            input_tensor_b_activations=[U(UT.ADD_UNARY_SFPU, 1e-20)],
            activations=[U(UT.MUL_UNARY_SFPU, self.scale / ROUTED_GAIN)],
            dtype=ttnn.bfloat16,
            memory_config=mc,
        )
        onehot = ttnn.eq(
            ttnn.permute(idxf, (0, 3, 2, 1), memory_config=mc), self._arange, memory_config=mc
        )  # [1,k,T,E]
        sel = ttnn.sum(
            ttnn.multiply(onehot, score, memory_config=mc), dim=-1, keepdim=True, memory_config=mc
        )  # [1,k,T,1]
        den = ttnn.sum(sel, dim=1, keepdim=True, memory_config=mc)
        w = ttnn.permute(ttnn.div(sel, den, **div_kw), (0, 3, 2, 1), memory_config=mc)  # [1,1,T,k]
        weights = ttnn.view(
            ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG), (T, 1, 1, k)
        )
        indices = ttnn.view(
            ttnn.to_layout(
                ttnn.typecast(idx, ttnn.uint16, memory_config=mc),
                ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            (T, 1, 1, k),
        )
        return weights, indices


class DraftMoEBlock:
    """``DSV41MoEBlock`` for 128 routed experts / top-3 (4 experts per chip), shared expert outside ``moe_compute``."""

    def __init__(self, md, weights, batch_per_device, topology=ttnn.Topology.Linear, buffers=None):
        from models.common.moe.tt_moe_decode import TTMoEDecode
        from models.common.moe.tt_moe_decode_config import TTMoEDecodeConfig
        from models.demos.blackhole.deepseek_v41_flash.tt.moe_block import clamp_text

        text = clamp_text(CONFIG_PATH.read_text(), "mtp")
        text = text.replace("batch_per_device: 4 ", f"batch_per_device: {batch_per_device} ", 1)
        text = text.replace("num_routed_experts: 384", f"num_routed_experts: {N_ROUTED}").replace(
            "select_experts_k: 6", f"select_experts_k: {TOPK}"
        )
        text = text.replace("num_shared_experts: 1", "num_shared_experts: 0").replace(
            "  shared_expert_ids_to_devices: fully_replicated\n", ""
        )
        cfg = TTMoEDecodeConfig.from_yaml(text, topology=topology)
        mesh_shape = tuple(md.shape)
        if cfg.mesh_shape != mesh_shape:
            cfg = cfg.with_mesh_shape(mesh_shape)
        if cfg.batch_per_device != batch_per_device:
            cfg = cfg.model_copy(update={"batch_per_device": batch_per_device})
        if cfg.num_fast_reduce_outputs == 1:
            cfg = cfg.model_copy(
                update={"reduce": cfg.reduce.model_copy(update={"output_memory_config": ttnn.DRAM_MEMORY_CONFIG})}
            )
        self.md, self.decode_config = md, cfg
        self.gate = DraftGate(md, weights["gate_weight"], weights["gate_bias"])
        dec_cls = TTMoEDecode
        if (
            os.environ.get("DSV41_DRAFT_MOE_TAIL", "0") == "1"
        ):  # fused tilize + fast_reduce tail (moe_tail.py) as in the 384-expert decode MoE (K = 3 here), T_d < 32 rows
            from models.demos.blackhole.deepseek_v41_flash.tt.moe_block import _TailDecode

            dec_cls = _TailDecode
        self.decode = dec_cls(
            mesh_device=md,
            config=cfg,
            torch_w0=weights["w0"],
            torch_w1=weights["w1"],
            torch_w2=weights["w2"],
            weight_cache_dir=weights.get("cache_dir"),
            buffers=buffers,
        )
        self.decode._mesh = md  # (_TailDecode.forward: the column tensor of the fused tail)

    def view_batch(self, batch_per_device, buffers=None):
        """DraftMoEBlock over the SAME expert weights / gate with batch_per_device = ``batch_per_device`` (own config + scratch buffers; the load-based decode buckets run the drafter for
        the first Ub users of every mesh row: T_d = 5 Ub rows). -> (view, buffers) (``buffers`` shared by the 3 stages of one view).
        """
        from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim

        from models.common.moe.tt_moe_decode import _TTMoEDecodeBuffers
        from models.common.moe.tt_moe_decode_config import TTMoEDecodeConfig
        from models.demos.blackhole.deepseek_v41_flash.tt.moe_block import clamp_text

        md = self.md
        text = clamp_text(CONFIG_PATH.read_text(), "mtp")
        text = text.replace("batch_per_device: 4 ", f"batch_per_device: {batch_per_device} ", 1)
        text = text.replace("num_routed_experts: 384", f"num_routed_experts: {N_ROUTED}").replace(
            "select_experts_k: 6", f"select_experts_k: {TOPK}"
        )
        text = text.replace("num_shared_experts: 1", "num_shared_experts: 0").replace(
            "  shared_expert_ids_to_devices: fully_replicated\n", ""
        )
        cfg = TTMoEDecodeConfig.from_yaml(text, topology=ttnn.Topology.Linear)
        if cfg.mesh_shape != tuple(md.shape):
            cfg = cfg.with_mesh_shape(tuple(md.shape))
        if cfg.batch_per_device != batch_per_device:
            cfg = cfg.model_copy(update={"batch_per_device": batch_per_device})
        if cfg.num_fast_reduce_outputs == 1:
            cfg = cfg.model_copy(
                update={"reduce": cfg.reduce.model_copy(update={"output_memory_config": ttnn.DRAM_MEMORY_CONFIG})}
            )
        if buffers is None:
            bd = cfg.buffers.model_dump()
            bd["compute_tilize_drain_core"] = ttnn.experimental.get_moe_tilize_drain_core(
                md,
                cfg.compute.output_height_shard_dim,
                auto_output_width_shard_dim(cfg.hidden_size),
                cfg.hidden_size,
                mux_core_range_set=cfg.compute.mux_core_range_set,
            )
            buffers = _TTMoEDecodeBuffers(md, **bd)
        dec = copy.copy(self.decode)  # shares expert_state, mesh handles, padding flags
        dec.config, dec.buffers = cfg, buffers
        v = copy.copy(self)
        v.decode, v.decode_config = dec, cfg
        return v, buffers

    def warmup(self):
        """Same L1 steering as ``DSV41MoEBlock.warmup`` (hole under the persistent allocations before the program's first compile)."""
        md = self.md
        nb = ttnn.get_memory_view(md, ttnn.BufferType.L1).num_banks
        tile_row = lambda n: ttnn.empty(
            [1, 1, 32, 32 * nb * n],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        _l1v(md, "    warmup: start")
        hole, fence = tile_row(int(os.environ.get("DSV41_HOLE_TILES", "16"))), tile_row(
            2
        )  # hole >> the small L1 outputs of moe_compute (they eat a 2 KB hole before the semaphore is created)
        _l1v(md, "    warmup: hole+fence alloc")
        ttnn.deallocate(hole)
        _l1v(md, "    warmup: hole freed")
        T, H = self.decode_config.batch_per_device, self.decode_config.hidden_size
        zeros = lambda shape, lay: ttnn.from_torch(
            torch.zeros(shape),
            device=md,
            dtype=ttnn.bfloat16,
            layout=lay,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        xg, xt = zeros([1, 1, T, H], ttnn.TILE_LAYOUT), zeros([T, 1, 1, H], ttnn.ROW_MAJOR_LAYOUT)
        _l1v(md, "    warmup: zeros uploaded")
        gw, gi = self.gate.forward(xg)
        _l1v(md, "    warmup: after gate")
        out = self.decode.forward(
            tt_x=xt,
            tt_scores=gw if gw.dtype == ttnn.bfloat16 else ttnn.typecast(gw, ttnn.bfloat16),
            tt_indices=gi,
            layer_id=0,
        )
        ttnn.synchronize_device(md)
        _l1v(md, "    warmup: after decode (out alive)")
        ttnn.deallocate(out)
        ttnn.deallocate(fence)
        _l1v(md, "    warmup: end")

    def can_fold(self):
        """True when ``forward(..., fold=partial)`` is supported (fused tail path, DSV41_DRAFT_MOE_TAIL=1)."""
        return hasattr(self.decode, "tail_ok") and self.decode.tail_ok()

    @property
    def supports_ft_defer(self):
        """DSV41_FUSE_TAIL_DRAFT_T=1: forward(..., ft_defer=True) may return a FusedPartial (the drafter's MoE tail joins the fused all-reduce)."""
        return _DF.flag("DSV41_FUSE_TAIL_DRAFT_T")

    def forward(self, tt_x_gate, tt_x_tokens, forced_routing=None, fold=None, ft_defer=False):
        pre = self.__dict__.pop("_fzd_wi", None)  # (DSV41_FZD_FFN: the router already ran beside the shared expert)
        w, idx = pre if pre is not None else self.gate.forward(tt_x_gate)
        if idx.dtype != ttnn.uint16:
            idx = ttnn.typecast(idx, ttnn.uint16)
        if idx.layout != ttnn.ROW_MAJOR_LAYOUT:
            idx = ttnn.to_layout(idx, ttnn.ROW_MAJOR_LAYOUT)
        if w.dtype != ttnn.bfloat16:
            w = ttnn.typecast(w, ttnn.bfloat16)
        if w.layout != ttnn.ROW_MAJOR_LAYOUT:
            w = ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT)
        if (
            fold is not None
        ):  # DSV41_DRAFT_SHARED_TP=1: this column's partial of the shared expert, added to the routed partial before the reduce_scatter
            self.decode.fold = fold
        if ft_defer:
            self.decode.ft_defer = True
        try:
            return self.decode.forward(tt_x=tt_x_tokens, tt_scores=w, tt_indices=idx, layer_id=0)
        finally:
            if fold is not None:
                self.decode.fold = None
            if ft_defer:
                self.decode.ft_defer = False


def _ucfg_rows(T):
    return ttnn.create_sharded_memory_config(
        shape=(PAD_HEADS, HEAD_DIM),
        core_grid=ttnn.num_cores_to_corerangeset(T, ttnn.CoreCoord(8, 8), row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


class DraftLayer(DSV41Layer):
    """One DSpark stage: ``DSV41Layer.forward`` (mHC, attention, MoE, shared expert) with the draft attention and the 128-expert MoE."""

    def forward(self, *args, **kwargs):
        with _FZD.stage():
            return super().forward(*args, **kwargs)

    def fzd_ffn_front(self, h):
        """DSV41_FZD_FFN: the shared-expert partial, with the router's (w, idx) left for this stage's MoE forward; None = stock path"""
        r = _FZD.ffn_front(self.shared_tp, self.moe, h)
        if r is None:
            return None
        part, self.moe._fzd_wi = r
        return part

    def view_users(self, attention_view, moe_view, T_d):
        """The same stage (weights, mHC, shared expert) for T_d = 5 Ub draft rows: its own attention view and MoE view (batch T_d)."""
        v = copy.copy(self)
        v.T, v.attention, v.moe = T_d, attention_view, moe_view
        return v

    def __init__(
        self, md, mesh_config, ccl, attention, norms, mhc_params, moe_weights, users_rows, eps=1e-20, moe_buffers=None
    ):
        self.mesh_device, self.mesh_config, self.ccl = md, mesh_config, ccl
        self.T, self.eps, self.debug = users_rows, eps, None
        self.attention = attention
        _l1v(md, "  layer: start")
        self.mhc_attn = DSV41MHC(md, *mhc_params["attn"])
        self.mhc_ffn = DSV41MHC(md, *mhc_params["ffn"])
        self.mhc_ffn.fzd_lane = (
            True  # DSV41_FZD_LANE: the attention-side expand fused into this front (mhc_lane, bit-identical)
        )
        _l1v(md, "  layer: after mhc x2")
        # drafter-scoped mHC switches (the global DSV41_MHC_PRE16 / DSV41_MHC_X2LITE also change the verify layers): fused mixes+collapse+norm front at T_d = 9..16, lite x2 write
        pre_max = int(
            os.environ.get(
                "DSV41_DRAFT_MHC_PRE_MAX", "16" if os.environ.get("DSV41_DRAFT_MHC_PRE16", "0") == "1" else "0"
            )
        )
        if pre_max:
            self.mhc_attn.pre_max = self.mhc_ffn.pre_max = pre_max
        self.x2lite = os.environ.get("DSV41_DRAFT_X2LITE", "0") == "1"
        # DSV41_DRAFT_STREAM_BF16=1 (numerics-changing): the drafter's residual stream is rounded to bf16 after every hc_post (the bf16 reference / GPU model), the verify stream stays fp32
        self.stream_bf16 = os.environ.get("DSV41_DRAFT_STREAM_BF16", "0") == "1"
        self.moe = DraftMoEBlock(md, moe_weights, users_rows, buffers=moe_buffers)
        _l1v(md, "  layer: after moe block ctor")
        self.moe.warmup()
        _l1v(md, "  layer: after moe warmup")
        w0, w1, w2 = moe_weights["shared"]
        self.shared = DSV41SharedExpert(
            md, w0, w1, w2, dtype=ttnn.bfloat16 if os.environ.get("DSV41_DRAFT_SHARED_DT") == "bf16" else ttnn.bfloat8_b
        )  # DSV41_DRAFT_SHARED_DT=bf16: numerics probe
        self.shared_tp = None
        if (
            os.environ.get("DSV41_DRAFT_SHARED_TP", "0") == "1"
            and self.moe.can_fold()
            and os.environ.get("DSV41_DRAFT_SHARED_DT") != "bf16"
        ):  # the column-sharded shared expert of the verify layers (tt/shared_expert_tp.py), folded into the draft MoE's tail: 3 x ~100 us of replicated linears per round -> ~3 x 27 us
            from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert_tp import DSV41SharedExpertColTP

            self.shared_tp = DSV41SharedExpertColTP(md, w0, w1, w2)
        _l1v(md, "  layer: after shared expert")
        up = lambda t: ttnn.from_torch(
            t.reshape(1, 1, 1, -1).float(),
            device=md,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        self.attn_norm_w, self.ffn_norm_w = up(norms["attn_norm"]), up(norms["ffn_norm"])


# ---------------------------------------------------------------------------------------------------- attention
class DraftAttention(_PagedMixin, DSV41Attention):
    """DSparkAttention: queries/K/V of the 5 draft rows (T_d rows) + the ring of ``main_kv``; one non-causal paged SDPA over [ring | block slots]."""

    def __init__(self, md, mesh_config, ccl, w, freqs_cis, users_per_row, n):
        T_d = BLOCK * users_per_row
        super().__init__(md, mesh_config, ccl, w, freqs_cis, users_per_row=T_d, max_seq=32)
        self.U, self.n = users_per_row, n
        self.page, self.ppu = L_D, 1
        U = users_per_row
        mk = lambda per_dev: ttnn.from_torch(
            per_dev.repeat(self.rows, 1).to(torch.int32),
            device=md,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
        )
        self.pt = mk(torch.arange(U).repeat(BLOCK).reshape(T_d, 1))  # draft rows i*U+u -> page u
        self._mk_pt = mk
        self.pt_v = mk(torch.arange(U).repeat_interleave(n).reshape(U * n, 1))  # verify rows u*n+j -> page u
        self.cache = self._up(torch.zeros(U, 1, L_D, HEAD_DIM))
        # row-masked block-slot indices: call i writes the rows of block index i (rows i*U .. i*U+U-1) at slot RING + i
        blk = []
        for i in range(BLOCK):
            idx = torch.full((T_d,), -1, dtype=torch.int32)
            idx[i * U : (i + 1) * U] = RING + i
            blk.append(
                ttnn.from_torch(
                    idx.repeat(self.rows),
                    device=md,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(self.rows, self.cols)),
                )
            )
        self.blk_idx = blk
        self._k_chunk = 64

    def view_users(self, Ub):
        """Shallow copy for the first Ub users of every mesh row (load-based decode bucket): SAME ring cache (one page per user: the smaller page tables address the pages u < Ub) and weights;
        own T-dependent state (T_d = 5 Ub rows: page tables, block-slot indices, the sharded-memory config of the rows).
        """
        v = copy.copy(self)
        T_d = BLOCK * Ub
        v.T, v.U = T_d, Ub
        v._ucfg = _ucfg_rows(T_d)
        v.pt = self._mk_pt(torch.arange(Ub).repeat(BLOCK).reshape(T_d, 1))
        v.pt_v = self._mk_pt(torch.arange(Ub).repeat_interleave(self.n).reshape(Ub * self.n, 1))
        blk = []
        for i in range(BLOCK):
            idx = torch.full((T_d,), -1, dtype=torch.int32)
            idx[i * Ub : (i + 1) * Ub] = RING + i
            blk.append(
                ttnn.from_torch(
                    idx.repeat(self.rows),
                    device=self.mesh_device,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(
                        self.mesh_device, dims=(0, None), mesh_shape=(self.rows, self.cols)
                    ),
                )
            )
        v.blk_idx = blk
        return v

    def view_n(self, n):
        """Shallow copy for another verify block size n: SAME ring cache / weights, own verify-row page table."""
        v = copy.copy(self)
        v.n = n
        v.pt_v = self._mk_pt(torch.arange(self.U).repeat_interleave(n).reshape(self.U * n, 1))
        return v

    def seed_ring(self, ring, S):
        """ring [rows*U, 128, 512] reference window cache (slot = pos % 128) after S prefilled positions -> paged cache slots pos % RING."""
        full = torch.zeros(ring.shape[0], L_D, HEAD_DIM)
        for y in range(max(0, S - WINDOW), S):
            full[:, y % RING] = ring[:, y % WINDOW]
        self._seed_cache(full)

    def write_main_rows(self, kv_rows, idx_j):
        """kv_rows [1,T_v,32,512] L1 sharded (row 0 = RoPE'd main_kv of verify row t); idx_j: per block index j an int32 [T_v] slot tensor (-1 = skip)."""
        for idx in idx_j:
            ttnn.experimental.paged_update_cache(self.cache, kv_rows, update_idxs_tensor=idx, page_table=self.pt_v)

    def _qkv_post(self, x, st):
        """DSV41_DRAFT_QKPOST=1: ``_qkv`` with the slice + q / kv rms_norm as ``qk_norm`` and concat + create_heads + RoPE as ``qk_heads``
        (both bit-equal to the op chains they replace) -> (q_rot [1,T,9,512] DRAM, the same rows L1 height-sharded for the cache writes).
        """
        from models.demos.blackhole.deepseek_v41_flash.tt.attn_pre import qk_heads
        from models.demos.blackhole.deepseek_v41_flash.tt.qk_norm import qk_norm

        T = self.T
        y = self._lin(x, self.wqkv, "QKV")
        qr, kvn = qk_norm(y, self.qk_gamma, T, self.eps)
        ttnn.deallocate(y)
        q = self._lin(qr, self.wq_b, "QB")
        ttnn.deallocate(qr)
        q_rot = qk_heads(kvn, q, st["Ch"], st["Sh"], T)
        ttnn.deallocate(kvn)
        ttnn.deallocate(q)
        return q_rot, (None if _DF.flag("DSV41_DRAFT_KVW") else ttnn.to_memory_config(q_rot, self._ucfg))

    def _finish_post(self, o, st):
        """DSV41_DRAFT_POSTFUSE=1: ``_finish`` with the inverse RoPE and the head concat as ONE program (draft_fused.post_concat_tiles)."""
        T = self.T
        c = _DF.post_concat_tiles(o, st["Ch"], st["nSh"], T, NH)
        ttnn.deallocate(o)
        part = _FZD.wo_pair(self, c)
        if part is None:
            part = self._lin(self._lin(c, self.wo_a, "OA"), self.wo_b, "OB")
        if getattr(
            self, "_ft_defer", False
        ):  # the layer fuses the all-reduce with the mHC post (DSV41_FUSE_TAIL_DRAFT_T=1)
            self._ft_defer = False
            from models.demos.blackhole.deepseek_v41_flash.tt import fuse_tail_ar as _FT

            if _FT.applies(self.mesh_device, T, part):
                return _FT.FusedPartial(part)
        out = self.mesh_config.allreduce(part, self.ccl, axis=1)
        return ttnn.reshape(out, (1, 1, T, 5120), (1, 1, 32, 5120))

    def forward(self, x, st):
        if _DF.flag("DSV41_DRAFT_QKPOST") and hasattr(self, "qk_gamma") and self.T <= 32:
            q, kv = self._qkv_post(x, st)
            k = None
        else:
            q, kv, k = self._qkv(x, st)
        if _DF.flag("DSV41_DRAFT_KVW"):
            U = self.U
            _DF.kv_rows_write(
                self.cache, q, self.blk_idx, self.pt, [[i * U + u for i in range(BLOCK)] for u in range(U)]
            )
        else:
            for idx in self.blk_idx:
                ttnn.experimental.paged_update_cache(self.cache, kv, update_idxs_tensor=idx, page_table=self.pt)
        if kv is not None:
            ttnn.deallocate(kv)
        if k is not None:
            ttnn.deallocate(k)
        o = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q,
            self.cache,
            self.cache,
            page_table_tensor=self.pt,
            is_causal=False,
            attn_mask=st["mask"],
            attention_sink=self.sinks,
            scale=self.scale,
            program_config=self._sdpa_cfg(self._k_chunk),
            compute_kernel_config=self.ckc_sdpa,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if (
            _DF.flag("DSV41_DRAFT_POSTFUSE")
            and self.T <= 32
            and o.layout == ttnn.TILE_LAYOUT
            and not self._skin_on()
            and (not getattr(self, "_ft_defer", False) or _DF.flag("DSV41_FUSE_TAIL_DRAFT_T"))
        ):  # (the skinny wo_a / wo_b and fused-tail branches of the stock _finish keep the stock glue)
            return self._finish_post(o, st)
        return self._finish(o, st)


def draft_mask(P):
    """[P, L_D] frontier mask of the draft block: row f opens the ring slots of positions f-WINDOW+1..f (slot = pos % RING, positions >= 0) and the BLOCK block slots.
    Vectorised form of the per-position loop (identical values; the loop took ~13 min of host time at a 1M build)."""
    f = torch.arange(P).reshape(P, 1)
    d = (f - torch.arange(RING).reshape(1, RING)) % RING
    mask = torch.full((P, L_D), -1e9)
    mask[:, :RING] = torch.where((d <= WINDOW - 1) & (f - d >= 0), 0.0, -1e9)
    mask[:, RING : RING + BLOCK] = 0.0
    return mask


class DraftState:
    """Position tables of the drafter: RoPE rows (plain RoPE, theta 10000), ring slot of a verify position, frontier mask of the draft block."""

    def __init__(self, md, attn, U, n, max_pos=256, share_rope=None):
        """``share_rope``: the step-state tables ``{"C", "S"}`` of the decode model's window-only layers (plain RoPE, theta 10000: the drafter's ``rope_freqs(0, max_pos)``), same ``max_pos``: used
        instead of two more [max_pos, 512] bf16 tables (replicated on every device: 2 KiB / position); the negated sine is taken from the gathered rows (no third table).
        """
        self.md, self.U, self.n = md, U, n
        self.T_d, self.T_v = BLOCK * U, U * n
        self.attn = attn
        P = max_pos
        pos = torch.arange(P)
        rep = ttnn.ReplicateTensorToMesh(md)
        up = lambda t: ttnn.from_torch(
            t.to(torch.bfloat16).contiguous(),
            device=md,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self.t = {"ring": up((pos % RING).reshape(P, 1) * torch.ones(1, 32))}
        self.rope = None
        if (
            share_rope is not None and getattr(share_rope, "rope", None) is not None
        ):  # compact tables of the decode model's window kind (tt/rope_compact.py)
            self.rope = share_rope.rope
        elif share_rope is not None:
            self.t["C"], self.t["S"] = share_rope.t["C"], share_rope.t["S"]
        else:
            c, s = attn._rope_inputs(pos)
            if compact_enabled():
                self.rope = CompactRope(md, c, s)
            else:
                self.t["C"], self.t["S"] = up(c), up(s)
        self.t["mask"] = up(draft_mask(P))
        fl = lambda v, T: ttnn.from_torch(
            v.float().reshape(1, 1, 1, T),
            device=md,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self.off_d = fl(torch.arange(self.T_d) // U + 1, self.T_d)  # query position = f + 1 + i
        self._fl = fl
        self._fl_n = lambda n_, T_: ttnn.from_torch(  # [1,1,n,T]: row j = (row index % n == j)
            torch.stack([(torch.arange(T_) % n_ == j) for j in range(n_)]).float().reshape(1, 1, n_, T_),
            device=md,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        self.jmask = [fl((torch.arange(self.T_v) % n == j), self.T_v) for j in range(n)]
        self.jmask_all = self._fl_n(n, self.T_v)

    def view_users(self, Ub, attn):
        """Shallow copy for Ub users per mesh row (position tables shared; own row-count dependent vectors)."""
        v = copy.copy(self)
        v.U, v.attn = Ub, attn
        v.T_d, v.T_v = BLOCK * Ub, Ub * self.n
        v.off_d = self._fl(torch.arange(v.T_d) // Ub + 1, v.T_d)
        v.jmask = [self._fl((torch.arange(v.T_v) % self.n == j), v.T_v) for j in range(self.n)]
        v.jmask_all = self._fl_n(self.n, v.T_v)
        return v

    def view_n(self, n):
        """Shallow copy for another verify block size n (position tables shared, own per-j masks)."""
        v = copy.copy(self)
        v.n, v.T_v = n, self.U * n
        v.jmask = [self._fl((torch.arange(v.T_v) % n == j), v.T_v) for j in range(n)]
        v.jmask_all = self._fl_n(n, v.T_v)
        return v

    def _rows(self, name, idx, shape):
        if self.rope is not None and name in ("C", "S"):
            return self.rope.gather(name, idx, shape)
        return ttnn.to_layout(
            ttnn.reshape(ttnn.embedding(idx, self.t[name], layout=ttnn.ROW_MAJOR_LAYOUT), shape), ttnn.TILE_LAYOUT
        )

    def _gather(self, pos, T):
        idx = ttnn.typecast(ttnn.reshape(pos, [T, 1]), ttnn.uint32)
        if self.rope is not None:  # compact tables: one lookup for cos and sin
            ((c, sn),) = self.rope.lookup([idx])
            sh = self.rope.full("S", sn, [1, T, 1, HEAD_DIM])
            return {"Ch": self.rope.full("C", c, [1, T, 1, HEAD_DIM]), "Sh": sh, "nSh": ttnn.neg(sh)}, idx
        sh = self._rows("S", idx, [1, T, 1, HEAD_DIM])
        return {"Ch": self._rows("C", idx, [1, T, 1, HEAD_DIM]), "Sh": sh, "nSh": ttnn.neg(sh)}, idx

    def build_both(self, pos_v, f_rows):
        """``build_verify(pos_v)`` and ``build_draft(f_rows)`` with ONE batched compact-RoPE lookup for the two position sets (a column-sharded table costs ~100 us per lookup:
        gather + all-gather + sum). -> (st_v, st_d); identical tensors to the two separate calls."""
        if self.rope is None:
            return self.build_verify(pos_v), self.build_draft(f_rows)
        Tv, Td = self.T_v, self.T_d
        if _DF.flag("DSV41_DRAFT_STATEFUSE") and not self.rope.sharded:
            return _DF.draft_state(
                self.rope.t["C"], self.rope.t["S"], self.t["mask"], pos_v, f_rows, self.U, self.n, NH, RING
            )
        q = self._draft_pos(f_rows)
        idx_v = ttnn.typecast(ttnn.reshape(pos_v, [Tv, 1]), ttnn.uint32)
        idx_d = ttnn.typecast(ttnn.reshape(q, [Td, 1]), ttnn.uint32)
        if _DF.flag("DSV41_DRAFT_ROPEROWS") and not self.rope.sharded:
            st = [
                dict(zip(("Ch", "Sh", "nSh"), o))
                for o in _DF.rope_rows(self.rope.t["C"], self.rope.t["S"], [idx_v, idx_d])
            ]
            return self._finish_verify(st[0], idx_v), self._finish_draft(st[1], f_rows)
        (cv, sv), (cd, sd) = self.rope.lookup([idx_v, idx_d])
        st = []
        for T, c, sn in ((Tv, cv, sv), (Td, cd, sd)):
            sh = self.rope.full("S", sn, [1, T, 1, HEAD_DIM])
            st.append({"Ch": self.rope.full("C", c, [1, T, 1, HEAD_DIM]), "Sh": sh, "nSh": ttnn.neg(sh)})
        return self._finish_verify(st[0], idx_v), self._finish_draft(st[1], f_rows)

    def _draft_pos(self, f_rows):
        T = self.T_d
        ftile = ttnn.typecast(ttnn.to_layout(ttnn.reshape(f_rows, [1, 1, 1, T]), ttnn.TILE_LAYOUT), ttnn.float32)
        return ttnn.reshape(
            ttnn.to_layout(ttnn.typecast(ttnn.add(ftile, self.off_d), ttnn.int32), ttnn.ROW_MAJOR_LAYOUT), [T]
        )

    def _finish_draft(self, st, f_rows):
        T = self.T_d
        fidx = ttnn.typecast(ttnn.reshape(f_rows, [T, 1]), ttnn.uint32)
        m = self._rows("mask", fidx, [T, 1, 1, L_D])
        st["mask"] = ttnn.repeat(m, [1, 1, NH, 1])
        return st

    def build_draft(self, f_rows):
        """f_rows: int32 [T_d] row-major, the frontier position (position of the last verified input token) of every draft row's user."""
        T = self.T_d
        q = self._draft_pos(f_rows)
        st, _ = self._gather(q, T)
        return self._finish_draft(st, f_rows)

    def _i32_rows(self, e, T):
        v = ttnn.to_layout(ttnn.slice(e, [0, 0, 0], [T, 1, 1]), ttnn.TILE_LAYOUT)
        return ttnn.reshape(ttnn.to_layout(ttnn.typecast(v, ttnn.int32), ttnn.ROW_MAJOR_LAYOUT), [T])

    def build_verify(self, pos_v):
        """pos_v: int32 [T_v] row-major (position of every verify row) -> RoPE rows + the per-j ring slot indices (``paged_update_cache`` RMWs whole
        tiles: rows of one user must write in separate calls, the others skip with -1)."""
        st, idx = self._gather(pos_v, self.T_v)
        return self._finish_verify(st, idx)

    def _finish_verify(self, st, idx):
        T = self.T_v
        slot = self._i32_rows(ttnn.embedding(idx, self.t["ring"], layout=ttnn.ROW_MAJOR_LAYOUT), T)
        f1 = ttnn.add(
            ttnn.typecast(ttnn.to_layout(ttnn.reshape(slot, [1, 1, 1, T]), ttnn.TILE_LAYOUT), ttnn.float32), 1.0
        )
        if os.environ.get("DSV41_DRAFT_RINGJ_VEC", "0") == "1":
            # all n slot-index vectors in one multiply / subtract / typecast / untilize (bit-identical: the same integer-valued fp32 arithmetic), then n row slices
            ii = ttnn.to_layout(
                ttnn.typecast(ttnn.subtract(ttnn.multiply(f1, self.jmask_all), 1.0), ttnn.int32), ttnn.ROW_MAJOR_LAYOUT
            )  # [1,1,n,T]
            st["ring_j"] = [ttnn.reshape(ttnn.slice(ii, [0, 0, j, 0], [1, 1, j + 1, T]), [T]) for j in range(self.n)]
            return st
        st["ring_j"] = [
            ttnn.reshape(
                ttnn.to_layout(
                    ttnn.typecast(ttnn.subtract(ttnn.multiply(f1, self.jmask[j]), 1.0), ttnn.int32),
                    ttnn.ROW_MAJOR_LAYOUT,
                ),
                [T],
            )
            for j in range(self.n)
        ]
        return st


# ---------------------------------------------------------------------------------------------------- the drafter
class DSparkDrafter:
    def __init__(
        self,
        md,
        mesh_config,
        ccl,
        stage_w,
        embed_weight,
        head,
        users_per_row=4,
        n=2,
        bfp8_main=True,
        max_pos=256,
        share_rope=None,
    ):
        """stage_w: [load_mtp_stage(0), (1), (2)]; embed_weight: the backbone's device embedding table [vocab, 5120] (bf16 row-major, replicated);
        head: the backbone's ``DSV41DeviceHead`` (tied LM head weight + sampling); n = verify rows per user (1 + k)."""
        self.md, self.mesh_config, self.ccl, self.head = md, mesh_config, ccl, head
        self.rows, self.cols = tuple(md.shape)
        self.U, self.n = users_per_row, n
        self.T_d, self.T_v = BLOCK * users_per_row, users_per_row * n
        U, T_d, T_v = self.U, self.T_d, self.T_v
        rep = ttnn.ReplicateTensorToMesh(md)
        up = lambda t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT, mapper=None: ttnn.from_torch(
            t.contiguous(),
            device=md,
            dtype=dt,
            layout=lay,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper or rep,
        )
        self._up = up
        freqs = rope_freqs(0, max_pos)
        _l1v(md, "drafter init start")
        # DSV41_DRAFT_ATTN_WDT=bf16 (numerics probe, default off): the attention weights of the 3 stages in bf16 instead of bfp8 (the verify layers keep DSV41_ATTN_WDT)
        _wd = os.environ.get("DSV41_DRAFT_ATTN_WDT")
        _old = os.environ.get("DSV41_ATTN_WDT")
        if _wd:
            os.environ["DSV41_ATTN_WDT"] = _wd
        try:
            self.attn = [DraftAttention(md, mesh_config, ccl, w["attn"], freqs, U, n) for w in stage_w]
        finally:
            if _wd:
                if _old is None:
                    os.environ.pop("DSV41_ATTN_WDT", None)
                else:
                    os.environ["DSV41_ATTN_WDT"] = _old
        _l1v(md, "after attn x3")
        self.state = DraftState(md, self.attn[0], U, n, max_pos=max_pos, share_rope=share_rope)
        _l1v(md, "after state")
        self.layers, bufs = [], None
        for a, w in zip(self.attn, stage_w):
            layer = DraftLayer(md, mesh_config, ccl, a, w["norms"], w["mhc"], w["moe"], T_d, moe_buffers=bufs)
            if bufs is None:
                bufs = layer.moe.decode.buffers
            layer.mhc_pool_tag = "mtp"
            self.layers.append(layer)
            _l1v(md, f"after layer {len(self.layers) - 1} init")
        w0 = stage_w[0]
        wdt = (
            ttnn.bfloat8_b if (bfp8_main and os.environ.get("DSV41_DRAFT_MAIN_BF16", "0") != "1") else ttnn.bfloat16
        )  # DSV41_DRAFT_MAIN_BF16=1: numerics probe
        self.main_proj_sh = None
        if os.environ.get("DSV41_DRAFT_MAINPROJ_SHARD", "0") == "1":
            self.main_proj = None
            self.main_proj_sh = up(
                w0["main_proj"].T.reshape(1, 1, 3 * 5120, 5120),
                wdt,
                mapper=ttnn.ShardTensor2dMesh(md, dims=(None, 3), mesh_shape=(self.rows, self.cols)),
            )
        else:
            self.main_proj = up(w0["main_proj"].T.reshape(1, 1, 3 * 5120, 5120), wdt)
        self.main_norm = up(w0["main_norm"].reshape(1, 1, 1, 5120))
        self.wkv_cat = up(
            torch.cat([w["attn"]["wkv"].T for w in stage_w], dim=1).reshape(1, 1, 5120, 3 * HEAD_DIM), wdt
        )
        self.ckc = ttnn.init_device_compute_kernel_config(
            md.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        w2 = stage_w[2]
        self.norm_w = up(w2["norm"].reshape(1, 1, 1, 5120))
        self.embed_w = embed_weight
        self.embed_m = up(w2["markov_embed"], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)  # [129280, 256]
        self.head_m = up(
            w2["markov_head"].T.reshape(1, 1, 256, -1),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            ttnn.ShardTensor2dMesh(md, dims=(None, 3), mesh_shape=(self.rows, self.cols)),
        )  # vocab-sharded over the columns
        # DSV41_DRAFT_HEAD_BF16=1 (default off, numerics-changing, +88 MB per device): the draft logits come from a bf16 copy of the LM head instead of the shared bfp8 one (the verify head is unchanged)
        self.head_w_d = None
        bg = os.environ.get(
            "DSV41_DRAFT_BIAS_GRID", ""
        )  # "YxX": core grid of the markov-bias matmul (default: the matmul picks; bit-identical, K = 256 is not split)
        self._bias_kw = {"core_grid": ttnn.CoreGrid(y=int(bg.split("x")[0]), x=int(bg.split("x")[1]))} if bg else {}
        if os.environ.get("DSV41_DRAFT_HEAD_BF16", "0") == "1":
            hw = _Shards().get("head.weight")  # [V, 5120] bf16
            self.head_w_d = ttnn.from_torch(
                hw.t().contiguous().reshape(1, 1, hw.shape[1], hw.shape[0]).to(torch.bfloat16),
                device=md,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(None, 3), mesh_shape=(self.rows, self.cols)),
            )
        cw = w2["conf"].reshape(-1)  # [5376] = [x (5120) | markov_embed (256)]
        pad = lambda v: torch.nn.functional.pad(v.reshape(-1, 1), (0, 31))
        self.conf_x, self.conf_m = up(pad(cw[:5120]).reshape(1, 1, 5120, 32), ttnn.float32), up(
            pad(cw[5120:]).reshape(1, 1, 256, 32), ttnn.float32
        )
        self.pre0 = up(torch.tensor([1.0, 0, 0, 0]).repeat(T_d, 1, 1, 1), ttnn.float32)
        # T_d = 5..7 rows (B=4: one user per mesh row): the 3 stages keep the stream padded to Tp = 8 rows (the mHC kernels' row count), see DSV41Layer.forward
        self.Tp = _odd_t(T_d) if os.environ.get("DSV41_DRAFT_KEEP_PAD", "1") == "1" else None
        if self.Tp:
            Tp = self.Tp
            self.pre0p = up(torch.tensor([1.0, 0, 0, 0]).repeat(Tp, 1, 1, 1), ttnn.float32)
            self.tok_pad = ttnn.from_torch(
                torch.full((Tp - T_d, 1), NOISE_ID, dtype=torch.int32),
                device=md,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=rep,
            )
            self.me_pad = up(torch.zeros(1, 1, Tp - T_d, 256), ttnn.float32)
            self.me_pad_rm = up(torch.zeros(1, 1, Tp - T_d, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        self.ucfg_v = ttnn.create_sharded_memory_config(
            shape=(32, HEAD_DIM),
            core_grid=ttnn.num_cores_to_corerangeset(T_v, ttnn.CoreCoord(8, 8), row_wise=True),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    def _wkv(self, main_x):
        """main_x [1,1,T,5120] bf16 -> the kv rows of the 3 stages [1,1,T,1536] bf16. DSV41_XMM_WKV=1 (default off, bit-identical): the exact
        skinny matmul over all 48 column tiles (HiFi4 / fp32 / no L1 acc = the spill path, see draft_fused.xmm_spill).
        """
        if _DF.flag("DSV41_XMM_WKV"):
            o = _DF.xmm_spill("draft_wkv", main_x, self.wkv_cat, self.ckc, ttnn.bfloat16)
            if o is not None:
                return o
        return ttnn.matmul(
            main_x, self.wkv_cat, compute_kernel_config=self.ckc, core_grid=ttnn.CoreGrid(y=2, x=8), dtype=ttnn.bfloat16
        )

    def _main_proj(self, hidden):
        """main_proj of the verify taps [1,1,M,15360] -> [1,1,M,5120] bf16. DSV41_DRAFT_MAINPROJ_SHARD=1: the 84 MB weight is split over the 8 mesh columns (10.5 MB per device) and the
        [M,640] slices are all-gathered (the replicated matmul reads all 84 MB on every device)."""
        if self.main_proj_sh is None:
            return ttnn.matmul(
                hidden,
                self.main_proj,
                compute_kernel_config=self.ckc,
                core_grid=ttnn.CoreGrid(y=8, x=8),
                dtype=ttnn.bfloat16,
            )
        gy, gx = (int(v) for v in os.environ.get("DSV41_DRAFT_MP_GRID", "2x10").split("x"))
        part = ttnn.matmul(
            hidden,
            self.main_proj_sh,
            compute_kernel_config=self.ckc,
            core_grid=ttnn.CoreGrid(y=gy, x=gx),
            dtype=ttnn.bfloat16,
        )
        return self.mesh_config.allgather(part, self.ccl, axis=1, dim=3)

    def seed_from_taps(self, hidden, pos, perm, keep):
        """Seed the rings of this drafter (U users per mesh row) from the prefill taps (tt/prefill_taps.py) instead of a replay of the prompt tail through the verify trace.
        ``hidden`` [1,1,M,15360] bf16 tile, M = TAP_ROWS * U, user-major rows (``u * 128 + slot``): the concat of the stream means at the input of layers 37 / 38 / 39 of the position held by
        (user u, stash slot); ``pos`` int32 [M] row-major: that position (RoPE row); ``perm`` bf16 [U,1,L_D,128]: 1 at [u, ring slot (position % 160), stash slot] of every row to write, 0 elsewhere;
        ``keep`` bf16 [U,1,L_D,512]: 0 on the ring slots written, 1 elsewhere. The same maths as ``write_main`` over all rows at once (main_proj, norm, wkv, kv_norm, RoPE), then the rows are
        moved to their ring slots with ONE selection matmul per stage (exact: every output row has at most one non-zero term) and merged into the cache in place.
        """
        M, U = int(hidden.shape[2]), self.U
        mp = self._main_proj(hidden)
        main_x = ttnn.rms_norm(mp, weight=self.main_norm, epsilon=1e-20)
        kvc = self._wkv(main_x)
        ttnn.deallocate(mp)
        ttnn.deallocate(main_x)
        st = self.state
        idx = ttnn.typecast(ttnn.reshape(pos, [M, 1]), ttnn.uint32)
        C, S = st._rows("C", idx, [1, 1, M, HEAD_DIM]), st._rows("S", idx, [1, 1, M, HEAD_DIM])
        for s, a in enumerate(self.attn):
            kv = ttnn.rms_norm(
                ttnn.slice(kvc, [0, 0, 0, s * HEAD_DIM], [1, 1, M, (s + 1) * HEAD_DIM]), weight=a.kv_norm, epsilon=1e-20
            )
            kv = ttnn.addcmul(
                ttnn.multiply(kv, C), a._lin(kv, a.Pf, "SWO"), S
            )  # RoPE of the rows (same maths as ``_rope_heads``)
            new = ttnn.matmul(
                perm, ttnn.reshape(kv, [U, 1, M // U, HEAD_DIM]), compute_kernel_config=self.ckc, dtype=ttnn.bfloat16
            )
            ttnn.copy(ttnn.add(ttnn.multiply(a.cache, keep), new), a.cache)
            ttnn.deallocate(new)
        ttnn.deallocate(kvc)

    def view_users(self, Ub):
        """The same drafter (weights, rings) for the first Ub < U users of every mesh row (the load-based decode buckets, tt/spec_model.py ``Ub``): T_d = 5 Ub draft rows, T_v = Ub n verify rows,
        own T-dependent state (attention page tables, position vectors, MoE views with batch T_d and their scratch buffers, the pad / noise rows). The ring caches are SHARED (one page per user),
        so the rings seeded through the full drafter serve the users u < Ub with no copy."""
        if Ub == self.U:
            return self
        assert 1 <= Ub < self.U
        v = copy.copy(self)
        v.U = Ub
        v.T_d, v.T_v = BLOCK * Ub, Ub * self.n
        T_d, T_v = v.T_d, v.T_v
        _vd = (
            lambda tag: print(  # DSV41_MEMLOG=1: DRAM per bank after each part of the view
                f"DRAFTVIEW Ub={Ub} {tag}: {ttnn.get_memory_view(self.md, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank / 2**20:.2f} MiB/bank",
                flush=True,
            )
            if os.environ.get("DSV41_MEMLOG") == "1"
            else None
        )
        _vd("start")
        v.attn = [a.view_users(Ub) for a in self.attn]
        _vd("attn views")
        v.state = self.state.view_users(Ub, v.attn[0])
        _vd("state")
        v.layers, bufs = [], None
        for layer, a in zip(self.layers, v.attn):
            mv, bufs = layer.moe.view_batch(T_d, bufs)
            _vd("moe view_batch")
            lv = layer.view_users(a, mv, T_d)
            if not v.layers:
                lv.moe.warmup()  # compile pass of the new batch with the L1 hole, before any trace exists
                _vd("moe warmup")
            v.layers.append(lv)
        _vd("layers")
        up = self._up
        v.pre0 = up(torch.tensor([1.0, 0, 0, 0]).repeat(T_d, 1, 1, 1), ttnn.float32)
        v.Tp = _odd_t(T_d) if os.environ.get("DSV41_DRAFT_KEEP_PAD", "1") == "1" else None
        if v.Tp:
            Tp = v.Tp
            rep_ = ttnn.ReplicateTensorToMesh(self.md)
            v.pre0p = up(torch.tensor([1.0, 0, 0, 0]).repeat(Tp, 1, 1, 1), ttnn.float32)
            v.tok_pad = ttnn.from_torch(
                torch.full((Tp - T_d, 1), NOISE_ID, dtype=torch.int32),
                device=self.md,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=rep_,
            )
            v.me_pad = up(torch.zeros(1, 1, Tp - T_d, 256), ttnn.float32)
            v.me_pad_rm = up(torch.zeros(1, 1, Tp - T_d, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        v.ucfg_v = ttnn.create_sharded_memory_config(
            shape=(32, HEAD_DIM),
            core_grid=ttnn.num_cores_to_corerangeset(T_v, ttnn.CoreCoord(8, 8), row_wise=True),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        v._noise = None
        v._pending_d = None
        v.conf_q = None
        return v

    def view_n(self, n):
        """The same drafter (weights, rings, MoE buffers) for ANOTHER verify block size n (rows U*n): used by the adaptive-length spec runners that share one drafter."""
        if n == self.n:
            return self
        v = copy.copy(self)
        v.n, v.T_v = n, self.U * n
        v.attn = [a.view_n(n) for a in self.attn]
        v.state = self.state.view_n(n)
        v.ucfg_v = ttnn.create_sharded_memory_config(
            shape=(32, HEAD_DIM),
            core_grid=ttnn.num_cores_to_corerangeset(v.T_v, ttnn.CoreCoord(8, 8), row_wise=True),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        return v

    # -- verify side: main_kv of every verified position into the 3 rings --------------------------------------------------
    def write_main(self, hidden, st_v):
        """hidden [1,1,T_v,15360] bf16 tile (concat of the means of the 4 streams at the INPUT of backbone layers 37/38/39 for the verify rows);
        st_v = state.build_verify(pos_v)."""
        T = self.T_v
        _l1v(self.md, "write_main start")
        mp = self._main_proj(hidden)
        norms = _DF.flag("DSV41_DRAFT_NORMS") and _DF.row_norm_ok(mp, T)
        if norms:
            main_x = _DF.row_norm(mp, self.main_norm, T, [(0, 160, 16)])[0]
        else:
            main_x = ttnn.rms_norm(mp, weight=self.main_norm, epsilon=1e-20)
        kvc = self._wkv(main_x)
        kvs = None
        if norms and _DF.row_norm_ok(kvc, T):
            kvs = _DF.row_norm(kvc, self._kv_gamma(), T, [(16 * s, 16, 4) for s in range(len(self.attn))])
        if kvs is not None and _FZD.on("WM") and _DF.wm_rows_fused(T) and _DF.flag("DSV41_DRAFT_KVW"):
            # DSV41_FZD_WM: the stages' qk_heads side by side in one program, then their cache-row writes in one (same kernels and jobs)
            rows = _FZD.qk_heads_many(list(kvs), self._zero_q(T), st_v["Ch"], st_v["Sh"], T)
            for kv in kvs:
                ttnn.deallocate(kv)
            _FZD.kv_rows_write_many(
                [
                    (a.cache, r, st_v["ring_j"], a.pt_v, [[u * a.n + j for j in range(a.n)] for u in range(a.U)])
                    for a, r in zip(self.attn, rows)
                ]
            )
            _l1v(self.md, "write_main stages done (fzd)")
            return
        for s, a in enumerate(self.attn):
            if kvs is not None:
                kv = kvs[s]
            else:
                kv = ttnn.rms_norm(
                    ttnn.slice(kvc, [0, 0, 0, s * HEAD_DIM], [1, 1, T, (s + 1) * HEAD_DIM]),
                    weight=a.kv_norm,
                    epsilon=1e-20,
                )
            if _DF.wm_rows_fused(T):
                # row 0 of qk_heads' tile row t = the rope_inplace rotation of kv row t (the q rows are zeros, not read by the cache writes)
                from models.demos.blackhole.deepseek_v41_flash.tt.attn_pre import qk_heads

                rows = qk_heads(kv, self._zero_q(T), st_v["Ch"], st_v["Sh"], T)
                ttnn.deallocate(kv)
            else:
                rm = ttnn.reshape(ttnn.to_layout(kv, ttnn.ROW_MAJOR_LAYOUT), [1, T, 1, HEAD_DIM])
                rows = ttnn.to_layout(
                    ttnn.pad(rm, [(0, 0), (0, 0), (0, 31), (0, 0)], 0.0), ttnn.TILE_LAYOUT
                )  # [1,T,32,512], row 0 valid
                rows = a._rope_heads(
                    rows,
                    st_v["Ch"],
                    st_v["Sh"],
                    fused_users=T if os.environ.get("DSV41_DRAFT_WM_FUSED_ROPE", "0") == "1" else None,
                )  # fused: the partial-RoPE program of the decode attention in place of multiply + 512x512 matmul + addcmul (~55 us per stage)
            if _DF.flag("DSV41_DRAFT_KVW"):
                U, n = a.U, a.n
                _DF.kv_rows_write(
                    a.cache, rows, st_v["ring_j"], a.pt_v, [[u * n + j for j in range(n)] for u in range(U)]
                )
            else:
                a.write_main_rows(ttnn.to_memory_config(rows, self.ucfg_v), st_v["ring_j"])
            _l1v(self.md, f"write_main stage {s} done")

    def _kv_gamma(self):
        """[1,1,1,3*512] bf16 TILE: the kv_norm weights of the 3 stages side by side (the columns of wkv_cat), built on first use: the eager compile
        pass runs before any trace capture."""
        if getattr(self, "_kvg", None) is None:
            self._kvg = ttnn.concat([a.kv_norm for a in self.attn], dim=3)
        return self._kvg

    def _conf_bf(self):
        """(conf_x, conf_m) as bf16 (exact: the checkpoint stores the confidence weights as bf16), built on first use: the eager compile pass runs
        before any trace capture."""
        if getattr(self, "_cbf", None) is None:
            self._cbf = (ttnn.typecast(self.conf_x, ttnn.bfloat16), ttnn.typecast(self.conf_m, ttnn.bfloat16))
        return self._cbf

    def _zero_q(self, T):
        """[1,1,T,4096] bf16 zeros (the q input of qk_heads in write_main), created on first use: the eager compile pass runs before any trace capture."""
        zq = self.__dict__.setdefault("_zq", {})
        if T not in zq:
            zq[T] = self._up(torch.zeros(1, 1, T, 8 * HEAD_DIM), ttnn.bfloat16)
        return zq[T]

    # -- draft side --------------------------------------------------------------------------------------------------------
    stop = None  # timing breakdown: 'embed' | 'stage0..2' | 'stages' | 'head' | None (full)

    def draft(self, tok_rows, f_rows, st=None):
        """tok_rows [T_d,1] uint32 row-major: draft block input ids (row i*U+u: t_u for i = 0, the noise id otherwise); f_rows [T_d] int32: frontier
        position per row. -> dict(tokens=[5 x [U,1] uint32 draft tokens d_1..d_5], logits=[5 x [1,1,U,V/cols] fp32 markov-biased], conf [1,1,T_d,32] fp32).
        """
        U, T = self.U, self.T_d
        st = st if st is not None else self.state.build_draft(f_rows)
        Tp = self.Tp
        if Tp:  # padded stream: embedding rows of the Tp token ids (pad rows = noise ids)
            tok8 = ttnn.concat([tok_rows, self.tok_pad], dim=0)
            if _FZD.on("EMB") and _DF.stream4_ok(self.embed_w, tok8):
                x = _DF.stream4(self.embed_w, tok8)  # (DSV41_FZD_EMB: lookup + concat + tilize as one program)
            elif (
                os.environ.get("DSV41_DRAFT_X_RM", "1") == "1"
            ):  # 4 streams = 4 copies of the row, built in row-major (copy) and tilized once as fp32
                e = ttnn.reshape(
                    _embed_lookup(self.embed_w, tok8, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16),
                    [Tp, 1, 1, 5120],
                )
                if _FZD.on("EMB"):  # (concat + tilize as one program over the looked-up rows)
                    x = _DF.stream4_rows(e)
                else:
                    x = ttnn.to_layout(ttnn.concat([e, e, e, e], dim=2), ttnn.TILE_LAYOUT, dtype=ttnn.float32)
            else:
                emb = _embed_lookup(self.embed_w, tok8, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)  # [Tp,1,5120]
                x = ttnn.repeat(ttnn.typecast(ttnn.reshape(emb, [Tp, 1, 1, 5120]), ttnn.float32), [1, 1, 4, 1])
            pre = self.pre0p
        elif _DF.flag("DSV41_DRAFT_STREAM4") and _DF.stream4_ok(self.embed_w, tok_rows):
            g = _FZD.take_guest(self.md, "emb") if getattr(self, "_emb_guest", False) else None
            self._emb_guest = False
            x = g if g is not None else _DF.stream4(self.embed_w, tok_rows)
            pre = self.pre0
        elif os.environ.get("DSV41_DRAFT_X_RM2", "0") == "1":
            # bit-identical to the branch below: the 4 stream copies are built in row-major (bf16 table rows are exact in fp32) and tilized once as fp32 (the typecast + 3 repeats of the tile path are ~130 us)
            e = ttnn.reshape(
                _embed_lookup(self.embed_w, tok_rows, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16),
                [T, 1, 1, 5120],
            )
            if _FZD.on("EMB"):  # DSV41_FZD_EMB: concat + tilize of the looked-up rows as one program (stream4's kernel)
                x = _DF.stream4_rows(e)
            else:
                x = ttnn.to_layout(ttnn.concat([e, e, e, e], dim=2), ttnn.TILE_LAYOUT, dtype=ttnn.float32)
            pre = self.pre0
        else:
            emb = _embed_lookup(self.embed_w, tok_rows, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)  # [T,1,5120]
            x = ttnn.repeat(ttnn.typecast(ttnn.reshape(emb, [T, 1, 1, 5120]), ttnn.float32), [1, 1, 4, 1])
            pre = self.pre0
        if self.stop == "embed":
            return {"tokens": [], "logits": [], "conf": x}
        diag = os.environ.get("DSV41_L1_DIAG") == "1"
        _idle_d = None
        if os.environ.get("DSV41_RFL_IDLEMASK_D", "0") == "1" and getattr(self, "_pos_v", None) is not None:
            _idle_d = (self._pos_v, self.U, self.n, self.T_d)
        for layer in self.layers:
            if hasattr(getattr(layer, "moe", None), "gate"):
                layer.moe.gate._idle_d = _idle_d
        for li, layer in enumerate(self.layers):
            if diag:
                prof = {"_l1_trace": []}
                try:
                    x, pre = layer.forward(x, pre, st, profile=prof)
                finally:
                    for name, alloc, free in prof["_l1_trace"]:
                        print(
                            f"L1DIAG stage {li} after {name:24s} allocated/bank {alloc:8d} largest_free {free:8d}",
                            flush=True,
                        )
            else:
                x, pre = layer.forward(x, pre, st)
            if self.stop == f"stage{li}":
                return {"tokens": [], "logits": [], "conf": x}
        if self.stop == "stages":
            return {"tokens": [], "logits": [], "conf": x}
        R = (
            Tp or T
        )  # rows carried to the end (the pad rows are independent of the real ones; every consumer takes the first T rows)
        if os.environ.get("DSV41_DRAFT_HEAD_COLLAPSE", "0") == "1" and R <= 32:
            # hc_pre collapse + bf16 rounding in the mHC collapse program (same maths as the matmul below; no [R,1,1,D] -> [1,1,R,D] retile)
            from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import mhc_collapse

            xb = mhc_collapse(x, pre)[0]
        else:
            y = ttnn.matmul(pre, x, compute_kernel_config=self.ckc)  # hc_pre -> [Tp or T,1,1,D]
            xb = ttnn.typecast(
                ttnn.reshape(y, [1, 1, R, 5120]), ttnn.bfloat16
            )  # pre-norm (the confidence head reads this)
        if _DF.flag("DSV41_DRAFT_NORMS") and _DF.row_norm_ok(xb, R):
            xn = _DF.row_norm(xb, self.norm_w, R, [(0, 160, 16)])[0]
        else:
            xn = ttnn.rms_norm(xb, weight=self.norm_w, epsilon=1e-20)
        hw_d = self.head.head_w if self.head_w_d is None else self.head_w_d
        ckc_d = self.head.ckc if self.head_w_d is None else self.ckc
        rm_mode = os.environ.get("DSV41_DRAFT_SAMPLE_RM", "1") == "1"
        lrm = None
        if rm_mode and self.stop != "head" and os.environ.get("DSV41_XMM_DRAFT_HEAD", "0") == "1":
            # DSV41_XMM_DRAFT_HEAD=1 (default off, bit-identical): the exact skinny matmul writes the row-major logits directly (no to_layout)
            lrm = _DF.xmm_matmul("draft_head", xn, hw_d, ckc_d, ttnn.float32, out_rm=True)
        if lrm is not None:
            logits = lrm
        else:
            logits = ttnn.matmul(xn, hw_d, compute_kernel_config=ckc_d, dtype=ttnn.float32)  # [1,1,R,V/cols]
        if self.stop == "head":
            return {"tokens": [], "logits": [], "conf": logits}
        s2b = getattr(self, "_s2", None)
        _DFF.l1_note(self.md, f"markov tail U={U} s2b={s2b is not None}")
        if s2b is None:
            return self._markov_tail(tok_rows, logits, lrm, xb, U, T, R, rm_mode)
        if _DFF.chain_on():
            fc = self._fused_tail(tok_rows, logits, lrm, xb, U, T, R, rm_mode, s2b)
            if fc is not None:
                return fc
        # spec2 Stage B (SpecDecoder._s2_draft_ctx): the stock markov tail first, so greedy users' drafts and confidences are exactly those of
        # the flag-off round; then the sampled tail over the same logits, in which greedy users copy the stock tokens (draft_kernels/s2_draw.cpp)
        st = self._markov_tail(tok_rows, logits, lrm, xb, U, T, R, rm_mode)
        gsrc = st["drafts"] if st.get("drafts") is not None else ttnn.concat(st["tokens"], dim=0)
        out = self._markov_tail(tok_rows, logits, st["lrm"], xb, U, T, R, rm_mode, s2b=s2b, gsrc=gsrc)
        out["conf_st"], out["s2b"] = st["conf"], s2b
        return out

    def _fused_tail(self, tok_rows, logits, lrm, xb, U, T, R, rm_mode, s2b):
        """DSV41_DRAFTF_CHAIN=1 (spec2 Stage B on): ONE markov chain for greedy and sampled-draft users (tt/draftf.py), one program and one
        all-gather per step; greedy users' drafts and confidences are the stock chain's bit for bit. None where the chain does not apply.
        """
        if not rm_mode:
            return None
        if lrm is None:
            lrm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        if not _DFF.fchain_ok(lrm, self.head_m, self.embed_m, U, R, s2b):
            return None
        _DFF.l1_note(self.md, f"draftf tail U={U}")
        kw = {"lean_ag": True} if getattr(self.mesh_config, "_dsv41_lean", False) else {}
        drafts, me_all = _DF.mchain_alloc(self.md, U, R)
        src = tok_rows
        trid = os.environ.get("DSV41_DRAFT_MCHAIN_TRID", "1") == "1"
        cx, cm = self._conf_bf()
        guest = _FZD.conf_guest(self.md, xb, cx, self.ckc)
        for i in range(BLOCK):
            st = _DFF.fstep(
                i, src, lrm, self.head_m, self.embed_m, self.head.shard, self.cols, U, T, drafts, me_all, s2b, trid=trid
            )
            src = self.mesh_config.allgather(st, self.ccl, axis=1, dim=3, **kw)
        _DFF.ffinal(src, self.embed_m, self.head.shard, self.cols, U, T, drafts, s2b)
        conf = ttnn.add(
            _FZD.take_guest(self.md, "conf")
            if guest
            else ttnn.matmul(xb, cx, compute_kernel_config=self.ckc, dtype=ttnn.float32),
            ttnn.matmul(me_all, cm, compute_kernel_config=self.ckc, dtype=ttnn.float32),
        )
        return {"tokens": _DraftRows(drafts, U), "logits": [], "conf": conf, "drafts": drafts, "lrm": lrm}

    def _markov_tail(self, tok_rows, logits, lrm, xb, U, T, R, rm_mode, s2b=None, gsrc=None):
        """The 5 markov steps over the drafter's logits -> dict(tokens, logits, conf[, drafts], lrm). ``s2b`` / ``gsrc`` (spec2 Stage B): the
        Stage B buffers and the stock tail's drafts [5U,1]: each step's token is a draw from q for sampled-draft users and the stock token for
        the others."""
        toks, lgs, mes = [], [], []
        tok = ttnn.slice(tok_rows, [0, 0], [U, 1])  # t_u
        conf_rm = os.environ.get("DSV41_DRAFT_CONF_RM", "1") == "1"
        if rm_mode and lrm is None:
            lrm = ttnn.to_layout(
                logits, ttnn.ROW_MAJOR_LAYOUT
            )  # untilize once; the 5 steps slice / add / argmax in row-major
        V8 = logits.shape[3]
        # DSV41_DRAFT_PAIRSEL=1 (bit-identical): the 8-column reduction of the sampler + the markov-embedding lookup of the next step are ONE scalar-core program (pair_select.py)
        pairsel = rm_mode and conf_rm and os.environ.get("DSV41_DRAFT_PAIRSEL", "0") == "1" and U <= 32
        me_next = me_next_t = None
        sel_tile = pairsel and _DF.flag("DSV41_DRAFT_PAIRSEL_TILE")
        confbf = conf_rm and _DF.flag("DSV41_DRAFT_CONFBF")
        # DSV41_DRAFT_MCHAIN=1 (bit-identical, on top of the PAIRSEL_TILE / ARGPACK / MADD / CONFBF chain): each markov step is ONE program (token
        # select of the gathered pairs, embedding row, bias matmul, add, argmax partials, pair tile) plus the all-gather; the draft tokens and the
        # bf16 markov-embedding block of the confidence head are written in place (draft_fused.markov_step / markov_final).
        # spec2 Stage B (s2b): the per-step loop with the biased logits materialized; the token select is draft_kernels/s2_draw.cpp
        if s2b is not None and not (rm_mode and pairsel):
            raise RuntimeError(
                "DSV41_SPEC2_SAMPLED needs the row-major pair-select drafter (DSV41_DRAFT_SAMPLE_RM=1, DSV41_DRAFT_PAIRSEL=1)"
            )
        if (
            s2b is None
            and sel_tile
            and confbf
            and _DF.flag("DSV41_DRAFT_MCHAIN")
            and os.environ.get("DSV41_DRAFT_PAIRSEL_TILES", "1") == "1"
            and _DF.flag("DSV41_DRAFT_ARGPACK")
            and _DF.flag("DSV41_DRAFT_MADD")
            and _DF.mchain_ok(lrm, self.head_m, self.embed_m, U, R)
        ):
            kw = {"lean_ag": True} if getattr(self.mesh_config, "_dsv41_lean", False) else {}
            drafts, me_all = _DF.mchain_alloc(self.md, U, R)
            src = tok_rows
            trid = os.environ.get("DSV41_DRAFT_MCHAIN_TRID", "1") == "1"
            cx, cm = self._conf_bf()
            guest = _FZD.conf_guest(self.md, xb, cx, self.ckc)
            for i in range(BLOCK):
                pair = _DF.markov_step(
                    i, src, lrm, self.head_m, self.embed_m, self.head.shard, self.cols, U, T, drafts, me_all, trid=trid
                )
                src = self.mesh_config.allgather(pair, self.ccl, axis=1, dim=3, **kw)
            _DF.markov_final(src, self.embed_m, self.head.shard, self.cols, U, T, drafts)
            conf = ttnn.add(
                _FZD.take_guest(self.md, "conf")
                if guest
                else ttnn.matmul(xb, cx, compute_kernel_config=self.ckc, dtype=ttnn.float32),
                ttnn.matmul(me_all, cm, compute_kernel_config=self.ckc, dtype=ttnn.float32),
            )
            return {"tokens": _DraftRows(drafts, U), "logits": [], "conf": conf, "drafts": drafts, "lrm": lrm}
        for i in range(BLOCK):
            if conf_rm:
                if me_next is not None:
                    me_rm = me_next
                else:
                    me_rm = ttnn.reshape(
                        ttnn.embedding(tok, self.embed_m, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16),
                        [1, 1, U, 256],
                    )  # row-major
                mes.append(me_rm)
                me = me_next_t if me_next_t is not None else ttnn.to_layout(me_rm, ttnn.TILE_LAYOUT)
            else:
                me = ttnn.reshape(
                    ttnn.embedding(tok, self.embed_m, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16), [1, 1, U, 256]
                )
                mes.append(me)
            bias = ttnn.matmul(me, self.head_m, compute_kernel_config=self.ckc, dtype=ttnn.float32, **self._bias_kw)
            if rm_mode:
                tp = os.environ.get("DSV41_DRAFT_PAIRSEL_TILES", "1") == "1"
                madd = (
                    s2b is None
                    and pairsel
                    and tp
                    and _DF.flag("DSV41_DRAFT_ARGPACK")
                    and _DF.flag("DSV41_DRAFT_MADD")
                    and _DF.madd_ok(lrm, bias, U)
                )
                lg = None
                if (
                    not madd
                ):  # (with DSV41_DRAFT_MADD the biased logits exist only inside the fused program; nothing reads them)
                    lg = ttnn.add(
                        ttnn.slice(lrm, [0, 0, i * U, 0], [1, 1, (i + 1) * U, V8]),
                        ttnn.to_layout(bias, ttnn.ROW_MAJOR_LAYOUT),
                    )
                if pairsel and s2b is not None:
                    from models.demos.blackhole.deepseek_v41_flash.tt import spec2_dev as S2D

                    kw = {"lean_ag": True} if getattr(self.mesh_config, "_dsv41_lean", False) else {}
                    cv, ci = S2D.gather_cands(self.mesh_config, self.ccl, *S2D.local_cands(lg), **kw)
                    if sel_tile and i + 1 < BLOCK:
                        tok, me_next, me_next_t = S2D.draw(gsrc, cv, ci, s2b, self.embed_m, i, tile_out=True)
                    else:
                        tok, me_next = S2D.draw(gsrc, cv, ci, s2b, self.embed_m, i)
                elif pairsel:
                    from models.demos.blackhole.deepseek_v41_flash.tt.pair_select import pair_select

                    if madd:
                        kw = {"lean_ag": True} if getattr(self.mesh_config, "_dsv41_lean", False) else {}
                        pair = self.mesh_config.allgather(
                            _DF.madd_argpack(lrm, i * U, bias), self.ccl, axis=1, dim=3, **kw
                        )
                    elif tp and _DF.flag("DSV41_DRAFT_ARGPACK") and U <= 16:
                        kw = {"lean_ag": True} if getattr(self.mesh_config, "_dsv41_lean", False) else {}
                        pair = self.mesh_config.allgather(_DF.argpack(lg), self.ccl, axis=1, dim=3, **kw)
                    else:
                        pair = self.head.sample_pair_rm(lg, self.mesh_config, self.ccl, tile_pairs=tp)
                    if sel_tile and i + 1 < BLOCK:
                        tok, me_next, me_next_t = pair_select(
                            pair, self.head.shard, self.embed_m, tile_pairs=tp, tile_out=True
                        )
                    else:
                        tok, me_next = pair_select(pair, self.head.shard, self.embed_m, tile_pairs=tp)
                else:
                    tok = self.head.sample_global_rm(lg, self.mesh_config, self.ccl)
            else:
                lg = ttnn.add(ttnn.slice(logits, [0, 0, i * U, 0], [1, 1, (i + 1) * U, V8]), bias)
                tok = self.head.sample_global(
                    lg, self.mesh_config, self.ccl
                )  # [U,1] uint32 row-major, identical on every device
            if lg is not None:
                lgs.append(lg)
            toks.append(tok)
        # DSV41_DRAFT_CONFBF=1: bf16 operands with an fp32 output. The confidence weights, xb and the markov embeddings hold bf16 values, so the
        # products and the fp32 sums are those of the fp32 operands (one-chip test confbf) and the typecast of xb goes away.
        if conf_rm:  # [R,256] row-major (block-index-major like the rows, zero pad rows up to R), tilized once
            me_all = ttnn.to_layout(
                ttnn.concat(mes + ([self.me_pad_rm] if R != T else []), dim=2),
                ttnn.TILE_LAYOUT,
                dtype=ttnn.bfloat16 if confbf else ttnn.float32,
            )  # [1,1,R,256]
        else:
            me_all = ttnn.typecast(ttnn.concat(mes, dim=2), ttnn.float32)  # [1,1,T,256] block-index-major like the rows
            if R != T:
                me_all = ttnn.concat([me_all, self.me_pad], dim=2)  # [1,1,R,256]: same row count as xb
        if confbf:
            cx, cm = self._conf_bf()
            cxo = (
                _DF.xmm_spill("draft_conf", xb, cx, self.ckc, ttnn.float32) if _DF.flag("DSV41_XMM_CONF") else None
            )  # (default off, bit-identical: the one-core spill-path matmul, its weight streamed with transaction ids in flight)
            conf = ttnn.add(
                cxo if cxo is not None else ttnn.matmul(xb, cx, compute_kernel_config=self.ckc, dtype=ttnn.float32),
                ttnn.matmul(me_all, cm, compute_kernel_config=self.ckc, dtype=ttnn.float32),
            )
        else:
            conf = ttnn.add(
                ttnn.matmul(ttnn.typecast(xb, ttnn.float32), self.conf_x, compute_kernel_config=self.ckc),
                ttnn.matmul(me_all, self.conf_m, compute_kernel_config=self.ckc),
            )
        return {"tokens": toks, "logits": lgs, "conf": conf, "lrm": lrm}

    # -- whole-batch entry points used by SpecDecoder (the chunked drafter implements the same two) ----------------------------
    def write_main_full(self, hidden, pos, f_next=None):
        """``f_next`` [U,1] int32 RM (the frontier of the draft that follows, given by SpecDecoder): both RoPE position sets are looked up together (``build_both``); the draft state is kept
        for the next ``draft_full(t, f_next)`` of the SAME tensor."""
        if f_next is None:
            self.write_main(hidden, self.state.build_verify(pos))
            return
        st_v, st_d = self.state.build_both(pos, self._f_rows(f_next))
        self._pos_v = pos  # (DSV41_RFL_IDLEMASK_D: the verify positions tell the drafter's router which users are idle)
        self._pending_d = (f_next, st_d)
        self.write_main(hidden, st_v)

    def _f_rows(self, f_next):
        return ttnn.reshape(ttnn.concat([f_next] * BLOCK, dim=0), [BLOCK * self.U])

    def pre_stream(self, t_next):
        """DSV41_FZD_EMBG (split tail, before write_main_full): the draft rows' token ids and their stream4 embedding posted as a guest of
        draft_state (fzd.emb_guest); draft_full / draft reuse them"""
        self._pre_tok = None
        if not _FZD.on("EMBG") or self.Tp or not _DF.flag("DSV41_DRAFT_STREAM4"):
            return
        tok_rows = ttnn.concat([t_next, self._noise_rows()], dim=0)
        if _FZD.emb_guest(self.md, self.embed_w, tok_rows):
            self._pre_tok = (t_next, tok_rows)

    def _noise_rows(self):
        if getattr(self, "_noise", None) is None:
            self._noise = ttnn.from_torch(
                torch.full((4 * self.U, 1), NOISE_ID, dtype=torch.int32),
                device=self.md,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
            )
        return self._noise

    def draft_full(self, t_next, f_next):
        """t_next [U,1] uint32 RM (the bonus token of every user), f_next [U,1] int32 RM (frontier position) -> (dict, drafts [5U,1] uint32 block-index-major)."""
        U = self.U
        pre, self._pre_tok = getattr(self, "_pre_tok", None), None
        self._emb_guest = pre is not None and pre[0] is t_next
        tok_rows = pre[1] if self._emb_guest else ttnn.concat([t_next, self._noise_rows()], dim=0)
        pend, self._pending_d = getattr(self, "_pending_d", None), None
        st = pend[1] if pend is not None and pend[0] is f_next else None
        # (DSV41_FZD_GLUE: f_rows is read only when no draft state is pending)
        f_rows = None if (st is not None and _FZD.on("GLUE")) else self._f_rows(f_next)
        d = self.draft(tok_rows, f_rows, st=st)
        self.conf_q = self._conf_quant(d["conf"])
        if d.get("conf_st") is not None:  # (spec2 Stage B: greedy users keep the stock tail's confidences)
            from models.demos.blackhole.deepseek_v41_flash.tt import spec2_dev as S2D

            self.conf_q = S2D.blend(self._conf_quant(d["conf_st"]), self.conf_q, d["s2b"], U)
        if d.get("drafts") is not None:  # (DSV41_DRAFT_MCHAIN: written in place, block-index-major)
            return d, d["drafts"]
        return d, ttnn.concat(d["tokens"], dim=0)

    def _conf_quant(self, conf):
        """conf [1,1,T_d,32] fp32 (col 0 = the confidence logit of draft row i*U+u) -> uint32 [1, 5U] = round(65535 * sigmoid(logit)), same row order as the drafts."""
        if _DF.flag("DSV41_DRAFT_CONFQ") and _DF.conf_quant_ok(conf, self.T_d):
            return _DF.conf_quant(conf, self.T_d, 65535.0)
        c = ttnn.slice(conf, [0, 0, 0, 0], [1, 1, self.T_d, 1])
        q = ttnn.multiply(ttnn.sigmoid(c), 65535.0)
        q = ttnn.typecast(ttnn.to_layout(ttnn.reshape(q, [self.T_d, 1]), ttnn.ROW_MAJOR_LAYOUT), ttnn.uint32)
        return ttnn.reshape(q, [1, self.T_d])


class _DraftRows:
    """``tokens`` of a DSV41_DRAFT_MCHAIN draft: the drafts tensor [5U,1] (block-index-major) seen as the list of the 5 [U,1] token tensors; each
    item is a slice made when it is read (eager users: seeding, tests, the chunked drafter), so a traced round that only reads ``drafts`` runs none.
    """

    def __init__(self, drafts, U):
        self.drafts, self.U = drafts, U

    def __len__(self):
        return BLOCK

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(BLOCK))]
        if not -BLOCK <= i < BLOCK:
            raise IndexError(i)
        i %= BLOCK
        return ttnn.slice(self.drafts, [i * self.U, 0], [(i + 1) * self.U, 1])

    def __iter__(self):
        return (self[i] for i in range(BLOCK))


class ChunkedDrafter:
    """The drafter for more than 6 users per mesh row: the mHC / router kernels take at most 32 token rows, and a draft block has 5 rows per user, so the users are split
    into chunks of ``Uc`` users. The chunks SHARE every weight and the MoE blocks (same shapes); each chunk has its own attention rings. ``base`` is a DSparkDrafter
    built for Uc users per mesh row."""

    def __init__(self, base, n_chunks):
        self.base, self.G, self.n = base, n_chunks, base.n
        self.Uc, self.U = base.U, base.U * n_chunks
        self.md = base.md
        self.subs = [base]
        for _ in range(n_chunks - 1):
            sub = copy.copy(base)
            sub.attn, sub.layers = [], []
            for a, layer in zip(base.attn, base.layers):
                a2 = copy.copy(a)
                a2.cache = a._up(torch.zeros(base.U, 1, L_D, HEAD_DIM))  # own ring, shared weights / page tables
                l2 = copy.copy(layer)
                l2.attention = a2
                sub.attn.append(a2)
                sub.layers.append(l2)
            self.subs.append(sub)
        self.attn = [a for sub in self.subs for a in sub.attn]

    def view_n(self, n):
        if n == self.n:
            return self
        v = copy.copy(self)
        v.n = n
        v.subs = [sub.view_n(n) for sub in self.subs]
        return v

    def first(self, g):
        """The drafter of the first ``g`` chunks (users u < g * Uc of every mesh row): the SAME weights and rings as this one (a decode bucket of the spec runner, tt/spec_model.py)."""
        assert 1 <= g <= self.G
        v = copy.copy(self)
        v.G, v.U, v.subs = g, self.Uc * g, self.subs[:g]
        v.attn = [a for sub in v.subs for a in sub.attn]
        return v

    def write_main_full(self, hidden, pos, f_next=None):
        Tc = self.Uc * self.n
        for c, sub in enumerate(self.subs):
            h = ttnn.slice(hidden, [0, 0, c * Tc, 0], [1, 1, (c + 1) * Tc, hidden.shape[3]])
            p = ttnn.slice(pos, [c * Tc], [(c + 1) * Tc])
            sub.write_main(h, sub.state.build_verify(p))

    def draft_full(self, t_next, f_next):
        Uc = self.Uc
        outs = []
        for c, sub in enumerate(self.subs):
            t = ttnn.slice(t_next, [c * Uc, 0], [(c + 1) * Uc, 1])
            f = ttnn.slice(f_next, [c * Uc, 0], [(c + 1) * Uc, 1])
            outs.append(sub.draft_full(t, f))
        drafts = ttnn.concat(
            [ttnn.concat([o[0]["tokens"][i] for o in outs], dim=0) for i in range(BLOCK)], dim=0
        )  # [5U,1] block-index-major over ALL users
        cq = [ttnn.reshape(sub.conf_q, [BLOCK, Uc]) for sub in self.subs]  # per chunk [5, Uc]
        self.conf_q = ttnn.reshape(ttnn.concat(cq, dim=1) if len(cq) > 1 else cq[0], [1, BLOCK * self.U])
        return outs[-1][0], drafts
