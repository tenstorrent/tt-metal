# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Recipe registry: one function per weight family, ``Ctx -> [Out]`` (per-chip host tensors + dtype/layout spec).

Chip ``k`` is mesh position ``k`` of the 1x4 mesh (config.py: GDN heads contiguous, QSA chip = dp * kv_tp + kv_index,
routed experts ``MoeLayout.chip_slice``, vocab contiguous). Per-chip slicing of GDN/QSA reuses the oracles' ``chip_shard``
(``tt/gdn.py``, ``tt/qsa.py``) so the converter and the CPU oracles cannot disagree on which rows a chip owns.

Design layouts: every recipe takes ``ctx.layout`` (``p0`` = stock DRAM-sharded bfp8 dense layout of b2-hcdense: host
weight = ``W^T`` [K, N] TILE; the bank/shard layout is applied on the device at load time). A P2 layout adds an entry to
``Recipe.layouts`` and a branch in the recipe; the runner never changes. Bump ``version`` whenever the bytes change: the
runner re-converts every manifest entry whose recipe id differs.

Tensor conventions (all documented in RESULT.md):
* matmul weights = ``W^T`` [K, N], TILE, bfp8 (``dense_dtype``); router/HC bf16 (HC bfp8 behind ``hc_dtype``).
* zero-centered RMSNorm weights are stored as ``gamma = 1 + w`` in fp32 (exact: bf16 ``w`` + 1 fits fp32, so nothing is
  pre-rounded to bf16; a consumer that wants a bf16 gamma casts it); the HC read scale is ``(1 + w) / hc_count`` in fp32
  (b2-hcdense ``prepare_host_weights``).
* routed experts = the ``moe_compute`` ring layout of ``ttnn.experimental.moe_compute_utils`` (ring 8 on p300c), bfp4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import (
    EMBEDDING_NAME,
    FINAL_MIXER_PREFIX,
    LM,
    LM_HEAD_NAME,
    MTP_PREFIX,
)
from models.demos.blackhole.qwen4_35b_a3b.config import FULL, TILE, Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.convert.store import CHIPS, Out
from models.demos.blackhole.qwen4_35b_a3b.tt.gdn import GdnWeights
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import QsaWeights

from ttnn.experimental import moe_compute_utils as mcu  # isort: skip  (after convert.store: mock cluster env first)


@dataclass(frozen=True)
class Flags:
    layout: str = "p0"
    dense_dtype: str = "bfp8"  # GDN/QSA/shared/LM-head matmul weights
    hc_dtype: str = "bf16"  # HC down|inject / up (main keeps the GR mixers bf16); "bfp8" = the P1 variant
    router_dtype: str = "bf16"
    ple_dtype: str = "bf16"  # b2-ple option A streams 41.9 MB bf16 per step; "bfp8" halves it
    expert_dtype: str = "bfp4"
    moe_split: str = "ep4"  # "ep4" | "ep2tp2" | "both"
    ring: int = 8  # moe_compute matmul ring of this chip type (b2-experts measured 8 on p300c)
    qsa_order: str = (
        "chain"  # qsa_qkvgi columns: "chain" = the QSA chain's merged-projection order, "legacy" = wconv v1 (see qsa)
    )

    def __post_init__(self):
        if self.moe_split not in ("ep4", "ep2tp2", "both"):
            raise ValueError(f"moe_split {self.moe_split!r}")
        if self.qsa_order not in ("chain", "legacy"):
            raise ValueError(f"qsa_order {self.qsa_order!r}")
        for field_name in ("dense_dtype", "hc_dtype", "router_dtype", "ple_dtype"):
            if getattr(self, field_name) not in ("bf16", "bfp8", "bfp4"):
                raise ValueError(f"{field_name}={getattr(self, field_name)!r}")
        if (
            self.expert_dtype != "bfp4"
        ):  # b2-experts: the moe_compute ring program's weight CB is Bfp4_b; other dtypes compute garbage
            raise ValueError(f"expert_dtype must be 'bfp4' (moe_compute is BFP4-only), got {self.expert_dtype!r}")


@dataclass
class Ctx:
    cfg: Qwen4Config
    src: object  # tensor() / tensor_slice() (Qwen4Checkpoint or DictSource)
    prefix: str  # checkpoint name prefix the recipe reads from (see each recipe)
    flags: Flags = field(default_factory=Flags)
    chips: int = CHIPS

    @property
    def layout(self) -> str:
        return self.flags.layout

    def name(self, rel: str) -> str:
        return f"{self.prefix}.{rel}" if rel else self.prefix

    def read(self, rel: str) -> torch.Tensor:
        return self.src.tensor(self.name(rel))


@dataclass(frozen=True)
class Recipe:
    name: str
    version: int
    outputs: tuple[str, ...]
    uses: tuple[str, ...]  # Flags fields that change the bytes (part of the manifest identity)
    fn: Callable[[Ctx], list[Out]]
    layouts: tuple[str, ...] = ("p0",)


RECIPES: dict[str, Recipe] = {}


def recipe(name: str, version: int, outputs: tuple[str, ...], uses: tuple[str, ...] = ()):
    def register(fn):
        if name in RECIPES:
            raise ValueError(f"duplicate recipe {name}")
        RECIPES[name] = Recipe(name, version, outputs, ("layout", *uses), fn)
        return fn

    return register


def run_recipe(name: str, ctx: Ctx) -> list[Out]:
    r = RECIPES[name]
    if ctx.layout not in r.layouts:
        raise ValueError(f"recipe {name} has no layout {ctx.layout!r} (has {r.layouts})")
    outs = r.fn(ctx)
    if tuple(o.name for o in outs) != r.outputs:
        raise AssertionError(f"recipe {name} produced {[o.name for o in outs]}, declares {r.outputs}")
    for o in outs:
        o.device_memory = device_memory(o.name)
    return outs


DRAM_SHARDED_WEIGHTS = {
    "gdn_in", "gdn_out", "qsa_qkvgi", "qsa_out", "shared_gate_up", "shared_down", "router", "lm_head",
    "mtp_fc_embedding", "mtp_fc_hidden", "ple_kv",
}  # fmt: skip


def device_memory(tensor_name: str) -> str:
    """The memory config the consumer applies at load (see ``store.Out.device_memory``)."""

    if tensor_name.startswith("experts_"):
        return "moe_ring_dram_sharded"
    if tensor_name in DRAM_SHARDED_WEIGHTS or tensor_name.endswith(("_down_inject", "_down", "_up")):
        return "dram_sharded_weight"
    return "dram_interleaved"


def identity(r: Recipe, ctx: Ctx, ckpt_id: str, unit: str) -> dict:
    """What a manifest must say for its entry to count as 'already converted'."""

    return {
        "ckpt_id": ckpt_id,
        "config_sha256": ctx.cfg.config_sha256,
        "unit": unit,
        "recipe": r.name,
        "recipe_version": r.version,
        "flags": {k: getattr(ctx.flags, k) for k in r.uses},
    }


# ------------------------------------------------------------------------------------------------ helpers
def _t(x: torch.Tensor) -> torch.Tensor:
    """[N, K] checkpoint weight -> [K, N] contiguous (the device matmul weight)."""

    return x.t().contiguous()


def _pad_cols(x: torch.Tensor, width: int) -> torch.Tensor:
    return torch.nn.functional.pad(x, (0, width - x.shape[-1])) if x.shape[-1] < width else x


def _pad_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    return torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0])) if x.shape[0] < rows else x


def _up(n: int, m: int = TILE) -> int:
    return -(-n // m) * m


def _gamma(w: torch.Tensor, dtype=torch.float32, scale: float = 1.0) -> torch.Tensor:
    """Zero-centered RMSNorm weight ``w`` -> ``(1 + w) * scale`` computed in fp32 (HF ``ZRMSNorm``)."""

    return ((1.0 + w.float()) * scale).to(dtype).contiguous()


def _srcs(ctx: Ctx, *rels: str) -> tuple[str, ...]:
    return tuple(ctx.name(r) for r in rels)


# ------------------------------------------------------------------------------------------------ GDN (prefix = layer)
GDN_OUTPUTS = ("gdn_in", "gdn_conv_taps", "gdn_dt_bias", "gdn_neg_exp_A", "gdn_norm", "gdn_out")


@recipe("gdn", 1, GDN_OUTPUTS, ("dense_dtype",))
def gdn(ctx: Ctx) -> list[Out]:
    """TP over heads. ``gdn_in`` = merged ``[q | k | v | z | a | b]`` columns per chip: 512+512+1024+1024 + a/b each padded to
    one tile = 3136 = 98 tiles (gdn_step reader: z_tile0 64, a_tile 96, b_tile 97); ``gdn_out`` row-parallel [1024, H].
    """

    cfg, f = ctx.cfg, ctx.flags
    w = GdnWeights.load(ctx.src, cfg, ctx.prefix)
    pad = _up(cfg.gdn_value_heads // ctx.chips)
    shards = [w.chip_shard(ctx.chips, c) for c in range(ctx.chips)]
    gin = {
        c: _t(torch.cat([s.qkv, s.z, _pad_rows(s.a, pad), _pad_rows(s.b, pad)]).to(torch.bfloat16))
        for c, s in enumerate(shards)
    }
    taps = {
        c: s.conv[:, 0, :].t().contiguous().to(torch.bfloat16) for c, s in enumerate(shards)
    }  # [K, channels]; tap 0 = oldest input
    dt_bias = {c: s.dt_bias.float().contiguous() for c, s in enumerate(shards)}
    neg_exp_a = {c: (-s.A_log.float().exp()).contiguous() for c, s in enumerate(shards)}
    out = {c: _t(s.out.to(torch.bfloat16)) for c, s in enumerate(shards)}
    n = lambda *r: _srcs(ctx, *(f"linear_attn.{x}" for x in r))  # noqa: E731
    return [
        Out(
            "gdn_in",
            gin,
            f.dense_dtype,
            "tile",
            n("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight"),
            {"columns": ["q", "k", "v", "z", "a", "b"], "a_b_pad": pad},
        ),
        Out(
            "gdn_conv_taps",
            taps,
            "bf16",
            "row_major",
            n("conv1d.weight"),
            {"rows": "tap j, j=0 oldest", "cols": "q|k|v channels of the chip"},
        ),
        Out("gdn_dt_bias", dt_bias, "fp32", "row_major", n("dt_bias")),
        Out("gdn_neg_exp_A", neg_exp_a, "fp32", "row_major", n("A_log"), {"value": "-exp(A_log) in fp32"}),
        Out(
            "gdn_norm",
            w.norm.to(torch.bfloat16).contiguous(),
            "bf16",
            "row_major",
            n("norm.weight"),
            {"note": "plain scale, no 1+w"},
        ),
        Out("gdn_out", out, f.dense_dtype, "tile", n("out_proj.weight")),
    ]


# ------------------------------------------------------------------------------------------------ QSA (prefix = layer or mtp.layers.J)
QSA_OUTPUTS = ("qsa_qkvgi", "qsa_out", "qsa_q_norm", "qsa_k_norm", "qsa_idx_q_norm", "qsa_idx_k_norm")


@recipe("qsa", 2, QSA_OUTPUTS, ("dense_dtype", "qsa_order"))
def qsa(ctx: Ctx) -> list[Out]:
    """chip = (pair p, kv head h) = (chip // kv_tp, chip % kv_tp): q/gate/k/v/o of kv head h's 8 q heads, the 4-head indexer
    replicated. ``qsa_qkvgi`` columns (5248 = 512 + 128 + 4096 + 256 + 256), ``qsa_order="chain"`` (default) = the merged
    projection of ``ttnn/qsa_stock.QsaChipStock`` (its ``steps()`` offsets ``o_iq .. o_v``)::

        index_q 512 | index_k 128 | q+gate 4096 (HF per head h: [q 256 | gate 256]) | k 256 | v 256

    ``"legacy"`` = wconv v1, ``[q heads 2048 | gate heads 2048 | k | v | index_q | index_k]`` (only for the dequantize-and-reorder
    workarounds ``model_build.qsa_weights_from_files`` / ``layer_oracle``; the chain cannot read it).
    """

    cfg, f = ctx.cfg, ctx.flags
    w = QsaWeights.load(ctx.src, cfg, ctx.prefix)
    geom = cfg.qsa_geometry(ctx.chips)
    d = cfg.qsa_head_dim
    qkvgi, out = {}, {}
    for c in range(ctx.chips):
        s = w.chip_shard(geom, c)  # s.qg = per-head [q | gate] rows of this chip's q heads (HF order = the chain's)
        if f.qsa_order == "chain":
            rows = [s.index_qk, s.qg, s.k, s.v]
        else:
            qg = (
                s.qg.reshape(geom.q_heads_per_chip, 2, d, -1).permute(1, 0, 2, 3).reshape(2 * geom.q_width_per_chip, -1)
            )
            rows = [qg, s.k, s.v, s.index_qk]
        qkvgi[c] = _t(torch.cat(rows).to(torch.bfloat16))
        out[c] = _t(s.out.to(torch.bfloat16))
    n = lambda *r: _srcs(ctx, *(f"self_attn.{x}" for x in r))  # noqa: E731
    gam = lambda name, rel, meta: Out(
        name, _gamma(ctx.read(f"self_attn.{rel}")), "fp32", "row_major", n(rel), {"gamma": "1 + w", **meta}
    )  # noqa: E731
    columns = (
        ["index_q", "index_k", "q_gate_per_head", "k", "v"]
        if f.qsa_order == "chain"
        else ["q", "gate", "k", "v", "index_q", "index_k"]
    )
    return [
        Out(
            "qsa_qkvgi",
            qkvgi,
            f.dense_dtype,
            "tile",
            n("indexer.index_qk_proj.weight", "q_proj.weight", "k_proj.weight", "v_proj.weight"),
            {"columns": columns, "qsa_order": f.qsa_order},
        ),
        Out("qsa_out", out, f.dense_dtype, "tile", n("o_proj.weight")),
        gam("qsa_q_norm", "q_norm.weight", {}),
        gam("qsa_k_norm", "k_norm.weight", {}),
        gam("qsa_idx_q_norm", "indexer.q_layernorm.weight", {}),
        gam("qsa_idx_k_norm", "indexer.k_layernorm.weight", {}),
    ]


# ------------------------------------------------------------------------------------------------ hyper-connections
def _hc_weights(ctx: Ctx, which: str, inject: bool) -> list[Out]:
    """Replicated K = hc_count * H form of b2-hcdense ``prepare_host_weights`` (flat index = branch * H + hidden):
    ``norm_scale`` (1+w)/hc_count fp32 [1,1,1,K]; ``down_inject`` [K, rank + 32] (rank | inject | zeros); ``up`` [rank + 32, K]
    (rows >= rank zero, so the inject/pad columns of silu(partial) are inert). The terminal mixer has no inject: [K, rank].
    """

    cfg, dt = ctx.cfg, ctx.flags.hc_dtype
    flat, rank, branches = cfg.residual_width, cfg.residual_rank, cfg.residual_branches
    norm = ctx.read("hc_norm.weight")
    down = ctx.read("input_mix_weight_down.weight")
    up = ctx.read("input_mix_weight_up.weight")
    n = rank + TILE if inject else rank
    di = torch.zeros(flat, n, dtype=torch.float32)
    di[:, :rank] = down.float().t()
    down_src = ["input_mix_weight_down.weight"]
    if inject:
        di[:, rank : rank + branches] = ctx.read("block_inject_weight.weight").float().t()
        down_src.append("block_inject_weight.weight")
    up_p = torch.zeros(n, flat, dtype=torch.float32)
    up_p[:rank] = up.float().t()
    scale = ((1.0 + norm.float()) / branches).reshape(1, 1, 1, flat).contiguous()
    down_name = f"{which}_down_inject" if inject else f"{which}_down"
    return [
        Out(
            f"{which}_norm_scale", scale, "fp32", "tile", _srcs(ctx, "hc_norm.weight"), {"value": "(1 + w) / hc_count"}
        ),
        Out(
            down_name,
            di.to(torch.bfloat16),
            dt,
            "tile",
            _srcs(ctx, *down_src),
            {"columns": "rank | inject | zeros" if inject else "rank"},
        ),
        Out(
            f"{which}_up",
            up_p.to(torch.bfloat16),
            dt,
            "tile",
            _srcs(ctx, "input_mix_weight_up.weight"),
            {"rows": "rank | zeros" if inject else "rank"},
        ),
    ]


def _hc_recipe(which: str, sub: str | None):
    outputs = (f"{which}_norm_scale", f"{which}_down_inject" if sub else f"{which}_down", f"{which}_up")

    @recipe(f"hc_{which}", 1, outputs, ("hc_dtype",))
    def hc(ctx: Ctx) -> list[Out]:
        """prefix = decoder layer prefix (attn/mlp) or the mixer prefix (terminal mixer)."""

        if sub:
            ctx = Ctx(ctx.cfg, ctx.src, f"{ctx.prefix}.{sub}", ctx.flags, ctx.chips)
        return _hc_weights(ctx, which, inject=bool(sub))

    return hc


_hc_recipe("attn", "attn_hyper_connection")
_hc_recipe("mlp", "mlp_hyper_connection")
_hc_recipe("mixer", None)


# ------------------------------------------------------------------------------------------------ MoE small tensors (prefix = layer)
@recipe("router", 1, ("router",), ("router_dtype",))
def router(ctx: Ctx) -> list[Out]:
    return [
        Out("router", _t(ctx.read("mlp.gate.weight")), ctx.flags.router_dtype, "tile", _srcs(ctx, "mlp.gate.weight"))
    ]


@recipe("shared", 1, ("shared_gate_up", "shared_down", "shared_scalar_gate"), ("dense_dtype",))
def shared(ctx: Ctx) -> list[Out]:
    """Shared expert TP over its intermediate dim (all chips, also under EP2xTP2): chip c owns rows [c*S, (c+1)*S) of gate/up
    and the same columns of down. ``shared_gate_up`` = ``[gate_c | up_c]`` [H, 2S]; scalar gate = ``W^T`` padded to one tile.
    """

    cfg, f = ctx.cfg, ctx.flags
    s = cfg.shared_expert_intermediate_size // ctx.chips
    gate, up, down = (ctx.read(f"mlp.shared_expert.{n}.weight") for n in ("gate_proj", "up_proj", "down_proj"))
    scalar = _t(ctx.read("mlp.shared_expert_gate.weight"))  # [H, 1]
    sl = lambda c: slice(c * s, (c + 1) * s)  # noqa: E731
    gu = {c: _t(torch.cat([gate[sl(c)], up[sl(c)]]).to(torch.bfloat16)) for c in range(ctx.chips)}
    dn = {c: _t(down[:, sl(c)].to(torch.bfloat16)) for c in range(ctx.chips)}
    names = lambda *r: _srcs(ctx, *(f"mlp.{x}" for x in r))  # noqa: E731
    return [
        Out(
            "shared_gate_up",
            gu,
            f.dense_dtype,
            "tile",
            names("shared_expert.gate_proj.weight", "shared_expert.up_proj.weight"),
        ),
        Out("shared_down", dn, f.dense_dtype, "tile", names("shared_expert.down_proj.weight")),
        Out(
            "shared_scalar_gate",
            _pad_cols(scalar.to(torch.bfloat16), TILE),
            "bf16",
            "tile",
            names("shared_expert_gate.weight"),
            {"note": "column 0 live, 31 zero columns"},
        ),
    ]


# ------------------------------------------------------------------------------------------------ routed experts (prefix = layer or mtp.layers.J)
def ring_maps(hidden: int, inter: int, ring: int):
    """(w0_w1 shard map, w2 shard map) for one expert block; = main ``bf4.ring_shard_maps`` = ``get_weight_core_shard_maps``."""

    ht, nt = hidden // TILE, inter // TILE
    w01 = [mcu._shard_tiles(nt, core, ring) for core in range(ring)]
    groups = -(-(-(-ht // ring)) // mcu.W2_TILES_PER_A2A_ITER_W)
    w2 = []
    for core in range(ring):
        tiles = mcu._w2_shard_tiles(ht, core, nt, ring)
        w2.append((tiles - (groups - 1) * mcu.W2_TILES_PER_A2A_ITER_W, groups * mcu.W2_TILES_PER_A2A_ITER_W - tiles))
    return w01, w2


def pack_experts(w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, ring: int):
    """[1,E,K,N] gate, up and [1,E,N,K] down -> the two packed tensors ``moe_compute`` takes (leading dim = ring bank)."""

    e, hidden, inter = w0.shape[1], w0.shape[2], w0.shape[3]
    w01_map, w2_map = ring_maps(hidden, inter, ring)
    return (
        mcu.prepare_w0_w1_tensor_for_moe_compute(w0, w1, 1, e, hidden, inter, w01_map),
        mcu.prepare_w2_tensor_for_moe_compute(w2, 1, e, inter, hidden, w2_map, w01_map),
    )


def _experts(ctx: Ctx, ep: int, names: tuple[str, str]) -> list[Out]:
    cfg, f = ctx.cfg, ctx.flags
    layout = cfg.moe_layout(ctx.chips, ep)
    big_i = cfg.expert_intermediate_size
    gu_name, dn_name = ctx.name("mlp.experts.gate_up_proj"), ctx.name("mlp.experts.down_proj")
    p01, p2 = {}, {}
    for chip in range(ctx.chips):
        (e0, e1), (a, b) = layout.chip_slice(chip)
        pick = (slice(e0, e1), slice(None), slice(None))
        gate_up = ctx.src.tensor_slice(gu_name, pick)  # [E, 2I, H]: gate rows [0, I), up rows [I, 2I)
        w0 = gate_up[:, a:b, :].transpose(1, 2).contiguous().to(torch.bfloat16)[None]  # [1, E, H, N]
        w1 = gate_up[:, big_i + a : big_i + b, :].transpose(1, 2).contiguous().to(torch.bfloat16)[None]
        del gate_up
        w2 = (
            ctx.src.tensor_slice(dn_name, pick)[:, :, a:b].transpose(1, 2).contiguous().to(torch.bfloat16)[None]
        )  # [1, E, N, H]
        p01[chip], p2[chip] = pack_experts(w0, w1, w2, f.ring)
        del w0, w1, w2
    meta = {
        "ep": layout.ep,
        "tp": layout.tp,
        "experts_per_chip": layout.experts_per_group,
        "inter_per_chip": layout.inter_per_chip,
        "ring": f.ring,
        "packer": "ttnn.experimental.moe_compute_utils.prepare_w0_w1/w2_tensor_for_moe_compute",
        "dims": "[ring bank, 1, experts, blocks, rows, 128]",
    }
    return [
        Out(names[0], p01, f.expert_dtype, "tile", (gu_name,), {**meta, "kind": "w0_w1"}),
        Out(names[1], p2, f.expert_dtype, "tile", (dn_name,), {**meta, "kind": "w2"}),
    ]


@recipe("experts_ep4", 1, ("experts_w0_w1", "experts_w2"), ("expert_dtype", "ring"))
def experts_ep4(ctx: Ctx) -> list[Out]:
    """EP over all chips: chip c holds experts [c*E/4, (c+1)*E/4) whole (64 of 256), BFP4, ring layout."""

    return _experts(ctx, ctx.chips, ("experts_w0_w1", "experts_w2"))


@recipe("experts_ep2tp2", 1, ("experts_ep2tp2_w0_w1", "experts_ep2tp2_w2"), ("expert_dtype", "ring"))
def experts_ep2tp2(ctx: Ctx) -> list[Out]:
    """EP2 x TP2: chip = ep_index * 2 + tp_index holds the experts of its group (128) and intermediate half tp_index (256)."""

    return _experts(ctx, ctx.chips // 2, ("experts_ep2tp2_w0_w1", "experts_ep2tp2_w2"))


# ------------------------------------------------------------------------------------------------ global tensors
@recipe("embedding", 1, ("embedding",))
def embedding(ctx: Ctx) -> list[Out]:
    """Replicated table [vocab, H] bf16, ROW_MAJOR (ttnn.embedding gather); one file, hard-linked per chip."""

    return [
        Out(
            "embedding",
            ctx.src.tensor(EMBEDDING_NAME).to(torch.bfloat16).contiguous(),
            "bf16",
            "row_major",
            (EMBEDDING_NAME,),
        )
    ]


@recipe("lm_head", 1, ("lm_head",), ("dense_dtype",))
def lm_head(ctx: Ctx) -> list[Out]:
    """Vocab-parallel: chip c holds ``W^T`` of rows [c*V/4, (c+1)*V/4) = [H, 62080]."""

    vocab = ctx.cfg.vocab_size // ctx.chips
    chips = {
        c: _t(ctx.src.tensor_slice(LM_HEAD_NAME, (slice(c * vocab, (c + 1) * vocab), slice(None))).to(torch.bfloat16))
        for c in range(ctx.chips)
    }
    return [Out("lm_head", chips, ctx.flags.dense_dtype, "tile", (LM_HEAD_NAME,))]


# ------------------------------------------------------------------------------------------------ MTP input fusion (prefix = "mtp")
MTP_OUTPUTS = ("mtp_pre_fc_norm_embedding", "mtp_pre_fc_norm_hidden", "mtp_fc_embedding", "mtp_fc_hidden")


@recipe("mtp_fuse", 1, MTP_OUTPUTS, ("dense_dtype",))
def mtp_fuse(ctx: Ctx) -> list[Out]:
    """Replicated: the two pre-fc norms (gamma = 1 + w; hidden norm granularity per stream vs global is D-7, same weights) and
    ``fc_embedding`` / ``fc_hidden`` as ``W^T`` [H, H] (fc_hidden is shared by the 4 streams)."""

    f = ctx.flags
    return [
        Out(
            "mtp_pre_fc_norm_embedding",
            _gamma(ctx.read("pre_fc_norm_embedding.weight")),
            "fp32",
            "row_major",
            _srcs(ctx, "pre_fc_norm_embedding.weight"),
            {"gamma": "1 + w"},
        ),
        Out(
            "mtp_pre_fc_norm_hidden",
            _gamma(ctx.read("pre_fc_norm_hidden.weight")),
            "fp32",
            "row_major",
            _srcs(ctx, "pre_fc_norm_hidden.weight"),
            {"gamma": "1 + w"},
        ),
        Out(
            "mtp_fc_embedding",
            _t(ctx.read("fc_embedding.weight")),
            f.dense_dtype,
            "tile",
            _srcs(ctx, "fc_embedding.weight"),
        ),
        Out("mtp_fc_hidden", _t(ctx.read("fc_hidden.weight")), f.dense_dtype, "tile", _srcs(ctx, "fc_hidden.weight")),
    ]


# ------------------------------------------------------------------------------------------------ PLE device projections (prefix = layer)
PLE_OUTPUTS = ("ple_kv", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv_taps")


@recipe("ple", 1, PLE_OUTPUTS, ("ple_dtype",))
def ple(ctx: Ctx) -> list[Out]:
    """Device half of the n-gram PLE (b2-ple RESULT s4, option A: every chip computes the whole block, replicated):
    ``ple_kv`` = ``[Wk ; Wv]^T`` merged [H_ple, 4H + H] (key 8192 | value 2048 columns), the three group norms as fp32
    ``1 + w`` [4H], the dilated conv taps [4H, kernel]. The 41 GB n-gram table and the three I64 hash tensors are NOT converted:
    the host path (``ttnn/ple_host.py``) reads them in place from the checkpoint."""

    p = lambda n: f"ple.{n}"  # noqa: E731
    key, value = ctx.read(p("key_proj.weight")), ctx.read(p("value_proj.weight"))
    norms = {n: ctx.read(p(f"{n}.weight")) for n in ("norm_key", "norm_query", "norm_conv")}
    conv = ctx.read(p("conv1d.weight"))
    gam = lambda n: Out(
        f"ple_{n}",
        _gamma(norms[n]),
        "fp32",
        "row_major",
        _srcs(ctx, p(f"{n}.weight")),
        {"gamma": "1 + w", "groups": ctx.cfg.residual_branches},
    )  # noqa: E731
    return [
        Out(
            "ple_kv",
            torch.cat([_t(key), _t(value)], 1).to(torch.bfloat16),
            ctx.flags.ple_dtype,
            "tile",
            _srcs(ctx, p("key_proj.weight"), p("value_proj.weight")),
            {"columns": ["key", "value"]},
        ),
        gam("norm_key"),
        gam("norm_query"),
        gam("norm_conv"),
        Out(
            "ple_conv_taps",
            conv[:, 0, :].contiguous().to(torch.bfloat16),
            "bf16",
            "row_major",
            _srcs(ctx, p("conv1d.weight")),
            {"rows": "channel", "cols": "tap j (dilated by ngram_size)"},
        ),
    ]


# ------------------------------------------------------------------------------------------------ units
@dataclass(frozen=True)
class Unit:
    name: str
    steps: tuple[tuple[str, str], ...]  # (recipe name, checkpoint prefix)


def _layer_steps(
    cfg: Qwen4Config, flags: Flags, prefix: str, kind: str, layer: int | None = None
) -> tuple[tuple[str, str], ...]:
    steps = [
        ("qsa" if kind == FULL else "gdn", prefix),
        ("hc_attn", prefix),
        ("hc_mlp", prefix),
        ("router", prefix),
        ("shared", prefix),
    ]
    if layer in cfg.ple_layers:
        steps.append(("ple", prefix))
    if flags.moe_split in ("ep4", "both"):
        steps.append(("experts_ep4", prefix))
    if flags.moe_split in ("ep2tp2", "both"):
        steps.append(("experts_ep2tp2", prefix))
    return tuple(steps)


def units(cfg: Qwen4Config, flags: Flags) -> dict[str, Unit]:
    """Every unit of the model: ``global``, ``layer00``..., ``mtp0``..."""

    out = {"global": Unit("global", (("embedding", LM), ("lm_head", ""), ("hc_mixer", FINAL_MIXER_PREFIX)))}
    for layer in range(cfg.num_hidden_layers):
        out[f"layer{layer:02d}"] = Unit(
            f"layer{layer:02d}", _layer_steps(cfg, flags, f"{LM}.layers.{layer}", cfg.layer_types[layer], layer)
        )
    for j, kind in enumerate(cfg.mtp_layer_types):
        steps = (("mtp_fuse", MTP_PREFIX), ("hc_mixer", f"{MTP_PREFIX}.hyper_connection_mixer"))
        out[f"mtp{j}"] = Unit(f"mtp{j}", steps + _layer_steps(cfg, flags, f"{MTP_PREFIX}.layers.{j}", kind))
    return out
