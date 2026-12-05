# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""CPU re-assembly of the per-chip files into the reference tensors (gate 2) and the comparison against the checkpoint.

``CHECKS[recipe](ctx, load)`` re-reads the SOURCE tensors from ``ctx.src`` (the reference), re-assembles the dequantized
per-chip files returned by ``load(tensor_name) -> {chip: torch.Tensor}`` back into checkpoint layout (inverse of the recipe,
written independently of it; the routed-expert ring layout is inverted by packing an index-valued probe through the very
same packer), and returns ``Result`` rows. Exact dtypes (bf16/fp32) must match bit for bit; bfp8/bfp4 must stay within the
host packer's rounding bound: ``|err| <= 2^-7`` (bfp8) / ``2^-3`` (bfp4) of the max |value| of the aligned 16-element group
along the last dim (measured as the worst case of the packers, ``store.QUANT_BOUND``). Replicated tensors must be identical
on every chip. ``cat`` / coverage counters make a swapped, missing or duplicated shard fail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import EMBEDDING_NAME, LM_HEAD_NAME
from models.demos.blackhole.qwen4_35b_a3b.config import TILE
from models.demos.blackhole.qwen4_35b_a3b.convert.recipes import Ctx, pack_experts
from models.demos.blackhole.qwen4_35b_a3b.convert.store import GROUP, QUANT_BOUND

Load = Callable[[str], dict[int, torch.Tensor]]


@dataclass
class Result:
    label: str
    dtype: str
    ok: bool
    max_ratio: float  # max |err| / group max (0 for exact dtypes that match)
    rel_l2: float
    pcc: float
    detail: str = ""


def _slabs(n: int, size: int):
    for lo in range(0, n, size):
        yield slice(lo, min(n, lo + size))


def close(label: str, got: torch.Tensor, ref: torch.Tensor, dtype: str) -> Result:
    """Compare a re-assembled tensor with the reference (see module docstring for the rule)."""

    if tuple(got.shape) != tuple(ref.shape):
        return Result(
            label, dtype, False, float("inf"), float("inf"), 0.0, f"shape {tuple(got.shape)} != {tuple(ref.shape)}"
        )
    bound = QUANT_BOUND[dtype]
    if bound == 0.0:
        ok = torch.equal(got.to(ref.dtype), ref)
        return Result(label, dtype, ok, 0.0 if ok else float("inf"), 0.0 if ok else float("inf"), 1.0 if ok else 0.0)
    ok, max_ratio, err2, ref2, n, sx, sy, sxx, syy, sxy = True, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0
    step = max(1, (1 << 24) // max(1, ref[0].numel()))  # ~16M elements per slab bounds the float32/float64 temporaries
    for s in _slabs(ref.shape[0], step):
        r, g = ref[s].float(), got[s].float()
        width = GROUP if r.shape[-1] % GROUP == 0 else r.shape[-1]  # no whole 16-groups: the row max is the group
        rg, gg = r.reshape(*r.shape[:-1], -1, width), g.reshape(*r.shape[:-1], -1, width)
        gmax = rg.abs().amax(-1, keepdim=True)
        err = (gg - rg).abs()
        ok &= bool((err <= bound * gmax * (1 + 1e-6)).all())
        max_ratio = max(max_ratio, (err / gmax.clamp_min(1e-30)).masked_fill(gmax == 0, 0).max().item())
        r64, g64 = r.double(), g.double()
        err2 += (g64 - r64).square().sum().item()
        ref2 += r64.square().sum().item()
        n += r.numel()
        sx, sy, sxy = sx + g64.sum().item(), sy + r64.sum().item(), sxy + (g64 * r64).sum().item()
        sxx, syy = sxx + g64.square().sum().item(), syy + r64.square().sum().item()
    cov, vx, vy = n * sxy - sx * sy, n * sxx - sx * sx, n * syy - sy * sy
    pcc = cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else 1.0
    return Result(label, dtype, bool(ok), max_ratio, (err2 / ref2) ** 0.5 if ref2 else 0.0, pcc)


def replicated(label: str, per_chip: dict[int, torch.Tensor]) -> Result:
    first = per_chip[0]
    ok = all(torch.equal(t, first) for c, t in per_chip.items() if c)
    return Result(
        label + " (identical on all chips)", "exact", ok, 0.0 if ok else float("inf"), 0.0, 1.0 if ok else 0.0
    )


def _cat(per_chip: dict[int, torch.Tensor], dim: int, lo: int = 0, hi: int | None = None) -> torch.Tensor:
    """Concatenate chips 0..n-1 along ``dim`` after taking ``[lo:hi]`` of ``dim`` from each (e.g. the live columns)."""

    sel = lambda t: t.narrow(dim, lo, (hi if hi is not None else t.shape[dim]) - lo)  # noqa: E731
    return torch.cat([sel(per_chip[c]) for c in sorted(per_chip)], dim)


CHECKS: dict[str, Callable[[Ctx, Load], list[Result]]] = {}


def check(name: str):
    def register(fn):
        CHECKS[name] = fn
        return fn

    return register


def _gamma_ref(w: torch.Tensor) -> torch.Tensor:
    return 1.0 + w.float()


# ------------------------------------------------------------------------------------------------ GDN
@check("gdn")
def check_gdn(ctx: Ctx, load: Load) -> list[Result]:
    cfg, f = ctx.cfg, ctx.flags
    tp = ctx.chips
    r = lambda n: ctx.read(f"linear_attn.{n}")  # noqa: E731
    qk, vw, hv = cfg.gdn_qk_width // tp, cfg.gdn_value_width // tp, cfg.gdn_value_heads // tp
    pad = -(-hv // TILE) * TILE
    gin = load("gdn_in")
    a0, b0 = 2 * qk + 2 * vw, 2 * qk + 2 * vw + pad
    out = []
    pads_zero = all(not gin[c][:, a0 + hv : b0].any() and not gin[c][:, b0 + hv :].any() for c in gin)
    out.append(Result("gdn_in pad columns are zero", "exact", pads_zero, 0.0, 0.0, 1.0))
    q, k = _cat(gin, 1, 0, qk), _cat(gin, 1, qk, 2 * qk)
    v, z = _cat(gin, 1, 2 * qk, 2 * qk + vw), _cat(gin, 1, 2 * qk + vw, 2 * qk + 2 * vw)
    a, b = _cat(gin, 1, a0, a0 + hv), _cat(gin, 1, b0, b0 + hv)
    out.append(close("gdn_in q|k|v", torch.cat([q, k, v], 1), r("in_proj_qkv.weight").t(), f.dense_dtype))
    out.append(close("gdn_in z", z, r("in_proj_z.weight").t(), f.dense_dtype))
    out.append(close("gdn_in a", a, r("in_proj_a.weight").t(), f.dense_dtype))
    out.append(close("gdn_in b", b, r("in_proj_b.weight").t(), f.dense_dtype))
    taps = load("gdn_conv_taps")  # chip: [K, qk|qk|vw channels]
    conv = torch.cat([_cat(taps, 1, 0, qk), _cat(taps, 1, qk, 2 * qk), _cat(taps, 1, 2 * qk, 2 * qk + vw)], 1).t()
    out.append(close("gdn_conv_taps", conv, r("conv1d.weight")[:, 0, :], "bf16"))
    out.append(close("gdn_dt_bias", _cat(load("gdn_dt_bias"), 0), r("dt_bias").float(), "fp32"))
    out.append(close("gdn_neg_exp_A", _cat(load("gdn_neg_exp_A"), 0), -r("A_log").float().exp(), "fp32"))
    norm = load("gdn_norm")
    out += [replicated("gdn_norm", norm), close("gdn_norm", norm[0], r("norm.weight"), "bf16")]
    out.append(close("gdn_out", _cat(load("gdn_out"), 0), r("out_proj.weight").t(), f.dense_dtype))
    return out


# ------------------------------------------------------------------------------------------------ QSA
@check("qsa")
def check_qsa(ctx: Ctx, load: Load) -> list[Result]:
    cfg, f = ctx.cfg, ctx.flags
    geom = cfg.qsa_geometry(ctx.chips)
    d, kv_tp = cfg.qsa_head_dim, geom.kv_tp
    qw, kw = geom.q_width_per_chip, geom.kv_width_per_chip
    r = lambda n: ctx.read(f"self_attn.{n}")  # noqa: E731
    qkvgi = load("qsa_qkvgi")
    out = []
    # every DP group must hold the same weights as group 0 (chip = dp * kv_tp + kv_index)
    qout = load("qsa_out")
    for c in range(kv_tp, ctx.chips):
        same = torch.equal(qkvgi[c], qkvgi[c % kv_tp]) and torch.equal(qout[c], qout[c % kv_tp])
        out.append(
            Result(
                f"qsa chip {c} == chip {c % kv_tp} (same kv head)",
                "exact",
                same,
                0.0 if same else float("inf"),
                0.0,
                1.0 if same else 0.0,
            )
        )
    heads = {h: qkvgi[h] for h in range(kv_tp)}  # one chip per kv head
    iw = geom.index_heads_per_chip * cfg.index_head_dim + cfg.index_head_dim  # index_q | index_k
    pieces = lambda lo, hi: torch.cat([heads[h][:, lo:hi] for h in range(kv_tp)], 1)  # noqa: E731
    qg_t = r("q_proj.weight").t()  # [H, heads * 2D], per-head [q | gate] columns (HF order)
    if f.qsa_order == "chain":  # QsaChipStock offsets: index_q | index_k | q+gate (per head) | k | v
        o_k, o_v = iw + 2 * qw, iw + 2 * qw + kw
        out.append(close("qsa q|gate (per-head interleaved)", pieces(iw, o_k), qg_t, f.dense_dtype))
        idx_cols = lambda h: heads[h][:, :iw]  # noqa: E731
    else:  # wconv v1: q heads | gate heads | k | v | index_q | index_k
        o_k, o_v = 2 * qw, 2 * qw + kw
        qg_ref = r("q_proj.weight").reshape(cfg.qsa_query_heads, 2, d, -1)  # [heads, q|gate, D, H]
        out.append(close("qsa q", pieces(0, qw), qg_ref[:, 0].reshape(-1, qg_ref.shape[-1]).t(), f.dense_dtype))
        out.append(close("qsa gate", pieces(qw, 2 * qw), qg_ref[:, 1].reshape(-1, qg_ref.shape[-1]).t(), f.dense_dtype))
        idx_cols = lambda h: heads[h][:, 2 * qw + 2 * kw :]  # noqa: E731
    out.append(close("qsa k", pieces(o_k, o_k + kw), r("k_proj.weight").t(), f.dense_dtype))
    out.append(close("qsa v", pieces(o_v, o_v + kw), r("v_proj.weight").t(), f.dense_dtype))
    idx_ref = r("indexer.index_qk_proj.weight").t()
    for h in range(kv_tp):
        out.append(close(f"qsa index q|k (kv chip {h})", idx_cols(h), idx_ref, f.dense_dtype))
    out.append(close("qsa_out", torch.cat([qout[h] for h in range(kv_tp)], 0), r("o_proj.weight").t(), f.dense_dtype))
    for name, rel in (
        ("qsa_q_norm", "q_norm.weight"),
        ("qsa_k_norm", "k_norm.weight"),
        ("qsa_idx_q_norm", "indexer.q_layernorm.weight"),
        ("qsa_idx_k_norm", "indexer.k_layernorm.weight"),
    ):
        g = load(name)
        out += [replicated(name, g), close(name, g[0], _gamma_ref(r(rel)), "fp32")]
    return out


# ------------------------------------------------------------------------------------------------ HC
def _check_hc(which: str, sub: str | None):
    def run(ctx: Ctx, load: Load) -> list[Result]:
        cfg, dt = ctx.cfg, ctx.flags.hc_dtype
        flat, rank, branches = cfg.residual_width, cfg.residual_rank, cfg.residual_branches
        p = lambda n: ctx.read(f"{sub}.{n}" if sub else n)  # noqa: E731
        scale = load(f"{which}_norm_scale")
        n = rank + TILE if sub else rank
        exp_down = torch.zeros(flat, n)
        exp_down[:, :rank] = p("input_mix_weight_down.weight").float().t()
        if sub:
            exp_down[:, rank : rank + branches] = p("block_inject_weight.weight").float().t()
        exp_up = torch.zeros(n, flat)
        exp_up[:rank] = p("input_mix_weight_up.weight").float().t()
        down, up = load(f"{which}_down_inject" if sub else f"{which}_down"), load(f"{which}_up")
        return [
            replicated(f"{which}_norm_scale", scale),
            close(
                f"{which}_norm_scale",
                scale[0],
                ((1.0 + p("hc_norm.weight").float()) / branches).reshape(1, 1, 1, flat),
                "fp32",
            ),
            replicated(f"{which}_down", down),
            close(f"{which}_down", down[0], exp_down.to(torch.bfloat16), dt),
            replicated(f"{which}_up", up),
            close(f"{which}_up", up[0], exp_up.to(torch.bfloat16), dt),
        ]

    return run


CHECKS["hc_attn"] = _check_hc("attn", "attn_hyper_connection")
CHECKS["hc_mlp"] = _check_hc("mlp", "mlp_hyper_connection")
CHECKS["hc_mixer"] = _check_hc("mixer", None)


# ------------------------------------------------------------------------------------------------ MoE small
@check("router")
def check_router(ctx: Ctx, load: Load) -> list[Result]:
    g = load("router")
    return [replicated("router", g), close("router", g[0], ctx.read("mlp.gate.weight").t(), ctx.flags.router_dtype)]


@check("shared")
def check_shared(ctx: Ctx, load: Load) -> list[Result]:
    f = ctx.flags
    s = ctx.cfg.shared_expert_intermediate_size // ctx.chips
    gu = load("shared_gate_up")
    gate = torch.cat([gu[c][:, :s] for c in sorted(gu)], 1)
    up = torch.cat([gu[c][:, s:] for c in sorted(gu)], 1)
    r = lambda n: ctx.read(f"mlp.shared_expert.{n}.weight")  # noqa: E731
    sc = load("shared_scalar_gate")
    pad_zero = not sc[0][:, 1:].any()
    return [
        close("shared gate", gate, r("gate_proj").t(), f.dense_dtype),
        close("shared up", up, r("up_proj").t(), f.dense_dtype),
        close("shared down", _cat(load("shared_down"), 0), r("down_proj").t(), f.dense_dtype),
        replicated("shared_scalar_gate", sc),
        close("shared_scalar_gate", sc[0][:, :1], ctx.read("mlp.shared_expert_gate.weight").t(), "bf16"),
        Result("shared_scalar_gate pad columns are zero", "exact", pad_zero, 0.0, 0.0, 1.0),
    ]


# ------------------------------------------------------------------------------------------------ routed experts
def unpack_experts(p01: torch.Tensor, p2: torch.Tensor, hidden: int, inter: int, ring: int):
    """Invert the moe_compute packing: packed tensors with leading dim = ring bank, experts on dim 2 -> float32
    gate/up ``[E, K, N]`` and down ``[E, N, K]``. The permutation is obtained by packing an index-valued probe (value =
    1 + flat source index, 0 = padding) through the same packer, so padding rows are skipped and every source element must
    appear exactly once."""

    kn = hidden * inter
    probe0 = torch.arange(1, kn + 1, dtype=torch.int32).view(1, 1, hidden, inter)
    probe2 = torch.arange(1, kn + 1, dtype=torch.int32).view(1, 1, inter, hidden)
    q01, q2 = pack_experts(probe0, probe0 + kn, probe2, ring)
    e = p01.shape[2]

    def invert(packed, probe, parts):
        flat = packed[:, 0].permute(1, 0, 2, 3, 4).reshape(e, -1).float()  # [E, bank * blocks * rows * 128]
        index = probe[:, 0, 0].reshape(-1)
        pos = (index > 0).nonzero().squeeze(1)
        value = index[pos].long() - 1
        outs = []
        for part in range(parts):
            sel = (value >= part * kn) & (value < (part + 1) * kn)
            if int(sel.sum()) != kn or len(torch.unique(value[sel])) != kn:
                raise AssertionError(f"packing is not a permutation of part {part}: {int(sel.sum())} of {kn} elements")
            full = torch.zeros(e, kn)
            full[:, value[sel] - part * kn] = flat[:, pos[sel]]
            outs.append(full)
        return outs

    w0, w1 = invert(p01, q01, 2)
    (w2,) = invert(p2, q2, 1)
    return w0.view(e, hidden, inter), w1.view(e, hidden, inter), w2.view(e, inter, hidden)


def _check_experts(names: tuple[str, str], ep_of: Callable[[int], int]):
    def run(ctx: Ctx, load: Load) -> list[Result]:
        cfg, f = ctx.cfg, ctx.flags
        layout = cfg.moe_layout(ctx.chips, ep_of(ctx.chips))
        hidden, big_i, n_exp = cfg.hidden_size, cfg.expert_intermediate_size, cfg.num_experts
        p01, p2 = load(names[0]), load(names[1])
        w0 = torch.zeros(n_exp, hidden, big_i)
        w1 = torch.zeros(n_exp, hidden, big_i)
        w2 = torch.zeros(n_exp, big_i, hidden)
        seen = torch.zeros(n_exp, big_i, dtype=torch.int32)
        for chip in range(ctx.chips):
            (e0, e1), (a, b) = layout.chip_slice(chip)
            c0, c1, c2 = unpack_experts(p01[chip], p2[chip], hidden, b - a, f.ring)
            if c0.shape[0] != e1 - e0:
                raise AssertionError(f"chip {chip} holds {c0.shape[0]} experts, layout says {e1 - e0}")
            w0[e0:e1, :, a:b], w1[e0:e1, :, a:b], w2[e0:e1, a:b, :] = c0, c1, c2
            seen[e0:e1, a:b] += 1
        covered = bool((seen == 1).all())
        gu_name, dn_name = ctx.name("mlp.experts.gate_up_proj"), ctx.name("mlp.experts.down_proj")
        out = [
            Result(
                "experts: every (expert, intermediate col) held by exactly one chip",
                "exact",
                covered,
                0.0 if covered else float("inf"),
                0.0,
                1.0 if covered else 0.0,
            )
        ]
        step = 32  # experts per slab of the reference read (bounds RSS)
        acc = {k: [] for k in ("gate", "up", "down")}
        for s in _slabs(n_exp, step):
            gate_up = ctx.src.tensor_slice(gu_name, (s, slice(None), slice(None)))
            down = ctx.src.tensor_slice(dn_name, (s, slice(None), slice(None)))
            acc["gate"].append(close("g", w0[s], gate_up[:, :big_i].transpose(1, 2), f.expert_dtype))
            acc["up"].append(close("u", w1[s], gate_up[:, big_i:].transpose(1, 2), f.expert_dtype))
            acc["down"].append(close("d", w2[s], down.transpose(1, 2), f.expert_dtype))
        for k, rows in acc.items():  # combine slab results
            out.append(
                Result(
                    f"experts {k} ({names[0].split('_w0')[0]})",
                    f.expert_dtype,
                    all(x.ok for x in rows),
                    max(x.max_ratio for x in rows),
                    max(x.rel_l2 for x in rows),
                    min(x.pcc for x in rows),
                )
            )
        return out

    return run


CHECKS["experts_ep4"] = _check_experts(("experts_w0_w1", "experts_w2"), lambda chips: chips)
CHECKS["experts_ep2tp2"] = _check_experts(("experts_ep2tp2_w0_w1", "experts_ep2tp2_w2"), lambda chips: chips // 2)


@check("ple")
def check_ple(ctx: Ctx, load: Load) -> list[Result]:
    cfg = ctx.cfg
    r = lambda n: ctx.read(f"ple.{n}")  # noqa: E731
    kv = load("ple_kv")
    key_width = cfg.residual_width
    out = [
        replicated("ple_kv", kv),
        close("ple key_proj", kv[0][:, :key_width], r("key_proj.weight").t(), ctx.flags.ple_dtype),
        close("ple value_proj", kv[0][:, key_width:], r("value_proj.weight").t(), ctx.flags.ple_dtype),
    ]
    for n in ("norm_key", "norm_query", "norm_conv"):
        g = load(f"ple_{n}")
        out += [replicated(f"ple_{n}", g), close(f"ple_{n}", g[0], _gamma_ref(r(f"{n}.weight")), "fp32")]
    taps = load("ple_conv_taps")
    out += [replicated("ple_conv_taps", taps), close("ple_conv_taps", taps[0], r("conv1d.weight")[:, 0, :], "bf16")]
    return out


# ------------------------------------------------------------------------------------------------ global
@check("embedding")
def check_embedding(ctx: Ctx, load: Load) -> list[Result]:
    g = load("embedding")
    return [
        replicated("embedding", g),
        close("embedding", g[0], ctx.src.tensor(EMBEDDING_NAME).to(torch.bfloat16), "bf16"),
    ]


@check("lm_head")
def check_lm_head(ctx: Ctx, load: Load) -> list[Result]:
    vocab = ctx.cfg.vocab_size // ctx.chips
    g = load("lm_head")
    out = []
    for c in sorted(g):  # per vocab slab: bounded memory
        ref = ctx.src.tensor_slice(LM_HEAD_NAME, (slice(c * vocab, (c + 1) * vocab), slice(None))).t()
        out.append(close(f"lm_head chip {c} vocab slab", g[c], ref, ctx.flags.dense_dtype))
    return out


@check("mtp_fuse")
def check_mtp_fuse(ctx: Ctx, load: Load) -> list[Result]:
    f, out = ctx.flags, []
    for name, rel in (
        ("mtp_pre_fc_norm_embedding", "pre_fc_norm_embedding.weight"),
        ("mtp_pre_fc_norm_hidden", "pre_fc_norm_hidden.weight"),
    ):
        g = load(name)
        out += [replicated(name, g), close(name, g[0], _gamma_ref(ctx.read(rel)), "fp32")]
    for name, rel in (("mtp_fc_embedding", "fc_embedding.weight"), ("mtp_fc_hidden", "fc_hidden.weight")):
        g = load(name)
        out += [replicated(name, g), close(name, g[0], ctx.read(rel).t(), f.dense_dtype)]
    return out


# ------------------------------------------------------------------------------------------------ driver
def verify_units(ckpt, root, names: str, flags, log=print) -> list[tuple[str, str, Result]]:
    """Re-assemble every recipe output of the selected units from the files under ``root`` and compare with the checkpoint."""

    from pathlib import Path

    from models.demos.blackhole.qwen4_35b_a3b.convert import store
    from models.demos.blackhole.qwen4_35b_a3b.convert.recipes import units
    from models.demos.blackhole.qwen4_35b_a3b.convert.run import select_units

    rows = []
    plan = units(ckpt.config, flags)
    for unit in select_units(ckpt.config, names, flags):
        unit_dir = Path(root) / unit
        for recipe_name, prefix in plan[unit].steps:
            results = CHECKS[recipe_name](
                Ctx(ckpt.config, ckpt, prefix, flags), lambda n, d=unit_dir: store.load_torch(d, n, verify=True)
            )
            for r in results:
                rows.append((unit, recipe_name, r))
                log(
                    f"{'OK ' if r.ok else 'BAD'} {unit}/{recipe_name}: {r.label} [{r.dtype}] max|err|/gmax={r.max_ratio:.3g} relL2={r.rel_l2:.3g} pcc={r.pcc:.6f} {r.detail}"
                )
    return rows
