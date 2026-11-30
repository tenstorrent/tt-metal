# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host only (HY4_MOCK=1: no board). What the FORMAT OF X4's PARTIALS ON THE FABRIC does to ctx, to the attention
half's output and to the logits: fused/model/tests/host_own_rows.py's control (the reference fed the golden's tokens,
every layer attending over its own rows, rows through the nearest-rounding pack, experts as the decode streams hold
them) with the attention's ctx computed the way P2 computes it:

    a position's rows are dealt over the 32 chips (HY4_WIRE_SPREAD: "mod", row j on chip j % 32, the AgentX kind of
    spread; "stripe", blocks of 128 positions a chip as the cache holds them); every chip's partial (O, max, sum) per
    head, packed BF16; column stage: the chip of mesh row g merges its own partial of head group g with the 7 that
    come over the fabric, in the model's fixed order (column order "rot": rows g - 1, g - 2, ..), every merge in
    Float32 and packed BF16; row stage: the column result with the 3 that come over the fabric, in index order; the
    sink and the division; of the result the chip's 2 heads.

A variant is the wire's format for the O tiles of every partial that crosses the fabric (the max / sum tile stays
BF16 in each: m and s share a block with zeros):

    ref    the reference attention (no partials): host_own_rows.py's "near.bfp4"
    bf16   as the device sends them today
    bfp8   block-float, a shared exponent per 16 consecutive latent columns of a head, sign + 7 bits, round to nearest
           (the host model of ttnn's conversion: tests/test_control_rows.py bfp_term)
    bfp8t  BFP8 with the mantissa cut toward zero (a packer that does not round)
    bfp8a  BFP8 as the device's PACKER makes it (the rule fitted on rung R1's tensors, exact on its 4,096 elements): a
           value is rounded up when what is cut is at least half a step less one unit of its own last BF16 bit, a
           carry raises the block's exponent: a ONE-SIDED bias (about + 0.3 % on a block's top values, + 0.8 % below)
    bf16o  the BF16 wire with the partners merged in ANOTHER ORDER (column: rows g + 1, g + 2, ..; row: descending):
           the yardstick, what a change of the rounding order alone does

    HY4_ROPE_PAIRING=interleaved HY4_GOLDEN_DIR=<golden_interleaved> HY4_CHAIN_LAYERS=6 HY4_CHAIN_PROMPT=1000 \\
    HY4_WIRE_VARIANTS=ref,bf16,bfp8 TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_galaxy.yaml> pytest <this file>

Logs (HY4_WIRE): per layer, at the bf16 variant's own inputs, ctx and the half's output with every other wire against
the bf16 wire (ONE layer's effect: pcc, the largest and the rms error relative to the rms of the value) and against
the reference attention; then the free-running variants against the golden and against each other at the head.
The device's BF16 packs are modelled as round to nearest (HY4_WIRE_PACK=trunc: cut toward zero); both wires get the
same model, so the difference between them is the wire's.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.ihc_site.op import golden_post, golden_pre
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_layer import DenseWeights
from models.experimental.hy4_preview.fused.model.tests.test_chain import (
    LAYERS,
    PROMPT,
    head_reference,
    host_logits,
    site,
)
from models.experimental.hy4_preview.fused.model.tests.test_control_rows import (
    E,
    Experts,
    plain_format,
    routed_format,
    store,
)
from models.experimental.hy4_preview.fused.moe import layout as ML
from models.experimental.hy4_preview.fused.sparse_mla.layout import EMPTY_MAX
from models.experimental.hy4_preview.fused.sparse_mla.tests.test_attend import _checkpoint_reference
from models.experimental.hy4_preview.reference import hf_harness
from models.experimental.hy4_preview.reference.attention import rms_norm, rope_pairing
from models.experimental.hy4_preview.reference.ihc import IHCConfig
from models.experimental.hy4_preview.tests.common import hy4_tensors, pcc

VARIANTS = [v for v in os.environ.get("HY4_WIRE_VARIANTS", "").split(",") if v]
SPREAD = os.environ.get("HY4_WIRE_SPREAD", "mod")
PACK = os.environ.get("HY4_WIRE_PACK", "nearest")
OUT = os.environ.get("HY4_WIRE_OUT") or f"generated/hy4_preview/logs/x4_wire_L{LAYERS}_P{PROMPT}.pt"
TOPK, CHIPS, ROWS, COLS, GROUPS, LAT = 2048, 32, 8, 4, 8, 512


def bf16(x):
    """x as the device packs it into a BF16 buffer."""
    if PACK == "trunc":
        bits = x.float().contiguous().view(torch.int32)
        return (bits & ~0xFFFF).view(torch.float32)
    return x.to(torch.bfloat16).float()


def bfp8(o, cut=False):
    """o [..., 512] as BFP8 tiles of [8 heads, 32]: a shared exponent per 16 consecutive columns of a head's row,
    sign + 7 mantissa bits, round to nearest, the mantissa clamped (test_control_rows.py bfp_term with 8 bits).
    cut: the mantissa cut toward zero instead (a packer that does not round)."""
    b = o.reshape(*o.shape[:-1], -1, 16)
    mag = b.abs()
    amax = mag.amax(-1, keepdim=True)
    step = torch.pow(2.0, torch.floor(torch.log2(amax.clamp(min=1e-30))) - 6)
    q = (torch.floor(mag / step) if cut else torch.round(mag / step)).clamp_(max=127.0) * step
    return (torch.where(amax > 0, q, torch.zeros_like(q)) * torch.sign(b)).reshape(o.shape)


def bfp8a(o):
    """o [..., 512] (BFloat16 values) as the device's PACKER makes BFP8 tiles of it: the rule fitted on rung R1's
    tensors (tests/test_wire_probe.py bfp8 "dev": 0 of 4,096 elements differ from the board's packed tiles). A block's
    exponent is its largest magnitude's; a value s binades below it is cut to its steps and rounded UP when what is
    cut is at least half a step LESS ONE UNIT OF THE VALUE'S OWN LAST BFloat16 BIT (s >= 1; half a step for s = 0); a
    block whose top rounds past the mantissa's maximum takes the next exponent and is rounded again by the same
    rule. It is not round-to-nearest: every inexact value's chance of going up is above a half."""
    b = o.reshape(*o.shape[:-1], -1, 16).double()
    mag = b.abs()
    amax = mag.amax(-1, keepdim=True)
    e = torch.floor(torch.log2(amax.clamp(min=1e-300)))
    own = torch.floor(torch.log2(mag.clamp(min=1e-300)))

    def at(exp):
        step = torch.pow(2.0, exp - 6)
        s = (exp - own).clamp(min=0)
        m = mag / step
        whole = torch.floor(m)
        cut = m - whole
        half = torch.where(s >= 1, 0.5 - torch.pow(2.0, -(s + 1)), torch.full_like(s, 0.5))
        return whole + ((cut >= half) & (cut > 0)).double(), step

    q, step = at(e)
    carry = q.amax(-1, keepdim=True) > 127.0
    q2, step2 = at(e + 1)
    q, step = torch.where(carry, q2, q), torch.where(carry, step2, step)
    return (torch.where(amax > 0, q * step, torch.zeros_like(q)) * torch.sign(b)).float().reshape(o.shape)


# (O on the wire, merge order). bfp8t: BFP8 with the mantissa cut toward zero (what a packer that does not round
# would send: every travelling O biased low)
WIRES = {
    "bf16": (lambda o: o, 0),
    "bfp8": (bfp8, 0),
    "bf16o": (lambda o: o, 1),
    "bfp8t": (lambda o: bfp8(o, cut=True), 0),
    "bfp8a": (bfp8a, 0),
}


def chip_partials(q_lat, rows, scale):
    """Every chip's partial of one position: O [32, 64, 512], m [32, 64], s [32, 64], packed BF16."""
    n = rows.shape[0]
    j = torch.arange(n)
    owner = j % CHIPS if SPREAD == "mod" else (j // 128) % CHIPS
    logits = q_lat.to(torch.bfloat16).float() @ rows.t()  # [64, n], unscaled
    mine = owner[None, :] == torch.arange(CHIPS)[:, None]  # [32, n]
    per = torch.where(mine[:, None, :], logits[None], torch.full((), float("-inf")))  # [32, 64, n]
    m = per.amax(-1)
    empty = ~mine.any(-1)
    m = torch.where(empty[:, None], torch.full((), EMPTY_MAX), m)
    m = bf16(m)
    p = torch.exp(scale * (per - m[:, :, None]))
    p = torch.where(mine[:, None, :], p, torch.zeros(()))
    return bf16(p @ rows[:, :LAT]), m, bf16(p.sum(-1))


def merge2(a, b, scale):
    """The merge kernel's pairwise log-sum-exp of two partials (Float32), packed BF16."""
    (o1, m1, s1), (o2, m2, s2) = a, b
    m = torch.maximum(m1, m2)
    p1, p2 = torch.exp(scale * (m1 - m)), torch.exp(scale * (m2 - m))
    return bf16(o1 * p1[..., None] + o2 * p2[..., None]), m, bf16(s1 * p1 + s2 * p2)


def x4_ctx(parts, sink, scale, form):
    """ctx [64, 512] from the 32 chips' partials through the two stages of X4, the sink and the division, with
    the form's wire applied to the O of every partial that crosses the fabric and its order of the partners."""
    wire, other_order = form
    o, m, s = (t.reshape(ROWS, COLS, GROUPS, 8, *t.shape[2:]) for t in parts)  # [r, c, g, 8 heads, ..]
    g = torch.arange(GROUPS)
    own = lambda t: t[g, :, g]  # [g, c, 8, ..]: the partial of group g on the chips of mesh row g
    run = (own(o), own(m), own(s))
    for step in range(1, ROWS):  # the column partners in the order the model takes them (rot: rows g - 1, g - 2, ..)
        r = (g + step) % ROWS if other_order else (g - step) % ROWS
        run = merge2(run, (wire(o[r, :, g]), m[r, :, g], s[r, :, g]), scale)
    col_o, col_m, col_s = run  # [g, c, 8, ..]: the column results
    ctx = torch.zeros(GROUPS, 8, LAT)
    for k in range(COLS):  # the chip (g, k): its own column result, then its row partners' in index order
        fin = (col_o[:, k], col_m[:, k], col_s[:, k])
        for c in reversed(range(COLS)) if other_order else range(COLS):
            if c != k:
                fin = merge2(fin, (wire(col_o[:, c]), col_m[:, c], col_s[:, c]), scale)
        fo, fm, fs = (t[:, 2 * k : 2 * k + 2] for t in fin)  # the chip's 2 heads
        sk = sink.reshape(GROUPS, 8)[:, 2 * k : 2 * k + 2].float() / scale
        mm = torch.maximum(fm, sk)
        p1, p2 = torch.exp(scale * (fm - mm)), torch.exp(scale * (sk - mm))
        ctx[:, 2 * k : 2 * k + 2] = bf16(fo * p1[..., None] / (fs * p1 + p2)[..., None])
    return ctx.reshape(GROUPS * 8, LAT)


def out_of_ctx(ref, x, ctx):
    """The half's output from ctx as reference/attention_decode.py absorbed_stages computes it."""
    a = ref.attention
    _, w_v = ref.absorb_weights()
    attn = torch.einsum("hvk,hk->hv", w_v, ctx.to(w_v.dtype))[:, None, :]
    gate = torch.nn.functional.linear(x, a.linear_gate)
    return torch.nn.functional.linear(attn.transpose(0, 1).reshape(1, -1) * torch.sigmoid(gate), a.o_proj)


def rel(a, b):
    """(largest, rms) error of a against b relative to the rms of b."""
    scale = b.double().pow(2).mean().sqrt().clamp(min=1e-30)
    d = (a.double() - b.double()).abs()
    return float(d.max() / scale), float(d.pow(2).mean().sqrt() / scale)


def test_wire():
    if not VARIANTS:
        pytest.skip("a host measurement, not a regression test: give HY4_WIRE_VARIANTS (see the module's text)")
    assert all(v == "ref" or v in WIRES for v in VARIANTS), VARIANTS
    torch.set_num_threads(int(os.environ.get("HY4_CTL_THREADS", "4")))
    g = hf_harness.find_decode_golden(LAYERS, PROMPT)
    assert g is not None and g["meta"]["rope_pairing"] == rope_pairing()
    N, steps = g["meta"]["prompt_len"], g["meta"]["steps"]
    S = N - 1 + steps
    assert S <= TOPK, "the control attends every position: contexts below the top-k"
    ids = g["input_ids"][:S].long()
    (table,) = hy4_tensors(["model.embed_tokens.weight"])
    emb = table[ids].float()[:, None, :].expand(S, 4, table.shape[1]).contiguous()
    cfg = IHCConfig()
    streams = {name: emb.clone() for name in VARIANTS}
    J = list(range(steps))
    gold = lambda layer, stage: g["layers"][layer][stage][J].float()
    others = [w for w in VARIANTS if w not in ("bf16", "ref")]
    t0 = time.perf_counter()
    for layer in range(LAYERS):
        ref = _checkpoint_reference(layer)
        scale = float(ref.cfg.scaling)
        sink = ref.attention.learnable_sink_param.reshape(-1).float()
        (gamma_attn,) = hy4_tensors([f"model.layers.{layer}.input_layernorm.weight"])
        s_attn, s_mlp = site(layer, "hc_attn_layer"), site(layer, "hc_mlp_layer")
        w = DenseWeights(0) if layer == 0 else Experts(layer)
        stage, one = {}, {
            k: [] for k in ("ctx_ref", "ctx_bf16", "out_bf16", *[f"{p}_{o}" for o in others for p in ("ctx", "out")])
        }
        with torch.no_grad():
            for name in VARIANTS:
                y, _, post, _ = golden_pre(cfg, *s_attn, streams[name])
                x = rms_norm(y, gamma_attn.float(), cfg.norm_eps)
                held, outs = [], []
                for i in range(S):  # position i appends its row, then attends positions 0 .. i
                    token = ref.new_token(x[i : i + 1], i)
                    held.append(store(token.latent.float(), "near"))
                    rows = torch.cat(held)
                    if name == "ref":
                        outs.append(ref.absorbed_stages(x[i : i + 1], token, rows)["out"].float())
                        continue
                    parts = chip_partials(ref.latent_queries(token).float(), rows, scale)
                    ctx = x4_ctx(parts, sink, scale, WIRES[name])
                    out = out_of_ctx(ref, x[i : i + 1], ctx).float()
                    outs.append(out)
                    if name == "bf16" and (i >= N - 1 or i % 16 == 0):  # ONE layer's effect, at this variant's inputs
                        one["ctx_ref"].append(ref.absorbed_stages(x[i : i + 1], token, rows)["ctx"].float())
                        one["ctx_bf16"].append(ctx)
                        one["out_bf16"].append(out)
                        for o in others:
                            c2 = x4_ctx(parts, sink, scale, WIRES[o])
                            one[f"ctx_{o}"].append(c2)
                            one[f"out_{o}"].append(out_of_ctx(ref, x[i : i + 1], c2).float())
                f_attn = torch.cat(outs)
                mid = golden_post(cfg, streams[name], f_attn, post)
                y2, _, post2, _ = golden_pre(cfg, *s_mlp, mid)
                x2 = rms_norm(y2, w.gamma.float(), cfg.norm_eps)
                ids_, weights = (None, None) if layer == 0 else ML.route_golden(x2, w.router_w, w.router_b)[1:]
                stage[name] = {
                    "attn_out": f_attn,
                    "mid": mid,
                    "post2": post2,
                    "mlp_in": x2,
                    "ids": ids_,
                    "weights": weights,
                }
            if layer:
                need = set()
                for name in VARIANTS:
                    need |= {(e, routed_format("bfp4", layer)) for e in set(stage[name]["ids"].flatten().tolist())}
                    need.add((E, plain_format("bfp4")))
                with ThreadPoolExecutor(4) as pool:
                    list(pool.map(w._exact, sorted({e for e, _ in need})))
                    list(pool.map(lambda k: w.get(*k), sorted(need)))
            for name in VARIANTS:
                st_ = stage[name]
                if layer == 0:
                    f_mlp, _ = w.ffn(st_["mlp_in"], rounded=plain_format("bfp4") != "x")
                else:
                    f_mlp = w.moe(
                        st_["mlp_in"], st_["ids"], st_["weights"], routed_format("bfp4", layer), plain_format("bfp4")
                    )
                st_["mlp_out"] = f_mlp
                streams[name] = golden_post(cfg, st_["mid"], f_mlp, st_["post2"])
        del w
        if one["ctx_bf16"]:
            cat = {k: torch.cat([t.reshape(1, -1) for t in v]) for k, v in one.items() if v}
            gain_of = lambda a: float(
                (a.double() * cat["ctx_ref"].double()).sum() / cat["ctx_ref"].double().pow(2).sum()
            )
            line = (
                "ctx GAIN against the reference attention (least squares, ctx = gain x reference): "
                + ", ".join(f"{o} {gain_of(cat[f'ctx_{o}']):.5f}" for o in ["bf16", *others])
                + "; "
            )
            line += f"ctx bf16 wire vs the reference attention: pcc {pcc(cat['ctx_ref'], cat['ctx_bf16']):.6f}, rel err max / rms {rel(cat['ctx_bf16'], cat['ctx_ref'])[0]:.4f} / {rel(cat['ctx_bf16'], cat['ctx_ref'])[1]:.5f}"
            for o in others:
                cm, cr = rel(cat[f"ctx_{o}"], cat["ctx_bf16"])
                om, orr = rel(cat[f"out_{o}"], cat["out_bf16"])
                rm, rr = rel(cat[f"ctx_{o}"], cat["ctx_ref"])
                line += (
                    f"; {o} wire vs bf16 wire: ctx pcc {pcc(cat['ctx_bf16'], cat[f'ctx_{o}']):.6f}, rel err max / rms {cm:.4f} / {cr:.5f}; "
                    f"half's output pcc {pcc(cat['out_bf16'], cat[f'out_{o}']):.6f}, rel err max / rms {om:.4f} / {orr:.5f}; "
                    f"{o} wire vs the reference attention: ctx rel err max / rms {rm:.4f} / {rr:.5f}"
                )
            logger.info(f"HY4_WIRE P{PROMPT} layer {layer} ONE LAYER ({len(one['ctx_bf16'])} positions): {line}")
        logger.info(
            f"HY4_WIRE P{PROMPT} layer {layer} ({time.perf_counter() - t0:.0f} s) free-running, the golden's {steps} steps, pcc against "
            f"the golden (attn_out / mlp_out / streams_out): "
            + "; ".join(
                f"{name} {pcc(gold(layer, 'attn_out'), stage[name]['attn_out'][N - 1 :]):.5f} / "
                f"{pcc(gold(layer, 'mlp_out'), stage[name]['mlp_out'][N - 1 :]):.5f} / {pcc(gold(layer, 'streams_out'), streams[name][N - 1 :]):.5f}"
                for name in VARIANTS
            )
            + (
                "; streams_out against bf16: "
                + ", ".join(
                    f"{o} {pcc(streams['bf16'][N - 1 :], streams[o][N - 1 :]):.6f}"
                    for o in VARIANTS
                    if o not in ("bf16", "ref")
                )
                if "bf16" in streams
                else ""
            )
        )
    head, lm = head_reference()
    gl = g["logits"][J].float()
    want = g["cached_logits_argmax"][J]
    keep = {"variants": VARIANTS, "want": want.tolist(), "logits": {}, "tokens": {}, "all_tokens": {}}
    for name in VARIANTS:
        _, logits = host_logits(head, lm, streams[name][N - 1 :])
        got = logits.argmax(-1)
        keep["logits"][name], keep["tokens"][name] = logits.clone(), got.tolist()
        _, every = host_logits(head, lm, streams[name])
        keep["all_tokens"][name] = every.argmax(-1).tolist()
        keep.setdefault("all_logits", {})[name] = every.clone() if S <= 128 else None
        logger.info(
            f"HY4_WIRE P{PROMPT} L{LAYERS} head on {name}: logits vs the golden pcc={pcc(gl, logits):.6f} (per step min "
            f"{min(pcc(gl[r], logits[r]) for r in range(steps)):.6f}); top-1 the golden's on {int((got == want).sum())} of {steps} steps"
        )
    if "bf16" in VARIANTS:
        for name in VARIANTS:
            if name != "bf16":
                a, b = keep["logits"]["bf16"], keep["logits"][name]
                ta, tb = torch.tensor(keep["all_tokens"]["bf16"]), torch.tensor(keep["all_tokens"][name])
                logger.info(
                    f"HY4_WIRE P{PROMPT} L{LAYERS} {name} against bf16 at the head: the golden's steps' logits pcc {pcc(a, b):.6f} (per step min "
                    f"{min(pcc(a[r], b[r]) for r in range(steps)):.6f}); same greedy token on {int((ta == tb).sum())} of {S} positions"
                )
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    torch.save(keep, OUT)
    logger.info(f"HY4_WIRE P{PROMPT} L{LAYERS}: saved to {OUT} ({time.perf_counter() - t0:.0f} s)")
