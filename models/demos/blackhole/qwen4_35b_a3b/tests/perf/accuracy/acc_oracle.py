# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU side of the accuracy drill-down: SAME-INPUT unit comparison of the DEVICE taps (``run_acc_device.py``) with the CPU oracle
(``tt/layer.py`` DecoderLayer pieces) under several weight sources, plus free-running oracle chains for the text-level comparison.

Per layer i and variant v (a weight source: ``orig`` = checkpoint bf16, ``dev`` = every family in the device number format, ``fam:<f>`` = only
family f in device format, ``exp8`` = dev with bfp8 experts ...) every unit of the layer is evaluated on the DEVICE's own input and compared
with the DEVICE's own output (PCC and relative L2 error ``|dev - oracle| / |oracle|``):

  hcr_a   oracle HC read (attention) of the device residual vs the device block input
  mix     oracle GDN / QSA mixer of the DEVICE block input vs the device all-reduce sum (the exact fp32 sum of the 4 slice partials)
  hcw_a   oracle HC write of bf16(device attention sum) vs the device mid residual
  hcr_m   oracle HC read (MoE) of the device mid residual vs the device block input
  moe     oracle MoE block (own routing) of the DEVICE block input vs the device sum;  moe_f = the same with the DEVICE's routing (indices, scores)
  hcw_m   oracle HC write of bf16(device MoE sum) vs the device layer output
  route   fraction of tokens whose oracle top-8 expert set equals the device's (``route_match``), mean overlap (``route_overlap``)
  ple     layer 1: oracle PLE output vs the device injection
  q_*     quantization alone: ``|oracle(v) - oracle(orig)| / |oracle(orig)|`` of the mixer / MoE outputs on the same device input

The ``orig`` rows answer "device vs original weights", the ``dev`` rows "device vs oracle with the device weights" (assembly). ``--chain
orig,dev`` also runs the free-running oracle chain per source (own residual) and stores it in ``acc/chain_<name>.pt`` (resumable by layer range).

    nice -n 19 env -u TT_VISIBLE_DEVICES python acc_oracle.py --dev acc/dev_0_17.pt --layers 0:17 --variants orig,dev --out acc/layers_0_17.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))
ACC = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc")

import torch  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.config import LINEAR  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.accuracy.acc_sources import (  # noqa: E402
    DEVICE_DTYPES,
    QuantSource,
)
from models.demos.blackhole.qwen4_35b_a3b.tt.layer import DecoderLayer  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.model import text_rope  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import causal_mask  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG, SNAPSHOT  # noqa: E402


def _in_ranges(spec: str, layer: int) -> bool:
    return any(int(r.split("-")[0]) <= layer <= int(r.split("-")[-1]) for r in spec.split("+"))


def variant_dtypes(name: str, layer: int | None = None) -> dict:
    """``exp8@0-3+36-39``: the variant ``exp8`` only in those layers (inclusive ranges), the plain device format elsewhere."""
    if "@" in name:
        base, ranges = name.split("@")
        return variant_dtypes(base) if layer is not None and _in_ranges(ranges, layer) else dict(DEVICE_DTYPES)
    if name == "orig":
        return {}
    if name == "dev":
        return dict(DEVICE_DTYPES)
    if name.startswith("fam:"):
        return {f: DEVICE_DTYPES[f] for f in name[4:].split("+")}
    if name == "exp8":
        return {**DEVICE_DTYPES, "experts": "bfp8"}
    if name == "exp4opt":  # routed experts bfp4 with per-group exponent selection in the converter (same bytes)
        return {**DEVICE_DTYPES, "experts": "bfp4opt"}
    if name == "exp8dn":  # only the down projections of the routed experts in bfp8 (1/3 of the extra expert bytes)
        return {**DEVICE_DTYPES, "experts_dn": "bfp8"}
    if name == "exp8gu":
        return {**DEVICE_DTYPES, "experts_gu": "bfp8"}
    if name == "dev_bf16dense":  # dense matmul weights bf16 instead of bfp8
        return {**DEVICE_DTYPES, "gdn_proj": "bf16", "qsa_proj": "bf16", "shared": "bf16"}
    raise ValueError(name)


def stats(dev: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    d, r = dev.double().flatten(), ref.double().flatten()
    rel = float((d - r).norm() / r.norm().clamp_min(1e-30))
    dc, rc = d - d.mean(), r - r.mean()
    den = dc.norm() * rc.norm()
    return (float(dc @ rc / den) if den > 0 else 1.0), rel


def pos_rel(dev: torch.Tensor, ref: torch.Tensor) -> list:
    """Relative L2 error per position, ``[32, S, W]`` -> ``[S]`` (over the users and the width)."""
    d, r = (dev.double() - ref.double()).transpose(0, 1).flatten(1), ref.double().transpose(0, 1).flatten(1)
    return [round(x, 5) for x in (d.norm(dim=1) / r.norm(dim=1).clamp_min(1e-30)).tolist()]


def to_hidden(R: torch.Tensor) -> torch.Tensor:
    """device residual [S,4,32,2048] -> oracle [32,S,8192] (branch-major flatten per user)."""
    S = R.shape[0]
    return R.permute(2, 0, 1, 3).reshape(32, S, -1)


def from_hidden(h: torch.Tensor) -> torch.Tensor:
    S = h.shape[1]
    return h.reshape(32, S, 4, -1).permute(1, 2, 0, 3)


def layer_forward(layer: DecoderLayer, h_in, ids, rope, mask):
    """The whole oracle layer on ``h_in`` (free-running chain): DecoderLayer.forward without state."""
    out, _, _ = layer.forward(h_in, input_ids=ids, position_embeddings=rope, attention_mask=mask, state=None)
    return out


def units(layer: DecoderLayer, t: dict, ids, rope, mask) -> dict:
    """Every unit of ``layer`` on the device inputs in ``t`` (hidden layout [32,S,...]); returns the oracle outputs."""
    import torch.nn.functional as F

    from models.demos.blackhole.qwen4_35b_a3b.tt.moe import MoeRouting

    o = {}
    h = t["h_in"]
    if layer.ple is not None:
        o["ple"], _ = layer.ple.forward(h, ids, None)
        h = t["h_ple"]  # continue from the device's own post-injection residual
    blk, st = layer.attention_gr.read(h)
    o["hcr_a"] = blk
    if layer.kind == LINEAR:
        o["mix"], _ = layer.attention.forward(t["blk_a"], None)
    else:
        o["mix"], _, _ = layer.attention.forward(t["blk_a"], rope, mask, state=None)
    o["hcw_a"] = layer.attention_gr.write(t["attn_bf16"], st)
    blk, st = layer.mlp_gr.read(t["h_mid"])
    o["hcr_m"] = blk
    o["moe"], routing = layer.mlp(t["blk_m"])
    o["route_idx"] = routing.indices.reshape(32, -1, routing.indices.shape[-1])
    o["route_scores"] = routing.scores.reshape(32, -1, routing.scores.shape[-1])
    o["route_logits"] = routing.logits.reshape(32, -1, routing.logits.shape[-1])
    o["route_logits_fp32"] = F.linear(
        t["blk_m"].reshape(-1, CFG.hidden_size).float(), layer.mlp.weights.router.float()
    ).reshape(32, -1, routing.logits.shape[-1])
    flat = t["blk_m"].reshape(-1, CFG.hidden_size)
    forced = MoeRouting(
        None,
        t["route_scores"].reshape(-1, t["route_scores"].shape[-1]).to(flat.dtype),
        t["route_idx"].reshape(-1, t["route_idx"].shape[-1]),
    )
    scalar = torch.sigmoid(F.linear(flat, layer.mlp.weights.shared[3]))
    o["moe_f"] = (layer.mlp._routed(flat, forced) + scalar * layer.mlp._shared(flat)).reshape(t["blk_m"].shape)
    o["hcw_m"] = layer.mlp_gr.write(t["mlp_bf16"], st)
    return o


def route_analysis(o: dict, t: dict) -> dict:
    """Why the device and oracle expert sets differ: ties / 1-ulp gaps of the bf16 router logits at the rank 8 / 9 boundary, agreement of an
    fp32 router, and the softmax scores of the matching sets."""
    dev_idx = t["route_idx"].reshape(-1, 8)
    ora_idx = o["route_idx"].reshape(-1, 8)
    lg = o["route_logits"].float().reshape(-1, o["route_logits"].shape[-1])
    top = lg.topk(9, dim=-1).values
    gap = top[:, 7] - top[:, 8]
    ulp = 2.0 ** (torch.floor(torch.log2(top[:, 7].abs().clamp_min(1e-30))) - 7)  # bf16 spacing at the rank-8 logit
    same = (ora_idx.unsqueeze(-1) == dev_idx.unsqueeze(-2)).any(-1).all(-1)  # token sets equal
    res = dict(
        tie_frac=float((gap == 0).float().mean()),
        near_tie_frac=float((gap <= ulp).float().mean()),
        mismatch_frac=float((~same).float().mean()),
        mismatch_near_tie=float((gap[~same] <= ulp[~same]).float().mean()) if (~same).any() else 1.0,
    )
    f32 = o["route_logits_fp32"].reshape(-1, lg.shape[-1]).topk(8, dim=-1).indices
    same32 = (f32.unsqueeze(-1) == dev_idx.unsqueeze(-2)).any(-1).all(-1)
    res["route_match_fp32"] = float(same32.float().mean())
    if same.any():  # the scores of tokens with identical sets, aligned by expert id
        sa, sd = ora_idx[same].sort(-1), dev_idx[same].sort(-1)
        so = o["route_scores"].reshape(-1, 8)[same].float().gather(1, sa.indices)
        sv = t["route_scores"].reshape(-1, 8)[same].gather(1, sd.indices)
        res["score_rel"] = float((so - sv).norm() / so.norm())
    return res


def route_agreement(ora_idx: torch.Tensor, dev_idx: torch.Tensor) -> tuple[float, float]:
    a, b = ora_idx.reshape(-1, ora_idx.shape[-1]), dev_idx.reshape(-1, dev_idx.shape[-1])
    k = a.shape[-1]
    inter = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).sum(-1).float()  # |a & b| per token
    return float((inter == k).float().mean()), float((inter / k).mean())


def load_taps(paths):
    taps = dict(
        R_in={},
        R_mid={},
        R_out={},
        attn_sum={},
        mlp_sum={},
        blk_attn={},
        blk_mlp={},
        route_idx={},
        route_scores={},
        R_ple=None,
    )
    tokens = None
    for p in paths:
        d = torch.load(p)
        tokens = d["tokens"]
        A, B = d["seg"]
        if "R_in0" in d:
            taps["R_in"][0] = d["R_in0"]
        for k in ("R_mid", "R_out", "attn_sum", "mlp_sum", "blk_attn", "blk_mlp", "route_idx", "route_scores"):
            taps[k].update(d[k])
        if "R_ple" in d:
            taps["R_ple"] = d["R_ple"]
        if "hidden" in d:
            taps["hidden"] = d["hidden"]
    for i in sorted(taps["R_out"]):
        taps["R_in"][i + 1] = taps["R_out"][i]
    return taps, tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dev", nargs="+", required=True, help="device tap files (run_acc_device.py), together covering --layers"
    )
    ap.add_argument("--layers", required=True, help="A:B")
    ap.add_argument("--variants", default="orig,dev")
    ap.add_argument(
        "--chain", default="", help="free-running oracle chains, e.g. orig,dev (state in acc/chain_<name>.pt)"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(min(6, a.threads))
    A, B = map(int, a.layers.split(":"))
    taps, tokens = load_taps(a.dev)
    S = tokens.shape[1]
    ids = tokens
    base = Qwen4Checkpoint(SNAPSHOT)
    variants = a.variants.split(",") if a.variants else []
    chains = a.chain.split(",") if a.chain else []
    rope = text_rope(CFG, batch=32, length=S, dtype=torch.bfloat16)
    mask = causal_mask(32, S, 0)
    chain_h = {}
    for c in chains:
        path = ACC / f"chain_{c}.pt"
        if A == 0:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG as _c  # noqa: F401

            chain_h[c] = to_hidden(taps["R_in"][0])  # the embedding residual (bf16 table rows: identical on the device)
        else:
            chain_h[c] = torch.load(path)["h"]
    rows = open(a.out, "a")

    def rec(**k):
        line = json.dumps(k)
        print(line, flush=True)
        rows.write(line + "\n")
        rows.flush()

    for i in range(A, B):
        t_layer = time.time()
        R_in, R_mid, R_out = taps["R_in"][i], taps["R_mid"][i], taps["R_out"][i]
        t = dict(
            h_in=to_hidden(R_in),
            h_mid=to_hidden(R_mid),
            h_out=to_hidden(R_out),
            blk_a=taps["blk_attn"][i].permute(1, 0, 2).contiguous(),
            blk_m=taps["blk_mlp"][i].permute(1, 0, 2).contiguous(),
            attn_sum=taps["attn_sum"][i].permute(1, 0, 2),
            mlp_sum=taps["mlp_sum"][i].permute(1, 0, 2),
            route_idx=taps["route_idx"][i].permute(1, 0, 2).contiguous(),
            route_scores=taps["route_scores"][i].permute(1, 0, 2).contiguous(),
        )
        t["attn_bf16"] = t["attn_sum"].to(torch.bfloat16)
        t["mlp_bf16"] = t["mlp_sum"].to(torch.bfloat16)
        if i == 1 and taps["R_ple"] is not None:
            t["h_ple"] = to_hidden(taps["R_ple"])
        pre = t.get("h_ple", t["h_in"])
        ref = {}
        for v in variants:
            src = QuantSource(base, variant_dtypes(v))
            t0 = time.time()
            layer = DecoderLayer.load(src, CFG, layer=i)
            o = units(layer, t, ids, rope, mask)
            row = dict(ev="layer", layer=i, kind=CFG.layer_types[i], variant=v)
            row["hcr_a"] = stats(t["blk_a"], o["hcr_a"].float())
            row["mix"] = stats(t["attn_sum"], o["mix"].float())
            row["hcw_a"] = stats(t["h_mid"], o["hcw_a"].float())
            row["hcr_m"] = stats(t["blk_m"], o["hcr_m"].float())
            row["moe"] = stats(t["mlp_sum"], o["moe"].float())
            row["moe_f"] = stats(t["mlp_sum"], o["moe_f"].float())
            if v in (
                "orig",
                "dev",
            ):  # per-position relative error over the 32 users (short context, conv phase, state drift)
                row["mix_pos"] = pos_rel(t["attn_sum"], o["mix"].float())
                row["moe_f_pos"] = pos_rel(t["mlp_sum"], o["moe_f"].float())
            row["hcw_m"] = stats(t["h_out"], o["hcw_m"].float())
            row["route_match"], row["route_overlap"] = route_agreement(o["route_idx"], t["route_idx"])
            if v in ("orig", "dev"):
                row.update(route_analysis(o, t))
            if "ple" in o and taps["R_ple"] is not None:
                row["ple"] = stats(t["h_ple"].float() - t["h_in"].float(), o["ple"].float())
            if v == "orig":
                ref = o
            elif ref:
                row["q_mix"] = stats(o["mix"].float(), ref["mix"].float())[1]
                row["q_moe"] = stats(o["moe"].float(), ref["moe"].float())[1]
                row["q_moe_f"] = stats(o["moe_f"].float(), ref["moe_f"].float())[
                    1
                ]  # device routing for both: no routing flips
            row = {
                k: (
                    [round(x, 6) for x in val]
                    if isinstance(val, tuple)
                    else (round(val, 6) if isinstance(val, float) else val)
                )
                for k, val in row.items()
            }
            row["secs"] = round(time.time() - t0, 1)
            rec(**row)
            del layer, o
        # free-running chains
        for c in chains:
            src = QuantSource(base, variant_dtypes(c, i))
            layer = DecoderLayer.load(src, CFG, layer=i)
            chain_h[c] = layer_forward(layer, chain_h[c], ids, rope, mask)
            p, r = stats(to_hidden(R_out), chain_h[c].float())
            extra = {}
            if (
                c != "orig" and "orig" in chain_h
            ):  # hidden-state error growth of this source vs the original-weights chain (``orig`` listed first)
                po, ro = stats(chain_h[c].float(), chain_h["orig"].float())
                extra = dict(pcc_vs_orig_chain=round(po, 6), rel_vs_orig_chain=round(ro, 6))
            rec(ev="chain", layer=i, chain=c, pcc_vs_device=round(p, 6), rel_vs_device=round(r, 6), **extra)
            del layer
        rec(ev="layer_done", layer=i, secs=round(time.time() - t_layer, 1))
    for c in chains:
        torch.save(dict(h=chain_h[c], next_layer=B), ACC / f"chain_{c}.pt")


if __name__ == "__main__":
    main()
