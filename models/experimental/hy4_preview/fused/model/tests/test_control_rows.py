# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host only (HY4_MOCK=1: no board). The host controls of tests/test_chain.py::test_control as ONE pass over a list of
variants, row by row: the reference free-running from the golden's embedding with a chosen source of cache rows and a
chosen format of the experts, against the golden and against the device's stages of test_accuracy (its dump).

    HY4_ROPE_PAIRING=interleaved HY4_GOLDEN_DIR=/mnt/data/zni/hy4/golden_interleaved HY4_LATENT_SCALE=1.0430 \
    HY4_CHAIN_LAYERS=78 HY4_CHAIN_PROMPT=31 HY4_CTL_ROWS=0 HY4_MOCK=1 run_in_ktree.sh mk11_ctlrows_P31_r0 <this file>

A variant is "<rows>.<experts>":
  rows     hf        the golden's own cache rows
           stored    the rows the chips held (the packed storage read back: truncating FP8 cast)
           storedx   the same, their latent part x HY4_LATENT_SCALE at read (what AttnLayer(latent_scale=) folds in)
           near      the golden's rows through the host model of the pack with a cast that rounds to NEAREST
           trunc     the same host model with the truncating cast (a check of the model against "stored")
  experts  exact     the checkpoint's BF16 values
           bfp4      what the decode streams hold: routed experts one BFP4 term, the shared expert and layer 0's
                     dense FFN two terms
           2tA-B     bfp4, the routed experts of layers A..B with a SECOND BFP4 term (2tall: every layer)
           shx       bfp4 routed experts, the shared expert and the dense FFN exact
Only the experts a row picks are read from the checkpoint (a slice per expert), so a layer costs seconds.
HY4_CTL_ROWS: rows of the dump (batch * 8 + user), default all; HY4_CTL_KEEP: rows whose stages are saved in full.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.ihc_site.op import golden_post, golden_pre
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_layer import DenseWeights
from models.experimental.hy4_preview.fused.model.tests.test_chain import (
    DUMP, LAYERS, LATENT_SCALE, PROMPT, gain, head_reference, host_logits, site,
)
from models.experimental.hy4_preview.fused.moe import layout as ML
from models.experimental.hy4_preview.fused.sparse_mla.tests.test_attend import _checkpoint_reference
from models.experimental.hy4_preview.reference import hf_harness
from models.experimental.hy4_preview.reference.attention import rms_norm
from models.experimental.hy4_preview.reference.ihc import IHCConfig
from models.experimental.hy4_preview.tests.common import hy4_tensors, pcc

E, I, HIDDEN, LAT = 256, ML.INTERMEDIATE, 6144, 512
DEFAULT = (
    "hf.exact,stored.exact,storedx.exact,hf.bfp4,storedx.bfp4,"
    "storedx.2t66-77,storedx.2t54-77,storedx.2t42-77,storedx.2t1-41,storedx.2tall,storedx.shx,near.bfp4,near.exact,stored.bfp4"
)
VARIANTS = os.environ.get("HY4_CTL_VARIANTS", DEFAULT).split(",")
TAG = os.environ.get("HY4_CTL_TAG", "")


def e4m3(v, mode):
    """v as an e4m3 value, the magnitude cut toward zero ("trunc", the packer) or rounded to nearest."""
    a = v.abs().double()
    e = torch.floor(torch.log2(a.clamp(min=2.0**-6)))
    step = torch.where(a < 2.0**-6, torch.full_like(a, 2.0**-9), 2.0 ** (e - 3))
    q = (torch.floor(a / step) if mode == "trunc" else torch.round(a / step)) * step
    return (torch.sign(v).double() * q.clamp(max=448.0)).float()


def store(rows, mode="trunc"):
    """[n, 576] (latent 512 | RoPE 64) as the packed storage holds it (the host model of
    fused/layer_attn/tests/host_fp8_rows.py): the BF16 input of the cast, 4 power-of-two scales per row, e4m3, BF16
    RoPE part."""
    p = rows[:, :LAT].to(torch.bfloat16).float().reshape(-1, 4, 128)
    amax = p.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    q = e4m3(p / scale, mode) * scale
    return torch.cat([q.reshape(-1, LAT), rows[:, LAT:].to(torch.bfloat16).float()], dim=1)


def routed_format(experts, layer):
    """0 exact, 1 one BFP4 term, 2 two terms: the routed experts of ``layer`` under the variant's experts part."""
    if experts == "exact":
        return 0
    if experts.startswith("2t"):
        if experts == "2tall":
            return 2
        a, b = (int(v) for v in experts[2:].split("-"))
        return 2 if a <= layer <= b else 1
    return 1


def plain_format(experts):
    """The shared expert and the dense FFN: 0 exact, 2 two BFP4 terms."""
    return 0 if experts in ("exact", "shx") else 2


class Experts:
    """A layer's routed and shared experts, read from the checkpoint one expert at a time, in three formats."""

    def __init__(self, layer):
        import json
        import safetensors

        prefix = f"model.layers.{layer}.mlp."
        root = Path(os.environ["HY4_HF_MODEL"])
        weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.names = (prefix + "experts.gate_up_proj", prefix + "experts.down_proj")
        self.files = [safetensors.safe_open(str(root / weight_map[n]), framework="pt") for n in self.names]
        self.shared_names = [prefix + f"shared_experts.{n}_proj.weight" for n in ("gate", "up", "down")]
        self.shared_files = [str(root / weight_map[n]) for n in self.shared_names]
        self.gamma, self.router_w, self.router_b = hy4_tensors(
            [f"model.layers.{layer}.post_attention_layernorm.weight", prefix + "gate.weight", prefix + "gate.e_score_correction_bias"]
        )
        self.cache = {}

    def _exact(self, e):
        if (e, 0) not in self.cache:
            if e < E:
                gu, dn = (f.get_slice(n)[e : e + 1][0].float() for f, n in zip(self.files, self.names))
            else:
                import safetensors

                g, u, d = [safetensors.safe_open(p, framework="pt").get_tensor(n).float() for p, n in zip(self.shared_files, self.shared_names)]
                gu, dn = torch.cat((g, u), dim=0), d
            self.cache[(e, 0)] = (gu, dn)
        return self.cache[(e, 0)]

    def get(self, e, fmt):
        """(gate_up [4096, 6144], down [6144, 2048]) of expert e (256: the shared) as format fmt, fp32."""
        if (e, fmt) not in self.cache:
            gu, dn = self._exact(e)
            if fmt == 1:
                one = lambda w: ML.bfp4_round(w.t().contiguous()).t().contiguous()
                self.cache[(e, 1)] = (one(gu), one(dn))
            elif fmt == 2:
                two = lambda w: ML.two_terms_value(w[None])[0]
                self.cache[(e, 2)] = (two(gu), two(dn))
        return self.cache[(e, fmt)]

    def moe(self, x, ids, w, routed, plain):
        out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float64)
        xf = x.float()
        for e in sorted(set(ids.flatten().tolist())) + [E]:
            gu, dn = self.get(e, routed if e < E else plain)
            if e < E:
                rows = (ids == e).any(dim=-1).nonzero().flatten()
                we = (w * (ids == e))[rows].sum(dim=-1, keepdim=True).float()
                limit = 10.0
            else:
                rows, we, limit = torch.arange(x.shape[0]), 1.0, float("inf")
            pre = xf[rows] @ gu.T
            act = ML.swiglu(pre[:, :I], pre[:, I:], limit) * we
            out[rows] += (act @ dn.T).double()
        return out.float()


def rowwise(a, b, f=pcc):
    return [round(f(a[r], b[r]), 5) for r in range(a.shape[0])]


def test_control_rows():
    if not os.path.isfile(DUMP):
        pytest.skip(f"{DUMP}: run test_accuracy on the board first")
    torch.set_num_threads(int(os.environ.get("HY4_CTL_THREADS", "8")))
    dump = torch.load(DUMP, weights_only=False)
    g = hf_harness.find_decode_golden(LAYERS, PROMPT)
    cfg = IHCConfig()
    steps = dump["steps"]
    every = [(b, u) for b in range(len(steps)) for u in range(8)]
    chosen = [int(v) for v in os.environ["HY4_CTL_ROWS"].split(",")] if os.environ.get("HY4_CTL_ROWS") else list(range(len(every)))
    keep_rows = [int(v) for v in os.environ.get("HY4_CTL_KEEP", str(chosen[0])).split(",")]
    rows = [every[i] for i in chosen]
    n = len(rows)
    J = [steps[b]["J"][u] for b, u in rows]
    pos = [steps[b]["positions"][u] for b, u in rows]
    gold = lambda layer, stage: g["layers"][layer][stage][J].float()
    dev = lambda layer, stage: torch.stack([steps[b]["out"][(layer, stage)][u] for b, u in rows])
    emb = gold(0, "streams_in")
    scale = LATENT_SCALE or 1.0430
    streams = {name: emb.clone() for name in VARIANTS}
    keep = {"J": J, "rows": chosen, "positions": pos, "variants": VARIANTS, "metrics": {}, "stages": {}, "logits": {}, "keep_rows": keep_rows}
    kept = [chosen.index(r) for r in keep_rows if r in chosen]
    t0 = time.perf_counter()
    for layer in range(LAYERS):
        ref = _checkpoint_reference(layer)
        (gamma_attn,) = hy4_tensors([f"model.layers.{layer}.input_layernorm.weight"])
        s_attn, s_mlp = site(layer, "hc_attn_layer"), site(layer, "hc_mlp_layer")
        w = DenseWeights(0) if layer == 0 else Experts(layer)
        hf_rows = [g["cache"][layer]["latent"][: p + 1].float() for p in pos]
        cache_rows = {"hf": hf_rows}
        kinds = {name.split(".")[0] for name in VARIANTS}
        if kinds & {"stored", "storedx", "trunc"}:
            cache_rows["stored"] = [steps[b]["stored"][(layer, u)] for b, u in rows]
        if "storedx" in kinds:
            cache_rows["storedx"] = []
            for lat in cache_rows["stored"]:
                lat = lat.clone()
                lat[:, :LAT] *= scale
                cache_rows["storedx"].append(lat)
        if "near" in kinds:
            cache_rows["near"] = [store(lat, "near") for lat in hf_rows]
        if "trunc" in kinds:
            cache_rows["trunc"] = [store(lat, "trunc") for lat in hf_rows]
            if layer in (0, 1, 40, 77):
                logger.info(
                    f"HY4_MK11 ctlrows P{PROMPT} layer {layer}: the host model of the truncating pack against the chips' rows: max abs "
                    f"{max(float((a - b).abs().max()) for a, b in zip(cache_rows['trunc'], cache_rows['stored'])):.3e}, bit-equal rows "
                    f"{sum(int((a == b).all(dim=-1).sum()) for a, b in zip(cache_rows['trunc'], cache_rows['stored']))} of {sum(a.shape[0] for a in hf_rows)}"
                )
        stage = {}
        with torch.no_grad():
            for name in VARIANTS:  # the attention half and the router
                rows_kind, experts = name.split(".")
                y, _, post, _ = golden_pre(cfg, *s_attn, streams[name])
                x = rms_norm(y, gamma_attn.float(), cfg.norm_eps)
                outs = []
                for i in range(n):
                    token = ref.new_token(x[i : i + 1], pos[i])
                    outs.append(ref.absorbed_stages(x[i : i + 1], token, cache_rows[rows_kind][i])["out"].float())
                f_attn = torch.cat(outs)
                mid = golden_post(cfg, streams[name], f_attn, post)
                y2, _, post2, _ = golden_pre(cfg, *s_mlp, mid)
                x2 = rms_norm(y2, w.gamma.float(), cfg.norm_eps)
                ids = weights = None
                if layer:
                    _, ids, weights = ML.route_golden(x2, w.router_w, w.router_b)
                stage[name] = {"attn_in": x, "attn_out": f_attn, "mid": mid, "post2": post2, "mlp_in": x2, "ids": ids, "weights": weights}
            if layer:  # every (expert, format) any variant needs, read and rounded once, 16 at a time
                need = set()
                for name in VARIANTS:
                    experts = name.split(".")[1]
                    need |= {(e, routed_format(experts, layer)) for e in set(stage[name]["ids"].flatten().tolist())}
                    need.add((E, plain_format(experts)))
                for e in sorted({e for e, _ in need}):
                    w._exact(e)
                with ThreadPoolExecutor(16) as pool:
                    list(pool.map(lambda k: w.get(*k), sorted(need)))
            for name in VARIANTS:
                experts = name.split(".")[1]
                st_ = stage[name]
                if layer == 0:
                    f_mlp, _ = w.ffn(st_["mlp_in"], rounded=plain_format(experts) == 2)
                else:
                    f_mlp = w.moe(st_["mlp_in"], st_["ids"], st_["weights"], routed_format(experts, layer), plain_format(experts))
                st_["mlp_out"] = f_mlp
                streams[name] = st_["streams_out"] = golden_post(cfg, st_["mid"], f_mlp, st_.pop("post2"))
        del w
        hf_ids = g["layers"][layer]["router_indices"][J] if layer else None
        d_ids = torch.stack([steps[b]["out"][(layer, "picks")]["ids"][u].long() for b, u in rows]) if layer else None
        shared = lambda a, b: [len(set(a[r].tolist()) & set(b[r].tolist())) for r in range(n)]
        m = {}
        for name, st_ in stage.items():
            m[name] = {
                "streams": rowwise(gold(layer, "streams_out"), st_["streams_out"]),
                "streams_gain": rowwise(gold(layer, "streams_out"), st_["streams_out"], gain),
                "attn_out": rowwise(gold(layer, "attn_out"), st_["attn_out"]),
                "mlp_out": rowwise(gold(layer, "mlp_out"), st_["mlp_out"]),
                "mlp_in": rowwise(gold(layer, "mlp_in"), st_["mlp_in"]),
                "dev_streams": rowwise(st_["streams_out"], dev(layer, "streams_out")),
                "dev_attn_in": rowwise(st_["attn_in"], dev(layer, "attn_in")),
                "dev_attn_out": rowwise(st_["attn_out"], dev(layer, "attn_out")),
                "dev_attn_out_gain": rowwise(st_["attn_out"], dev(layer, "attn_out"), gain),
                "dev_mlp_in": rowwise(st_["mlp_in"], dev(layer, "mlp_in")),
                "dev_mlp_out": rowwise(st_["mlp_out"], dev(layer, "mlp_out")),
                "dev_mlp_out_gain": rowwise(st_["mlp_out"], dev(layer, "mlp_out"), gain),
            }
            if layer:
                m[name]["picks_hf"] = shared(hf_ids, st_["ids"])
                m[name]["picks_dev"] = shared(d_ids, st_["ids"])
        m["device"] = {
            "streams": rowwise(gold(layer, "streams_out"), dev(layer, "streams_out")),
            "streams_gain": rowwise(gold(layer, "streams_out"), dev(layer, "streams_out"), gain),
            "attn_out": rowwise(gold(layer, "attn_out"), dev(layer, "attn_out")),
            "mlp_out": rowwise(gold(layer, "mlp_out"), dev(layer, "mlp_out")),
            "mlp_in": rowwise(gold(layer, "mlp_in"), dev(layer, "mlp_in")),
        }
        if layer:
            m["device"]["picks_hf"] = shared(hf_ids, d_ids)
        keep["metrics"][layer] = m
        keep["stages"][layer] = {
            name: {k: (v[kept].clone() if isinstance(v, torch.Tensor) else v) for k, v in st_.items() if k != "mid"} for name, st_ in stage.items()
        }
        first = 0
        logger.info(
            f"HY4_MK11 ctlrows P{PROMPT} layer {layer} ({time.perf_counter() - t0:.0f} s) row {chosen[first]} streams/mlp_out pcc vs the golden"
            f"{' [picks shared of 8]' if layer else ''}: "
            + "; ".join(
                f"{name} {v['streams'][first]:.4f}/{v['mlp_out'][first]:.3f}" + (f" [{v['picks_hf'][first]}]" if layer else "") for name, v in m.items()
            )
            + (f" | mean over {n} rows, streams: " + ", ".join(f"{name} {sum(v['streams']) / n:.4f}" for name, v in m.items()) if n > 1 else "")
        )
    head, lm = head_reference()
    gl = g["logits"][J].float()
    want = g["cached_logits_argmax"][J]
    margin = [float(gl[r].topk(2).values[0] - gl[r].topk(2).values[1]) for r in range(n)]
    summary = {}
    for name, s in list(streams.items()) + [("device", dev(LAYERS - 1, "streams_out"))]:
        _, logits = host_logits(head, lm, s)
        got = logits.argmax(-1)
        rows_pcc = [pcc(gl[r], logits[r]) for r in range(n)]
        top5 = [int(want[r]) in logits[r].topk(5).indices.tolist() for r in range(n)]
        # how far the golden's token is below the variant's top token, in the variant's own logits
        deficit = [float(logits[r].max() - logits[r, want[r]]) for r in range(n)]
        summary[name] = {
            "logits_pcc": pcc(gl, logits), "rows_pcc": rows_pcc, "top1": [bool(got[r] == want[r]) for r in range(n)], "top5": top5,
            "got": got.tolist(), "deficit": deficit,
        }
        keep["logits"][name] = logits[kept].clone()
        logger.info(
            f"HY4_MK11 ctlrows P{PROMPT} head on {name}: logits vs the golden pcc={pcc(gl, logits):.6f} (per row min {min(rows_pcc):.6f}); "
            f"top-1 the golden's on {int((got == want).sum())} of {n} rows, in the top 5 on {sum(top5)}; row {chosen[0]}: logits pcc "
            f"{rows_pcc[0]:.4f}, top-1 {'kept' if got[0] == want[0] else 'LOST'} (golden {int(want[0])}, got {int(got[0])}, the golden's margin "
            f"{margin[0]:.3f}, the golden's token {deficit[0]:.3f} below the top here); differing (row, golden, got, the golden's margin) "
            f"{[(chosen[r], int(want[r]), int(got[r]), round(margin[r], 3)) for r in range(n) if got[r] != want[r]]}"
        )
    keep["summary"], keep["want"], keep["margin"] = summary, want.tolist(), margin
    keep["gold_logits"] = gl[kept].clone()
    path = DUMP[:-3] + f"_ctlrows{TAG}.pt"
    torch.save(keep, path)
    logger.info(f"HY4_MK11 ctlrows P{PROMPT}: metrics of {n} rows x {len(VARIANTS)} variants, the stages of rows {keep_rows} and the logits saved to {path}")
