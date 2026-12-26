# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""KL cost of block-float weights, simulated on CPU against the fp32 reference (results: QUANT.md).

python quant.py [--mats bf16] [--tokens N] name=spec [name=spec ...]
spec: comma list of tensor:format, applied left to right. tensor: q k v attn_gate o gate up down lm_head, or a group:
  all (everything), layers (all but lm_head), attn, mlp, qkvg. A tensor may carry layers: down@0-9+51.
format: bf8 | bf4 | fp, optional suffixes: /in = blocks of 16 along input features (HF row), default along output
  features (what ttnn stores for x @ W with W = HF weight transposed); /mse = per-block exponent by squared error;
  bf8/gptq, bf4/gptq = error-feedback rounding, see gptq.py.
kv:bf8 | kv:bf4 (or kcache:, vcache:) quantizes the KV cache (blocks along the head dimension).
Results are appended to work/ref/quant_results.jsonl.
"""

import argparse
import json
import time
from pathlib import Path

import model as ref
import torch
from bfp import bfp
from compare import position_metrics, report, summary
from safetensors import safe_open
from safetensors.torch import load_file

WORK = Path("/home/ttuser/bringup-muse-opus56/work/ref")
GROUPS = {
    "all": ref.MATMULS + ("lm_head",),
    "layers": ref.MATMULS,
    "attn": ("q", "k", "v", "attn_gate", "o"),
    "qkvg": ("q", "k", "v", "attn_gate"),
    "mlp": ("gate", "up", "down"),
}


def parse_layers(s):
    out = set()
    for part in s.split("+"):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def parse(spec):
    """-> (f(layer, tensor) -> format or None, {k, v: cache format})"""
    rules, kv = [], {}
    for item in filter(None, spec.split(",")):
        names, fmt = item.split(":")
        names, _, layers = names.partition("@")
        if names in ("kv", "kcache", "vcache"):
            kv |= {c: fmt for c in ("k", "v") if names in ("kv", c + "cache")}
            continue
        rules.append((GROUPS.get(names, (names,)), parse_layers(layers) if layers else None, fmt))

    def pick(layer, tensor):
        got = None
        for names, layers, fmt in rules:
            if tensor in names and (layers is None or layer in layers):
                got = fmt
        return got

    return pick, kv


def quantize(w, fmt, layer=None, tensor=None):
    if fmt is None or fmt == "fp":
        return w
    if fmt.endswith("/gptq"):  # written by gptq.py
        name = "lm_head" if tensor == "lm_head" else f"layer_{layer:02d}"
        with safe_open(str(WORK / f"gptq_{fmt[:3]}/{name}.safetensors"), "pt") as f:
            return f.get_tensor(tensor).float()
    base, *opts = fmt.split("/")
    return bfp(w, {"bf8": 7, "bf4": 3}[base], axis=-1 if "in" in opts else 0, mse="mse" in opts)


@torch.no_grad()
def evaluate(spec, texts, refs, W, dtype):
    pick, kv = parse(spec)
    cast = (lambda w: w.bfloat16()) if dtype == "bf16" else (lambda w: w)
    kvf = (lambda c, x: quantize(x, kv[c] + "/in") if c in kv else x) if kv else None
    tf = lambda layer, s, w: cast(quantize(w, pick(layer, s), layer, s))
    fold = any(
        pick(i, s) for i in range(ref.CFG.n_layers) for s in ref.MATMULS
    )  # as the device packs: gains folded in, then rounded
    hs = ref.run_layerwise([t["ids"] for t in texts], W, transform=tf, fold=fold, kv_transform=kvf)
    nw, head = W.final_norm(), W.lm_head()
    if fold:
        nw, head = torch.ones_like(nw), head * nw[None]
    head = cast(quantize(head, pick(-1, "lm_head"), -1, "lm_head"))
    out = {}
    for t, h, r in zip(texts, hs, refs):
        parts = []
        for c, lp in zip(r["pos"].long().split(512), r["logprobs"].split(512)):
            parts.append(position_metrics(lp, ref.softcap(ref.raw_logits(h[c], nw, head))))
        out[t["name"]] = {k: torch.cat([p[k] for p in parts]) for k in parts[0]} | {"pos": r["pos"]}
    return out


def load_set(tokens=None, names=None, folder="short"):
    texts = json.loads((WORK / folder / "texts.json").read_text())
    texts = [t for t in texts if names is None or t["name"] in names]
    refs = []
    for t in texts:
        r = load_file(str(WORK / folder / f"{t['name']}.safetensors"))
        if tokens:
            t["ids"] = t["ids"][:tokens]
            n = int((r["pos"] < len(t["ids"])).sum())
            r = {"pos": r["pos"][:n].clone(), "logprobs": r["logprobs"][:n].clone()}
        refs.append(r)
    return texts, refs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mats", default="bf16", choices=("bf16", "fp32"), help="activation precision into the matmuls")
    p.add_argument("--tokens", type=int, help="only the first N tokens of each text")
    p.add_argument("--texts", help="comma list of text names")
    p.add_argument("--set", default="short", help="folder in work/ref: short, mid")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("configs", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(ref.THREADS)
    texts, refs = load_set(a.tokens, a.texts.split(",") if a.texts else None, a.set)
    W = ref.Weights()
    print(f"{sum(len(t['ids']) for t in texts)} tokens, {sum(len(r['pos']) for r in refs)} scored, matmuls {a.mats}")
    print(
        f"{'config':24s} {'KL mean':>9s} {'KL p95':>9s} {'median':>9s} {'top-1 %':>7s} {'gain':>7s}  spec", flush=True
    )
    for c in a.configs:
        name, _, spec = c.partition("=")
        t = time.time()
        res = evaluate(spec, texts, refs, W, a.mats)
        if a.verbose:
            report(res)
        s = summary({k: torch.cat([m[k] for m in res.values()]) for k in ("kl", "top1", "gain")})
        s |= dict(
            name=name,
            spec=spec,
            mats=a.mats,
            tokens=a.tokens,
            folded=True,
            set=a.set,
            texts=a.texts,
            secs=round(time.time() - t),
        )
        s["per_text"] = {n: summary(m) for n, m in res.items()}
        (WORK / "quant_kl").mkdir(exist_ok=True)
        torch.save({n: m["kl"] for n, m in res.items()}, WORK / "quant_kl" / f"{a.set}_{name}.pt")
        with open(WORK / "quant_results.jsonl", "a") as f:
            f.write(json.dumps(s) + "\n")
        print(
            f"{name:24s} {s['kl_mean']:9.5f} {s['kl_p95']:9.5f} {s['kl_p50']:9.5f} {100 * s['top1']:7.2f} {s['gain']:7.4f}  "
            f"{spec} ({s['secs']} s) | "
            + " ".join(
                f"{n} {v['kl_mean']:.4f}/{v['kl_p95']:.4f}/{100 * v['top1']:.1f}" for n, v in s["per_text"].items()
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
