# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Text-only throughput and accuracy bench of pplx-embed-v2-context-0.6b on one Blackhole p150.

    python models/demos/pplx_embed_v2_context/tests/perf/bench.py [--configs 512x8,1024x16] [--iters 6] [--no-ragged]
                                                                  [--ref PATH] [--out result.json]

Timed: the device forward from prepared device inputs (`m(inputs, return_projected=True)`) through trace replay
to `ttnn.synchronize_device`. Not timed: tokenization, input upload, readback.

Documents are real corpus text in contextual documents of several chunks (ISL 512 / 1024 / 2048, batch 8 / 16 /
32, plus a ragged set). Every timed iteration gets freshly prepared inputs; two different document sets
alternate and the last outputs of both are gated against HF fp32 CPU embeddings: per chunk cosine of the
projected floats and of the int8 vectors (min >= 0.99, mean >= 0.995). Two sets of tiny documents (32 documents
of about 16 tokens, and 8 documents of 1-64 tokens) gate the precision of short rows.

The HF reference is built on CPU on the first run (a few minutes) and cached under PPLX_REF_CACHE_DIR
(default ~/.cache/pplx_embed_v2_context/reference/bench_ref_v1.pt).

`fraction_of_target` in the result: geometric mean over the three ISLs of (best gated tok/s) / (target tok/s), where the target is 80 % of
the pure math / DRAM roofline (0 if a gate fails or if a config or the ragged set was not run).
`fraction_of_target_configs_run`: the same value for a partial run with at least one config of every ISL.
"""

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch

HF_MODEL_ID = "perplexity-ai/pplx-embed-v2-context-0.6b"
HF_REVISION = "6d1fddab0a18478acc0a51edd1e81333fe441095"
ALL_CONFIGS = [(s, b) for s in (512, 1024, 2048) for b in (8, 16, 32)]
TARGET_TOK_S = {512: 389_000, 1024: 375_000, 2048: 349_000}  # 80 % of the pure roofline at the best batch
MIN_COS = 0.99
MIN_MEAN_COS = 0.995


class Prep:
    def __init__(self):
        from transformers import AutoConfig, AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        self._hf_class = get_class_from_dynamic_module(
            "modeling_pplx_contextual.PplxContextualModel", HF_MODEL_ID, revision=HF_REVISION
        )
        self.config = AutoConfig.from_pretrained(HF_MODEL_ID, revision=HF_REVISION, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            HF_MODEL_ID, config=self.config, revision=HF_REVISION, padding_side="right"
        )

    def prepare_inputs(self, docs, task):
        return self._hf_class.prepare_inputs(self, docs, task)

    def __call__(self, docs):
        return self.prepare_inputs(docs, "document")


# ------------------------------------------------------------------------------------------------ reference
ISLS = (512, 1024, 2048)
DOCS_PER_ISL = 64
MIN_CORPUS_TOKENS = 300_000
CYCLE = (128, 64, 256, 32, 96, 192, 48, 160)
RAGGED = (2000, 1500, 900, 512, 300, 128, 60, 1800)


def doc_sizes(target, phase):
    budget = target - 24  # prefix, separators, tokenizer drift
    sizes, i = [], phase
    while True:
        s = CYCLE[i % len(CYCLE)]
        used = sum(sizes) + len(sizes)
        if used + s + 1 > budget:
            rest = budget - used - 1
            if rest >= 8:
                sizes.append(rest)
            break
        sizes.append(s)
        i += 1
    return sizes


TINY_LENGTHS = (1, 2, 4, 8, 16, 32, 48, 64)  # words, one single-chunk document each


def tiny_docs(prep):
    """Short-document precision checks: 32 documents of about 16 tokens in 3-8 chunks (padded length 32), and 8 single-chunk
    documents of 1-64 words."""
    from models.demos.pplx_embed_v2_context.tests.perf.profile_forward import WORDS, make_docs

    many = make_docs(prep, 32, 16, seed=32 * 7 + 16)
    rng = random.Random(2026)
    ragged = [[" ".join(rng.choice(WORDS) for _ in range(n))] for n in TINY_LENGTHS]
    return {"tiny32": many, "tiny8": ragged}


def build_reference(out):
    """Documents for every bench shape plus HF fp32 CPU embeddings of them."""
    from models.demos.pplx_embed_v2_context.reference.hf_e2e_reference import _token_spans, chunks_from_corpus, run_hf
    from models.demos.pplx_embed_v2_context.reference.hf_reference import load_reference_model

    _, offsets = _token_spans()
    if len(offsets) < MIN_CORPUS_TOKENS:  # checkout without the tech_reports corpus: repeat the available text
        from models.demos.pplx_embed_v2_context.reference.hf_reference import _corpus_text, load_tokenizer

        text = _corpus_text()
        n = len(load_tokenizer()(text, add_special_tokens=False, split_special_tokens=True)["input_ids"])
        text = "\n\n".join([text] * (MIN_CORPUS_TOKENS // max(n, 1) + 1))
        enc = load_tokenizer()(text, add_special_tokens=False, split_special_tokens=True, return_offsets_mapping=True)
        _token_spans.cache = (text, enc["offset_mapping"])
        offsets = enc["offset_mapping"]
    n_tok = len(offsets)
    docs = {}
    cursor = 0
    for s in ISLS:
        rows = []
        for d in range(DOCS_PER_ISL):
            sizes = doc_sizes(s, d)
            if cursor + sum(sizes) + 64 > n_tok:
                cursor = (cursor * 7 + 1013) % max(1, n_tok - 4 * s)  # wrap with a different phase
            rows.append(chunks_from_corpus(sizes, cursor))
            cursor += sum(sizes) + 37
        docs[s] = rows
    ragged = []
    for i, s in enumerate(RAGGED):
        sizes = doc_sizes(s, i + 3)
        ragged.append(chunks_from_corpus(sizes, (cursor + 4099 * (i + 1)) % max(1, n_tok - 4096)))
    model = load_reference_model()
    hf = {}
    for s in ISLS:
        t0 = time.time()
        hf[s] = run_hf(model, "documents", docs[s], batch_size=8)
        print(f"reference ISL {s}: {len(docs[s])} docs, {time.time() - t0:.0f} s", flush=True)
    hf["ragged"] = run_hf(model, "documents", ragged, batch_size=8)
    tiny = tiny_docs(Prep())
    for k, d in tiny.items():
        hf[k] = run_hf(model, "documents", d, batch_size=len(d))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save({"version": 3, "isls": ISLS, "docs": docs, "ragged": ragged, "tiny": tiny, "hf": hf}, tmp)
    tmp.replace(out)


def load_reference(path):
    if path is None:
        root = os.environ.get("PPLX_REF_CACHE_DIR") or os.path.expanduser("~/.cache/pplx_embed_v2_context/reference")
        path = Path(root) / "bench_ref_v1.pt"
    path = Path(path)
    if not path.exists():
        print(f"building the HF fp32 reference at {path} (CPU, a few minutes)", flush=True)
        build_reference(path)
    ref = torch.load(path, weights_only=False)
    if ref.get("version") != 3:
        print(f"{path} is an older reference version, rebuilding", flush=True)
        build_reference(path)
        ref = torch.load(path, weights_only=False)
    return ref


def cos_rows(a, b):
    a = a.double()
    b = b.double()
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def gate(outs_int8, outs_proj, ref, idx):
    cf, ci = [], []
    for k, i in enumerate(idx):
        rp, ri = ref["projected"][i], ref["int8"][i]
        tp, ti = outs_proj[k], outs_int8[k]
        if tuple(tp.shape) != tuple(rp.shape) or tuple(ti.shape) != tuple(ri.shape):
            raise ValueError(f"doc {i}: shape {tuple(tp.shape)} vs HF {tuple(rp.shape)}")
        if not (torch.isfinite(tp).all() and torch.isfinite(ti).all()):
            raise ValueError(f"doc {i}: non-finite output")
        cf.append(cos_rows(tp, rp))
        ci.append(cos_rows(ti, ri))
    cf, ci = torch.cat(cf), torch.cat(ci)
    return {
        "min_cos_proj": float(cf.min()),
        "mean_cos_proj": float(cf.mean()),
        "min_cos_int8": float(ci.min()),
        "mean_cos_int8": float(ci.mean()),
        "chunks": int(cf.numel()),
    }


def gate_ok(g):
    return (
        g["min_cos_proj"] >= MIN_COS
        and g["min_cos_int8"] >= MIN_COS
        and g["mean_cos_proj"] >= MIN_MEAN_COS
        and g["mean_cos_int8"] >= MIN_MEAN_COS
    )


def run_once(ttnn, device, m, feats):
    """Untimed prepare, timed forward + sync. Returns (seconds, int8_t, proj_t, inputs)."""
    inputs = m.prepare(feats, "document")
    ttnn.synchronize_device(device)
    t0 = time.perf_counter()
    vec_t, proj_t = m(inputs, return_projected=True)
    ttnn.synchronize_device(device)
    return time.perf_counter() - t0, vec_t, proj_t, inputs


def to_host(ttnn, m, vec_t, proj_t, inputs):
    vec = [t.float() for t in m.to_torch(vec_t, inputs)]
    proj = [t.float() for t in m.to_torch(proj_t, inputs)]
    ttnn.deallocate(vec_t)
    ttnn.deallocate(proj_t)
    inputs.deallocate()
    return vec, proj


def drop(ttnn, vec_t, proj_t, inputs):
    ttnn.deallocate(vec_t)
    ttnn.deallocate(proj_t)
    inputs.deallocate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None, help="reference file (default: built and cached on first use)")
    ap.add_argument("--out", default="bench_result.json")
    ap.add_argument("--configs", default="")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--no-ragged", action="store_true")
    a = ap.parse_args()
    configs = ALL_CONFIGS
    if a.configs:
        configs = [tuple(int(x) for x in c.split("x")) for c in a.configs.split(",")]
    full = sorted(configs) == sorted(ALL_CONFIGS) and not a.no_ragged
    ref = load_reference(a.ref)
    prep = Prep()
    res = {"configs": {}, "full": full, "errors": []}

    import ttnn
    import models.demos.pplx_embed_v2_context.demo.embedding_model as em

    params = dict(getattr(em, "DEVICE_PARAMS", {}) or {})
    t0 = time.perf_counter()
    device = ttnn.open_device(device_id=0, **params)
    try:
        embedder = em.TtPplxContextualEmbedder(device, with_vision=False)
        m = embedder.model
        res["setup_s"] = round(time.perf_counter() - t0, 1)
        print(f"setup {res['setup_s']} s, device params {params}", flush=True)
        for s, b in configs:
            key = f"{s}x{b}"
            r = {"isl": s, "batch": b}
            try:
                docs = ref["docs"][s]
                sets = [list(range(0, b)), list(range(b, 2 * b))]
                feats = [prep([docs[i] for i in idx]) for idx in sets]
                ntok = [int(f["attention_mask"].sum()) for f in feats]
                padded = [int(f["input_ids"].shape[1]) for f in feats]
                tw = time.perf_counter()
                for f in feats:  # warmup (compile, weights, trace capture)
                    _, v, p, x = run_once(ttnn, device, m, f)
                    drop(ttnn, v, p, x)
                r["warmup_s"] = round(time.perf_counter() - tw, 2)
                times, last = [], {}
                for it in range(a.iters):
                    k = it % 2
                    dt, v, p, x = run_once(ttnn, device, m, feats[k])
                    times.append(dt)
                    if it >= a.iters - 2:
                        last[k] = to_host(ttnn, m, v, p, x)
                    else:
                        drop(ttnn, v, p, x)
                med = statistics.median(times)
                g = [gate(last[k][0], last[k][1], ref["hf"][s], sets[k]) for k in (0, 1)]
                gm = {
                    f: min(x[f] for x in g) for f in ("min_cos_proj", "mean_cos_proj", "min_cos_int8", "mean_cos_int8")
                }
                r.update(
                    ms=round(med * 1e3, 3),
                    ms_all=[round(t * 1e3, 3) for t in times],
                    tokens=sum(ntok) / 2,
                    padded_len=max(padded),
                    tok_s=round(sum(ntok) / 2 / med, 1),
                    gate=gm,
                    gate_ok=gate_ok(gm),
                )
            except Exception as e:
                r["error"] = f"{type(e).__name__}: {e}"
                r["gate_ok"] = False
                res["errors"].append(f"{key}: {traceback.format_exc()[-1500:]}")
            res["configs"][key] = r
            print(f"{key}: " + json.dumps({k: v for k, v in r.items() if k != "ms_all"}), flush=True)
        if not a.no_ragged:
            try:
                idx = list(range(len(ref["ragged"])))
                f = prep(ref["ragged"])
                _, v, p, x = run_once(ttnn, device, m, f)
                vec, proj = to_host(ttnn, m, v, p, x)
                g = gate(vec, proj, ref["hf"]["ragged"], idx)
                res["ragged"] = {"gate": g, "gate_ok": gate_ok(g)}
            except Exception as e:
                res["ragged"] = {"error": f"{type(e).__name__}: {e}", "gate_ok": False}
                res["errors"].append(f"ragged: {traceback.format_exc()[-1500:]}")
            print("ragged: " + json.dumps(res["ragged"]), flush=True)
            for name, docs in ref["tiny"].items():  # short-document precision checks, eager capture then trace replay
                try:
                    f = prep(docs)
                    gs = []
                    for _ in range(2):
                        _, v, p, x = run_once(ttnn, device, m, f)
                        vec, proj = to_host(ttnn, m, v, p, x)
                        gs.append(gate(vec, proj, ref["hf"][name], list(range(len(docs)))))
                    g = min(gs, key=lambda q: q["min_cos_int8"])
                    res[name] = {"gate": g, "gate_ok": all(gate_ok(q) for q in gs)}
                except Exception as e:
                    res[name] = {"error": f"{type(e).__name__}: {e}", "gate_ok": False}
                    res["errors"].append(f"{name}: {traceback.format_exc()[-1500:]}")
                print(f"{name}: " + json.dumps(res[name]), flush=True)
    finally:
        ttnn.close_device(device)

    best, frac = {}, {}
    for s in sorted({c[0] for c in configs}):
        ok = [r for r in res["configs"].values() if r["isl"] == s and r.get("gate_ok")]
        if ok:
            top = max(ok, key=lambda r: r["tok_s"])
            best[s] = {"batch": top["batch"], "tok_s": top["tok_s"], "ms": top["ms"]}
            frac[s] = top["tok_s"] / TARGET_TOK_S[s]
    all_ok = all(r.get("gate_ok") for r in res["configs"].values()) and all(
        res.get(k, {"gate_ok": True})["gate_ok"] for k in ("ragged", "tiny32", "tiny8")
    )
    res["best"] = best
    res["frac_of_target"] = {s: round(v, 5) for s, v in frac.items()}
    res["gate_all_ok"] = bool(all_ok)
    fraction = math.exp(sum(math.log(v) for v in frac.values()) / len(frac)) if frac and len(frac) == 3 else 0.0
    res["fraction_of_target"] = round(fraction, 6) if (all_ok and full) else 0.0
    res["fraction_of_target_configs_run"] = round(fraction, 6) if all_ok else 0.0
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(
        f"Throughput against target: {res['fraction_of_target']}  (fraction of the 80 % roofline target, geomean over ISL 512/1024/2048 at the best batch;"
        f" gate {'PASS' if all_ok else 'FAIL'}; full={full})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
