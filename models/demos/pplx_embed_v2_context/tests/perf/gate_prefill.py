# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""S512 prefill accuracy gate for pplx-embed-v2-context-0.6b: TT vs HF fp32 at equal inputs.

For each shape (b8/b16/b32 at S512) and path ("full", "padded") it feeds the inputs of
prefill_common.make_features (real text from the repo corpus, query prefix token, fixed seeded
padding lengths) to
  HF   PplxContextualModel._pool(features, "query") in fp32 on CPU (the projected vectors
       encode_queries quantizes), then round(tanh(x) * 127).clamp(-128, 127) (HF `encode`);
  TT   PplxContextualModelTT.forward(inputs, return_projected=True) with the named config (eager;
       bench_prefill.py checks the traced replay equals the eager output bit for bit).
Per row it takes the cosine of the projected float vectors and of the int8 vectors.

PASS for a (shape, path) iff min over rows of both cosines >= COS_BAR (0.99, tests/e2e_common.py).
The script exits 0 only if every selected case passes.

HF results are memoized under PPLX_REF_CACHE_DIR (prefill_gate_<key>.pt), keyed by the input ids,
the mask and the e2e reference code hash. HF runs before the device is opened.

  python models/demos/pplx_embed_v2_context/tests/perf/gate_prefill.py --config default --out /tmp/g.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tests.e2e_common import COS_BAR, e2e_metrics
from models.demos.pplx_embed_v2_context.tests.perf.prefill_common import (
    BATCH_SIZES,
    PATHS,
    build_model,
    make_features,
    open_device,
    shape_id,
)

ALL_SHAPES = [shape_id(b, p) for b in BATCH_SIZES for p in PATHS]


def parse_shape(sid: str) -> tuple[int, str]:
    b, _, path = sid.split("_")
    return int(b[1:]), path


def _ref_path(feats: dict) -> Path:
    from models.demos.pplx_embed_v2_context.reference.hf_e2e_reference import e2e_reference_code_hash
    from models.demos.pplx_embed_v2_context.reference.hf_reference import reference_cache_dir

    h = hashlib.sha1(b"prefill_gate_v1|" + e2e_reference_code_hash().encode())
    h.update(feats["input_ids"].numpy().tobytes())
    h.update(feats["attention_mask"].numpy().tobytes())
    return reference_cache_dir() / f"prefill_gate_{h.hexdigest()[:16]}.pt"


@torch.inference_mode()
def hf_reference(feats: dict, model_holder: dict) -> dict:
    """{"projected": [B, 1024] fp32, "int8": [B, 1024] fp32 integer values, "seconds"}; memoized."""
    path = _ref_path(feats)
    if path.exists():
        return torch.load(path, weights_only=False)
    if "m" not in model_holder:
        from models.demos.pplx_embed_v2_context.reference.hf_reference import load_reference_model

        model_holder["m"] = load_reference_model()
    model = model_holder["m"]
    t0 = time.perf_counter()
    projected = model._pool(dict(feats), "query")[:, 0].float()
    int8 = torch.round(torch.tanh(projected) * 127).clamp(-128, 127)
    out = {"projected": projected, "int8": int8, "seconds": time.perf_counter() - t0}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


def run_gate(config: str, shapes: list[str], hf_only: bool = False) -> list[dict]:
    holder = {}
    cases = []
    for sid in shapes:
        batch, path = parse_shape(sid)
        feats = make_features(batch, path)
        ref = hf_reference(feats, holder)
        print(f"HF {sid}: ready ({ref['seconds']:.1f} s when computed)", flush=True)
        cases.append((sid, feats, ref))
    holder.clear()
    if hf_only:
        return []

    results = []
    device = open_device(trace_region_size=0)
    try:
        model = build_model(device, config)
        for sid, feats, ref in cases:
            inputs = model.prepare(feats, task="query")
            out, proj = model(inputs, return_projected=True)
            tt_int8 = model.to_torch(out, inputs)
            tt_proj = model.to_torch(proj, inputs)
            ttnn.deallocate(out)
            ttnn.deallocate(proj)
            inputs.deallocate()
            ref_rows = {
                "projected": [r[None] for r in ref["projected"]],
                "int8": [r[None] for r in ref["int8"]],
                "seconds": ref["seconds"],
            }
            m = e2e_metrics(tt_int8, tt_proj, ref_rows)
            ok = m["min_cos_float"] >= COS_BAR and m["min_cos_int8"] >= COS_BAR
            r = {
                "shape": sid,
                "config": config,
                "rows": m["vectors"],
                "min_cos_float": m["min_cos_float"],
                "worst_row": m["worst_vector"],
                "min_cos_int8": m["min_cos_int8"],
                "mean_cos_float": m["cos_float"].mean().item(),
                "int8_exact_frac": m["int8_exact_frac"],
                "int8_max_abs_diff": m["int8_max_abs_diff"],
                "bar": COS_BAR,
                "pass": ok,
            }
            print(
                f"GATE {sid} config={config} {'PASS' if ok else 'FAIL'} min_cos_float={r['min_cos_float']:.6f} "
                f"(row {r['worst_row']}) min_cos_int8={r['min_cos_int8']:.6f} mean_cos_float={r['mean_cos_float']:.6f} "
                f"int8_exact={r['int8_exact_frac']:.4f} int8_max_abs_diff={r['int8_max_abs_diff']:.0f}",
                flush=True,
            )
            results.append(r)
    finally:
        ttnn.close_device(device)
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="default", help="named PrecisionConfig (prefill_common.CONFIGS)")
    ap.add_argument("--shapes", default=",".join(ALL_SHAPES), help="comma list of shape ids")
    ap.add_argument("--out", type=Path, help="JSON result file")
    ap.add_argument("--hf-only", action="store_true", help="only compute / cache the HF references (no device)")
    args = ap.parse_args(argv)

    results = run_gate(args.config, args.shapes.split(","), args.hf_only)
    if args.hf_only:
        return 0
    passed = all(r["pass"] for r in results)
    print(
        f"GATE_OVERALL config={args.config} {'PASS' if passed else 'FAIL'} ({sum(r['pass'] for r in results)}/{len(results)})"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": args.config, "pass": passed, "results": results}, indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
