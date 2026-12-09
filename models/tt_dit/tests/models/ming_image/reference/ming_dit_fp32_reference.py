#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""fp32 run of the Ming-Image DiT on the same inputs as the bf16 references, to measure the bf16 floor.

The reference model runs in bf16; two bf16 implementations of the 34-block DiT drift apart by rounding alone. This
script reruns the forwards of `ming_cpu_reference.py` (512x512, both prompts) and `ming_dit_reference.py` (2048x2048,
prompt 0, the given steps) with the DiT in fp32 (bf16 checkpoint weights upcast, fp32 activations) and saves the
outputs, so tests can compare the device and the bf16 reference against fp32:

    <run root>/ref_venv/bin/python ming_dit_fp32_reference.py --code ... --weights ... \
        --cond <run root>/reference/cpu --dit2048 <run root>/reference/cpu-dit2048 --out <run root>/reference/cpu-dit-fp32
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.1f}s] {msg}", flush=True)


def metrics(ref, out):
    a, b = ref.double().flatten(), out.double().flatten()
    a0, b0 = a - a.mean(), b - b.mean()
    return float(a0 @ b0 / (a0.norm() * b0.norm())), float((a - b).pow(2).mean().sqrt() / a.std())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", default=os.environ.get("MING_CODE"))
    p.add_argument("--weights", default=os.environ.get("MING_WEIGHTS"))
    p.add_argument("--cond", required=True)
    p.add_argument("--dit2048", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", default="0,6")
    args = p.parse_args()

    sdpa = torch.nn.functional.scaled_dot_product_attention

    def sdpa_compat(*a, enable_gqa=False, **kw):
        return sdpa(*a, **kw)

    torch.nn.functional.scaled_dot_product_attention = sdpa_compat
    sys.path.insert(0, str(Path(args.code).resolve()))
    from diffusion.transformer import DiffusionTransformer

    cond_dir, d2048, out = Path(args.cond), Path(args.dit2048), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ld = lambda f: torch.load(f, weights_only=True)  # noqa: E731
    entries, summary = [], {}

    dit = DiffusionTransformer.from_pretrained(str(Path(args.weights) / "transformer"), torch_dtype=torch.bfloat16)
    dit = dit.to("cpu").float().eval()
    log("loaded DiT, cast to fp32")

    cap = {}
    for i, b in enumerate(dit.layers):
        b.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(f"layer{i:02d}", o))

    def forward(latents, timestep, c1, c2):
        with torch.no_grad():
            o = dit(
                list(latents.float().unsqueeze(2).unbind(0)),
                timestep.float(),
                list(c1.float().unbind(0)),
                cap_feats_2=list(c2.float().unbind(0)),
                return_dict=False,
            )[0]
        return torch.stack([x[:, :1].float() for x in o], dim=0).squeeze(2)

    def save(name, t):
        torch.save(t.contiguous().clone(), out / f"{name}.pt")
        entries.append({"name": name, "shape": list(t.shape), "dtype": str(t.dtype)})

    def run(tag, latents, timestep, c1, c2, bf16_ref, bf16_layers=None):
        cap.clear()
        t = time.time()
        mo = forward(latents, timestep, c1, c2)
        save(f"{tag}_model_out_fp32", mo)
        pcc, rr = metrics(mo, bf16_ref)
        s = {"bf16_ref_vs_fp32_model_out": {"pcc": pcc, "rrmse": rr}, "seconds": round(time.time() - t, 1)}
        if bf16_layers is not None:  # 512 only (2048 layer stacks are 4 GB)
            layers = torch.cat([cap[f"layer{i:02d}"] for i in range(len(dit.layers))], dim=0)
            save(f"{tag}_layers_out_fp32", layers)
            n = bf16_layers.shape[1]
            s["bf16_ref_vs_fp32_layers_rrmse"] = [
                round(metrics(layers[i, :n], bf16_layers[i])[1], 5) for i in range(bf16_layers.shape[0])
            ]
        summary[tag] = s
        log(f"{tag}: bf16 reference vs fp32: pcc {pcc:.6f} rrmse {rr * 100:.3f}% ({s['seconds']}s)")
        json.dump({"summary": summary, "tensors": entries}, open(out / "manifest.json", "w"), indent=1)

    for pi in (0, 1):
        P = f"p{pi}_"
        c1, c2 = ld(cond_dir / f"{P}cond_learnable.pt"), ld(cond_dir / f"{P}directvlm_out.pt")
        run(
            f"{P}dit512",
            ld(cond_dir / f"{P}dit512_latents.pt"),
            ld(cond_dir / f"{P}dit512_timestep.pt"),
            c1,
            c2,
            ld(cond_dir / f"{P}dit512_model_out.pt").float(),
            ld(cond_dir / f"{P}dit512_layers_out.pt").float(),
        )

    c1, c2 = ld(cond_dir / "p0_cond_learnable.pt"), ld(cond_dir / "p0_directvlm_out.pt")
    lat = ld(d2048 / "p0_latents.pt")
    for s in (int(v) for v in args.steps.split(",")):
        run(f"p0_s{s}", lat, ld(d2048 / f"p0_s{s}_timestep.pt"), c1, c2, ld(d2048 / f"p0_s{s}_model_out.pt").float())
    log("done")


if __name__ == "__main__":
    main()
