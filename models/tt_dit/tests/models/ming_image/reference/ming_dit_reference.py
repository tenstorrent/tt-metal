# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU reference for the Ming-Image DiT alone at a given size (default the production 2048x2048).

Loads only the DiT (`diffusion/transformer.py` DiffusionTransformer, bf16, CPU) from the public reference code and
runs one forward per requested step on the caption features that `ming_cpu_reference.py` saved (connector output
`p<i>_cond_learnable` and direct-VLM output `p<i>_directvlm_out`), saving the block inputs and outputs the tt_dit
module tests compare against. Run with the pinned reference venv:

    <run root>/ref_venv/bin/python ming_dit_reference.py --code <run root>/Ming-Image \
        --weights <run root>/weights/Ming-Image-0.2-Design --cond <run root>/reference/cpu \
        --out <run root>/reference/cpu-dit2048 [--size 2048] [--prompt 0] [--steps 0,6]

The first step also checks the loader against the 512x512 forward saved by `ming_cpu_reference.py` when present.

With `--fp32` it runs the same forwards (both prompts' 512x512 forward of `ming_cpu_reference.py`, then the 2048x2048
steps) with the DiT in fp32 and saves only the velocities `<tag>_model_out_fp32`: the bf16 reference drifts from
them over the 34 blocks, and the tests gate the device's velocity against them with that drift as the floor
(`--out <run root>/reference/cpu-dit-fp32`).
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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--code", default=os.environ.get("MING_CODE"))
    p.add_argument("--weights", default=os.environ.get("MING_WEIGHTS"))
    p.add_argument("--cond", required=True, help="folder with ming_cpu_reference.py outputs (manifest.json)")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=2048)
    p.add_argument("--prompt", type=int, default=0)
    p.add_argument("--steps", default="0,6", help="comma list of scheduler step indices (12-step schedule)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-layers", default="0,1,14,28,29", help="main layers whose outputs are saved (first step)")
    p.add_argument("--fp32", action="store_true", help="run the DiT in fp32 and save only the velocities")
    return p.parse_args()


def patch_sdpa_enable_gqa():
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def sdpa_compat(*a, enable_gqa=False, **kw):
        assert not enable_gqa
        return sdpa(*a, **kw)

    torch.nn.functional.scaled_dot_product_attention = sdpa_compat


def metrics(ref, out):
    a, b = ref.double().flatten(), out.double().flatten()
    a0, b0 = a - a.mean(), b - b.mean()
    return float(a0 @ b0 / (a0.norm() * b0.norm())), float((a - b).pow(2).mean().sqrt() / a.std())


def main():
    args = parse_args()
    if tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) < (2, 5):
        patch_sdpa_enable_gqa()
    sys.path.insert(0, str(Path(args.code).resolve()))
    from diffusion.transformer import DiffusionTransformer

    cond_dir = Path(args.cond)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    entries = []

    def save(name, t, note=""):
        if t.is_complex():
            t = torch.view_as_real(t)
        t = t.detach().contiguous().clone()
        torch.save(t, out / f"{name}.pt")
        entries.append(
            {"name": name, "file": f"{name}.pt", "shape": list(t.shape), "dtype": str(t.dtype), "note": note}
        )

    t = time.time()
    dit = DiffusionTransformer.from_pretrained(str(Path(args.weights) / "transformer"), torch_dtype=torch.bfloat16)
    dit = dit.to("cpu").eval()
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    dit = dit.to(dtype)
    log(f"loaded DiT ({dtype}) in {time.time() - t:.1f}s; threads {torch.get_num_threads()}")

    P = f"p{args.prompt}_"
    cond = torch.load(cond_dir / f"{P}cond_learnable.pt")  # [1, 256, 2560]
    cond2 = torch.load(cond_dir / f"{P}directvlm_out.pt")  # [1, L_text, 3840]
    timesteps = torch.load(cond_dir / "sched_2048_timesteps.pt")

    cap = {}

    def keep(name):
        def hook(mod, a, kw, o):
            if not args.fp32:
                cap[name] = (a, o)

        return hook

    blocks = list(dit.noise_refiner) + list(dit.context_refiner) + list(dit.layers)
    names = [f"noise_refiner{i}" for i in range(len(dit.noise_refiner))]
    names += [f"context_refiner{i}" for i in range(len(dit.context_refiner))]
    names += [f"layer{i:02d}" for i in range(len(dit.layers))]
    for n, b in zip(names, blocks):
        b.register_forward_hook(keep(n), with_kwargs=True)
    dit.t_embedder.register_forward_hook(keep("t_emb"), with_kwargs=True)
    dit.cap_embedder.register_forward_hook(keep("cap_emb"), with_kwargs=True)
    dit.all_final_layer["2-1"].register_forward_hook(keep("final"), with_kwargs=True)

    def forward(latents, timestep, c1, c2):
        if args.fp32:
            timestep, c1, c2 = timestep.float(), c1.float(), c2.float()
        with torch.no_grad():
            o = dit(
                list(latents.to(dtype).unsqueeze(2).unbind(0)),
                timestep,
                list(c1.unbind(0)),
                cap_feats_2=list(c2.unbind(0)),
                return_dict=False,
            )[0]
        return torch.stack([x[:, :1].float() for x in o], dim=0).squeeze(2)

    meta = {"size": args.size, "prompt": args.prompt, "seed": args.seed, "torch": torch.__version__, "checks": {}}
    lat_hw = args.size // 8
    latents = torch.randn(
        1, dit.in_channels, lat_hw, lat_hw, generator=torch.manual_seed(args.seed), dtype=torch.float32
    )

    if args.fp32:
        for pi in (0, 1):
            Q = f"p{pi}_"
            mo = forward(
                torch.load(cond_dir / f"{Q}dit512_latents.pt"),
                torch.load(cond_dir / f"{Q}dit512_timestep.pt"),
                torch.load(cond_dir / f"{Q}cond_learnable.pt"),
                torch.load(cond_dir / f"{Q}directvlm_out.pt"),
            )
            save(f"{Q}dit512_model_out_fp32", mo, "[1, 16, 64, 64] fp32 DiT velocity")
            pcc, rr = metrics(mo, torch.load(cond_dir / f"{Q}dit512_model_out.pt"))
            meta["checks"][f"{Q}dit512_bf16_vs_fp32"] = {"pcc": pcc, "rrmse": rr}
            log(f"{Q}dit512: bf16 reference vs fp32: pcc {pcc:.6f} rrmse {rr * 100:.3f}%")
        for s in (int(v) for v in args.steps.split(",")):
            timestep = ((1000 - timesteps[s]) / 1000).reshape(1)
            save(f"{P}s{s}_model_out_fp32", forward(latents, timestep, cond, cond2), f"fp32 DiT velocity, step {s}")
            log(f"step {s} done")
        json.dump({"meta": meta, "tensors": entries}, open(out / "manifest.json", "w"), indent=1)
        return

    # loader check at 512 against ming_cpu_reference.py
    ref512 = cond_dir / f"{P}dit512_model_out.pt"
    if ref512.exists():
        lat = torch.load(cond_dir / f"{P}dit512_latents.pt")
        ts = torch.load(cond_dir / f"{P}dit512_timestep.pt")
        t = time.time()
        mo = forward(lat, ts, cond, cond2)
        pcc, rr = metrics(torch.load(ref512), mo)
        meta["checks"]["model_out_512_vs_ming_cpu_reference"] = {"pcc": pcc, "rrmse": rr}
        log(f"512 check: pcc {pcc:.6f} rrmse {rr:.2e} ({time.time() - t:.1f}s)")

    save(f"{P}latents", latents, f"[1, 16, {lat_hw}, {lat_hw}] fp32 randn, torch.manual_seed({args.seed})")
    keep_layers = [int(i) for i in args.keep_layers.split(",")]
    for si, s in enumerate(int(v) for v in args.steps.split(",")):
        S = f"{P}s{s}_"
        tstep = timesteps[s]
        timestep = ((1000 - tstep) / 1000).reshape(1)
        cap.clear()
        t = time.time()
        mo = forward(latents, timestep, cond, cond2)
        log(f"step {s}: t {float(tstep):.3f}, model timestep {float(timestep):.4f}, forward {time.time() - t:.1f}s")
        save(f"{S}timestep", timestep, f"model timestep input (1000 - t) / 1000, t = {float(tstep)} (step {s} of 12)")
        save(f"{S}t_emb", cap["t_emb"][1], "adaln_input [1, 256]")
        save(f"{S}model_out", mo, "[1, 16, H/8, W/8] fp32 velocity (transformer output; the pipeline negates it)")
        save(f"{S}final_out", cap["final"][1], "[1, n_img + cap_padded, 64] final layer output")
        a, o = cap["layer29"]
        save(f"{S}layer29_out", o, "")
        if si == 0:
            save(f"{P}cap_emb_out", cap["cap_emb"][1], "[256, 3840]")
            a, o = cap["noise_refiner0"]
            save(f"{S}noise_refiner_in", a[0], "[1, n_img, 3840]")
            save(f"{S}noise_refiner_freqs", a[2], "complex64 [1, n_img, 64] as view_as_real")
            for i in range(len(dit.noise_refiner)):
                save(f"{S}noise_refiner{i}_out", cap[f"noise_refiner{i}"][1], "")
            a, o = cap["context_refiner0"]
            save(f"{P}context_refiner_in", a[0], "[1, cap_padded, 3840]")
            save(f"{P}context_refiner_mask", a[1], "bool [1, cap_padded]")
            save(f"{P}context_refiner_freqs", a[2], "complex64 [1, cap_padded, 64]")
            for i in range(len(dit.context_refiner)):
                save(f"{P}context_refiner{i}_out", cap[f"context_refiner{i}"][1], "")
            a, o = cap["layer00"]
            save(f"{S}unified_in", a[0], "[1, n_img + cap_padded, 3840] = [image ; caption]")
            save(f"{S}unified_mask", a[1], "bool [1, n_img + cap_padded]")
            save(f"{S}unified_freqs", a[2], "complex64 [1, n_img + cap_padded, 64]")
            for i in keep_layers:
                save(f"{S}layer{i:02d}_out", cap[f"layer{i:02d}"][1], "")
        json.dump({"meta": meta, "tensors": entries}, open(out / "manifest.json", "w"), indent=1)
    log(f"done: {len(entries)} tensors in {out}")


if __name__ == "__main__":
    main()
