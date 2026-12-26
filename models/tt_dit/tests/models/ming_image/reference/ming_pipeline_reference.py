# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU end-to-end reference for Ming-Image-0.2-Design text-to-image.

Runs the public reference code (github.com/inclusionAI/Ming-Image) unchanged through its own entry points,
infer.load_model_and_processor and infer.run_generation (the code path of `infer.py --task text-to-image
--device cpu --device-map none --attn-implementation eager`): same chat template, processor, MLLM conditioning,
FlowMatch scheduler, seed noise (torch.manual_seed(seed) inside the reference sampler), DiT loop and VAE decode.
Light wrappers only observe it: they save the initial noise, the per-step latents' final value, the schedule,
the VAE input, and log one line per denoising step.

Per prompt index i, writes to <out>:
  p<i>_image_rgba.png   the image exactly as infer.py saves it (the VAE decodes 4 channels -> RGBA PNG)
  p<i>_image_rgb.png    Image.convert("RGB") of it (alpha dropped; the reference code does no compositing,
                        and open_clip's preprocess does the same convert before CLIP)
  p<i>_noise.pt         initial latent noise [1, 16, H/8, W/8] fp32 from prepare_latents
  p<i>_final_latent.pt  latent after the last scheduler step (fp32, before the VAE scale/shift)
  p<i>_vae_input.pt     the tensor given to vae.decode (after scale/shift, VAE dtype)
  p<i>_schedule.pt      {"timesteps", "sigmas", "model_timestep_input"} used by the sampler
  p<i>_meta.json        prompt, settings, schedule, step times, wall times, image stats
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.1f}s] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--code", default=os.environ.get("MING_CODE"), help="Ming-Image repo checkout")
    p.add_argument("--weights", default=os.environ.get("MING_WEIGHTS"), help="Ming-Image-0.2-Design checkpoint dir")
    p.add_argument("--spec", required=True, help="spec.yaml with inputs.prompts and inputs.seed")
    p.add_argument("--prompts", default="0", help="comma list of prompt indices from the spec")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=2048, help="square size (the reference snaps it to 1024 or 2048)")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--cfg", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=None, help="default: inputs.seed of the spec")
    p.add_argument(
        "--dtype", default="bfloat16", choices=["bfloat16", "float32"], help="model dtype (bfloat16 as in the card)"
    )
    return p.parse_args()


def patch_sdpa_enable_gqa():
    """diffusers 0.36 passes enable_gqa= to SDPA, which torch < 2.5 rejects; the DiT never needs GQA."""
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def sdpa_compat(*a, enable_gqa=False, **kw):
        assert not enable_gqa, "enable_gqa=True is not supported by this torch"
        return sdpa(*a, **kw)

    torch.nn.functional.scaled_dot_product_attention = sdpa_compat


def main():
    args = parse_args()
    if tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) < (2, 5):
        patch_sdpa_enable_gqa()
        log("patched F.scaled_dot_product_attention to drop enable_gqa (torch < 2.5)")
    code = Path(args.code).resolve()
    sys.path.insert(0, str(code))
    import infer  # the reference entry point
    import numpy as np
    import yaml

    spec = yaml.safe_load(open(args.spec))
    prompts = spec["inputs"]["prompts"]
    seed = int(spec["inputs"]["seed"]) if args.seed is None else args.seed
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    weights = Path(args.weights).resolve()
    log(
        f"torch {torch.__version__} dtype {args.dtype} threads {torch.get_num_threads()} size {args.size} steps {args.steps} cfg {args.cfg} seed {seed}"
    )

    t = time.time()
    profile = infer.load_checkpoint_capabilities(weights)
    sampling = profile.resolve_sampling_parameters(steps=args.steps, cfg=args.cfg)
    load_args = SimpleNamespace(
        processor=None, dtype=args.dtype, attn_implementation="eager", device="cpu", device_map="none", num_gpus=1
    )
    model, processor = infer.load_model_and_processor(weights, load_args)
    model.eval()
    t_load = round(time.time() - t, 2)
    log(f"loaded in {t_load}s; sampling {sampling.__dict__}")

    pipe = model.diffusion_loss.pipelines
    sched = pipe.scheduler
    cap = {}

    # ---- observers (no change to the computation) ----
    orig_prepare = pipe.prepare_latents

    def prepare_latents(*a, **kw):
        lat = orig_prepare(*a, **kw)
        cap["noise"] = lat.detach().clone()
        log(f"noise {list(lat.shape)} {lat.dtype} std {float(lat.std()):.4f}")
        return lat

    pipe.prepare_latents = prepare_latents

    orig_step = sched.step

    def sched_step(model_output, timestep, sample, *a, **kw):
        res = orig_step(model_output, timestep, sample, *a, **kw)
        i = len(cap["step_s"])
        now = time.time()
        dt = now - cap["t_step"]
        cap["t_step"] = now
        cap["step_s"].append(round(dt, 2))
        lat = res[0] if isinstance(res, tuple) else res.prev_sample
        cap["last_latent"] = lat.detach().clone()
        log(
            f"step {i + 1}/{sampling.steps} t={float(timestep):.3f} {dt:.1f}s (dit {cap['dit_s'][-1]:.1f}s) "
            f"vel_std {float(model_output.std()):.4f} latent_std {float(lat.std()):.4f}"
        )
        return res

    sched.step = sched_step

    def dit_pre(mod, a):
        cap["t_dit"] = time.time()

    def dit_post(mod, a, o):
        cap["dit_s"].append(round(time.time() - cap["t_dit"], 2))

    hooks = [pipe.transformer.register_forward_pre_hook(dit_pre), pipe.transformer.register_forward_hook(dit_post)]

    orig_decode = pipe.vae.decode

    def vae_decode(z, *a, **kw):
        cap["vae_input"] = z.detach().clone()
        log(f"vae decode input {list(z.shape)} {z.dtype}")
        t = time.time()
        r = orig_decode(z, *a, **kw)
        cap["vae_s"] = round(time.time() - t, 2)
        log(f"vae decode {cap['vae_s']}s")
        return r

    pipe.vae.decode = vae_decode

    orig_cond = model.get_condition_embeds_for_image_gen

    def get_cond(*a, **kw):
        t = time.time()
        r = orig_cond(*a, **kw)
        cap["cond_s"] = round(time.time() - t, 2)
        log(f"MLLM + connector conditioning {cap['cond_s']}s; DiT loop starts")
        cap["t_step"] = time.time()
        return r

    model.get_condition_embeds_for_image_gen = get_cond

    for pi in [int(s) for s in args.prompts.split(",")]:
        prompt = prompts[pi]
        P = f"p{pi}_"
        cap.clear()
        cap.update(step_s=[], dit_s=[])
        log(f"prompt {pi}: {prompt!r}")
        t = time.time()
        with torch.no_grad():
            images = infer.run_generation(
                model,
                processor,
                profile,
                task="text-to-image",
                prompt=prompt,
                input_image=None,
                resolution=args.size,
                sampling=sampling,
                seed=seed,
                num_layers=1,
                dtype=getattr(torch, args.dtype),
            )
        wall = round(time.time() - t, 2)
        image = images[0]
        image.save(out / f"{P}image_rgba.png")  # as infer.py's _save_outputs
        image.convert("RGB").save(out / f"{P}image_rgb.png")
        arr = np.asarray(image)
        torch.save(cap["noise"], out / f"{P}noise.pt")
        torch.save(cap["last_latent"], out / f"{P}final_latent.pt")
        torch.save(cap["vae_input"], out / f"{P}vae_input.pt")
        ts = sched.timesteps.detach().clone().float()
        sig = sched.sigmas.detach().clone().float()
        torch.save(
            {"timesteps": ts, "sigmas": sig, "model_timestep_input": (1000 - ts) / 1000}, out / f"{P}schedule.pt"
        )
        meta = {
            "prompt_index": pi,
            "prompt": prompt,
            "seed": seed,
            "size": list(image.size),
            "steps": sampling.steps,
            "cfg": sampling.cfg,
            "dtype": args.dtype,
            "device": "cpu",
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "timesteps": ts.tolist(),
            "sigmas": sig.tolist(),
            "image_mode": image.mode,
            "image_shape": list(arr.shape),
            "rgb_mean": float(arr[..., :3].mean()),
            "rgb_std": float(arr[..., :3].std()),
            "alpha_min_mean_max": [int(arr[..., 3].min()), float(arr[..., 3].mean()), int(arr[..., 3].max())]
            if arr.shape[-1] == 4
            else None,
            "noise_std": float(cap["noise"].std()),
            "final_latent_std": float(cap["last_latent"].std()),
            "wall_s": {
                "load": t_load,
                "generate_total": wall,
                "mllm_connector": cap.get("cond_s"),
                "denoise_steps": cap["step_s"],
                "dit_forwards": cap["dit_s"],
                "denoise_total": round(sum(cap["step_s"]), 2),
                "vae_decode": cap.get("vae_s"),
            },
        }
        json.dump(meta, open(out / f"{P}meta.json", "w"), indent=1)
        log(
            f"prompt {pi} done in {wall}s: {image.size} {image.mode} rgb_std {meta['rgb_std']:.1f} alpha {meta['alpha_min_mean_max']}"
        )

    for h in hooks:
        h.remove()
    log("done")


if __name__ == "__main__":
    main()
