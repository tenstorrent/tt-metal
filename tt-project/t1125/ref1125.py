#!/usr/bin/env python3
"""Task 1125, R2: the 10Eros-Max Turbo file rendered by ComfyUI's own loader and sampler on CPU, fp32.

Code that is not ours end to end: ComfyUI's loaders, its H3 text encoder, model, sigma shift, scheduler,
sampler and VAEs. This script only calls the functions the card's workflow nodes call, in the workflow's
order (H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json, first pass): MiniMaxH3ReferenceToVideo (text only),
MiniMaxH3SigmaShift 12/3, BasicScheduler simple, KSamplerSelect lcm, BasicGuider, RandomNoise,
SamplerCustomAdvanced's sample call, LTXVSeparateAVLatent, VAEDecode, VAEDecodeAudio. Left out with a
reason in the sheet: the workflow's sparse-attention node (a node pack; dense here), its second pass
(upscaler plus 3 steps) and its quantized files (the fp32 route is asked for).

Passive recorders only: the start noise, the latent before and the clean estimate after each forward, wall
time a forward. Run with `python -I` from a folder that is not the clone.

--noise-only draws the start noise and the sampler's per-step noise with ComfyUI's own functions and no
model, so the device twins can be fed the same numbers.
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--comfy", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--unet")
ap.add_argument("--te")
ap.add_argument("--vae")
ap.add_argument("--audio-vae")
ap.add_argument("--prompt-file")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--width", type=int, default=448)
ap.add_argument("--height", type=int, default=256)
ap.add_argument("--frames", type=int, default=107)
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--sampler", default="lcm")
ap.add_argument("--scheduler", default="simple")
ap.add_argument("--shift-video", type=float, default=12.0)
ap.add_argument("--shift-audio", type=float, default=3.0)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--noise-only", action="store_true")
a = ap.parse_args()

sys.argv = [sys.argv[0], "--cpu", "--fp32-unet", "--fp32-vae", "--fp32-text-enc", "--disable-dynamic-vram"]
sys.path.insert(0, a.comfy)
os.makedirs(a.out, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(a.out, "noise.log" if a.noise_only else "run.log"), "a")


def say(text):
    line = f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC +{time.time() - T0:7.0f}s] {text}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(a.threads)

import comfy.k_diffusion.sampling  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_custom_sampler as cs  # noqa: E402
import comfy_extras.nodes_minimax_h3 as h3  # noqa: E402
from comfy_extras.nodes_audio import vae_decode_audio  # noqa: E402


def sha(t):
    return hashlib.sha256(t.detach().contiguous().float().numpy().tobytes()).hexdigest()


def save(name, t):
    arr = t.detach().float().cpu().numpy()
    np.save(os.path.join(a.out, name + ".npy"), arr)
    return f"{name} {tuple(arr.shape)} sha256 {sha(t)[:16]}"


def commit():
    import subprocess

    return subprocess.run(["/usr/bin/git", "-C", a.comfy, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


say(f"comfyui {commit()}, torch {torch.__version__}, {a.threads} threads, device {comfy.model_management.get_torch_device()}, "
    f"seed {a.seed}, {a.width}x{a.height}, {a.frames} frames, {a.sampler}/{a.scheduler} {a.steps} steps, "
    f"shift {a.shift_video}/{a.shift_audio}")

latent = h3.EmptyMiniMaxH3LatentAV.execute(a.width, a.height, a.frames).args[0]
shapes = [tuple(t.shape) for t in latent["samples"].unbind()]
say(f"latent shapes video {shapes[0]} audio {shapes[1]}")

noise = cs.RandomNoise.execute(a.seed).args[0]
start = noise.generate_noise(latent)
video_noise, audio_noise = start.unbind()
say("start noise: " + save("noise-video", video_noise) + "; " + save("noise-audio", audio_noise))

# The sampler's own per-step noise (LCM): ComfyUI's default_noise_sampler on the packed latent, as sample_lcm
# builds it. One draw a step that does not land on sigma 0.
packed, packed_shapes = comfy.utils.pack_latents(list(start.unbind()))
draw = comfy.k_diffusion.sampling.default_noise_sampler(packed, seed=a.seed)
for i in range(a.steps - 1):
    parts = comfy.utils.unpack_latents(draw(None, None), packed_shapes)
    say(f"step noise {i}: " + save(f"stepnoise{i}-video", parts[0]) + "; " + save(f"stepnoise{i}-audio", parts[1]))
say(f"packed latent shape {tuple(packed.shape)}")
if a.noise_only:
    say("NOISE1125 ok")
    sys.exit(0)

prompt = open(a.prompt_file).read().strip()
say(f"prompt sha256 {hashlib.sha256(prompt.encode()).hexdigest()[:16]} ({len(prompt)} chars)")

t = time.time()
clip = comfy.sd.load_clip([a.te], clip_type=comfy.sd.CLIPType.MINIMAX)
say(f"text encoder loaded in {time.time() - t:.0f}s")
t = time.time()
cond, latent = h3.MiniMaxH3ReferenceToVideo.execute(clip, prompt, a.width, a.height, a.frames).args[:2]
say(f"text encoded in {time.time() - t:.0f}s: " + save("cond", cond[0][0]))
del clip
gc.collect()
comfy.model_management.unload_all_models()
comfy.model_management.soft_empty_cache()

t = time.time()
model = comfy.sd.load_diffusion_model(a.unet)
say(f"diffusion model loaded in {time.time() - t:.0f}s: {type(model.model).__name__} / "
    f"{type(model.model.diffusion_model).__name__}, dtype {model.model.get_dtype()}, "
    f"manual cast {model.model.manual_cast_dtype}")
model = h3.MiniMaxH3SigmaShift.execute(model, a.shift_video, a.shift_audio).args[0]
sigmas = cs.BasicScheduler.execute(model, a.scheduler, a.steps, 1.0).args[0]
say("sigmas " + json.dumps([round(float(s), 6) for s in sigmas]))
np.save(os.path.join(a.out, "sigmas.npy"), sigmas.numpy())
sampler = cs.KSamplerSelect.execute(a.sampler).args[0]
guider = cs.BasicGuider.execute(model, cond).args[0]

marks = [time.time()]


def recorder(step, x0, x, total_steps):
    # Called after forward `step`: x is the latent that went in, x0 the clean estimate, both packed and
    # in the sampler's space (audio carried at the video schedule's scale).
    now = time.time()
    say(f"forward {step + 1}/{total_steps} done in {now - marks[-1]:.0f}s: " + save(f"x-in-{step}", x) + "; " + save(f"x0-{step}", x0))
    marks.append(now)
    with open(os.path.join(a.out, f"forward-{step + 1}.json"), "w") as f:
        json.dump({"forward": step + 1, "of": total_steps, "seconds": round(now - marks[-2], 1), "utc": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, f)


latent_image = comfy.sample.fix_empty_latent_channels(guider.model_patcher, latent["samples"], None, None)
say("sampling starts")
marks[0] = time.time()
samples = guider.sample(noise.generate_noise(latent), latent_image, sampler, sigmas, denoise_mask=None,
                        callback=recorder, disable_pbar=True, seed=noise.seed)
samples = samples.to(comfy.model_management.intermediate_device())
video_latent, audio_latent = samples.unbind()
say(f"sampling done in {time.time() - marks[0]:.0f}s: " + save("latent-video", video_latent) + "; " + save("latent-audio", audio_latent))
del model, guider
gc.collect()
comfy.model_management.unload_all_models()
comfy.model_management.soft_empty_cache()

t = time.time()
sd, metadata = comfy.utils.load_torch_file(a.audio_vae, return_metadata=True)
audio_vae = comfy.sd.VAE(sd=sd, metadata=metadata)
audio = vae_decode_audio(audio_vae, {"samples": audio_latent})
wave_t = audio["waveform"][0].detach().float().cpu()
np.save(os.path.join(a.out, "audio.npy"), wave_t.numpy())
import wave  # noqa: E402

with wave.open(os.path.join(a.out, "audio.wav"), "wb") as w:
    w.setnchannels(wave_t.shape[0])
    w.setsampwidth(2)
    w.setframerate(int(audio["sample_rate"]))
    w.writeframes((wave_t.clamp(-1, 1).T.contiguous().numpy() * 32767.0).astype("<i2").tobytes())
say(f"audio decoded in {time.time() - t:.0f}s: {tuple(wave_t.shape)} at {audio['sample_rate']} Hz")
del audio_vae, sd
gc.collect()

t = time.time()
sd, metadata = comfy.utils.load_torch_file(a.vae, return_metadata=True)
vae = comfy.sd.VAE(sd=sd, metadata=metadata)
images = vae.decode(video_latent)
if len(images.shape) == 5:
    images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
say(f"video decoded in {time.time() - t:.0f}s: {tuple(images.shape)}")
from PIL import Image  # noqa: E402

frames_dir = os.path.join(a.out, "frames")
os.makedirs(frames_dir, exist_ok=True)
for index, frame in enumerate(images):
    Image.fromarray((frame.clamp(0, 1) * 255.0).round().byte().cpu().numpy()).save(os.path.join(frames_dir, f"{index:04d}.png"))
say(f"{len(images)} lossless frames in {frames_dir}")
with open(os.path.join(a.out, "done.json"), "w") as f:
    json.dump({"comfyui": commit(), "torch": torch.__version__, "threads": a.threads, "seed": a.seed, "width": a.width,
               "height": a.height, "frames_asked": a.frames, "frames": len(images), "sampler": a.sampler,
               "scheduler": a.scheduler, "steps": a.steps, "shift": [a.shift_video, a.shift_audio],
               "sigmas": [float(s) for s in sigmas], "seconds_a_forward": [round(b - c, 1) for b, c in zip(marks[1:], marks[:-1])],
               "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "unet": a.unet, "te": a.te, "vae": a.vae,
               "audio_vae": a.audio_vae}, f, indent=1)
say("REF1125 ok")
