#!/usr/bin/env python3
"""Task 1188 (task 1166's ref1166.py, itself from task 1125's ref1125.py; changes: the stop condition after two
forwards, --stop-hours, and the process's peak memory in the log): Sulphur 3 (s3.safetensors) rendered by
ComfyUI's own loader and sampler on CPU, fp32, at the recipe our tree runs the file with at 50 steps.

Code that is not ours end to end: ComfyUI's loaders, its H3 text encoder, model, sigma shift, sampler and VAEs.
This script only calls the functions the card's workflow nodes call, in the workflow's order:
MiniMaxH3ReferenceToVideo (text only) or MiniMaxH3ImageToVideo (a start frame, --image), MiniMaxH3SigmaShift 12/3,
KSamplerSelect, BasicGuider, RandomNoise, SamplerCustomAdvanced's sample call, LTXVSeparateAVLatent, VAEDecode,
VAEDecodeAudio. The sigma list: with --tree-steps N it is the list our tree's scheduler makes for N steps (the
shift on linspace(1, 0, N), N - 1 forwards), handed to ComfyUI's sampler as custom sigmas, so reference and device
twin step through the same points; ComfyUI's own BasicScheduler lists at N - 1 and N steps are logged beside it.
Without --tree-steps the list is BasicScheduler's. Left out: the workflow's sparse-attention node (dense here),
its second pass and its quantized files (the fp32 route is asked for).

Recorders: the start noise, the latent before and the clean estimate after each forward, wall time a forward.
Resume: the text conditioning and each forward's output are saved as they are made; a rerun with the same --out
loads the conditioning and hands the sampler each saved forward output when the forward's input has the saved
sha256, so the sampler, its sigmas and its noise draws run unchanged and only the missing forwards are computed.
Run with `python -I` from a folder that is not the clone.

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
ap.add_argument("--stop-hours", type=float, default=0.0, help="after two computed forwards, stop (exit 3) when the projected wall time of the whole run is over this")
ap.add_argument("--prompt-key", help="--prompt-file is a JSON of cases; take this case's video_prompt")
ap.add_argument("--image", help="start frame (MiniMaxH3ImageToVideo first_frame); text only without it")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--width", type=int, default=448)
ap.add_argument("--height", type=int, default=256)
ap.add_argument("--frames", type=int, default=107)
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--sampler", default="lcm")
ap.add_argument("--scheduler", default="simple")
ap.add_argument("--shift-video", type=float, default=12.0)
ap.add_argument("--shift-audio", type=float, default=3.0)
ap.add_argument("--tree-steps", type=int, default=0, help="our tree's sigma list for this many steps, as custom sigmas")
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


def path(name):
    return os.path.join(a.out, name)


def save(name, t):
    arr = t.detach().float().cpu().numpy()
    with open(path(name + ".npy.part"), "wb") as f:
        np.save(f, arr)
    os.replace(path(name + ".npy.part"), path(name + ".npy"))
    return f"{name} {tuple(arr.shape)} sha256 {sha(t)[:16]}"


def save_json(name, obj):
    with open(path(name + ".part"), "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path(name + ".part"), path(name))


def commit():
    import subprocess

    return subprocess.run(["/usr/bin/git", "-C", a.comfy, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def load_vae(file):
    sd, metadata = comfy.utils.load_torch_file(file, return_metadata=True)
    return comfy.sd.VAE(sd=sd, metadata=metadata)


say(f"comfyui {commit()}, torch {torch.__version__}, {a.threads} threads, device {comfy.model_management.get_torch_device()}, "
    f"seed {a.seed}, {a.width}x{a.height}, {a.frames} frames, {a.sampler}/" + (f"tree list of {a.tree_steps} steps" if a.tree_steps else f"{a.scheduler} {a.steps} steps") + ", "
    f"shift {a.shift_video}/{a.shift_audio}, start frame {a.image}")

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
if a.sampler == "lcm":
    draw = comfy.k_diffusion.sampling.default_noise_sampler(packed, seed=a.seed)
    for i in range(a.steps - 1):
        parts = comfy.utils.unpack_latents(draw(None, None), packed_shapes)
        say(f"step noise {i}: " + save(f"stepnoise{i}-video", parts[0]) + "; " + save(f"stepnoise{i}-audio", parts[1]))
say(f"packed latent shape {tuple(packed.shape)}")
if a.noise_only:
    say("NOISE1188 ok")
    sys.exit(0)


def mem():
    kb = {line.split(":")[0]: int(line.split()[1]) for line in open("/proc/self/status") if line.startswith(("VmRSS", "VmHWM"))}
    return f"process memory {kb['VmRSS'] / 1048576:.1f} GB now, {kb['VmHWM'] / 1048576:.1f} GB peak"


def tree_sigmas(steps, shift):
    # models/tt_dit/pipelines/minimax_h3/scheduler.py (ltx-rt 4e1ea29b1714): set_timesteps(num_inference_steps)
    base = torch.linspace(1.0, 0.0, int(steps), dtype=torch.float32)
    return torch.unique_consecutive(shift * base / (1 + (shift - 1) * base))


FORWARDS = (a.tree_steps - 1) if a.tree_steps else a.steps

prompt = open(a.prompt_file).read()
if a.prompt_key:
    prompt = json.loads(prompt)[a.prompt_key]["video_prompt"]
prompt = prompt.strip()
say(f"prompt sha256 {hashlib.sha256(prompt.encode()).hexdigest()[:16]} ({len(prompt)} chars)")

if os.path.exists(path("cond.pt")):
    kept = torch.load(path("cond.pt"), weights_only=False)
    cond, latent = kept["cond"], kept["latent"]
    say("resume: text conditioning loaded from cond.pt, " + f"cond {tuple(cond[0][0].shape)} sha256 {sha(cond[0][0])[:16]}")
else:
    t = time.time()
    clip = comfy.sd.load_clip([a.te], clip_type=comfy.sd.CLIPType.MINIMAX)
    say(f"text encoder loaded in {time.time() - t:.0f}s")
    t = time.time()
    if a.image:
        from PIL import Image  # noqa: E402

        picture = Image.open(a.image).convert("RGB")
        first = torch.from_numpy(np.array(picture).astype(np.float32) / 255.0)[None,]
        say(f"start frame {a.image}: {picture.size[0]}x{picture.size[1]}, sha256 {hashlib.sha256(open(a.image, 'rb').read()).hexdigest()[:16]}")
        vae = load_vae(a.vae)
        cond, latent = h3.MiniMaxH3ImageToVideo.execute(clip, vae, prompt, a.width, a.height, a.frames, first_frame=first).args[:2]
        for index, kf in enumerate(cond[0][1].get("minimax_keyframes", [])):
            say(f"keyframe {index} at frame {kf.get('resolved_frame_index')}: " + save(f"keyframe{index}-latent", kf["latent"]))
        del vae
    else:
        cond, latent = h3.MiniMaxH3ReferenceToVideo.execute(clip, prompt, a.width, a.height, a.frames).args[:2]
    say(f"text encoded in {time.time() - t:.0f}s: " + save("cond", cond[0][0]))
    torch.save({"cond": cond, "latent": latent}, path("cond.pt.part"))
    os.replace(path("cond.pt.part"), path("cond.pt"))
    del clip
    gc.collect()
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()

if os.path.exists(path("latent-video.npy")) and os.path.exists(path("latent-audio.npy")):
    video_latent = torch.from_numpy(np.load(path("latent-video.npy")))
    audio_latent = torch.from_numpy(np.load(path("latent-audio.npy")))
    sigmas = torch.from_numpy(np.load(path("sigmas.npy")))
    seconds = [json.load(open(path(f"forward-{n + 1}.json")))["seconds"] for n in range(FORWARDS) if os.path.exists(path(f"forward-{n + 1}.json"))]
    say("resume: sampling already done, latents loaded")
else:
    t = time.time()
    model = comfy.sd.load_diffusion_model(a.unet)
    say(f"diffusion model loaded in {time.time() - t:.0f}s: {type(model.model).__name__} / "
        f"{type(model.model.diffusion_model).__name__}, dtype {model.model.get_dtype()}, "
        f"manual cast {model.model.manual_cast_dtype}")
    model = h3.MiniMaxH3SigmaShift.execute(model, a.shift_video, a.shift_audio).args[0]
    if a.tree_steps:
        sigmas = tree_sigmas(a.tree_steps, a.shift_video)
        for own in (a.tree_steps - 1, a.tree_steps):
            theirs = cs.BasicScheduler.execute(model, a.scheduler, own, 1.0).args[0]
            say(f"comfyui {a.scheduler} at {own} steps (not used): " + json.dumps([round(float(s), 6) for s in theirs]))
            np.save(path(f"sigmas-comfy-{a.scheduler}-{own}.npy"), theirs.numpy())
    else:
        sigmas = cs.BasicScheduler.execute(model, a.scheduler, a.steps, 1.0).args[0]
    assert len(sigmas) == FORWARDS + 1 and float(sigmas[-1]) == 0.0, (len(sigmas), FORWARDS)
    say("sigmas " + json.dumps([round(float(s), 6) for s in sigmas]))
    np.save(path("sigmas.npy"), sigmas.numpy())

    calls = [0]
    computed = []

    def forward_or_replay(apply_model, args):
        # One call a forward (no guidance). A saved output is handed back only for the very input it was made from.
        n = calls[0]
        calls[0] += 1
        x = args["input"]
        key = sha(x)
        if os.path.exists(path(f"fwd-{n}.npy")) and os.path.exists(path(f"fwd-{n}.json")):
            kept = json.load(open(path(f"fwd-{n}.json")))
            if kept["input_sha256"] == key:
                say(f"resume: forward {n + 1} taken from fwd-{n}.npy (input sha256 {key[:16]} matches)")
                return torch.from_numpy(np.load(path(f"fwd-{n}.npy"))).to(x.dtype)
            say(f"resume: fwd-{n}.npy was made from another input ({kept['input_sha256'][:16]}, now {key[:16]}): computed again")
        t0 = time.time()
        out = apply_model(x, args["timestep"], **args["c"])
        took = time.time() - t0
        line = save(f"fwd-{n}", out)
        save_json(f"fwd-{n}.json", {"forward": n + 1, "input_sha256": key, "output_sha256": sha(out),
                                    "timestep": [float(v) for v in args["timestep"].flatten()], "seconds": round(took, 1),
                                    "utc": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
        say(f"forward {n + 1} computed in {took:.0f}s: {line}; " + mem())
        computed.append(took)
        if a.stop_hours and len(computed) == 2 and n == 1:
            # Task 1188's stop condition: the whole run projected from the first two forwards (the time so far,
            # the forwards left at their mean, 600 s for the decodes and saves).
            projected = (time.time() - T0) + (FORWARDS - 2) * sum(computed) / 2 + 600
            save_json("sizing.json", {"forwards": FORWARDS, "seconds_first_two": [round(v, 1) for v in computed],
                                      "seconds_so_far": round(time.time() - T0), "projected_seconds": round(projected),
                                      "projected_hours": round(projected / 3600, 2), "stop_hours": a.stop_hours,
                                      "stopped": projected > a.stop_hours * 3600, "memory": mem()})
            say(f"sizing after two forwards: projected {projected / 3600:.2f} h for the whole run (limit {a.stop_hours} h)")
            if projected > a.stop_hours * 3600:
                say("REF1188 stop: projected wall time over the limit, run stopped; sizing in sizing.json")
                os._exit(3)
        return out

    model.set_model_unet_function_wrapper(forward_or_replay)
    sampler = cs.KSamplerSelect.execute(a.sampler).args[0]
    guider = cs.BasicGuider.execute(model, cond).args[0]

    def recorder(step, x0, x, total_steps):
        # Called after forward `step`: x is the latent that went in, x0 the clean estimate, both packed and
        # in the sampler's space (audio carried at the video schedule's scale).
        # With a (video, audio) latent ComfyUI hands both as a nested pair: kept as x-in-<n>-video/-audio and x0-<n>-video/-audio.
        def parts(name, t):
            if getattr(t, "is_nested", False):
                return "; ".join(save(f"{name}-{stream}", part) for stream, part in zip(("video", "audio"), t.unbind()))
            return save(name, t)

        free = [int(line.split()[1]) // 1048576 for line in open("/proc/meminfo") if line.startswith("MemAvailable")][0]
        say(f"forward {step + 1}/{total_steps} recorded: " + parts(f"x-in-{step}", x) + "; " + parts(f"x0-{step}", x0) + f"; MemAvailable {free} GB; " + mem())
        if not os.path.exists(path(f"forward-{step + 1}.json")):
            kept = json.load(open(path(f"fwd-{step}.json")))
            save_json(f"forward-{step + 1}.json", {"forward": step + 1, "of": total_steps, "seconds": kept["seconds"], "utc": kept["utc"]})

    latent_image = comfy.sample.fix_empty_latent_channels(guider.model_patcher, latent["samples"], None, None)
    say("sampling starts")
    t = time.time()
    samples = guider.sample(noise.generate_noise(latent), latent_image, sampler, sigmas, denoise_mask=None,
                            callback=recorder, disable_pbar=True, seed=noise.seed)
    samples = samples.to(comfy.model_management.intermediate_device())
    video_latent, audio_latent = samples.unbind()
    say(f"sampling done in {time.time() - t:.0f}s: " + save("latent-video", video_latent) + "; " + save("latent-audio", audio_latent))
    seconds = [json.load(open(path(f"forward-{n + 1}.json")))["seconds"] for n in range(FORWARDS)]
    del model, guider
    gc.collect()
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()

t = time.time()
audio_vae = load_vae(a.audio_vae)
audio = vae_decode_audio(audio_vae, {"samples": audio_latent})
wave_t = audio["waveform"][0].detach().float().cpu()
np.save(path("audio.npy"), wave_t.numpy())
import wave  # noqa: E402

with wave.open(path("audio.wav"), "wb") as w:
    w.setnchannels(wave_t.shape[0])
    w.setsampwidth(2)
    w.setframerate(int(audio["sample_rate"]))
    w.writeframes((wave_t.clamp(-1, 1).T.contiguous().numpy() * 32767.0).astype("<i2").tobytes())
say(f"audio decoded in {time.time() - t:.0f}s: {tuple(wave_t.shape)} at {audio['sample_rate']} Hz")
del audio_vae
gc.collect()

t = time.time()
vae = load_vae(a.vae)
images = vae.decode(video_latent)
if len(images.shape) == 5:
    images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
say(f"video decoded in {time.time() - t:.0f}s: {tuple(images.shape)}")
from PIL import Image  # noqa: E402

frames_dir = path("frames")
os.makedirs(frames_dir, exist_ok=True)
for index, frame in enumerate(images):
    Image.fromarray((frame.clamp(0, 1) * 255.0).round().byte().cpu().numpy()).save(os.path.join(frames_dir, f"{index:04d}.png"))
say(f"{len(images)} lossless frames in {frames_dir}")
save_json("done.json", {"comfyui": commit(), "torch": torch.__version__, "threads": a.threads, "seed": a.seed, "width": a.width,
                        "height": a.height, "frames_asked": a.frames, "frames": len(images), "sampler": a.sampler,
                        "scheduler": f"tree list of {a.tree_steps} steps" if a.tree_steps else a.scheduler, "steps": a.tree_steps or a.steps, "forwards": FORWARDS, "shift": [a.shift_video, a.shift_audio],
                        "sigmas": [float(s) for s in sigmas], "seconds_a_forward": seconds,
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "image": a.image, "unet": a.unet, "memory": mem(),
                        "te": a.te, "vae": a.vae, "audio_vae": a.audio_vae})
say("REF1188 ok")
