#!/usr/bin/env python3
"""rope1170.py (task #1170): ComfyUI's own model on ComfyUI's own saved inputs, with our RoPE frequencies.

The text scene (case c4, seed 42, 448x256, 107 frames, LCM/simple 8 forwards, shift 12/3) of the ErosMax low-step
file, ComfyUI at commit 89f6f3d5e3c6, CPU fp32, as tt-project/t1125/ref1125.py ran it. This driver runs the same
sampler flow, and at each of the first forwards:
  - checks that the input the sampler hands over is the very input of the saved reference (fwd-<n>.json sha256);
  - runs the model with rope.inv_freq replaced by the frequencies our pipeline computes
    (1 / 10000 ** (arange(0, 32, 2) / 32) in fp32; the file's values differ from them by at most 0.37%);
  - compares the clean estimate with ComfyUI's saved x0-<n> (video and audio apart) and the raw model output
    (each stream's own velocity, taken at the model's _forward) with the one the saved pair x-in/x0 implies;
  - hands the SAVED output back to the sampler, so the next input is again ComfyUI's own.
Before forward 1 it runs one control forward with the file's own frequencies: it times a forward (the stop line
of the task: forwards 1-4 over 3 h in total) and shows what this driver gives when nothing is changed.

Untrusted inputs (ComfyUI's code, the saved arrays): run with `python -I -B` from another folder, every path an
argument, .npy with allow_pickle off, safetensors only. cond.pt (a pickle) is NOT read: the text is encoded
again and checked against cond.npy. No device, no decode, no forwards after --forwards.

Exit: 0 done; 3 the control forward says forwards 1-4 take longer than --max-hours (estimate.json);
75 under --min-free-gb of memory available at the start (nothing loaded); 2 a check failed.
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
ap.add_argument("--ref", required=True, help="the saved reference run (ref1125.py's --out): read only")
ap.add_argument("--out", required=True)
ap.add_argument("--unet", required=True)
ap.add_argument("--te", required=True)
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--commit", default="89f6f3d5e3c6")
ap.add_argument("--forwards", type=int, default=4)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--min-free-gb", type=float, default=140.0)
ap.add_argument("--max-hours", type=float, default=3.0)
ap.add_argument("--no-control", action="store_true")
ap.add_argument("--fake", action="store_true", help="no model: a stand-in forward (the saved output plus noise) drives the same compare code; seconds, a code check only")
a = ap.parse_args()
assert a.threads <= 4, "fasth3-cpu: at most 4 threads"


def mem_available_gb():
    return [int(line.split()[1]) / 1048576 for line in open("/proc/meminfo") if line.startswith("MemAvailable")][0]


os.makedirs(a.out, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(a.out, "run.log"), "a")


def say(text):
    line = f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC +{time.time() - T0:7.0f}s] {text}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def out(name):
    return os.path.join(a.out, name)


def ref(name):
    return os.path.join(a.ref, name)


def append(name, text):
    with open(out(name), "a") as f:
        f.write(text + "\n")
        f.flush()
        os.fsync(f.fileno())


def save_json(name, obj):
    with open(out(name + ".part"), "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(out(name + ".part"), out(name))


DONE = {}
if os.path.exists(out("rows.jsonl")):
    for line in open(out("rows.jsonl")):
        if line.strip():
            row = json.loads(line)
            DONE[(row["arm"], row["forward"])] = row

free = mem_available_gb()
if not a.fake and free < a.min_free_gb:
    say(f"MemAvailable {free:.0f} GB is under {a.min_free_gb:.0f} GB: nothing loaded, exit 75")
    sys.exit(75)

sys.argv = [sys.argv[0], "--cpu", "--fp32-unet", "--fp32-vae", "--fp32-text-enc", "--disable-dynamic-vram"]
sys.path.insert(0, a.comfy)

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(a.threads)

import comfy.model_management  # noqa: E402
import comfy.nested_tensor  # noqa: E402,F401
import comfy.sample  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_custom_sampler as cs  # noqa: E402
import comfy_extras.nodes_minimax_h3 as h3  # noqa: E402
from comfy.ldm.minimax.model import time_shift_sigma  # noqa: E402

SEED, WIDTH, HEIGHT, FRAMES, STEPS, SHIFT_V, SHIFT_A = 42, 448, 256, 107, 8, 12.0, 3.0


def sha(t):
    return hashlib.sha256(t.detach().contiguous().float().numpy().tobytes()).hexdigest()


def load(name):
    return torch.from_numpy(np.load(ref(name + ".npy"), allow_pickle=False))


def save(name, t):
    arr = t.detach().float().cpu().numpy()
    with open(out(name + ".npy.part"), "wb") as f:
        np.save(f, arr)
    os.replace(out(name + ".npy.part"), out(name + ".npy"))


def pair(ours, theirs):
    # The measure of tt-project/t1125/cmp1125.py: PCC over all values, relative error, least-squares scale.
    o, r = ours.detach().double().flatten(), theirs.detach().double().flatten()
    return {"pcc": float(torch.corrcoef(torch.stack([o, r]))[0, 1]), "rel_err": float((o - r).norm() / r.norm()),
            "scale": float((o @ r) / (r @ r)), "max_abs": float((o - r).abs().max())}


def stop(text, code=2):
    say("STOP: " + text)
    sys.exit(code)


import subprocess  # noqa: E402

head = subprocess.run(["/usr/bin/git", "-C", a.comfy, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
kept_run = json.load(open(ref("done.json")))
say(f"comfyui {head}, torch {torch.__version__}, {torch.get_num_threads()} threads, device "
    f"{comfy.model_management.get_torch_device()}, MemAvailable {free:.0f} GB, forwards 1-{a.forwards}, rows kept from an earlier start: {len(DONE)}")
if not head.startswith(a.commit) or kept_run["comfyui"] != head:
    stop(f"ComfyUI is at {head}, the task names {a.commit} and the reference ran {kept_run['comfyui']}")
if (kept_run["unet"], kept_run["te"]) != (a.unet, a.te) or kept_run["torch"] != torch.__version__ or kept_run["threads"] != a.threads:  # noqa: E501
    stop(f"the reference ran {kept_run['unet']}, {kept_run['te']}, torch {kept_run['torch']}, {kept_run['threads']} threads")

latent = h3.EmptyMiniMaxH3LatentAV.execute(WIDTH, HEIGHT, FRAMES).args[0]
noise = cs.RandomNoise.execute(SEED).args[0]
start = noise.generate_noise(latent)
packed, packed_shapes = comfy.utils.pack_latents(list(start.unbind()))
for stream, part in zip(("video", "audio"), start.unbind()):
    if not torch.equal(part.float(), load(f"noise-{stream}")):
        stop(f"start noise {stream} is not the reference's")
say(f"start noise equals the reference's; packed latent {tuple(packed.shape)}, parts {[tuple(s) for s in packed_shapes]}")


def unpack(t):
    return comfy.utils.unpack_latents(t, packed_shapes)


prompt = open(a.prompt_file).read().strip()
if hashlib.sha256(prompt.encode()).hexdigest() != kept_run["prompt_sha256"]:
    stop("the prompt is not the reference's")
if a.fake:
    import types

    cond_equal = None
    sigmas = load("sigmas").float()
    OURS_INV = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32))
    FILE_INV = (OURS_INV * 1.003).float()

    class FakeModel:
        # Stands in for the diffusion model: reads the frequencies as rope_freqs does and gives its two outputs at _forward.
        rope = types.SimpleNamespace(inv_freq=FILE_INV.clone())

        def rope_freqs(self, position_ids, device):
            return None

        def _forward(self, video, audio):
            return [video, audio]

    dm = FakeModel()
    FAKE = {"n": 0}

    def fake_apply_model(x, timestep, **c):
        dm.rope_freqs(None, None)
        kept_out = load(f"fwd-{FAKE['n']}")
        if not torch.equal(dm.rope.inv_freq, FILE_INV):
            kept_out = kept_out + 0.05 * torch.randn(kept_out.shape, generator=torch.Generator().manual_seed(FAKE["n"]))
        video, audio, _ = implied_raw(x, kept_out, float(timestep.flatten()[0]), float(c["minimax_payload"]["audio_scale"]))
        dm._forward(video.float(), audio.float())
        return kept_out
else:
    t = time.time()
    clip = comfy.sd.load_clip([a.te], clip_type=comfy.sd.CLIPType.MINIMAX)
    say(f"text encoder loaded in {time.time() - t:.0f}s")
    t = time.time()
    cond, latent = h3.MiniMaxH3ReferenceToVideo.execute(clip, prompt, WIDTH, HEIGHT, FRAMES).args[:2]
    kept_cond = load("cond")
    cond_equal = torch.equal(cond[0][0].float(), kept_cond)
    cond_cmp = pair(cond[0][0], kept_cond)
    say(f"text encoded in {time.time() - t:.0f}s: cond {tuple(cond[0][0].shape)} sha256 {sha(cond[0][0])[:16]}, "
        f"bit-equal to the reference's cond.npy: {cond_equal} (PCC {cond_cmp['pcc']:.8f}, largest difference {cond_cmp['max_abs']:.3g})")
    if not cond_equal and cond_cmp["rel_err"] > 1e-4:
        stop("the text conditioning is not the reference's")
    del clip
    gc.collect()
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()

    t = time.time()
    model = comfy.sd.load_diffusion_model(a.unet)
    say(f"diffusion model loaded in {time.time() - t:.0f}s: {type(model.model).__name__} / "
        f"{type(model.model.diffusion_model).__name__}, dtype {model.model.get_dtype()}, MemAvailable {mem_available_gb():.0f} GB")
    model = h3.MiniMaxH3SigmaShift.execute(model, SHIFT_V, SHIFT_A).args[0]
    sigmas = cs.BasicScheduler.execute(model, "simple", STEPS, 1.0).args[0]
    if not torch.equal(sigmas.float(), load("sigmas").float()):
        stop("the sigmas are not the reference's")
    say("sigmas equal the reference's: " + json.dumps([round(float(s), 6) for s in sigmas]))

    dm = model.model.diffusion_model
    FILE_INV = dm.rope.inv_freq.detach().clone()
    n_freq = FILE_INV.numel()
    # Our pipeline's frequencies: models/tt_dit/pipelines/minimax_h3/packing.py (rope_theta 10000, 16 values), the
    # formula tt-project/t1125/loadercmp1125.py compared with the file's.
    OURS_INV = (1.0 / (10000.0 ** (torch.arange(0, 2 * n_freq, 2, dtype=torch.float32) / (2 * n_freq)))).to(FILE_INV.dtype)
    rel = ((OURS_INV.double() - FILE_INV.double()).abs() / FILE_INV.double().abs())
    say(f"rope.inv_freq: {n_freq} values {FILE_INV.dtype}; ours against the file's: largest relative difference "
        f"{float(rel.max()) * 100:.3f}% (bit-equal: {torch.equal(OURS_INV, FILE_INV)})")
    save("inv-freq-file", FILE_INV)
    save("inv-freq-ours", OURS_INV)
    if torch.equal(OURS_INV, FILE_INV) or n_freq != 16:
        stop("the file's frequencies are already ours, or not 16 values: nothing to test")

SEEN = {"raw": None, "inv": []}
inner_forward = dm._forward
inner_rope = dm.rope_freqs


def recording_forward(*args, **kwargs):
    # Record only: each stream's own velocity as the network gives it (before forward() turns the audio into the carried variable's).
    result = inner_forward(*args, **kwargs)
    SEEN["raw"] = [part.detach().float().clone() for part in result]
    return result


def recording_rope(position_ids, device):
    SEEN["inv"].append(dm.rope.inv_freq.detach().float().cpu().clone())
    return inner_rope(position_ids, device)


dm._forward = recording_forward
dm.rope_freqs = recording_rope


def implied_raw(x_packed, x0_packed, sigma_v, scale):
    # The model output a pair (input, clean estimate) implies: clean = input - sigma_v * output, and for the audio
    # the inverse of forward()'s last step (comfy/ldm/minimax/model.py), back to the stream's own velocity.
    xv, xa = [p.double() for p in unpack(x_packed)]
    dv, da = [p.double() for p in unpack(x0_packed)]
    out_v = (xv - dv) / sigma_v
    out_c = (xa - da) / sigma_v
    if scale == 1.0:
        return out_v, out_c, out_c
    sigma_a = float(time_shift_sigma(torch.tensor(sigma_v, dtype=torch.float64), SHIFT_V, SHIFT_A))
    carry = sigma_a / sigma_v
    return out_v, (out_c - (1.0 - scale) * (xa * carry)) / (1.0 + (scale - 1.0) * sigma_a), out_c


class Finished(Exception):
    pass


class TooSlow(Exception):
    pass


def run(arm, inv, n, apply_model, args, key, kept_out, scale):
    x = args["input"]
    sigma_v = float(args["timestep"].flatten()[0])
    sigma_a = float(time_shift_sigma(torch.tensor(sigma_v, dtype=torch.float64), SHIFT_V, SHIFT_A))
    if (arm, n + 1) in DONE and DONE[(arm, n + 1)]["input_sha256"] == key:
        say(f"{arm} forward {n + 1}: row kept from an earlier start, not computed again")
        return DONE[(arm, n + 1)]
    dm.rope.inv_freq = inv.clone()
    SEEN["raw"], SEEN["inv"] = None, []
    free_before = mem_available_gb()
    t0 = time.time()
    result = apply_model(x, args["timestep"], **args["c"])
    took = time.time() - t0
    used = SEEN["inv"]
    if not used or SEEN["raw"] is None:
        stop(f"{arm} forward {n + 1}: the model did not pass the recorded _forward / rope_freqs ({len(used)} reads)")
    used_is = "ours" if all(torch.equal(u, OURS_INV.float()) for u in used) else "file" if all(torch.equal(u, FILE_INV.float()) for u in used) else "mixed"
    if used_is != arm.split("-")[0].replace("control", "file"):
        stop(f"{arm} forward {n + 1}: the forward read the {used_is} frequencies")
    result = result.detach().float()
    video, audio = unpack(result)
    kept_video, kept_audio = load(f"x0-{n}-video"), load(f"x0-{n}-audio")
    raw_video, raw_audio = SEEN["raw"]
    ref_raw_video, ref_raw_audio, ref_carried_audio = implied_raw(x, kept_out, sigma_v, scale)
    own_raw_video, own_raw_audio, own_carried_audio = implied_raw(x, result, sigma_v, scale)
    row = {
        "arm": arm, "forward": n + 1, "sigma_video": sigma_v, "sigma_audio": sigma_a, "audio_scale": scale,
        "seconds": round(took, 1), "mem_available_gb_before": round(free_before), "mem_available_gb_after": round(mem_available_gb()),
        "input_sha256": key, "output_sha256": sha(result), "output_bit_equal_to_saved": sha(result) == sha(kept_out),
        "inv_freq_read": used_is, "inv_freq_reads": len(used),
        # the clean estimate against ComfyUI's saved x0-<n>
        "clean_video": pair(video, kept_video), "clean_audio": pair(audio, kept_audio),
        # the raw model output (each stream's own velocity, recorded at _forward) against the one the saved pair implies
        "raw_video": pair(raw_video, ref_raw_video), "raw_audio": pair(raw_audio, ref_raw_audio),
        # the audio output as forward() returns it (the carried variable's velocity), both sides implied the same way
        "raw_audio_carried": pair(own_carried_audio, ref_carried_audio),
        # the same raw output with both sides implied from their clean estimates (no recorded value in it)
        "raw_video_implied": pair(own_raw_video, ref_raw_video), "raw_audio_implied": pair(own_raw_audio, ref_raw_audio),
        # check of the formula: the recorded raw output against the one this very forward's own clean estimate implies
        "formula_check_video": pair(raw_video, own_raw_video), "formula_check_audio": pair(raw_audio, own_raw_audio),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save(f"{arm}-fwd-{n}", result)
    save(f"{arm}-raw-{n}-video", raw_video)
    save(f"{arm}-raw-{n}-audio", raw_audio)
    append("rows.jsonl", json.dumps(row))
    DONE[(arm, n + 1)] = row
    say(f"{arm} forward {n + 1} computed in {took:.0f}s (sigma {sigma_v:.6f} / audio {sigma_a:.6f}, {len(used)} reads of the {used_is} frequencies): "
        f"clean estimate PCC video {row['clean_video']['pcc']:.5f} audio {row['clean_audio']['pcc']:.5f}; "
        f"raw output PCC video {row['raw_video']['pcc']:.5f} audio {row['raw_audio']['pcc']:.5f}; "
        f"bit-equal to the saved output: {row['output_bit_equal_to_saved']}; formula check rel err video "
        f"{row['formula_check_video']['rel_err']:.2e} audio {row['formula_check_audio']['rel_err']:.2e}; MemAvailable {row['mem_available_gb_after']} GB")
    return row


calls = [0]


def forward_ours_then_replay(apply_model, args):
    n = calls[0]
    calls[0] += 1
    if n >= a.forwards:
        raise Finished()
    x = args["input"]
    key = sha(x)
    kept = json.load(open(ref(f"fwd-{n}.json")))
    if kept["input_sha256"] != key:
        stop(f"forward {n + 1}: the sampler's input ({key[:16]}) is not the reference's ({kept['input_sha256'][:16]})")
    kept_out = load(f"fwd-{n}")
    if sha(kept_out) != kept["output_sha256"]:
        stop(f"forward {n + 1}: fwd-{n}.npy is not the output its record names")
    payload = args["c"].get("minimax_payload") or {}
    scale = float(payload.get("audio_scale", 1.0))
    if n == 0:
        say(f"forward 1: conditioning keys {sorted(args['c'].keys())}, payload keys {sorted(payload.keys())}, audio_scale {scale}")
    say(f"forward {n + 1}: the input is the reference's own (sha256 {key[:16]})")
    if n == 0 and not a.no_control:
        row = run("control", FILE_INV, n, apply_model, args, key, kept_out, scale)
        estimate = {"seconds_control_forward": row["seconds"], "forwards": a.forwards,
                    "seconds_estimated": round(row["seconds"] * a.forwards), "stop_line_seconds": round(a.max_hours * 3600)}
        save_json("estimate.json", estimate)
        say("estimate from the control forward: " + json.dumps(estimate))
        append("notes.txt", f"control forward (the file's own RoPE frequencies) took {row['seconds']:.0f} s; against ComfyUI's saved forward 1: "
                            f"bit-equal {row['output_bit_equal_to_saved']}, clean estimate PCC video {row['clean_video']['pcc']:.6f} audio "
                            f"{row['clean_audio']['pcc']:.6f}; forwards 1-{a.forwards} estimated at {estimate['seconds_estimated'] / 60:.0f} min")
        if estimate["seconds_estimated"] > estimate["stop_line_seconds"]:
            raise TooSlow()
    row = run("ours", OURS_INV, n, apply_model, args, key, kept_out, scale)
    append("notes.txt", f"forward {n + 1} of {a.forwards}, ComfyUI under our RoPE frequencies against ComfyUI's own saved output: clean estimate PCC video "
                        f"{row['clean_video']['pcc']:.5f} audio {row['clean_audio']['pcc']:.5f}; raw output PCC video {row['raw_video']['pcc']:.5f} "
                        f"audio {row['raw_audio']['pcc']:.5f}; {row['seconds']:.0f} s")
    dm.rope.inv_freq = FILE_INV.clone()
    return kept_out.to(x.dtype)


if not a.fake:
    model.set_model_unet_function_wrapper(forward_ours_then_replay)
    sampler = cs.KSamplerSelect.execute("lcm").args[0]
    guider = cs.BasicGuider.execute(model, cond).args[0]
    latent_image = comfy.sample.fix_empty_latent_channels(guider.model_patcher, latent["samples"], None, None)
say("sampling starts")
code = 0
try:
    if a.fake:
        for step in range(STEPS):
            FAKE["n"] = step
            x_in = torch.cat([load(f"x-in-{step}-video").flatten(), load(f"x-in-{step}-audio").flatten()]).reshape(1, 1, -1)
            forward_ours_then_replay(fake_apply_model, {"input": x_in, "timestep": sigmas[step:step + 1], "c": {"minimax_payload": {"audio_scale": 4.0}}})
    else:
        guider.sample(noise.generate_noise(latent), latent_image, sampler, sigmas, denoise_mask=None, callback=None,
                      disable_pbar=True, seed=noise.seed)
    stop("the sampler ended without reaching the stop after the last forward")
except Finished:
    say(f"forwards 1-{a.forwards} done; the sampler stopped before forward {a.forwards + 1}")
except TooSlow:
    say(f"STOP: the control forward says forwards 1-{a.forwards} take longer than {a.max_hours} h: nothing more started")
    code = 3
save_json("done.json", {"comfyui": head, "torch": torch.__version__, "threads": a.threads, "exit": code,
                        "cond_bit_equal": cond_equal, "fake": a.fake, "rows": [DONE[k] for k in sorted(DONE)],
                        "seconds_total": round(time.time() - T0)})
say("ROPE1170 " + ("ok" if code == 0 else f"stopped ({code})"))
sys.exit(code)
