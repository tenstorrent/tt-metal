#!/usr/bin/env python3
"""blocks1182.py (task #1182): ComfyUI's forward 1 with the DEVICE's text rows put in at the entry of block 1.

A copy of tt-project/t1176/blocks1176.py (the text scene c4, seed 42, 448x256, 107 frames, LCM/simple 8 forwards,
shift 12/3, the ErosMax low-step file, ComfyUI at commit 89f6f3d5e3c6, CPU fp32, the file's own RoPE frequencies)
with one change: the rows ComfyUI hands to block 1 keep its own audio and video rows, and its 270 text rows are
replaced by the device's (rows [0,270) of --device-in, task #1176's in.all.pt of blx04 job 289, bfloat16 read as
fp32). The same sampler flow runs up to forward 1 and:
  - checks that the input the sampler hands over is the very input of the saved reference (fwd-0.json sha256);
  - checks that ComfyUI's rows entering block 1 are bit-equal to task #1176's kept in.npy and that the packed row
    order is that of its layout.json (text 0-270, audio 270-626, video 626-4210), then swaps the text rows;
  - saves the rows that enter block 1 after the swap (in.npy), the rows after each of the 50 blocks (b00.npy ..
    b49.npy, fp32, [rows, 5376]), the layout (layout.json) and the forward's output (fwd-0-devtext.npy);
  - records PCC and relative error of the output's audio and video clean estimates against ComfyUI's saved x0-0:
    what the device's text rows alone cost in fp32 (the output is NOT expected to be bit-equal any more);
  - stops the sampler before forward 2.
The block hooks only read: they copy what a block returns and change nothing.

Untrusted inputs (ComfyUI's code, the saved arrays): run with `python -I -B` from another folder, every path an
argument, .npy with allow_pickle off, safetensors only, torch.load with weights_only. cond.pt (a pickle) is NOT
read: the text is encoded again and checked against cond.npy. No device, no decode, no forward after the first.

Exit: 0 done (the swap checked, 50 blocks saved); 3 a forward is expected to take longer than --max-hours (nothing
loaded); 75 under --min-free-gb of memory available at the start (nothing loaded); 2 a check failed.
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
ap.add_argument("--device-in", required=True, help="the device's rows entering block 1 (task #1176's in.all.pt): rows [0,270) are its text rows")
ap.add_argument("--kept-in", required=True, help="task #1176's ComfyUI folder: in.npy (its rows entering block 1) and layout.json")
ap.add_argument("--commit", default="89f6f3d5e3c6")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--min-free-gb", type=float, default=140.0)
ap.add_argument("--max-hours", type=float, default=3.0)
ap.add_argument("--expect-seconds", type=float, default=1941.0,
                help="what the run is expected to take: task #1176's same run with the block saves took 1941 s")
ap.add_argument("--fake", action="store_true", help="no model: three stand-in blocks drive the same hooks and saves; seconds, a code check only")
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


free = mem_available_gb()
if not a.fake and free < a.min_free_gb:
    say(f"MemAvailable {free:.0f} GB is under {a.min_free_gb:.0f} GB: nothing loaded, exit 75")
    sys.exit(75)
if not a.fake and a.expect_seconds > a.max_hours * 3600:
    say(f"the run is expected to take {a.expect_seconds:.0f} s, over {a.max_hours} h: nothing loaded, exit 3")
    sys.exit(3)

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
    f"{comfy.model_management.get_torch_device()}, MemAvailable {free:.0f} GB, forward 1 only")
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

    class FakeBlock(torch.nn.Module):
        def forward(self, h, t_emb, mod_segments, rope_freqs, transformer_options={}):
            return h * 1.5 + 1.0

    class FakeModel(torch.nn.Module):
        # Stands in for the diffusion model: three blocks called the way _run_blocks calls them, a layout of three spans.
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([FakeBlock() for _ in range(3)])
            self.rope = types.SimpleNamespace(inv_freq=torch.ones(16))

        def rope_freqs(self, position_ids, device):
            return None

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            self.rope_freqs(None, None)
            for block in self.blocks:
                h = block(h, t_emb, mod_segments, None, transformer_options=transformer_options)
            return h

    dm = FakeModel()

    def fake_apply_model(x, timestep, **c):
        layout = types.SimpleNamespace(seq_len=12, segments=[(0, 3, "text"), (3, 5, "audio"), (5, 12, "video")])
        dm._run_blocks(torch.arange(12 * 8, dtype=torch.float32).reshape(12, 8), None, [], layout, {})
        return load("fwd-0")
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

FILE_INV = dm.rope.inv_freq.detach().float().cpu().clone()
N_BLOCKS = len(dm.blocks)
say(f"{N_BLOCKS} blocks; rope.inv_freq {FILE_INV.numel()} values, left as the file has them")

# What the hooks saw in the hooked forward. They copy and save; nothing is handed back changed.
SEEN = {"on": False, "inv": [], "layout": None, "blocks": {}, "stack_calls": 0}
inner_run_blocks = dm._run_blocks
inner_rope = dm.rope_freqs


def spans(layout, t):
    # Per span of the packed order (text, audio, video): rows and the norm of the saved rows, for the record.
    return {kind: {"rows": [int(lo), int(hi)], "norm": float(t[lo:hi].double().norm())} for lo, hi, kind in layout.segments}


def swap_text_rows(h, layout):
    # ComfyUI's own rows must be task #1176's kept ones and in its packed order; then its text rows give way to the
    # device's. Returns a new tensor: ComfyUI's audio and video rows untouched, the device's text rows as fp32.
    kept_layout = json.load(open(os.path.join(a.kept_in, "layout.json")))
    segments = [[int(lo), int(hi), kind] for lo, hi, kind in layout.segments]
    if not a.fake and (segments != kept_layout["segments"] or int(layout.seq_len) != kept_layout["seq_len"] or h.shape[1] != kept_layout["hidden"]):
        stop(f"the packed order {segments} x {tuple(h.shape)} is not task #1176's {kept_layout['segments']}")
    lo, hi, kind = segments[0]
    if (lo, kind) != (0, "text"):
        stop(f"the first span is {segments[0]}, not the text rows")
    own = h.detach().float()
    if a.fake:
        dev_text = own[lo:hi] * 1.01 + 0.5  # a stand-in for the device's rows
        own_equal = None
    else:
        kept_in = torch.from_numpy(np.load(os.path.join(a.kept_in, "in.npy"), allow_pickle=False))
        own_equal = bool(torch.equal(own, kept_in))
        if not own_equal:
            stop(f"ComfyUI's rows entering block 1 are not task #1176's kept in.npy (sha256 {sha(own)[:16]} against {kept_layout['in_sha256'][:16]})")
        dev_all = torch.load(a.device_in, map_location="cpu", weights_only=True)
        if dev_all.dim() != 2 or dev_all.shape[1] != h.shape[1] or dev_all.shape[0] < layout.seq_len:
            stop(f"the device's rows are {tuple(dev_all.shape)}: not [rows >= {layout.seq_len}, {h.shape[1]}]")
        SWAP["device_rows"] = [list(dev_all.shape), str(dev_all.dtype)]
        dev = dev_all[:layout.seq_len].to(torch.float32)
        # the device's rows are in the same order when each span agrees with ComfyUI's as task #1176 measured
        SWAP["entry_device_vs_comfy"] = {k: pair(dev[s:e], own[s:e]) for s, e, k in segments}
        dev_text = dev[lo:hi]
    d0, c0 = dev_text.double(), own[lo:hi].double()
    d0, c0 = d0 - d0.mean(dim=1, keepdim=True), c0 - c0.mean(dim=1, keepdim=True)
    row_pcc = (d0 * c0).sum(dim=1) / ((d0 * d0).sum(dim=1) * (c0 * c0).sum(dim=1)).sqrt()
    SWAP.update({"rows": [lo, hi], "own_rows_equal_kept_in": own_equal, "text_device_vs_comfy": pair(dev_text, own[lo:hi]),
                 "text_row_pcc_median": float(row_pcc.median()), "text_row_pcc_lowest": float(row_pcc.min()),
                 "text_rows_under_0.9999": int((row_pcc < 0.9999).sum()), "device_text_sha256": sha(dev_text)})
    say(f"text rows {lo}-{hi}: the device's against ComfyUI's PCC {SWAP['text_device_vs_comfy']['pcc']:.7f}, rel err "
        f"{SWAP['text_device_vs_comfy']['rel_err']:.4f}, row PCC median {SWAP['text_row_pcc_median']:.6f}, lowest "
        f"{SWAP['text_row_pcc_lowest']:.4f}, {SWAP['text_rows_under_0.9999']} rows under 0.9999 (task #1176: 0.9992880, 0.0377, lowest 0.9667, 266 rows)")
    if not a.fake:
        e = SWAP["entry_device_vs_comfy"]
        if abs(e["text"]["pcc"] - 0.9992880) > 2e-6 or abs(e["audio"]["pcc"] - 0.9999928) > 2e-6 or abs(e["video"]["pcc"] - 0.9999929) > 2e-6:
            stop(f"the device's entry rows do not repeat task #1176's gate numbers: {json.dumps(e)}")
        if SWAP["text_row_pcc_lowest"] < 0.95:
            stop("a device text row is under PCC 0.95 against ComfyUI's same row: the row order is in doubt")
    swapped = own.clone()
    swapped[lo:hi] = dev_text
    if not torch.equal(swapped[hi:], own[hi:]) or not torch.equal(swapped[lo:hi], dev_text):
        stop("the swap did not leave the audio and video rows as they were")
    SWAP["audio_video_rows_unchanged"] = True
    say(f"text rows swapped: block 1 gets the device's {hi - lo} text rows (fp32 of bfloat16) and ComfyUI's own audio and video rows")
    return swapped.to(h.dtype)


SWAP = {}


def recording_run_blocks(h, t_emb, mod_segments, layout, transformer_options):
    if SEEN["on"]:
        SEEN["stack_calls"] += 1
        if h.dim() != 2 or h.shape[0] != layout.seq_len:
            stop(f"the rows entering block 1 are {tuple(h.shape)}, the layout has {layout.seq_len} rows")
        SEEN["layout"] = layout
        h = swap_text_rows(h, layout)
        save("in", h)
        save_json("layout.json", {"seq_len": int(layout.seq_len), "hidden": int(h.shape[1]), "dtype": str(h.dtype),
                                  "segments": [[int(lo), int(hi), kind] for lo, hi, kind in layout.segments],
                                  "in_sha256": sha(h), "in": spans(layout, h)})
        say(f"rows entering block 1 saved: {tuple(h.shape)} {h.dtype}, spans {[(kind, lo, hi) for lo, hi, kind in layout.segments]}")
    return inner_run_blocks(h, t_emb, mod_segments, layout, transformer_options)


def recording_rope(position_ids, device):
    if SEEN["on"]:
        SEEN["inv"].append(dm.rope.inv_freq.detach().float().cpu().clone())
    return inner_rope(position_ids, device)


def block_hook(index):
    def hook(module, inputs, result):
        if not SEEN["on"]:
            return None
        layout = SEEN["layout"]
        if not torch.is_tensor(result) or layout is None or tuple(result.shape) != (layout.seq_len, inputs[0].shape[1]):
            stop(f"block {index + 1} gave {type(result).__name__} {tuple(getattr(result, 'shape', ()))}: not the packed rows")
        if index in SEEN["blocks"]:
            stop(f"block {index + 1} ran twice in the hooked forward")
        save(f"b{index:02d}", result)
        SEEN["blocks"][index] = {"block": index + 1, "sha256": sha(result), "spans": spans(layout, result),
                                 "seconds_since_start": round(time.time() - T0, 1)}
        append("blocks.jsonl", json.dumps(SEEN["blocks"][index]))
        if index % 10 == 9 or index == 0:
            say(f"block {index + 1} of {N_BLOCKS} saved")
        return None

    return hook


dm._run_blocks = recording_run_blocks
dm.rope_freqs = recording_rope
HANDLES = [block.register_forward_hook(block_hook(i)) for i, block in enumerate(dm.blocks)]


class Finished(Exception):
    pass


calls = [0]
ROW = {}


def forward_one_then_stop(apply_model, args):
    n = calls[0]
    calls[0] += 1
    if n >= 1:
        raise Finished()
    x = args["input"]
    key = sha(x)
    kept = json.load(open(ref("fwd-0.json")))
    if kept["input_sha256"] != key:
        stop(f"forward 1: the sampler's input ({key[:16]}) is not the reference's ({kept['input_sha256'][:16]})")
    kept_out = load("fwd-0")
    if sha(kept_out) != kept["output_sha256"]:
        stop("forward 1: fwd-0.npy is not the output its record names")
    say(f"forward 1: the input is the reference's own (sha256 {key[:16]}), sigma {float(args['timestep'].flatten()[0]):.6f}")
    for name in ["in.npy", "layout.json", "blocks.jsonl", "fwd-0-devtext.npy"] + [f"b{i:02d}.npy" for i in range(N_BLOCKS)]:
        if os.path.exists(out(name)):
            os.remove(out(name))  # an earlier start's rows: this forward writes them all again
    free_before = mem_available_gb()
    SEEN["on"] = True
    t0 = time.time()
    result = apply_model(x, args["timestep"], **args["c"])
    took = time.time() - t0
    SEEN["on"] = False
    result = result.detach().float()
    if SEEN["stack_calls"] != 1 or sorted(SEEN["blocks"]) != list(range(N_BLOCKS)):
        stop(f"the hooked forward passed the block stack {SEEN['stack_calls']} times and {len(SEEN['blocks'])} of {N_BLOCKS} blocks")
    if not SEEN["inv"] or not all(torch.equal(u, FILE_INV) for u in SEEN["inv"]):
        stop(f"the forward did not read the file's own frequencies ({len(SEEN['inv'])} reads)")
    ROW.update({
        "forward": 1, "sigma_video": float(args["timestep"].flatten()[0]), "seconds": round(took, 1),
        "mem_available_gb_before": round(free_before), "mem_available_gb_after": round(mem_available_gb()),
        "input_sha256": key, "output_sha256": sha(result), "output_bit_equal_to_saved": sha(result) == sha(kept_out),
        "blocks_saved": len(SEEN["blocks"]), "inv_freq_reads": len(SEEN["inv"]), "swap": SWAP,
        "output_vs_saved": pair(result, kept_out),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    if not a.fake:
        video, audio = unpack(result)
        kept_video, kept_audio = load("x0-0-video"), load("x0-0-audio")
        ROW["x0_video_bit_equal"] = bool(torch.equal(video.float().reshape(kept_video.shape), kept_video.float()))
        ROW["x0_audio_bit_equal"] = bool(torch.equal(audio.float().reshape(kept_audio.shape), kept_audio.float()))
        ROW["clean_video"], ROW["clean_audio"] = pair(video, kept_video), pair(audio, kept_audio)
    save("fwd-0-devtext", result)
    say(f"forward 1 computed in {took:.0f}s with {len(SEEN['blocks'])} blocks saved; bit-equal to the saved output: "
        f"{ROW['output_bit_equal_to_saved']} (not expected: the text rows are the device's); "
        f"MemAvailable {ROW['mem_available_gb_after']} GB")
    for stream in ("audio", "video"):
        if "clean_" + stream in ROW:
            c = ROW["clean_" + stream]
            say(f"clean estimate, {stream}: ComfyUI on the device's text rows against ComfyUI's saved x0-0: PCC {c['pcc']:.7f}, "
                f"rel err {c['rel_err']:.5f}, scale {c['scale']:.5f}, largest difference {c['max_abs']:.4g}")
    return kept_out.to(x.dtype)


if not a.fake:
    model.set_model_unet_function_wrapper(forward_one_then_stop)
    sampler = cs.KSamplerSelect.execute("lcm").args[0]
    guider = cs.BasicGuider.execute(model, cond).args[0]
    latent_image = comfy.sample.fix_empty_latent_channels(guider.model_patcher, latent["samples"], None, None)
say("sampling starts")
try:
    if a.fake:
        for step in range(2):
            x_in = torch.cat([load(f"x-in-{step}-video").flatten(), load(f"x-in-{step}-audio").flatten()]).reshape(1, 1, -1)
            forward_one_then_stop(fake_apply_model, {"input": x_in, "timestep": sigmas[step:step + 1], "c": {}})
    else:
        guider.sample(noise.generate_noise(latent), latent_image, sampler, sigmas, denoise_mask=None, callback=None,
                      disable_pbar=True, seed=noise.seed)
    stop("the sampler ended without reaching the stop after forward 1")
except Finished:
    say("forward 1 done; the sampler stopped before forward 2")
for handle in HANDLES:
    handle.remove()
swapped_ok = SWAP.get("audio_video_rows_unchanged") is True and ROW.get("blocks_saved") == N_BLOCKS
code = 0 if swapped_ok else 2
save_json("done.json", {"comfyui": head, "torch": torch.__version__, "threads": a.threads, "exit": code,
                        "cond_bit_equal": cond_equal, "fake": a.fake, "text_rows": "the device's (task #1176, blx04 job 289)", "row": ROW, "blocks": [SEEN["blocks"][k] for k in sorted(SEEN["blocks"])],
                        "seconds_total": round(time.time() - T0)})
if not swapped_ok:
    say("STOP: the swap or the block saves are not complete: the saved block rows do not count")
say("BLOCKS1182 " + ("ok" if code == 0 else f"stopped ({code})"))
sys.exit(code)
