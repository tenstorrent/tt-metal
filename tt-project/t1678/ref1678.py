#!/usr/bin/env python3
"""ref1678.py: task 1678's CPU reference of forward 1 with a save at every transformer block. The authors' code in
fp32 (never bf16), the request of task 1542's fp32 reference (arm lxr-fl: base H3 transformer_ref, the LightX2V ref2v
4-step v1.0 adapter unmerged, references + first + last picture anchored, 243 frames at 1344x768, seed 44, the device
arm's start noise). The run path of tt-project/t1542/ref1542.py (--stage run) with the block saves of
tt-project/t1306/ref1306.py; the text conditioning is read from task 1542's saved text-state.pt (no text encoder
run). It stops when forward 1 has returned: no later forward, no decode.

What the hooks see (ref1306.py:671,753; data of task 1306): each of the 50 blocks takes and returns ONE tensor, the
joint stream [1, N, 5376], rows [text | reference pictures | sound | video] as the call's text_indices,
video_indices (picture rows first) and audio_indices say. That is the device's row order on its first logical_n
rows, so nothing is re-ordered and nothing is left out.

Files in --out (each written to a temp name, then os.replace):
  E.npy, B00..B49.npy   fp32 [N, 336]: the rows entering block 0 and after each block, channels 0:1344:4
  R00,12,24,36,49.npy   fp32 [ceil(N/16), 5376]: rows 0::16, all channels
  F00,12,24,36,49.npy   fp32 [N, 5376]: the whole tensor (also the state a relaunch goes on from)
  idx-text/video/audio.npy  the call's index tensors; v00.npy, va00.npy forward 1's velocities as the model returns them
  meta.json (done flag), state.json, status.txt, progress.jsonl, run.log
A relaunch with the same inputs goes on after the last kept whole tensor (--resume 1): the blocks before it are not
computed again, their files stay. Exits: 0 done, 75 left for the stop file, other: an error.
"""
import argparse
import functools
import gc
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--text-state", required=True, help="task 1542's text-state.pt (read only)")
ap.add_argument("--first", required=True)
ap.add_argument("--last", required=True)
ap.add_argument("--arm-json", default="", help="the device arm's arm.json: its noise sha256 must match ours")
ap.add_argument("--layout-sha", default="", help="sha256[:16] the anchored position ids must have")
ap.add_argument("--vcheck", default="", help="task 1542's fp32 forward00.pt, if it is on this host")
ap.add_argument("--bcheck", default="", help="task 1659's bf16 forward00.pt, if it is on this host")
ap.add_argument("--seed", type=int, default=44)
ap.add_argument("--height", type=int, default=768)
ap.add_argument("--width", type=int, default=1344)
ap.add_argument("--num-frames", type=int, default=243)
ap.add_argument("--threads", type=int, default=int(os.environ.get("REF1678_THREADS") or os.environ.get("OMP_NUM_THREADS") or 24))
ap.add_argument("--lx-shift", type=float, default=12.0)
ap.add_argument("--audio-shift", type=float, default=3.0)
ap.add_argument("--head-chunk", type=int, default=2, help="heads per call of torch's attention function")
ap.add_argument("--cap-gb", type=float, default=220.0, help="memory cap of this process")
ap.add_argument("--stop-file", default="", help="when this file exists, leave with exit 75 after the block under way")
ap.add_argument("--must-resume", type=int, default=-1, help="leave with an error unless forward 1 goes on after this "
                "block (a run that continues from a whole tensor put there by hand must never start again)")
ap.add_argument("--last-block", type=int, default=-1, help="leave with exit 0 once this block's files are kept")
ap.add_argument("--resume", type=int, default=1, help="1: go on after the last kept whole tensor of the same inputs")
a = ap.parse_args()

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TZ"] = "America/Los_Angeles"
time.tzset()
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = str(a.threads)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)

import diffusers  # noqa: E402
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3Blocks  # noqa: E402
from diffusers.modular_pipelines.minimax_h3 import before_denoise  # noqa: E402
from diffusers.modular_pipelines.modular_pipeline import PipelineState  # noqa: E402
from safetensors import safe_open  # noqa: E402

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()
GB = 2 ** 30
KEPT = (0, 12, 24, 36, 49)  # blocks kept whole
CH = slice(0, 1344, 4)  # the channel sample both sides save
STRIDE = 16  # R files: every 16th row
NBLOCKS = 50


def status_kb(name):
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(name + ":"):
                return int(line.split()[1])
    return 0


def avail_gb():
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 1048576, 1)
    return -1.0


def mem():
    return {"rss_gb": round(status_kb("VmRSS") / 1048576, 1), "hwm_gb": round(status_kb("VmHWM") / 1048576, 1),
            "avail_gb": avail_gb()}


def reset_hwm():
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
    except OSError:
        pass


def say(text):
    m = mem()
    line = (f"[{time.strftime('%H:%M:%S')} PST +{time.time() - T0:7.0f}s rss {m['rss_gb']} peak {m['hwm_gb']} "
            f"free {m['avail_gb']}] {text}")
    print(line, flush=True)
    with open(out / "run.log", "a") as fh:
        fh.write(line + "\n")


def progress(**row):
    row["unix"] = round(time.time(), 1)
    with open(out / "progress.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


def write_text(name, text):
    tmp = out / f".{name}.tmp"
    tmp.write_text(text)
    os.replace(tmp, out / name)


def write_json(name, row):
    write_text(name, json.dumps(row, indent=1) + "\n")


def read_json(name):
    try:
        return json.loads((out / name).read_text())
    except (OSError, ValueError):
        return {}


def save_npy(name, t):
    arr = t.detach()
    arr = np.ascontiguousarray(arr.float().numpy() if arr.is_floating_point() else arr.long().numpy())
    tmp = out / f".{name}.tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, arr, allow_pickle=False)
    os.replace(tmp, out / f"{name}.npy")
    return list(arr.shape)


def sha(tensor):
    return hashlib.sha256(tensor.detach().contiguous().float().numpy().tobytes()).hexdigest()


def pcc(x, y):
    x, y = x.double().flatten(), y.double().flatten()
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (x.norm() * y.norm()).clamp_min(1e-30))


class Stop(BaseException):
    """Ends the pipeline call on purpose, when forward 1 has returned."""


OUTPUTS = (["E", "v00", "va00", "idx-text", "idx-video", "idx-audio"] + [f"B{k:02d}" for k in range(NBLOCKS)]
           + [f"{c}{k:02d}" for c in "RF" for k in KEPT])
if read_json("meta.json").get("done") and all((out / f"{n}.npy").exists() for n in OUTPUTS):
    say("forward 1 and its block files are kept already (meta.json says done): nothing to do")
    sys.exit(0)

prompt = Path(a.prompt_file).read_text()
say(f"task 1678 reference: diffusers {diffusers.__version__}, torch {torch.__version__}, {a.threads} threads, "
    f"prompt sha256 {hashlib.sha256(prompt.encode()).hexdigest()[:16]} ({len(prompt)} chars), seed {a.seed}, "
    f"{a.width}x{a.height}, {a.num_frames} frames, CPUs {sorted(os.sched_getaffinity(0))}, load {os.getloadavg()}")

workflow = "ref2va"
blocks = MiniMaxH3Blocks().get_workflow(workflow)
# The authors' split (examples/common.py): the text encoder is its own pipeline; its state is read from disk here.
dropped = [name for name in ("before_encode", "text_encoder") if blocks.sub_blocks.pop(name, None) is not None]
say(f"conditioner blocks {dropped} left out; rest {list(blocks.sub_blocks)}")

load_kwargs = dict(dtype=torch.float32, local_files_only=True, pretrained_model_name_or_path=a.model)


def must_have(p):
    missing = [c.name for c in p.blocks.expected_components if getattr(p, c.name, None) is None]
    if missing:
        raise SystemExit(f"components did not load: {missing}; see the diffusers warning above")


call_kwargs = dict(prompt=prompt, num_frames=a.num_frames, generator=torch.Generator().manual_seed(a.seed),
                   height=a.height, width=a.width)
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference  # noqa: E402
from diffusers.utils import load_image  # noqa: E402

pictures = [load_image(a.first), load_image(a.last)]
for path, picture in zip((a.first, a.last), pictures):
    if picture.size != (a.width, a.height):
        raise SystemExit(f"{path} is {picture.size}, not {a.width}x{a.height}")
    say(f"picture {path}: {picture.size}, sha256 {hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]}")
call_kwargs["references"] = [MiniMaxH3ImageReference(image=picture) for picture in pictures]


def own_size_references(p):
    """A picture is encoded at the clip's own size, as the device clip's pictures are."""
    p.register_to_config(reference_image_short_edge=a.height)
    if p.config.reference_image_short_edge != a.height:
        raise SystemExit("reference_image_short_edge did not take")


if not os.path.exists(a.text_state):
    raise SystemExit(f"{a.text_state} is missing")
state = PipelineState(**torch.load(a.text_state, weights_only=False))  # task 1542's own file
say(f"conditioning read from {a.text_state} (sha256 "
    f"{hashlib.sha256(Path(a.text_state).read_bytes()).hexdigest()[:16]}); state keys {sorted(state.values)}")

# ---- attention: torch's own function, some heads at a time when the whole matrix would be too large (ref1542.py) ----
F = torch.nn.functional
_sdpa = F.scaled_dot_product_attention
BIG = 16 * GB
blk = {"resume_at": -1, "saved": None, "key": None, "t_in": None, "t_out": None, "seconds": {}, "shape": None}


def sdpa(query, key, value, attn_mask=None, **kw):
    if query.dim() != 4 or 2 * query.shape[0] * query.shape[1] * query.shape[-2] * key.shape[-2] * 4 <= BIG:
        return _sdpa(query, key, value, attn_mask=attn_mask, **kw)
    heads = query.shape[1]

    def part(h0, h1):
        mask = attn_mask
        if mask is not None and mask.dim() == 4 and mask.shape[1] == heads:
            mask = mask[:, h0:h1]
        return _sdpa(query[:, h0:h1], key[:, h0:h1], value[:, h0:h1], attn_mask=mask, **kw)

    blk["t_in"] = time.time()
    result = torch.cat([part(h, min(h + a.head_chunk, heads)) for h in range(0, heads, a.head_chunk)], dim=1)
    blk["t_out"] = time.time()
    return result


def selfcheck():
    """Head groups against the whole call at a small size, same function."""
    g = torch.Generator().manual_seed(1296)
    q, k, v = (torch.randn(1, 56, 640, 96, generator=g) for _ in range(3))
    whole = _sdpa(q, k, v)
    row = {}
    for width in sorted({1, 2, 4, a.head_chunk}):
        joined = torch.cat([_sdpa(q[:, h:h + width], k[:, h:h + width], v[:, h:h + width])
                            for h in range(0, 56, width)], dim=1)
        row[f"heads_{width}"] = dict(equal=bool(torch.equal(whole, joined)),
                                     max_abs_diff=float((whole - joined).abs().max()))
    return row


F.scaled_dot_product_attention = sdpa

# ---- transformer and VAEs, fp32 ----
t = time.time()
pipe = blocks.init_pipeline(a.model, components_manager=None)
own_size_references(pipe)
pipe.load_components(**load_kwargs)
must_have(pipe)
transformer = pipe.transformer_ref
dtypes = sorted({str(p.dtype) for p in transformer.parameters()})
if dtypes != ["torch.float32"]:
    raise SystemExit(f"the transformer is not all fp32: {dtypes}")
say(f"components loaded in {time.time() - t:.0f}s; transformer {dtypes}, "
    f"{sum(p.numel() for p in transformer.parameters()) / 1e9:.2f} B parameters")

# The form the authors' loader uses for HyperFlow: a PEFT adapter, unmerged, weights copied verbatim (ref1542.py).
from peft import LoraConfig  # noqa: E402

with safe_open(a.weights, framework="pt", device="cpu") as handle:
    file_meta = handle.metadata() or {}
    plan = {}
    for key in handle.keys():
        module, tail = key.split(".lora_")
        plan.setdefault(module, {})[tail[0]] = key
    ranks = {int(handle.get_slice(m["A"]).get_shape()[0]) for m in plan.values()}
    if len(ranks) != 1:
        raise SystemExit(f"ranks {ranks}")
    rank = ranks.pop()
    alpha = float(file_meta["alpha"])
    modules = dict(transformer.named_modules())
    missing = [m for m in plan if not isinstance(modules.get(m), torch.nn.Linear)]
    if missing:
        raise SystemExit(f"{len(missing)} adapter targets are no Linear here, e.g. {missing[:4]}")
    transformer.add_adapter(
        LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none", target_modules=sorted(plan),
                   init_lora_weights=True),
        adapter_name="lightx2v",
    )
    parameters = dict(transformer.named_parameters())
    expected = {n for n in parameters if ".lora_A.lightx2v." in n or ".lora_B.lightx2v." in n}
    tensors = {f"{m}.lora_{ab}.lightx2v.weight": handle.get_tensor(k) for m, d in plan.items()
               for ab, k in d.items()}
    if expected != set(tensors):
        raise SystemExit(f"adapter and file disagree: {len(expected - set(tensors))} without a tensor, "
                         f"{len(set(tensors) - expected)} without a parameter")
    for name, tensor in tensors.items():
        parameter = parameters[name]
        if parameter.shape != tensor.shape:
            raise SystemExit(f"shape of {name}")
        parameter.copy_(tensor.to(parameter.dtype))
        parameter.requires_grad_(False)
    del tensors
pipe.scheduler.set_shift(a.lx_shift)
pipe.audio_scheduler.set_shift(a.audio_shift)
call_kwargs["num_inference_steps"] = 5
recipe = dict(adapter="lightx2v", rank=rank, alpha=alpha, video_shift=float(pipe.scheduler.shift),
              audio_shift=float(pipe.audio_scheduler.shift), steps_passed=5, modules=len(plan))
say(f"LightX2V adapter: {recipe}")

transformer.set_attention_backend("native")
if getattr(pipe, "audio_vae", None) is not None:
    pipe.audio_vae.set_attention_backend("native")

check = selfcheck()
say(f"attention self-check (head groups against the whole call, 56 heads x 640 rows): {check}")
gc.collect()

# ---- the memory cap ----
vm, rss = status_kb("VmSize") * 1024, status_kb("VmRSS") * 1024
room = int(a.cap_gb * GB) - rss
if room < 30 * GB:
    raise SystemExit(f"only {room / GB:.0f} GB of room under the {a.cap_gb:.0f} GB cap after the load")
resource.setrlimit(resource.RLIMIT_AS, (vm + room, vm + room))
capped = dict(limit_gb=round((vm + room) / GB, 1), vmsize_gb=round(vm / GB, 1), rss_after_load_gb=round(rss / GB, 1),
              room_gb=round(room / GB, 1))
say(f"address space limited: {capped}")

# ---- the device arm's start noise (ref1542.py) ----
draws = []
_randn = before_denoise.randn_tensor
sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's folder out
import anchor1542  # noqa: E402

ORDER = anchor1542.ORDER
our_noise = anchor1542.OurNoise(a.seed)
our_sha = {}


def check_our_noise():
    our_sha.update(anchor1542.noise_rows_sha(before_denoise, draws, tuple(getattr(pipe, "patch_size", (1, 2, 2)))))
    say(f"our noise rows: {our_sha}")
    if not a.arm_json:
        return
    want = json.loads(Path(a.arm_json).read_text())["noise"][0]
    bad = {k: (our_sha[k], want.get(k)) for k in ("video_sha", "audio_sha", "condition_sha") if our_sha[k] != want.get(k)}
    if bad:
        raise SystemExit(f"the start noise is not the device arm's: {bad}")
    our_sha["equals_device_arm"] = True
    say("the start noise equals the device arm's (video, audio and condition rows by sha256)")


def recording_randn(*args, **kwargs):
    value = _randn(*args, **kwargs)
    # the official draw order: one conditioning noise per reference in packed order, then video, then audio
    if len(draws) >= len(ORDER):
        raise SystemExit(f"a fifth noise draw of shape {tuple(value.shape)}: not the request this script knows")
    name = ORDER[len(draws)]
    ours = our_noise.draw(name, value.shape)
    if ours.shape != value.shape or ours.dtype != value.dtype:
        raise SystemExit(f"{name}: our draw {tuple(ours.shape)} {ours.dtype}, theirs {tuple(value.shape)} {value.dtype}")
    value = ours.to(value.device)
    draws.append(value.detach().clone())
    if len(draws) == len(ORDER):
        check_our_noise()
    say(f"noise draw {len(draws)} ({name}): shape {tuple(value.shape)}, sha256 {sha(value)[:16]}")
    return value


before_denoise.randn_tensor = recording_randn

# ---- our tree's anchored layout on the authors' packed sequence (ref1542.py) ----
layout = {}
_Layout = before_denoise.MiniMaxH3Ref2VAPrepareLayoutStep
_build = _Layout.build_ref2va_packed_sequence


def anchored_build(text_token_tags, references, condition_latents, audio_condition_latents, num_latent_frames,
                   latent_height, latent_width, num_audio_latents, patch_size, audio_channels, audio_tag, video_tag):
    packed = _build(text_token_tags, references, condition_latents, audio_condition_latents, num_latent_frames,
                    latent_height, latent_width, num_audio_latents, patch_size, audio_channels, audio_tag, video_tag)
    position_ids, token_tags, video_indices, audio_indices, text_indices, picture_rows, reference_audio_rows = packed
    layout.update(anchor1542.anchor_position_ids(
        before_denoise, position_ids, num_text=int(text_token_tags.shape[0]), picture_rows=picture_rows,
        reference_audio_rows=reference_audio_rows, num_latent_frames=num_latent_frames, latent_height=latent_height,
        latent_width=latent_width, num_audio_latents=num_audio_latents, patch_size=patch_size,
        audio_channels=audio_channels))
    say(f"anchored layout: {layout}")
    if a.layout_sha and layout["sha256"] != a.layout_sha:
        raise SystemExit(f"the anchored position ids read {layout['sha256']}, not {a.layout_sha}: not the request")
    return position_ids, token_tags, video_indices, audio_indices, text_indices, picture_rows, reference_audio_rows


_Layout.build_ref2va_packed_sequence = staticmethod(anchored_build)


def status_line(text):
    write_text("status.txt", text + "\n")


def leave_if_asked(where):
    if a.stop_file and os.path.exists(a.stop_file):
        say(f"the stop file is here: leaving after {where}; a relaunch goes on from the last kept whole tensor")
        status_line(f"stopped after {where}")
        sys.stdout.flush()
        os._exit(75)


def against(label, path, v, x):
    """Forward 1 of an earlier run (forward00.pt: x, v) against this one."""
    if not path or not os.path.exists(path):
        say(f"{label}: not made ({path or 'no path given'} is not on this host)")
        return None
    kept = torch.load(path, map_location="cpu", weights_only=True)
    row = {"file": path}
    kx = kept.get("x")
    if torch.is_tensor(kx) and kx.shape == x.shape:
        row.update(x_equal=bool(torch.equal(kx.float(), x)), x_maxabs=float((kx.float() - x).abs().max()))
    if v is not None:
        kv = kept["v"].float()
        if kv.shape != v.shape:
            row["error"] = f"v shapes: theirs {list(kv.shape)}, ours {list(v.shape)}"
        else:
            row.update(pcc=pcc(v, kv), maxabs=float((v - kv).abs().max()),
                       rel_l2=float((v.double() - kv.double()).norm() / kv.double().norm().clamp_min(1e-30)))
            say(f"{label} pcc={row['pcc']:.6f} maxabs={row['maxabs']:.6g} rel_l2={row['rel_l2']:.6g} "
                f"x_equal={row.get('x_equal')} ({path})")
    return row


# ---- the blocks ----
tb = list(transformer.transformer_blocks)
if len(tb) != NBLOCKS:
    raise SystemExit(f"{len(tb)} transformer blocks, not {NBLOCKS}")
meta = dict(task=1678, done=False, what="the authors' code on CPU, fp32, forward 1 of arm lxr-fl, seed 44",
            torch=torch.__version__, diffusers=diffusers.__version__, threads=a.threads, dtype="torch.float32",
            seed=a.seed, height=a.height, width=a.width, num_frames=a.num_frames, workflow=workflow, recipe=recipe,
            head_chunk=a.head_chunk, cap=capped, selfcheck=check, weights=a.weights, model=a.model,
            text_state=a.text_state, channel_sample="0:1344:4", row_sample_R="0::16", kept_whole=list(KEPT),
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), files={},
            assembly=("each transformer block takes and returns one tensor, the joint stream [1, N, 5376]; rows in the "
                      "authors' packed order text | reference pictures | sound | video (the call's text_indices, "
                      "video_indices with the picture rows first, audio_indices: idx-*.npy); saved as returned, no "
                      "row re-ordered or left out; E is block 0's input"))


def save_state(index):
    write_json("state.json", dict(key=blk["key"], last_block=index, shape=blk["shape"],
                                  seconds={str(k): v for k, v in blk["seconds"].items()}))


def first_rows(hidden_states):
    """Block 0's input: E, and on a relaunch the check that it is the E of the run we go on from."""
    if hidden_states.dim() != 3 or hidden_states.shape[0] != 1 or hidden_states.shape[-1] != 5376:
        raise SystemExit(f"the stream entering block 0 is {tuple(hidden_states.shape)}, not [1, N, 5376]")
    if hidden_states.dtype != torch.float32:
        raise SystemExit(f"the stream entering block 0 is {hidden_states.dtype}, not fp32")
    blk["shape"] = list(hidden_states.shape)
    e = hidden_states[0, :, CH]
    if blk["resume_at"] >= 0:
        kept = torch.from_numpy(np.load(out / "E.npy", allow_pickle=False))
        worst = float((kept - e).abs().max()) if kept.shape == e.shape else float("inf")
        if worst <= 1e-5 * float(e.abs().max()):
            say(f"E of this launch against the kept E.npy: largest difference {worst:.3g}: going on after block "
                f"{blk['resume_at']}")
            return
        if a.must_resume >= 0:
            raise SystemExit(f"E of this launch differs from the kept E.npy (largest difference {worst:.3g}) and "
                             f"--must-resume {a.must_resume} is set: stopped, nothing is started again")
        say(f"E of this launch differs from the kept E.npy (largest difference {worst:.3g}): forward 1 starts again")
        blk.update(resume_at=-1, saved=None, seconds={})
    meta["files"]["E"] = save_npy("E", e)
    say(f"the stream entering block 0: {tuple(hidden_states.shape)} {hidden_states.dtype}; E kept {meta['files']['E']}")


def wrap_block(index, original):
    def block_forward(hidden_states, *args, **kwargs):
        if index == 0:
            first_rows(hidden_states)
        if blk["resume_at"] > index:
            return hidden_states
        if blk["resume_at"] == index:
            kept, blk["saved"] = blk["saved"], None
            return kept.reshape(hidden_states.shape).to(hidden_states.dtype)
        blk["t_in"] = blk["t_out"] = None
        reset_hwm()
        t = time.time()
        result = original(hidden_states, *args, **kwargs)
        end = time.time()
        if not torch.is_tensor(result) or list(result.shape) != blk["shape"]:
            raise SystemExit(f"block {index} did not return one tensor of the stream's shape: "
                             f"{type(result).__name__} {getattr(result, 'shape', None)}")
        meta["files"][f"B{index:02d}"] = save_npy(f"B{index:02d}", result[0, :, CH])
        if index in KEPT:
            meta["files"][f"R{index:02d}"] = save_npy(f"R{index:02d}", result[0, 0::STRIDE, :])
            meta["files"][f"F{index:02d}"] = save_npy(f"F{index:02d}", result[0])
        blk["seconds"][index] = round(end - t, 1)
        save_state(index)
        row = dict(stage="block", forward=1, block=index, seconds=round(end - t, 1), save_s=round(time.time() - end, 1),
                   threads=torch.get_num_threads(), load1=round(os.getloadavg()[0], 1), **mem())
        if blk["t_in"] and blk["t_out"]:
            row.update(pre_s=round(blk["t_in"] - t, 1), attention_s=round(blk["t_out"] - blk["t_in"], 1),
                       post_s=round(end - blk["t_out"], 1))
        progress(**row)
        if index == 0 or (index + 1) % 5 == 0:
            say(f"forward 1 block {index} (the {index + 1}th of {NBLOCKS}): {row}")
        status_line(f"forward 1, block {index} of 0..{NBLOCKS - 1} done ({row['seconds']:.0f} s, peak {row['hwm_gb']} GB)")
        if 0 <= a.last_block <= index:
            say(f"--last-block {a.last_block}: block {index}'s files are kept, leaving with exit 0")
            status_line(f"left after block {index} (--last-block)")
            sys.stdout.flush()
            os._exit(0)
        if index + 1 < NBLOCKS:
            leave_if_asked(f"block {index}")
        return result

    return block_forward


for index, block in enumerate(tb):
    block.forward = wrap_block(index, block.forward)


def find_resume(key):
    """The last block kept whole by an earlier launch of the same inputs, with every file up to it; else -1."""
    kept = read_json("state.json")
    if not a.resume or kept.get("key") != key:
        return -1, {}
    last = int(kept.get("last_block", -1))
    for k in sorted(KEPT, reverse=True):
        need = ["E", f"F{k:02d}"] + [f"B{j:02d}" for j in range(k + 1)] + [f"R{j:02d}" for j in KEPT if j <= k]
        if k <= last and all((out / f"{n}.npy").exists() for n in need):
            return k, {int(j): s for j, s in kept.get("seconds", {}).items() if int(j) <= k}
    return -1, {}


_forward = transformer.forward
calls = {"n": 0}


@functools.wraps(_forward)  # the official loop reads the layout arguments off forward's signature
def forward_once(*args, **kwargs):
    if calls["n"]:
        raise Stop("a second forward was asked for: stopped")
    calls["n"] += 1
    x, xa = kwargs["hidden_states"].detach().float(), kwargs["audio_hidden_states"].detach().float()
    timestep = kwargs.get("timestep")
    steps = None if timestep is None else [float(s) for s in timestep.flatten().tolist()[:6]]
    video = draws[2]
    per = (video.shape[3] // 2) * (video.shape[4] // 2)
    n_video = video.shape[2] * per
    meta.update(x_shape=list(x.shape), xa_shape=list(xa.shape), timestep=steps, x_sha256=sha(x)[:16],
                latent_frames=int(video.shape[2]), rows_per_frame=int(per), video_rows=int(n_video),
                picture_rows=int(x.shape[1] - n_video), audio_rows=int(xa.shape[1]), layout=layout, noise=our_sha,
                video_sigmas=[float(s) for s in pipe.scheduler.sigmas],
                audio_sigmas=[float(s) for s in pipe.audio_scheduler.sigmas], rows={})
    for name in ("text", "video", "audio"):
        index = kwargs.get(f"{name}_indices")
        if index is None:
            say(f"the call has no {name}_indices: not saved")
            continue
        save_npy(f"idx-{name}", index.reshape(-1))
        index = index.reshape(-1).long()
        parts = {"pictures": index[:meta["picture_rows"]], "video": index[meta["picture_rows"]:]} if name == "video" else {name: index}
        for part, rows in parts.items():
            if len(rows) and int(rows[-1]) - int(rows[0]) + 1 == len(rows) and bool((rows[1:] > rows[:-1]).all()):
                meta["rows"][part] = [int(rows[0]), int(rows[-1]) + 1]
            else:
                meta["rows"][part] = "not one range: see idx-*.npy"
    say(f"forward 1's call: x {tuple(x.shape)} std {float(x.std()):.4f}, sound {tuple(xa.shape)}, timestep {steps}, "
        f"rows {meta['rows']}, {meta['latent_frames']} latent frames of {per} rows")
    for label, path in (("XCHECK-fp32", a.vcheck), ("XCHECK-bf16", a.bcheck)):
        row = against(label, path, None, x)
        if row is not None:
            say(f"{label}: forward 1's input against {path}: {row}")
            meta[label.lower()] = row
            if row.get("x_maxabs", 0.0) > 0.05:
                raise SystemExit(f"{label}: forward 1's input differs from that run's: not the same request")
    blk["key"] = (sha(x)[:32] + sha(xa)[:32] + f"|{steps}|{os.path.basename(os.path.realpath(a.weights))}"
                  f"|{torch.__version__}|{a.seed}|{a.num_frames}")
    k, seconds = find_resume(blk["key"])
    if a.must_resume >= 0 and k != a.must_resume:
        raise SystemExit(f"--must-resume {a.must_resume}: the kept files allow going on after block {k} only "
                         f"(state.json's key or a file is not as this launch needs): stopped, nothing is unlinked")
    if k >= 0:
        blk.update(resume_at=k, seconds=seconds,
                   saved=torch.from_numpy(np.load(out / f"F{k:02d}.npy", allow_pickle=False)))
        say(f"forward 1 goes on after block {k} from F{k:02d}.npy (same inputs as the launch that wrote it)")
    else:
        for name in OUTPUTS:  # files of an earlier launch are not mixed with this one's
            if not name.startswith("idx-"):  # this call's own index files, saved just above (run 6476 lost them here)
                (out / f"{name}.npy").unlink(missing_ok=True)
        (out / "state.json").unlink(missing_ok=True)
    meta["resumed_after_block"] = blk["resume_at"]
    write_json("meta.json", meta)
    t = time.time()
    output = _forward(*args, **kwargs)
    seconds = time.time() - t
    v, va = output[0].detach().float(), output[1].detach().float()
    meta["files"]["v00"], meta["files"]["va00"] = save_npy("v00", v), save_npy("va00", va)
    for name in OUTPUTS:  # shapes of files an earlier launch wrote
        if name not in meta["files"] and (out / f"{name}.npy").exists():
            meta["files"][name] = list(np.load(out / f"{name}.npy", mmap_mode="r", allow_pickle=False).shape)
    absent = [name for name in OUTPUTS if not (out / f"{name}.npy").exists()]
    meta.update(joint_shape=blk["shape"], logical_n=blk["shape"][1], forward_seconds=round(seconds, 1),
                block_seconds=[blk["seconds"].get(k) for k in range(NBLOCKS)], resumed_after_block=blk["resume_at"],
                v_shape=list(v.shape), v_std=float(v.std()), mem=mem(), minutes=round((time.time() - T0) / 60, 1),
                vcheck=against("VCHECK", a.vcheck, v, x), bcheck=against("BCHECK", a.bcheck, v, x), absent=absent,
                done=not absent)
    write_json("meta.json", meta)
    say(f"forward 1: {seconds / 60:.2f} min in this launch; v {tuple(v.shape)} std {meta['v_std']:.4f}; "
        f"files absent: {absent}; meta.json done={meta['done']}")
    progress(stage="forward", index=1, seconds=round(seconds, 1), resumed_after_block=blk["resume_at"])
    status_line("forward 1 done" if meta["done"] else f"forward 1 ended with files absent: {absent}")
    raise Stop("stopped after forward 1")


transformer.forward = forward_once

# ---- the call, as examples/common.py makes it ----
rest_inputs = {p.name for p in pipe.blocks.inputs if p.name}
rest_kwargs = {k: v for k, v in call_kwargs.items() if k in rest_inputs and k not in state.values}
say(f"call: {sorted(rest_kwargs)}; recipe {recipe}; head groups of {a.head_chunk}")
status_line("loaded; forward 1 not entered yet")
try:
    pipe(state=state, output=["videos", "audio", "sampling_rate"], **rest_kwargs)
except Stop as stop:
    say(f"{stop}")
sys.stdout.flush()
os._exit(0 if meta["done"] else 1)
