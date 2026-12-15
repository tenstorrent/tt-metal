#!/usr/bin/env python3
# ref1917e.py: task 1917 row R5, a copy of ref1917.py for the ErosMax stream recipe (v1t). Changed against ref1917.py:
#   --v1t FILE --converter FILE   in place of --weights (no adapter): v1t.safetensors (ComfyUI "comfy_pruned" layout) is
#                                 put into the authors' Diffusers transformer through the device tree's own key map
#                                 (convert_comfy_minimax_h3.py of commit c1386094baad, loaded by path). The file has no
#                                 time embedder: it carries the table adaln_t_table [1025, 8], and each of its 51 AdaLN
#                                 linears has 8 inputs, not 2688. So three things in the model are ours:
#                                 (1) every AdaLN linear is an 8-input one (CurveLinear), (2) time_proj hands the raw
#                                 timestep on (RawTime) and time_embedder is the table lookup (CurveTime: the tree's
#                                 adaln_curve_embedding, ComfyUI's linear interpolation), (3) the authors' AdaLN modules
#                                 still call silu(temb) before the linear (transformer_minimax_h3.py:129 and :152 of the
#                                 installed diffusers); a pruned file wants no SiLU, so CurveLinear checks that its
#                                 input is silu(this forward's curve) and applies itself to the curve. No line of the
#                                 authors' forward is edited. timestep is the authors' own: t = 1 - sigma in [0, 1],
#                                 1 = clean (scheduling_minimax_h3.py:21-23), the scale the lookup wants.
#                                 The load stops unless the unexpected keys are empty, the missing keys are only
#                                 time_embedder.* and every shape fits; both lists go into record.json.
#   --transformer-dtype bfloat16  as ref1917.py (whole transformer cast), but the AdaLN linears and the table stay
#                                 float32 and are computed in float32; only their result is cast to bfloat16 for the
#                                 block stack (the tree: transformer_block_minimax_h3.py:297-301 at c1386094baad).
#   --prompt-pictures 0|1         0 (default): text-only prompt, the served recipe (MINIMAX_H3_PROMPT_KEYFRAMES=0): the
#                                 authors' t2va text step (MiniMaxH3TextEncoderStep) after their fl2va resize step; the
#                                 pictures reach the clip only through their VAE rows. 1: the authors' fl2va text step.
#   sizes                         defaults 896x512, 243 frames, workflow fl; --first / --last of any size (the 1344x768
#                                 canvas pictures): the authors' MiniMaxH3ResizeStep brings them to the clip's size.
# Everything else (memory cap, head chunking, block checkpoints, stop file, replay, file formats) is ref1917.py's.
# ---- ref1917.py's own header follows ----
# ref1917.py: task 1917's copy of tt-project/t1542/ref1542.py. Added, all of it off at the defaults:
#   --transformer-dtype bfloat16  the transformer alone is loaded in bf16 (every other part float32, no autocast): the
#                                 pipeline-loader form of what tt-project/t1517/ref1517.py does for Flash (there
#                                 from_pretrained(torch_dtype=bfloat16), here load_components with a per-part dtype, the
#                                 form --replay-only already used). The LightX2V adapter's rows are held in the
#                                 transformer's dtype. The loop's latents stay float32: the transformer casts what it
#                                 is handed at its input projections and the loop takes .float() of what comes back.
#   --stage embeds                text-state.pt -> embeds.pt, a plain float32 tensor [1, n, 5120] (the positive prompt
#                                 embeddings the transformer gets as encoder_hidden_states); loads no model
#   --workflow fl                 plain first + last with no reference: the authors' fl2va (image, last_image), the
#                                 `transformer` partition, their own layout. Start noise in our device tree's order
#                                 (pipeline_minimax_h3.draw_request_latents: one generator of the seed, one draw per
#                                 keyframe, then video, then sound); the log says whether it equals the authors' draw.
#   --lift-min-duration           as ref1517.py: the pipeline's 5 s lower limit is lifted (107 frames)
#   --noise-dir                   fl only: condition.pt, condition2.pt, video.pt, audio.pt made by
#                                 tt-project/t1446/noise1446.py with the tree's own call must equal the draws
"""ref1542.py: the authors' code on CPU in fp32 for the LightX2V clip of ex4 at 1344x768 with both pictures as
references anchored at the clip's own first and last frame, the CPU twin of task 1524's device arm lxr-fl
(/home/smarton/fasth3/data/t1524/lxr-fl): the Diffusers MiniMax-H3 modular pipeline, workflow ref2va, base H3
(transformer_ref), the LightX2V reference adapter as an unmerged PEFT adapter at strength 1, Euler, 4 forwards
(5 sigma points), shifts 12 (video) and 3 (sound), seed 44. From tt-project/t1296/ref1296.py.

The authors' pipeline has no anchored reference (with `references` it ignores `image` and `last_image`), so two
things are ours here and nothing else: (1) the position ids of the packed sequence are rewritten to our tree's
anchored layout (packing_ref2va.build_ref2va_packed_sequence at bb3645e89ac9): each picture's rows take the
target's own grid at the time of the clip's first or last latent frame, and the pictures take no slot on the
shared time axis; (2) the start noise is the device arm's, drawn here from its seeds and checked by sha256
against arm.json. --anchored 0 and --our-noise 0 give the authors' plain-reference clip of its own seed.

Stages (one process each, python -I through harness/bin/fasth3-cpu):
  --stage text    the conditioning (text-state.pt), then exit; the later stages read it
  --stage probe   the one timing run of the feasibility step: loads the pipeline, enters forward 1, times the parts
                  of blocks 1 and 2 at full size and stops; writes probe.json. Its attention output is NOT the
                  model's (most heads are left zero): nothing of it is kept as a result.
  --stage run     the reference run: every forward saved (forwardNN.pt) and replayed on a relaunch, the hidden state
                  saved every few blocks (block-ckpt.pt) so a killed forward resumes, a latent compare against the
                  device's saved stages after each forward (latent-fwdK.json), then decode and export.

One change from the authors' code as it stands, for memory only: torch's CPU scaled_dot_product_attention builds the
whole [1, heads, N, N] matrix (569 GB at 158 frames, twice that through the softmax). Here the same torch function is
called on --head-chunk heads at a time and the results are joined along the head axis; each head's arithmetic is the
same call. A self-check at small size is written to the log, and the probe tries the unchunked call once under the
address-space limit to record that it cannot be allocated.

Memory cap: after the load the process's address space is limited (RLIMIT_AS) so its memory cannot pass --cap-gb:
an allocation over the cap fails in this process instead of pressing on the host.

Downloaded weights are read as safetensors only; .npy stage files of the device with allow_pickle off; text-state.pt,
forwardNN.pt and block-ckpt.pt are this script's own files in its own output folder.
"""
import argparse
import functools
import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=("text", "probe", "run", "embeds"), required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--prompt-file", default="")
ap.add_argument("--model", default="/home/smarton/models/minimax-h3")
ap.add_argument("--v1t", default="", help="R5: v1t.safetensors, the ErosMax finetune in ComfyUI's comfy_pruned layout")
ap.add_argument("--converter", default="",
                help="R5: a copy of the tree's convert_comfy_minimax_h3.py (commit c1386094baad), loaded by path")
ap.add_argument("--prompt-pictures", type=int, choices=(0, 1), default=0,
                help="R5: 0 = text-only prompt (the authors' t2va text step; the served recipe), 1 = their fl2va text "
                     "step with both pictures in the prompt")
ap.add_argument("--seed", type=int, default=44)
ap.add_argument("--height", type=int, default=512)
ap.add_argument("--width", type=int, default=896)
ap.add_argument("--anchored", type=int, default=1, help="1: our tree's anchored position ids for the two pictures")
ap.add_argument("--our-noise", type=int, default=1, help="1: the device arm's start noise, by its seeds")
ap.add_argument("--arm-json", default="", help="the device arm's arm.json: its noise sha256 must match ours")
ap.add_argument("--layout-check", default="", help="position ids of our tree for this request (.pt): must be equal")
ap.add_argument("--num-frames", type=int, default=243, help="the official pipeline takes 120 to 360 (5 to 15 s)")
ap.add_argument("--first", default="", help="first picture, any size (the authors' resize step fits it to the clip)")
ap.add_argument("--last", default="", help="last picture, any size (the authors' resize step fits it to the clip)")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--lx-shift", type=float, default=12.0, help="video shift (the tree's grid for this recipe: 12)")
ap.add_argument("--audio-shift", type=float, default=3.0)
ap.add_argument("--head-chunk", type=int, default=2, help="heads per call of torch's attention function")
ap.add_argument("--cap-gb", type=float, default=220.0, help="memory cap of this process")
ap.add_argument("--device-prefix", default="",
                help="path prefix of the device clip's stage files (…st-), for the start and latent compares")
ap.add_argument("--stop-after-forward", type=int, default=0, help="run: stop when forward K+1 would start")
ap.add_argument("--ckpt-every", type=int, default=5, help="run: save the hidden state every this many blocks")
ap.add_argument("--stop-file", default="", help="run: when this file exists, leave with exit 75 after the next saved state (a block checkpoint or a forward); a relaunch goes on from it")
ap.add_argument("--probe-wall", type=float, default=1080.0, help="probe: seconds after which it writes and exits")
ap.add_argument("--replay-only", action="store_true",
                help="every forward is on disk (a run killed in its decode): the transformer is loaded as stored "
                     "(bf16, half the host memory) and never called; a forward that would be computed ends the run")
ap.add_argument("--transformer-dtype", choices=("float32", "bfloat16"), default="float32",
                help="task 1917: the transformer's number format; every other part stays float32")
ap.add_argument("--workflow", choices=("fl",), default="fl",
                help="R5: only the authors' plain first + last request (fl2va); v1t goes into the `transformer` part")
ap.add_argument("--lift-min-duration", action="store_true",
                help="task 1917, as ref1517.py: lift the official pipeline's 5 s lower limit on the clip length")
ap.add_argument("--noise-dir", default="",
                help="task 1917, fl: noise1446.py's files (the device tree's own call); each must equal our draw")
a = ap.parse_args()
if a.stage != "embeds":  # the embeds stage reads text-state.pt alone; the text stage loads no transformer
    for flag in ("prompt_file", "first", "last") + (() if a.stage == "text" else ("v1t", "converter")):
        if not getattr(a, flag):
            ap.error(f"the following arguments are required: --{flag.replace('_', '-')}")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TZ"] = "America/Los_Angeles"
time.tzset()
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = str(a.threads)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)

import diffusers  # noqa: E402
from diffusers.modular_pipelines import SequentialPipelineBlocks  # noqa: E402
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3Blocks  # noqa: E402
from diffusers.modular_pipelines.minimax_h3 import before_denoise  # noqa: E402
from diffusers.modular_pipelines.modular_pipeline import InsertableDict  # noqa: E402
from safetensors import safe_open  # noqa: E402

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()
GB = 2 ** 30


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


def sha(tensor):
    return hashlib.sha256(tensor.detach().contiguous().float().numpy().tobytes()).hexdigest()


class Stop(BaseException):
    """Ends the pipeline call on purpose (the probe's end, --stop-after-forward)."""


if a.stage == "embeds":
    # task 1917: the positive prompt embeddings as the transformer gets them (denoise.py hands the state's
    # prompt_embeds over as encoder_hidden_states), as a plain tensor any torch can read with weights_only=True.
    source = out / "text-state.pt"
    if not source.exists():
        raise SystemExit(f"{source} is missing: run --stage text first")
    values = torch.load(source, weights_only=False)["values"]
    embeds = values.get("prompt_embeds")
    if not torch.is_tensor(embeds):
        raise SystemExit(f"text-state.pt has no tensor prompt_embeds; its keys: {sorted(values)}")
    stored = f"{tuple(embeds.shape)} {embeds.dtype}"
    embeds = embeds.detach().to("cpu", torch.float32).contiguous().clone()
    if embeds.dim() == 2:
        embeds = embeds[None]
    if embeds.dim() != 3 or embeds.shape[0] != 1 or embeds.shape[2] != 5120:
        raise SystemExit(f"prompt_embeds is {stored}, not [1, n, 5120]")
    tmp = out / "embeds.tmp"
    torch.save(embeds, tmp)
    os.replace(tmp, out / "embeds.pt")
    back = torch.load(out / "embeds.pt", weights_only=True)
    if type(back) is not torch.Tensor or back.dtype != torch.float32 or not torch.equal(back, embeds):
        raise SystemExit("embeds.pt does not read back as the tensor written")
    print(f"embeds.pt: shape {list(back.shape)}, {back.dtype}, sha256 {sha(back)[:16]} (stored in the state as "
          f"{stored}; state keys {sorted(values)})", flush=True)
    sys.exit(0)

prompt = Path(a.prompt_file).read_text()
if a.workflow == "fl":  # task 1917: our device driver hands the first + last request its prompt file stripped
    prompt = prompt.strip()
say(f"stage {a.stage}: diffusers {diffusers.__version__}, torch {torch.__version__}, {a.threads} threads, "
    f"prompt sha256 {hashlib.sha256(prompt.encode()).hexdigest()[:16]} ({len(prompt)} chars), seed {a.seed}, "
    f"{a.width}x{a.height}, {a.num_frames} frames, pictures {a.first} and {a.last}, "
    f"CPUs {sorted(os.sched_getaffinity(0))}, load {os.getloadavg()}")
say(f"task 1917: workflow {a.workflow}, transformer dtype {a.transformer_dtype} (every other part float32, no autocast)"
    f"{', 5 s lower limit lifted' if a.lift_min_duration else ''}")

probe = {"stage": a.stage, "frames": a.num_frames, "threads_default": a.threads, "chunks": [], "blocks": [],
         "skipped": [], "load_start": list(os.getloadavg()), "parallel_info": torch.__config__.parallel_info()[:700]}


def write_probe(**more):
    probe.update(more)
    probe["mem"] = mem()
    probe["load_now"] = list(os.getloadavg())
    probe["seconds"] = round(time.time() - T0, 1)
    tmp = out / "probe.json.tmp"
    tmp.write_text(json.dumps(probe, indent=1) + "\n")
    os.replace(tmp, out / "probe.json")


if a.stage == "probe":
    def out_of_time():
        write_probe(partial="wall limit reached")
        os._exit(4)

    watchdog = threading.Timer(a.probe_wall, out_of_time)
    watchdog.daemon = True
    watchdog.start()

workflow = "ref2va" if a.workflow == "ref2va" else "fl2va"
TNAME = "transformer_ref" if workflow == "ref2va" else "transformer"  # the checkpoint partition this workflow runs
TDTYPE = torch.bfloat16 if a.transformer_dtype == "bfloat16" else torch.float32
if a.lift_min_duration:  # before_denoise.py refuses a clip under components.min_duration (5 s); as ref1517.py
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline  # noqa: E402

    MiniMaxH3ModularPipeline.min_duration = property(lambda self: 0.0)
blocks = MiniMaxH3Blocks().get_workflow(workflow)

# The authors' split (examples/common.py): the text encoder is its own pipeline, run first and freed.
head = InsertableDict()
for name in ("before_encode", "text_encoder"):
    if name in blocks.sub_blocks:
        head[name] = blocks.sub_blocks.pop(name)
if list(head) != ["before_encode", "text_encoder"]:
    raise SystemExit(f"the fl2va workflow's head is {list(head)}, not before_encode + text_encoder: read the blocks")
if not a.prompt_pictures:
    # R5, text-only prompt: the authors' own t2va text step (encoders.py:139-208; it tokenizes the prompt alone and
    # tags every token text) in the place of their fl2va one (encoders.py:211-312, which adds "<Picture i>: " and a
    # vision block per keyframe). Both write prompt_embeds and text_token_tags, and the layout step takes any tags
    # (before_denoise.py:268-372), so the rest of fl2va runs unchanged. before_encode (their resize step) stays.
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3TextEncoderStep  # noqa: E402

    say(f"--prompt-pictures 0: text step {type(head['text_encoder']).__name__} -> MiniMaxH3TextEncoderStep")
    head["text_encoder"] = MiniMaxH3TextEncoderStep()
TEXT_STEP = type(head["text_encoder"]).__name__
conditioner_blocks = SequentialPipelineBlocks.from_blocks_dict(head)
say(f"conditioner blocks {list(head)} (text step {TEXT_STEP}); rest {list(blocks.sub_blocks)}")

load_kwargs = dict(dtype=torch.float32, local_files_only=True, pretrained_model_name_or_path=a.model)


def must_have(p):
    """A component diffusers could not create is left None with only a warning: stop here, not minutes later."""
    missing = [c.name for c in p.blocks.expected_components if getattr(p, c.name, None) is None]
    if missing:
        raise SystemExit(f"components did not load: {missing}; see the diffusers warning above")


call_kwargs = dict(
    prompt=prompt,
    num_frames=a.num_frames,
    generator=torch.Generator().manual_seed(a.seed),
    height=a.height,
    width=a.width,
)
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference  # noqa: E402
from diffusers.utils import load_image  # noqa: E402

pictures = [load_image(a.first), load_image(a.last)]
for path, picture in zip((a.first, a.last), pictures):
    if picture.size != (a.width, a.height) and workflow == "ref2va":  # fl: the authors' own resize takes any size
        raise SystemExit(f"{path} is {picture.size}, not {a.width}x{a.height}")
    say(f"picture {path}: {picture.size}, sha256 {hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]}")
if workflow == "ref2va":
    call_kwargs["references"] = [MiniMaxH3ImageReference(image=picture) for picture in pictures]
else:  # task 1917: the authors' first + last request, handed over as ref1517.py does (image, last_image)
    call_kwargs["image"], call_kwargs["last_image"] = pictures


def own_size_references(p):
    """A picture is encoded at the clip's own size, as the device clip's pictures are."""
    if workflow != "ref2va":  # task 1917: keyframes go through the authors' own resize step, nothing is set
        return
    p.register_to_config(reference_image_short_edge=a.height)
    if p.config.reference_image_short_edge != a.height:
        raise SystemExit("reference_image_short_edge did not take")


# ---- text encoder ----
text_state = out / "text-state.pt"
if a.stage == "text":
    if text_state.exists():
        say(f"{text_state.name} is on disk: nothing to do")
        sys.exit(0)
    t = time.time()
    conditioner = conditioner_blocks.init_pipeline(a.model, components_manager=None)
    own_size_references(conditioner)
    conditioner.load_components(**load_kwargs)
    must_have(conditioner)
    say(f"text encoder loaded in {time.time() - t:.0f}s")
    t = time.time()
    cond_inputs = {p.name for p in conditioner.blocks.inputs if p.name}
    state = conditioner(**{k: v for k, v in call_kwargs.items() if k in cond_inputs and k != "generator"})
    shapes = {k: list(v.shape) for k, v in state.values.items() if torch.is_tensor(v)}
    say(f"conditioned in {time.time() - t:.0f}s; state keys {sorted(state.values)}; tensors {shapes}")
    progress(stage="text", seconds=round(time.time() - t, 1))
    tmp = out / "text-state.tmp"
    torch.save(dict(values=state.values, kwargs_mapping=state.kwargs_mapping), tmp)
    os.replace(tmp, text_state)
    (out / "text.json").write_text(json.dumps(dict(seconds=round(time.time() - T0, 1), shapes=shapes,
                                                   prompt_pictures=a.prompt_pictures, text_step=TEXT_STEP,
                                                   **mem())) + "\n")
    sys.exit(0)

if not text_state.exists():
    raise SystemExit(f"{text_state} is missing: run --stage text first")
from diffusers.modular_pipelines.modular_pipeline import PipelineState  # noqa: E402

state = PipelineState(**torch.load(text_state, weights_only=False))
say(f"conditioning read from {text_state.name}; state keys {sorted(state.values)}")
for key in ("num_frames", "height", "width"):  # task 1917: a text state made for another request is refused
    have = state.values.get(key)
    if isinstance(have, int) and have != getattr(a, key):
        raise SystemExit(f"{text_state.name} was made for {key} {have}, this run asks for {getattr(a, key)}")
# R5: a text state made with the other --prompt-pictures is refused (a shared one comes from the fp32 run's folder).
# The tags: text 1, video 0 (modular_pipeline.py:24-26); the fl2va text step's vision blocks are the non-text ones.
_tags = state.values.get("text_token_tags")
if not torch.is_tensor(_tags):
    raise SystemExit(f"{text_state.name} has no tensor text_token_tags; its keys: {sorted(state.values)}")
TEXT_TAGS = {int(v): int((_tags == v).sum()) for v in _tags.unique()}
if (set(TEXT_TAGS) != {1}) != bool(a.prompt_pictures):
    raise SystemExit(f"{text_state.name} has token tags {TEXT_TAGS} (1 = text): that is not a state of "
                     f"--prompt-pictures {a.prompt_pictures}")


def _picture_size(item):
    if torch.is_tensor(item):
        return ["tensor", *item.shape]
    size = getattr(item, "size", None)
    return list(size) if isinstance(size, tuple) else str(type(item).__name__)


_frames = state.values.get("keyframes")
RESIZE = {"by": "the authors' MiniMaxH3ResizeStep (before_encoder.py:43-162): the first picture is stretched to "
                "width x height with PIL LANCZOS (:138-143), the last is cover-cropped to it with LANCZOS (:144-158); "
                "for pictures of the clip's own aspect both are one plain LANCZOS resize",
          "given": [list(picture.size) for picture in pictures], "clip": [a.width, a.height],
          "keyframes_in_state": ([_picture_size(item) for item in _frames]
                                 if isinstance(_frames, (list, tuple)) else _picture_size(_frames))}
say(f"R5: token tags {TEXT_TAGS} (1 = text), --prompt-pictures {a.prompt_pictures}; pictures given at "
    f"{RESIZE['given']}, keyframes in the state {RESIZE['keyframes_in_state']}")

# ---- attention: torch's own function, some heads at a time when the whole matrix would be too large ----
F = torch.nn.functional
_sdpa = F.scaled_dot_product_attention
BIG = 16 * GB
blk = {"resume_at": -1, "saved": None, "key": None, "t_in": None, "t_out": None}
capped = {}


def probe_attention(query, key, value, attn_mask, kw, part):
    """Probe only: times a few head groups at full size, leaves the other heads zero."""
    heads, per_head = query.shape[1], query.shape[-2] * key.shape[-2] * 4
    filled = torch.zeros(tuple(query.shape[:-1]) + (value.shape[-1],), dtype=query.dtype)
    if "attention" in probe:  # block 2: only its other parts are timed
        return filled
    probe["attention"] = dict(
        heads=heads, rows_query=query.shape[-2], rows_key=key.shape[-2], head_dim=query.shape[-1],
        dtype=str(query.dtype), mask=None if attn_mask is None else list(attn_mask.shape),
        kwargs={k: (v if isinstance(v, (int, float, bool, type(None))) else str(type(v))) for k, v in kw.items()},
        full_matrix_gb=round(heads * per_head / GB, 1), one_head_gb=round(per_head / GB, 2))
    say(f"attention at full size: {probe['attention']}")
    if capped:
        try:
            t = time.time()
            whole = _sdpa(query, key, value, attn_mask=attn_mask, **kw)
            probe["unchunked"] = dict(ran=True, seconds=round(time.time() - t, 1))
            del whole
        except (RuntimeError, MemoryError) as error:
            probe["unchunked"] = dict(ran=False, error=str(error)[:400])
    else:
        probe["unchunked"] = dict(ran=False, error="not tried: no address-space limit set")
    say(f"unchunked call: {probe['unchunked']}")
    at = 0
    for threads, width in ((4, 2), (4, 2), (4, 2), (4, 4), (8, 2), (8, 2), (8, 4)):
        room = a.cap_gb * GB - status_kb("VmRSS") * 1024
        if at + width > heads or 2 * width * per_head > 0.85 * room:
            probe["skipped"].append(dict(threads=threads, heads=width, why="over the room left under the cap"))
            continue
        torch.set_num_threads(threads)
        reset_hwm()
        rss0 = mem()["rss_gb"]
        t = time.time()
        got = part(at, at + width)
        seconds = time.time() - t
        filled[:, at:at + width] = got
        del got
        probe["chunks"].append(dict(threads=threads, heads=width, seconds=round(seconds, 2), rss_before_gb=rss0,
                                    hwm_gb=mem()["hwm_gb"], load1=round(os.getloadavg()[0], 1)))
        say(f"probe chunk: {probe['chunks'][-1]}")
        at += width
        write_probe(partial="in block 1")
    torch.set_num_threads(4)
    return filled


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
    if a.stage == "probe":
        result = probe_attention(query, key, value, attn_mask, kw, part)
    else:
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
    row["output_abs_mean"] = float(whole.abs().mean())
    return row


F.scaled_dot_product_attention = sdpa

# ---- the rest: transformer, VAEs ----
t = time.time()
pipe = blocks.init_pipeline(a.model, components_manager=None)
own_size_references(pipe)
if a.replay_only:
    # The loop keeps its latents in fp32 whatever the transformer holds (before_denoise.py), so a replayed run is
    # the same arithmetic as the run that wrote the forwards; the transformer here only fills its place.
    if not (out / "forward00.pt").exists():
        raise SystemExit("--replay-only: no forward on disk")
    pipe.load_components(**dict(load_kwargs, dtype={TNAME: torch.bfloat16, "default": torch.float32}))
elif a.transformer_dtype == "bfloat16":
    # task 1917: the transformer alone in bf16, every other part float32 (ref1517.py's bfloat16 option for Flash)
    pipe.load_components(**dict(load_kwargs, dtype={TNAME: torch.bfloat16, "default": torch.float32}))
    if next(getattr(pipe, TNAME).parameters()).dtype != torch.bfloat16:
        # this loader gave fp32 whatever the per-part dtype said (run of 15:03 PST 12-14): cast the whole transformer,
        # which is what torch_dtype=bfloat16 does at load (stored bf16 back to bf16 is exact, stored fp32 is rounded)
        getattr(pipe, TNAME).to(torch.bfloat16)
        say(f"task 1917: {TNAME} came back fp32 from the loader; cast whole to bfloat16 after the load")
else:
    pipe.load_components(**load_kwargs)
must_have(pipe)
transformer = getattr(pipe, TNAME)
if not a.replay_only and next(transformer.parameters()).dtype != TDTYPE:
    raise SystemExit(f"the transformer loaded as {next(transformer.parameters()).dtype}, not {a.transformer_dtype}")
load_seconds = time.time() - t
say(f"components loaded in {load_seconds:.0f}s; transformer dtype {next(transformer.parameters()).dtype}, "
    f"{sum(p.numel() for p in transformer.parameters()) / 1e9:.2f} B parameters")

# ---- R5: v1t (ErosMax, ComfyUI "comfy_pruned" layout) into the authors' transformer; no adapter ----
import importlib.util  # noqa: E402
import struct  # noqa: E402


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for piece in iter(lambda: fh.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def load_converter(path):
    spec = importlib.util.spec_from_file_location("convert_comfy_minimax_h3", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def safetensors_header(path):
    """Names, shapes and dtypes without a tensor: 8 bytes of length, then JSON."""
    with open(path, "rb") as fh:
        (size,) = struct.unpack("<Q", fh.read(8))
        if size > 100 * 2 ** 20:
            raise SystemExit(f"{path}: a header of {size} bytes: not a safetensors file")
        return json.loads(fh.read(size))


def is_adaln_weight(name):
    return name.endswith(".adaln_proj.linear.weight") or name == "norm_out.linear.weight"


class RawTime(torch.nn.Module):
    """In place of time_proj (the 256-wide sinusoid, transformer_minimax_h3.py:641): the timesteps as they come."""

    def forward(self, timestep):
        return timestep.float()


class CurveTime(torch.nn.Module):
    """In place of time_embedder (transformer_minimax_h3.py:642): the file's table at the timesteps, [n, R] float32.
    The lookup is the tree's own function (ComfyUI's linear interpolation). The curve is kept for the AdaLN linears."""

    def __init__(self, conv, table, stash):
        super().__init__()
        self.conv, self.stash = conv, stash
        self.register_buffer("table", table.float(), persistent=False)

    def forward(self, t):
        if self.stash.get("refuse"):
            raise RuntimeError(self.stash["refuse"])
        t = t.float()
        if t.dim() != 1 or not bool(((t >= 0) & (t <= 1)).all()):
            raise RuntimeError(f"timesteps {t.tolist() if t.numel() < 9 else tuple(t.shape)}: the lookup wants a 1-D "
                               "list of t = 1 - sigma in [0, 1]; the authors' forward did not hand that over")
        curve = self.conv.adaln_curve_embedding(self.table, t)
        self.stash.update(curve=curve, silu=F.silu(curve))
        self.stash["calls"].append({"t": [float(v) for v in t], "adaln_linears_called": 0})
        return curve


class CurveLinear(torch.nn.Linear):
    """An AdaLN linear of a pruned file: R inputs, float32. The authors' AdaLN modules hand it silu(temb) (:129, :152);
    a pruned file wants the curve itself, so this checks that its input IS silu(this forward's curve) and applies itself
    to the curve, in float32. Only the result is cast to the block stack's dtype (the tree does the same typecast)."""

    stash = None
    out_dtype = torch.float32

    def forward(self, x):
        curve = self.stash.get("curve")
        if curve is None:
            raise RuntimeError("an AdaLN linear was called before the time embedder")
        if x.shape != curve.shape or not torch.equal(x.float(), self.stash["silu"]):
            raise RuntimeError(f"AdaLN input {tuple(x.shape)} is not silu(curve {tuple(curve.shape)}) of this forward: "
                               "the authors' forward is not the one this patch was written against")
        self.stash["calls"][-1]["adaln_linears_called"] += 1
        return F.linear(curve, self.weight, self.bias).to(self.out_dtype)


t = time.time()
conv = load_converter(a.converter)
conv_sha = file_sha(a.converter)
header = safetensors_header(a.v1t)
file_meta = header.pop("__metadata__", None) or {}
file_dtypes = {}
for row in header.values():
    file_dtypes[row["dtype"]] = file_dtypes.get(row["dtype"], 0) + 1
if not conv.is_comfy_layout(header) or not conv.is_pruned_layout(header):
    raise SystemExit(f"{a.v1t} is not a ComfyUI pruned file (no video_patch_proj.weight or no {conv.CURVE_TABLE_KEY})")
if conv.pdd_contract(file_meta) is not None:
    raise SystemExit(f"{a.v1t} carries a PDD sampling contract (per-step output heads): this rig does not serve it")
want = conv.map_comfy_shapes({key: row["shape"] for key, row in header.items()})
table_shape = want.pop(conv.CURVE_TABLE_KEY)
table_dtype = header[conv.CURVE_TABLE_KEY]["dtype"]
if len(table_shape) != 2:
    raise SystemExit(f"{conv.CURVE_TABLE_KEY} is {table_shape}, not [grid, R]")
CURVE = int(table_shape[1])
base_dtypes = sorted({str(p.dtype) for p in transformer.parameters()})
if not a.replay_only and TDTYPE == torch.float32 and base_dtypes != ["torch.float32"]:  # before the 40 GB are read
    raise SystemExit(f"the base transformer holds parameters in {base_dtypes}: a float32 run wants float32 alone")
have ={name: list(tensor.shape) for name, tensor in transformer.state_dict().items()}
unexpected = sorted(set(want) - set(have))
missing = sorted(set(have) - set(want))
misfit = []
for name in sorted(set(want) & set(have)):
    if is_adaln_weight(name):  # the one planned difference: R inputs in the file, 2688 in the authors' model
        fits = len(want[name]) == 2 and want[name][0] == have[name][0] and want[name][1] == CURVE
    else:
        fits = want[name] == have[name]
    if not fits:
        misfit.append((name, want[name], have[name]))
adaln_names = sorted(name[: -len(".weight")] for name in want if is_adaln_weight(name))
adaln_file_dtypes = sorted({row["dtype"] for key, row in header.items()
                            if is_adaln_weight(conv.comfy_key_to_diffusers(key))})
v1t = dict(path=a.v1t, bytes=os.path.getsize(a.v1t), tensors_in_file=len(header), file_dtypes=file_dtypes,
           file_metadata={k: str(v)[:200] for k, v in file_meta.items()}, table_shape=table_shape,
           table_file_dtype=table_dtype, adaln_file_dtypes=adaln_file_dtypes, names_after_the_map=len(want),
           matched=len(set(want) & set(have)), unexpected_keys=unexpected, missing_keys=missing,
           shape_misfits=[list(row) for row in misfit], adaln_linears=len(adaln_names), converter=a.converter,
           converter_sha256=conv_sha)
say(f"v1t header: {len(header)} tensors, dtypes {file_dtypes}, table {table_shape} {table_dtype}; after the tree's "
    f"map {len(want)} names: matched {v1t['matched']}, unexpected {len(unexpected)} {unexpected[:6]}, missing "
    f"{len(missing)} {missing[:6]}, {len(adaln_names)} AdaLN linears of {CURVE} inputs, other shape misfits "
    f"{len(misfit)} {misfit[:4]}")
(out / "v1t-keys.json").write_text(json.dumps(v1t, indent=1) + "\n")
if unexpected or misfit or [name for name in missing if not name.startswith("time_embedder.")] or not adaln_names:
    raise SystemExit(f"v1t does not fit the authors' transformer: {len(unexpected)} unexpected keys {unexpected[:6]}, "
                     f"missing beside the time embedder "
                     f"{[name for name in missing if not name.startswith('time_embedder.')][:6]}, shape misfits "
                     f"{misfit[:6]}, {len(adaln_names)} AdaLN linears; the full lists are in {out / 'v1t-keys.json'}")
for name in ("time_proj", "time_embedder"):
    if not isinstance(getattr(transformer, name, None), torch.nn.Module):
        raise SystemExit(f"the authors' transformer has no module {name}: read its forward, this patch does not fit")

# the swap: every AdaLN linear an R-input float32 one; the time path the table lookup
stash = {"calls": []}
if a.replay_only:
    stash["refuse"] = "--replay-only: v1t's weights were not copied in, the transformer must not be called"
modules = dict(transformer.named_modules())
for name in adaln_names:
    old = modules.get(name)
    if not isinstance(old, torch.nn.Linear) or old.bias is None:
        raise SystemExit(f"{name} is no Linear with a bias in the authors' model")
    new = CurveLinear(CURVE, old.out_features, bias=True, dtype=torch.float32)
    new.requires_grad_(False)
    new.stash, new.out_dtype = stash, (torch.bfloat16 if a.replay_only else TDTYPE)
    parent, _, leaf = name.rpartition(".")
    setattr(modules[parent] if parent else transformer, leaf, new)
del modules, old, new
gc.collect()
with safe_open(a.v1t, framework="pt", device="cpu") as handle:
    table = handle.get_tensor(conv.CURVE_TABLE_KEY).float().clone()
    if list(table.shape) != table_shape or not bool(torch.isfinite(table).all()):
        raise SystemExit(f"{conv.CURVE_TABLE_KEY}: read as {list(table.shape)}, or not finite")
    transformer.time_proj = RawTime()
    transformer.time_embedder = CurveTime(conv, table, stash)
    target = transformer.state_dict()  # the parameters' own storage
    if set(target) != set(want):
        raise SystemExit(f"after the swap the model's names and the file's differ: {sorted(set(target) ^ set(want))[:6]}")
    filled, narrowed = set(), 0
    for n, key in enumerate(() if a.replay_only else sorted(handle.keys())):
        # one tensor at a time through the tree's map (names, the q/k/v split, fc1's [gate; value] -> [value; gate])
        mapped = conv.convert_comfy_state_dict({key: handle.get_tensor(key)})
        for name in list(mapped):
            tensor = mapped.pop(name)
            if name == conv.CURVE_TABLE_KEY:
                continue
            dest = target[name]
            if dest.shape != tensor.shape:
                raise SystemExit(f"{name}: the file has {tuple(tensor.shape)}, the model {tuple(dest.shape)}")
            narrowed += int(tensor.dtype == torch.float32 and dest.dtype == torch.bfloat16)
            dest.copy_(tensor)
            filled.add(name)
            tensor = None
        if n % 100 == 99:
            say(f"v1t: {n + 1} of {len(header)} tensors copied in")
    left = sorted(set(target) - filled)
    if left and not a.replay_only:
        raise SystemExit(f"{len(left)} tensors of the model got nothing from v1t, e.g. {left[:6]}")
    del target
gc.collect()
adaln_dtypes = sorted({str(p.dtype) for m in transformer.modules() if isinstance(m, CurveLinear)
                       for p in m.parameters()})
param_dtypes = {}
for p in transformer.parameters():
    param_dtypes[str(p.dtype)] = param_dtypes.get(str(p.dtype), 0) + p.numel()
if adaln_dtypes != ["torch.float32"] or transformer.time_embedder.table.dtype != torch.float32:
    raise SystemExit(f"the AdaLN linears are {adaln_dtypes}, the table {transformer.time_embedder.table.dtype}: "
                     "both must be float32")
# Every other parameter is in --transformer-dtype. ref1917.py's bfloat16 run casts the whole transformer (its lines
# 437-445), the in and out projections too; should a loader keep the authors' float32 parts (_keep_in_fp32_modules:
# transformer_minimax_h3.py:444-451) in float32, that is let through and written down, anything else stops the run.
curve_ids = {id(p) for m in transformer.modules() if isinstance(m, CurveLinear) for p in m.parameters()}
keep_fp32 = tuple(getattr(transformer, "_keep_in_fp32_modules", None) or ())
dtypes_by_part = {}
stray = []
for name, p in transformer.named_parameters():
    if id(p) in curve_ids:
        continue
    part = name.split(".")[0]
    dtypes_by_part.setdefault(part, set()).add(str(p.dtype))
    if p.dtype != TDTYPE and not (p.dtype == torch.float32 and part in keep_fp32):
        stray.append(name)
dtypes_by_part = {part: sorted(found) for part, found in dtypes_by_part.items()}
if stray and not a.replay_only:
    raise SystemExit(f"{len(stray)} parameters are not {TDTYPE}, e.g. {stray[:4]}; by part: {dtypes_by_part}")
v1t.update(
    dtypes_by_part_without_adaln=dtypes_by_part, base_dtypes_before_v1t=base_dtypes,
    tensors_copied=len(filled), weights_copied=not a.replay_only, float32_tensors_rounded_to_bfloat16=narrowed,
    table_sha256=sha(table), load_seconds=round(time.time() - t, 1),
    time_path="time_proj -> RawTime (the timesteps as they come: t = 1 - sigma in [0, 1], 1 = clean, scale 1); "
              "time_embedder -> CurveTime (convert_comfy_minimax_h3.adaln_curve_embedding of adaln_t_table, linear "
              "interpolation, float32); AdaLN linears -> CurveLinear (applied to the curve itself, no SiLU, after "
              "checking that the authors' input is silu(curve))",
    adaln_fp32=f"the {len(adaln_names)} AdaLN linears and the table are held and computed in float32 whatever "
               f"--transformer-dtype says; their result is cast to {a.transformer_dtype} for the block stack",
)
pipe.scheduler.set_shift(a.lx_shift)
pipe.audio_scheduler.set_shift(a.audio_shift)
call_kwargs["num_inference_steps"] = 5
say(f"v1t in: {len(filled)} tensors copied in {v1t['load_seconds']:.0f}s, {len(adaln_names)} AdaLN linears "
    f"{adaln_dtypes} of {CURVE} inputs, table {table_shape} float32 sha256 {v1t['table_sha256'][:16]}; video shift "
    f"{pipe.scheduler.shift}, audio shift {pipe.audio_scheduler.shift}, 5 sigma points")
recipe = dict(model="v1t (ErosMax, comfy_pruned)", adapter=None, video_shift=float(pipe.scheduler.shift),
              audio_shift=float(pipe.audio_scheduler.shift), steps_passed=5, prompt_pictures=a.prompt_pictures)
say(f"task 1917: transformer {TNAME} asked for in {a.transformer_dtype}; parameters by dtype {param_dtypes}; "
    f"{v1t['adaln_fp32']}; other parts float32")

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
capped.update(limit_gb=round((vm + room) / GB, 1), vmsize_gb=round(vm / GB, 1), rss_after_load_gb=round(rss / GB, 1),
              room_gb=round(room / GB, 1))
say(f"address space limited: {capped}")
probe.update(capped=capped, selfcheck=check, load_seconds=round(load_seconds, 1),
             transformer_parameters_b=round(sum(p.numel() for p in transformer.parameters()) / 1e9, 3))

# ---- recorders ----
draws = []
_randn = before_denoise.randn_tensor


sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's folder out
import anchor1542  # noqa: E402


class TreeNoise:
    """task 1917, first + last: our device tree's draws (pipeline_minimax_h3.draw_request_latents and
    conditioning.keyframe_condition_noise): one generator of the seed; one draw per keyframe at its own latent shape
    (1, C, 1, H, W) in order, then the video (1, C, T, H, W), then the sound (rows, channels), all float32."""

    def __init__(self, seed):
        self.generator = torch.Generator().manual_seed(seed)

    def draw(self, name, shape):
        return torch.randn(tuple(shape), generator=self.generator, dtype=torch.float32)


if workflow == "ref2va":
    ORDER = anchor1542.ORDER
    our_noise = anchor1542.OurNoise(a.seed)
else:
    ORDER = ("condition", "condition2", "video", "audio")
    our_noise = TreeNoise(a.seed)
noise_checks = {}
our_sha = {}


def check_our_noise():
    """The patchified rows against the device arm's record; called once all four draws are in."""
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
    name = ORDER[len(draws)] if len(draws) < len(ORDER) else f"draw{len(draws) + 1}"
    if a.our_noise:
        if name not in ORDER:
            raise SystemExit(f"a fifth noise draw of shape {tuple(value.shape)}: not the request this script knows")
        ours = our_noise.draw(name, value.shape)
        if ours.shape != value.shape or ours.dtype != value.dtype:
            raise SystemExit(f"{name}: our draw {tuple(ours.shape)} {ours.dtype}, theirs {tuple(value.shape)} {value.dtype}")
        if workflow != "ref2va":
            # the name is only the draw's place in the order: the shape must be that stream's (a keyframe is one
            # latent frame, the video more than one, the sound is rows), else the order is not the one assumed
            kind = "audio" if value.dim() == 2 else "video" if value.dim() == 5 and value.shape[2] > 1 else \
                "condition" if value.dim() == 5 and value.shape[2] == 1 else "unknown"
            if kind != name.rstrip("2"):
                raise SystemExit(f"noise draw {len(draws) + 1} has shape {tuple(value.shape)} ({kind}), not {name}'s: "
                                 "the authors' draw order is not keyframe, keyframe, video, sound")
            noise_checks[name] = dict(equals_authors_draw=bool(torch.equal(ours, value)))
            if a.noise_dir:
                given = torch.load(Path(a.noise_dir) / f"{name}.pt", weights_only=True)
                if given.numel() != ours.numel() or not torch.equal(given.flatten().to(ours.dtype), ours.flatten()):
                    raise SystemExit(f"--noise-dir: {name}.pt {tuple(given.shape)} is not our draw of seed {a.seed} "
                                     f"for shape {tuple(ours.shape)}")
                noise_checks[name].update(equals_tree_file=True, tree_file_shape=list(given.shape))
            say(f"noise {name}: drawn in our tree's order: {noise_checks[name]}")
        value = ours.to(value.device)
    draws.append(value.detach().clone())
    if a.our_noise and len(draws) == len(ORDER):
        check_our_noise()
    torch.save(value.detach().clone(), out / f"noise-{name}.pt")
    say(f"noise draw {len(draws)} ({name}): shape {tuple(value.shape)}, sha256 {sha(value)[:16]}")
    return value


before_denoise.randn_tensor = recording_randn

# ---- our tree's anchored layout on the authors' packed sequence ----
layout = {}
_Layout = before_denoise.MiniMaxH3Ref2VAPrepareLayoutStep
_build = _Layout.build_ref2va_packed_sequence


def anchored_build(text_token_tags, references, condition_latents, audio_condition_latents, num_latent_frames,
                   latent_height, latent_width, num_audio_latents, patch_size, audio_channels, audio_tag, video_tag):
    packed = _build(text_token_tags, references, condition_latents, audio_condition_latents, num_latent_frames,
                    latent_height, latent_width, num_audio_latents, patch_size, audio_channels, audio_tag, video_tag)
    position_ids, token_tags, video_indices, audio_indices, text_indices, picture_rows, reference_audio_rows = packed
    theirs = position_ids.clone()
    layout.update(anchor1542.anchor_position_ids(
        before_denoise, position_ids, num_text=int(text_token_tags.shape[0]), picture_rows=picture_rows,
        reference_audio_rows=reference_audio_rows, num_latent_frames=num_latent_frames, latent_height=latent_height,
        latent_width=latent_width, num_audio_latents=num_audio_latents, patch_size=patch_size,
        audio_channels=audio_channels))
    say(f"anchored layout: {layout}")
    torch.save(dict(position_ids=position_ids.clone(), theirs=theirs, token_tags=token_tags.clone()),
               out / "layout.pt")
    if a.layout_check:
        layout["equals_tree"] = anchor1542.check_against_tree(a.layout_check, position_ids, video_indices,
                                                              audio_indices, token_tags)
        say("the position ids, the row indices and the tags equal our tree's, by tensor")
    return position_ids, token_tags, video_indices, audio_indices, text_indices, picture_rows, reference_audio_rows


if a.anchored and workflow == "ref2va":
    _Layout.build_ref2va_packed_sequence = staticmethod(anchored_build)


def device_stage(name):
    path = f"{a.device_prefix}{name}.npy"
    if not a.device_prefix or not os.path.exists(path):
        return None
    return torch.from_numpy(np.load(path, allow_pickle=False)).float()


def pcc(x, y):
    x, y = x.double().flatten(), y.double().flatten()
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (x.norm() * y.norm()).clamp_min(1e-30))


def rel_l2(cpu, device):
    return float((cpu.double() - device.double()).norm() / cpu.double().norm().clamp_min(1e-30))


def video_rows():
    v = draws[2]
    if v.dim() != 5 or v.shape[2] < 2:
        raise SystemExit(f"draw 3 is not the video noise: {tuple(v.shape)}")
    return v.shape[2] * (v.shape[3] // 2) * (v.shape[4] // 2)


def sigmas():
    return [float(s) for s in pipe.scheduler.sigmas]


def compare_start(kwargs):
    """Forward 1's input against the device clip's rows as they enter its denoise (pictures' rows first)."""
    x, xa = kwargs["hidden_states"][0].float(), kwargs["audio_hidden_states"][0].float()
    n = video_rows()
    row = dict(cpu_rows=list(x.shape), cpu_audio_rows=list(xa.shape), video_rows=n, picture_rows=x.shape[0] - n,
               video_sigmas=sigmas(), audio_sigmas=[float(s) for s in pipe.audio_scheduler.sigmas],
               timestep=None if kwargs.get("timestep") is None else kwargs["timestep"].flatten().tolist()[:6])
    d, da = device_stage("in-video"), device_stage("in-audio")
    if d is None:
        row["device"] = "no stage files"
        return row
    row["device_rows"] = list(d.shape)
    if tuple(d.shape) == tuple(x.shape):
        nc = x.shape[0] - n
        row.update(start_noise_equal=bool(torch.equal(x[nc:], d[nc:])),
                   start_noise_max_abs_diff=float((x[nc:] - d[nc:]).abs().max()),
                   start_noise_pcc=pcc(x[nc:], d[nc:]), pictures_pcc=pcc(x[:nc], d[:nc]),
                   pictures_rel_l2=rel_l2(x[:nc], d[:nc]),
                   pictures_max_abs_diff=float((x[:nc] - d[:nc]).abs().max()))
    if da is not None:
        da = da.reshape(-1, da.shape[-1])
        row["device_audio_rows"] = list(da.shape)
        if tuple(da.shape) == tuple(xa.shape):
            row.update(audio_max_abs_diff=float((xa - da).abs().max()), audio_pcc=pcc(xa, da))
    return row


def latent_compare(k, x_in, x_out, how):
    """After forward k: the clean-latent estimate of both sides, by RULE-CPU.txt's latent reading."""
    d_in = device_stage("in-video") if k == 1 else device_stage(f"fwd{k - 1}-video")
    d_out = device_stage(f"fwd{k}-video")
    if d_in is None or d_out is None:
        return None
    n = x_in.shape[0]
    d_in, d_out = d_in[-n:], d_out[-n:]
    if d_in.shape != x_in.shape or d_out.shape != x_out.shape:
        return dict(forward=k, error=f"shapes: cpu {list(x_in.shape)}, device {list(d_in.shape)} {list(d_out.shape)}")
    s = sigmas()
    f = s[k - 1] / (s[k - 1] - s[k])
    c0, d0 = x_in + (x_out - x_in) * f, d_in + (d_out - d_in) * f
    cm, dm = c0.double().mean(0), d0.double().mean(0)
    scale = float(cm.abs().mean())
    ratio = float((cm - dm).abs().mean()) / max(scale, 1e-30)
    row = dict(forward=k, how=how, sigma_in=s[k - 1], sigma_out=s[k], rel_l2=rel_l2(c0, d0), pcc=pcc(c0, d0),
               channel_mean_diff_ratio=ratio, channel_mean_abs_cpu=scale,
               mean_cpu=float(c0.mean()), mean_device=float(d0.mean()), std_cpu=float(c0.std()),
               std_device=float(d0.std()), x_out_rel_l2=rel_l2(x_out, d_out), x_out_pcc=pcc(x_out, d_out),
               x_in_rel_l2=rel_l2(x_in, d_in),
               channel_mean_cpu=[round(float(v), 5) for v in cm], channel_mean_device=[round(float(v), 5) for v in dm])
    per = n // draws[2].shape[2]
    row["frame_pcc"] = [round(pcc(c0[i:i + per], d0[i:i + per]), 4) for i in range(0, n, per)]
    if row["pcc"] >= 0.99 and row["rel_l2"] <= 0.15 and ratio <= 0.25:
        row["word"] = "SAME FORWARD"
    elif row["pcc"] < 0.95 or ratio > 0.5:
        row["word"] = "DIFFERENT"
    else:
        row["word"] = "close, not equal"
    (out / f"latent-fwd{k}.json").write_text(json.dumps(row, indent=1) + "\n")
    say(f"latent compare after forward {k}: {row['word']}; PCC {row['pcc']:.5f}, rel L2 {row['rel_l2']:.4f}, "
        f"channel means differ by {ratio:.3f} of the CPU's mean absolute channel mean")
    return row


forward = {"n": 0, "t": 0.0, "last": ""}


def leave_if_asked(where):
    """The box's guard or an owner asked us to leave (--stop-file): the state after `where` is saved, exit 75."""
    if a.stop_file and os.path.exists(a.stop_file):
        say(f"the stop file is here: leaving after {where}; a relaunch goes on from the saved state")
        sys.stdout.flush()
        os._exit(75)
xs, vs = {}, {}
T_CALL = [0.0]


def status_line(text):
    forward["last"] = text
    tmp = out / "status.tmp"
    tmp.write_text(text + "\n")
    os.replace(tmp, out / "status.txt")


def before_forward(module, args, kwargs):
    i = forward["n"]
    forward["t"] = time.time()
    n = video_rows()
    xs[i] = kwargs["hidden_states"][0].float()[-n:].clone()
    if i == 0:
        start = compare_start(kwargs)
        (out / "start.json").write_text(json.dumps(start, indent=1) + "\n")
        say(f"forward 1's input against the device's: {start}")
        probe.update(start=start, prepare_seconds=round(time.time() - T_CALL[0], 1))
        if a.stage == "run" and start.get("start_noise_max_abs_diff", 0.0) > 0.05:
            raise SystemExit("the start noise differs from the device clip's: stopped before forward 1")
    elif not (out / f"latent-fwd{i}.json").exists():
        row = latent_compare(i, xs[i - 1], xs[i], "x after the loop's own step")
        if row and "word" in row:
            forward["compare"] = f"forward {i} against the device: {row['word']} (PCC {row['pcc']:.4f}, rel L2 {row['rel_l2']:.3f})"
    if a.stage == "run" and i >= 1:
        leave_if_asked(f"forward {i}")
    if a.stage == "run" and a.stop_after_forward and i >= a.stop_after_forward:
        raise Stop(f"stopped after forward {i}")


def after_forward(module, args, kwargs, output):
    seconds = time.time() - forward["t"]
    i = forward["n"]
    forward["n"] += 1
    timestep = kwargs.get("timestep")
    vs[i] = output[0][0].float()[-xs[i].shape[0]:].clone()
    total = len(sigmas()) - 1
    if i == total - 1 and i >= 1 and not (out / f"latent-fwd{total}.json").exists():
        # the loop's last step is not seen by a later forward: its factor is read off the step before it
        s = sigmas()
        dx, v = (xs[i] - xs[i - 1]).double(), vs[i - 1].double()
        c = float((dx * v).sum() / (v * v).sum()) / (s[i] - s[i - 1])
        residual = float((dx - c * (s[i] - s[i - 1]) * v).norm() / dx.norm().clamp_min(1e-30))
        final = xs[i] + c * (s[i + 1] - s[i]) * vs[i]
        torch.save(final, out / "final-latent-video.pt")
        row = latent_compare(total, xs[i], final, f"x after the last step, rebuilt with the step factor {c:.5f} "
                                                  f"fitted on the step before it (residual {residual:.2e})")
        if row and "word" in row:
            forward["compare"] = f"forward {total} against the device: {row['word']} (PCC {row['pcc']:.4f}, rel L2 {row['rel_l2']:.3f})"
    if forward.pop("replayed", False):
        say(f"forward {i + 1}: read back from forward{i:02d}.pt (its input equals the loop's)")
        return
    tmp = out / f"forward{i:02d}.tmp"
    torch.save(
        {
            "x": kwargs["hidden_states"].detach().float().clone(),
            "xa": kwargs["audio_hidden_states"].detach().float().clone(),
            "timestep": None if timestep is None else timestep.detach().float().clone(),
            "v": output[0].detach().float().clone(),
            "va": output[1].detach().float().clone(),
            "seconds": seconds,
            "resumed_after_block": blk["resume_at"] + 1,
        },
        tmp,
    )
    os.replace(tmp, out / f"forward{i:02d}.pt")
    say(f"forward {i + 1}: {seconds / 60:.2f} min; timesteps {None if timestep is None else timestep.tolist()}; "
        f"x {tuple(kwargs['hidden_states'].shape)} std {float(kwargs['hidden_states'].float().std()):.4f}")
    progress(stage="forward", index=i + 1, seconds=round(seconds, 1), resumed_after_block=blk["resume_at"] + 1)
    status_line(f"{a.num_frames} frames: forward {i + 1} of {total} done; {forward.get('compare', '')}")


# ---- the blocks: timing, a heartbeat and the saved hidden state ----
CKPT = out / "block-ckpt.pt"
tb = list(transformer.transformer_blocks)


def wrap_block(index, original):
    def block_forward(hidden_states, *args, **kwargs):
        if a.stage == "probe":
            if index >= 2:
                raise Stop("probe: the parts of two blocks are timed")
            if index == 0:
                probe.update(rows_sequence=hidden_states.shape[1], pre_blocks_seconds=round(time.time() - forward["t"], 1))
            torch.set_num_threads(4 if index == 0 else 8)
        if blk["resume_at"] > index:
            return hidden_states
        if blk["resume_at"] == index:
            kept, blk["saved"] = blk["saved"], None
            return kept.to(hidden_states.dtype)
        blk["t_in"] = blk["t_out"] = None
        reset_hwm()
        t = time.time()
        result = original(hidden_states, *args, **kwargs)
        end = time.time()
        row = dict(stage="block", forward=forward["n"] + 1, block=index + 1, seconds=round(end - t, 1),
                   threads=torch.get_num_threads(), load1=round(os.getloadavg()[0], 1), **mem())
        if blk["t_in"] and blk["t_out"]:
            row.update(pre_s=round(blk["t_in"] - t, 1), attention_s=round(blk["t_out"] - blk["t_in"], 1),
                       post_s=round(end - blk["t_out"], 1))
        progress(**row)
        if a.stage == "probe":
            probe["blocks"].append(row)
            write_probe(partial=f"after block {index + 1}")
        if a.stage == "probe" or index == 0 or (index + 1) % 5 == 0:
            say(f"forward {forward['n'] + 1} block {index + 1} of {len(tb)}: {row}")
        total = len(sigmas()) - 1
        status_line(f"{a.num_frames} frames: forward {forward['n'] + 1} of {total}, block {index + 1} of {len(tb)} "
                    f"({row['seconds']:.0f} s, peak {row['hwm_gb']} GB); {forward.get('compare', '')}")
        if a.stage == "run" and (index + 1) % a.ckpt_every == 0 and index + 1 < len(tb):
            tmp = out / "block-ckpt.tmp"
            torch.save({"forward": forward["n"], "key": blk["key"], "index": index,
                        "h": result.detach().float().clone()}, tmp)
            os.replace(tmp, CKPT)
            leave_if_asked(f"forward {forward['n'] + 1}, block {index + 1}")
        return result

    return block_forward


for index, block in enumerate(tb):
    block.forward = wrap_block(index, block.forward)

_forward = transformer.forward


@functools.wraps(_forward)  # the official loop reads the layout arguments off forward's signature
def forward_or_replay(*args, **kwargs):
    saved = out / f"forward{forward['n']:02d}.pt"
    if saved.exists():
        kept = torch.load(saved)
        hd, ad = kwargs["hidden_states"].dtype, kwargs["audio_hidden_states"].dtype  # as ref1517.py: rounded to the loop's dtype
        if torch.equal(kept["x"].to(hd).float(), kwargs["hidden_states"].float()) and torch.equal(
            kept["xa"].to(ad).float(), kwargs["audio_hidden_states"].float()
        ):
            forward["replayed"] = True
            return kept["v"].to(kwargs["hidden_states"].dtype), kept["va"].to(kwargs["audio_hidden_states"].dtype)
        if a.replay_only:
            raise SystemExit(f"--replay-only: {saved.name} is on disk but its input differs from the loop's")
        say(f"{saved.name} is on disk but its input differs from the loop's: computed again")
    if a.replay_only:
        raise SystemExit(f"--replay-only: {saved.name} is not on disk")
    blk.update(resume_at=-1, saved=None, key=sha(kwargs["hidden_states"]) + sha(kwargs["audio_hidden_states"]))
    if a.stage == "run" and CKPT.exists():
        kept = torch.load(CKPT)
        if kept["forward"] == forward["n"] and kept["key"] == blk["key"]:
            blk.update(resume_at=int(kept["index"]), saved=kept["h"])
            say(f"forward {forward['n'] + 1}: goes on after block {kept['index'] + 1} from {CKPT.name}")
        del kept
    return _forward(*args, **kwargs)


transformer.forward = forward_or_replay
transformer.register_forward_pre_hook(before_forward, with_kwargs=True)
transformer.register_forward_hook(after_forward, with_kwargs=True)

# ---- the call, as examples/common.py makes it ----
rest_inputs = {p.name for p in pipe.blocks.inputs if p.name}
rest_kwargs = {k: v for k, v in call_kwargs.items() if k in rest_inputs and k not in state.values}
say(f"call: {sorted(rest_kwargs)}; recipe {recipe}; head groups of {a.head_chunk}")
t = T_CALL[0] = time.time()
results = None
try:
    results = pipe(state=state, output=["videos", "audio", "sampling_rate"], **rest_kwargs)
except Stop as stop:
    say(f"{stop}")

if a.stage == "probe":
    write_probe(partial=None if len(probe["blocks"]) >= 2 else "ended early", done=True)
    say(f"probe written: {out / 'probe.json'}")
    sys.stdout.flush()
    os._exit(0)

record = dict(
    stage=a.stage, diffusers=diffusers.__version__, torch=torch.__version__, threads=a.threads, seed=a.seed,
    height=a.height, width=a.width, num_frames=a.num_frames, recipe=recipe, workflow=workflow,
    first=a.first, last=a.last, replay_only=a.replay_only, reference_image_short_edge=a.height,
    head_chunk=a.head_chunk, cap=capped, selfcheck=check, device_prefix=a.device_prefix,
    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
    anchored=a.anchored if workflow == "ref2va" else 0, layout=layout, our_noise=dict(on=a.our_noise, **our_sha),
    transformer_dtype=a.transformer_dtype, transformer_part=TNAME, transformer_param_dtypes=param_dtypes,
    v1t=v1t, time_calls=stash["calls"], prompt_pictures=a.prompt_pictures, text_step=TEXT_STEP,
    text_token_tags=TEXT_TAGS, resize=RESIZE,
    other_parts_dtype="float32", noise_checks=noise_checks, noise_dir=a.noise_dir,
    min_duration_lifted=a.lift_min_duration,
    noise_sha256=[sha(d) for d in draws], noise_shapes=[list(d.shape) for d in draws],
    video_sigmas=sigmas(), audio_sigmas=[float(s) for s in pipe.audio_scheduler.sigmas],
    forwards=forward["n"], weights=a.v1t, mem=mem(),
)
if results is None:
    record.update(stopped_after_forward=forward["n"], minutes=round((time.time() - T0) / 60, 1))
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    status_line(f"{a.num_frames} frames: stopped after forward {forward['n']} as asked; {forward.get('compare', '')}")
    (out / "DONE").write_text(f"stopped after forward {forward['n']} " + time.strftime("%Y-%m-%d %H:%M:%S PST") + "\n")
    sys.stdout.flush()
    os._exit(0)

say(f"pipeline call done in {(time.time() - t) / 60:.1f} min, {forward['n']} forwards")
progress(stage="call", seconds=round(time.time() - t, 1), forwards=forward["n"])

video = results["videos"][0]
frames_dir = out / "frames"
frames_dir.mkdir(exist_ok=True)
for index, frame in enumerate(video):
    frame.save(frames_dir / f"{index:04d}.png")
say(f"{len(video)} lossless frames in {frames_dir}")
try:
    from diffusers.utils.export_utils import encode_video

    encode_video(video, fps=24, output_path=str(out / "authors-export.mp4"), audio=results["audio"][0],
                 audio_sample_rate=results["sampling_rate"])
    say("authors' export written (authors-export.mp4, with sound)")
except Exception as error:  # the lossless frames are the record
    say(f"authors' export failed: {error!r}")
# The device clips' export: x264 veryfast crf 17 from the lossless frames, no sharpen.
yuv, clip = out / "lossless.yuv", out / "cpu.mp4"
ffmpeg = ["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-threads", "4"]
try:  # a box without ffmpeg: the lossless frames are the record, the clip is made from them after the fetch
    subprocess.run(ffmpeg + ["-start_number", "0", "-i", str(frames_dir / "%04d.png"), "-f", "rawvideo",
                             "-pix_fmt", "yuv420p", str(yuv)], check=True)
    subprocess.run(ffmpeg + ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{a.width}x{a.height}", "-r", "24",
                             "-i", str(yuv), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                             "-pix_fmt", "yuv420p", "-x264-params",
                             "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv", "-r", "24", str(clip)],
                   check=True)
except (OSError, subprocess.CalledProcessError) as error:
    say(f"no clip written here ({error!r}): make it from {frames_dir} after the fetch")
record.update(frames=len(video), clip=str(clip), lossless=str(yuv), minutes=round((time.time() - T0) / 60, 1))
(out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
status_line(f"{a.num_frames} frames: clip written; {forward.get('compare', '')}")
say(f"done: {clip}")
(out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S PST") + "\n")
