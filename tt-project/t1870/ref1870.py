# ref1870.py: task 1870's copy of tt-project/t1841/ref1841.py. One thing is added: --anchor-first / --anchor-last.
# A picture named there enters the official ref2va workflow as one more picture reference (after the --reference
# files), and the layout the official code builds is changed in one place: that picture's rows are put at the time
# of the target's first (or last) frame, and the target's clock no longer counts a slot for it. That is the rule of
# our port (packing_ref2va.py, field `anchor`), not of the authors: their code has no path that places a reference
# picture on a frame of the clip, and their command line refuses a start picture with references (cli.py:208-209).
# So a run with these options is a CONSTRUCTED reference (official ref2va code + our anchor rule on the positions),
# never "the authors' run". Without the two options this file behaves as ref1841.py. See CPU-REF-PLAN.md.
# ref1517.py: task 1517's copy of t1446/ref1446.py. Changes: --transformer-dtype (bfloat16 runs the Flash transformer in the
# number format the authors' own load_pipeline uses), and a replayed forward file is matched after rounding to the loop's dtype.
#!/usr/bin/env python
"""Task 1446's copy of task 1420's ref1420.py, for HyperFlow H3 Flash (VideoRebirthAI/hyperflow-h3-flash) on the same
hedgehog request at the 4 s shape (107 frames, 1344x768). One arm is added, `flash`; the rest below is that file
unchanged, its text included:
  flash  HyperFlow H3 Flash as its authors' package runs it (github.com/Video-Rebirth/hyperflow-h3-flash,
         src/hyperflow_h3_flash/pipeline.py load_pipeline): the official Diffusers MiniMax-H3 modular pipeline with
         the package's two blocks (flash_blocks: the 4/6/8-step sigma grid with one endpoint r per step, and the
         denoiser that hands r to the transformer), the base components other than the transformer read from the
         MiniMax-H3 folder, and the transformer read with HyperFlowH3FlashTransformer3DModel.from_pretrained from the
         fl2va_bf16 folder (--weights names that folder), then the loader's own three calls at their defaults
         (low-rank rank multiple 8, feed-forward slices of 16384 tokens, block slices off). --steps is passed as
         num_inference_steps (the package's default is 6).
         What differs from the authors' own run: float32 on host CPUs where they load bf16 for a GPU (and generate
         with the INT8 folder), dense "native" attention, the clip length below their 124 frames
         (--lift-min-duration), the start noise from files (--noise-dir), attention in chunks of query rows
         (--sdpa-chunk-gb). The class is imported from the GitHub package; the .py file in the weights folder is
         never run.
         Each forward's file also keeps the endpoint r the loop handed in, and a replay needs it equal too.

Task 1420's copy of task 1194's ref1194.py, for the hedgehog request at the 4 s shape (107 frames, 1344x768,
HyperFlow 8 forwards). Two things are added; the rest below is that file unchanged, its text included:
  --noise-dir       the start noise comes from files made with the ltx-rt tree's own noise call for the seed
                    (noise1420.py: condition.pt, video.pt, audio.pt) and takes the place of the authors' draw of the
                    same shape, so a device clip of the same seed starts from the same noise. The authors' draw is
                    still made, and the log says whether the two are equal.
  --sdpa-chunk-gb   torch's scaled_dot_product_attention is called on chunks of the query rows, so the score matrix
                    of one call stays under this many GB (at 107 frames one call needs about 248 GB). Same
                    arithmetic, summed over the same keys (ADDENDUM-1420-sdpa.txt has the equality test); calls
                    with a mask, and calls that fit, go to torch unchanged.
The sentence "Nothing in the pipeline is changed" further down is task 1124's and holds apart from these two.

CPU reference clips made with code that is not ours: task 1124's ref1124.py, copied for FastH3 task 1185
(orders o413 and o440) to render the base H3 pair at 1344x768. Task 1194 runs this copy of task 1185's ref1185.py
with nothing but this sentence added: it takes the run up from task 1185's saved state (forwards on disk are
replayed).

What task 1185 adds to task 1124's runner (everything else below is that file unchanged):
  --lift-min-duration   the official pipeline refuses a clip under 5 s (before_denoise.py: `components.min_duration <=
                        duration`; modular_pipeline.py: min_duration returns 5.0). With this switch that property
                        returns 0, so a 39-frame clip (17 * 2 + 5, 12 latent frames) is laid out and rendered. It is
                        the one departure from the authors' code, and the record says it was used.
  two more passive recorders: the video and audio decodes' inputs (the final latents, final-latents.pt and
                        final-audio-latents.pt, saved before the decode starts) and the memory of each forward (this
                        process's peak and current resident size, the host's MemAvailable and its lowest value seen).

r1  HyperFlow as its authors run it: the official Diffusers MiniMax-H3 modular pipeline with the two blocks and the
    loader of github.com/Video-Rebirth/hyperflow (hyperflow_blocks + load_hyperflow_lora), their defaults: dense
    attention, no step count passed (step count and sigma grid come from the file), PEFT adapter left unmerged.
r3  LightX2V at 4 forwards on the same official pipeline: the stock blocks, the adapter as an unmerged PEFT adapter,
    video shift 6 (the file's own value), 5 sigma points.

With --image the workflow is fl2va (a start frame, stretched onto the canvas by the pipeline's own resize step), as
the authors' examples/generate_fl2va.py picks it; without, t2va.

Both: fp32 on CPU (the authors' examples load bf16 for a GPU). The text encoder runs first and is freed before the transformer loads (the authors' own split,
examples/common.py CONDITIONER_BLOCKS), so two runs fit in memory side by side.

Nothing in the pipeline is changed. Three passive recorders only: the noise draws (randn_tensor in before_denoise),
and the transformer's inputs, outputs and seconds per forward. A relaunch (the host may reboot) reads the conditioning
and every forward already on disk back, each forward only when its saved input equals the one the loop hands it.

Run with the reference venv's python, -I, from a folder that is not one of the downloaded trees.
"""
import argparse
import functools
import gc
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("which", choices=("r1", "r3", "flash"))
ap.add_argument("--steps", type=int, default=6, help="task 1446, flash: forwards (4, 6 or 8; the package's default is 6)")
ap.add_argument("--out", required=True)
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--hyperflow-src", required=True, help="src/ of the authors' repo")
ap.add_argument("--model", default="/home/smarton/models/minimax-h3")
ap.add_argument("--weights", required=True)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--height", type=int, default=256)
ap.add_argument("--width", type=int, default=448)
ap.add_argument("--num-frames", type=int, default=124, help="the official pipeline takes 120 to 360 (5 to 15 s)")
ap.add_argument("--image", default=None, help="start frame: the fl2va workflow, as the authors' generate_fl2va.py")
ap.add_argument("--last-image", default=None,
                help="task 1446, 124-frame render: the last frame of a first+last request (the authors' `last_image`)")
ap.add_argument("--reference", action="append", default=[],
                help="task 1841: a reference file (picture, video or sound), repeatable, in the authors' command-line "
                     "order: the ref2va workflow (cli.py: `--reference`), prompt tags <Picture i> / <Audio i>")
ap.add_argument("--anchor-first", default=None,
                help="task 1870 (constructed, not the authors'): a picture passed as a ref2va picture reference whose "
                     "rows are placed at the target's first frame; it must have the clip's size")
ap.add_argument("--anchor-last", default=None, help="task 1870: the same for the target's last frame")
ap.add_argument("--text-only", action="store_true",
                help="task 1446: run the conditioner (text encoder over prompt and keyframes), keep text-state.pt, stop")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--lx-shift", type=float, default=6.0)
ap.add_argument("--lift-min-duration", action="store_true",
                help="task 1185: lift the official pipeline's 5 s lower limit on the clip length (min_duration -> 0)")
ap.add_argument("--noise-dir", default=None,
                help="task 1420: condition.pt, video.pt and audio.pt made by noise1420.py with the ltx-rt tree's own "
                     "noise call; each takes the place of the authors' own draw of the same name (which is still "
                     "made, so the generator moves as in the authors' run, and is compared with it in the log)")
ap.add_argument("--noise-own", action="append", default=[],
                help="task 1841: a draw named here (condition, video, audio) stays the authors' own seeded draw, not "
                     "read from --noise-dir (the authors' picture reference has a shape the tree never makes)")
ap.add_argument("--reference-image-short-edge", type=int, default=None,
                help="task 1841: the official pipeline's config value reference_image_short_edge (2048: every "
                     "picture reference is resized to that short edge). 768 keeps a 1344x768 picture as it is, "
                     "which is the size the ltx-rt tree's served mode `match` gives it")
ap.add_argument("--sdpa-chunk-gb", type=float, default=8.0,
                help="task 1420: attention over the query rows in chunks whose score matrix stays under this size "
                     "(0: the authors' one call). Same arithmetic per row; see chunked_sdpa")
ap.add_argument("--block-progress", type=int, default=0,
                help="a progress line every N transformer blocks inside a forward (0: none); changes no arithmetic")
ap.add_argument("--yield-cmd", default=None,
                help="task 1420 on exabox: a command run before each forward this process computes after its first; "
                     "exit 0 means a job of another tenant waits for this node: the run ends with exit 75 (every "
                     "forward so far is on disk and is replayed by the next job). Any other exit, or a failure to "
                     "run it: go on. A job always computes one forward, so a queue that never empties cannot stall it")
ap.add_argument("--transformer-dtype", choices=("float32", "bfloat16"), default="float32",
                help="task 1517: the Flash transformer's number format (the authors' own load_pipeline uses bfloat16)")
ap.add_argument("--layout-only", action="store_true",
                help="task 1870 smoke check: after the text state is read, build the constructed layout from empty "
                     "latents (the two pictures at the target's frame size, --layout-voice-rows voice rows) and the "
                     "time plan as the authors' set_timesteps block makes it, write layout.json and layout-only.json, "
                     "compare both with --device-meta and stop. No VAE, no transformer is loaded")
ap.add_argument("--layout-voice-rows", type=int, default=0, help="task 1870, --layout-only: rows of the reference voice")
ap.add_argument("--device-meta", default=None,
                help="task 1870: the device job's meta.json (drive1870.py). The constructed layout (position ids, tags, "
                     "row indices) must hash as the device's; if not, the run stops before the first forward")
ap.add_argument("--match-dump", default=None,
                help="task 1870: folder with the device job's saved state (drive1870p.py: meta.json and its .npy "
                     "files). The first forward is run once from exactly that state (input rows as the device "
                     "consumed them, its prompt rows, layout and time levels; nothing encoded or drawn again), "
                     "saved as matched-forward00.pt and scored against the device's velocities; then the run ends. "
                     "A constructed reference, never the authors' run")
ap.add_argument("--match-arm", default="R", choices=("D", "R"),
                help="task 1870, --match-dump: the arm whose voice rows the forward is fed (R: the author-side "
                     "encoder's rows after the production cast; D: the device encoder's)")
ap.add_argument("--dry", action="store_true", help="build the blocks and read the files, load no model")
ap.add_argument("--replay-only", action="store_true",
                help="every forward is on disk (a run killed in its decode): the transformer is loaded as stored "
                     "(bf16, half the host memory) and never called; a forward that would be computed ends the run")
a = ap.parse_args()

os.environ["HF_HUB_OFFLINE"] = "1"
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = str(a.threads)
sys.path.insert(0, a.hyperflow_src)

import torch  # noqa: E402

torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)

# ---- task 1420: attention in chunks of query rows ----
# Dense attention over the 33264 tokens of a 4 s 1344x768 clip needs a 56 x 33264 x 33264 fp32 score matrix (248 GB,
# and a second one for the softmax) inside one scaled_dot_product_attention call: more than the host has beside the
# weights. Each output row depends only on its own query row, so the same call over a slice of the query rows gives
# that slice of the result (up to the float rounding of how BLAS blocks the product; sdpa_test1420.py measures it).
# Calls with a mask, causal flag or dropout, and small ones, go to torch unchanged.
_sdpa = torch.nn.functional.scaled_dot_product_attention
SDPA_LIMIT = int(a.sdpa_chunk_gb * (1 << 30))
sdpa_seen = {}


def chunked_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    n_q, n_k = query.shape[-2], key.shape[-2]
    heads = query.shape[-3] if query.dim() >= 3 else 1
    batch = 1
    for size in query.shape[:-3]:
        batch *= size
    whole = batch * heads * n_q * n_k * query.element_size()
    if not SDPA_LIMIT or attn_mask is not None or is_causal or dropout_p or whole <= SDPA_LIMIT:
        return _sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                     enable_gqa=enable_gqa)
    rows = max(1, SDPA_LIMIT // (batch * heads * n_k * query.element_size()))
    shape = (tuple(query.shape), tuple(key.shape), rows)
    if shape not in sdpa_seen:
        sdpa_seen[shape] = True
        print(f"chunked attention: query {shape[0]}, key {shape[1]}, whole score matrix {whole / 2**30:.0f} GB, "
              f"{rows} query rows a chunk ({-(-n_q // rows)} chunks)", flush=True)
    result = torch.empty(tuple(query.shape[:-1]) + (value.shape[-1],), dtype=query.dtype, device=query.device)
    for start in range(0, n_q, rows):
        result[..., start:start + rows, :] = _sdpa(query[..., start:start + rows, :], key, value, scale=scale,
                                                   enable_gqa=enable_gqa)
    return result


torch.nn.functional.scaled_dot_product_attention = chunked_sdpa

import diffusers  # noqa: E402
from diffusers.modular_pipelines import SequentialPipelineBlocks  # noqa: E402
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3Blocks  # noqa: E402
from diffusers.modular_pipelines.minimax_h3 import before_denoise  # noqa: E402
from diffusers.modular_pipelines.modular_pipeline import InsertableDict  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline  # noqa: E402
from safetensors import safe_open  # noqa: E402

MIN_DURATION_OFFICIAL = MiniMaxH3ModularPipeline.min_duration.fget(None)
if a.lift_min_duration:
    MiniMaxH3ModularPipeline.min_duration = property(lambda self: 0.0)

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def say(text):
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.0f}s] {text}"
    print(line, flush=True)
    with open(out / "run.log", "a") as fh:
        fh.write(line + "\n")


def progress(**row):
    row["unix"] = round(time.time(), 1)
    with open(out / "progress.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


LOW = {"MemAvailable": None}


def memory():
    """GB: this process's peak (VmHWM) and current (VmRSS) resident size and the host's MemAvailable."""
    got = {}
    for path, keys in (("/proc/self/status", ("VmHWM", "VmRSS")), ("/proc/meminfo", ("MemAvailable",))):
        with open(path) as fh:
            for line in fh:
                key = line.split(":")[0]
                if key in keys:
                    got[key] = round(int(line.split()[1]) / 1048576, 1)
    low = LOW["MemAvailable"]
    LOW["MemAvailable"] = got["MemAvailable"] if low is None else min(low, got["MemAvailable"])
    got["MemAvailable_lowest"] = LOW["MemAvailable"]
    return got


def watch_memory():
    while True:
        memory()
        time.sleep(5)


threading.Thread(target=watch_memory, daemon=True).start()


def sha(tensor):
    return hashlib.sha256(tensor.detach().contiguous().float().numpy().tobytes()).hexdigest()


prompt = Path(a.prompt_file).read_text().strip()  # as the driver of our port reads it (drive1808.py)
say(f"{a.which}: diffusers {diffusers.__version__}, torch {torch.__version__}, {a.threads} threads, "
    f"prompt sha256 {hashlib.sha256(prompt.encode()).hexdigest()[:16]} ({len(prompt)} chars), seed {a.seed}, "
    f"{a.width}x{a.height}, {a.num_frames} frames, start frame {a.image}, last frame {a.last_image}")
if a.last_image and not a.image:
    raise SystemExit("--last-image needs --image: the request is first+last")
# task 1870: the anchored pictures are the last references, the first picture before the last (the order our port
# packs them in: references.py sorts anchored pictures behind the others)
ANCHORS = {}  # index in the reference list -> "first" / "last"
for _name, _path in (("first", a.anchor_first), ("last", a.anchor_last)):
    if _path:
        from PIL import Image

        if _path in a.reference:
            raise SystemExit(f"--anchor-{_name} {_path} is already a reference")
        with Image.open(_path) as _im:
            if _im.size != (a.width, a.height):
                raise SystemExit(f"--anchor-{_name}: {_path} is {_im.size}, the clip {(a.width, a.height)}: an anchored "
                                 "picture must have the clip's size, so that no resize rule is in play")
        if a.reference_image_short_edge != min(a.width, a.height):
            raise SystemExit(f"--anchor-{_name} needs --reference-image-short-edge {min(a.width, a.height)}: the "
                             "official set-up step must leave the picture at the clip's size")
        ANCHORS[len(a.reference)] = _name
        a.reference.append(_path)
if ANCHORS:
    say(f"CONSTRUCTED reference (not the authors' run): anchored pictures {ANCHORS} among references {a.reference}")

if a.reference and a.image:
    raise SystemExit("--reference with --image: the authors' cli refuses it (ref2va takes no start frame)")
workflow = "ref2va" if a.reference else "fl2va" if a.image else "t2va"
if workflow == "ref2va" and a.which != "flash":
    raise SystemExit("--reference is wired for flash only")
if a.which == "r1":
    from hyperflow_h3 import hyperflow_blocks, load_hyperflow_lora

    blocks = hyperflow_blocks(workflow)
elif a.which == "flash":
    from hyperflow_h3_flash import HyperFlowH3FlashTransformer3DModel, flash_blocks
    from hyperflow_h3_flash import blocks as flash_blocks_module
    from hyperflow_h3_flash.transformer import FF_CHUNK_TOKENS, set_block_chunk, set_ff_chunk, set_lowrank_rank_multiple

    blocks = flash_blocks(workflow)
else:
    blocks = MiniMaxH3Blocks().get_workflow(workflow)

# The authors' split (examples/common.py): the text encoder is its own pipeline, run first and freed.
head = InsertableDict()
for name in ("before_encode", "text_encoder"):
    if name in blocks.sub_blocks:
        head[name] = blocks.sub_blocks.pop(name)
conditioner_blocks = SequentialPipelineBlocks.from_blocks_dict(head)
say(f"conditioner blocks {list(head)}; rest {list(blocks.sub_blocks)}")

load_kwargs = dict(dtype=torch.float32, local_files_only=True, pretrained_model_name_or_path=a.model)

if a.dry:
    if a.which == "flash":
        config = json.loads((Path(a.weights) / "config.json").read_text())
        shards = sorted(Path(a.weights).glob("*.safetensors"))
        say(f"flash config: class {config.get('_class_name')}, gate {config.get('hyperflow_gate')}, dropped blocks "
            f"{config.get('dropped_blocks')}, {len(config.get('lowrank_ranks') or {})} low-rank linears, "
            f"{len(shards)} shards; grid for {a.steps} steps {flash_blocks_module.sigma_grid(a.steps)}")
        with safe_open(shards[0], framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
            say(f"{shards[0].name}: {len(keys)} tensors, first dtype {handle.get_slice(keys[0]).get_dtype()}")
    else:
        with safe_open(a.weights, framework="pt", device="cpu") as handle:
            say(f"weights metadata: { {k: v[:80] for k, v in (handle.metadata() or {}).items()} }")
    say(f"rest inputs: {[(p.name, p.default) for p in blocks.inputs if p.name]}")
    say(f"conditioner inputs: {[(p.name, p.default) for p in conditioner_blocks.inputs if p.name]}")
    sys.exit(0)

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
if a.image:
    from diffusers.utils import load_image

    call_kwargs["image"] = load_image(a.image)
    say(f"start frame {a.image}: {call_kwargs['image'].size}, sha256 "
        f"{hashlib.sha256(Path(a.image).read_bytes()).hexdigest()[:16]}")
if a.last_image:
    call_kwargs["last_image"] = load_image(a.last_image)
    say(f"last frame {a.last_image}: {call_kwargs['last_image'].size}, sha256 "
        f"{hashlib.sha256(Path(a.last_image).read_bytes()).hexdigest()[:16]}")
# what the conditioning was made from: the text encoder sees the keyframes, so a state made from the start picture
# alone must not serve a first+last request
REFERENCE_KINDS = {}
if a.reference:
    # as the authors' cli.load_references: the kind by suffix, the diffusers reference classes, command-line order
    from diffusers.modular_pipelines.minimax_h3 import (MiniMaxH3AudioReference, MiniMaxH3ImageReference,
                                                        MiniMaxH3VideoReference)
    from hyperflow_h3_flash import cli as flash_cli

    paths = [Path(p) for p in a.reference]
    problem = flash_cli.reference_problem(paths)
    if problem:
        raise SystemExit(f"references refused by the authors' own check: {problem}")
    loaders = {"image": MiniMaxH3ImageReference, "video": MiniMaxH3VideoReference, "audio": MiniMaxH3AudioReference}
    REFERENCE_KINDS = {str(p): flash_cli.reference_kind(p) for p in paths}
    call_kwargs["references"] = [loaders[flash_cli.reference_kind(p)].from_file(str(p)) for p in paths]
    for p in paths:
        say(f"reference {p}: {REFERENCE_KINDS[str(p)]}, sha256 {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}")
text_made_from = dict(
    **(dict(reference_sha256=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in a.reference],
            reference_kinds=list(REFERENCE_KINDS.values())) if a.reference else {}),
    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
    image_sha256=hashlib.sha256(Path(a.image).read_bytes()).hexdigest() if a.image else None,
    last_image_sha256=hashlib.sha256(Path(a.last_image).read_bytes()).hexdigest() if a.last_image else None,
    num_frames=a.num_frames, height=a.height, width=a.width,
    **(dict(reference_image_short_edge=a.reference_image_short_edge) if a.reference_image_short_edge is not None else {}),
    **(dict(anchors={str(i): n for i, n in ANCHORS.items()}) if ANCHORS else {}),
)

# ---- text encoder ----
# The conditioning is kept beside the outputs, so a relaunch after a later failure does not load the encoder again.
text_state = out / "text-state.pt"
if text_state.exists():
    from diffusers.modular_pipelines.modular_pipeline import PipelineState

    if a.last_image or a.reference:
        made = json.loads((out / "text-state.json").read_text()) if (out / "text-state.json").exists() else None
        if made != text_made_from:
            raise SystemExit(f"text-state.pt was not made from this first+last request: {made} against {text_made_from}")
    state = PipelineState(**torch.load(text_state, weights_only=False))
    say(f"conditioning read from {text_state.name}; state keys {sorted(state.values)}")
else:
    t = time.time()
    conditioner = conditioner_blocks.init_pipeline(a.model, components_manager=None)
    conditioner.load_components(**load_kwargs)
    must_have(conditioner)
    if a.reference_image_short_edge is not None:
        was = conditioner.config.reference_image_short_edge
        conditioner.update_components(reference_image_short_edge=a.reference_image_short_edge)
        if conditioner.config.reference_image_short_edge != a.reference_image_short_edge:
            raise SystemExit("--reference-image-short-edge did not reach the conditioner's config")
        say(f"reference_image_short_edge {was} -> {conditioner.config.reference_image_short_edge}")
    say(f"text encoder loaded in {time.time() - t:.0f}s")
    t = time.time()
    cond_inputs = {p.name for p in conditioner.blocks.inputs if p.name}
    state = conditioner(**{k: v for k, v in call_kwargs.items() if k in cond_inputs and k != "generator"})
    say(f"conditioned in {time.time() - t:.0f}s; state keys {sorted(state.values)}")
    progress(stage="text", seconds=round(time.time() - t, 1))
    torch.save(dict(values=state.values, kwargs_mapping=state.kwargs_mapping), text_state)
    (out / "text-state.json").write_text(json.dumps(text_made_from, indent=1) + "\n")
    del conditioner
    gc.collect()
for i, ref in enumerate(state.values.get("normalized_references") or []):
    # task 1841: the size the official pipeline gave each reference (a picture: its 2048 short edge unless changed)
    inner = ref.get("value", ref) if isinstance(ref, dict) else ref
    size = getattr(inner, "shape", None) if hasattr(inner, "shape") else getattr(inner, "size", None)
    say(f"normalized reference {i}: {type(inner).__name__} {tuple(size) if size is not None and not callable(size) else ''}"
        f"{' keys ' + str(sorted(ref)) if isinstance(ref, dict) else ''}")
if a.text_only:
    say(f"--text-only: {text_state} kept (sha256 {hashlib.sha256(text_state.read_bytes()).hexdigest()[:16]}); stopping here")
    (out / "TEXT-DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
    sys.exit(0)

# ---- task 1870: the one constructed part, the positions of the anchored pictures ----
# The official layout (before_denoise.py, MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence) gives every
# picture reference its own slot on the clock ahead of the target. Our port's rule for an anchored picture
# (packing_ref2va.py at ltx-rt bd5ff4ccf50e, lines 311-322 and 371-377): no slot; its rows sit at the time of the
# target's first frame ("first") or at origin + span - 5/3 ("last", the span summed as numpy sums it: the official
# first+last code does the same, before_denoise.py build_packed_sequence), with the target's own frame grid.
# How it is done here with the official function only: (1) the official layout of all references gives the row
# order, tags and counts; (2) the official layout of the same request WITHOUT the anchored pictures gives the
# positions of the target rows; (3) the anchored pictures' rows get the two times above. Nothing else is touched.
if ANCHORS:
    import numpy as np

    _layout_step = before_denoise.MiniMaxH3Ref2VAPrepareLayoutStep
    _official_layout = _layout_step.build_ref2va_packed_sequence

    def anchored_layout(text_token_tags, references, condition_latents, audio_condition_latents, num_latent_frames,
                        latent_height, latent_width, num_audio_latents, patch_size, audio_channels, audio_tag, video_tag):
        tail = (num_latent_frames, latent_height, latent_width, num_audio_latents, patch_size, audio_channels,
                audio_tag, video_tag)
        full = _official_layout(text_token_tags, references, condition_latents, audio_condition_latents, *tail)
        position_ids = full[0]
        kinds = [reference.kind for reference in references]
        if kinds != list(REFERENCE_KINDS.values()):
            raise SystemExit(f"layout: references {kinds}, the command line gave {list(REFERENCE_KINDS.values())}")
        if sorted(ANCHORS) != list(range(len(references) - len(ANCHORS), len(references))):
            raise SystemExit(f"layout: the anchored pictures {ANCHORS} are not the last of {len(references)} references")
        _, patch_h, patch_w = patch_size
        frame_rows = (latent_height // patch_h) * (latent_width // patch_w)
        visual, audio = iter(condition_latents), iter(audio_condition_latents)
        cursor, spans, plain, plain_visual = int(text_token_tags.shape[0]), [], [], []
        for index, reference in enumerate(references):  # the official cursor walk: rows of each reference
            rows = 0
            if reference.kind == "audio" or (reference.kind == "video" and reference.has_audio):
                rows += int(next(audio).shape[0])
            if reference.kind in ("image", "video"):
                latents = next(visual)
                frames, height, width = (int(v) for v in latents.shape[2:5])
                rows += frames * (height // patch_h) * (width // patch_w)
                if index in ANCHORS and (frames, height, width) != (1, latent_height, latent_width):
                    raise SystemExit(f"layout: anchored picture {index} has latent size {(frames, height, width)}, "
                                     f"the target frame {(1, latent_height, latent_width)}")
                if index not in ANCHORS:
                    plain_visual.append(latents)
            if index not in ANCHORS:
                plain.append(reference)
            spans.append((cursor, cursor + rows))
            cursor += rows
        video_rows = num_latent_frames * frame_rows
        target_rows = num_audio_latents * audio_channels + video_rows
        if cursor + target_rows != position_ids.shape[0]:
            raise SystemExit(f"layout: {cursor} rows ahead of {target_rows} target rows, the official layout has "
                             f"{position_ids.shape[0]}")
        bare = _official_layout(text_token_tags, plain, plain_visual, audio_condition_latents, *tail)[0]
        head = spans[min(ANCHORS)][0]
        if bare.shape[0] != head + target_rows or not torch.equal(bare[:head], position_ids[:head]):
            raise SystemExit("layout: the rows ahead of the anchored pictures differ between the two official layouts")
        official_origin = float(position_ids[-video_rows, 0])
        position_ids[-target_rows:] = bare[-target_rows:]
        origin = float(bare[-video_rows, 0])  # the time of the target's first frame: the clock after the other references
        rescale, per_latent = before_denoise._ROPE_FRAME_RESCALE, before_denoise._ROPE_FRAMES_PER_LATENT
        steps = np.ones(num_latent_frames, dtype=np.float64) * rescale
        for offset in range(len(per_latent)):
            steps[offset :: len(per_latent)] *= per_latent[offset]
        times = {"first": origin, "last": origin + float(steps.sum()) - rescale}
        grid = bare[-video_rows:][:frame_rows, 1:].clone()  # the target's frame grid (rows of its first frame)
        for index, name in ANCHORS.items():
            start, stop = spans[index]
            if stop - start != frame_rows:
                raise SystemExit(f"layout: anchored picture {index} has {stop - start} rows, a target frame {frame_rows}")
            position_ids[start:stop, 0] = times[name]
            position_ids[start:stop, 1:] = grid
        layout = dict(
            constructed=True, rule="our port's anchor rule (packing_ref2va.py at ltx-rt bd5ff4ccf50e) on the official ref2va layout",
            anchors={str(i): n for i, n in ANCHORS.items()}, kinds=kinds, text_rows=int(text_token_tags.shape[0]),
            reference_rows=[list(v) for v in spans], target_audio_rows=num_audio_latents * audio_channels,
            target_video_rows=video_rows, sequence_length=int(position_ids.shape[0]),
            origin=origin, origin_official_with_picture_slots=official_origin, time_first=times["first"],
            time_last=times["last"], time_of_last_target_frame=float(bare[-1, 0]),
            reference_video_rows=int(full[5]), reference_audio_rows=int(full[6]),
        )
        # the five layout tensors as the device job records them (drive1870.py _tinfo: sha256 of the tensor's bytes)
        names = ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices")
        tensors = dict(zip(names, (position_ids, *full[1:5])))
        layout["tensors"] = {n: dict(shape=list(t.shape), dtype=str(t.dtype), sha256=hashlib.sha256(
            np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()) for n, t in tensors.items()}
        differs = []
        if a.device_meta:
            device = json.loads(Path(a.device_meta).read_text())["denoise"][0]["layout"]
            for n, t in tensors.items():
                want = device.get(n) or {}
                as_device = t.detach().cpu().to(getattr(torch, str(want.get("dtype", "")).replace("torch.", ""), t.dtype))
                same = (list(as_device.shape) == want.get("shape") and hashlib.sha256(
                    np.ascontiguousarray(as_device.numpy()).tobytes()).hexdigest() == want.get("sha256"))
                layout["tensors"][n].update(device_dtype=want.get("dtype"), device_sha256=want.get("sha256"),
                                            equals_device=same)
                if not same:
                    differs.append(n)
            layout["device_meta"] = str(a.device_meta)
            layout["equals_device_layout"] = not differs
        (out / "layout.json").write_text(json.dumps(layout, indent=1) + "\n")
        if a.device_meta:
            say("layout against the device's meta.json (position ids, tags, row indices, by sha256 in the device's "
                f"dtype): {'ALL EQUAL' if not differs else 'DIFFERENT: ' + str(differs)}; position ids "
                f"{layout['tensors']['position_ids']}")
            if differs:
                raise SystemExit(f"layout: {differs} do not hash as the device's layout ({a.device_meta}): stopping "
                                 "before any forward; see layout.json")
        say(f"CONSTRUCTED layout: {layout['sequence_length']} rows = {layout['text_rows']} text + references "
            f"{layout['reference_rows']} + {layout['target_audio_rows']} audio + {video_rows} video; target origin "
            f"{origin} (official with a slot per picture: {official_origin}); first picture at {times['first']}, last "
            f"at {times['last']} (last target frame {layout['time_of_last_target_frame']})")
        return (position_ids, *full[1:])

    _layout_step.build_ref2va_packed_sequence = staticmethod(anchored_layout)

if a.layout_only:
    # task 1870 smoke check: the constructed layout and the time plan, with no VAE and no transformer
    if not ANCHORS:
        raise SystemExit("--layout-only is for a request with --anchor-first / --anchor-last")
    probe = blocks.init_pipeline(a.model, components_manager=None)
    probe.load_components(names=["scheduler", "audio_scheduler"], **load_kwargs)
    ratio = probe.vae_spatial_compression_ratio
    lat_t = before_denoise.video_latent_num_frames(a.num_frames, probe.vae_frames_per_chunk, probe.vae_latents_per_chunk)
    lat_h, lat_w = a.height // ratio, a.width // ratio
    audio_n = before_denoise.audio_latent_num_frames(a.num_frames)
    kinds = list(REFERENCE_KINDS.values())
    pictures = [torch.zeros(1, probe.vae_latent_channels, 1, lat_h, lat_w) for kind in kinds if kind == "image"]
    voices = [torch.zeros(a.layout_voice_rows, 1) for kind in kinds if kind == "audio"]
    (position_ids, token_tags, video_indices, audio_indices, text_indices, cond_v, cond_a) = \
        _layout_step.build_ref2va_packed_sequence(
            state.values["text_token_tags"], state.values["normalized_references"], pictures, voices, lat_t, lat_h,
            lat_w, audio_n, probe.patch_size, probe.audio_channels, probe.audio_tag, probe.video_tag)
    # the time plan, as hyperflow_h3_flash/blocks.py FlashSetTimestepsStep makes it
    grid = flash_blocks_module.sigma_grid(a.steps)
    video_sigmas = flash_blocks_module.shift_sigmas(grid, flash_blocks_module.VIDEO_SHIFT)
    audio_sigmas = flash_blocks_module.shift_sigmas(grid, flash_blocks_module.AUDIO_SHIFT)
    probe.scheduler.set_timesteps(sigmas=video_sigmas, device="cpu")
    probe.audio_scheduler.set_timesteps(sigmas=audio_sigmas, device="cpu")
    video_t, audio_t = probe.scheduler.timesteps.cpu(), probe.audio_scheduler.timesteps.cpu()
    video_r, audio_r = 1.0 - video_sigmas[1:], 1.0 - audio_sigmas[1:]
    plan = []
    for i in range(len(grid) - 1):
        hold = max(float(video_t[i]), probe.keyframe_noise_aug)
        t, r, _ = flash_blocks_module.build_row_time_pairs(
            video_indices=video_indices, audio_indices=audio_indices, num_condition_video_rows=cond_v,
            num_condition_audio_rows=cond_a, num_text_tokens=text_indices.numel(),
            video_time=(float(video_t[i]), float(video_r[i])), audio_time=(float(audio_t[i]), float(audio_r[i])),
            condition_video_timestep=hold)
        plan.append(dict(video=[float(video_t[i]), float(video_r[i])], audio=[float(audio_t[i]), float(audio_r[i])],
                         condition_video=[float(hold), float(hold)], condition_audio=[1.0, 1.0],
                         pairs_to_transformer=[[float(x), float(y)] for x, y in zip(t.tolist(), r.tolist())]))
    record = dict(
        what="task 1870 --layout-only: constructed layout from empty latents, time plan of the authors' block",
        rows=dict(sequence=int(position_ids.shape[0]), text=int(text_indices.numel()), condition_video=int(cond_v),
                  condition_audio=int(cond_a), video=int(video_indices.numel()), audio=int(audio_indices.numel())),
        video_sigmas=[float(v) for v in probe.scheduler.sigmas], audio_sigmas=[float(v) for v in probe.audio_scheduler.sigmas],
        video_shift=flash_blocks_module.VIDEO_SHIFT, audio_shift=flash_blocks_module.AUDIO_SHIFT, plan=plan)
    say(f"--layout-only: rows {record['rows']}; forward 1 levels {plan[0]}; forward 2 levels {plan[1]}")
    bad = []
    if a.device_meta:
        device = json.loads(Path(a.device_meta).read_text())["denoise"][0]
        gaps = {}
        for key in ("video_sigmas", "audio_sigmas"):
            gaps[key] = max(abs(x - y) for x, y in zip(record[key], device[key])) if len(record[key]) == len(device[key]) else None
        for i, levels in enumerate(device["levels"]):
            # the device's float32 levels are stored as doubles; the authors' pairs reach the transformer as float32
            gaps[f"forward {i + 1}"] = max(
                abs(float(torch.tensor(plan[i][role][k], dtype=torch.float32)) - float(torch.tensor(levels[role][k], dtype=torch.float32)))
                for role in levels for k in (0, 1)) if i < len(plan) and set(levels) <= set(plan[i]) else None
        record["gaps_to_device"] = gaps
        record["device_rows"] = {k: device.get(k) for k in ("sequence_length", "prompt_rows", "cond_video_rows",
                                                             "cond_audio_rows", "target_video_rows", "target_audio_rows")}
        bad = [k for k, v in gaps.items() if v is None or v != 0.0]
        say(f"time plan against the device's meta.json (largest gap, float32): {gaps}; "
            f"{'ALL EQUAL' if not bad else 'DIFFERENT: ' + str(bad)}")
    (out / "layout-only.json").write_text(json.dumps(record, indent=1) + "\n")
    say(f"--layout-only: done, {out / 'layout-only.json'}")
    sys.exit(1 if bad else 0)


# ---- the rest: transformer, VAEs ----
t = time.time()
pipe = blocks.init_pipeline(a.model, components_manager=None)
if a.replay_only:
    # The loop keeps its latents in fp32 whatever the transformer holds (before_denoise.py), so a replayed run is
    # the same arithmetic as the run that wrote the forwards; the transformer here only fills its place.
    if not (out / "forward00.pt").exists():
        raise SystemExit("--replay-only: no forward on disk")
    if a.which != "flash":
        pipe.load_components(**dict(load_kwargs, dtype={"transformer": torch.bfloat16, "default": torch.float32}))
elif a.which != "flash":
    pipe.load_components(**load_kwargs)
if a.which == "flash":
    # The authors' load_pipeline: every base component but the transformer by name, then the Flash transformer from
    # its own folder, then the loader's three calls at their defaults. fp32 here (bf16 there); a --replay-only run
    # holds the transformer as stored.
    names = [n for n in pipe.pretrained_component_names if n not in ("transformer", "transformer_ref", "text_encoder")]
    pipe.load_components(names=names, **load_kwargs)
    missing = [n for n in names if getattr(pipe, n, None) is None]
    if missing:
        raise SystemExit(f"MiniMax-H3 components did not load: {missing}; see the diffusers warnings above")
    flash_transformer = HyperFlowH3FlashTransformer3DModel.from_pretrained(
        a.weights, torch_dtype=torch.bfloat16 if (a.replay_only or a.transformer_dtype == "bfloat16") else torch.float32,
        local_files_only=True)
    repadded = set_lowrank_rank_multiple(flash_transformer, 8)
    set_ff_chunk(flash_transformer, FF_CHUNK_TOKENS)
    set_block_chunk(flash_transformer, 0)
    pipe.update_components(**{"transformer_ref" if workflow == "ref2va" else "transformer": flash_transformer})
    say(f"flash: base components {names}; transformer {type(flash_transformer).__name__} from {a.weights}; "
        f"{repadded} low-rank linears re-padded to rank multiple 8, feed-forward slices of {FF_CHUNK_TOKENS} tokens")
must_have(pipe)
if a.reference_image_short_edge is not None and "reference_image_short_edge" in getattr(pipe, "_config_specs", {}):
    pipe.update_components(reference_image_short_edge=a.reference_image_short_edge)
    say(f"reference_image_short_edge of the main pipeline: {pipe.config.reference_image_short_edge}")
transformer = pipe.transformer_ref if workflow == "ref2va" else pipe.transformer
say(f"components loaded in {time.time() - t:.0f}s; transformer dtype {next(transformer.parameters()).dtype}; memory {memory()}")
say(f"clip length limits of the pipeline: min_duration {pipe.min_duration} s (the authors' {MIN_DURATION_OFFICIAL} s"
    f"{', lifted by --lift-min-duration' if a.lift_min_duration else ''}), max_duration {pipe.max_duration} s")
if a.lift_min_duration and pipe.min_duration != 0.0:
    raise SystemExit("--lift-min-duration did not reach this pipeline class")

if a.which == "flash":
    config = dict(transformer.config)
    call_kwargs["num_inference_steps"] = a.steps
    recipe = dict(
        adapter="hyperflow-h3-flash", steps_passed=a.steps, grid=list(flash_blocks_module.sigma_grid(a.steps)),
        video_shift=flash_blocks_module.VIDEO_SHIFT, audio_shift=flash_blocks_module.AUDIO_SHIFT,
        gate=config.get("hyperflow_gate"), dropped_blocks=list(config.get("dropped_blocks") or ()),
        lowrank_linears=len(config.get("lowrank_ranks") or {}), lowrank_rank_multiple=8, repadded=repadded,
        ff_chunk=FF_CHUNK_TOKENS, block_chunk=0,
        config_sha256=hashlib.sha256((Path(a.weights) / "config.json").read_bytes()).hexdigest(),
        parameters=sum(p.numel() for p in transformer.parameters()),
    )
    say(f"HyperFlow H3 Flash: {recipe}")
elif a.which == "r1":
    metadata = load_hyperflow_lora(pipe, a.weights)
    say(f"HyperFlow {metadata.version}: rank {metadata.lora_rank}, alpha {metadata.lora_alpha}, gate {metadata.gate}, "
        f"sigmas {metadata.sigmas}")
    recipe = dict(adapter="hyperflow", gate=metadata.gate, sigmas=list(metadata.sigmas or ()), steps_passed=None)
else:
    # The same form the authors' loader uses for HyperFlow: a PEFT adapter, unmerged, weights copied verbatim.
    from peft import LoraConfig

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
    pipe.scheduler.set_shift(a.lx_shift)
    call_kwargs["num_inference_steps"] = 5
    say(f"LightX2V adapter: {len(plan)} modules, rank {rank}, alpha {alpha}, video shift {pipe.scheduler.shift}, "
        f"audio shift {pipe.audio_scheduler.shift}, 5 sigma points")
    recipe = dict(adapter="lightx2v", rank=rank, alpha=alpha, video_shift=float(pipe.scheduler.shift),
                  audio_shift=float(pipe.audio_scheduler.shift), steps_passed=5)

transformer.set_attention_backend("native")
if getattr(pipe, "audio_vae", None) is not None:
    pipe.audio_vae.set_attention_backend("native")

# ---- passive recorders ----
draws = []
noise_given = {}
_randn = before_denoise.randn_tensor


def recording_randn(*args, **kwargs):
    value = _randn(*args, **kwargs)
    # the official draw order: one conditioning noise per keyframe first (fl2va: the start frame, then the last frame
    # of a first+last request), then video, then audio
    order = (("condition", "condition2") if a.last_image else ("condition",)) if a.image else ()
    if a.reference:  # ref2va (before_denoise.py): one draw per picture or video reference, sound is never noised
        noised = sum(kind in ("image", "video") for kind in REFERENCE_KINDS.values())
        order = tuple("condition" if i == 0 else f"condition{i + 1}" for i in range(noised))
    order += ("video", "audio")
    name = order[len(draws)] if len(draws) < len(order) else f"draw{len(draws) + 1}"
    if a.noise_dir and name in a.noise_own:
        say(f"noise {name}: the authors' own draw is kept (--noise-own), shape {tuple(value.shape)}")
        noise_given[name] = dict(sha256=sha(value), own=True)
    elif a.noise_dir:
        # task 1420: the start noise the ltx-rt tree's own call makes for this seed, in place of the authors' draw
        given = Path(a.noise_dir) / f"{name}.pt"
        if not given.exists():
            raise SystemExit(f"--noise-dir: no {given.name} for draw {len(draws) + 1} of shape {tuple(value.shape)}")
        tree = torch.load(given, weights_only=True)
        if tuple(tree.shape) != tuple(value.shape):
            raise SystemExit(f"--noise-dir: {given.name} has shape {tuple(tree.shape)}, the authors' draw {tuple(value.shape)}")
        same = torch.equal(tree.to(value.dtype), value)
        say(f"noise {name}: the tree's {given} sha256 {sha(tree)[:16]} takes the place of the authors' own draw "
            f"(sha256 {sha(value)[:16]}, {'equal' if same else 'NOT equal: max abs difference ' + format((tree.to(value.dtype) - value).abs().max().item(), '.6g')})")
        noise_given[name] = dict(sha256=sha(tree), equals_authors_draw=same)
        value = tree.to(dtype=value.dtype, device=value.device)
    draws.append(value.detach().clone())
    torch.save(value.detach().clone(), out / f"noise-{name}.pt")
    say(f"noise draw {len(draws)} ({name}): shape {tuple(value.shape)}, sha256 {sha(value)[:16]}")
    return value


before_denoise.randn_tensor = recording_randn

forward = {"n": 0, "t": 0.0}


def before_forward(module, args, kwargs):
    forward["t"] = time.time()
    forward["kwargs"] = kwargs
    if forward["n"] == 0 and not (out / "start-rows.pt").exists():
        # task 1870: the first forward's input rows and time levels, kept at once (its forward00.pt comes hours
        # later), so the start can be compared with the device's start rows while the forward runs. Passive.
        try:
            timestep, endpoint = kwargs.get("timestep"), kwargs.get("endpoint_timestep")
            torch.save({"x": kwargs["hidden_states"].detach().float().clone(),
                        "xa": kwargs["audio_hidden_states"].detach().float().clone(),
                        "timestep": None if timestep is None else timestep.detach().float().clone(),
                        "r": None if endpoint is None else endpoint.detach().float().clone()},
                       out / "start-rows.pt.tmp")
            os.replace(out / "start-rows.pt.tmp", out / "start-rows.pt")
            say(f"forward 1 input kept in start-rows.pt: x {tuple(kwargs['hidden_states'].shape)}, xa "
                f"{tuple(kwargs['audio_hidden_states'].shape)}; timesteps "
                f"{None if timestep is None else timestep.flatten().tolist()}; endpoint r "
                f"{None if endpoint is None else endpoint.flatten().tolist()}")
        except Exception as error:  # a record only
            say(f"start-rows.pt not written: {error!r}")


def after_forward(module, args, kwargs, output):
    seconds = time.time() - forward["t"]
    i = forward["n"]
    forward["n"] += 1
    timestep = kwargs.get("timestep")
    endpoint = kwargs.get("endpoint_timestep")
    if forward.pop("replayed", False):
        say(f"forward {i + 1}: read back from forward{i:02d}.pt (its input equals the loop's)")
        return
    torch.save(
        {
            "x": kwargs["hidden_states"].detach().float().clone(),
            "xa": kwargs["audio_hidden_states"].detach().float().clone(),
            "timestep": None if timestep is None else timestep.detach().float().clone(),
            "r": None if endpoint is None else endpoint.detach().float().clone(),
            "v": output[0].detach().float().clone(),
            "va": output[1].detach().float().clone(),
            "seconds": seconds,
        },
        out / f"forward{i:02d}.pt.tmp",
    )
    os.replace(out / f"forward{i:02d}.pt.tmp", out / f"forward{i:02d}.pt")  # a kill never leaves half a file
    say(f"forward {i + 1}: {seconds / 60:.2f} min; timesteps {None if timestep is None else timestep.tolist()}; "
        f"endpoint r {None if endpoint is None else sorted(set(endpoint.flatten().tolist()))[:6]}; "
        f"x {tuple(kwargs['hidden_states'].shape)} std {float(kwargs['hidden_states'].float().std()):.4f}; "
        f"memory {memory()}")
    progress(stage="forward", index=i + 1, seconds=round(seconds, 1), memory_gb=memory())


_forward = transformer.forward


def matched_forward(kwargs):
    """task 1870, --match-dump: the one constructed forward from the device job's saved state.

    The loop's own first call gives the module, the dtypes and the shapes. Every input row, the prompt rows, the
    layout arrays and the time levels are read from the dump (its meta.json names each file's sha256); nothing is
    encoded or drawn again. One forward, its rows against the device's velocities, then the process ends: no later
    forward, no decode. Every row from it is a constructed reference, never the authors' run."""
    import io

    import numpy as np

    dump, arm = Path(a.match_dump), a.match_arm
    meta_bytes = (dump / "meta.json").read_bytes()
    meta = json.loads(meta_bytes)
    known = {}

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("file"), str) and "file_sha256" in node:
                known[node["file"]] = node["file_sha256"]
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(meta)
    sums = {}  # the dump's own SHA256SUMS (written by the device job beside the files)
    if (dump / "SHA256SUMS").exists():
        for line in (dump / "SHA256SUMS").read_text().splitlines():
            if line.strip():
                sums[line.split(None, 1)[1].strip().lstrip("*").removeprefix("./")] = line.split()[0]
    read = {"meta.json": {"file_sha256": hashlib.sha256(meta_bytes).hexdigest()}}
    if "meta.json" in sums:
        read["meta.json"]["as SHA256SUMS"] = read["meta.json"]["file_sha256"] == sums["meta.json"]
    record = {"what": "task 1870: one forward of the authors' Flash transformer on CPU from the state the device job "
                      "saved (constructed reference, never the authors' run)",
              "arm": arm, "dump": str(dump), "device tree": meta.get("tree"), "device job": meta.get("job"),
              "dump complete": meta.get("complete"), "files read": read}

    def stop(why):
        record["stopped"] = why
        (out / "matched-abort.json").write_text(json.dumps(record, indent=1, default=str))
        say(f"matched forward NOT run: {why}")
        progress(stage="matched-abort", why=why)
        sys.stdout.flush()
        os._exit(3)

    def load(name):
        raw = (dump / name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        array = np.load(io.BytesIO(raw))
        read[name] = {"file_sha256": digest, "meta file_sha256": known.get(name),
                      "as meta": None if name not in known else digest == known[name],
                      "as SHA256SUMS": None if name not in sums else digest == sums[name],
                      "array sha256": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
                      "shape": list(array.shape), "dtype": str(array.dtype)}
        return torch.from_numpy(array)

    def bf16(t):
        return t.to(torch.bfloat16).float()

    def near(new, own):
        new, own = new.detach().double().flatten(), own.detach().double().flatten()
        return {"rel_rms": float((new - own).norm() / own.norm()),
                "cos": float(torch.dot(new, own) / (new.norm() * own.norm())), "equal": bool(torch.equal(new, own))}

    own_x, own_xa, own_text = kwargs["hidden_states"], kwargs["audio_hidden_states"], kwargs["encoder_hidden_states"]
    request_v, request_a = load("request-video-rows-v0.npy"), load("request-audio-rows-v0.npy")
    in_v, in_a = load(f"{arm}-in-v.npy"), load(f"{arm}-in-a.npy")
    cond_v = load("cond-video-short-v0.npy").reshape(-1, request_v.shape[-1])
    voice, voice_fed = load(f"{arm}-voice-consumed.npy"), load(f"{arm}-voice-fed.npy")
    n_end, n_voice = request_v.shape[0] - in_v.shape[0], request_a.shape[0] - in_a.shape[0]
    record["rows"] = {"endpoint": n_end, "target video": in_v.shape[0], "voice": n_voice, "target audio": in_a.shape[0]}
    if n_end <= 0 or n_voice <= 0 or voice.shape[0] != n_voice:
        stop(f"row counts do not fit: {record['rows']}, voice rows consumed {tuple(voice.shape)}")
    relations = {
        "endpoint rows as consumed == bf16(head of the request's video rows)":
            bool(torch.equal(cond_v[:n_end], bf16(request_v[:n_end]))),
        "cond-video-short is zero after the endpoint rows": not bool(cond_v[n_end:].any()),
        f"{arm}-in-v == bf16(tail of the request's video rows)": bool(torch.equal(in_v, bf16(request_v[n_end:]))),
        f"{arm}-in-a == bf16(tail of the request's audio rows)": bool(torch.equal(in_a, bf16(request_a[n_voice:]))),
        f"{arm}-voice-consumed == bf16({arm}-voice-fed)": bool(torch.equal(voice, bf16(voice_fed))),
    }
    record["relations inside the dump"] = relations
    x = torch.cat([cond_v[:n_end], in_v])[None]
    xa = torch.cat([voice, in_a])[None]
    if tuple(x.shape) != tuple(own_x.shape) or tuple(xa.shape) != tuple(own_xa.shape):
        stop(f"shapes: dump x {tuple(x.shape)}, xa {tuple(xa.shape)}; the loop's {tuple(own_x.shape)}, "
             f"{tuple(own_xa.shape)}")

    layout_new, layout_rows = {}, {}
    for name in ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices"):
        own = kwargs[name]
        got = load(f"layout-{name}.npy")
        if got.numel() != own.numel():
            stop(f"layout {name}: dump {tuple(got.shape)}, the loop's {tuple(own.shape)}")
        new = got.reshape(own.shape).to(own.dtype)
        layout_new[name] = new
        layout_rows[name] = {"equal to the loop's": bool(torch.equal(new, own)),
                             "max abs difference": float((new.double() - own.double()).abs().max()),
                             "shape": list(own.shape), "dtype": str(own.dtype), "dump dtype": str(got.dtype)}
    record["layout (the dump's is fed)"] = layout_rows
    n_text = layout_new["text_indices"].numel()
    prompt_rows = load("prompt-embeds-v0.npy")
    prompt_rows = prompt_rows.reshape(-1, prompt_rows.shape[-1])
    if own_text.numel() != n_text * prompt_rows.shape[-1] or prompt_rows.shape[0] < n_text:
        stop(f"prompt rows: the loop's {tuple(own_text.shape)}, text rows {n_text}, dump {tuple(prompt_rows.shape)}")
    # The device pads the presentation on the right and its encoder is causal: the first n_text rows are the prompt's.
    text = prompt_rows[:n_text].reshape(own_text.shape)
    record["prompt rows"] = {"dump rows": prompt_rows.shape[0], "fed": n_text,
                             "taken": "the first rows (right-padded presentation, causal encoder)"}
    tags = load("text-token-tags.npy")
    own_tags = kwargs["token_tags"].flatten()[kwargs["text_indices"].flatten().long()]
    record["prompt rows"]["text-token-tags equal the loop's token_tags at the text rows"] = (
        tags.numel() == own_tags.numel() and bool(torch.equal(tags.flatten().long(), own_tags.long())))

    level = meta["arms"][arm]["levels"][0]
    own_t, own_r = kwargs["timestep"], kwargs.get("endpoint_timestep")
    t64, r64 = torch.tensor(level["t"], dtype=torch.float64), torch.tensor(level["r"], dtype=torch.float64)
    if own_r is None or own_t.numel() != t64.numel() or own_r.numel() != r64.numel():
        stop(f"time levels: the loop's timestep {tuple(own_t.shape)}, endpoint "
             f"{None if own_r is None else tuple(own_r.shape)}; the dump's {level}")
    new_t, new_r = t64.reshape(own_t.shape).to(own_t.dtype), r64.reshape(own_r.shape).to(own_r.dtype)
    times = {"device t": level["t"], "device r": level["r"], "the loop's t": own_t.double().flatten().tolist(),
             "the loop's r": own_r.double().flatten().tolist(),
             "max abs difference t": float((t64 - own_t.double().flatten()).abs().max()),
             "max abs difference r": float((r64 - own_r.double().flatten()).abs().max()),
             "fed": "the device's values in the loop's dtype", "dtype": str(own_t.dtype)}
    record["time levels"] = times
    try:  # a record: which level each segment of the sequence reads (the loop's own timestep_indices are fed)
        ti = kwargs["timestep_indices"].flatten()
        vi, ai = layout_new["video_indices"].flatten().long(), layout_new["audio_indices"].flatten().long()
        segments = {"text": layout_new["text_indices"].flatten().long(), "voice": ai[:n_voice],
                    "endpoint": vi[:n_end], "target audio": ai[n_voice:], "target video": vi[n_end:]}
        record["time level by segment"] = {
            name: [{"index": int(i), "t": level["t"][int(i)], "r": level["r"][int(i)]}
                   for i in sorted(set(ti[rows].tolist()))] for name, rows in segments.items()}
    except Exception as error:
        record["time level by segment"] = f"not read: {error!r}"

    def per_row_cos(new, own):
        new, own = new.detach().double().reshape(-1, new.shape[-1]), own.detach().double().reshape(-1, own.shape[-1])
        cos = (new * own).sum(-1) / (new.norm(dim=-1) * own.norm(dim=-1)).clamp_min(1e-30)
        return {"median": float(cos.median()), "min": float(cos.min()), "p05": float(cos.quantile(0.05))}

    rows = {"endpoint rows (x head)": near(x[0, :n_end], own_x[0, :n_end]),
            "target video rows (x tail)": near(x[0, n_end:], own_x[0, n_end:]),
            "voice rows (xa head)": near(xa[0, :n_voice], own_xa[0, :n_voice]),
            "target audio rows (xa tail)": near(xa[0, n_voice:], own_xa[0, n_voice:]),
            "prompt rows": {**near(text, own_text), "per row cos": per_row_cos(text, own_text)}}
    record["fed rows against the loop's own (rel_rms = |fed - own| / |own|; own: CPU encodes of this rig)"] = rows
    record["fed"] = {"x sha256 (float32)": sha(x), "xa sha256 (float32)": sha(xa), "prompt rows sha256 (float32)": sha(text),
                     "x": list(x.shape), "xa": list(xa.shape), "prompt": list(text.shape),
                     "dtypes of the loop": [str(own_x.dtype), str(own_xa.dtype), str(own_text.dtype)]}
    record["threads"] = a.threads
    wrong = [name for name, row in read.items() if row.get("as meta") is False or row.get("as SHA256SUMS") is False]
    if wrong:
        stop(f"files that do not hash as meta.json or SHA256SUMS name them: {wrong}")
    if not all(relations.values()):
        stop(f"relations inside the dump that do not hold: {[k for k, v in relations.items() if not v]}")
    for name in ("token_tags", "video_indices", "audio_indices", "text_indices"):
        if not layout_rows[name]["equal to the loop's"]:
            stop(f"layout {name} of the dump differs from the loop's")
    if layout_rows["position_ids"]["max abs difference"] > 1e-4:
        stop(f"position ids differ from the loop's by {layout_rows['position_ids']['max abs difference']}")
    if max(times["max abs difference t"], times["max abs difference r"]) > 1e-6:
        stop(f"time levels differ from the loop's: {times}")
    low = [name for name, row in rows.items() if row["cos"] < (0.8 if name == "prompt rows" else 0.99)]
    if low or rows["prompt rows"]["per row cos"]["median"] < 0.8:
        stop(f"fed rows far from the loop's own (wrong rows or order?): {low or 'prompt rows, per row'}: {rows}")

    record["started unix"] = round(time.time(), 1)
    (out / "matched-start.json.tmp").write_text(json.dumps(record, indent=1, default=str))
    os.replace(out / "matched-start.json.tmp", out / "matched-start.json")
    say(f"matched forward (arm {arm}): guards passed; fed rows against the loop's own: "
        + "; ".join(f"{name} rel {row['rel_rms']:.5f} cos {row['cos']:.6f}" for name, row in rows.items()))
    progress(stage="matched-start", arm=arm, memory_gb=memory())
    fed = dict(kwargs)
    fed.update(layout_new)
    fed.update(hidden_states=x.to(own_x.dtype), audio_hidden_states=xa.to(own_xa.dtype),
               encoder_hidden_states=text.to(own_text.dtype), timestep=new_t, endpoint_timestep=new_r)
    t0 = time.time()
    with torch.no_grad():
        result = _forward(**fed)
    seconds = time.time() - t0
    v, va = result[0].detach().float().clone(), result[1].detach().float().clone()
    torch.save({"x": x.float(), "xa": xa.float(), "timestep": new_t.float(), "r": new_r.float(), "v": v, "va": va,
                "seconds": seconds, "arm": arm, "label": "constructed reference"}, out / "matched-forward00.pt.tmp")
    os.replace(out / "matched-forward00.pt.tmp", out / "matched-forward00.pt")
    record.update({"seconds": round(seconds, 1), "v": list(v.shape), "va": list(va.shape), "v sha256 (float32)": sha(v),
                   "va sha256 (float32)": sha(va), "memory_gb": memory(), "ended unix": round(time.time(), 1),
                   "matched-forward00.pt file_sha256":
                       hashlib.sha256((out / "matched-forward00.pt").read_bytes()).hexdigest()})
    try:  # the rows: the device's saved velocities of each arm against this forward (float64)
        ref_v = v[0, n_end:] if v.shape[1] == n_end + in_v.shape[0] else v[0]
        ref_a = va[0, n_voice:] if va.shape[1] == n_voice + in_a.shape[0] else va[0]
        record["reference rows (constructed reference)"] = {
            "target video": {"shape": list(ref_v.shape), "sha256 (float32)": sha(ref_v),
                             "rms": float(ref_v.double().pow(2).mean().sqrt())},
            "target audio": {"shape": list(ref_a.shape), "sha256 (float32)": sha(ref_a),
                             "rms": float(ref_a.double().pow(2).mean().sqrt())}}
        scores, device = {}, {}
        for which in ("D", "R"):
            for part, ref in (("v", ref_v), ("a", ref_a)):
                got = load(f"{which}-vel-{part}.npy").reshape(ref.shape)
                device[which + part] = got
                g, r = got.double().flatten(), ref.double().flatten()
                scores[f"device {which} target {'video' if part == 'v' else 'audio'} velocity"] = {
                    "file_sha256": read[f"{which}-vel-{part}.npy"]["file_sha256"],
                    "rms of device minus reference": float((g - r).pow(2).mean().sqrt()),
                    "relative rms": float((g - r).norm() / r.norm()),
                    "cos": float(torch.dot(g, r) / (g.norm() * r.norm()))}
        for part, word in (("v", "video"), ("a", "audio")):
            d, r = device["D" + part].double().flatten(), device["R" + part].double().flatten()
            scores[f"device D against device R, target {word} velocity"] = {
                "relative rms (over R)": float((d - r).norm() / r.norm()),
                "cos": float(torch.dot(d, r) / (d.norm() * r.norm()))}
            e_d = scores[f"device D target {word} velocity"]["rms of device minus reference"]
            e_r = scores[f"device R target {word} velocity"]["rms of device minus reference"]
            scores[f"reduction of the target {word} error from D to R (1 - E_R / E_D)"] = 1 - e_r / e_d
        record[f"scores against the matched forward (fed arm {arm}'s voice rows)"] = scores
    except Exception as error:
        record["scores"] = f"not computed here: {error!r}"
    (out / "matched.json.tmp").write_text(json.dumps(record, indent=1, default=str))
    os.replace(out / "matched.json.tmp", out / "matched.json")
    say(f"matched forward (arm {arm}): {seconds / 60:.2f} min; v {tuple(v.shape)}, va {tuple(va.shape)}; "
        f"memory {memory()}; matched-forward00.pt and matched.json written; the run ends here")
    progress(stage="matched-forward", seconds=round(seconds, 1), memory_gb=memory())
    sys.stdout.flush()
    os._exit(0)


@functools.wraps(_forward)  # the official loop reads the layout arguments off forward's signature
def forward_or_replay(*args, **kwargs):
    if a.match_dump:
        matched_forward(kwargs)  # never returns
    saved = out / f"forward{forward['n']:02d}.pt"
    if saved.exists():
        kept = torch.load(saved)
        endpoint = kwargs.get("endpoint_timestep")
        same_r = kept.get("r") is None if endpoint is None else (
            kept.get("r") is not None and torch.equal(kept["r"], endpoint.float()))
        hd, ad = kwargs["hidden_states"].dtype, kwargs["audio_hidden_states"].dtype
        if same_r and torch.equal(kept["x"].to(hd).float(), kwargs["hidden_states"].float()) and torch.equal(
            kept["xa"].to(ad).float(), kwargs["audio_hidden_states"].float()
        ):
            forward["replayed"] = True
            return kept["v"].to(kwargs["hidden_states"].dtype), kept["va"].to(kwargs["audio_hidden_states"].dtype)
        if a.replay_only:
            raise SystemExit(f"--replay-only: {saved.name} is on disk but its input differs from the loop's")
        say(f"{saved.name} is on disk but its input differs from the loop's: computed again")
    if a.replay_only:
        raise SystemExit(f"--replay-only: {saved.name} is not on disk")
    if a.yield_cmd and forward.get("made", 0) >= 1:  # others first: a waiting job gets the node between two forwards
        try:
            asked = subprocess.run(a.yield_cmd, shell=True, capture_output=True, text=True, timeout=60)
            waiting = asked.returncode == 0
            who = (asked.stdout or "").strip()[:300]
        except Exception as error:  # squeue not readable: the render goes on
            waiting, who = False, f"yield check failed: {error!r}"[:300]
        if waiting:
            say(f"forward {forward['n'] + 1}: not started, stepping aside for a waiting job ({who}); "
                f"{forward['n']} forwards are on disk")
            progress(stage="yield", forward=forward["n"] + 1, waiting=who)
            sys.stdout.flush()
            os._exit(75)  # no decode, no cleanup of a 140 GB model: the job ends at once
        if who:
            say(f"forward {forward['n'] + 1}: yield check: {who}")
    result = _forward(*args, **kwargs)
    forward["made"] = forward.get("made", 0) + 1  # forwards computed by this process
    return result


transformer.forward = forward_or_replay
transformer.register_forward_pre_hook(before_forward, with_kwargs=True)
transformer.register_forward_hook(after_forward, with_kwargs=True)

if a.block_progress:  # task 1420 on exabox: the rate inside a forward, read before its first forward ends
    block_lists = [(n, m) for n, m in transformer.named_children() if isinstance(m, torch.nn.ModuleList) and len(m) >= 8]
    if block_lists:
        blocks_name, blocks = max(block_lists, key=lambda nm: len(nm[1]))

        def block_done(i, total):
            def hook(module, args, output):
                if (i + 1) % a.block_progress == 0 or i + 1 == total:
                    seconds = time.time() - forward["t"]
                    say(f"forward {forward['n'] + 1}: block {i + 1}/{total} of {blocks_name} at {seconds:.0f}s")
                    progress(stage="block", forward=forward["n"] + 1, block=i + 1, blocks=total, seconds=round(seconds, 1))
            return hook

        for i, block in enumerate(blocks):
            block.register_forward_hook(block_done(i, len(blocks)))
        say(f"block progress: every {a.block_progress} of the {len(blocks)} modules of {blocks_name}")


def record_decode(module, name, what):
    """Passive: the decode's input is saved before the decode starts, so a run killed in its decode keeps it."""
    decode = module.decode

    @functools.wraps(decode)
    def recording_decode(latents, *args, **kwargs):
        torch.save(latents.detach().float().clone(), out / name)
        say(f"{what} (the decode's input, as the decode step hands it over): shape {tuple(latents.shape)}, "
            f"std {float(latents.float().std()):.4f}, sha256 {sha(latents)[:16]} -> {name}")
        started = time.time()
        value = decode(latents, *args, **kwargs)
        say(f"{what} decoded in {(time.time() - started) / 60:.2f} min; memory {memory()}")
        progress(stage=f"decode {what}", seconds=round(time.time() - started, 1), memory_gb=memory())
        return value

    module.decode = recording_decode


record_decode(pipe.vae, "final-latents.pt", "final video latents")
if getattr(pipe, "audio_vae", None) is not None:
    record_decode(pipe.audio_vae, "final-audio-latents.pt", "final audio latents")

# ---- the call, as examples/common.py makes it ----
rest_inputs = {p.name for p in pipe.blocks.inputs if p.name}
rest_kwargs = {k: v for k, v in call_kwargs.items() if k in rest_inputs and k not in state.values}
say(f"call: {sorted(rest_kwargs)}; recipe {recipe}")
t = time.time()
results = pipe(state=state, output=["videos", "audio", "sampling_rate"], **rest_kwargs)
say(f"pipeline call done in {(time.time() - t) / 60:.1f} min, {forward['n']} forwards; memory {memory()}")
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
clip = out / f"{a.which}.mp4"
if os.path.exists("/usr/bin/ffmpeg"):
    subprocess.run(
        ["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", str(frames_dir / "%04d.png"),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
else:  # an exabox node: the lossless frames are the record, post1420.sh encodes from them on blx04
    say("no /usr/bin/ffmpeg on this host: no clip written here, the frames are the record")
record = dict(
    which=a.which, diffusers=diffusers.__version__, torch=torch.__version__, threads=a.threads, seed=a.seed,
    height=a.height, width=a.width, num_frames=a.num_frames, frames=len(video), recipe=recipe, workflow=workflow,
    image=a.image, last_image=a.last_image, text_made_from=text_made_from, replay_only=a.replay_only,
    min_duration_official=MIN_DURATION_OFFICIAL, min_duration_lifted=a.lift_min_duration, memory_gb=memory(),
    noise_dir=a.noise_dir, noise_given=noise_given, sdpa_chunk_gb=a.sdpa_chunk_gb,
    sdpa_chunked_calls=[dict(query=q, key=k, rows=r) for q, k, r in sdpa_seen],
    final_latents_sha256=sha(torch.load(out / "final-latents.pt")),
    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
    noise_sha256=[sha(d) for d in draws], noise_shapes=[list(d.shape) for d in draws],
    video_sigmas=[float(s) for s in pipe.scheduler.sigmas], audio_sigmas=[float(s) for s in pipe.audio_scheduler.sigmas],
    forwards=forward["n"], weights=a.weights, clip=str(clip), minutes=round((time.time() - T0) / 60, 1),
)
(out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
say(f"done: {clip}")
(out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
