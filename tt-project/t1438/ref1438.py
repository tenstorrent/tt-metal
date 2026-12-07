#!/usr/bin/env python
"""Task 1438's copy of task 1420's ref1420.py, for the hedgehog first+last request at 175 frames (7.29 s, 1344x768,
LightX2V 4 forwards, arm r3). Added here; the rest below is task 1420's file unchanged, its text included:
  --last-image      the last picture: with --image the authors' first+last request (workflow fl2va, before_encoder.py
                    takes the keyframes as (image, last_image) with anchors (first, last)). The start noise files then
                    hold one more draw, condition-last.pt, taken in the authors' own order (first, last, video, audio).
  --text-only       stop once text-state.pt is written (the text encoder runs on blx04, the transformer on the box).
  after the clip    RENDER-DONE; ref.yuv (the clip's frames in the raw layout of the device clips, yuv1438.py); then
                    x0 after each forward, x0 = x + (1 - t) * v on the video rows (the scheduler's own denoised
                    estimate, scheduling_minimax_h3.py:264-268; the model's output points at the data), unpacked and
                    decoded as the authors' decode step does it (decoders.py:104-119 and 183-193, float32, no autocast
                    on a CPU), kept as x0-fK.pt and x0-fK.yuv. The log has two checks of that arithmetic: each x0
                    stepped as the scheduler steps it against the next forward's saved input, and the last x0 against
                    the latents the clip was decoded from. --no-x0 skips it; --held-tool measures each as it lands.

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
ap.add_argument("which", choices=("r1", "r3"))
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
ap.add_argument("--last-image", default=None, help="task 1438: last frame, with --image the first+last request")
ap.add_argument("--text-only", action="store_true",
                help="task 1438: stop once text-state.pt is written (the text encoder runs on blx04, the rest on the box)")
ap.add_argument("--no-x0", action="store_true", help="task 1438: skip the decode of x0 after each forward")
ap.add_argument("--x0-decode-last", action="store_true",
                help="task 1438: decode the last forward's x0 even when it equals the final latents bit for bit (the "
                     "small dry run: proves the x0 decode gives the pipeline's own frames)")
ap.add_argument("--held-tool", default=None,
                help="task 1438: an unchanged copy of task 1432's pulse1432.py; at 1344x768 its held row is made for "
                     "the clip and for each x0 decode as soon as the raw frames exist")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--lx-shift", type=float, default=6.0)
ap.add_argument("--lift-min-duration", action="store_true",
                help="task 1185: lift the official pipeline's 5 s lower limit on the clip length (min_duration -> 0)")
ap.add_argument("--noise-dir", default=None,
                help="task 1420: condition.pt, video.pt and audio.pt made by noise1420.py with the ltx-rt tree's own "
                     "noise call; each takes the place of the authors' own draw of the same name (which is still "
                     "made, so the generator moves as in the authors' run, and is compared with it in the log)")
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


prompt = Path(a.prompt_file).read_text()
say(f"{a.which}: diffusers {diffusers.__version__}, torch {torch.__version__}, {a.threads} threads, "
    f"prompt sha256 {hashlib.sha256(prompt.encode()).hexdigest()[:16]} ({len(prompt)} chars), seed {a.seed}, "
    f"{a.width}x{a.height}, {a.num_frames} frames, start frame {a.image}, last frame {a.last_image}")

workflow = "fl2va" if (a.image or a.last_image) else "t2va"
if a.which == "r1":
    from hyperflow_h3 import hyperflow_blocks, load_hyperflow_lora

    blocks = hyperflow_blocks(workflow)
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
if a.last_image:  # task 1438
    from diffusers.utils import load_image

    call_kwargs["last_image"] = load_image(a.last_image)
    say(f"last frame {a.last_image}: {call_kwargs['last_image'].size}, sha256 "
        f"{hashlib.sha256(Path(a.last_image).read_bytes()).hexdigest()[:16]}")

# ---- text encoder ----
# The conditioning is kept beside the outputs, so a relaunch after a later failure does not load the encoder again.
text_state = out / "text-state.pt"
if text_state.exists():
    from diffusers.modular_pipelines.modular_pipeline import PipelineState

    state = PipelineState(**torch.load(text_state, weights_only=False))
    say(f"conditioning read from {text_state.name}; state keys {sorted(state.values)}")
else:
    t = time.time()
    conditioner = conditioner_blocks.init_pipeline(a.model, components_manager=None)
    conditioner.load_components(**load_kwargs)
    must_have(conditioner)
    say(f"text encoder loaded in {time.time() - t:.0f}s")
    t = time.time()
    cond_inputs = {p.name for p in conditioner.blocks.inputs if p.name}
    state = conditioner(**{k: v for k, v in call_kwargs.items() if k in cond_inputs and k != "generator"})
    say(f"conditioned in {time.time() - t:.0f}s; state keys {sorted(state.values)}")
    progress(stage="text", seconds=round(time.time() - t, 1))
    torch.save(dict(values=state.values, kwargs_mapping=state.kwargs_mapping), text_state)
    del conditioner
    gc.collect()
if a.text_only:  # task 1438
    say(f"--text-only: {text_state} is written; nothing else runs")
    sys.exit(0)

# ---- the rest: transformer, VAEs ----
t = time.time()
pipe = blocks.init_pipeline(a.model, components_manager=None)
if a.replay_only:
    # The loop keeps its latents in fp32 whatever the transformer holds (before_denoise.py), so a replayed run is
    # the same arithmetic as the run that wrote the forwards; the transformer here only fills its place.
    if not (out / "forward00.pt").exists():
        raise SystemExit("--replay-only: no forward on disk")
    pipe.load_components(**dict(load_kwargs, dtype={"transformer": torch.bfloat16, "default": torch.float32}))
else:
    pipe.load_components(**load_kwargs)
must_have(pipe)
transformer = pipe.transformer
say(f"components loaded in {time.time() - t:.0f}s; transformer dtype {next(transformer.parameters()).dtype}; memory {memory()}")
say(f"clip length limits of the pipeline: min_duration {pipe.min_duration} s (the authors' {MIN_DURATION_OFFICIAL} s"
    f"{', lifted by --lift-min-duration' if a.lift_min_duration else ''}), max_duration {pipe.max_duration} s")
if a.lift_min_duration and pipe.min_duration != 0.0:
    raise SystemExit("--lift-min-duration did not reach this pipeline class")

if a.which == "r1":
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
    # the official draw order: the start frame's conditioning noise first (fl2va only), then video, then audio
    # task 1438: with a start and a last picture one draw per keyframe in packed order (first, last), then video,
    # then audio (before_denoise.py:941-954 and 778-868)
    order = tuple(n for n, used in (("condition", a.image), ("condition-last", a.last_image)) if used) + ("video", "audio")
    name = order[len(draws)] if len(draws) < len(order) else f"draw{len(draws) + 1}"
    if a.noise_dir:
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


def after_forward(module, args, kwargs, output):
    seconds = time.time() - forward["t"]
    i = forward["n"]
    forward["n"] += 1
    timestep = kwargs.get("timestep")
    if forward.pop("replayed", False):
        say(f"forward {i + 1}: read back from forward{i:02d}.pt (its input equals the loop's)")
        return
    torch.save(
        {
            "x": kwargs["hidden_states"].detach().float().clone(),
            "xa": kwargs["audio_hidden_states"].detach().float().clone(),
            "timestep": None if timestep is None else timestep.detach().float().clone(),
            "v": output[0].detach().float().clone(),
            "va": output[1].detach().float().clone(),
            "seconds": seconds,
        },
        out / f"forward{i:02d}.pt",
    )
    say(f"forward {i + 1}: {seconds / 60:.2f} min; timesteps {None if timestep is None else timestep.tolist()}; "
        f"x {tuple(kwargs['hidden_states'].shape)} std {float(kwargs['hidden_states'].float().std()):.4f}; "
        f"memory {memory()}")
    progress(stage="forward", index=i + 1, seconds=round(seconds, 1), memory_gb=memory())


_forward = transformer.forward


@functools.wraps(_forward)  # the official loop reads the layout arguments off forward's signature
def forward_or_replay(*args, **kwargs):
    saved = out / f"forward{forward['n']:02d}.pt"
    if saved.exists():
        kept = torch.load(saved)
        if torch.equal(kept["x"], kwargs["hidden_states"].float()) and torch.equal(
            kept["xa"], kwargs["audio_hidden_states"].float()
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


plain_vae_decode = pipe.vae.decode  # task 1438: the x0 decodes below call this, so final-latents.pt stays the clip's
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
    image=a.image, last_image=a.last_image, replay_only=a.replay_only,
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
(out / "RENDER-DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
say(f"render done: {clip}")

# ---- task 1438: the clip as raw frames in the device clips' layout, then x0 after each forward through the authors'
# decode step (decoders.py:104-119 unpack, 183-193 decode), each measured at once where a copy of pulse1432.py is given
yuv_tool = Path(__file__).with_name("yuv1438.py")


def held_row(name, path):
    """First pass on this host; the rows of the verdict are made again on blx04 from the fetched files."""
    if not a.held_tool or (a.height, a.width) != (768, 1344):
        return
    listing = out / f"held-{name}.list"
    listing.write_text(f"{name}|{a.which}-cpu-fp32|{forward['n']}|{path}\n")
    run = subprocess.run([sys.executable, "-I", a.held_tool, "held", str(out / "held-box.jsonl"), str(listing)],
                         capture_output=True, text=True)
    say(f"held: {(run.stdout.strip() or run.stderr.strip()[-300:])[:400]}")


if yuv_tool.exists():
    import importlib.util

    spec = importlib.util.spec_from_file_location("yuv1438", yuv_tool)  # -I keeps this folder off sys.path
    yuv1438 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(yuv1438)
    if not (out / "ref.yuv").exists():
        say(f"ref.yuv: {yuv1438.write_yuv(video, out / 'ref.yuv')} frames, yuv420p BT.601 limited range")
        held_row("ref", out / "ref.yuv")
    if not a.no_x0:
        final = torch.load(out / "final-latents.pt")  # the decode's input: (1, channels, frames, height, width)
        channels, lat_t, lat_h, lat_w = final.shape[1:]
        patch_t, patch_h, patch_w = pipe.patch_size
        video_rows = (lat_t // patch_t) * (lat_h // patch_h) * (lat_w // patch_w)
        latents_mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1)
        latents_std = torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1)
        pixel_mean = torch.tensor(pipe.pixel_mean).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor(pipe.pixel_std).view(1, -1, 1, 1, 1)
        sigmas, timesteps = pipe.scheduler.sigmas.float(), pipe.scheduler.timesteps.float()
        for k in range(1, forward["n"] + 1):
            if (out / f"x0-f{k}.done").exists():
                continue
            saved = torch.load(out / f"forward{k - 1:02d}.pt")
            x, v = saved["x"][0].float(), saved["v"][0].float()
            cond = x.shape[0] - video_rows
            # scheduling_minimax_h3.py:264-268: denoised = sample + (1 - timestep) * model_output (the model's
            # output points at the data, so the sign is +), then prev = r * sample + (1 - r) * denoised
            sigma = 1 - timesteps[k - 1]
            x0 = x[cond:] + sigma * v[cond:]
            if k < forward["n"]:
                r = sigmas[k] / sigmas[k - 1]
                after = torch.load(out / f"forward{k:02d}.pt")["x"][0].float()[cond:]
                check = f"its step against forward {k + 1}'s input: max |diff| {float((r * x[cond:] + (1 - r) * x0 - after).abs().max()):.3g}"
            else:
                check = "the last forward"
            rows = x0.reshape(-1, lat_t // patch_t, lat_h // patch_h, lat_w // patch_w, channels, patch_t, patch_h, patch_w)
            latents = rows.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(-1, channels, lat_t, lat_h, lat_w).contiguous()
            latents = latents * latents_std + latents_mean
            gap = float((latents - final).abs().max())
            torch.save(x0.clone(), out / f"x0-f{k}.pt")
            say(f"x0 after forward {k}: sigma {float(sigma):.6f}, {cond} keyframe rows left out, std {float(x0.std()):.4f}, "
                f"{check}; against the clip's final latents: max |diff| {gap:.3g}")
            target = out / f"x0-f{k}.yuv"
            if k == forward["n"] and gap == 0 and not a.x0_decode_last:
                # bit for bit the latents the clip was decoded from: the same decode gives the same frames
                if target.exists():
                    target.unlink()
                os.link(out / "ref.yuv", target)
                say(f"x0 after forward {k} equals the final latents bit for bit: x0-f{k}.yuv is ref.yuv")
            else:
                started = time.time()
                with torch.no_grad():
                    decoded = plain_vae_decode(latents, return_dict=False)[0]
                    decoded = (decoded.float() * pixel_std + pixel_mean).clamp(0, 1)
                    x0_frames = pipe.video_processor.postprocess_video(decoded, output_type="pil")[0]
                count = yuv1438.write_yuv(x0_frames, target)
                say(f"x0 after forward {k} decoded in {(time.time() - started) / 60:.2f} min: {count} frames -> {target.name}; "
                    f"memory {memory()}")
                if k == forward["n"]:
                    same = (out / "ref.yuv").read_bytes() == target.read_bytes()
                    say(f"decode check: the decode of the last forward's x0 {'equals' if same else 'DIFFERS FROM'} the clip's frames")
                del decoded, x0_frames
                gc.collect()
            progress(stage=f"x0 f{k}", sigma=float(sigma), final_gap=gap)
            held_row(f"x0-f{k}", target)
            (out / f"x0-f{k}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
say(f"done: {clip}")
(out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
