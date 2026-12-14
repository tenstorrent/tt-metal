#!/usr/bin/env python
"""Task 1420's copy of task 1194's ref1194.py, for the hedgehog request at the 4 s shape (107 frames, 1344x768,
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
ap.add_argument("--fold-device", action="store_true",
                help="task 1770's fold check (arm r3 only): no PEFT adapter; each target weight is folded the "
                     "device's way (ltx-rt 3dba04a274bc, pipeline_minimax_h3_turbo.py _read_transformer_state, "
                     "_add_delta and _round_bf16_stochastic; h3_adapter_loader.iter_h3_host_deltas): targets in "
                     "sorted order, fp32 weight + alpha/rank * B @ A, one stochastic rounding to bf16 from one "
                     "generator seeded 0. The rounded values run in fp32, as every other weight here does")
ap.add_argument("--replay-only", action="store_true",
                help="every forward is on disk (a run killed in its decode): the transformer is loaded as stored "
                     "(bf16, half the host memory) and never called; a forward that would be computed ends the run")
ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32",
                help="task 1876: bf16 = the block stack, context_embedder, token_refiner and norm_out in bfloat16 "
                     "(task 1843's Flash control split); the projections and the time embedder stay fp32")
ap.add_argument("--blocks-dir", default=None, help="task 1876: where forward 1's points go (default <out>/blocks-f1)")
ap.add_argument("--ref-forward", action="append", default=[],
                help="task 1876: NAME=forward00.pt of an earlier run; rel L2 and PCC of this run's v and va against it")
a = ap.parse_args()
if a.fold_device or a.which != "r3":
    raise SystemExit("blk1876: arm r3 without --fold-device only")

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
    f"{a.width}x{a.height}, {a.num_frames} frames, start frame {a.image}")

workflow = "fl2va" if a.image else "t2va"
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
BF16_PARTS = ("transformer_blocks", "context_embedder", "token_refiner", "norm_out")
if a.dtype == "bf16":  # before the adapter is added, so PEFT makes its A and B in each target's own dtype
    _t = time.time()
    for _name in BF16_PARTS:
        getattr(transformer, _name).to(torch.bfloat16)
    gc.collect()
    say(f"blk1876: {BF16_PARTS} cast to bfloat16 in {time.time() - _t:.0f}s; memory {memory()}")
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
        if a.fold_device:
            def _round_bf16_stochastic(tensor, generator):  # the tree's routine, word for word
                bits = tensor.float().contiguous().view(torch.int32)
                noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, generator=generator)
                return ((bits + noise) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)

            fold_generator = torch.Generator().manual_seed(0)
            d2 = e2 = w2 = 0.0
            cells = changed = 0
            t = time.time()
            for m in sorted(plan):  # the order of iter_h3_host_deltas: sorted by target name
                weight = modules[m].weight
                if not torch.equal(weight.detach().to(torch.bfloat16).float(), weight.detach().float()):
                    raise SystemExit(f"--fold-device: the base weight of {m} is no bf16 value")
                A, B = handle.get_tensor(plan[m]["A"]), handle.get_tensor(plan[m]["B"])
                if A.shape[0] != rank or weight.shape != (B.shape[0], A.shape[1]):
                    raise SystemExit(f"--fold-device: shapes of {m}")
                delta = 1.0 * (alpha / rank) * (B.float() @ A.float())
                exact = weight.detach().float() + delta
                folded = _round_bf16_stochastic(exact, fold_generator).float()
                d2 += float(delta.double().pow(2).sum())
                e2 += float((folded - exact).double().pow(2).sum())
                w2 += float(weight.detach().double().pow(2).sum())
                cells += folded.numel()
                changed += int((folded != weight.detach().float()).sum())
                with torch.no_grad():
                    weight.copy_(folded)
                del A, B, delta, exact, folded
            fold_stats = dict(targets=len(plan), cells=cells, cells_changed=changed, rms_delta=(d2 / cells) ** 0.5,
                              rms_rounding_error=(e2 / cells) ** 0.5, rms_weight=(w2 / cells) ** 0.5,
                              rounding_over_delta=(e2 / d2) ** 0.5, seconds=round(time.time() - t, 1))
            say(f"device-style fold: {fold_stats}")
            plan_modules, plan = plan, {}  # nothing is left for PEFT below
        else:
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
    if a.fold_device:
        plan = plan_modules
        left = [n for n, _ in transformer.named_parameters() if ".lora_" in n]
        if left:
            raise SystemExit(f"--fold-device: {len(left)} adapter parameters are on the transformer")
    say(f"LightX2V adapter: {len(plan)} modules, rank {rank}, alpha {alpha}, video shift {pipe.scheduler.shift}, "
        f"audio shift {pipe.audio_scheduler.shift}, 5 sigma points"
        f"{'; folded the device way (bf16 stochastic rounding, seed 0), no PEFT' if a.fold_device else ''}")
    recipe = dict(adapter="lightx2v", rank=rank, alpha=alpha, video_shift=float(pipe.scheduler.shift),
                  audio_shift=float(pipe.audio_scheduler.shift), steps_passed=5)
    if a.fold_device:
        recipe.update(fold="device: fp32 add, one stochastic rounding to bf16, seed 0, sorted targets", fold_stats=fold_stats)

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
    order = ("condition", "video", "audio") if a.image else ("video", "audio")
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

# ---- task 1876: passive recorders of forward 1 (task 1843's format), then a clean end ----
BD = Path(a.blocks_dir) if a.blocks_dir else out / "blocks-f1"
BD.mkdir(parents=True, exist_ok=True)
blk = {"t_block": None, "scalars": {}}


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for piece in iter(lambda: fh.read(1 << 24), b""):
            h.update(piece)
    return h.hexdigest()


def blk_save(name, value):
    f = BD / (name + ".pt")
    torch.save(value, str(f) + ".tmp")
    os.replace(str(f) + ".tmp", f)


def blk_put(name, value):
    if forward["n"] != 0:
        return
    vals = value if isinstance(value, (tuple, list)) else (value,)
    for k, v in enumerate(vals):
        if torch.is_tensor(v):
            blk_save(name + ("" if len(vals) == 1 else f".{k}"), v.detach().clone())


def blk_scalars(**more):
    blk["scalars"].update(more)
    f = BD / "scalars.json"
    Path(str(f) + ".tmp").write_text(json.dumps(blk["scalars"], indent=1, default=str) + "\n")
    os.replace(str(f) + ".tmp", f)


def blk_hook(name, also=None):
    def hook(module, args, output):
        blk_put(name, output)
        if also:
            blk_put(also, output)
    return hook


blk_points = []
for _name, _module in transformer.named_children():
    if isinstance(_module, torch.nn.ModuleList):
        continue
    _module.register_forward_hook(blk_hook(_name, "temb" if _name == "time_embedder" else None))
    blk_points.append(_name)
BLK_TOTAL = len(transformer.transformer_blocks)


def blk_block_hook(i):
    def hook(module, args, output):
        if forward["n"] != 0:
            return
        now = time.time()
        blk_put(f"block{i:02d}", output)
        took = now - (blk["t_block"] or forward["t"])
        blk["t_block"] = time.time()
        t0 = output[0] if isinstance(output, (tuple, list)) else output
        say(f"blk1876: block {i:02d} ({i + 1}/{BLK_TOTAL}) done at {now - forward['t']:.0f}s of forward 1 "
            f"(this block {took:.0f}s, save {blk['t_block'] - now:.1f}s); out {tuple(t0.shape)} {t0.dtype}; "
            f"memory {memory()}")
        progress(stage="blk1876", block=i, seconds=round(now - forward["t"], 1), block_seconds=round(took, 1))
        if i == 0:
            (BD / "B0-DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
    return hook


for _i, _block in enumerate(transformer.transformer_blocks):
    _block.register_forward_hook(blk_block_hook(_i))


def blk_runs(mask):
    """[first, last+1] runs of the true rows of a 1-d mask."""
    rows = mask.nonzero().reshape(-1).tolist()
    runs = []
    for r in rows:
        if runs and runs[-1][1] == r:
            runs[-1][1] = r + 1
        else:
            runs.append([r, r + 1])
    return runs[:64]


def blk_pre(module, args, kwargs):
    if forward["n"] != 0:
        return
    blk_save("inputs", {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()
                        if k != "attention_kwargs"})
    info = {"shapes": {k: [list(v.shape), str(v.dtype)] for k, v in kwargs.items() if torch.is_tensor(v)}}
    try:
        ts = kwargs["timestep"]
        info["timestep"] = ts.detach().float().reshape(-1).tolist()
        info["video_sigmas"] = [float(s) for s in pipe.scheduler.sigmas]
        info["audio_sigmas"] = [float(s) for s in pipe.audio_scheduler.sigmas]
        streams = {}
        for s in ("text", "audio", "video"):
            idx = kwargs[f"{s}_indices"].reshape(-1)
            streams[s] = {"rows": int(idx.numel()), "packed_first": int(idx.min()), "packed_last": int(idx.max()),
                          "packed_contiguous_ascending": bool(torch.equal(idx, torch.arange(int(idx[0]), int(idx[0]) + idx.numel(), device=idx.device))),
                          "token_tags": sorted(set(kwargs["token_tags"].reshape(-1)[idx].tolist())),
                          "timestep_indices": sorted(set(kwargs["timestep_indices"].reshape(-1)[idx].tolist()))}
        info["streams"] = streams
        info["packed_rows"] = int(kwargs["position_ids"].shape[0])
        vi = kwargs["video_indices"].reshape(-1)
        tsi = kwargs["timestep_indices"].reshape(-1)[vi]
        tags = kwargs["token_tags"].reshape(-1)[vi]
        # the start picture's condition rows inside the video stream: the rows whose timestep index (their noise
        # level) or token tag differs from the most frequent one of the stream
        main_t, main_tag = int(tsi.mode().values), int(tags.mode().values)
        info["video_stream"] = {
            "rows": int(vi.numel()), "main_timestep_index": main_t, "main_token_tag": main_tag,
            "rows_with_other_timestep_index": blk_runs(tsi != main_t),
            "rows_with_other_token_tag": blk_runs(tags != main_tag),
            "timestep_of_index": {str(i): float(v) for i, v in enumerate(ts.detach().float().reshape(-1).tolist())},
            "position_ids_first_row": kwargs["position_ids"][vi[0]].tolist(),
            "position_ids_row_1008": kwargs["position_ids"][vi[min(1008, vi.numel() - 1)]].tolist(),
            "position_ids_last_row": kwargs["position_ids"][vi[-1]].tolist(),
        }
    except Exception as error:
        info["stream_info_error"] = repr(error)
    blk_scalars(**info)
    say(f"blk1876: forward 1 starts; inputs.pt and scalars.json are in {BD}; "
        f"streams {json.dumps(info.get('streams'))}; video stream {json.dumps(info.get('video_stream'))}")


def blk_cmp(mine, theirs):
    x, y = mine.detach().double().reshape(-1), theirs.detach().double().reshape(-1)
    if x.numel() != y.numel():
        return {"error": f"sizes {x.numel()} and {y.numel()}"}
    rel = float((x - y).norm() / y.norm())
    xc, yc = x - x.mean(), y - y.mean()
    return {"rel_l2_percent": round(100 * rel, 6), "pcc": float((xc * yc).sum() / (xc.norm() * yc.norm())),
            "max_abs_diff": float((x - y).abs().max())}


def blk_post(module, args, kwargs, output):
    if forward["n"] != 1:
        return
    seconds = time.time() - forward["t"]
    blk_save("v", output[0].detach().clone())
    blk_save("va", output[1].detach().clone())
    checks = {}
    for item in a.ref_forward:
        tag, _, path = item.partition("=")
        try:
            kept = torch.load(path)
            checks[tag] = {
                "file": path, "keys": {k: (list(v.shape) if torch.is_tensor(v) else v) for k, v in kept.items()},
                "x_equal": bool(torch.equal(kept["x"], kwargs["hidden_states"].detach().float())),
                "xa_equal": bool(torch.equal(kept["xa"], kwargs["audio_hidden_states"].detach().float())),
                "v": blk_cmp(output[0], kept["v"]), "va": blk_cmp(output[1], kept["va"]),
            }
        except Exception as error:
            checks[tag] = {"file": path, "error": repr(error)}
        say(f"blk1876: CHECK v/va of this run ({a.dtype}, {a.threads} threads) against {tag}: {json.dumps(checks[tag])}")
    blk_scalars(forward_seconds=round(seconds, 1), checks=checks, memory_gb=memory(),
                noise_given=noise_given, noise_sha256=[sha(d) for d in draws],
                noise_shapes=[list(d.shape) for d in draws], sdpa_chunked_calls=[dict(query=q, key=k, rows=r) for q, k, r in sdpa_seen],
                ended=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    say(f"blk1876: forward 1 took {seconds / 60:.2f} min and is on disk ({BD}): ending here (no later forward, no decode)")
    for d in (out, BD):
        (d / "DONE-f1").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
    sys.stdout.flush()
    os._exit(0)


transformer.register_forward_pre_hook(blk_pre, with_kwargs=True)
transformer.register_forward_hook(blk_post, with_kwargs=True)
_split = {}
for _n, _p in transformer.named_parameters():
    _key = _n.split(".")[0] + (" (adapter)" if ".lora_" in _n else "")
    _split.setdefault(_key, set()).add(str(_p.dtype).replace("torch.", ""))
_split = {k: sorted(v) for k, v in _split.items()}
try:
    import peft as _peft
    _peft_version = _peft.__version__
except Exception:
    _peft_version = None
_files = {}
for _label, _path in ([("text-state.pt", out / "text-state.pt"), ("adapter", Path(a.weights)), ("image", Path(a.image)),
                       ("prompt_file", Path(a.prompt_file))]
                      + ([(f"noise-dir/{n}.pt", Path(a.noise_dir) / f"{n}.pt") for n in ("condition", "video", "audio")]
                         if a.noise_dir else [])):
    try:
        _files[_label] = {"path": str(_path), "sha256": file_sha(_path), "bytes": _path.stat().st_size}
    except Exception as error:
        _files[_label] = {"path": str(_path), "error": repr(error)}
blk_scalars(task=1876, arm=a.which, dtype=a.dtype, dtype_split=_split, bf16_parts=list(BF16_PARTS) if a.dtype == "bf16" else [],
            threads=a.threads, torch_threads=torch.get_num_threads(), cpus=sorted(os.sched_getaffinity(0)),
            torch=torch.__version__, diffusers=diffusers.__version__, peft=_peft_version, adapter="PEFT LoraConfig, unmerged (ref1770.py's own route)",
            recipe=recipe, files=_files, seed=a.seed, height=a.height, width=a.width, num_frames=a.num_frames,
            lx_shift=a.lx_shift, sdpa_chunk_gb=a.sdpa_chunk_gb, blocks=BLK_TOTAL, top_level_points=blk_points,
            host=os.uname().nodename, started=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
say(f"blk1876: recording forward 1 into {BD}; dtype {a.dtype}; parameter dtypes by part {json.dumps(_split)}; "
    f"top-level points {blk_points}; {BLK_TOTAL} blocks; peft {_peft_version}; files {json.dumps({k: v.get('sha256', v.get('error'))[:16] for k, v in _files.items()})}")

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
    image=a.image, replay_only=a.replay_only,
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
