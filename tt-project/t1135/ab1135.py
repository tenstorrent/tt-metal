#!/usr/bin/env python
"""Arm B of task 1135's A/B: the authors' HyperFlow run with our loader's weights in place of the exact merge.

This file is tt-project/t1124/ref1124.py (task 1124's reference run with the authors' code) plus three additions,
each marked `# t1135`; `diff tt-project/t1124/ref1124.py tt-project/t1135/ab1135.py` shows nothing else:
  --ours-dir  a folder of <base key>.pt files, the bf16 weights our loader hands to the device (saved by
              `merge1135.py hash`). After the authors' loader has added the adapter as a side branch, every adapted
              Linear that has a file gets that weight (as fp32, exact) as its base weight and its side branch set
              to zero. Arm A (task 1124's ref-r1) keeps the side branch on the unchanged base weight, which is the
              exact merge with no rounding. The two time embedders have no file: we merge them in fp32 on the host,
              so they keep the side branch in both arms.
  --pair      arm A's output folder: its saved conditioning is copied in, the start noise is checked equal to its
              noise, and each forward's input and output are compared with its saved forward.
  --name      the clip's file name.
"""
import argparse
import functools
import gc
import hashlib
import json
import os
import subprocess
import sys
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
ap.add_argument("--dry", action="store_true", help="build the blocks and read the files, load no model")
ap.add_argument("--ours-dir", default=None, help="t1135: our loader's bf16 weights, one <base key>.pt each")
ap.add_argument("--ours-count", type=int, default=312, help="t1135: how many weights --ours-dir must replace")
ap.add_argument("--pair", default=None, help="t1135: the other arm's output folder (conditioning, noise, forwards)")
ap.add_argument("--name", default=None, help="t1135: the clip's file name without .mp4 (default: r1 or r3)")
a = ap.parse_args()

os.environ["HF_HUB_OFFLINE"] = "1"
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = str(a.threads)
sys.path.insert(0, a.hyperflow_src)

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


def say(text):
    line = f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.0f}s] {text}"
    print(line, flush=True)
    with open(out / "run.log", "a") as fh:
        fh.write(line + "\n")


def progress(**row):
    row["unix"] = round(time.time(), 1)
    with open(out / "progress.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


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

# t1135: the other arm's conditioning, so both arms start from the same text state
if a.pair and not (out / "text-state.pt").exists():
    import shutil

    shutil.copyfile(Path(a.pair) / "text-state.pt", out / ".text-state.pt.tmp")
    os.replace(out / ".text-state.pt.tmp", out / "text-state.pt")
    say(f"conditioning copied from {a.pair}")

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
pipe.load_components(**load_kwargs)
must_have(pipe)
transformer = pipe.transformer
say(f"components loaded in {time.time() - t:.0f}s; transformer dtype {next(transformer.parameters()).dtype}")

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

# t1135: our loader's weights in place of base weight + side branch
if a.ours_dir:
    t = time.time()
    modules = dict(transformer.named_modules())
    wrapped = {n for n, m in modules.items() if hasattr(m, "base_layer") and hasattr(m, "lora_B")}
    files = sorted(Path(a.ours_dir).glob("*.weight.pt"))
    swapped, checked = set(), []
    for index, path in enumerate(files):
        name = path.name[: -len(".weight.pt")]
        if name not in wrapped:
            raise SystemExit(f"{path.name}: {name} carries no adapter in the authors' model")
        module = modules[name]
        ours = torch.load(path)
        weight = module.base_layer.weight
        if ours.dtype != torch.bfloat16 or ours.shape != weight.shape:
            raise SystemExit(f"{path.name}: {ours.dtype} {tuple(ours.shape)} against {tuple(weight.shape)}")
        if index % 39 == 0:  # a few layers: our weight against the exact sum the authors' side branch stands for
            (adapter,) = module.lora_B.keys()
            delta = module.scaling[adapter] * (module.lora_B[adapter].weight.double() @ module.lora_A[adapter].weight.double())
            exact = weight.double() + delta
            checked.append((name, float((ours.double() - exact).norm() / exact.norm()),
                            float(delta.norm() / exact.norm())))
            del delta, exact
        with torch.no_grad():
            weight.copy_(ours.float())
            for branch in module.lora_B.values():
                branch.weight.zero_()
        swapped.add(name)
    left = sorted(wrapped - swapped)
    say(f"our loader's weights: {len(swapped)} adapted Linears replaced in {time.time() - t:.0f}s, side branch zeroed; "
        f"{len(left)} keep the side branch: {left}")
    for name, error, size in checked:
        say(f"  {name}: ours against the exact sum {error:.3e} of the weight's size; the adapter's change {size:.3e}")
    if len(swapped) != a.ours_count:
        raise SystemExit(f"expected {a.ours_count} replaced, got {len(swapped)}")
    if any(not 1e-5 < error < 5e-3 for _, error, _ in checked):
        raise SystemExit("a replaced weight is not within bf16 rounding of the exact sum: wrong file for this layer?")
    progress(stage="ours", replaced=len(swapped), left=left, checked=checked)
    gc.collect()

transformer.set_attention_backend("native")
if getattr(pipe, "audio_vae", None) is not None:
    pipe.audio_vae.set_attention_backend("native")

# ---- passive recorders ----
draws = []
_randn = before_denoise.randn_tensor


def recording_randn(*args, **kwargs):
    value = _randn(*args, **kwargs)
    draws.append(value.detach().clone())
    # the official draw order: the start frame's conditioning noise first (fl2va only), then video, then audio
    order = ("condition", "video", "audio") if a.image else ("video", "audio")
    name = order[len(draws) - 1] if len(draws) <= len(order) else f"draw{len(draws)}"
    torch.save(value.detach().clone(), out / f"noise-{name}.pt")
    say(f"noise draw {len(draws)} ({name}): shape {tuple(value.shape)}, sha256 {sha(value)[:16]}")
    if a.pair:  # t1135: both arms must start from the same noise
        if not torch.equal(torch.load(Path(a.pair) / f"noise-{name}.pt"), value):
            raise SystemExit(f"noise draw {name} differs from {a.pair}'s")
        say(f"  equal to {a.pair}'s noise-{name}.pt")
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
    if a.pair and (Path(a.pair) / f"forward{i:02d}.pt").exists():  # t1135: this forward against the other arm's
        kept = torch.load(Path(a.pair) / f"forward{i:02d}.pt")

        def rel(mine, theirs):
            return float((mine.float() - theirs).norm() / theirs.norm())

        row = dict(same_input=bool(torch.equal(kept["x"], kwargs["hidden_states"].float())),
                   x_rel=rel(kwargs["hidden_states"], kept["x"]), v_rel=rel(output[0], kept["v"]),
                   xa_rel=rel(kwargs["audio_hidden_states"], kept["xa"]), va_rel=rel(output[1], kept["va"]),
                   v_cos=float(torch.nn.functional.cosine_similarity(
                       output[0].float().flatten(), kept["v"].flatten(), dim=0)))
        say(f"forward {i + 1} against {a.pair}: {row}")
        progress(stage="pair", index=i + 1, **row)
        del kept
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
        out / f".forward{i:02d}.pt.tmp",
    )
    os.replace(out / f".forward{i:02d}.pt.tmp", out / f"forward{i:02d}.pt")  # a stop during the save leaves no half file
    say(f"forward {i + 1}: {seconds / 60:.2f} min; timesteps {None if timestep is None else timestep.tolist()}; "
        f"x {tuple(kwargs['hidden_states'].shape)} std {float(kwargs['hidden_states'].float().std()):.4f}")
    progress(stage="forward", index=i + 1, seconds=round(seconds, 1))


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
        say(f"{saved.name} is on disk but its input differs from the loop's: computed again")
    return _forward(*args, **kwargs)


transformer.forward = forward_or_replay
transformer.register_forward_pre_hook(before_forward, with_kwargs=True)
transformer.register_forward_hook(after_forward, with_kwargs=True)

# ---- the call, as examples/common.py makes it ----
rest_inputs = {p.name for p in pipe.blocks.inputs if p.name}
rest_kwargs = {k: v for k, v in call_kwargs.items() if k in rest_inputs and k not in state.values}
say(f"call: {sorted(rest_kwargs)}; recipe {recipe}")
t = time.time()
results = pipe(state=state, output=["videos", "audio", "sampling_rate"], **rest_kwargs)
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
clip = out / f"{a.name or a.which}.mp4"
subprocess.run(
    ["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", str(frames_dir / "%04d.png"),
     "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", str(clip)],
    check=True,
)
record = dict(
    which=a.which, diffusers=diffusers.__version__, torch=torch.__version__, threads=a.threads, seed=a.seed,
    height=a.height, width=a.width, num_frames=a.num_frames, frames=len(video), recipe=recipe, workflow=workflow,
    image=a.image, ours_dir=a.ours_dir, pair=a.pair,
    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
    noise_sha256=[sha(d) for d in draws], noise_shapes=[list(d.shape) for d in draws],
    video_sigmas=[float(s) for s in pipe.scheduler.sigmas], audio_sigmas=[float(s) for s in pipe.audio_scheduler.sigmas],
    forwards=forward["n"], weights=a.weights, clip=str(clip), minutes=round((time.time() - T0) / 60, 1),
)
(out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
say(f"done: {clip}")
(out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
