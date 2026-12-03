#!/usr/bin/env python
"""CPU reference for the dark middle of a LightX2V reference-mode clip with two anchored pictures (FastH3 task 1227).

The authors' code has no anchored pictures: they are FastH3's own layout (task 1115). So there is no pure reference
for job 411. This script runs the official Diffusers MiniMax-H3 modular pipeline (workflow ref2va, transformer_ref,
fp32 on CPU, dense attention) with the LightX2V ref2v adapter as an unmerged PEFT adapter, video shift 12, audio
shift 3, 5 sigma points, on the first and last picture given as two image references, in one of two arms:

anchored  the authors' model, sampler and code with ONE edit: the position ids of the packed sequence are replaced by
          our anchored layout (packing_ref2va.py: each picture's rows take the target's frame grid at the first or
          last frame's time, and take no slot on the shared clock). Says whether the dark middle is the model's own
          answer to this layout, or comes from our port (device, bf16, attention defaults).
plain     nothing edited: the two pictures are plain image references in the authors' own layout.

One setting differs from the pipeline's default in both arms: reference_image_short_edge is the clip's height, so a
picture is encoded at the target's latent size (an anchored picture must be; the default 2048 would add about 7300
rows per picture).

Recorders as in tt-project/t1124/ref1124.py (this file is that one, adapted): the noise draws, and the transformer's
inputs, outputs and seconds per forward; a relaunch reads the conditioning and the forwards on disk back.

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
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("which", choices=("anchored", "plain"))
ap.add_argument("--out", required=True)
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--model", default="/home/smarton/models/minimax-h3")
ap.add_argument("--weights", required=True)
ap.add_argument("--seed", type=int, default=44)
ap.add_argument("--height", type=int, default=256)
ap.add_argument("--width", type=int, default=448)
ap.add_argument("--num-frames", type=int, default=124, help="the official pipeline takes 120 to 360 (5 to 15 s)")
ap.add_argument("--first", required=True, help="first picture, already at --width x --height")
ap.add_argument("--last", required=True, help="last picture, already at --width x --height")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--lx-shift", type=float, default=12.0, help="video shift of our lightx2v-ref preset")
ap.add_argument("--audio-shift", type=float, default=3.0)
ap.add_argument("--dry", action="store_true", help="build the blocks and read the files, load no model")
ap.add_argument("--replay-only", action="store_true",
                help="every forward is on disk (a run killed in its decode): the transformer is loaded as stored "
                     "(bf16, half the host memory) and never called; a forward that would be computed ends the run")
a = ap.parse_args()

os.environ["HF_HUB_OFFLINE"] = "1"
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = str(a.threads)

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
    f"{a.width}x{a.height}, {a.num_frames} frames, pictures {a.first} and {a.last}")

workflow = "ref2va"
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
        keys = list(handle.keys())
        say(f"weights: {len(keys)} tensors, e.g. {keys[:2]}")
    say(f"rest components: {[c.name for c in blocks.expected_components]}; configs {blocks.expected_configs}")
    say(f"conditioner components: {[c.name for c in conditioner_blocks.expected_components]}; "
        f"configs {conditioner_blocks.expected_configs}")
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
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference  # noqa: E402
from diffusers.utils import load_image  # noqa: E402

pictures = [load_image(a.first), load_image(a.last)]
for path, picture in zip((a.first, a.last), pictures):
    if picture.size != (a.width, a.height):
        raise SystemExit(f"{path} is {picture.size}, not {a.width}x{a.height}")
    say(f"picture {path}: {picture.size}, sha256 {hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]}")
call_kwargs["references"] = [MiniMaxH3ImageReference(image=picture) for picture in pictures]


def own_size_references(p):
    """A picture is encoded at the clip's own size (see the head of this file)."""
    p.register_to_config(reference_image_short_edge=a.height)
    if p.config.reference_image_short_edge != a.height:
        raise SystemExit("reference_image_short_edge did not take")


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
    own_size_references(conditioner)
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
own_size_references(pipe)
if a.replay_only:
    # The loop keeps its latents in fp32 whatever the transformer holds (before_denoise.py), so a replayed run is
    # the same arithmetic as the run that wrote the forwards; the transformer here only fills its place.
    if not (out / "forward00.pt").exists():
        raise SystemExit("--replay-only: no forward on disk")
    pipe.load_components(**dict(load_kwargs, dtype={"transformer_ref": torch.bfloat16, "default": torch.float32}))
else:
    pipe.load_components(**load_kwargs)
must_have(pipe)
transformer = pipe.transformer_ref
say(f"components loaded in {time.time() - t:.0f}s; transformer dtype {next(transformer.parameters()).dtype}")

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
pipe.audio_scheduler.set_shift(a.audio_shift)
call_kwargs["num_inference_steps"] = 5
say(f"LightX2V adapter: {len(plan)} modules, rank {rank}, alpha {alpha}, video shift {pipe.scheduler.shift}, "
    f"audio shift {pipe.audio_scheduler.shift}, 5 sigma points")
recipe = dict(adapter="lightx2v", rank=rank, alpha=alpha, video_shift=float(pipe.scheduler.shift),
              audio_shift=float(pipe.audio_scheduler.shift), steps_passed=5)

transformer.set_attention_backend("native")
if getattr(pipe, "audio_vae", None) is not None:
    pipe.audio_vae.set_attention_backend("native")

# ---- the one edit of the anchored arm: our position ids ----
layout = {}
_build = before_denoise.MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence


def anchored_layout(text_token_tags, references, condition_latents, audio_condition_latents, num_latent_frames,
                    latent_height, latent_width, num_audio_latents, patch_size, *rest):
    """The authors' packing, then our anchored position ids (packing_ref2va.py at 51a4e808fa4c, lines 312-376):
    the clock of the generated rows starts at the text length (an anchored picture takes no slot on it), and a
    picture's rows take the target's frame grid at the first frame's time, or at
    start + span(num_latent_frames) - _ROPE_FRAME_RESCALE for the last picture."""
    tail = (num_latent_frames, latent_height, latent_width, num_audio_latents, patch_size, *rest)
    packed = list(_build(text_token_tags, references, condition_latents, audio_condition_latents, *tail))
    theirs = packed[0]
    target_only = _build(text_token_tags, [], [], [], *tail)[0]
    num_text = text_token_tags.shape[0]
    num_reference_rows, num_reference_audio_rows = packed[5], packed[6]
    frame_rows = (latent_height // patch_size[1]) * (latent_width // patch_size[2])
    if num_reference_audio_rows or num_reference_rows != 2 * frame_rows:
        raise SystemExit(f"anchored layout: {num_reference_rows} reference rows, {frame_rows} rows a frame")
    if theirs.shape[0] != target_only.shape[0] + num_reference_rows:
        raise SystemExit("anchored layout: row counts disagree")
    ours = theirs.clone()
    ours[num_text + num_reference_rows:] = target_only[num_text:]
    video_start = ours.shape[0] - num_latent_frames * frame_rows
    first_frame = ours[video_start:video_start + frame_rows]
    start = float(num_text)
    span = 0.0
    for index in range(num_latent_frames):
        span += before_denoise._ROPE_FRAME_RESCALE * before_denoise._ROPE_FRAMES_PER_LATENT[
            index % len(before_denoise._ROPE_FRAMES_PER_LATENT)]
    last_time = start + span - before_denoise._ROPE_FRAME_RESCALE
    first_rows = slice(num_text, num_text + frame_rows)
    last_rows = slice(num_text + frame_rows, num_text + 2 * frame_rows)
    ours[first_rows, 0] = start
    ours[first_rows, 1:] = first_frame[:, 1:]
    ours[last_rows, 0] = last_time
    ours[last_rows, 1:] = first_frame[:, 1:]
    layout.update(
        num_text=num_text, frame_rows=frame_rows, num_latent_frames=num_latent_frames, rows=int(ours.shape[0]),
        first_time=float(ours[first_rows, 0][0]), last_time=float(ours[last_rows, 0][0]),
        target_first_frame_time=float(ours[video_start, 0]), target_last_frame_time=float(ours[-1, 0]),
        theirs_picture_times=[float(theirs[num_text, 0]), float(theirs[num_text + frame_rows, 0])],
        theirs_target_first_frame_time=float(theirs[video_start, 0]),
        rows_changed=int((ours != theirs).any(dim=1).sum()),
    )
    say(f"anchored layout: {layout}")
    torch.save({"ours": ours, "theirs": theirs}, out / "position-ids.pt")
    packed[0] = ours
    return tuple(packed)


if a.which == "anchored":
    before_denoise.MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence = staticmethod(anchored_layout)

# ---- passive recorders ----
draws = []
_randn = before_denoise.randn_tensor


def recording_randn(*args, **kwargs):
    value = _randn(*args, **kwargs)
    draws.append(value.detach().clone())
    # the official draw order: one conditioning noise per reference in packed order, then video, then audio
    order = ("condition-first", "condition-last", "video", "audio")
    name = order[len(draws) - 1] if len(draws) <= len(order) else f"draw{len(draws)}"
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
        if a.replay_only:
            raise SystemExit(f"--replay-only: {saved.name} is on disk but its input differs from the loop's")
        say(f"{saved.name} is on disk but its input differs from the loop's: computed again")
    if a.replay_only:
        raise SystemExit(f"--replay-only: {saved.name} is not on disk")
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
clip = out / f"{a.which}.mp4"
subprocess.run(
    ["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", str(frames_dir / "%04d.png"),
     "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", str(clip)],
    check=True,
)
record = dict(
    which=a.which, diffusers=diffusers.__version__, torch=torch.__version__, threads=a.threads, seed=a.seed,
    height=a.height, width=a.width, num_frames=a.num_frames, frames=len(video), recipe=recipe, workflow=workflow,
    first=a.first, last=a.last, layout=layout, replay_only=a.replay_only,
    reference_image_short_edge=a.height,
    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
    noise_sha256=[sha(d) for d in draws], noise_shapes=[list(d.shape) for d in draws],
    video_sigmas=[float(s) for s in pipe.scheduler.sigmas], audio_sigmas=[float(s) for s in pipe.audio_scheduler.sigmas],
    forwards=forward["n"], weights=a.weights, clip=str(clip), minutes=round((time.time() - T0) / 60, 1),
)
(out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
say(f"done: {clip}")
(out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
