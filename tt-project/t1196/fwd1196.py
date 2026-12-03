#!/usr/bin/env python
"""t1196: a copy of tt-project/t1190/fwd1190.py that reads several arms' rows in one process, each for a choice of
blocks (--force 'name=DIR:blocks;...', left-<name>.json per arm), with the attention's parts for the blocks whose q, k
and attention output the device kept (force_passes, extras). The run ends after the arms: no forward is kept.

t1190: a copy of tt-project/t1161/fwd1161.py whose force_passes is replaced (--left-temb, --left-keep, --left-check;
see force_passes). Everything else is task 1161's text, kept as it was.

t1161: tt-project/t1124/ref1124.py with three additions. cpurun1161.sh runs it on r3's setup.
--stop-after N           the run ends once N forwards are on disk (with a text-state.pt whose prompt embeddings
                         mkstate1161.py swapped: the embeddings arms).
--transformer-dtype bf16 the transformer loaded in bfloat16 as the authors' examples load it for a GPU (their
                         _keep_in_fp32_modules stay fp32): what bf16 arithmetic alone does to a forward.
--merge port             r3 only: no PEFT adapter; each target weight is W + (alpha / rank) * B @ A in fp32, rounded
                         to bf16 as our port rounds it (pipeline_minimax_h3_turbo.py: _round_bf16_stochastic, one
                         generator seeded 0, targets in sorted order), then run in fp32.
--force DIR              forward 1 with a device forward's rows forced in (DIR: the block dumps of drive_t1161.py's blk
                         arm); see force_passes. The run ends after it: forward00.pt is the device's block stack under
                         this code's output head, swKK/forward00.pt the device's first KK blocks under this code's rest.

CPU reference clips made with code that is not ours (FastH3 task 1124, user order o410).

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
import copy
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
ap.add_argument("--replay-only", action="store_true",
                help="every forward is on disk (a run killed in its decode): the transformer is loaded as stored "
                     "(bf16, half the host memory) and never called; a forward that would be computed ends the run")
ap.add_argument("--stop-after", type=int, default=0,
                help="t1161: end the run once this many forwards are on disk (0: the whole clip)")
ap.add_argument("--transformer-dtype", choices=("fp32", "bf16"), default="fp32")
ap.add_argument("--merge", choices=("peft", "port"), default="peft")
ap.add_argument("--encoder-dtype", choices=("fp32", "bf16"), default="fp32",
                help="t1161: the text encoder's dtype (its released files are bf16); the conditioning is kept as fp32")
ap.add_argument("--block-rows", type=int, default=0,
                help="t1161: keep every Nth row of the block stack's input and of each block's output at forward 1 "
                     "(blocks00.pt)")
ap.add_argument("--force", default=None,
                help="t1196: the device's block dumps of forward 1, one or more arms: 'name=DIR[:blocks];name=DIR"
                     "[:blocks]', blocks 0-based as '0,29-49' (none given: all). Each arm is read in turn in this one "
                     "process and writes left-<name>.json; an arm whose file is complete is skipped")
ap.add_argument("--force-switch", default="0,48,24,36,12",
                help="--force: the blocks at which the device's rows are handed to this code, in run order")
ap.add_argument("--force-ref-rows", default=None,
                help="--force: blocks00.pt of an unforced run (--block-rows), for the difference built up so far")
ap.add_argument("--left-temb", required=True,
                help="t1190: the device's time embedding (drive_t1161.py's embedder dump, key linear_2), given to "
                     "every block in place of this code's")
ap.add_argument("--left-keep", default=None, help="t1190: folder for the op outputs and AdaLN tables of both arms")
ap.add_argument("--left-check", default="0",
                help="t1190: blocks whose figure with this code's own time embedding is computed again (task 1161's "
                     "force.json holds it: a check that this copy measures the same thing)")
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
    conditioner.load_components(**dict(load_kwargs, dtype=torch.bfloat16 if a.encoder_dtype == "bf16" else torch.float32))
    must_have(conditioner)
    say(f"text encoder loaded in {time.time() - t:.0f}s")
    t = time.time()
    cond_inputs = {p.name for p in conditioner.blocks.inputs if p.name}
    state = conditioner(**{k: v for k, v in call_kwargs.items() if k in cond_inputs and k != "generator"})
    say(f"conditioned in {time.time() - t:.0f}s; state keys {sorted(state.values)}")
    progress(stage="text", seconds=round(time.time() - t, 1))
    for key, value in list(state.values.items()):
        if torch.is_tensor(value) and value.dtype == torch.bfloat16:
            state.values[key] = value.float()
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
elif a.transformer_dtype == "bf16":
    pipe.load_components(**dict(load_kwargs, dtype={"transformer": torch.bfloat16, "default": torch.float32}))
else:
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
        if a.merge == "port":
            # our port's merge, pipeline_minimax_h3_turbo.py (_read_transformer_state, _add_delta), on fp32 copies
            # of the checkpoint's bf16 weights
            def round_bf16_stochastic(tensor, generator):
                bits = tensor.float().contiguous().view(torch.int32)
                noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, generator=generator)
                return ((bits + noise) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)

            generator = torch.Generator().manual_seed(0)
            for module in sorted(plan):
                weight = modules[module].weight
                assert weight.dtype == torch.float32 and torch.equal(weight, weight.to(torch.bfloat16).float())
                delta = (alpha / rank) * (handle.get_tensor(plan[module]["B"]).float()
                                          @ handle.get_tensor(plan[module]["A"]).float())
                weight.copy_(round_bf16_stochastic(weight + delta, generator).float())
            say(f"LightX2V adapter merged our port's way into {len(plan)} weights (fp32 sum, stochastic bf16 rounding)")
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
            say(f"adapter parameters are {sorted({str(parameters[n].dtype) for n in tensors})}")
    pipe.scheduler.set_shift(a.lx_shift)
    call_kwargs["num_inference_steps"] = 5
    say(f"LightX2V adapter: {len(plan)} modules, rank {rank}, alpha {alpha}, video shift {pipe.scheduler.shift}, "
        f"audio shift {pipe.audio_scheduler.shift}, 5 sigma points")
    recipe = dict(adapter="lightx2v", rank=rank, alpha=alpha, video_shift=float(pipe.scheduler.shift),
                  audio_shift=float(pipe.audio_scheduler.shift), steps_passed=5, merge=a.merge,
                  transformer_dtype=a.transformer_dtype)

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
    if block_rows:
        torch.save({"every": a.block_rows, "rows": torch.stack(block_rows)}, out / f"blocks{i:02d}.pt")
        block_rows.clear()
    say(f"forward {i + 1}: {seconds / 60:.2f} min; timesteps {None if timestep is None else timestep.tolist()}; "
        f"x {tuple(kwargs['hidden_states'].shape)} std {float(kwargs['hidden_states'].float().std()):.4f}")
    progress(stage="forward", index=i + 1, seconds=round(seconds, 1))
    if a.stop_after and forward["n"] >= a.stop_after:
        say(f"--stop-after {a.stop_after}: forward{i:02d}.pt is on disk, the run ends here")
        (out / "stopped").write_text(f"{forward['n']}\n")
        raise SystemExit(0)


block_rows = []
if a.block_rows:
    def keep_rows(rows):
        if forward["n"] == 0:
            block_rows.append(rows[0, :: a.block_rows].detach().float().clone())

    transformer.transformer_blocks[0].register_forward_pre_hook(lambda module, args: keep_rows(args[0]))
    for block in transformer.transformer_blocks:
        block.register_forward_hook(lambda module, args, output: keep_rows(output))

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




def rope_channel_permutation(head_dim, rotary_dim):
    """The port's order of a head's channels in q and k (attention_minimax_h3.py's function of this name): device
    channel j holds the authors' channel perm[j]."""
    half = rotary_dim // 2
    rotary = torch.stack([torch.arange(half), torch.arange(half) + half], dim=1).flatten()
    return torch.cat([rotary, torch.arange(rotary_dim, head_dim)])


def force_passes(args, kwargs, arm, src, sel):
    """t1196: task 1190's reader on one arm's rows (`src`), for the blocks of `sel` only: every other block hands its
    input on untouched (each read block is given the device's own input rows, so the blocks do not depend on each
    other). The comparisons go to left-<arm>.json. extras (blocks with bNN.q.pt): the attention's parts, each given
    the device's rows before it (see `parts`).
    t1190: forward 1 with the device's rows forced in and the device's time embedding (--left-temb) given to every
    block. left.json holds the comparisons (rel: rms of the difference over the rms of the fp32 value; gain: the
    compared value projected on the fp32 one). Every block is given the device's input rows of that block. Per block:
      own.D       the device's output against this code's fp32 block, of the block's change of the rows
      own.A       this code's block in bf16 (a deep copy cast to bfloat16, given the same rows and the same fp32 time
                  embedding and RoPE table, as the authors' bf16 pipeline keeps them) against the fp32 block
      own.floor   the fp32 output rounded to bf16, against itself
      own.direct  the device's output against the bf16 block's
    and for the blocks with stage dumps the same four per op (stages), each op given the device's rows before it:
    norm1 and norm2 on the norm's output after the AdaLN scale and shift, attention and ff on the update they add
    (gate included). check: blocks of --left-check with this code's own time embedding, as task 1161 measured them.
    --left-keep: tabNN.pt (the AdaLN tables: fp32 and bf16 with the device's time embedding, fp32 with this code's)
    and bNN.ops.pt (norm outputs before the scale and shift, attention and ff outputs before the gate, both arms).
    The last block's output is replaced by the device's, as in task 1161's script; forward00.pt is not a result of
    this task."""
    blocks = transformer.transformer_blocks
    nb, n = len(blocks), kwargs["position_ids"].shape[0]
    kinds = ("video", "audio", "text")
    bf16 = torch.bfloat16
    tag = torch.empty(n, dtype=torch.long)
    for i, kind in enumerate(kinds):
        tag[kwargs[f"{kind}_indices"]] = i
    keepdir = Path(a.left_keep) if a.left_keep else None
    if keepdir is not None:
        keepdir.mkdir(parents=True, exist_ok=True)
    check = {int(v) for v in a.left_check.split(",") if v != ""}
    temb_dev = torch.load(a.left_temb, weights_only=True)["linear_2"].reshape(1, -1).float()
    flags = set()
    for line in open("/proc/cpuinfo"):
        if line.startswith("flags"):
            flags = {f for f in line.split() if "bf16" in f}
            break
    report = {"arm": arm, "selected": sorted(sel), "extras": {}, "dumps": str(src), "rows": n, "left_temb": a.left_temb, "cpu_bf16_flags": sorted(flags),
              "rows_per_kind": {kind: int((tag == i).sum()) for i, kind in enumerate(kinds)},
              "blocks": [], "stages": {}, "check": {}}

    def dev(name):
        return torch.load(src / f"{name}.pt", weights_only=True)

    def cmp(x, ref, base=None):
        row = {}
        for i, kind in enumerate(kinds):
            m = tag == i
            d, r = x[m].double(), ref[m].double()
            if base is not None:
                d, r = d - base[m].double(), r - base[m].double()
            row[kind] = {"rel": float((d - r).norm() / r.norm()), "gain": float((d * r).sum() / (r * r).sum()),
                         "pcc": float(torch.corrcoef(torch.stack([d.flatten(), r.flatten()]))[0, 1]),
                         "rms": float(r.pow(2).mean().sqrt())}
        return row

    def quad(v_dev, v16, v32, base=None):
        return {"D": cmp(v_dev, v32, base), "A": cmp(v16, v32, base), "floor": cmp(v32.to(bf16).float(), v32, base),
                "direct": cmp(v_dev, v16, base)}

    def rel(x, ref):
        x, ref = x.double(), ref.double()
        return float((x - ref).norm() / ref.norm())

    def exact(v):
        return bool(torch.equal(v.to(bf16).float(), v.float()))

    def save():
        (out / f"left-{arm}.json.tmp").write_text(json.dumps(report, indent=1) + "\n")
        (out / f"left-{arm}.json.tmp").rename(out / f"left-{arm}.json")

    full = dev("in.all")
    assert full.ndim == 2 and full.shape[0] >= n, f"in.all {tuple(full.shape)}"
    report["padding_absmax"] = float(full[n:].float().abs().max()) if full.shape[0] > n else None
    cur = {}
    names = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")

    def extras(k, module, m16, tab32, tab16, x, n1_dev, h1_dev, index, rope):
        """The attention's parts on the device against this code's fp32 (D) and this code's bf16 against its fp32 (A),
        each part given the device's rows before it:
          q, k      after the q/k projection, the per-head RMS norm and RoPE, from the device's norm1 output (the
                    device's rows brought back to the authors' channel order)
          sdpa      the attention op's output before to_out, from the device's q and k and this code's v of the
                    device's norm1 output (the device's v was not kept: v's projection error counts here)
          to_out    the update to_out and the gate add (h1 against x), from the device's attention output; gate: the
                    table rows of this code (fp32 for D's reference, bf16 for A)
          gate      the device's gate rows against this code's fp32 table rows, when the device held them per row;
                    to_out_dev_gate: the same update with the device's gate rows in the fp32 reference, which leaves
                    the to_out matmul and the add alone
          res       the device's residual rows against x (a check: 0 when the fused step adds the block's input)."""
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

        q_dev, k_dev, sd_dev = (dev(f"b{k:02d}.{name}").float() for name in ("q", "k", "sd"))
        heads = module.attn.heads
        inner = module.attn.to_out[0].in_features
        head_dim = inner // heads
        perm = rope_channel_permutation(head_dim, rope[0].shape[-1])
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(head_dim)
        row = {"shapes": {"q": list(q_dev.shape), "k": list(k_dev.shape), "sd": list(sd_dev.shape)},
               "heads": heads, "head_dim": head_dim, "rotary_dim": int(rope[0].shape[-1])}
        if sd_dev.shape[1] != inner:  # the gathered rows on every TP column: one copy is the row
            assert sd_dev.shape[1] % inner == 0, f"sd width {sd_dev.shape[1]} against {inner}"
            copies = sd_dev.reshape(sd_dev.shape[0], -1, inner)
            row["sd_copies_equal"] = bool((copies == copies[:, :1]).all())
            sd_dev = copies[:, 0]
        assert q_dev.shape == (n, inner) and k_dev.shape == (n, inner) and sd_dev.shape == (n, inner), row["shapes"]
        q_dev, k_dev = (t.reshape(n, heads, head_dim)[:, :, inv].reshape(n, inner) for t in (q_dev, k_dev))
        gate_dev = dev(f"b{k:02d}.gate") if (src / f"b{k:02d}.gate.pt").exists() else None
        res_dev = dev(f"b{k:02d}.res") if (src / f"b{k:02d}.res.pt").exists() else None
        for name, v in (("gate", gate_dev), ("res", res_dev)):
            row["shapes"][name] = None if v is None else list(v.shape) if torch.is_tensor(v) else {
                "unique": [list(u.shape) for u in v["unique"]], "index": v["index"], "shape": v["shape"]}

        def parts(mod, tabs, dt):
            at = mod.attn
            gate = tabs[2].index_select(0, index)
            h = n1_dev.to(dt)[None]
            if at.fused_projections:
                q, kk, v = at.to_qkv(h).chunk(3, dim=-1)
            else:
                q, kk, v = at.to_q(h), at.to_k(h), at.to_v(h)
            q, kk, v = (t.unflatten(-1, (heads, -1)) for t in (q, kk, v))
            q, kk = _apply_rotary_emb(at.norm_q(q), *rope), _apply_rotary_emb(at.norm_k(kk), *rope)
            qd, kd = (t.to(dt)[None].unflatten(-1, (heads, -1)) for t in (q_dev, k_dev))
            sd = dispatch_attention_fn(
                qd, kd, v, attn_mask=None, dropout_p=0.0, is_causal=False,
                backend=at.processor._attention_backend, parallel_config=at.processor._parallel_config,
            ).flatten(2, 3)
            to = at.to_out[1](at.to_out[0](sd_dev.to(dt)[None]))
            return {"q": q.flatten(2, 3)[0].float(), "k": kk.flatten(2, 3)[0].float(), "sd": sd[0].float(),
                    "to": to[0].float(), "h1": (x.to(dt)[None] + gate * to)[0].float(),
                    "gate": gate.reshape(-1, gate.shape[-1]).expand(n, -1).float()}

        p32, p16 = parts(module, tab32, x.dtype), parts(m16, tab16, bf16)
        row["q"], row["k"] = quad(q_dev, p16["q"], p32["q"]), quad(k_dev, p16["k"], p32["k"])
        row["sdpa"] = quad(sd_dev, p16["sd"], p32["sd"])
        row["to_out"] = quad(h1_dev, p16["h1"], p32["h1"], base=x)
        row["dev_bf16_exact"] = {"q": exact(q_dev), "k": exact(k_dev), "sd": exact(sd_dev)}
        if torch.is_tensor(gate_dev) and tuple(gate_dev.shape) == tuple(p32["gate"].shape):
            gate_dev = gate_dev.float()
            row["gate"] = {"D": cmp(gate_dev, p32["gate"]), "A": cmp(p16["gate"], p32["gate"]),
                           "floor": cmp(p32["gate"].to(bf16).float(), p32["gate"]), "bf16_exact": exact(gate_dev)}
            row["to_out_dev_gate"] = cmp(h1_dev, x + gate_dev * p32["to"], base=x)
        if torch.is_tensor(res_dev) and tuple(res_dev.shape) == tuple(x.shape):
            row["res_against_x"] = rel(res_dev.float(), x) if not torch.equal(res_dev.float(), x.float()) else 0.0
        return row

    def a_pre(k):
        def hook(module, hargs):
            assert len(hargs) == 4, f"block called with {len(hargs)} positional arguments"
            x = (full[:n] if k == 0 else dev(f"b{k - 1:02d}")).to(hargs[0].dtype)
            temb = temb_dev.to(hargs[1].dtype)
            if k == 0:
                report["input"] = cmp(x, hargs[0][0])
                say(f"left: the device's block 0 input against this code's: {report['input']}")
                bad = [kind for kind in kinds if report["input"][kind]["pcc"] < 0.9]
                if bad:
                    save()
                    raise SystemExit(f"left: the device's {bad} rows do not line up with this code's packed order")
                assert tuple(hargs[1].shape) == tuple(temb.shape), f"temb {tuple(hargs[1].shape)} {tuple(temb.shape)}"
                ta, td = hargs[1].double(), temb.double()
                report["temb"] = {"rel": rel(td, ta), "gain": float((td * ta).sum() / (ta * ta).sum()),
                                  "rms_dev": float(td.pow(2).mean().sqrt()), "rms_auth": float(ta.pow(2).mean().sqrt()),
                                  "dtype_auth": str(hargs[1].dtype), "dev_bf16_exact": exact(temb)}
                report["adaln_index_of_kind"] = {
                    kind: sorted(int(v) for v in hargs[2][tag == i].unique()) for i, kind in enumerate(kinds)}
                say(f"left: the device's time embedding against this code's: {report['temb']}")
            cur["x"], cur["temb_auth"], cur["t"] = x, hargs[1], time.time()
            return (x[None], temb) + tuple(hargs[2:])
        return hook

    def a_post(k):
        def hook(module, hargs, output):
            x, o_dev, o32 = cur["x"], dev(f"b{k:02d}").to(output.dtype), output[0]
            temb, index, rope = hargs[1], hargs[2], hargs[3]
            seconds32 = time.time() - cur["t"]
            m16 = copy.deepcopy(module)
            m16._forward_hooks.clear()
            m16._forward_pre_hooks.clear()
            m16 = m16.to(bf16)
            t16 = time.time()
            o16 = m16.forward(x.to(bf16)[None], temb, index, rope)[0].float()
            row = {"block": k, "own": quad(o_dev, o16, o32, base=x),
                   "state": {"D": cmp(o_dev, o32), "A": cmp(o16, o32)},
                   "x_bf16_exact": exact(x), "o_dev_bf16_exact": exact(o_dev),
                   "seconds": {"fp32": round(seconds32, 1), "bf16": round(time.time() - t16, 1)}}
            if k == 0:
                moved = {name: exact(p) for name, p in module.named_parameters()}
                report["block0_weights_bf16_exact"] = {"all": all(moved.values()),
                                                       "not": sorted(name for name, ok in moved.items() if not ok)}
            tab32, tab16, tab_auth = module.adaln_proj(temb), m16.adaln_proj(temb), module.adaln_proj(cur["temb_auth"])
            row["tables"] = {
                name: {"shape": list(t32.shape), "rms": float(t32.double().pow(2).mean().sqrt()),
                       "dev_temb_vs_this_temb": rel(t32, ta), "bf16_vs_fp32": rel(t16.float(), t32)}
                for name, t32, t16, ta in zip(names, tab32, tab16, tab_auth)}
            if keepdir is not None:
                torch.save({"names": names, "fp32": [t.clone() for t in tab32], "bf16": [t.clone() for t in tab16],
                            "this_temb": [t.clone() for t in tab_auth]}, keepdir / f"tab{k:02d}.pt")
            if k in check:
                o_auth = module.forward(x[None], cur["temb_auth"], index, rope)[0]
                report["check"][f"{k:02d}"] = cmp(o_dev, o_auth, base=x)
                say(f"left: block {k} with this code's time embedding (task 1161's figure): video "
                    f"{report['check'][f'{k:02d}']['video']['rel']:.4f} audio {report['check'][f'{k:02d}']['audio']['rel']:.4f}")
            if (src / f"b{k:02d}.n1.pt").exists():
                n1_dev, h1_dev, n2_dev = (dev(f"b{k:02d}.{name}").to(output.dtype) for name in ("n1", "h1", "n2"))

                def ops(mod, tabs, dt):
                    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                        t.index_select(0, index) for t in tabs)
                    r1 = mod.norm1(x.to(dt)[None])
                    n1 = r1 * (1.0 + scale_msa) + shift_msa
                    at = mod.attn(n1_dev.to(dt)[None], rope, None)
                    h1 = x.to(dt)[None] + gate_msa * at
                    r2 = mod.norm2(h1_dev.to(dt)[None])
                    n2 = r2 * (1.0 + scale_mlp) + shift_mlp
                    f = mod.ff(n2_dev.to(dt)[None])
                    o = h1_dev.to(dt)[None] + gate_mlp * f
                    return {"r1": r1[0], "n1": n1[0], "at": at[0], "h1": h1[0], "r2": r2[0], "n2": n2[0], "f": f[0],
                            "o": o[0]}

                s32, s16 = ops(module, tab32, output.dtype), ops(m16, tab16, bf16)
                f16 = {name: v.float() for name, v in s16.items()}
                report["stages"][f"{k:02d}"] = {
                    "norm1": quad(n1_dev, f16["n1"], s32["n1"]),
                    "attention": quad(h1_dev, f16["h1"], s32["h1"], base=x),
                    "norm2": quad(n2_dev, f16["n2"], s32["n2"]),
                    "ff": quad(o_dev, f16["o"], s32["o"], base=h1_dev),
                    "raw_A": {name: cmp(f16[name], s32[name]) for name in ("r1", "at", "r2", "f")},
                    "whole_block_from_ops_fp32": cmp(s32["o"], o32, base=x),
                    "dev_bf16_exact": {"n1": exact(n1_dev), "h1": exact(h1_dev), "n2": exact(n2_dev)},
                    "bf16_arm_dtypes": sorted({str(v.dtype) for v in s16.values()})}
                if keepdir is not None:
                    torch.save({"fp32": {name: s32[name].clone() for name in ("r1", "at", "r2", "f")},
                                "bf16": {name: s16[name].clone() for name in ("r1", "at", "r2", "f")}},
                               keepdir / f"b{k:02d}.ops.pt")
                if (src / f"b{k:02d}.q.pt").exists():
                    try:
                        report["extras"][f"{k:02d}"] = extras(k, module, m16, tab32, tab16, x, n1_dev, h1_dev, index, rope)
                    except Exception as error:  # a layout this reader did not expect: the judged figures still stand
                        report["extras"][f"{k:02d}"] = {"error": f"{type(error).__name__}: {error}"[:500]}
                    say(f"left: {arm} block {k} extras: {json.dumps(report['extras'][f'{k:02d}'])[:600]}")
                del s32, s16, f16
            del m16
            gc.collect()
            report["blocks"].append(row)
            save()
            own = row["own"]
            say(f"left: {arm} block {k}: D video {own['D']['video']['rel']:.4f} audio {own['D']['audio']['rel']:.4f} text "
                f"{own['D']['text']['rel']:.4f}; A video {own['A']['video']['rel']:.4f} audio "
                f"{own['A']['audio']['rel']:.4f} text {own['A']['text']['rel']:.4f}")
            progress(stage="left", block=k, seconds=round(time.time() - cur["t"], 1))
            return None
        return hook

    t = time.time()
    hooks = [b.register_forward_pre_hook(a_pre(k)) for k, b in enumerate(blocks) if k in sel]
    hooks += [b.register_forward_hook(a_post(k)) for k, b in enumerate(blocks) if k in sel]
    skipped = [b for k, b in enumerate(blocks) if k not in sel]
    for b in skipped:
        b.forward = lambda hidden_states, *rest, **kw: hidden_states
    try:
        _forward(*args, **kwargs)
    finally:
        for h in hooks:
            h.remove()
        for b in skipped:
            del b.forward
    report["seconds"] = round(time.time() - t, 1)
    report["complete"] = len(report["blocks"]) == len(sel)
    save()


def force_arms():
    """--force as [(name, folder, blocks)]."""
    arms = []
    for item in a.force.split(";"):
        name, _, rest = item.partition("=")
        folder, _, picks = rest.partition(":")
        sel = set()
        for pick in picks.split(","):
            if pick:
                lo, _, hi = pick.partition("-")
                sel |= set(range(int(lo), int(hi or lo) + 1))
        arms.append((name, Path(folder), sel or set(range(len(transformer.transformer_blocks)))))
    return arms


def forward_or_force(*args, **kwargs):
    """Every arm of --force in turn, then the run ends: no forward of this code's own is computed or kept."""
    for arm, src, sel in force_arms():
        done = out / f"left-{arm}.json"
        if done.exists() and json.loads(done.read_text()).get("complete") and \
                json.loads(done.read_text()).get("selected") == sorted(sel):
            say(f"left: {arm} is on disk and complete: skipped")
            continue
        if not (src / "in.all.pt").exists():
            say(f"left: {arm}: no rows in {src}: skipped")
            continue
        with torch.no_grad():
            force_passes(args, kwargs, arm, src, sel)
        progress(stage="arm", arm=arm, blocks=len(sel))
    say("left: every arm of --force is read; the run ends here")
    (out / "stopped").write_text("arms\n")
    raise SystemExit(0)


if a.force:
    forward_or_force = functools.wraps(_forward)(forward_or_force)
    transformer.forward = forward_or_force
else:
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
    image=a.image, replay_only=a.replay_only,
    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
    noise_sha256=[sha(d) for d in draws], noise_shapes=[list(d.shape) for d in draws],
    video_sigmas=[float(s) for s in pipe.scheduler.sigmas], audio_sigmas=[float(s) for s in pipe.audio_scheduler.sigmas],
    forwards=forward["n"], weights=a.weights, clip=str(clip), minutes=round((time.time() - T0) / 60, 1),
)
(out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
say(f"done: {clip}")
(out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
