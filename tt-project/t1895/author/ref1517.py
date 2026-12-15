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
ap.add_argument("--text-only", action="store_true",
                help="task 1446: run the conditioner (text encoder over prompt and keyframes), keep text-state.pt, stop")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--loop-threads", type=int, default=0,
                help="order 6367: the thread count from the first transformer forward on (the denoise loop and the "
                     "decode). The part before the loop keeps --threads, so the loop's first input, which the saved "
                     "forwards and block states are checked against, has the bits of a run with --threads; a render "
                     "can then take more cores between two blocks. 0: --threads throughout")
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
ap.add_argument("--block-state", type=int, default=0,
                help="task 1895 (order 6316), the way of tt-project/t1917/ref1917.py: after every N-th transformer "
                     "block of a forward its output is saved (blockstate-f<forward>-b<blocks done>.pt, written to a "
                     "temp name, synced and renamed, with a .sha256 beside it; the newest two are kept). A run whose "
                     "forward has such a state on disk, made from the same forward input, goes on at the block after "
                     "it. 0: none. Changes no arithmetic")
ap.add_argument("--yield-cmd", default=None,
                help="task 1420 on exabox: a command run before each forward this process computes after its first; "
                     "exit 0 means a job of another tenant waits for this node: the run ends with exit 75 (every "
                     "forward so far is on disk and is replayed by the next job). Any other exit, or a failure to "
                     "run it: go on. A job always computes one forward, so a queue that never empties cannot stall it")
ap.add_argument("--transformer-dtype", choices=("float32", "bfloat16"), default="float32",
                help="task 1517: the Flash transformer's number format (the authors' own load_pipeline uses bfloat16)")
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
if a.last_image and not a.image:
    raise SystemExit("--last-image needs --image: the request is first+last")

workflow = "fl2va" if a.image else "t2va"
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
text_made_from = dict(
    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
    image_sha256=hashlib.sha256(Path(a.image).read_bytes()).hexdigest() if a.image else None,
    last_image_sha256=hashlib.sha256(Path(a.last_image).read_bytes()).hexdigest() if a.last_image else None,
    num_frames=a.num_frames, height=a.height, width=a.width,
)

# ---- text encoder ----
# The conditioning is kept beside the outputs, so a relaunch after a later failure does not load the encoder again.
text_state = out / "text-state.pt"
if text_state.exists():
    from diffusers.modular_pipelines.modular_pipeline import PipelineState

    if a.last_image:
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
if a.text_only:
    say(f"--text-only: {text_state} kept (sha256 {hashlib.sha256(text_state.read_bytes()).hexdigest()[:16]}); stopping here")
    (out / "TEXT-DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
    sys.exit(0)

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
    pipe.update_components(transformer=flash_transformer)
    say(f"flash: base components {names}; transformer {type(flash_transformer).__name__} from {a.weights}; "
        f"{repadded} low-rank linears re-padded to rank multiple 8, feed-forward slices of {FF_CHUNK_TOKENS} tokens")
must_have(pipe)
transformer = pipe.transformer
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
    order += ("video", "audio")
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
blk = {"resume_at": -1, "saved": None, "key": "", "resumed": 0}  # --block-state: where this forward goes on


def synced(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 24), b""):
            digest.update(part)
    return digest.hexdigest()


def block_states():
    """The block states on disk, oldest first: (forward number, blocks done, path)."""
    found = []
    for path in out.glob("blockstate-f*-b??.pt"):
        try:
            found.append((int(path.name.split("-")[1][1:]), int(path.name.split("-")[2][1:3]), path))
        except ValueError:
            pass
    return sorted(found)


def before_forward(module, args, kwargs):
    forward["t"] = time.time()
    forward["kwargs"] = kwargs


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
            "resumed_after_block": blk["resumed"],  # 0: every block computed by one process
        },
        out / f"forward{i:02d}.pt.tmp",
    )
    synced(out / f"forward{i:02d}.pt.tmp")  # a power cut after the rename never leaves an empty file
    os.replace(out / f"forward{i:02d}.pt.tmp", out / f"forward{i:02d}.pt")  # a kill never leaves half a file
    if blk["resumed"]:
        say(f"forward {i + 1}: this process computed it from block {blk['resumed'] + 1} on (the seconds are its part)")
    say(f"forward {i + 1}: {seconds / 60:.2f} min; timesteps {None if timestep is None else timestep.tolist()}; "
        f"endpoint r {None if endpoint is None else sorted(set(endpoint.flatten().tolist()))[:6]}; "
        f"x {tuple(kwargs['hidden_states'].shape)} std {float(kwargs['hidden_states'].float().std()):.4f}; "
        f"memory {memory()}")
    progress(stage="forward", index=i + 1, seconds=round(seconds, 1), memory_gb=memory())


_forward = transformer.forward


@functools.wraps(_forward)  # the official loop reads the layout arguments off forward's signature
def forward_or_replay(*args, **kwargs):
    if a.loop_threads and not forward.get("loop_threads"):  # order 6367: the loop's first input is made by now
        torch.set_num_threads(a.loop_threads)
        forward["loop_threads"] = torch.get_num_threads()
        say(f"threads: {a.threads} up to the loop's first input, {forward['loop_threads']} from here on")
        progress(stage="threads", before_loop=a.threads, loop=forward["loop_threads"])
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
    if a.block_state:
        ts, ep = kwargs.get("timestep"), kwargs.get("endpoint_timestep")
        blk.update(resume_at=-1, saved=None, resumed=0,
                   key=sha(kwargs["hidden_states"]) + sha(kwargs["audio_hidden_states"])
                   + ("" if ts is None else sha(ts)) + ("" if ep is None else sha(ep)))
        for f_no, b_no, path in reversed(block_states()):  # the newest first; the one before it if that one is bad
            if f_no != forward["n"] + 1:
                continue
            try:
                kept = torch.load(path)
                good = (kept["forward"] == forward["n"] and int(kept["index"]) + 1 == b_no
                        and sha(kept["h"]) == kept["sha256"])
            except Exception as error:
                say(f"{path.name}: not readable ({error!r}): not used"[:300])
                continue
            if good and kept["key"] == blk["key"]:
                blk.update(resume_at=int(kept["index"]), saved=kept["h"], resumed=b_no)
                say(f"forward {f_no}: goes on after block {b_no} from {path.name} (tensor sha256 {kept['sha256']}); "
                    f"block {b_no + 1} is the first one computed")
                progress(stage="resume", forward=f_no, after_block=b_no, state=path.name, tensor_sha256=kept["sha256"])
                with open(out / "RESUMED.txt", "a") as f:
                    f.write(f"{time.strftime('%FT%TZ', time.gmtime())} forward {f_no} resumed after block {b_no} "
                            f"from {path.name} tensor sha256 {kept['sha256']}\n")
                del kept
                break
            why = "its forward input differs from the loop's" if good else "it is damaged"
            say(f"{path.name} is on disk but {why}: not used")
            del kept
    result = _forward(*args, **kwargs)
    forward["made"] = forward.get("made", 0) + 1  # forwards computed by this process
    return result


transformer.forward = forward_or_replay
transformer.register_forward_pre_hook(before_forward, with_kwargs=True)
transformer.register_forward_hook(after_forward, with_kwargs=True)

if a.block_state:  # order 6316: a kill inside a forward costs one block, not the forward (tt-project/t1917/ref1917.py)
    state_blocks = list(transformer.transformer_blocks)

    def wrap_block(index, original):
        def block_forward(hidden_states, *args, **kwargs):
            if blk["resume_at"] > index:
                return hidden_states  # a block before the saved one: its output is never read
            if blk["resume_at"] == index:
                kept, blk["saved"] = blk["saved"], None
                return kept.to(hidden_states.dtype)
            result = original(hidden_states, *args, **kwargs)
            if (index + 1) % a.block_state == 0 and index + 1 < len(state_blocks):
                t0 = time.time()
                name = f"blockstate-f{forward['n'] + 1}-b{index + 1:02d}.pt"
                h = result.detach().float().clone()
                digest = sha(h)
                torch.save({"forward": forward["n"], "key": blk["key"], "index": index, "h": h, "sha256": digest},
                           out / (name + ".tmp"))
                del h
                synced(out / (name + ".tmp"))
                file_digest = file_sha(out / (name + ".tmp"))
                os.replace(out / (name + ".tmp"), out / name)  # a kill never leaves half a file
                (out / (name + ".sha256.tmp")).write_text(f"{file_digest}  {name}\n")
                os.replace(out / (name + ".sha256.tmp"), out / (name + ".sha256"))
                for _, _, old in block_states()[:-2]:  # the newest two stay
                    old.unlink(missing_ok=True)
                    Path(str(old) + ".sha256").unlink(missing_ok=True)
                say(f"forward {forward['n'] + 1}: block {index + 1}/{len(state_blocks)} state saved as {name}: tensor "
                    f"sha256 {digest}, file sha256 {file_digest}, {(out / name).stat().st_size / 2**20:.0f} MB, "
                    f"{time.time() - t0:.1f} s, at {time.time() - forward['t']:.0f}s")
                progress(stage="block-state", forward=forward["n"] + 1, block=index + 1, state=name,
                         tensor_sha256=digest, file_sha256=file_digest, seconds=round(time.time() - forward["t"], 1))
            return result
        return block_forward

    for index, block in enumerate(state_blocks):
        block.forward = wrap_block(index, block.forward)
    say(f"block state: saved after every {a.block_state} of the {len(state_blocks)} transformer blocks, the newest two "
        f"kept; on disk now: {[p.name for _, _, p in block_states()]}")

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
