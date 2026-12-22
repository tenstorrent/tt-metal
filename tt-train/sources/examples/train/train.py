# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""NanoGPT/Llama/DeepSeek/Qwen3 training entry point built on `SFTTrainer`.

Two modes, selected by CLI flags:

* Training (default): build dataset + model + trainer from a YAML config and CLI
  overrides, then run.
* Inference: with both `--prompt` and `--model-path` set, load a checkpoint and
  generate text.

Old `train_nanogpt.py` callers keep working: underscore-form flags are accepted
silently, and the three renamed flags (`--num_epochs`, `--clip_grad_norm`,
`--model_save_path`) are accepted with a deprecation warning.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

import ttnn
from ttnn.device import is_blackhole, is_wormhole_b0
import ttml
import ttml.common.muon_optimizer
from ttml.common.config import DeviceConfig, SpeedrunSchedulerConfig, TrainingConfig as BaseTrainingConfig, load_config
from ttml.common.data import CharTokenizer
from ttml.common.performance import (
    get_available_device_memory_in_bytes,
    get_device_peak_tflops_bf16,
)
from ttml.common.schedulers import SpeedrunScheduler
from ttml.common.utils import (
    build_mesh,
    create_optimizer,
    get_tt_metal_runtime_root,
    round_up_to_tile,
    summary,
)
from ttml.datasets import InMemoryDataloader, causal_lm_collate_fn, causal_lm_cp_collate_fn
from ttml.trainers import SFTConfig, SFTTrainer, TrainerCallback

from formatting import HEADER_WIDTH, print_footer, print_header, shorten_home
from model_builders import (
    FLOPS_REGISTRY,
    LlamaSpec,
    Model,
    ModelConfig,
    instantiate_model_from_config,
    parse_model_config,
)
from ttml.parallel import TPStrategy
from callbacks import (
    AverageLossCallback,
    EpochCallback,
    MemoryTrackerCallback,
    MoECallback,
    ThroughputCallback,
)
from checkpointing import (
    build_checkpoint_io,
    find_latest_checkpoint,
    load_for_inference,
    peek_checkpoint,
    prefixed,
)
from cli import parse_args

# Side effect: registers the Muon optimizer with ttml's optimizer factory so
# YAML configs can name it.
ttml.common.muon_optimizer.register()

MemoryUsageTracker = ttml.core.utils.MemoryUsageTracker


# ── Training config ───────────────────────────────────────────────────────────

# Defaults for the warmup_linear schedule; overridable via training_config.
_WARMUP_LINEAR_WARMUP_FRACTION = 0.1
_WARMUP_LINEAR_MIN_LR_FRACTION = 0.01


class TrainingConfig(BaseTrainingConfig):
    """Base training config + NanoGPT-specific defaults + legacy field-name aliases."""

    def __init__(self, yaml_config: dict | None = None) -> None:
        yaml_config = yaml_config if yaml_config is not None else {}
        super().__init__(yaml_config)
        tc = yaml_config.get("training_config", {})

        self.project_name = tc.get("project_name", "tt_train_nano_gpt")
        self.data_path = tc.get("data_path", "")
        self.scheduler_type = tc.get("scheduler_type", "identity")
        # warmup_linear knobs: warmup_steps (absolute) overrides warmup_ratio (fraction of the
        # schedule). Unset is None rather than 0 so an explicit 0 means "no warmup".
        self.warmup_ratio = float(tc.get("warmup_ratio", _WARMUP_LINEAR_WARMUP_FRACTION))
        warmup_steps = tc.get("warmup_steps")
        self.warmup_steps = None if warmup_steps is None else int(warmup_steps)
        self.min_lr_ratio = float(tc.get("min_lr_ratio", _WARMUP_LINEAR_MIN_LR_FRACTION))
        # Steps the LR curve is shaped over; 0 = the run length. Set larger than max_steps to run
        # only a prefix of a longer curve (e.g. max_steps=500, lr_schedule_steps=1000 = first half).
        self.lr_schedule_steps = int(tc.get("lr_schedule_steps", 0))
        self.use_clip_grad_norm = tc.get("use_clip_grad_norm", False)
        self.clip_grad_norm_max_norm = float(tc.get("clip_grad_norm_max_norm", 1.0))

        # Override base-class defaults with NanoGPT-specific values.
        self.seed = int(tc.get("seed", 5489))
        self.max_steps = int(tc.get("max_steps", 5000))

        # 0 = no epoch cap; max_steps controls the run. (A real epoch is one pass over the
        # corpus's tokens; the epoch bound scales by that, not by overlapping window count.)
        self.num_epochs = self.epochs = int(tc.get("num_epochs", 0))
        # Legacy field name kept alive for callers that still read it.
        self.model_save_interval = self.save_every


def resolve_effective_max_steps(training_cfg: TrainingConfig, steps_per_epoch: float) -> int:
    """Run length: whichever of the `max_steps`/`num_epochs` caps comes first (0 disables a cap)."""
    caps = []
    if training_cfg.max_steps > 0:
        caps.append(training_cfg.max_steps)
    if training_cfg.num_epochs > 0:
        # Round up, or the last fractional step of the requested epochs is dropped.
        caps.append(max(1, math.ceil(training_cfg.num_epochs * steps_per_epoch)))
    if not caps:
        raise ValueError("No stop condition: set max_steps > 0 or num_epochs > 0 in training_config.")
    return min(caps)


# ── Mesh / device ─────────────────────────────────────────────────────────────


def init_context_parallel(device_cfg: DeviceConfig, model_type: str) -> None:
    """Turn on context parallelism. Runs before the model is built: RoPE tables and attention read the CP layout."""
    if model_type != "llama":
        raise NotImplementedError(f"Context parallelism is supported for llama only, not {model_type}")
    ttml.autograd.AutoContext.get_instance().initialize_parallelism_context(
        ttml.autograd.DistributedConfig(enable_tp=device_cfg.enable_tp, cp=device_cfg.cp_config)
    )


def _device_arch_name() -> str:
    """Short identifier for the active device's architecture (used in the header table)."""
    device = ttml.autograd.AutoContext.get_instance().get_device()
    if is_wormhole_b0(device):
        return "wormhole_b0"
    if is_blackhole(device):
        return "blackhole"
    return "unknown"


# ── Dataset ───────────────────────────────────────────────────────────────────


class CausalLMDataset:
    """Sliding-window dataset of `{input_ids, labels}` samples; stride 1, labels shifted by one."""

    def __init__(self, tokens: np.ndarray, seq_length: int) -> None:
        self.tokens = tokens
        self.seq_length = seq_length

    def __len__(self) -> int:
        if len(self.tokens) <= self.seq_length:
            return 0
        return len(self.tokens) - self.seq_length

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return {
            "input_ids": self.tokens[index : index + self.seq_length].tolist(),
            "labels": self.tokens[index + 1 : index + self.seq_length + 1].tolist(),
        }


def _report_fsdp_replicated(model: Any, patterns: list[str]) -> None:
    """Print how many params `fsdp_replicate_params` kept replicated, and any pattern that matched nothing."""
    replicated = ttml.fsdp.replicated_parameters(model)
    if replicated:
        print(f"FSDP: {len(replicated)} parameter(s) kept replicated", flush=True)
    unmatched = ttml.fsdp.unmatched_replicate_patterns(model, patterns)
    if unmatched:
        print(f"WARNING: fsdp_replicate_params: no parameter matches {unmatched}", flush=True)


def build_dataset(data_path: str, seq_len: int, vocab_size: int) -> tuple[CausalLMDataset, CharTokenizer | None]:
    """Build (dataset, tokenizer). `.yaml`/`.yml` paths = pre-tokenized; otherwise plain text + char tokenizer."""
    is_pretokenized = data_path.endswith((".yaml", ".yml"))

    if is_pretokenized:
        if vocab_size == 0:
            raise ValueError(f"Pre-tokenized data ({data_path}) requires vocab_size in the model config.")
        with open(data_path, "r") as f:
            token_data = yaml.safe_load(f)
        tokens = np.array(token_data["tokens"], dtype=np.uint32)
        data_vocab_size = int(token_data["tokenizer_vocab_size"])
        max_token_id = int(tokens.max())
        if max_token_id >= vocab_size:
            raise ValueError(
                f"Tokenized data contains token id {max_token_id} but model vocab_size is "
                f"{vocab_size} (data file reports tokenizer_vocab_size={data_vocab_size})."
            )
        return CausalLMDataset(tokens, seq_len), None

    text = Path(data_path).read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    # Char tokenization auto-detects vocab_size, so the config should leave it 0. On resume the
    # config carries the checkpoint's (raw) vocab, which must match the freshly-detected one.
    if vocab_size not in (0, tokenizer.vocab_size):
        raise ValueError(
            f"Plain text data ({data_path}) auto-detects vocab_size={tokenizer.vocab_size}, "
            f"but the model config has vocab_size={vocab_size} (set it to 0 to auto-detect)."
        )
    tokens = np.array(tokenizer.encode(text), dtype=np.uint32)
    return CausalLMDataset(tokens, seq_len), tokenizer


# ── Data parallelism ──────────────────────────────────────────────────────────


def resolve_data_parallel_axes(mesh: Any) -> tuple[list[str], int]:
    """Return the mesh axes the batch is sharded over and the total data-parallel size."""
    data_axes = [a for a in ("dp", "fsdp") if mesh.has_axis(a) and mesh.axis_size(a) > 1]
    return data_axes, int(np.prod([mesh.axis_size(a) for a in data_axes]))


def build_collate(
    mesh: Any, training_cfg: TrainingConfig, device_cfg: DeviceConfig, seq_len: int
) -> tuple[Callable, int]:
    """The batch collate for the mesh, and the data-parallel size it shards the batch over."""
    if device_cfg.enable_cp:
        return partial(causal_lm_cp_collate_fn, seq_len=seq_len), 1
    # Shard the batch across the data-parallel axes (dp and/or fsdp): one axis → shard along it;
    # HSDP (both) → each device gets a unique B/(D*F) slice; HSDP+TP is unsupported.
    data_axes, data_parallel_size = resolve_data_parallel_axes(mesh)
    if len(data_axes) == 1:
        mapper = mesh.axis_mapper(data_axes[0], tdim=0)
    elif len(data_axes) >= 2:
        if mesh.has_axis("tp") and mesh.axis_size("tp") > 1:
            raise NotImplementedError("HSDP + TP batch sharding is not supported.")
        if training_cfg.batch_size % data_parallel_size != 0:
            raise ValueError(
                f"HSDP batch sharding requires batch_size ({training_cfg.batch_size}) to be "
                f"divisible by D*F ({data_parallel_size}); got data_axes={data_axes}."
            )
        device = ttml.autograd.AutoContext.get_instance().get_device()
        mapper = ttml.core.distributed.shard_tensor_to_mesh_mapper(device, 0, None)
    else:
        mapper = None
    return partial(causal_lm_collate_fn, seq_len=seq_len, mapper=mapper), data_parallel_size


# ── LR schedule ───────────────────────────────────────────────────────────────


def resolve_warmup_steps(training_cfg: TrainingConfig, total_steps: int) -> int:
    """Absolute warmup length: explicit `warmup_steps` wins (0 = none), else `warmup_ratio`."""
    warmup = (
        round(total_steps * training_cfg.warmup_ratio)
        if training_cfg.warmup_steps is None
        else training_cfg.warmup_steps
    )
    return max(0, min(warmup, total_steps))


def build_lr_lambda(training_cfg: TrainingConfig, total_steps: int) -> Callable[[int], float]:
    """Return a `step -> factor` callable that scales each param group's initial LR.

    Training scheduler type `warmup_linear` runs warmup → linear decay; anything else is a constant factor of 1.0.
    `total_steps` is the horizon the curve is shaped over — the run may stop before reaching it.
    """
    if training_cfg.scheduler_type == "warmup_linear":
        sched = SpeedrunScheduler(
            SpeedrunSchedulerConfig(
                max_lr=1.0,
                min_lr=training_cfg.min_lr_ratio,
                warmup_steps=resolve_warmup_steps(training_cfg, total_steps),
                hold_steps=0,
                total_steps=total_steps,
            )
        )
        return sched.lr_at

    return lambda _step: 1.0


# ── Inference ─────────────────────────────────────────────────────────────────

_MAX_RANDOM_SEED = 2**32 - 1


def _extract_last_step_logits(logits: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
    """Slice the final sequence position from `logits` regardless of tensor rank (handles 5D, 4D, and flat shapes)."""
    shape = logits.shape()
    if len(shape) == 5:
        seq = shape[3]
        sliced = ttnn.slice(
            logits.get_value(),
            [0, 0, 0, seq - 1, 0],
            [shape[0], shape[1], shape[2], seq, shape[4]],
        )
        return ttml.autograd.create_tensor(ttnn.reshape(sliced, [shape[0], 1, 1, shape[4]]), requires_grad=False)
    if len(shape) == 4:
        seq = shape[2]
        sliced = ttnn.slice(
            logits.get_value(),
            [0, 0, seq - 1, 0],
            [shape[0], shape[1], seq, shape[3]],
        )
        return ttml.autograd.create_tensor(ttnn.reshape(sliced, [shape[0], 1, 1, shape[3]]), requires_grad=False)
    # Fallback for any other rank: flatten to [positions, vocab] and keep the last position.
    # Assumes batch_size == 1 — with batch > 1 the batch dim folds into `positions`, so this
    # would keep only the last batch element's final position. Inference is single-prompt, so it holds.
    vocab = shape[-1]
    flat = ttnn.reshape(logits.get_value(), [-1, vocab])  # [positions, vocab]
    positions = flat.shape[0]
    if positions > 1:
        flat = ttnn.slice(flat, [positions - 1, 0], [positions, vocab])  # last position → [1, vocab]
    last = ttnn.reshape(flat, [1, 1, 1, vocab])  # canonicalize to [1, 1, 1, vocab]
    return ttml.autograd.create_tensor(last, requires_grad=False)


def _padded_vocab(model: Any, vocab_size: int) -> int:
    """The vocab the model's embedding and head use: Llama and DeepSeek pad to a multiple of 32 * tp under TP."""
    return getattr(model, "padded_vocab_size", round_up_to_tile(vocab_size, 32))


def _vocab_pad_mask(padded_vocab: int, vocab_size: int) -> Any:
    """Additive mask `[1, 1, 1, padded_vocab]` that drives the tile-padding columns `[vocab_size:]` to -inf.

    Constant for a given `(padded_vocab, vocab_size)`, so callers build it once and reuse it across
    sampling steps rather than re-transferring it to device every token.
    """
    bias_np = np.zeros((1, 1, 1, padded_vocab), dtype=np.float32)
    bias_np[..., vocab_size:] = -1e9
    return ttml.autograd.Tensor.from_numpy(
        bias_np, layout=ttnn.Layout.TILE, new_type=ttnn.DataType.BFLOAT16
    ).get_value()


def _sample_next_token(
    last_logits: ttml.autograd.Tensor,
    vocab_size: int,
    temperature: float,
    top_k: int,
    pad_mask: Any | None = None,
) -> int:
    """Pick the next token id. Argmax when `temperature ≈ 0`; otherwise top-k filter + temperature-scaled sample."""
    # Logits span the tile-padded vocab; columns >= the real vocab_size are padding slots with
    # arbitrary values. `pad_mask` (when the vocab is padded) biases them to -inf so neither argmax
    # nor sampling can select an out-of-range id. last_logits is always [1, 1, 1, vocab].
    if pad_mask is not None:
        last_logits = ttml.autograd.create_tensor(ttnn.add(last_logits.get_value(), pad_mask), requires_grad=False)

    if temperature < 0.01:
        argmax = ttnn.argmax(last_logits.get_value(), dim=3, keepdim=True)
        return int(argmax.item())
    if 0 < top_k < vocab_size:  # top_k >= vocab_size keeps everything → no filtering needed
        logits = last_logits.get_value()
        topk_values, topk_indices = ttnn.topk(logits, k=top_k, dim=-1, largest=True, sorted=True)
        threshold = ttnn.slice(topk_values, [0, 0, 0, top_k - 1], [1, 1, 1, top_k])
        below_threshold = ttnn.lt(logits, threshold)
        neg_inf = ttnn.full_like(logits, -1e9, dtype=ttnn.bfloat16)
        filtered = ttnn.where(below_threshold, neg_inf, logits)
        for t in (topk_values, topk_indices, threshold, below_threshold, neg_inf):
            ttnn.deallocate(t)
        last_logits = ttml.autograd.create_tensor(filtered, requires_grad=False)
    seed = random.randint(0, _MAX_RANDOM_SEED)
    sampled = ttml.ops.sample.sample_op(last_logits, temperature, seed, None)
    return int(sampled.get_value().item())


def generate(
    model: Model,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int,
    sequence_length: int,
    temperature: float = 1.0,
    top_k: int = 0,
) -> tuple[str, float, float]:
    """Generate up to `max_new_tokens` tokens from `prompt`; greedy when `temperature ≈ 0`, else `temperature`/`top_k` sampling.

    Does no printing. Returns `(text, elapsed_s, first_token_s)` — total generation time and the
    first token's time (compile-heavy), so callers can report total and steady-state speed.
    """
    model.eval()
    ttml.autograd.AutoContext.get_instance().reset_graph()
    device = ttml.autograd.AutoContext.get_instance().get_device()

    if not prompt:
        prompt = " "
    prompt_ids = tokenizer.encode(prompt)

    running = list(prompt_ids[:sequence_length])
    if len(running) < sequence_length:
        pad_id = tokenizer.stoi.get(" ", next(iter(tokenizer.stoi.values()), 0))
        running = [pad_id] * (sequence_length - len(running)) + running

    generated = []

    input_ttnn = ttnn.from_buffer(
        buffer=running[-sequence_length:],
        shape=[1, 1, 1, sequence_length],
        dtype=ttnn.uint32,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )

    vocab_size = tokenizer.vocab_size
    # Built lazily on the first step (the padded logit width is only known after a forward) and
    # reused across steps; it is a plain ttnn tensor, so the per-step reset_graph below leaves it alone.
    pad_mask: Any | None = None
    start = time.time()
    first_token_s = 0.0
    for step in range(max_new_tokens):
        model_input = ttml.autograd.create_tensor(input_ttnn, requires_grad=False)
        # No mask: the fused SDPA applies the causal mask itself, and DeepSeek's MLA takes none.
        logits = model(model_input, None)

        last_logits = _extract_last_step_logits(logits)
        if pad_mask is None and last_logits.get_value().shape[3] > vocab_size:
            pad_mask = _vocab_pad_mask(last_logits.get_value().shape[3], vocab_size)
        next_id = _sample_next_token(last_logits, vocab_size, temperature, top_k, pad_mask)

        running.append(next_id)
        generated.append(next_id)

        shifted = ttnn.slice(input_ttnn, [0, 0, 0, 1], [1, 1, 1, sequence_length])
        new_token = ttnn.from_buffer(
            buffer=[next_id], shape=[1, 1, 1, 1], dtype=ttnn.uint32, device=device, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        input_ttnn = ttnn.concat([shifted, new_token], dim=3)
        ttnn.deallocate(shifted)
        ttnn.deallocate(new_token)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        if step == 0:
            first_token_s = time.time() - start

    elapsed = time.time() - start
    text = tokenizer.decode(generated)
    return text, elapsed, first_token_s


# ── Run modes ─────────────────────────────────────────────────────────────────


def _resolve_data_path(training_cfg: TrainingConfig) -> str:
    """Return explicit `training_cfg.data_path` if set; otherwise probe known shakespeare.txt locations."""
    if training_cfg.data_path:
        return training_cfg.data_path
    candidates = [
        Path("data/shakespeare.txt"),
        Path("tt-train/data/shakespeare.txt"),
        Path("../data/shakespeare.txt"),
        Path(__file__).resolve().parents[3] / "data" / "shakespeare.txt",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"No data_path set and shakespeare.txt not found in any of: {candidates}")


def run_training(
    args: argparse.Namespace,
    yaml_config: dict,
    training_cfg: TrainingConfig,
    model_cfg: ModelConfig,
    device_cfg: DeviceConfig,
) -> None:
    """Build dataset/model/optimizer/callbacks/trainer from configs + CLI overrides, then run training."""
    mem_guard = None
    if args.track_memory:
        # Open the capture here so the setup snapshots below land in one session; held for the
        # whole run (release ends the capture), and MemoryTrackerCallback closes it after step 1.
        mem_guard = MemoryUsageTracker.begin_capture()  # noqa: F841 -- held to keep the capture active
        MemoryUsageTracker.snapshot("ENTRY")

    # Build everything (printing phase progress for the slow steps), then emit the header block.
    data_path = _resolve_data_path(training_cfg)

    resume_path = None
    if not args.fresh:
        if args.resume:
            resume_path = args.resume
        elif args.checkpoint_dir:
            resume_path = find_latest_checkpoint(args.checkpoint_dir, args.checkpoint_prefix)

    resume_step: int | None = None
    if resume_path:
        try:
            resume_step, model_cfg = peek_checkpoint(resume_path)
        except Exception:
            resume_path = None
    if device_cfg.enable_cp:
        init_context_parallel(device_cfg, model_cfg.model_type)

    # model_cfg is now final (the checkpoint's on resume), so build the dataset from its
    # seq_len — dataset windowing must match the model and collate_fn(seq_len=...) below.
    seq_len = model_cfg.max_sequence_length
    print("Loading data...", flush=True)
    dataset, tokenizer = build_dataset(data_path, seq_len, model_cfg.vocab_size)

    # Char data auto-detects its vocab (config leaves it 0); record the real size so the model
    # and checkpoint use it. Pre-tokenized data already has vocab_size from the config.
    if tokenizer is not None:
        model_cfg.vocab_size = tokenizer.vocab_size

    # from_flags rejects enable_sp without enable_tp (sequence parallelism rides the tp axis).
    tp_strategy = TPStrategy.from_flags(device_cfg.enable_tp, enable_sp=device_cfg.enable_sp)

    # Lazy alloc only helps when sharding, so default it on under FSDP (--no-lazy to disable).
    lazy_init = device_cfg.enable_fsdp and not args.no_lazy
    print("Building model...", flush=True)
    model = instantiate_model_from_config(model_cfg, lazy_init=lazy_init, tp_strategy=tp_strategy)

    flops_per_token = 0
    flops_fn = FLOPS_REGISTRY.get(model_cfg.model_type)
    if flops_fn is not None:
        flops_per_token = flops_fn(model.config, seq_len)

    # Shard params before the optimizer is built so its state matches the sharded shapes (the caller
    # owns sharding, not the trainer).
    if device_cfg.enable_fsdp:
        print("Sharding model...", flush=True)
        replicate = device_cfg.fsdp_replicate_params
        for block in model.blocks:
            ttml.fsdp.fully_shard(block, replicate=replicate)
        ttml.fsdp.fully_shard(model, replicate=replicate)
        _report_fsdp_replicated(model, replicate)

    # Materialize after fully_shard rewrote the mappers, so weights allocate already-sharded.
    if lazy_init:
        print("Materializing parameters...", flush=True)
        ttml.materialize_module(model)

    if args.print_summary:
        summary(model)
    total_params = sum(math.prod(p.shape()) for p in model.parameters().values())
    if args.track_memory:
        MemoryUsageTracker.snapshot("MODEL_CREATION")

    # Applies precision.master_dtype before building the optimizer; a resumed checkpoint loads into those tensors later.
    optimizer = create_optimizer(model, yaml_config)
    if args.track_memory:
        MemoryUsageTracker.snapshot("OPTIMIZER_CREATION")

    mesh = ttml.mesh()
    collate, data_parallel_size = build_collate(mesh, training_cfg, device_cfg, seq_len)
    dataloader = InMemoryDataloader(
        dataset, collate, batch_size=training_cfg.batch_size, shuffle=True, drop_last=True, seed=training_cfg.seed
    )

    peak_tflops = get_device_peak_tflops_bf16() * mesh.num_devices() if flops_per_token > 0 else 0.0

    grad_accum = max(1, training_cfg.gradient_accumulation_steps)
    # batch_size is already global: the dataloader draws that many samples and the collate mapper
    # shards them across the data-parallel axes, so scaling by dp_size here would double-count.
    global_batch = training_cfg.batch_size * grad_accum

    corpus_tokens = len(dataset.tokens)
    tokens_per_step = global_batch * seq_len
    steps_per_epoch = corpus_tokens / tokens_per_step

    effective_max_steps = resolve_effective_max_steps(training_cfg, steps_per_epoch)

    callbacks: list[TrainerCallback] = []

    if model_cfg.model_type == "deepseek":
        callbacks.append(MoECallback(args.log_expert_activations))

    # Metrics.
    cp_size = mesh.axis_size("cp") if mesh.has_axis("cp") else 1
    callbacks.append(ThroughputCallback(flops_per_token, peak_tflops, data_parallel_size * cp_size, log_interval=1))
    if steps_per_epoch > 0:
        callbacks.append(EpochCallback(steps_per_epoch))
    avg_loss_cb = AverageLossCallback()
    callbacks.append(avg_loss_cb)

    # Diagnostics.
    if args.track_memory:
        callbacks.append(MemoryTrackerCallback())

    saver, loader = build_checkpoint_io(tokenizer, model_cfg)

    # Shape the LR curve over lr_schedule_steps (default: the run length). A larger horizon runs only
    # a prefix of a longer curve; warmup + decay otherwise complete exactly at the end of training.
    schedule_horizon = training_cfg.lr_schedule_steps or effective_max_steps
    lr_lambda = build_lr_lambda(training_cfg, schedule_horizon)

    sft_cfg = SFTConfig(
        max_steps=effective_max_steps,
        gradient_accumulation_steps=training_cfg.gradient_accumulation_steps,
        save_interval=training_cfg.model_save_interval if args.checkpoint_dir else 0,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_prefix=args.checkpoint_prefix,
        max_grad_norm=(training_cfg.clip_grad_norm_max_norm if training_cfg.use_clip_grad_norm else 0.0),
        disable_progress_bar=True,
    )

    def _causal_lm_loss(logits, batch):
        return ttml.parallel.cross_entropy_loss(logits, batch.labels, ttml.ops.ReduceType.MEAN)

    trainer = SFTTrainer(
        model=model,
        train_dataloader=dataloader,
        eval_dataloader=None,
        config=sft_cfg,
        optimizer=optimizer,
        lr_lambda=lr_lambda,
        callbacks=callbacks,
        checkpoint_saver=saver,
        checkpoint_loader=loader,
        compute_loss_func=_causal_lm_loss,
    )

    if resume_path:
        print(f"Resuming from {shorten_home(resume_path)}...", flush=True)
        trainer.load_checkpoint(resume_path)

    # ─ Build header sections ─
    padded_vocab = _padded_vocab(model, model_cfg.vocab_size)
    if model_cfg.vocab_size != padded_vocab:
        vocab_str = f"{model_cfg.vocab_size} -> {padded_vocab} padded"
    else:
        vocab_str = f"{model_cfg.vocab_size}"

    if training_cfg.scheduler_type == "warmup_linear":
        warmup_steps = resolve_warmup_steps(training_cfg, schedule_horizon)
        schedule_str = f"warmup_linear ; {warmup_steps:,} warmup ; {schedule_horizon - warmup_steps:,} decay"
        if schedule_horizon > effective_max_steps:
            # Run ends before the curve completes: only a prefix of a longer schedule.
            schedule_str += f" ; horizon {schedule_horizon:,} (run stops early at {effective_max_steps:,})"
        elif schedule_horizon < effective_max_steps:
            # Curve reaches min_lr at the horizon; the run then continues flat at min_lr.
            schedule_str += f" ; then {effective_max_steps - schedule_horizon:,} at min_lr"
    else:
        schedule_str = "constant"

    model_fields: list[tuple[str, str]] = [
        (
            "arch",
            f"{model_cfg.num_blocks} layers ; {model_cfg.embedding_dim} dim ; {model_cfg.num_heads} heads ; seq {seq_len}",
        ),
        ("params", f"{total_params:,}"),
    ]
    if flops_per_token > 0:
        model_fields.append(("flops", f"{flops_per_token / 1e9:.3g}G per token"))
    grad_ckpt = "on" if model_cfg.runner_type == ttml.models.RunnerType.MemoryEfficient else "off"
    model_fields.append(("grad ckpt", grad_ckpt))

    optimizer_fields: list[tuple[str, str]] = [
        ("name", optimizer.get_name()),
        ("lr", ", ".join(f"{lr:.2e}" for lr in optimizer.get_group_lrs())),
        ("schedule", schedule_str),
    ]
    native = ttml.autograd.PreferredPrecision.NATIVE
    master_dtypes = {
        t.get_value(native).dtype.name.lower() for t in model.parameters().values() if t.get_requires_grad()
    }
    optimizer_fields.append(("master dtype", ", ".join(sorted(master_dtypes))))
    reduce_dtype = ttml.autograd.AutoContext.get_instance().get_gradient_reduce_dtype()
    optimizer_fields.append(("reduce dtype", reduce_dtype.name.lower() if reduce_dtype else "gradient's own"))
    if training_cfg.use_clip_grad_norm:
        optimizer_fields.append(("clip", f"max-norm {training_cfg.clip_grad_norm_max_norm}"))

    # Training section: run length, data coverage, and seed.
    steps_str = f"{effective_max_steps:,}"
    if effective_max_steps < training_cfg.max_steps:
        steps_str += f" (epoch-capped from {training_cfg.max_steps:,})"
    tokens_to_process = effective_max_steps * tokens_per_step
    epochs = effective_max_steps / steps_per_epoch if steps_per_epoch else 0.0
    epoch_cap = f"{training_cfg.num_epochs} cap" if training_cfg.num_epochs > 0 else "no cap"
    training_fields: list[tuple[str, str]] = [
        ("steps", steps_str),
        ("tokens", f"{tokens_to_process:,}"),
        ("epochs", f"{epochs:.3g} ({epoch_cap})"),
        ("seed", str(training_cfg.seed)),
    ]

    batch_str = (
        f"size {training_cfg.batch_size} ; accum {training_cfg.gradient_accumulation_steps} "
        f"; global {global_batch:,} ; dropout {model_cfg.dropout_prob}"
    )

    hardware_fields: list[tuple[str, str]] = [
        ("chip", _device_arch_name()),
        ("mesh", "x".join(str(s) for s in mesh.shape)),
    ]
    if peak_tflops > 0:
        hardware_fields.append(("peak", f"{peak_tflops:.1f} TFLOPS bf16"))
    hardware_fields.append(("memory", f"{get_available_device_memory_in_bytes() / (1024 * 1024):,.0f} MB"))

    ckpt_lines: list[str] = []
    if args.checkpoint_dir:
        ckpt_pattern = os.path.join(args.checkpoint_dir, prefixed(args.checkpoint_prefix, "step_*.pkl"))
        ckpt_lines.append(f"save every {training_cfg.model_save_interval} -> {shorten_home(ckpt_pattern)}")
    if resume_path:
        ckpt_lines.append(f"resume {shorten_home(resume_path)} @ step {resume_step}")

    diag_lines: list[str] = []
    if args.track_memory:
        diag_lines.append("memory tracking enabled")

    sections: list[tuple[str, list[tuple[str, str]] | str]] = [
        ("config", args.config),
        ("training", training_fields),
        (
            "data",
            [
                ("path", shorten_home(data_path)),
                ("tokens", f"{corpus_tokens:,}"),
                ("windows", f"{len(dataset):,}"),
                ("vocab", vocab_str),
            ],
        ),
        ("model", model_fields),
        ("optimizer", optimizer_fields),
        ("batch", batch_str),
        ("hardware", hardware_fields),
    ]
    if ckpt_lines:
        sections.append(("checkpoint", "\n".join(ckpt_lines)))
    if diag_lines:
        sections.append(("diagnostics", "\n".join(diag_lines)))

    print_header(f"{model_cfg.model_type} - training", sections)

    start = time.time()
    trainer.train()
    elapsed = time.time() - start

    if args.checkpoint_dir:
        final_path = os.path.join(args.checkpoint_dir, prefixed(args.checkpoint_prefix, "final.pkl"))
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        saver(trainer, final_path)

    print()
    print("=" * 70)
    print("Training completed!")
    print(f"  - Total steps: {trainer.step}")
    print(f"  - Total time: {elapsed:.2f} s")
    print(f"  - Average loss: {avg_loss_cb.average:.6f}")
    print("=" * 70)


def run_inference(args: argparse.Namespace, seed: int) -> None:
    """Load checkpoint via `--model-path` and generate text from `--prompt`."""
    model, tokenizer, model_cfg, loaded_step = load_for_inference(args.model_path)
    seq_len = model_cfg.max_sequence_length

    total_params = sum(math.prod(p.shape()) for p in model.parameters().values())
    padded_vocab = _padded_vocab(model, model_cfg.vocab_size)
    vocab_str = (
        f"{tokenizer.vocab_size} -> {padded_vocab} padded"
        if tokenizer.vocab_size != padded_vocab
        else str(model_cfg.vocab_size)
    )

    sections: list[tuple[str, list[tuple[str, str]] | str]] = [
        (
            "checkpoint",
            [
                ("path", shorten_home(args.model_path)),
                ("step", f"{loaded_step:,}"),
            ],
        ),
        (
            "model",
            [
                (
                    "arch",
                    f"{model_cfg.num_blocks} layers ; {model_cfg.embedding_dim} dim ; {model_cfg.num_heads} heads ; seq {seq_len}",
                ),
                ("params", f"{total_params:,}"),
                ("vocab", vocab_str),
            ],
        ),
        ("prompt", repr(args.prompt)),
        (
            "generate",
            [
                ("tokens", str(args.max_new_tokens)),
                ("temp", str(args.temperature)),
                ("top-k", str(args.top_k)),
                ("mode", "greedy" if args.temperature < 0.01 else "sampling"),
                ("seed", str(seed)),
            ],
        ),
        (
            "hardware",
            [
                ("chip", _device_arch_name()),
                ("mesh", "x".join(str(s) for s in ttml.mesh().shape)),
                ("memory", f"{get_available_device_memory_in_bytes() / (1024 * 1024):,.0f} MB"),
            ],
        ),
    ]
    print_header(f"{model_cfg.model_type} - inference", sections)

    text, elapsed, first_token_s = generate(
        model,
        tokenizer,
        args.prompt,
        args.max_new_tokens,
        seq_len,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    output_divider = "[OUTPUT] "
    print(output_divider + "-" * (HEADER_WIDTH - len(output_divider)))
    print(text)

    n = args.max_new_tokens
    speed = f"{n / elapsed:.3g} tok/s" if elapsed > 0 else "n/a"
    if n > 1 and elapsed > first_token_s:
        speed += f"  ({(n - 1) / (elapsed - first_token_s):.3g} steady)"
    print_footer(
        f"{model_cfg.model_type} - generated",
        [("tokens", f"{n:,}"), ("time", f"{elapsed:.2f} s"), ("speed", speed)],
    )


# ── Main ──────────────────────────────────────────────────────────────────────


def resolve_moe_axis(device_cfg, mesh):
    """Resolve the MoE expert-parallel axis and reject a data-parallel one.

    ``device_cfg.moe_axis`` is an index into ``mesh_shape``. A placeholder axis
    is renamed to ``"moe_ep"``; an axis that already carries a name keeps it.
    A data-parallel axis (``dp`` or ``fsdp``, size above 1) is rejected:
    SparseMoEEP shards the experts across this axis, and DP and EP on one axis
    would leave the experts' gradients unscaled relative to the replicated
    parameters.

    Returns ``(mesh, axis_name)`` where ``axis_name`` is ``None`` when
    ``moe_axis`` is -1.
    """
    moe_ax = device_cfg.moe_axis
    if moe_ax == -1:
        return mesh, None
    shape = tuple(int(s) for s in device_cfg.mesh_shape)
    if not (0 <= moe_ax < len(shape)):
        raise ValueError(f"device_config.moe_axis ({moe_ax}) is out of range for mesh_shape of length {len(shape)}")
    names = list(mesh.axis_names)
    logical = names[moe_ax]
    if logical in ("dp", "fsdp") and shape[moe_ax] > 1:
        raise ValueError(
            f"device_config.moe_axis ({moe_ax}) selects the data-parallel {logical!r} axis; sparse_ep "
            "experts cannot be sharded on the same axis as data parallelism. Use a dedicated mesh axis "
            "or disable enable_ddp/enable_fsdp."
        )
    if logical.startswith("_"):
        names[moe_ax] = "moe_ep"
        mesh = ttml.Mesh(mesh.shape, tuple(names))
        return mesh, "moe_ep"
    return mesh, logical


def main() -> None:
    """Entry point: parse args, load configs + CLI overrides, open device mesh, dispatch to inference or training."""
    args = parse_args()

    tt_metal_root = get_tt_metal_runtime_root()
    tt_train_root = f"{tt_metal_root}/tt-train"
    configs_root = f"{tt_train_root}/configs"
    try:
        yaml_config = load_config(args.config, f"{configs_root}/training_configs")
        training_cfg = TrainingConfig(yaml_config)
        if training_cfg.model_config:
            model_yaml = load_config(training_cfg.model_config, tt_train_root)
            model_cfg = parse_model_config(model_yaml)
        else:
            print("Warning: no model_config specified; using defaults", file=sys.stderr)
            model_cfg = parse_model_config({})
    except FileNotFoundError as e:
        print(f"Error: config file not found: {e}", file=sys.stderr)
        raise

    if args.data_path:
        training_cfg.data_path = args.data_path
    if args.batch_size is not None:
        training_cfg.batch_size = args.batch_size
    if args.max_steps is not None:
        training_cfg.max_steps = args.max_steps
    if args.epochs is not None:
        training_cfg.num_epochs = training_cfg.epochs = args.epochs
    if args.max_grad_norm is not None:
        training_cfg.use_clip_grad_norm = True
        training_cfg.clip_grad_norm_max_norm = args.max_grad_norm
    if args.sequence_length is not None:
        model_cfg.max_sequence_length = args.sequence_length
    device_cfg = DeviceConfig(yaml_config)

    if args.embedding_placement is not None:
        if not isinstance(model_cfg.spec, LlamaSpec):
            raise SystemExit("error: --embedding-placement is only supported for model_type=llama")
        try:
            placement = ttml.models.EmbeddingPlacement.from_string(args.embedding_placement)
        except ValueError as e:
            raise SystemExit(f"error: {e}")
        if placement != ttml.models.EmbeddingPlacement.Replicated and not device_cfg.enable_tp:
            raise SystemExit(
                f"error: --embedding-placement {args.embedding_placement} requires tensor parallelism "
                "(enable_tp); the embedding table is only sharded under TP."
            )
        model_cfg.spec.embedding_placement = placement

    if args.checkpoint_dir:
        os.makedirs(args.checkpoint_dir, exist_ok=True)

    mesh = build_mesh(device_cfg)

    # Optional MoE-only expert-parallel axis (DeepSeek). device_cfg.moe_axis is an index
    # into mesh_shape; resolve_moe_axis renames a placeholder axis to "moe_ep" (unless it
    # already carries a parallelism name), rejects a data-parallel axis, and returns the
    # name recorded on the DeepSeek spec so SparseMoEEP partitions experts across it. When
    # enable_tp is true, MoE uses the "tp" axis and this is ignored.
    mesh, resolved_moe_axis = resolve_moe_axis(device_cfg, mesh)

    # Record the resolved MoE axis on the DeepSeek spec so sparse_ep partitions experts
    # across it. No-op for non-DeepSeek models.
    if model_cfg.model_type == "deepseek":
        model_cfg.spec.moe_axis_name = resolved_moe_axis

    if device_cfg.enable_ddp or device_cfg.enable_tp or device_cfg.enable_cp or resolved_moe_axis is not None:
        print(f"Mesh: shape={mesh.shape}, axis_names={mesh.axis_names}")
    ttml.open_device_mesh(mesh, tuple(device_cfg.device_ids) if device_cfg.device_ids else None)
    ttml.autograd.AutoContext.get_instance().get_device()
    ttml.manual_seed(training_cfg.seed)
    np.random.seed(training_cfg.seed)
    random.seed(training_cfg.seed)  # Python RNG drives the per-token sampling seed in inference

    inference_only = args.prompt and args.model_path
    try:
        if inference_only:
            run_inference(args, training_cfg.seed)
        else:
            run_training(args, yaml_config, training_cfg, model_cfg, device_cfg)
    finally:
        ttml.autograd.AutoContext.get_instance().close_device()


if __name__ == "__main__":
    main()
