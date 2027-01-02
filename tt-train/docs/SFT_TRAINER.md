# SFT Trainer

Supervised Fine-Tuning (SFT) trainer for adapting language models on Tenstorrent devices.
The API is inspired by [TRL's SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer) so that
users who know TRL face minimal friction.

---

## Quick Start

```python
from functools import partial
from datasets import load_dataset
from transformers import AutoTokenizer
from ttml.trainers import SFTConfig, SFTTrainer
from ttml.datasets import InMemoryDataloader, sft_collate_fn

# 1. Build model (any ttml model — Llama, NanoGPT, etc.)
model = ...
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")  # the tokenizer of your model


# 2. Prepare data: sft_collate_fn needs "input_ids" and "labels" in every example
def tokenize(example):
    messages = example["messages"]
    prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, return_dict=False)
    ids = tokenizer.apply_chat_template(messages, return_dict=False)
    labels = ids[1:]  # labels[t] is the target of input_ids[t]
    labels[: len(prompt) - 1] = [-100] * (len(prompt) - 1)  # score only the last reply
    pad = -len(labels) % 32  # the model needs a sequence length that is a multiple of 32
    return {"input_ids": ids[:-1] + [tokenizer.pad_token_id] * pad, "labels": labels + [-100] * pad}


dataset = load_dataset("trl-lib/Capybara", split="train")
dataset = dataset.map(tokenize, remove_columns=dataset.column_names)
# Drop rows whose prompt fills max_seq_len: truncation would leave nothing to score
dataset = dataset.filter(lambda e: any(label != -100 for label in e["labels"][:1024]))
collate = partial(sft_collate_fn, max_seq_len=1024, pad_token_id=tokenizer.pad_token_id)
train_loader = InMemoryDataloader(dataset, collate, batch_size=8, shuffle=True)

# 3. Train
trainer = SFTTrainer(
    model=model,
    train_dataloader=train_loader,
    eval_dataloader=None,
    config=SFTConfig(max_steps=5_000, learning_rate=2e-5),
)
trainer.train()
```

The model must accept sequences of up to `max_seq_len` tokens (`max_position_embeddings` for Llama).

---

## SFTConfig

`SFTConfig` is a dataclass that controls training-loop behaviour. Optimizer-specific
parameters are passed separately via the `optimizer` argument on `SFTTrainer`.

```python
from ttml.trainers import SFTConfig
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `max_steps` | `int` | `1000` | Total number of optimizer steps. |
| `gradient_accumulation_steps` | `int` | `1` | Micro-batches accumulated before each optimizer step. |
| `eval_interval` | `int` | `200` | Run evaluation every *N* steps (0 to disable). |
| `save_interval` | `int` | `500` | Save a checkpoint every *N* steps (0 to disable). |
| `checkpoint_dir` | `str` | `"checkpoints"` | Directory for checkpoint files. |
| `seed` | `int \| None` | `None` | RNG seed for reproducibility. |
| `max_seq_len` | `int` | `1024` | Maximum sequence length (used for the causal mask). |
| `learning_rate` | `float` | `2e-5` | Used only when `optimizer=None`: the `lr` of the default AdamW. With an explicit optimizer, its own `lr` (per param group) is the peak LR and this field is ignored, because the schedule multiplies the optimizer's initial LRs. |
| `warmup_steps` | `int` | `0` | Linear warmup steps for the default schedule. |
| `max_grad_norm` | `float` | `0.0` | Maximum gradient L2 norm for clipping (0 to disable). |
| `log_interval` | `int` | `1` | Progress-bar update frequency. `on_step_end` fires every step. |
| `gradient_checkpointing` | `bool` | `False` | Recompute activations during backward to save memory (~30% extra compute). |
| `eval_on_start` | `bool` | `False` | Also validate before the first step, after `on_train_begin`, when the run starts at step 0 (a resumed run does not). |
| `eval_on_end` | `bool` | `False` | Also validate after the last step, unless the run just did at its `eval_interval`. |
| `save_on_end` | `bool` | `False` | Also save the last step, after its validation, unless the run just did at its `save_interval` or resumed from that step. |

The last step's validation and save come before `on_train_end`. Without an `eval_dataloader` the run validates
nothing, at its `eval_interval` or at its start and end.

A validation's loss is the unweighted mean of the per-batch validation losses across `eval_dataloader`.

---

## SFTTrainer

```python
from ttml.trainers import SFTTrainer
```

### Constructor

```python
SFTTrainer(
    model,
    train_dataloader,
    eval_dataloader,
    config,
    optimizer=None,
    peft_config=None,
    lr_schedule=None,  # deprecated, use lr_lambda
    callbacks=None,
    compute_loss_func=None,
    loss_composer=None,
    attention_mask=None,
    checkpoint_saver=None,
    checkpoint_loader=None,
    *,
    lr_lambda=None,
    precision=None,
)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `model` | `AbstractModuleBase` | Model to fine-tune. |
| `train_dataloader` | `TTMLDataloader` | Training data loader. |
| `eval_dataloader` | `TTMLDataloader \| None` | Evaluation data loader. |
| `config` | `SFTConfig` | Trainer configuration. |
| `optimizer` | `OptimizerBase \| dict \| None` | Optimizer instance, config dict (see [Optimizer](#optimizer)), or `None` for default AdamW. |
| `peft_config` | `LoraConfig \| None` | When provided, wraps the model with `LoraModel` automatically (see [LoRA / PEFT](#lora--peft)). |
| `lr_schedule` | `Callable[[int], float] \| None` | Deprecated, use `lr_lambda`. |
| `callbacks` | `list[TrainerCallback] \| None` | Hooks into the training loop (see [Callbacks](#callbacks)). |
| `compute_loss_func` | `Callable \| None` | Custom `(logits, batch) -> loss` replacing the default masked cross-entropy. |
| `loss_composer` | `Any \| None` | Mesh composer for multi-device loss aggregation. Defaults to `concat_mesh_to_tensor_composer(device, 0)` which works for both single-device and DDP. Pass a custom composer to override. |
| `attention_mask` | `Any \| None` | Attention mask passed as the second argument to `model(input_ids, mask)`. `None` (default) lets the model generate a causal mask on the fly. |
| `checkpoint_saver` | `Callable[[SFTTrainer, str], str \| os.PathLike \| None] \| None` | Custom checkpoint writer called when saving at `save_interval` / `save_on_end` (see [Checkpoints](#checkpoints)). |
| `checkpoint_loader` | `Callable[[SFTTrainer, str], int] \| None` | Custom checkpoint reader called by `load_checkpoint(path)`, returning the restored step (see [Checkpoints](#checkpoints)). |
| `lr_lambda` | `Callable[[int], float] \| None` | Keyword argument. Custom `step -> factor` schedule: every step, each param group's LR is set to `factor` times its initial LR, so param groups keep their ratios. Overrides the default linear-warmup-then-constant. |
| `precision` | `dict \| None` | Keyword argument. The YAML's `training_config.precision` block as a dict (`master_dtype`, `reduce_dtype`; see [Precision](#precision)). Applied after the LoRA wrapping and before the optimizer is built from a dict or the default. `None` (default) means no block. Raises `ValueError` together with a ready optimizer instance, whose state is already sized. |

### Methods

| Method | Description |
|--------|-------------|
| `train()` | Run the full training loop for `config.max_steps` steps. Automatically cycles the dataloader. |
| `load_checkpoint(path)` | Restore a checkpoint through `checkpoint_loader` (or the default) and continue from its step. |

`trainer.step` is the number of optimizer steps taken, and `trainer.epoch` the 0-based epoch of the training data the
last step trained on, as the train dataloader counts it (`InMemoryDataloader.epoch`, which a dcp checkpoint saves with
the data position); a step whose micro-batches run past the end of an epoch is in the next one. `epoch` is `None` for
a dataloader that counts no epochs. `trainer.metrics` holds the latest recorded values (`train_loss` every step,
`val_loss` and `val_step` on validation) and may be extended by callbacks; checkpoints record them (see
[Checkpoints](#checkpoints)).

---

## Optimizer

The `optimizer` parameter accepts three forms:

```python
# 1. Pre-built optimizer instance
optimizer = ttml.optimizers.AdamW(model.parameters(), adamw_config)
SFTTrainer(..., optimizer=optimizer)

# 2. Config dict — forwarded to the optimizer registry
SFTTrainer(..., optimizer={"type": "AdamW", "lr": 1e-4, "weight_decay": 0.01})

# 3. None (default) — creates AdamW with config.learning_rate
SFTTrainer(..., optimizer=None)
```

Any optimizer registered with `ttml.optimizers.register_optimizer` can be used via the dict form.
See [TTML Onboarding — Optimizers](TTML_ONBOARDING.md) for the full list of built-in optimizers.

### Precision

Pass the config's precision block as `precision=` for fp32 master weights or fp32 gradient sums (see
[Mixed Precision](MIXED_PRECISION.md)):

```python
training_config = TrainingConfig(yaml_config)  # checks the precision block: a typo fails here
SFTTrainer(
    ...,
    optimizer={"type": "AdamW", "lr": 1e-4},
    precision=training_config.precision,  # e.g. {"master_dtype": "float32", "reduce_dtype": "float32"}
)
```

The trainer applies it before it builds the optimizer, so the optimizer state follows the stored dtype. With LoRA,
only the trainable adapters are converted; the frozen base keeps its dtype. `None` means no block, as for
`create_optimizer`: the parameters keep their dtype and no reduce dtype is stored. With a ready optimizer instance the
trainer applies nothing: apply the block when you create it, as `ttml.common.utils.create_optimizer` does when it is
given the whole config (`train.py`).

Weights loaded before the trainer is built went into the model's dtype, so fp32 master weights get them rounded to bf16
first; that changes nothing for bf16 files. For full fine-tuning from an fp32 file, build the trainer first and load the
weights after it, as `load_checkpoint` does on a resume: the block is applied once, by the trainer, and a loader that
writes into the dtype a parameter is stored in keeps the fp32 values. Checkpoints, the Python Llama and Qwen3 loaders
and the C++ safetensors loaders all do (see [fp32 master weights](MIXED_PRECISION.md#fp32-master-weights)). With LoRA
the order doesn't matter: the frozen base stays in bf16, so load it before the trainer as usual. Don't apply the block
yourself before the trainer wraps the model: `LoraModel` keeps the base's tensors, so the frozen base would stay in
fp32, 6 bytes per parameter (fp32 plus its bf16 view) instead of 2. The trainer warns when a frozen parameter is
stored in fp32.

---

## LoRA / PEFT

Pass a `LoraConfig` via `peft_config` to automatically wrap the model with LoRA adapters.
Base model parameters are frozen; only LoRA weights are trained.

```python
from ttml.trainers import SFTConfig, SFTTrainer, LoraConfig

trainer = SFTTrainer(
    model=model,
    train_dataloader=train_loader,
    eval_dataloader=None,
    config=SFTConfig(learning_rate=1e-4),  # higher LR typical for LoRA
    peft_config=LoraConfig(
        rank=8,
        alpha=16.0,
        target_modules=["qkv_linear", "out_linear"],  # attention layers of ttml's Llama
    ),
)
trainer.train()
```

`LoraConfig` fields:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `rank` | `int` | `8` | LoRA rank (bottleneck dimension). |
| `alpha` | `float` | `16.0` | Scaling factor (`alpha / rank`). |
| `target_modules` | `list[str]` | `[]` | Regex patterns matching module names to wrap. |
| `use_rslora` | `bool` | `False` | Use rank-stabilized scaling (`alpha / sqrt(rank)`). |
| `is_bias_trainable` | `bool` | `False` | Unfreeze bias terms in wrapped layers. |
| `trainable_modules` | `list[str]` | `[]` | Additional module name prefixes to unfreeze. |
| `lora_dropout` | `float` | `0.0` | Dropout applied to LoRA input during training. |

---

## Callbacks

Subclass `TrainerCallback` and override any hooks you need:

```python
from ttml.trainers import TrainerCallback

class WandbLogger(TrainerCallback):
    def on_step_end(self, trainer, step, loss, lr):
        wandb.log({"loss": loss, "lr": lr}, step=step)

    def on_eval_end(self, trainer, step, eval_loss):
        wandb.log({"eval_loss": eval_loss}, step=step)

trainer = SFTTrainer(..., callbacks=[WandbLogger()])
```

| Hook | Signature | When |
|------|-----------|------|
| `on_train_begin` | `(trainer)` | After `model.train()`, before first step. |
| `on_after_forward` | `(trainer, batch, loss)` | After each micro-batch's forward. |
| `on_after_backward` | `(trainer, batch)` | After each micro-batch's backward. |
| `on_before_optimizer_step` | `(trainer)` | After backward / gradient accumulation, before grad clipping and `optimizer.step()`. |
| `on_step_end` | `(trainer, step, loss, lr)` | Every step, after the optimizer step; `loss` is the step's mean micro-batch loss. |
| `on_eval_end` | `(trainer, step, eval_loss)` | After each evaluation pass. |
| `on_save` | `(trainer, step, path)` | After each checkpoint save; `path` is where the saver wrote it. |
| `on_train_end` | `(trainer)` | After the final step, and its `eval_on_end` validation and `save_on_end` save. |

---

## Datasets and Collation

### Batch

All dataloaders must yield `Batch` objects:

```python
@dataclass
class Batch:
    input_ids: Tensor   # [B, 1, 1, T]  uint32
    labels: Tensor      # [B, T]         uint32
    loss_mask: Tensor   # [B, 1, T, 1]  bfloat16
```

**Loss mask contract:** `loss_mask.sum() == B * T` so that `mean(cross_entropy * loss_mask)`
gives the per-completion-token loss.

> **Warning — custom collate functions must respect the loss mask contract.**
>
> The default loss computation multiplies the per-token cross-entropy by `loss_mask` and
> takes the **mean** over `B * T` elements. This only produces a correct per-completion-token
> loss when `loss_mask` is normalized so that `loss_mask.sum() == B * T`. The built-in
> `sft_collate_fn` handles this automatically, but if you write your own `collate_fn` you
> **must** normalize `loss_mask` the same way — for example, by scaling each sequence's mask
> so the batch total equals `B * T`. If the mask is not normalized (e.g. it contains raw 0/1
> values), your reported losses will be incorrectly scaled and will not reflect the true
> per-completion-token loss.

### TTMLDataloader

Abstract base class. Subclass it and implement `__iter__` and `__len__`:

```python
class TTMLDataloader(ABC):
    def __init__(self, dataset, collate_fn, batch_size): ...

    @abstractmethod
    def __iter__(self) -> Iterator[Batch]: ...

    @abstractmethod
    def __len__(self) -> int: ...
```

### InMemoryDataloader

Ready-to-use concrete dataloader for in-memory and HuggingFace datasets:

```python
from ttml.datasets import InMemoryDataloader

loader = InMemoryDataloader(
    dataset,           # indexable dataset (list, HF Dataset, etc.)
    collate_fn,        # Callable[[list], Batch]
    batch_size=8,
    shuffle=True,      # reshuffle each epoch
    drop_last=True,    # drop incomplete final batch
)
```

### sft_collate_fn

Built-in collate function for SFT with prompt/completion masking:

```python
from functools import partial
from ttml.datasets import sft_collate_fn

collate = partial(sft_collate_fn, max_seq_len=1024, pad_token_id=tokenizer.pad_token_id)
```

Expects each example to be a dict with `"input_ids"` and `"labels"` (`-100` at the positions
whose target is a prompt token, `t < prompt_len - 1`). Handles padding, truncation, and loss mask normalization.
`labels[t]` is scored against the logits at position `t` with no shift, so it must already
be the next-token target of `input_ids[t]` (not a copy of `input_ids`).

Optional keyword arguments:

- `mapper`: a mesh mapper (`ttml.mesh().axis_mapper("dp", tdim=0)`) that splits the batch over the data-parallel devices.
- `batch_size`: pads a short batch (the last one of a validation set kept whole) with fully masked rows.
- `pad_to_max_seq_len`: when `True`, pads every batch to `max_seq_len` instead of its longest example. Device
  attention takes whole 32-token tiles, and one shape compiles its programs once.

---

## Gradient Checkpointing

Enable activation recomputation to reduce memory at the cost of extra compute:

```python
SFTConfig(gradient_checkpointing=True)
```

This sets the model's `runner_type` to `RunnerType.MemoryEfficient`, which re-runs each
transformer block's forward pass during backward instead of caching activations.

---

## Gradient Clipping

```python
SFTConfig(max_grad_norm=1.0)
```

Uses `ttml.core.clip_grad_norm` (L2 norm) after gradient accumulation and before the
optimizer step. Set to `0.0` (default) to disable.

It runs after `ttml.sync_gradients`, so under DDP, FSDP, HSDP and tensor or
sequence parallelism (with or without LoRA) it clips by the norm of the whole
model: the sync averages the data-parallel copies and sums the gradients marked
partial with `ttml.parallel.mark_partial`, and `clip_grad_norm` adds up each
sharded gradient's sum of squares over the mesh axes its parameter is sharded on.
On a mesh with devices on other hosts it takes only replicated gradients (DDP across hosts) for now.

---

## DDP / Multi-device

`SFTTrainer` trains data-parallel with no DDP-specific option: open a mesh with a `dp` axis and split each batch over
it. The trainer syncs the gradients itself every step (`ttml.sync_gradients`, from the parameters' placements); no
callback is needed.

```python
import ttml
from functools import partial
from ttml.datasets import InMemoryDataloader, sft_collate_fn

ttml.open_device_mesh(ttml.Mesh((num_devices, 1), ("dp", "tp")))
mapper = ttml.mesh().axis_mapper("dp", tdim=0)
collate = partial(sft_collate_fn, max_seq_len=1024, pad_token_id=pad_id, mapper=mapper, pad_to_max_seq_len=True)
loader = InMemoryDataloader(examples, collate, batch_size=global_batch_size, shuffle=True)
SFTTrainer(model, loader, None, config).train()
```

`batch_size` is global: each device takes `batch_size / num_devices` examples. Loss aggregation across devices is
handled by the default `concat_mesh_to_tensor_composer(device, 0)`; pass `loss_composer` to override it.

See [`sources/examples/lora_llama/train_lora_llama_sft.py`](../sources/examples/lora_llama/train_lora_llama_sft.py)
for a complete DDP + LoRA example.

---

## Checkpoints

`ttml.trainers.DcpCheckpointing` saves and resumes a run with
[distributed checkpointing](DISTRIBUTED_CHECKPOINTING.md): the model, the optimizer state, the data position and every
generator, on any mesh. `io.save(trainer, directory)` and `io.load(trainer, directory)` write and restore DCP state in
a directory of your own (`ttml.jobs` keeps the state in `ckpt-step-<N>/state`). Pass validated identity keys via
`header=` and optional informational (non-validated) keys via `metadata=`.

```python
from ttml.trainers import DcpCheckpointing

io = DcpCheckpointing(header={"model": model_name}, trainable_only=True, keep_last=2, keep_best=1)
trainer = SFTTrainer(
    ...,
    eval_dataloader=val_loader,
    config=SFTConfig(eval_interval=100, save_interval=100, checkpoint_dir="runs/a"),
    checkpoint_saver=io.saver,
    checkpoint_loader=io.load,
)
if (latest := io.latest("runs/a")) is not None:
    trainer.load_checkpoint(latest)
trainer.train()
```

Use `io.save(trainer, directory)` / `io.load(trainer, directory)` when writing DCP state into a custom directory layout
without automatic step-directory naming or rotation.

Each header records the step, the tt-metal build and the trainer's `metrics` (`dcp.read_header(path)["metrics"]`).
`keep_last=N` keeps the newest N checkpoints. `keep_best=N` also keeps the N with the best `best_metric` (`val_loss`
by default, or a metric a callback sets; `best_mode="max"` when higher is better), each measured at its own step: a
checkpoint saved between validations doesn't rank on the previous validation's loss. A callback computing a custom
metric less often than every step should also set `trainer.metrics[f"{name}_step"] = step` so stale values don't rank
intervening saves (an unstamped custom metric is treated as measured at every save). The newest is always kept. A
`best_metric` the trainer doesn't record by the first save (`train_loss`, `val_loss`, or one a callback has set), or
`val_loss` when no saved step is validated, is logged as a warning: no checkpoint would rank by it, so only the newest
(and `keep_last`'s) would stay.

To run fine-tuning from one config, with HuggingFace models, PEFT adapters, plug-ins and a command line, see
[Fine-tuning](TRAINING.md).

---

## Complete Example

See [`sources/examples/gsm8k_finetune/gsm8k_finetune.py`](../sources/examples/gsm8k_finetune/gsm8k_finetune.py)
for a full working example that fine-tunes GPT-2 on the GSM8K math dataset using
`SFTTrainer` with a custom collate function and SpeedrunScheduler.
