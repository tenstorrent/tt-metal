# Training

`ttml.jobs` turns one config into one training run on the existing trainers. It builds the device mesh, the
model (a HuggingFace checkpoint, with LoRA), the tokenized data, the optimizer and the trainer, runs it, and writes
checkpoints a server can serve. It holds no training loop: supervised fine-tuning, its strategy so far, runs
`ttml.trainers.SFTTrainer` ([SFT Trainer](SFT_TRAINER.md)).

Each component is a module of its own, and the ones a model bring-up or a service brings its own of (the model, the
data, the loss, the optimizer) plug in by name, from code outside ttml: see [Plug-ins](#plug-ins).

```bash
python -m ttml.jobs tt-train/configs/training_configs/sft_llama_3_2_1b_sst2_lora.yaml --max-steps 30 --output-dir runs/sst2
```

```python
from ttml.jobs import TrainingJob

job = TrainingJob(callbacks=[...])
try:
    job.setup(config)  # the YAML below, as a dict: a file's content, or a request mapped to it
    job.train()
finally:
    job.cleanup()
```

---

## Config

A run's config follows a subset of the YAML layout `train.py` and the GRPO examples read: `training_config`, `device_config`
(read with `ttml.common.config.DeviceConfig`), and `transformer_config` (or the file `training_config.model_config`
names), matching `TrainingConfig`'s defaults for shared keys (except `max_steps`/`num_epochs`, where at least one is
required, and `validation_batch_size`, which defaults to `batch_size`). The strategy is the block `training_config` holds: `sft_config` for supervised fine-tuning, which holds what
the shared blocks have no key for. Unknown keys are refused at the top level and in `training_config`, inline
`transformer_config`, `device_config`, and `sft_config`; `ttml.jobs.read_config(config)` reads and checks the whole
config with no device.

```yaml
training_config:
  model_source: meta-llama/Llama-3.2-1B   # a HuggingFace directory or hub id, as in GRPO
  seed: 0                           # TrainingConfig's default: 42
  batch_size: 8                     # global: data parallel splits it, so it divides by the data-parallel devices
  validation_batch_size: 8          # by default batch_size
  max_steps: 30                     # and/or num_epochs: the run ends at whichever comes first, as in train.py
  gradient_accumulation_steps: 1
  eval_every: 10                    # validate every N steps (0: never); TrainingConfig's default: 200
  model_save_interval: 10           # save every N steps (0: never; must be 0 if sft_config.checkpoint is omitted)
  checkpoint_dir: runs/sst2
  optimizer: {type: AdamW, lr: 1.0e-4, weight_decay: 0.01}   # ttml.optimizers.create_optimizer's dict
  precision: {master_dtype: float32}   # optional: train.py's block, which the trainer applies (MIXED_PRECISION.md)
  use_clip_grad_norm: false         # with clip_grad_norm_max_norm (1.0)
  scheduler_type: identity          # or warmup_linear: warmup_steps (or warmup_ratio, 0.1), then down to min_lr_ratio
  sft_config:
    model: {provider: hf, revision: null, options: {}}   # how model_source is found: hf, or a registered provider
    lora: {r: 4, alpha: 8, dropout: 0.0, target_modules: [q_proj, k_proj, v_proj, o_proj]}  # omit: full fine-tuning
    data: {provider: sst2, options: {max_validation_examples: 64}, shuffle: true}   # sst2 | alpaca | custom, or one registered
    loss: null                      # {type: <registered loss>, options: {...}}; null: SFTTrainer's own
    eval_on_start: true             # validate before the first step
    eval_on_end: true               # and after the last
    checkpoint:                     # omit (with model_save_interval: 0): no checkpoints; set: needs model_save_interval > 0 or save_last: true
      format: peft                  # peft (LoRA runs), hf (full fine-tunes) or tt (the dcp state alone)
      save_last: true
      resume_state: false           # also save the dcp state a run resumes from (a tt checkpoint is that state)
      keep_last: null               # keep the newest N
      keep_best: null               # and the N best by best_metric, measured at their own step
      best_metric: val_loss         # or a metric a callback sets in trainer.metrics (with <name>_step if periodic)
      best_mode: min                # max when higher is better
      fresh: false                  # true: clear prior checkpoints in checkpoint_dir instead of resuming or refusing
transformer_config:
  model_type: null                  # built-in architecture override (llama, qwen3); null: config.json's own
  runner_type: default              # memory_efficient: gradient checkpointing (recompute each block in backward)
  embedding_placement: null         # optional TP Llama embedding layout (e.g. vocab_parallel; auto for tied Llama TP)
  max_sequence_length: 64           # every batch is padded to it; a multiple of 32
device_config:
  mesh_shape: [1, 1]                # with enable_ddp or enable_fsdp (+ fsdp_replicate_params, lazy_parameter_init), enable_tp, device_ids
```

As in GRPO, the architecture comes from the model's HuggingFace config. Inline `transformer_config` accepts only
`model_type`, `runner_type`, `embedding_placement`, and `max_sequence_length` (unknown keys are refused); legacy YAML
files referenced by `training_config.model_config` (which must contain a `transformer_config:` mapping and cannot be
combined with inline `transformer_config`) have their from-scratch size keys ignored.

`device_config` splits each batch over a data-parallel axis (`enable_ddp`) or an FSDP one (`enable_fsdp`), and the
layers over a tensor-parallel one (`enable_tp`). FSDP also shards every weight but those `fsdp_replicate_params`
matches, as `train.py` does: with `lazy_parameter_init: true` (the default; set `false` for eager init), the model is
built as metadata, each block and then the model are `fully_shard`ed, and its weights are allocated already sharded and
loaded into their shards, so no device holds the whole model. It runs full fine-tunes (LoRA under FSDP isn't supported
yet). `enable_ddp` with `enable_fsdp` (HSDP), `enable_tp` with `enable_fsdp` (no test runs it yet), `enable_cp`,
`enable_sp`, a MoE axis and multihost runs are refused before a device opens.

## Components

| Component | Config | Built in | Adds one |
|---|---|---|---|
| The model | `sft_config.model.provider` + `options` | `hf` (Llama, Qwen3) | `ttml.jobs.register_model_provider(name, factory)` |
| The data | `sft_config.data.provider` + `options` | `sst2`, `alpaca`, `custom` | `ttml.jobs.register_dataset_provider(name, factory)` |
| The loss | `sft_config.loss.type` + `options` | `cross_entropy` (default: `SFTTrainer`'s own) | `ttml.jobs.register_loss(name, factory)` |
| The optimizer | `training_config.optimizer.type` + its keys | ttml's (`AdamW`, `SGD`, ...) | `ttml.optimizers.register_optimizer(type, creator)` |

`setup` looks every name up before a device opens; an unknown one is refused with the registered names.
`register_model_provider`, `register_dataset_provider`, and `register_loss` are provisional while `#71311`, `#71312`,
and `#71313` finalize the layer-level registries.

### The model

A model provider makes the model in two steps, so a bad request fails before a device opens:

- `factory(settings, mesh)` runs with no device open. `settings` is a `ModelSettings`: `name` (`model_source`),
  `provider`, `revision`, `options`, `model_type`, `runner_type`, `embedding_placement`, `max_sequence_length` and
  `lora`. It finds or fetches the model and checks it against the mesh (`MeshPlan`: its tensor-parallel size, say), and
  returns a `ModelProvider`: its `tokenizer`, the `base_model` name checkpoints record, whether it `exports_hf` (and
  optionally `vocab_size` for pre-device token-ID bounds checks).
- `provider.build()` runs on the open device and returns a `BuiltModel`: the model that trains (a `LoraModel` with
  LoRA), the base model, its `hf_spec` (which the `peft` and `hf` formats need to export weights; without it a run
  saves `tt` checkpoints), optional `hf_source_dir` (which the `hf` format uses to copy `config.json` and tokenizer
  files alongside the exported weights), and optional `loaded` (`ttml.formats.hf.LoadResult` so `ttml.jobs.verify`
  can verify every parameter was loaded).

`hf` reads a local directory or downloads a hub id, and checks it with `ttml.models.check_hf`: the model type, the
config, every tensor with its shape and a float dtype, the LoRA targets, and how tensor parallel splits the model over
the configured mesh. It builds with `ttml.models.from_hf`, which loads every base weight from the checkpoint through
`ttml.formats.hf.load`. LoRA targets are HF projection names. A fused ttml layer (Llama's `qkv_linear` and `w_gate_up`
on one device and under tensor parallel; Qwen3's `kv_proj` on one device per data-parallel replica) gets an adapter per
projection, as PEFT has them, so any of its projections can be targeted alone. `transformer_config.model_type` overrides `config.json`'s `model_type` when
loading a compatible checkpoint (e.g. a Mistral-compatible Llama), and `runner_type` goes to the model's config.
DeepSeek has no HuggingFace loader yet: train it from a dcp checkpoint.

A model type `from_hf` doesn't build yet plugs in via `ttml.jobs.register_model_provider`, calling
`ttml.formats.hf.check` and `ttml.formats.hf.load` over the model's `@classmethod def hf_spec(cls, config,
parameter_names=None) -> HfSpec`. See [Bringing up a model](#bringing-up-a-model).

### The data

A dataset provider turns `sft_config.data` into tokenized examples: `input_ids` and `labels`, the next-token target of each
position, `-100` on the prompt. Its factory is `factory(options, tokenizer, max_sequence_length)`, where `options` is
the parsed instance of the factory's required `Options` attribute — a `ttml.jobs.Block` subclass (`extra="forbid"`,
`allow_inf_nan=False`) or `ttml.jobs.EmptyOptions` when it takes no options (required on registered model providers,
dataset providers, and losses alike, and checked before anything is downloaded). A provider may also implement
`metadata()`, which each checkpoint records as `dataset_metadata.json`. `TrainingJob(dataset=...)` takes a provider
object directly. The built-in providers declare their options; they
tokenize the prompt and the response apart, take the loss on the response and its EOS only, and drop examples longer
than `max_sequence_length`, logging how many. Each takes `max_train_examples` and `max_validation_examples`, and:

| Provider | Data | Its own options |
|---|---|---|
| `sst2` | GLUE SST-2, answered as `{"label": "positive"}` | none |
| `alpaca` | tatsu-lab/alpaca; validation carved out of its one split | `validation_ratio` (0.02) |
| `custom` | local JSON / JSONL / CSV / Parquet, rendered with the alpaca template | `train_path`, `validation_path`, `file_type`, `template`, `column_mapping` |

### The loss

Without `sft_config.loss`, `SFTTrainer` takes its own: cross-entropy over the response tokens. A registered loss's factory is
`factory(options)`, given its parsed `Options` block. It returns `SFTTrainer`'s `compute_loss_func`: `(logits, batch) -> loss`, a scalar
`ttml.autograd.Tensor`, which applies `batch.loss_mask` itself. Validation scores with it too.

### The optimizer

`training_config.optimizer` is the dict `ttml.optimizers.create_optimizer` takes, as in train.py. Its `type` is checked against
`ttml.optimizers.registered_optimizer_types()` before a device opens: ttml's own, and those registered from Python with
`ttml.optimizers.register_optimizer(type, creator)`, where `creator(config, parameters)` returns an `OptimizerBase`.
The other keys are the optimizer's own.

## Plug-ins

Code outside ttml (a bring-up's repository, a service's) registers its components in a plug-in: a Python module that
registers them when imported. `ttml.jobs.load_plugins` imports
plug-ins from three places, each once per process, and `read_config` / `TrainingJob.setup` call it before validating
a config, so a plug-in that fails to load fails fast (`PluginError`, naming it):

- installed packages, through the entry-point group `ttml.jobs.plugins`. Installing the package (into a
  service's image, say) is all it takes:

  ```toml
  # the plug-in package's pyproject.toml
  [project.entry-points."ttml.jobs.plugins"]
  my_bringup = "my_bringup.ttml_plugin"
  ```

- `$TTML_JOBS_PLUGINS`: comma-separated dotted module names, for code on `sys.path` that isn't installed;
- the caller: `load_plugins(["my_bringup.ttml_plugin"])`, or `--plugin my_bringup.ttml_plugin` on the command line.

A plug-in that provides every component:

```python
# my_bringup/ttml_plugin.py
import ttml
from dataclasses import replace

from ttml.jobs import (
    Block,
    EmptyOptions,
    InMemoryProvider,
    register_dataset_provider,
    register_loss,
    register_model_provider,
)
from ttml.jobs.model import HfModelProvider


class Store(HfModelProvider):
    """Models from our store: training_config.model_source is a key in it.
    Subclasses that accept custom ``sft_config.model.options`` override ``Options`` with a ``ttml.jobs.Block`` subclass.
    """

    def __init__(self, settings, mesh):
        super().__init__(replace(settings, name=fetch(settings.name)), mesh)


class MyLossOptions(Block):
    margin: float = 0.0


def build_my_data(options, tokenizer, max_len):
    return InMemoryProvider(load(tokenizer))


build_my_data.Options = EmptyOptions


def build_my_loss(options):
    return my_loss(**options.model_dump())


build_my_loss.Options = MyLossOptions

register_model_provider("store", Store)
register_dataset_provider("my_data", build_my_data)
register_loss("my_loss", build_my_loss)
ttml.optimizers.register_optimizer(
    "MyOptimizer", lambda config, parameters: MyOptimizer(parameters, **{k: v for k, v in config.items() if k != "type"})
)
```

```yaml
training_config:
  model_source: my-model-v1
  batch_size: 8
  max_steps: 100
  optimizer: {type: MyOptimizer, lr: 1.0e-4}
  sft_config:
    model: {provider: store}
    lora: {...}
    data: {provider: my_data}
    loss: {type: my_loss, options: {margin: 0.1}}
transformer_config: {max_sequence_length: 512}
```

`ttml.jobs.registered_components()` lists what a config can name once the plug-ins are loaded.

## Trainable models and presets

Each trainable model is registered separately (under `tt-train/configs/training_models/` or via
`ttml.jobs.register_trainable_model(path_or_mapping)`) so `ttml.jobs` and training servers keep track of every model
offered as trainable:

```yaml
# tt-train/configs/training_models/llama_3_1_8b_instruct.yaml
model:
  id: meta-llama/Llama-3.1-8B-Instruct
  hf_config:                        # what the limits depend on in the model's config.json
    model_type: llama
    hidden_size: 4096
    intermediate_size: 14336
    num_hidden_layers: 32
    num_attention_heads: 32
    num_key_value_heads: 8
    vocab_size: 128256
    tie_word_embeddings: false
```

A preset binds one registered trainable model to a strategy, device type, method, tested limits, device mesh, and
optional component configuration — decoupled from `train.py`'s `training_config` / `transformer_config` layout:

```yaml
# tt-train/configs/training_presets/llama_3_1_8b_instruct/sft_p150_lora_1k.yaml
preset:
  name: llama-3.1-8b-instruct/sft-p150-lora-1k
  model: meta-llama/Llama-3.1-8B-Instruct
  strategy: sft
  method: lora                      # lora: sft_config.lora is set; full: every weight trains
device:
  type: p150
  mesh_shape: [1, 1]
limits:
  general:
    max_sequence_length: 1024       # largest transformer_config.max_sequence_length verified at bring-up
  model:
    lora:
      target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
  # optimizer: {}
  # loss: {}
components:
  model:
    provider: hf
    runner_type: memory_efficient
  optimizer:
    type: AdamW
  loss:
    type: cross_entropy
```

```bash
python -m ttml.jobs --list-models
python -m ttml.jobs --list-presets
python -m ttml.jobs --preset llama-3.1-8b-instruct/sft-p150-lora-1k job.yaml
```

A preset has four top-level blocks — decoupled from `train.py`'s `training_config` / `transformer_config` layout,
hardcoding all backend implementation choices not exposed in a training service's job request:

- `preset`: `name` (reflecting model, strategy, device, method, and limits), `model` (a registered trainable model id),
  optional `strategy` (default `sft`), and `method` (`lora` or `full`).
- `device`: hardware `type` (`p150`, `p300`, `p300x2`, ...) plus mesh and parallelism (`mesh_shape`, `enable_ddp`,
  `enable_fsdp`, `enable_tp`, ...).
- `limits`: bring-up bounds checked against the job, partitioned by scope:
  - `general`: `max_sequence_length` (multiple of 32);
  - `model`: optional `lora` bounds (`max_rank`, `target_modules` allowlist of layers where LoRA attaches and extracts
    cleanly; LoRA presets only);
  - `optimizer`, `loss`: optional extensible limit sections.
- `components`: pinned component implementations and backend configuration (each registered independently in `ttml`,
  built-in or external):
  - `model`: `provider`, `model_type`, `runner_type`, `embedding_placement`, `reduce_dtype`, `options`;
  - `optimizer`: `type`, `master_dtype`, `options` (merged at key level so a job only passes hyperparameters like `lr`
    and `weight_decay`);
  - `loss`: `type`, `options` (defaults to built-in `cross_entropy` when omitted by a preset).

`ttml.jobs.apply_preset(name, job)` translates the preset onto a job config with no device, before anything is
downloaded, and refuses a job that sets what the preset sets, whose `model_source` the preset's trainable model doesn't
cover, whose method isn't the preset's, or that exceeds `limits`.
`find_presets(model, device_type, method)` finds the presets for a deployment, which is how a training server picks one.

A registered trainable model covers its hub `id`, and a local directory whose `config.json` has every value its optional
`hf_config` lists: a copy of that model, or a fine-tune of it, such as a `ttml.jobs.export` directory.
The limits depend on the architecture and its sizes, not on the name. A hub id that isn't registered isn't looked up:
nothing is downloaded before the job is accepted.

The built-in models live under `tt-train/configs/training_models` and built-in presets under
`tt-train/configs/training_presets`; a plug-in registers its own with `ttml.jobs.register_trainable_model(...)` and
`ttml.jobs.register_preset(...)`. `tests/e2e/test_training_presets.py` runs every built-in preset of
the machine's device types (`TT_TRAINING_DEVICE_TYPE=p150`) at its limits, and checks that the validation loss falls
and that the model's `hf_config` matches its checkpoint. Nightly CI currently runs the `p150` preset on hardware;
`p300` and `p300x2` presets are schema-tested in unit tests pending a dedicated multi-chip e2e leg.

| Preset | Mesh | `max_sequence_length` | CI hardware status |
|---|---|---|---|
| `llama-3.1-8b-instruct/sft-p150-lora-1k` | 1 chip | 1024 | Verified (`bh_p150b_civ2` nightly e2e) |
| `llama-3.1-8b-instruct/sft-p300-lora-1k` | 2 chips, TP | 1024 | Schema-tested (pending `p300` e2e leg) |
| `llama-3.1-8b-instruct/sft-p300x2-lora-1k` | 4 chips, TP | 1024 | Schema-tested (pending `p300x2` e2e leg) |
| `llama-3.1-8b-instruct/sft-p300x2-full-1k` | 4 chips, FSDP | 1024 | Schema-tested (pending `p300x2` e2e leg) |

All of them run `memory_efficient` (gradient checkpointing).

## Bringing up a model

A bring-up makes a model ttml.jobs trains, and a training server offers, from a package of its own. It delivers,
registered from its plug-in (see [Plug-ins](#plug-ins)):

1. **The model** on ttml modules: per-projection LoRA on fused layers (so adapters map to HF names), tensor-parallel
   layers if it splits, blocks `fully_shard` can wrap, and `runner_type` support.
2. **Its HF translation**: define `@classmethod def hf_spec(cls, config, parameter_names=None) -> HfSpec` on the model
   class using declarative `ttml.formats.WeightRule` and `TensorTransform` descriptors.
   That single spec drives the load, the HF and PEFT exports, and the dcp layout checks: it is what makes a trained
   model servable. `Llama.hf_spec` and `Qwen3.hf_spec` are examples.
3. **Trainable model and presets**: register the trainable model (`ttml.jobs.register_trainable_model`) with the
   `hf_config` that covers local copies of the model, and register a preset (`ttml.jobs.register_preset`) for each kind
   of hardware and method it trains on with the limits they were run at
   ([Trainable models and presets](#trainable-models-and-presets)).
4. **Components of its own**, if any: a model provider, datasets, a loss, an optimizer.

`ttml.jobs.verify` verifies a package on a checkpoint of its model:

```bash
python -m ttml.jobs.verify <hf_dir> --plugin my_bringup.ttml_plugin --model-name my-org/my-model --device --check-reuse
```

Pass `--model-provider <name>` (or `--preset <name>`, which supplies the preset's `device` and
`components` settings for multi-chip or external-provider models). With no device: the plug-ins load; the model
provider takes the checkpoint; the spec reads every tensor of the checkpoint (one nothing reads would be dropped from
every export); the tensor-parallel split of each preset that uses one; each preset covering the model applies to a job,
and its `hf_config` is the checkpoint's (without `--model-name`, the presets are the ones whose `hf_config` the
checkpoint has). With `--device`, on one chip (or the mesh of `--preset`):

- the model builds with every parameter loaded;
- its logits match `transformers'` (when `transformers` has the architecture);
- its HF export gives back the checkpoint bit for bit (a checkpoint shipped in float32 or float16 comes back rounded to
  the bfloat16 the model holds);
- a PEFT adapter exported from it loads back into it (skipped on FSDP presets);
- with that adapter, its logits match `peft`'s on the `transformers` model (when `peft` is installed): an adapter PEFT
  reads as another projection, or at another scale, round-trips but fails here.

With `--check-reuse`, two back-to-back `TrainingJob` runs execute on one instance (one aborted mid-step, one finishing
a step) with `ttml.core.distributed.release_metal_env()` between them, verifying the provider leaks no device state in
a long-lived training server worker.

`--logits-tolerance` (0.03) bounds both logits checks. The `transformers` model is held in float32 in host memory: 4
bytes a parameter. A bring-up's own CI then runs each of its presets at its limits on its hardware, as
`tests/e2e/test_training_presets.py` does for the built-in ones.

How its trained models get served: a full fine-tune's `tt` checkpoints export to HuggingFace directories on the host
(`python -m ttml.jobs.export`, see [Checkpoints](#checkpoints)); a LoRA run's `peft` adapters merge into the base
model. A training server prepares either for inference from one endpoint. Inference itself needs the architecture on
the inference side: an inference bring-up.

## The run

- `setup` loads the plug-ins, then runs every check that needs no device: the mesh, the data's options (before the
  model is fetched, so a misspelled one costs no download), the model (its provider), the data (at least one batch),
  the batch split over the data-parallel devices, the optimizer and the loss, the run's length, and the state it
  resumes from. Only then does it open the device and build the model, the data loaders, the optimizer and the
  trainer.
- `train` runs the trainer. It validates before the first step, every `eval_every` steps and after the last, and
  saves every `model_save_interval` steps and the last step: `sft_config`'s `eval_on_start`, `eval_on_end` and
  `checkpoint.save_last` set `SFTConfig`'s `eval_on_start`, `eval_on_end` and `save_on_end`. The epoch is the training data's own count
  (`trainer.epoch`): a step whose batches run past the end of an epoch is in the next one.
- `cleanup` frees the run and closes the device. It is safe to call twice and after any failure. One `TrainingJob`
  runs one config after another, as a service does.

## Checkpoints

`sft_config.checkpoint.format` names what each checkpoint is, and must suit the run:

| `format` | The checkpoint | Runs |
|---|---|---|
| `peft` | The LoRA adapter, which `PeftModel.from_pretrained` loads onto `base_model_name_or_path`. | LoRA only |
| `hf` | The model, as `save_pretrained` writes it. A LoRA run's adapters are not merged into a model, so a LoRA run cannot use it. | Full fine-tunes only |
| `tt` | The dcp state alone: the weights the run trains (a LoRA run's adapters, or every weight), the optimizer state, the data position and the generators. The cheapest save: every device writes its own shards, nothing is gathered. | Any |

A format that does not suit the run is refused before anything is downloaded or opened, and so are `peft` and `hf`
for a model provider without an HF spec. A `tt` checkpoint converts on the host, with no device — a full fine-tune's
becomes the HuggingFace directory an `hf` checkpoint of its step holds, and a LoRA run's becomes the PEFT adapter
directory a `peft` checkpoint of its step holds:

```bash
python -m ttml.jobs.export runs/full/ckpt-step-100 exported/model   # [--dtype float32|bfloat16|float16] [--hf-source-dir DIR] [--max-shard-size 5GB] [--plugin MODULE]
python -m ttml.jobs.export runs/lora/ckpt-step-100 exported/adapter # exports a LoRA tt checkpoint as a PEFT adapter
```

`ttml.jobs.export_training_checkpoint(checkpoint, out_dir)` (also under `ttml.jobs.export`) accepts either
`<checkpoint_dir>/ckpt-step-<N>` or its `state/` directory, reads the model and LoRA metadata from the state's header,
and builds the provider with no device (reading only `config.json` / tokenizer files for the built-in `hf` provider,
never downloading base `.safetensors`). For lower-level export outside `ttml.jobs`, use
`ttml.formats.hf.export_from_checkpoint` or `ttml.formats.peft.export_peft_from_checkpoint` directly.

`<checkpoint_dir>/ckpt-step-<N>/` holds:

| File | |
|---|---|
| `adapter_config.json`, `adapter_model.safetensors` | `peft`: the adapter. |
| `model.safetensors` (or shards + index), `config.json`, tokenizer files | `hf`: the model, with the config and tokenizer files of the checkpoint it started from. |
| `state/` | `tt`, or `peft`/`hf` with `resume_state`: the dcp state a run resumes from; its header holds the same `metrics`. |
| `trainer_state.json` | The step, its epoch, its train loss, its validation loss (null when the step wasn't validated), the trainer's `metrics`, the format, the base model, the tt-metal build. |
| `dataset_metadata.json` | `{"dataset_loader": "SST2" \| "Alpaca"}`: the prompt template the data was rendered with, which a server applies at inference. |

Each run owns its `checkpoint_dir`. A run that saves resume state (`format: tt`, or `peft`/`hf` with
`resume_state: true`) and whose newest committed checkpoint holds a complete `state/` resumes from it if the run that
saved it matches the config; otherwise—or when `checkpoint_dir` already holds complete checkpoints with no resumable
state—`setup` refuses the directory before a device opens unless `checkpoint.fresh: true` clears the prior checkpoints
first (a `model_source` inside `checkpoint_dir` is always refused pre-device). The state header records the resume
identity under canonical component keys (`schema_version: 1`, `strategy`, `model`, `lora`, `data`, `optimizer`,
`precision`, `run`), and `setup` names every field that differs:

- `model` (`source`, `provider`, `revision`, `options`, `model_type`, `max_sequence_length`) and `lora`;
- `precision` and the `optimizer`'s non-mutable fields (`type`, `amsgrad`, `kahan_summation`,
  `param_groups` modules, SGD momentum presence, `MuonWithAdamW`'s `adamw_modules` / nested sub-optimizer flags, and
  any custom registered-optimizer options);
- `data` (`provider`, `options`, `shuffle`, plus `examples_sha256` when passed in-memory via `TrainingJob(dataset=...)`)
  and `run` (`seed`, `batch_size`, `gradient_accumulation_steps`).

Everything else may change on resume (and changed settings are logged on load): the run's length, the validation and
checkpoint cadence, the LR schedule, mutable optimizer hyperparameters (such as `lr` or `weight_decay`), the loss,
clipping, the runner, the mesh. A state at or past the run's last step is reported: the run has nothing left to train
(set `checkpoint.fresh: true` to start over). `keep_last` and `keep_best` rotate the checkpoints after each save; the
newest is always kept, so a run can resume. A checkpoint ranks only by a metric measured at its own step (callbacks
that compute a metric less often than every step should also set `trainer.metrics[f"{name}_step"] = step` so stale
values don't rank intervening saves). `keep_best` by `val_loss` is refused before a device opens when no step the run
saves is one it validates, and a `best_metric` the trainer doesn't record (`train_loss`, `val_loss`, or one a callback
has set) is logged as a warning at the first save: without either, `keep_best` would keep only the newest and delete
the rest.

## Callbacks

`TrainingJob` takes trainer callbacks ([hooks](SFT_TRAINER.md#callbacks)). A `JobCallback` also gets the two
failures the trainer can't report:

```python
from ttml.jobs import JobCallback

class Report(JobCallback):
    def on_step_end(self, trainer, step, loss, lr):
        print(step, trainer.config.max_steps, trainer.epoch, loss)

    def on_setup_error(self, job, exception):  # setup failed; there may be no trainer
        ...

    def on_train_error(self, trainer, exception):  # train failed (a callback raising to cancel, say)
        ...
```

`TrainingJob` fires `on_setup_error` and `on_train_error` and re-raises; the trainer never fires them. A callback that
raises in any hook stops the run; `on_train_error` gets the exception, and `on_train_end` doesn't fire.

## HuggingFace and PEFT I/O

The pieces the `hf` provider and the checkpoints use work on their own:

- `ttml.models.check_hf(path, max_sequence_length=..., lora=LoraConfig(target_modules=[...]), model_type=None)` and
  `ttml.models.from_hf(spec, fsdp=None, fsdp_lazy_init=True)` (or `from_hf(path, max_sequence_length=..., fsdp=None, fsdp_lazy_init=True)`):
  builds a built-in model (`llama`, `qwen3`), its LoRA, and its `hf_spec`, loading every base weight through
  `ttml.formats.hf.load`; `fsdp` (the patterns to keep replicated) shards the model over the mesh's `"fsdp"` axis as it
  builds it (lazily when `fsdp_lazy_init=True`).
- `ttml.formats.hf.export(model, out_dir, hf_source_dir=base_hf_dir)`: any DP/FSDP/TP model as a HuggingFace directory
  (passing `hf_source_dir` copies `config.json` and tokenizer files alongside the weights).
- `ttml.formats.peft.export_peft(model, hf_spec, out_dir, base_model_name_or_path=...)` and
  `load_peft(model, hf_spec, adapter_dir, base_model_name_or_path=None)`: PEFT adapters.
- `ttml.formats.hf.export_from_checkpoint(ckpt_dir, (ModelClass, config), out_dir, hf_source_dir=base_hf_dir)`: a dcp
  checkpoint as HF, on the host with no device.
- `ttml.formats.peft.export_peft_from_checkpoint(ckpt_dir, hf_spec, out_dir, base_model_name_or_path, target_modules, lora_alpha)`:
  a LoRA run's dcp checkpoint as a PEFT adapter, on the host with no device.
