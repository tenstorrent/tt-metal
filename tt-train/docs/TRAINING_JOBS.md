# Training jobs

`ttml.jobs` turns one config into one training run on the existing trainers: it builds the device mesh, the model
from a HuggingFace checkpoint (with LoRA), the tokenized data, the optimizer and the trainer, then runs it and writes
checkpoints a server can serve. It holds no training loop: supervised fine-tuning runs `ttml.trainers.SFTTrainer`
([SFT Trainer](SFT_TRAINER.md)).

```bash
python -m ttml.jobs tt-train/configs/jobs/llama_3_2_1b_sst2_lora.yaml --max-steps 30 --output-dir runs/sst2
```

```python
from ttml.jobs import SFTJobConfig, TrainingJob

job = TrainingJob(callbacks=[...])
try:
    job.setup(SFTJobConfig.model_validate(config))  # a dict, a request, a YAML file's content
    job.train()
finally:
    job.cleanup()
```

---

## Config

A job's config is one class per strategy (`SFTJobConfig`) made of blocks every strategy shares. They are pydantic
models: every field is checked before anything runs, and unknown fields are refused.

```yaml
strategy: sft
model:
  name: meta-llama/Llama-3.2-1B     # a HuggingFace directory or hub id
  max_sequence_length: 64           # every batch is padded to it; a multiple of 32
  lora: {r: 4, alpha: 8, dropout: 0.0, target_modules: [q_proj, k_proj, v_proj, o_proj]}  # omit for full fine-tuning
device:
  mesh_shape: [1, 1]                # train.py's device_config keys: enable_ddp, enable_tp, device_ids
data:
  provider: sst2                    # sst2 | alpaca | custom, or a registered provider
  batch_size: 8                     # global: data parallel splits it
  options: {max_validation_examples: 64}
optimizer: {type: AdamW, lr: 1.0e-4, weight_decay: 0.01}   # ttml.optimizers.create_optimizer's dict
run:
  max_steps: 30                     # or epochs
  eval_interval: 10                 # also before the first step and after the last (eval_on_start / eval_on_end)
  gradient_accumulation_steps: 1
  warmup_steps: 0
  lr_schedule: constant             # or linear (decays to 0 at the last step)
  seed: 0
checkpoint:
  output_dir: runs/sst2
  format: peft                      # peft (LoRA runs), hf (full fine-tunes) or tt (the dcp state alone)
  every: 10                         # and the last step (save_last)
  resume_state: false               # also save the dcp state a run resumes from (a tt checkpoint is that state)
  keep_last: null                   # keep the newest N
  keep_best: null                   # and the N best by best_metric, measured at their own step
  best_metric: val_loss             # or a metric a callback sets in trainer.metrics
  best_mode: min                    # max when higher is better
```

Models: Llama and Qwen3 (`config.json`'s `model_type`). LoRA targets are HF projection names. A fused ttml layer
(Llama's `qkv_linear`, `w_gate_up`; Qwen3's `kv_proj`) gets an adapter per projection, as PEFT has them, on one
device and under tensor parallel, so any of its projections can be targeted alone. DeepSeek has no HuggingFace loader
yet: train it from a dcp checkpoint.

## Data

A provider turns `data` into tokenized examples: `input_ids` and `labels`, the next-token target of each position,
`-100` on the prompt. The prompt and the response are tokenized apart, only the response and its EOS take the loss,
and examples longer than `max_sequence_length` are dropped.

| Provider | Data | Options |
|---|---|---|
| `sst2` | GLUE SST-2, answered as `{"label": "positive"}` | `max_train_examples`, `max_validation_examples` |
| `alpaca` | tatsu-lab/alpaca; validation carved out of its one split | `validation_ratio` (0.02) |
| `custom` | local JSON / JSONL / CSV / Parquet, rendered with the alpaca template | `train_path`, `validation_path`, `file_type`, `template`, `column_mapping` |

`ttml.jobs.register_provider(name, factory)` adds one; `TrainingJob(dataset=...)` takes a provider object directly.

## The run

- `setup` runs every check that needs no device first (`ttml.models.check_hf`: the model type, the config, every
  tensor with its shape and a float dtype, the LoRA targets, and how tensor parallel splits the model over the
  configured mesh; then the data), so a bad request fails before a device opens.
- `train` runs the trainer. It validates before the first step, every `eval_interval` steps and after the last, and
  saves every `every` steps and the last step: `run.eval_on_start`, `run.eval_on_end` and `checkpoint.save_last` set
  `SFTConfig`'s `eval_on_start`, `eval_on_end` and `save_on_end`.
- `cleanup` frees the run and closes the device. It is safe to call twice and after any failure. One job object runs
  one config after another, as a service does.

## Checkpoints

`checkpoint.format` names what each checkpoint is, and must suit the run:

| `format` | The checkpoint | Runs |
|---|---|---|
| `peft` | The LoRA adapter, which `PeftModel.from_pretrained` loads onto `base_model_name_or_path`. | LoRA only |
| `hf` | The model, as `save_pretrained` writes it. A LoRA run's adapters are not merged into a model, so a LoRA run cannot use it. | Full fine-tunes only |
| `tt` | The dcp state alone: the weights the run trains (a LoRA run's adapters, or every weight), the optimizer state, the data position and the generators. The cheapest save: every device writes its own shards, nothing is gathered. | Any |

A format that does not suit the run is refused when the config is checked, before anything is downloaded or opened.
A `tt` checkpoint converts on the host, with no device. A full fine-tune's becomes a HuggingFace directory with
`ttml.models.llama.export_hf_checkpoint(<ckpt>/state, config, out_dir)`; a LoRA run's becomes a PEFT adapter with
`ttml.models.peft.export_peft_from_checkpoint(<ckpt>/state, layout, out_dir, base_model, target_modules, lora_alpha)`,
given the run's `model.lora.target_modules` and `alpha` and the base model's layout
(`ttml.models.check_hf(model_dir, max_sequence_length=...).layout`).

`<output_dir>/ckpt-step-<N>/` holds:

| File | |
|---|---|
| `adapter_config.json`, `adapter_model.safetensors` | `peft`: the adapter. |
| `model.safetensors` (or shards + index), `config.json`, tokenizer files | `hf`: the model, with the config and tokenizer files of `model.name`. |
| `state/` | `tt`, or `peft`/`hf` with `resume_state`: the dcp state a run resumes from; its header holds the same `metrics`. |
| `trainer_state.json` | The step, epoch, train loss, the step's validation loss (null when the step wasn't validated), the trainer's `metrics`, the format, the tt-metal build. |
| `dataset_metadata.json` | `{"dataset_loader": "SST2" \| "Alpaca"}`: the prompt template the data was rendered with, which a server applies at inference. |

A run whose `output_dir` holds a checkpoint with `state/` resumes from the newest one. `keep_last` and `keep_best`
rotate the checkpoints after each save; the newest is always kept, so a run can resume.

## Callbacks

Job callbacks are trainer callbacks ([hooks](SFT_TRAINER.md#callbacks)) that also get the job:

```python
from ttml.jobs import JobCallback

class Report(JobCallback):
    def on_step_end(self, trainer, step, loss, lr):
        print(step, self.job.total_steps, self.job.epoch, loss)

    def on_setup_error(self, job, exception):  # setup failed; there is no trainer
        ...

    def on_train_error(self, trainer, exception):  # train failed (a callback raising to cancel, say)
        ...
```

`on_setup_error` and `on_train_error` belong to the job: it fires them, and the trainer never does. A callback that
raises in any hook stops the run; `on_train_error` gets the exception, and `on_train_end` doesn't fire.

## HuggingFace and PEFT I/O

The pieces a job uses work on their own:

- `ttml.models.from_hf(path, max_sequence_length=..., lora=ttml.models.HfLora(...))`: a model, its LoRA, and its HF
  layout. Every base weight comes from the checkpoint: a load that would leave one at its initial value is refused.
- `ttml.models.hf.export_hf(model, layout, out_dir)`: any DP/FSDP/TP model as a HuggingFace directory.
- `ttml.models.peft.export_peft(model, layout, out_dir, base_model_name_or_path=...)` and `load_peft(...)`: PEFT
  adapters.
- `export_hf_checkpoint(ckpt_dir, config, out_dir)` (per model): a dcp checkpoint as HF, on the host with no device.
- `ttml.models.peft.export_peft_from_checkpoint(ckpt_dir, layout, out_dir, ...)`: a LoRA run's dcp checkpoint as a
  PEFT adapter, on the host with no device.
