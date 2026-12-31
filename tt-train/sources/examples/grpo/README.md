# GRPO examples

GRPO training with `GRPOTrainer` on Tenstorrent devices. Where rollouts are
generated is a config choice, not a different script:

- `rollout_backend: "ttml_in_process_sync"` — training and
  rollout generation run in one ttml process on one device mesh.
- `rollout_backend: "ttt_remote_sync"` — the same script
  runs on two tt-run ranks; rank 1 generates with `tt-transformers`. See
  [Remote rollout (two ranks)](#remote-rollout-two-ranks).
- `rollout_backend: "ttt_remote_async"` — the same two-rank launch, but rank 1
  generates and scores continuously while rank 0 trains, and rank 0 drops batches
  older than `max_staleness` steps. See
  `tt-train/configs/training_configs/grpo_gsm8k_qwen3_p6b_remote_async.yaml`.

The trainer API and its rank-agnostic conventions are documented in
[`tt-train/docs/GRPO_TRAINER.md`](../../../docs/GRPO_TRAINER.md); this
directory holds the concrete scripts and per-run notes.

---

## Examples

Run the BoolQ commands below from the tt-metal repository root.

### Training

[`boolq/boolq_training_example.py`](boolq/boolq_training_example.py) — trains a
Llama or Qwen3 policy on `google/boolq` with a Yes/No correctness
reward and a `GRPOMonitor` callback that writes per-step CSV metrics.

Default (Llama-3.2-1B on a single device, config
[`grpo_boolq_llama_1b_1dev.yaml`](../../../configs/training_configs/grpo_boolq_llama_1b_1dev.yaml)):

```bash
python3 tt-train/sources/examples/grpo/boolq/boolq_training_example.py \
    --config tt-train/configs/training_configs/grpo_boolq_llama_1b_1dev.yaml
```

To use a wider DDP config, pass a different `--config` (e.g. 4-device
[`grpo_boolq_llama_1b_ddp_4dev.yaml`](../../../configs/training_configs/grpo_boolq_llama_1b_ddp_4dev.yaml)
or 32-device
[`grpo_boolq_llama_1b_ddp_32dev.yaml`](../../../configs/training_configs/grpo_boolq_llama_1b_ddp_32dev.yaml)):

```bash
python3 tt-train/sources/examples/grpo/boolq/boolq_training_example.py \
    --config tt-train/configs/training_configs/grpo_boolq_llama_1b_ddp_4dev.yaml
```

To train **Qwen3 32B sharded across all 32 Galaxy cards with FSDP**, pick the
Qwen3 config:

```bash
python3 tt-train/sources/examples/grpo/boolq/boolq_training_example.py \
    --config tt-train/configs/training_configs/grpo_boolq_qwen3_32b_fsdp.yaml
```

Notes:

- The model family comes from `model_type` in the config's model yaml
  (`"llama"` or `"qwen3"`), and the runner (gradient checkpointing or not)
  from its `runner_type`. `GRPOTrainer` builds that model, and since these
  configs set `rollout_backend: "ttml_in_process_sync"` in `grpo_config`, it generates rollouts
  with it through a `TTMLRolloutSampler`; the remote config instead generates
  on a second rank (see [Remote rollout](#remote-rollout-two-ranks));
  for Qwen3 FSDP see [FSDP](../../../docs/GRPO_TRAINER.md#fsdp) in the trainer doc.
- `model_source` in the training config selects the HuggingFace ID or local
  path (default: `meta-llama/Llama-3.2-1B-Instruct`). The single-device BoolQ
  configs use `unsloth/Llama-3.2-1B-Instruct`, a public copy of the gated Meta
  model, so they run without a Hugging Face token. Repos not published by the
  model's author are pinned to a commit in `PINNED_REVISIONS`
  (`ttml/trainers/grpo_trainer/grpo_ttml_model.py`).
- **WandB logging**: set `report_to: wandb` (and optionally `run_name`) in
  `grpo_config`; project / entity / mode come from the `WANDB_PROJECT` /
  `WANDB_ENTITY` / `WANDB_MODE` env vars.

### Accuracy Evaluation

[`boolq/boolq_accuracy_example.py`](boolq/boolq_accuracy_example.py) — evaluates
a model on the BoolQ validation set with greedy decoding
(`temperature=0`) through a `TTMLRolloutSampler` on the model built by
`setup_ttml_model`, and writes per-question results to CSV. Runs on 1
device (p150) with `PROMPTS_TO_VALIDATE=20` by default; see
[`boolq/boolq_accuracy_example.yaml`](boolq/boolq_accuracy_example.yaml) for the
device / transformer config.

```bash
python3 tt-train/sources/examples/grpo/boolq/boolq_accuracy_example.py
```

To evaluate a fine-tuned checkpoint, set `model_source` in
`boolq_accuracy_example.yaml` to a `GRPOTrainer` checkpoint directory (the one
containing `checkpoint.pkl`).

A companion plotting helper
([`boolq/boolq_plot_example.py`](boolq/boolq_plot_example.py)) turns the
per-step CSV from `GRPOMonitor` into a training curve.

### GSM8K (Qwen3-0.6B, remote rollouts)

[`gsm8k/gsm8k_training_example.py`](gsm8k/gsm8k_training_example.py) — trains
the think-tagged SFT checkpoint `ichovpanTT/qwen3-0.6b-base-think-sft` on
`openai/gsm8k` with
[`grpo_gsm8k_qwen3_p6b_remote_rollout.yaml`](../../../configs/training_configs/grpo_gsm8k_qwen3_p6b_remote_rollout.yaml):
rank 0 trains the ttml Qwen3 policy on one chip, rank 1 generates with
`tt-transformers` on another. Prompts use the plain "Question:/Answer:" layout
the SFT checkpoint was trained on, not a chat template. The reward is the sum of
five signals, each logged as a `{name}_mean` CSV column: correctness of the
number in `<answer>`, tag counts, loose and strict `<think>`/`<answer>` format,
and an integer answer.

```bash
./tt-train/sources/examples/grpo/run_remote_rollout.sh --example gsm8k
```

[`run_remote_rollout.sh`](run_remote_rollout.sh) uses the rank bindings in
[`configurations/split_1_1/`](configurations/split_1_1/) (one P150 per rank)
for this example. It takes the same overrides as for BoolQ.

[`gsm8k/eval_gsm8k.py`](gsm8k/eval_gsm8k.py) prints pass@k tables (correct
answer, tags present, tags exactly once, format regex) on the GSM8K test split
for one or more HuggingFace-format checkpoints, generating on tt-transformers
with `TTTRolloutSampler` at temperature 1.0 and top-k 32 (`--temperature 0` decodes greedily):

```bash
cd tt-train/sources/examples/grpo/gsm8k
python3 eval_gsm8k.py --models Qwen/Qwen3-0.6B-Base=base ichovpanTT/qwen3-0.6b-base-think-sft=sft \
    --n-samples 16 --temperature 1.0 --limit 200
```

`TT_METAL_RUNTIME_ROOT` must be set: the script puts its temporary tensor caches in
`$TT_METAL_RUNTIME_ROOT/generated/tt-train/`. To evaluate a GRPO checkpoint, convert it to
HuggingFace format first, then pass the output directory to `--models`:

```bash
python3 ../convert_ttml_ckpt_to_hf.py <run dir>/checkpoints/grpo_step_100 <out dir>
```

### calc-gsm8k with tool calling (Qwen3-1.7B, remote rollouts)

[`calc_gsm8k/calc_gsm8k_grpo.py`](calc_gsm8k/calc_gsm8k_grpo.py) trains with multi-turn rollouts that call a
calculator tool (see [Multi-turn tool calling](../../../docs/GRPO_TRAINER.md#multi-turn-tool-calling)). It starts
from a tool-calling SFT checkpoint of `Qwen/Qwen3-1.7B-Base` (40 steps on the same data) and trains on the
`MU-NLPC/Calc-gsm8k` train split, with a correctness reward (1.0), a tool-use reward (0.1: the rollout called
the calculator, no call failed, and no step was computed inline), and two penalties: -0.3 if the final turn has no
answer, and -0.05 for each tool call that repeats an earlier call. The model writes each step as
`<think>…</think>` + `<tool_call>{"name": "calculator", …}</tool_call>`, and the final answer as
`<answer>N</answer>`.

[`grpo_calc_gsm8k_qwen3_1p7b_remote_sync.yaml`](../../../configs/training_configs/grpo_calc_gsm8k_qwen3_1p7b_remote_sync.yaml):
8 prompts x 8 rollouts per optimizer step, 300 steps, lr 1e-6, 1,024 tokens for all turns and tool responses,
up to 16 turns. Rank 0 trains on 1 chip, rank 1 generates on 1 chip (`split_1_1`):

```bash
./tt-train/sources/examples/grpo/run_remote_rollout.sh --example calc_gsm8k
# asynchronous rollouts:
./tt-train/sources/examples/grpo/run_remote_rollout.sh --example calc_gsm8k \
    --config tt-train/configs/training_configs/grpo_calc_gsm8k_qwen3_1p7b_remote_async.yaml
```

[`calc_gsm8k/eval_calc_gsm8k.py`](calc_gsm8k/eval_calc_gsm8k.py) prints the pass@k tables on the Calc-gsm8k
test split and on all of `reasoning-machines/gsm-hard` (eval only), with 16 samples, T 1.0, the same tool loop,
on 4 chips. Convert the GRPO checkpoints first:

```bash
cd tt-train/sources/examples/grpo/calc_gsm8k
python3 ../convert_ttml_ckpt_to_hf.py <run dir>/checkpoints/grpo_step_300 <out dir>
python3 eval_calc_gsm8k.py --models Qwen/Qwen3-1.7B-Base=base ichovpanTT/qwen3-1.7b-calc-gsm8k-sft40=sft <out dir>=grpo300
```

#### Results

All runs start from the same 40-step SFT checkpoint. pass@1\* on all 1,319 questions of each dataset, 16 samples per
question, T 1.0, at most 1,024 tokens and 16 turns per sample. `eval_calc_gsm8k.py` counts a sample as correct only
if it has exactly one `<answer></answer>` pair and that number is the gold answer. The training reward reads the
`<answer>` of the final turn. The TT sampler uses top-k 32; the GPU reference (vLLM) uses no top-k.

![pass@1 per checkpoint](https://huggingface.co/ichovpanTT/qwen3-1.7b-calc-gsm8k-grpo300/resolve/main/assets/pass1_vs_step.png)

| Checkpoint | Calc-gsm8k test: TT, decoupled TIS | GPU reference | TT, PPO-IS seed 42 | TT, PPO-IS seed 43 | gsm-hard: TT, decoupled TIS\* | GPU reference | TT, PPO-IS seed 42\* | TT, PPO-IS seed 43\* |
|---|---|---|---|---|---|---|---|---|
| SFT | 39.6% | 39.6% | 39.4% | 39.4% | 22.5% | 22.8% | 22.6% | 22.6% |
| GRPO step 50 | 57.9% | 51.3% | 48.6% | 49.0% | 36.2% | 30.7% | 27.4% | 28.6% |
| GRPO step 100 | 71.6% | 65.4% | 51.9% | 58.2% | 44.8% | 41.9% | 28.9% | 35.8% |
| GRPO step 150 | 74.3% | 73.3% | 55.7% | 68.9% | 48.4% | 47.2% | 30.9% | 41.3% |
| GRPO step 200 | 75.5% | 74.6% | 62.0% | 70.4% | 47.9% | 48.2% | 35.5% | 42.0% |
| GRPO step 250 | 78.4% | 76.7% | 64.4% | 69.8% | 48.9% | 49.5% | 36.3% | 41.0% |
| GRPO step 300 | **78.6%** | 76.7% | 68.5% | 69.0% | **48.6%** | 49.4% | 40.3% | 39.7% |

\* Eval flaws. These numbers come from the earlier eval, which has two flaws:
1. When a sample has no `<answer>`, the eval uses the last number in the text (tool calls and tool responses
   included). This gives credit to a sample that does not give its answer in the correct place, and it helps the base
   model most. These numbers use the earlier rule; they are not recomputed with the strict rule.
2. gsm-hard, TT columns: the eval compared the answer and the gold as text, so 26 of the 1,319 golds with small
   values (for example 0.000002, written as 2e-06) could never match. These numbers are not recomputed with the
   fixed compare.

- TT, decoupled TIS: the async config with `importance_sampling: "decoupled-tis"`, seed 100, on 2 Blackhole p150b
  chips (1 trainer + 1 rollout). The step-300 checkpoint is
  [ichovpanTT/qwen3-1.7b-calc-gsm8k-grpo300](https://huggingface.co/ichovpanTT/qwen3-1.7b-calc-gsm8k-grpo300).
- TT, PPO-IS seeds 42 and 43: `importance_sampling: "ppo-is"`, before the no-answer and repeated-call penalties.
- GPU reference: TRL, LoRA r 32 / alpha 64, lr 2e-5, Dr. GRPO loss, epsilon 0.2, colocated vLLM. Qwen3-1.7B-Base with
  the tool prompt and no training scores 28.3% / 12.1%\*.

PPO-IS against decoupled TIS ([Importance sampling](../../../docs/GRPO_TRAINER.md#importance-sampling)): 20 runs on
one Blackhole Galaxy, 2 chips per run, {async, sync} rollouts × {PPO-IS, decoupled TIS} × seeds 1–5. Thin line: each
step; thick line: 10-step mean; "end": mean of the last 10 steps.

![total reward per step, 20 runs](https://huggingface.co/ichovpanTT/qwen3-1.7b-calc-gsm8k-grpo300/resolve/main/assets/galaxy_reward_curves_20runs.png)

| | PPO-IS | decoupled TIS |
|---|---|---|
| Runs that collapsed (reward stuck at about −0.3: no answer) | **4 of 10** (async s2, sync s3, s4, s5) | **0 of 10** |
| End reward, mean | 0.81 (6 runs that did not collapse) | **0.94** (10 runs) |

The training-inference mismatch of the same runs: for each step, the mean and the max over the completion tokens of
|trainer log-prob − rollout log-prob|. With decoupled TIS the mean falls from about 0.05 to 0.02–0.03 in every run.

![logprob mismatch mean per step, 20 runs](https://huggingface.co/ichovpanTT/qwen3-1.7b-calc-gsm8k-grpo300/resolve/main/assets/galaxy_logprob_mismatch_mean_20runs.png)

![logprob mismatch max per step, 20 runs](https://huggingface.co/ichovpanTT/qwen3-1.7b-calc-gsm8k-grpo300/resolve/main/assets/galaxy_logprob_mismatch_max_20runs.png)

Settings of the 20 runs: the calc-gsm8k configs with epsilon 0.4 (the committed configs have 0.2), `tis_cap: 2.0`,
`training_config.seed` = `remote_rollout_config.seed` = 1..5; async: `weight_sync_every: 1`, `max_staleness: 1`,
`rollout_queue_capacity: 2`.

---

## Device Config

`GRPOTrainer` opens its device mesh from the `device_config:` block of
the training YAML,
wrapped in a `DeviceConfig` object (defined in
[`ttml/common/config.py`](../../ttml/ttml/common/config.py)):

```yaml
device_config:
  enable_ddp: true
  mesh_shape: [1, 2]       # [rows, cols] of the device mesh
```

| Field         | Type              | Default   | Description                                                                                                                                                              |
| ------------- | ----------------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `enable_ddp`  | `bool`            | `false`   | Enable distributed data-parallel training across the trainer's mesh.                                                                                                     |
| `enable_fsdp` | `bool`            | `false`   | Enable fully-sharded data parallel. Supported for Qwen3; shards params / grads / optimizer state across the `"fsdp"` mesh axis.                                     |
| `fsdp_replicate_params` | `list[str]` | `[]` | Regex patterns of parameters FSDP keeps replicated instead of sharding. Meant for params too small to shard into whole tiles; see [Keeping parameters replicated](../../../docs/FSDP.md#keeping-parameters-replicated). |
| `mesh_shape`  | `list[int]`       | `[1, 1]`  | Shape of the device mesh `[rows, cols]`. Total devices = `rows * cols`.                                                                                                  |
| `device_ids`  | `list[int]`       | `null`    | Specific device IDs to use (default: auto-select).                                                                                                                       |

Device setup (`enable_fabric`, `open_device`,
`initialize_parallelism_context`) is performed by `setup_ttml_model`,
which the `GRPOTrainer` constructor calls. FSDP-specific behavior is documented in the
[FSDP subsection](../../../docs/GRPO_TRAINER.md#fsdp) of the trainer
doc.

---

## Remote rollout (two ranks)

Generation is the slow part of GRPO and benefits from running inside a
captured ttnn trace. With
[`grpo_boolq_llama_1b_remote_rollout.yaml`](../../../configs/training_configs/grpo_boolq_llama_1b_remote_rollout.yaml)
the BoolQ training script runs on two tt-run ranks: rank 0 trains the ttml
policy, rank 1 generates with `tt-transformers` (`TTTRolloutSampler`).

```bash
./tt-train/sources/examples/grpo/run_remote_rollout.sh --example boolq
```

[`run_remote_rollout.sh`](run_remote_rollout.sh) launches
`boolq/boolq_training_example.py --config <remote yaml>` on both ranks with
the rank bindings in
[`configurations/split_2_2/`](configurations/split_2_2/)
(2 TTML chips + 2 TTT chips on one host). `--split`, `--config`, `--script`,
`--hostfile` and `--rank-bindings` override the defaults. `HF_TOKEN` must be
set: both ranks load `meta-llama/Llama-3.2-1B-Instruct`.

Both ranks construct the same `GRPOTrainer`, which picks each rank's role:

- **Rank 0** builds the ttml policy, calls `dataset_func`, and for each batch
  sends the prompts to rank 1, receives the completions, tt-transformers'
  per-token log-probs and rank 1's weight version, and computes the rewards.
  At a generation-batch boundary once `weight_sync_every` optimizer steps have
  passed since the last push, it pushes the policy weights.
- **Rank 1** opens the rollout mesh, builds a `TTTRolloutSampler` and an
  `MPIRolloutServer`, never loads the dataset, and serves requests until
  rank 0 is done.

Rank 1 boots with dummy weights at weight version -1 and refuses to generate
until rank 0 pushes its weights as version 0, before the first batch.

### Remote config fields

| Field | Description |
| ----- | ----------- |
| `training_config.model_source` | HuggingFace Hub id. Rank 0 loads its weights from it and rank 1 reads its config and tokenizer (or the config that tt-transformers bundles for the model name); a local path is rejected in `ttt_remote_sync`. |
| `grpo_config.rollout_backend` | `"ttt_remote_sync"`. |
| `grpo_config.weight_sync_every` | Push the policy weights to rank 1 at a generation-batch boundary once *N* optimizer steps have passed since the last push (default 1). |
| `remote_rollout_config.mesh_shape` | Rank 1's parent mesh `[rows, cols]`, split into `rows * cols` `[1, 1]` submeshes that generate data-parallel. |
| `remote_rollout_config.max_batch_size` | Per-submesh decode capacity. One tt-transformers call serves `max_batch_size * num_submeshes` completions; larger batches are split into several calls. |
| `remote_rollout_config.max_seq_len` | Max prompt + completion length. A prompt longer than `max_seq_len - max_completion_length` raises `ValueError`; prompts are never truncated. With `multi_turn`, it must hold the longest prompt + 2 × `max_completion_length`. |
| `grpo_config.top_k` / `top_p` | On-device sampling settings for remote backends (defaults 32 / 1.0; `remote_rollout_config.top_k` / `top_p` is deprecated). |
| `remote_rollout_config.seed` | Seed of the on-device sampling (default `training_config.seed`; `null` for a random seed). With the same seeds, a `ttt_remote_sync` run repeats; a `ttt_remote_async` run does not, because the weight version of each batch depends on timing. |

---

## Zero-MPI HTTP remote rollout (`http_remote_sync`, experimental)

> **Experimental:** `http_remote_sync` targets an external HTTP rollout worker
> and weight-transfer service (not bundled in this repository). Until a public
> reference server is available, the wire contract below specifies every
> endpoint and payload field needed to run or implement a compatible server.

To drive an external HTTP rollout worker without MPI / `tt-run`, set
`grpo_config.rollout_backend: "http_remote_sync"` and add a top-level
`http_rollout_config:` section with rollout server settings at the top level
and weight-sync transport settings nested under `weight_sync:`. See
[`grpo_boolq_llama_1b_http_rollout.yaml`](../../../configs/training_configs/grpo_boolq_llama_1b_http_rollout.yaml):

```bash
python3 tt-train/sources/examples/grpo/boolq/boolq_training_example.py \
    --config tt-train/configs/training_configs/grpo_boolq_llama_1b_http_rollout.yaml
```

### HTTP rollout config fields

| Field | Description |
| ----- | ----------- |
| `http_rollout_config.worker_url` | Rollout generation endpoint (e.g. `http://127.0.0.1:30000` or `http://127.0.0.1:30000/v1`). `/v1/chat/completions` is rejected because the codec sends token-ID prompts. |
| `http_rollout_config.control_url` | Optional control plane URL for `/pause_generation`, `/commit_weights`, `/resume_generation` (defaults to the service root of `worker_url`). |
| `http_rollout_config.protocol` | `"auto"` (default: `"openai"` if `worker_url` ends with `/v1` or `/v1/completions`, else `"sglang"`), `"sglang"`, or `"openai"`. |
| `http_rollout_config.model_name` | Optional model ID sent on OpenAI `/v1/completions` requests (required when resuming from a local checkpoint directory against a multi-model OpenAI server). |
| `http_rollout_config.ready_timeout_s` | Startup readiness timeout in seconds (default `180.0`). |
| `http_rollout_config.weight_sync.type` | Weight-sync backend type; currently `"disaggregated"`. |
| `http_rollout_config.weight_sync.transfer_url` | Disaggregated weight-transfer service URL exposing `GET /health`, `POST /migrate`, and `GET /migrations/{id}`. |
| `http_rollout_config.weight_sync.weight_table_path` | Path where the trainer atomically exports its `KvChunkAddressTable` protobuf (`train_weights.pb`). |
| `http_rollout_config.weight_sync.manifest_path` | Optional path to atomically export the sorted weight manifest JSON. |
| `http_rollout_config.weight_sync.sender_id` / `receiver_id` | Peer host names in the weight-transfer service (default `sender_id: "trainer-0"`). |
| `http_rollout_config.weight_sync.mesh_id` | Optional integer mesh ID override for the exported weight table (default `null`, using hardware `MeshCoordinate` IDs). |
| `http_rollout_config.weight_sync.max_chunk_bytes` | Largest chunk tier size in bytes (positive multiple of 2048; default `262144`). |

### HTTP wire contract

1. **Readiness & startup validation**
   - `GET {transfer_url}/health` -> HTTP 200 JSON. If `weight_table_sha256` (or `train_weight_table_sha256`) is present, it must match the SHA-256 of the freshly exported `weight_table_path`.
   - `GET {service_root(worker_url)}/health` (and `{service_root(control_url)}/health` when distinct) -> HTTP 200.
   - `GET {service_root(control_url or worker_url)}/get_server_info` (optional; 404/405/501 falls back to OpenAI `GET {service_root(worker_url)}/v1/models`) -> HTTP 200 JSON. If table metadata (`num_chunks`, `total_bytes`, `weight_table_layout_digest` / `layout_digest`) is reported, the trainer validates exact chunk/byte counts and the canonical SHA-256 layout digest before any transfer. If `max_seq_len` is reported, it must be `>= max(max_sequence_length, max_completion_length)`. Model identity (`model_path` / `model` or `/v1/models`) must match `model_name` / `model_source`.
2. **Generation**
   - `protocol="sglang"`: `POST {worker_url}/generate` with `{"input_ids": [int, ...], "sampling_params": {"max_new_tokens", "temperature", "top_k", "top_p", "n": 1}, "return_logprob": true, "stream": false}`. Response must return `output_ids: [int, ...]`, `meta_info.output_token_logprobs` (same length; entries `[logprob, token_id?]` or scalar `logprob`; `null` logprobs are masked to `loss_mask=0.0`), and integer `meta_info.weight_version` (or top-level `weight_version`).
   - `protocol="openai"`: `POST {worker_url}/v1/completions` with integer token-ID `prompt: [int, ...]`, `logprobs: 1`, `return_tokens_as_token_ids: true`, and `nvext` requesting token IDs and `weight_version`. Requires a server implementing RL vendor extensions returning integer token IDs (`choices[0].token_ids`, `logprobs.token_ids`, or `logprobs.tokens` as `"token_id:<id>"`) and integer `weight_version` (in `nvext.engine_data.rl.weight_version`, `nvext.weight_version`, `choices[0].weight_version`, `meta_info.weight_version`, `usage.weight_version`, or top-level `weight_version`).
   - `weight_version` semantics: the trainer tracks a monotonic wire offset when attaching to a warm worker (`wire_version = logical_version + offset`). Under `http_remote_sync`, every completion in a batch must report the same version equal to the last pushed version.
3. **Disaggregated weight sync (`weight_sync.type: "disaggregated"`)**
   - `POST {control_url}/pause_generation` (`{}`) -> `{"landing_slot": <int>, "weight_version": <optional int>}`.
   - `POST {transfer_url}/migrate` (`{"v": 1, "command_session_id", "command_id", "migration_id", "src_slot": 0, "dst_slot": landing_slot, "layer_begin": 0, "layer_end": 1, "src_position_begin": 0, "src_position_end": 1, "dst_position_begin": 0, "dst_position_end": 1, "report_timings": true, "receiver": <optional>}`) -> HTTP 200 `{"status": "SUCCESSFUL", "settled": true, "migration_id": <id>}`. On transport/timeout error or `settled: false`, the sender fences its staging DRAM pads until `GET {transfer_url}/migrations/{id}` confirms settlement.
   - `POST {control_url}/commit_weights` (`{"slot": landing_slot, "weight_version": wire_version}`) -> HTTP 200 without `"status": "error"` or `"ok": false`.
   - `POST {service_root(worker_url)}/flush_cache` (`{}`) -> HTTP 200 without `"status": "error"` or `"ok": false`.
   - `POST {control_url}/resume_generation` (`{}`) -> HTTP 200.
   - Failure semantics: if any step fails **before** `/commit_weights` is sent, the client issues a best-effort `/resume_generation` before raising so the worker is not stuck paused. Once `/commit_weights` is attempted, any commit or `/flush_cache` failure intentionally leaves the worker **paused** (no `/resume_generation`) to avoid serving new or partially committed weights against a stale KV cache.

### Adapting the rank bindings to other hardware

The BoolQ default, `configurations/split_2_2`, targets a Blackhole loudbox or
quietbox with P100 / P150 cards: 4 single-chip PCIe devices, 2 pinned to
each rank. Two files encode the host-specific assumptions:

- `rank_bindings.yaml` pins PCIe devices per rank with `TT_VISIBLE_DEVICES`.
  It indexes PCIe devices, not chips: on P300 one device exposes two
  chips, so a `[1, 2]` mesh per rank needs one device per rank
  (`TT_VISIBLE_DEVICES: "0"` and `"1"`).
- `mgd.textproto` sets the arch (`BLACKHOLE`) and the mesh shape.

For a `[1, 4]` mesh per rank (8 chips), set `device_config.mesh_shape` and
`remote_rollout_config.mesh_shape` to `[1, 4]`, expand
`device_config.device_ids`, and add a `configurations/split_4_4/` directory
(`hosts.txt`, `mgd.textproto` with `device_topology { dims: [ 1, 4 ] }`,
`rank_bindings.yaml` with 4 chips per rank). The weight-transfer test's
[`configurations/4-4/`](../../../tests/python/remote_rollout/weight_transfer/configurations/4-4/)
is a working `[1, 4]` template. Pass `--split split_4_4` (or `--rank-bindings` /
`--hostfile`) to `run_remote_rollout.sh`.

### Limitations

A failure on either rank ends the tt-run job and logs its traceback. Cross-rank
calls are blocking MPI sends and receives without deadlines, so a stuck peer
still hangs the other rank.

---

## See also

- [`tt-train/docs/GRPO_TRAINER.md`](../../../docs/GRPO_TRAINER.md)
  — model- and rank-agnostic `GRPOTrainer` API, including
  [Rollout modes](../../../docs/GRPO_TRAINER.md#rollout-modes).
- [`tt-train/docs/LLAMA_WEIGHT_TRANSFER.md`](../../../docs/LLAMA_WEIGHT_TRANSFER.md)
  — wire format used to ship policy weights from the TTML rank to the TTT rank.
