# NemoChonk Nano on QB2

This port serves the text model from
`mistralai/NemoChonk-Nano-95B-A7B-Preview` through the vLLM OpenAI-compatible
API. It uses one 1×4 Blackhole mesh on a QB2 host, tensor parallelism across
all four chips and one vLLM worker. Image and audio inputs are outside the
supported interface. See [REPORT.md](REPORT.md) for measured performance,
accuracy, validation and remaining limitations.

## Requirements

- Use the patched `agentic-models` stack recorded in [run_spec.json](run_spec.json)
  with its built tt-metal checkout, Python 3.12 environment and adjacent
  editable vllm-tt-plugin checkout. The plugin includes commits `40de5ec` and
  `d398268` for full-vocabulary sampling and asynchronous decode with min_p.
  Plugin commit `ed420ec` preserves host penalty and bad-word history on resumed prefill.
  Plugin commit `e57671b` supports min_p for full-vocabulary device prefill.
  Commits `9042cc6` and `6b5d58c` add compatible mixed-batch device
  draws and explicit output score IDs respectively. The tested plugin
  revision is `6b5d58cb06a4207866c5af700f62704afd10b6eb`. The original
  stack alone predates these changes.
  The stack uses vLLM 0.32.0, mistral-common 1.13.1, Transformers 5.16.1
  and CPU PyTorch 2.11.0.
- Use the original checkpoint at revision
  `734979ee6f2e51b194a223139ce58b00f7a6dde2`. The local snapshot needs
  `params.json`, `tekken.json`, `consolidated.safetensors.index.json` and
  all four weight shards. The launcher uses offline mode. Set `HF_HOME`
  to the local Hugging Face cache, or use `--path` for the snapshot directory.
- Allow about 90 GiB of additional local storage for packed weights, plus
  space for kernel caches and logs. Use a separate packed cache per checkpoint.
  Without `--cache` the model writes to `$HF_HOME/tt-nemochonk/<revision>`.

Start in the tt-metal repository root with the prepared stack.

```bash
source python_env/bin/activate
export TT_METAL_HOME="$PWD"
export HF_HOME="${HF_HOME:-$PWD/../hf}"
MODEL_DIR="$PWD/models/autoports/nemochonk"
CACHE="$MODEL_DIR/.work/cache"
```

## CPU checks

The optional preflight checks the pinned configuration, tokenizer, weight
index, four safetensors headers and file sizes. Add `--full` to hash all
63 GB of shard contents. Pass the same `--path` as the launcher or set
`NEMO_MODEL_PATH` for a local snapshot outside the default cache. It
also checks the installed plugin's capability calls and runs its seeded
sampling decision on the CPU, including scheduled row order and min_p.

The dry run checks the configuration and tokenizer paths and prints the
generated arguments. Its temporary tokenizer directory disappears at exit.
Use the launcher itself for a live server. The stack check resolves the
tokenizer, TT model registration and scheduler options. Both plugin checks
disable automatic discovery and prevent device imports.

```bash
python -B -m models.autoports.nemochonk.serving.preflight
python -B -m models.autoports.nemochonk.serving.launch --dry-run --cache "$CACHE"
python -B -m models.autoports.nemochonk.serving.check_stack
OMP_NUM_THREADS=1 python -B -m unittest \
  models.autoports.nemochonk.tt.{test_cache_size,test_generator,prefix.test_cache,prefix.test_generated} \
  models.autoports.nemochonk.serving.{test_dispatch,test_adapter,test_sweep,test_grading,test_review,test_spec_sweep,test_proxy,test_preflight,sampler.test_penalties}
```

## Launch and send a request

Reserve the entire QB2 mesh before starting a device job. Confirm that the
devices are idle and use the host's job supervisor with a timeout and hang
watchdog. Only one process group may own the boards at a time. Importing
ttnn and running the scheduler stand-in also require the boards.

For an automated HTTP smoke check, run this from the checkout root. The
runner uses committed sources, checks board availability and writes the
job log and outputs under `.work/`.

```bash
python "$MODEL_DIR/job.py" --timeout 2400 --stall 600 \
  serving.evaluate probe --cache "$CACHE" --users 4 --context 4096 --chunk 2048
```

For interactive requests, run the launcher as a separate supervised job
after the smoke check has exited. It binds to loopback and keeps the original
Tekken vocabulary alongside a temporary view of [the text scheduler
configuration](serving/text/config.json).

```bash
python -m models.autoports.nemochonk.serving.launch \
  --cache "$CACHE" --users 16 --context 32768 --port 8187
```

Once the server is ready, use a second shell on the same host.

```bash
curl --fail --silent --show-error http://127.0.0.1:8187/health
curl --fail --silent --show-error http://127.0.0.1:8187/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistralai/NemoChonk-Nano-95B-A7B-Preview",
       "messages":[{"role":"user","content":"What is five plus three?"}],
       "reasoning_effort":"low","temperature":0,"max_tokens":512}'
```

The launcher also supports `/v1/completions`, streaming and automatic tool
selection. Reasoning uses the native top-level `reasoning_effort` field with
`low` as the default, plus `high` and `max`. Use `max` for the evaluation
recipe. Reasoning consumes output tokens and can precede visible content.
The default sampling values are temperature 1, top_p 1 and min_p 0.005.
Eligible greedy and full-vocabulary requests use device sampling for
the first token and decode. Use `--no-device-prefill` for host first-token
sampling. The stand-in, device penalty mode and page-logit audit
automatically use host first-token sampling. Penalties,
logprobs and structured requests can require host sampling. The experimental
`--device-penalties` option enables resident repetition, frequency and
presence penalties.

By default, an eligible seeded request keeps its device draw when a
companion needs host sampling or the request asks for raw logprobs.
This covers stochastic full-vocabulary rows with neutral penalties.
Grammar constraints, custom logits processors, token restrictions and
some batch policies require the host sampler for everyone. Device draws
in mixed batches require device prefill and automatic seeding, and are
disabled with generated-prefix snapshots. Use
`--no-device-seeded-companions` to disable this feature, or
`--seeded-sampling-policy host` to keep seeded requests on the CPU
across both prefill and decode.

## Memory and request state

The model stores the routed experts and vocabulary projection in
BFP8_B. The output head accumulates in FP32. Paged KV and the recurrent
state use independent storage. Request slots share physical KV pages
only when the server can reuse a prefix with the matching recurrent state.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--users` | 16 | Concurrent slots, from 1 to 16 |
| `--context` | 32,768 | Per-request prompt plus generation limit, up to 1,048,576 |
| `--kv-tokens` | automatic | Shared KV pool before rounding and output guards |
| `--chunk` | automatic | Scheduler budget per iteration, normally 4,096 or 2,048 |
| `--prefill-4096` | automatic | Force the 4,096-row trace, or disable with `--no-prefill-4096` |
| `--prefill-256` | off | Add a bucket for 129–256 rows and reserve an extra 16 MB |
| `--prefill-1024` | off | Add an intermediate bucket for 513–1,024 rows and reserve an extra 16 MB |
| `--trace-bytes` | automatic | Per-chip trace reserve, 64–192 MB before any intermediate bucket |
| `--pack-prefill` | automatic | Select 4, 8 (experimental) or 16 lanes, or 0 for serial prefill |
| `--coalesce-ms` | automatic | Allow up to 8 ms for concurrent short requests at idle with 16 packed lanes and a chunk of at least 2,048 tokens. Set 0 to disable. |
| `--ring-kib` | 149 | Kernel configuration ring size |
| `--prefix-slots` | 0 | Optional recurrent-state snapshots, up to 32 |

The standard 16-user server uses a 4,096-row prompt trace and
16-lane packing. Automatic 4,096-row traces require a BF16 KV pool,
context of 4,096–131,072 tokens, the full model, prefix caching and
device penalties off, and sufficient trace space. A smaller explicit
`--chunk` selects the usual 2,048-row maximum trace instead.
The scheduler budget defaults to the largest physical trace size.
Set `--chunk 2048 --no-prefill-4096 --pack-prefill 4` for a controlled
comparison with four lanes and 2,048-row prompts.

The server shares feed-forward work for complete cold prompts of
5–128 tokens each. With 16 users, BF16 KV, device penalties off and
a scheduler budget of at least 1,792, groups of 14–16 can run together.
Smaller groups use a four-lane trace for three or four requests when
available. Each request has distinct state, page table and attention
history. Long prompts, partial prompts and prefix-enabled sessions
take the serial path. At an idle server, the scheduler can wait briefly
when it sees more than one outstanding short request. A lone request
starts immediately. Set `--coalesce-ms 0` to disable the wait.

The optional `--pack-gdp` shares GDP projection work across the selected
packing width while keeping recurrent histories separate. The four-lane
fallback of a wider trace retains the serial GDP schedule. The separate
`--pack-mixed` switch gathers eligible rows around longer inputs. Together
with `--pack-gdp --pack-prefill 16` it lowers the occupancy threshold to
nine short prompts. Leave these experimental switches off for the
standard service profile.

| Maximum physical rows | Serial | Four lanes | Eight lanes | Sixteen lanes |
| --- | ---: | ---: | ---: | ---: |
| 2,048 | 64 MB | 96 MB | 128 MB | 160 MB |
| 4,096 | 96 MB | 128 MB | 160 MB | 192 MB |

Trace sizes use decimal MB. An explicit `--trace-bytes` limits automatic
selection. The server first reserves room for the physical traces and
four lanes where applicable, then enables 16 lanes if space permits.

Automatic KV sizing uses `max(context, min(users * context, 524288))`.
The plugin rounds up to 32-token pages and reserves an additional page per
user. The pool must fit at least one full request. Large contexts can
exhaust the shared pool before all slots reach their individual limit.
Above 589,824 physical tokens the attention cache uses BFP8_B KV with a
BF16 indexer. The configured context limit alone does not guarantee enough
free memory for a particular launch.

Experimental `--dual` stores routed experts as paired BFP4_B and BFP2_B
tiles. Adding `--bf16-million` keeps BF16 KV for a one-user million-token
pool. For example, use `--users 1 --context 1048576 --kv-tokens 1048576
--dual --bf16-million`. The separate `--shadow-v` option selects mixed
GDP projection weights with BF16 value stripes from layer 1 onward.
See the report for the precision settings of each measured result.

API checks and `serving.check_model` use automatic KV and trace budgets
unless overridden. The direct B1
comparison in `check_model --direct` uses its own 64 MB default.
Throughput sweeps reserve the full requested concurrency. For example,
the standard 16-user profile explicitly requests 526,336 KV tokens
to fit sixteen 32,768-token prompts and 128 output tokens per user.

The `serving.evaluate` wrapper supplies task defaults for its standard
invocations. Explicit options can change these settings.

| Task | Users | Context | KV tokens | Chunk | Prefix snapshots |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPQA | 16 | 73,728 | 589,312 | 4,096 | 0 |
| SWE | 8 | 131,072 | 524,288 | 2,048 | 32 |

SWE also enables the intermediate 1,024-row trace. For multi-turn
sessions on the ordinary launcher, `--prefix-slots 16` enables automatic
prefix caching with 16 recurrent snapshots. Only complete pages written during prefill
are published for reuse. The next request computes any previous actions
and tool observations as part of its prompt. This keeps the recurrent
snapshot and attention cache on the same numerical path.

With 12–16 users and prompt-only caching, `--prefix-retire` experimentally
allows a newer prompt to replace an uncontested snapshot as soon as
the device restore is queued. Shared snapshots stay pinned while their
request owners live. Compare `retired_pins`, `skipped` and `reused` in
server step logs before using this policy for long sessions.
Keep the experimental `--prefix-generated` and `--prefix-tail` off for
exact replay. The former allows generated pages and can change logits
and selected tokens. The latter tries a shorter aligned prompt boundary.
See the [memory budget and validation](tt/prefix/notes.md).
Only the reset probes opt into `--dev-mode` for `/reset_prefix_cache`.
Ordinary clients can use the API and metrics with development routes off.
`--log-replies` and `--log-token-ids` store sensitive request data in the
current working directory. Enable them only in a private job directory.

See [the generator interface](tt/README.md), [CPU reference](reference/notes.md)
and [evaluation setup](eval/notes.md) for implementation and tooling details.
