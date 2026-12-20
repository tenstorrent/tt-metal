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
  to the local Hugging Face cache. The launcher also accepts a pinned
  snapshot directory in `NEMO_MODEL_PATH`.
- Allow about 90 GiB of additional local storage for packed weights, plus
  space for kernel caches and logs. Use a separate packed cache per checkpoint.
  By default `serving.release` uses `.work/cache` under this model folder.
  Pass `--cache` to select another absolute path.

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

The dry run prints the selected module and all of its launch flags.
Use the launcher itself for a live server. The stack check resolves the
tokenizer, TT model registration and scheduler options. Both plugin checks
disable automatic discovery and prevent device imports.

```bash
python -B -m models.autoports.nemochonk.serving.preflight
python -B -m models.autoports.nemochonk.serving.release --dry-run
python -B -m models.autoports.nemochonk.serving.check_stack
OMP_NUM_THREADS=1 python -B -m unittest \
  models.autoports.nemochonk.tt.{test_cache_size,test_generator,prefix.test_cache,prefix.test_generated} \
  models.autoports.nemochonk.serving.{test_release,test_supervisor,test_dispatch,test_adapter,test_sweep,test_grading,test_review,test_spec_sweep,test_proxy,test_preflight,sampler.test_penalties}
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
  serving.release probe
```

For interactive requests, run the launcher as a separate supervised job
after the smoke check has exited. It binds to loopback and keeps the original
Tekken vocabulary alongside a temporary view of [the text scheduler
configuration](serving/text/config.json).

```bash
python "$MODEL_DIR/job.py" --timeout 28800 --stall 900 \
  serving.release serve --port 8187
```

The supervisor prints the log path. These limits allow an eight-hour
service window with a 15-minute log inactivity watchdog. Use Ctrl-C to
stop the supervised server cleanly before either watchdog expires.
The job directory records both repositories' revisions. The model loads
from the committed source snapshot, so commit any changes before launch.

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
selection. Plain chat starts in the answer channel by default. The server
prefills an empty `[THINK][/THINK]` block after the low-effort prompt,
counted as two prompt tokens. For native reasoning set the top-level
`reasoning_effort` to `low`, `high` or `max`. Use `max` for evaluation.
Tool requests and assistant continuations retain native prompting.
Generated reasoning consumes output tokens. With explicit reasoning effort,
a request can reach its limit with no visible answer. Check the finish
reason and content before using the result. For automatic parallel tools,
validate each argument object before dispatch. The model can emit malformed
JSON when the request leaves the schema unconstrained. See the
[observed failures and FP32 checks](REPORT.md#release-limits-and-remaining-work).
The default sampling values are temperature 1, top_p 1 and min_p 0.005.
Eligible greedy and full-vocabulary requests use device sampling for
the first token and decode. Structured responses, logprobs, penalties
and other sampling constraints can send steps to the host. Model and
scheduler flags in the lower-level launch and test tools are for
controlled comparisons. Inspect them with `serving.release --dry-run`.
The launcher selects the same model settings for server, replay and
evaluation jobs within each profile. Use the mutually exclusive
`--baseline`, `--candidate` and `--tuned` flags to replay earlier
schedules. Set the profile explicitly when comparing schedules on
the same memory pool.

## Memory and request state

`serving.release` selects one of the following [profiles](serving/profiles.py).
For interactive chat with prompt reuse, add `--profile conversation`.
For a single long document, use `--profile million`. Context includes
the generated tokens. KV capacity is shared across active requests.

| Profile | Users | Context | KV tokens | Prompt chunk | Recurrent snapshots |
| --- | ---: | ---: | ---: | ---: | ---: |
| standard (default) | 16 | 73,728 | 589,312 | 4,096 | 0 |
| conversation | 16 | 131,072 | 983,040 | 4,096 | 32 |
| extended | 16 | 245,760 | 983,040 | 4,096 | 32 |
| million | 1 | 1,048,576 | 1,048,576 | 4,096 | 0 |

The standard profile serves independent requests. It can combine up to
16 short rows while keeping their attention state and recurrent histories
separate. The scheduler allows 12 ms to form a batch when several short
requests are pending at idle. A lone request starts immediately.
Both conversation profiles use a 1,024-row intermediate trace and automatic
prefix caching. With `--profile extended`, the same pool allows four full-length
requests or a mixture of up to 16 shorter requests. Only complete prompt pages with a corresponding recurrent
snapshot are reused. The next turn processes previous actions and tool
output as prompt text. See [snapshot ownership](tt/prefix/notes.md).

The routed expert matrices use BFP4_B and BFP2_B planes, preserving
the checkpoint exponent groups. Shared W1 uses BF16. Ordered GDP
projections retain BF16 value stripes and the first GDP layer uses
BF16. The BFP8_B output head accumulates in FP32. Each profile uses
BF16 attention keys, values and index keys with 32-token pages and
an additional guard page per user. The million-token profile uses
XOR page order. Its `--protect-gdp half` setting preserves full BF16
input projections at five additional layers (34, 32, 36, 66 and 29),
chosen by [isolated FP32 sensitivity](serving/shadow.py).

## Reproduce the measurements

Use the same committed revision and the same weight cache for all
measurements. The supervisor queues jobs behind the device lock.
Stop an interactive service before using the mesh for validation.
The examples use the prepared CPU references in `reference/_local` and
evaluation dependencies in `eval/_local`. The [reference notes](reference/notes.md)
and [evaluation notes](eval/notes.md) describe those inputs.

```bash
run_nemochonk() {
    python "$MODEL_DIR/job.py" --timeout 3600 --stall 600 serving.release "$@"
}
run_nemochonk layers
run_nemochonk layers --profile million
run_nemochonk accuracy
run_nemochonk accuracy --profile million
run_nemochonk carry
run_nemochonk pool-b1
run_nemochonk pool-b16
for users in 2 4 8; do run_nemochonk "decode-b$users"; done
run_nemochonk decode-one
run_nemochonk decode
run_nemochonk decode --profile million
run_nemochonk prompt
run_nemochonk prompt --profile million
run_nemochonk probe
run_nemochonk http
run_nemochonk http --verify-ids
run_nemochonk routes
run_nemochonk http --profile million
python "$MODEL_DIR/job.py" --timeout 7200 --stall 600 serving.release http-queue
run_nemochonk api
run_nemochonk gpqa10
run_nemochonk swe-short
```

The `layers` check injects the isolated FP32 reference residuals at
each of the 72 boundaries. It checks each TP rank at decode position
zero with all physical batch sizes and at T128 and T4096 for prefill.
For the concurrent teacher replay, use
`run_nemochonk accuracy --concurrent "$SOLO_JOB"` with the full path
to the first standard accuracy job. All four teachers share a physical
batch with twelve additional users. Request order changes during decode.

The standard HTTP sweep launches at full service capacity. The million
HTTP prompt uses 1,048,448 tokens to leave room for 128 outputs. The
separate cold prompt measurement includes all 1,048,576 input tokens.
The additional `http-queue` run starts 16 independent requests together
against the same single-slot million-token worker. It counts queueing
time in TTFT and validates the 2,032 physical decode steps one by one.
A single slot reads exactly ten routed experts per layer per step.
The standard sweep also records distinct expert IDs across active rows.
`pool-b1` and `pool-b16` retain the full standard worker's physical
cache and trace settings. Use these for served-path step timings.
`decode-one` selects the one-row trace with the standard weights.
Use `carry` with the saved long FP32 state for an additional final-window
accuracy check.

To reproduce the extra session controls, prepare the short, 32K and
agent teachers from the reference notes. Run the following from the repo
root in the CPU environment. For an existing set, add `--verify` to
check token identity, position coverage and finite FP32 logits.

```bash
python -m models.autoports.nemochonk.reference.controls
run_nemochonk tool-replay
run_nemochonk tool-replay --profile extended
run_nemochonk horizon
run_nemochonk horizon-tail
```

The two tool replies share a complete 197-token prompt. The staggered
stress case ends its prompt inside a tool result and forces continuation
past EOS. The horizon check also needs the 245248-token prefix from the
reference notes. It replays cached and cold starts and checks decode
buckets on the extended profile. The additional `horizon-tail` probe
uses the same reference and moves the final prompt position to 245630.
It tests all 130 remaining predictions. To compare both runs, set
`HORIZON_JOB` and `TAIL_JOB` to their respective job directories.

```bash
python -m models.autoports.nemochonk.report_horizon \
    "$MODEL_DIR/reference/_local" "$HORIZON_JOB" "$TAIL_JOB"
```

Each supervised job keeps its log and outputs in `.work/<epoch>-<commit>`.
After `swe-short`, set `SWE_JOB` to the absolute path of its job directory
to compare teacher-forced logits, staggered sessions and 16 concurrent
five-turn trajectories with their respective cold controls.

```bash
run_nemochonk accuracy --profile conversation --load-log "$SWE_JOB"
run_nemochonk stagger --load-log "$SWE_JOB"
run_nemochonk turns --load-log "$SWE_JOB"
python "$MODEL_DIR/job.py" --timeout 28800 --stall 900 serving.release gpqa198
python "$MODEL_DIR/job.py" --timeout 43200 --stall 900 serving.release swe100
```

For a full distribution comparison, replay both SWE tasks with one client.
The diagnostic saves the raw sampler inputs before forcing the exact recorded
IDs. It uses host sampling and needs about 4 GiB per capture. Run the same
command on the accepted build first, retaining its job directory as
`ACCEPTED_JOB`. Set `TEACHER_JOB` to the current job directory.

```bash
run_nemochonk teacher --profile conversation --load-log "$SWE_JOB"
python -m models.autoports.nemochonk.serving.report_teacher "$TEACHER_JOB" \
    --load-log "$SWE_JOB" --accepted "$ACCEPTED_JOB" > "$TEACHER_JOB/comparison.jsonl"
```

Use `--offline "$REQUESTS_JOB" "$XARRAY_JOB"` in place of `--accepted` to
check against the two adapter `accuracy` jobs from the same inputs, one per
`--task-id`. The report contains per-position KL and both argmax IDs and exits
unsuccessfully if any distribution differs.

To verify FP32 accuracy through the HTTP server, replay the fixed histories
and compare the saved sampler inputs to a matching adapter run. Set
`HTTP_JOB` and `ADAPTER_JOB` to the respective job directories.

```bash
run_nemochonk http-accuracy --profile standard
python -m models.autoports.nemochonk.serving.report_distributions \
    "$MODEL_DIR/reference/_local" "$HTTP_JOB" --profile standard --adapter "$ADAPTER_JOB"
```

Select the same profile in both commands. For extended, also pass
`--horizon "$HORIZON_JOB"` to the report when comparing adapter outputs.
Host forcing only sets the next input after saving its full raw distribution.
To read the last distribution on shorter histories the client requests a
terminal ID that is never processed as an input. At the context ceiling,
HTTP can only return the token at the final position. The adapter also
supplies the next distribution beyond that returned token.

The API suite needs the pinned test checkout and its isolated interpreter.
SWE uses the dedicated solver environment and the qualified
[SWE-100 image manifest](eval/SWE100.md). GPQA uses the conversation
profile with up to 122,880 output tokens. SWE uses the extended
profile with 13 workers for the 100-task set. The evaluation tools
retain requests, tool calls,
responses and sampling counters inside the job directory. Keep these
logs private. Development reset endpoints stay off in ordinary service.

For the model-card comparisons, see [AA-Omniscience, SWE-Atlas and Terminal-Bench](eval/CARD.md).

See [the generator interface](tt/README.md) for lower-level usage and
[the report](REPORT.md) for which checks have passed on each revision.

To compare a completed set of measurements to the current launcher,
run the CPU check from the original checkout with the original weight
cache. It verifies the plugin revision, worker flags and the complete
offline command or vLLM arguments. It accepts the offline measurements,
HTTP sweeps and served evaluation jobs launched through `serving.release`.
Use `--defaults` to reject historical presets, changes of evaluation profile,
and tracked changes anywhere in the model folder apart from Markdown.
It compares each recorded revision to the current working tree and checks
that the frozen spec still matches the original. For historical comparisons
without the source check, omit this option. Either mode rejects failed
or incomplete launches. The output includes each job's actual commit.

```bash
python -B -m models.autoports.nemochonk.serving.audit_release --defaults \
    "$SOLO_JOB" "$HTTP_JOB" "$GPQA_JOB" "$SWE_JOB"
```
