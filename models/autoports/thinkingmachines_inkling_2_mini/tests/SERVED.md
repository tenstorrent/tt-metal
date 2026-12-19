# Served comparisons

Run from the Metal checkout. Use a fresh absolute output path for each run. Keep the logs, token IDs and full reference logits local. The client connects only to an already running loopback endpoint. Keep the device lock around the server's entire lifetime and run offline jobs separately.

## Accepted build and later comparisons

Generate controls with the same snapshot and runtime environment as the server. Prepare the short and 32K FP32 goldens using the [reference guide](../reference/README.md). The adapter warms eager and traced B1 through B16 decode, uses plugin-compatible CPU sampling on the final prefill logits and feeds the device sampler's own outputs back for subsequent steps. These commands use Bash.

```bash
model="$PWD/models/autoports/thinkingmachines_inkling_2_mini"
python="$PWD/python_env/bin/python"
suite=models.autoports.thinkingmachines_inkling_2_mini.tests
export INKLING_FILTER_PARALLEL=1
out="$model/.local/checks-$(git rev-parse --short HEAD)"
"$python" "$model/tools/job.py" --timeout 2100 --idle 360 -- \
  "$python" -m "$suite.accuracy" --hybrid --context 1048576 --pool 1181696 \
  --datasets short long --resume --controls "$out/generator"
```

With traced async serving, prefix caching, prompt token details and a 16-user limit enabled, run the client below. Use the same 1,048,576-token limit as the generator for this comparison. The allocation above is the physical page capacity after plugin reservations. Supply the server's port. For development add `--profile smoke` to both invocations. Smoke uses shorter prompts and generations and does not establish long-context correctness.

```bash
"$python" -m "$suite.served" --port 8912 --generator "$out/generator" \
  --record --output "$out/live"
```

Review before accepting. For each new build regenerate the offline controls. Replace `--record` by `--accepted /absolute/accepted/live` and choose a new output location. The baseline must have passed the same checks. The client records token IDs for every completion and fails on any token mismatch. It compares both greedy and seeded generators to HTTP twice, then checks ten staggered greedy requests with two generations exceeding 10k tokens. It verifies overlap of more than four generation intervals, compares six of those requests against fresh solo runs, and continues a 30k prompt with its exact answer and another 17 IDs. Reuse must hit at least all complete 128-token pages of the parent prompt. A separate cache salt forces a cold continuation, whose answer must match. `--idle` and `--deadline` set per-request idle and total timeouts in seconds. The outer device job still needs its own watchdog.

## Combined server validation

Use a separate local checkout of tt-inference-server at `024254b3abed6b4e428c56d08ef9e5f17a483182` and its own Python environment. The verifier expects `$tti/tt-inference-server` and `$tti/tti-env/bin/python`. The environment needs pytest, pytest-asyncio, requests and pyjwt. Use the controls produced above, an absolute path for `tti` and a new output location for each timing file.

```bash
package=models.autoports.thinkingmachines_inkling_2_mini
revision="$(git rev-parse HEAD)"
INKLING_WORKER_TIMING="$out/timing.bin" \
  "$python" "$model/tools/job.py" --revision "$revision" --idle 360 --timeout 17800 -- \
  "$python" -m "$package.serving.verify" --tti "$tti" --controls "$out/generator" \
  --speed-long --speed-buckets --extra-point 1 1048448 --extra-point 16 65408
```

This job launches a loopback server, runs all 22 API checks, measures cold prompts and runs the concurrent session checks. It stops the engine on exit. Its first log line with `output=` gives the report directory. For an exact rerun, include `--accepted "$previous/served"` where `previous` is a passed report directory. To compare builds with different arithmetic, run the checks independently and then compare their recorded IDs.

```bash
"$python" -m "$package.tools.greedy_report" "$previous/served" "$current/served"
```

The comparison ends at the first different output ID in each request. If the long parent differs, the continuation prompts differ too. Use the HTTP teacher-forced comparison below to score every generated position with identical prior inputs.

## Replay captured trajectories

Set `INKLING_CAPTURE_IDS=1` on the **eval harness** while recording short SWE tasks. This requests prompt and response IDs in streamed or complete chat responses. Keep the original replies.jsonl and use that same file for both builds. The pinned plugin rejects prompt logprobs, so the online request comparisons above are paired with full-vocabulary teacher forcing through the exact serving adapter offline.

```bash
"$python" "$model/tools/job.py" --timeout 7200 --idle 360 -- \
  "$python" -m "$suite.replay" --hybrid --replies "$replies" --task "$task_id" \
  --context 65536 --output "$out/trajectory"
```

Repeat `--task` to select more tasks, or omit to replay all replies. Increase context to fit the longest selected request and use the server's `--chunk` size. The baseline stores one FP32 matrix per reply, 800,232 bytes per generated token. The candidate adds `--accepted /absolute/accepted/trajectory` and writes per-token KL(accepted || candidate), both top IDs and top-1 agreement to positions.jsonl. The position is the zero-based index of the input predicting the recorded target. The summary gives mean and p95 KL and top-1 agreement over all model-written tokens. Incomplete replies, missing tokens, counts disagreeing with usage, changed inputs, and nonfinite logits fail. A completed comparison reports the measured divergence without applying a synthetic accuracy threshold.

## Verification

The initial tooling estimate at 17:00:59 UTC was 0.20 h. The five CPU checks for stream handling, schedule, cache enforcement, capture validation and teacher-forcing alignment passed in 0.12 h including implementation. Run with `"$python" -m unittest "$suite.test_served"`. These tests use synthetic data. The scripts require separate device and endpoint runs to produce model evidence.

## Hybrid checks

Both commands pass `--hybrid` to use the grouped adapter and the same six logical table inputs as the server. Offline jobs simulate page leases deterministically and rotate expired local block IDs among groups. The exact same model-written token sequence can be scored across uniform and hybrid runs. Keep the accepted IDs file unchanged.

For a separate regression at context 4,096 with 16 slots run the following frozen job with both layouts active.

```bash
"$python" "$model/tools/job.py" --timeout 2100 --idle 360 -- \
  "$python" -m "$suite.check_hybrid"
```

This allocates the two layouts on the same backbone, warms both before capture, and compares all unpadded logits exactly at 128-token and 1,024-token boundaries. The continuation forks at a complete prefix into independent suffix pages. The test includes page reuse by another group, comparison against a cold copy, device token feedback through a table-only refresh, inactive slots, reversed batch order and B16 to B1 transitions. It reserves 512 MiB for the two sets of traces.

## HTTP teacher forcing

The dedicated replay server gets its production CLI flags from the same dry run, then registers a test-only logits processor. The pinned plugin selects host sampling when a custom processor is installed. Keep these proportions separate from ordinary serving. Set the following paths to the frozen SWE reply log, the local TTI checkout directory and a new local output directory. Use the same command on a candidate with an additional --accepted pointing to the completed reference. The process starts the server, verifies its name, runs all 22 API cases, replays only the recorded prompts in order and stops the worker. Logit files cost 800,232 bytes per model-written position per run. Capture requires enough free disk for both snapshots.

```bash
"$python" "$model/tools/job.py" --idle 480 --timeout 14400 -- "$python" -m "$suite.http_replay" --tti "$tti" --replies "$replies" --output "$output"
```

Each turn supplies an ordinal in vllm_xargs. Only the corresponding local manifest entry is eligible for teacher forcing. Before masking for greedy sampling, the worker writes every logit in FP32. A different prompt, budget, response ID list, HTTP token sequence, context limit or incomplete file fails the check. The reported positions include generated tool calls, excluding the subsequent tool outputs.
