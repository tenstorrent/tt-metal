# Inkling 2 Mini on QB2

Text generation for `thinkingmachines/Inkling-2-Mini` on one 1×4 Blackhole mesh (two p300c cards, TP4). The deployed interface is the vLLM OpenAI-compatible server. The vision encoder is outside this port.

See the [run specification](run_spec.json) for pinned versions and [measurement report](REPORT.md) for results, departures from the model card, open limitations and per-commit API test results.

## Serve

Use the built checkout and its existing Python environment. The default checkpoint is the local Hugging Face snapshot at revision `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c` under `../hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots` relative to the checkout root. The launcher writes vLLM scheduling metadata under the model's `.local` directory. The generator loads the original weights.

On the allocated QB2 with all four chips idle and exclusive to this job, run from the checkout root.

```bash
source python_env/bin/activate
export TT_METAL_HOME="$PWD" TT_METAL_RUNTIME_ROOT="$PWD"
python -m models.autoports.thinkingmachines_inkling_2_mini.serving.launch
```

The launcher binds to loopback on port 8912. Once the engine has compiled and captured its traces, try a deterministic completion from another shell.

```bash
curl --fail-with-body http://127.0.0.1:8912/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"thinkingmachines/Inkling-2-Mini","prompt":"The first three prime numbers are","temperature":0,"max_tokens":16}'
```

The default maximum sequence length is 1,048,576 tokens **including output**. The server admits up to 16 active sequences sharing one KV pool. A single maximum-length input consumes most of the pool. For a cold 128-token generation, the longest one-user input is 1,048,448 tokens. For a 16-user cold test, allow up to 65,408 independent input tokens per user. The offline fork benchmark shares the earlier pages and gives each user a private final page.

## Measured performance and limits

The defaults are the settings used for the long evaluations. The [HTTP sweep](REPORT.md#full-http-sweep-at-70c002d4a37) measured 76.55 tokens/s and .190 s time to first token at one user, 128 tokens in and 128 out. With 16 users the same prompt size delivered 274.71 total tokens/s. Simultaneous long, cold prompts delay one another during prefill. One user at 32,768 input tokens saw 20.29 s time to first token and 63.58 tokens/s.

The [release assessment](REPORT.md#release-assessment) covers the outstanding speed and accuracy targets. At 32K the matched reasoning continuation agreed with FP32 on 424 of 436 top choices. HTTP replay of 512 SWE output positions at a 33,611-token prefix agreed on 510. The long and short reasoning continuations use the same targets. The SWE comparison uses model-generated text.

For the separate [B1 transfer experiment](REPORT.md#http-measurements-at-c7d90386297), prefix the launch command with `INKLING_B1_TRANSFER_PROBE=1`. This changes only the single-row decoder in the hybrid adapter. It offloads sliding attention page expansion to spare cores and sends compact activations between folded expert workers. One-user 128/128 reached 83.02 tokens/s. The 16-user burst delivered 261.26 total tokens/s. The experiment remains off by default. Leave the variable unset to reproduce the evaluation configuration.

## Architecture

- [Generator](tt/generator.py) and [hybrid adapter](tt/hybrid.py) implement the model and page-table interfaces. The 24 physical weight sets support 48 visits. Layers 6 through 17 execute three times, with a separate cache history for each visit.
- [Decode](tt/decoder/graph.py) traces batches of 1, 2, 4, 8 and 16. [Prefill](tt/wide/sequence.py) uses 2,048-token chunks and shorter traces for tails. The [attention layout](tt/attention/README.md) has five sliding-window layers for each global layer and 128-token cache pages.
- [Sampling](tt/sampler/integration.py) handles resident device inputs and page-table reloads. The server enables async scheduling and prefix caching. It keeps evictable checkpoints on every 128-token boundary, including those filled during generation. This allows a tool turn to reuse the preceding assistant reply. See the report for host sampling on each workload.

## Serving settings

The [TP4 settings](tt/configuration.py) are shared by the launcher, generator, adapter checks and the real-history benchmark. The [schedule](tt/decoder/variants.py) specializes them first by batch size and then by visit. A request uses the smallest decode bucket that holds its active slots. The four-row bucket has its own input projection pipeline. The generator captures prompt traces internally and the plugin samples the first token from host logits. Subsequent tokens normally stay on the device.

The default cache groups six logical visits per physical store. In order, two stores hold expanded corrections, four hold compact corrections and two use the ordinary representation. All use the same 128-token page index. Early expert sums preserve the original order through visit 11. The core then uses grouped sums through visit 35. On global decode visits 17, 23, 29 and 35, 32 additional workers expand the stored keys for 64 attention workers. On prompt traces with at least 64 rows the first twelve visits can process two adjacent 16-row groups for the same expert together while preserving each row’s reduction order. See [program boundaries](REPORT.md#program-boundaries) for the fused stages and [the report](REPORT.md) for numerical comparisons.

The runtime reserves 192 MiB per chip for traces. The device benchmark captures the 128- and 2048-token prompt widths used in its sweep, plus instrumented copies for profiling. The live server captures all twelve prompt widths and two sampling modes per decode bucket.

## CPU checks

From the checkout root in the same Python environment, run the complete CPU suite in a fresh process. It discovers the model, reference, evaluator and server checks and blocks imports of device modules. It includes mocked HTTP tests. No mesh or checkpoint is required for these checks.

```bash
OMP_NUM_THREADS=2 python -m models.autoports.thinkingmachines_inkling_2_mini.tools.host_checks
```

## Device validation

For this run, [the job runner](tools/job.py) checks the host and Slurm allocation, locks the mesh and unpacks the model directory from a local commit. It writes device logs and the job ledger under `.local`. Only one device process tree can own the mesh. The runner is specific to the allocation recorded in [the report](REPORT.md).

1. Prepare FP32 tensors using the [reference instructions](reference/README.md). The accuracy tests read local artifacts from `reference/artifacts`.
2. Run [adapter accuracy](tests/accuracy.py) with hybrid pages, session reuse and offline controls. Check agreement and KL per bucket with [the adapter report](tools/adapter_report.py).
3. Use [the server verifier](serving/verify.py) with the same revision and controls to run the 22 TTI parameter cases, cold speed sweep and concurrent checks. [Served checks](tests/SERVED.md) and [evaluation instructions](evals/README.md) describe the independent comparisons.
4. Use [real history](tests/real_history.py) for device measurements. The [roofline calculations](tt/roofline.py) count useful work per chip. [The device ledger](DEVICE_RUNS.md) records the revision, duration and exit status of each run.

## Reproduce the device measurements

Use the checkout root, environment and assigned host above. Prepare the [reference data](reference/README.md) first. Each invocation of the runner prints the resolved commit and the local log path.

```bash
model=models.autoports.thinkingmachines_inkling_2_mini
directory=models/autoports/thinkingmachines_inkling_2_mini
revision="$(git rev-parse HEAD)"
runner=(python "$directory/tools/job.py" --revision "$revision")
"${runner[@]}" --idle 450 --timeout 11100 -- \
  python -m "$model.tests.real_history" --serving --length 1048576 \
    --all-buckets --chunk-trace --last-row
```

The long run measures 128, 4K, 32K and 1M prefill and all decode widths. The uninstrumented pass supplies wall times. The instrumented replay verifies the result and records layer costs. The history cycles the fixed long reasoning input with disjoint global pages. Position 1,048,575 is the last valid decode query. A separate check uses `--length 32768 --score-suffix` with the same flags and compares the next-token distributions against FP32. For served-path controls and actual HTTP requests follow [the adapter checks](tests/SERVED.md).

The diagnostic entry points below take the resulting log path as their final argument.

```bash
python -m "$model.tools.decode_report" "$log"
python -m "$model.tools.decode_report" --terminal "$log"
python -m "$model.tools.chunk_report" "$log"
python -m "$model.tools.bank_report" --length 32768 "$log"
```
