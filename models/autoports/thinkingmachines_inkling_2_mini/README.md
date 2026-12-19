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

## Architecture

- [Generator](tt/generator.py) and [hybrid adapter](tt/hybrid.py) implement the model and page-table interfaces. The 24 physical weight sets support 48 visits. Layers 6 through 17 execute three times, with a separate cache history for each visit.
- [Decode](tt/decoder/graph.py) traces batches of 1, 2, 4, 8 and 16. [Prefill](tt/wide/sequence.py) uses 2,048-token chunks and shorter traces for tails. The [attention layout](tt/attention/README.md) has five sliding-window layers for each global layer and 128-token cache pages.
- [Sampling](tt/sampler/integration.py) handles resident device inputs and page-table reloads. The server enables async scheduling and prefix caching. See the report for host sampling on each workload.

## CPU checks

From the checkout root in the same Python environment, use these entry points to avoid loading device fixtures.

```bash
model=models.autoports.thinkingmachines_inkling_2_mini
directory=models/autoports/thinkingmachines_inkling_2_mini
export OMP_NUM_THREADS=2
modules=("$model.reference.test_reference")
for test_path in "$directory"/tests/test_*.py; do
    filename=${test_path##*/}
    modules+=("$model.tests.${filename%.py}")
done
python -m unittest "${modules[@]}"
python -m "$model.tt.attention.test_byte_kv"
(cd "$directory/evals" && python -m unittest test_offline)
```

## Device validation

For this run, [the job runner](tools/job.py) checks the host and Slurm allocation, locks the mesh and unpacks the model directory from a local commit. It writes device logs and the job ledger under `.local`. Only one device process tree can own the mesh. The runner is specific to the allocation recorded in [the report](REPORT.md).

1. Prepare FP32 tensors using the [reference instructions](reference/README.md). The accuracy tests read local artifacts from `reference/artifacts`.
2. Run [adapter accuracy](tests/accuracy.py) with hybrid pages, session reuse and offline controls. Check agreement and KL per bucket with [the adapter report](tools/adapter_report.py).
3. Use [the server verifier](serving/verify.py) with the same revision and controls to run the 22 TTI parameter cases, cold speed sweep and concurrent checks. [Served checks](tests/SERVED.md) and [evaluation instructions](evals/README.md) describe the independent comparisons.
4. Use [real history](tests/real_history.py) for device measurements. The [roofline calculations](tt/roofline.py) count useful work per chip. [The device ledger](DEVICE_RUNS.md) records the revision, duration and exit status of each run.
