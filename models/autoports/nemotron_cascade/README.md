# Nemotron Labs Cascade 3 30B A3B on QB2

This folder contains a text generator, vLLM adapter, device kernels, reference implementation, benchmarks and release checks for a 1×4 Blackhole mesh. [REPORT.md](REPORT.md) records all seven gate results and the separate accuracy failure at the million-token limit. The agreed hardware, software versions and workload are in [run_spec.json](run_spec.json).

## Run a committed build

Use the checkout's existing build and Python environment. The default weight source is the original BF16 checkpoint at revision `382ac0c782af4bf77e1648df08cbfd219b99dcf1` under `../hf/hub`. To use a local copy, set `CASCADE_CHECKPOINT` to the absolute snapshot directory, including its tokenizer, template, parser and safetensors. The loader packs expert weights into a private local archive on first use. `CASCADE_WEIGHT_CACHE` selects the directory, default `/tmp/cascade-reference/weights`. Setting it to `0` disables the archive.

Run these commands from the checkout root on this allocation. The runner verifies Slurm job 312892 on qb2-120-p04t04 and exclusive board access. It archives the requested commit, holds the device lock and logs under `/tmp/nemotron-cascade-qb2`. The first line printed by the runner identifies that directory. The watchdog limits below are seconds.

```bash
source python_env/bin/activate
model=models/autoports/nemotron_cascade
python "$model/job.py" --rev HEAD --timeout 43200 --idle 600 -- bash @/serving/serve.sh
```

The model is `nemotron-cascade-3` at `http://127.0.0.1:8394/v1`. The vLLM process uses one worker that controls all four chips. Tensor parallelism inside this worker is four. Thinking defaults on. The card settings are temperature 1 and top-p 0.95. The server admits up to 16 concurrent requests, with a shared KV pool and a maximum combined prompt and completion length of 1,048,576 per request. Admission of very long requests can be serialized by the shared capacity. See the [serving notes](serving/README.md) for the parameter suite, concurrent checks and token accounting.

## Architecture

Each decode layer is one Metal program with a dedicated reader, compute and writer on the 10×10 worker grid and fabric helpers on the remaining column. The program performs normalization, projections, the layer-specific operations, TP reduction and the residual update. `tt/model.py` captures token and logit traces. `tt/prompt.py` groups prompt rows, manages state checkpoints and chooses the final logit. `tt/generator_vllm.py` connects the mesh to vLLM. See [Mamba](tt/MAMBA.md) and [attention](tt/ATTENTION.md) for their state and arithmetic checks.

The residual stream, tensor-parallel reductions and recurrent state use FP32. Each key and value has two BF16 components. The generator stores the original expert weights as BF16, and loads additional pairs of BF16 weights for prompt projections at expert layers 1, 3, 6, 8. The router uses paired weights and the top six experts plus two shared slices. Each rank keeps 2,048 vocabulary columns in BF16 and 30,720 in BFP8_B. The head subtracts 20 before packing the scores into BF16. This common shift leaves softmax unchanged in exact arithmetic.

The generator precomputes the first recurrent projection for each vocabulary ID, partitions the lookup into 16 tables with four uploads each and retains the original embedding for the residual. Bulk prefill uses paired weights on the remaining recurrent and attention projections. For decoding, the paired input projections are at layers 2, 4. Decoding uses paired output weights at layers 0, 2, 4, 5, 12, 19, 26, 33, 42. Independent short prompts of at most 128 tokens use a separate schedule. They do not publish reusable pages. For an isolated 128-token prompt the extra projection weights are used only at layers 0, 2, 4, 5, 12, 19, 26, 33, 42. Longer prompts and restored continuations keep the same arithmetic on the last page. The serving tests include mixed lengths, packed prompts and restored prefixes.

## Reproduce measurements

The [reference instructions](reference/README.md) produce the CPU fixtures used by the following commands. The device runner replaces `@` with the committed model folder. Run each measurement under its own device lock. For full-length measurements use a token fixture longer than the endpoint, including a probe token. The server observes the normal sequence limit.

```bash
export TT_METAL_TRACE_ALLOC_TRACKING=1
mod=models.autoports.nemotron_cascade
python "$model/job.py" --timeout 900 --idle 240 -- python -m "$mod.tt.test_layers"
python "$model/job.py" --timeout 900 --idle 240 -- python -m "$mod.tt.test_batch"
python "$model/job.py" --timeout 1200 --idle 240 -- python -m "$mod.tt.context_sweep" --length 32768 --mhz 1350 --detail --whole
```

Use `python -m "$mod.stages" /path/to/job.log --mhz 1350` to derive the per-program comparisons for this host clock. The 128/128 serving tier uses a separate BF16-equivalent ceiling. `--point /path/to/point.jsonl` on the context sweep reconstructs the actual five prompt expert unions. [Evaluation instructions](evals/README.md) cover the frozen tasks, local graders, and the recorded trajectory format.

For the complete context grid, use the physical trajectory from the reference folder with `--tokens /tmp/cascade-reference/bench-context.pt --length 1048576 --mhz 1350 --detail --whole --suffixes` and a 7200-second job timeout. The extra private KV page in this device benchmark allows an append after a full 1048576-token prefix. The served maximum includes prompt plus generation.

```bash
python -m "$mod.results" speed /path/to/job.log
python -m "$mod.results" accuracy /tmp/cascade-reference /path/to/adapter-logits
python -m "$mod.reference.http_turn" /tmp/cascade-reference /path/to/http-replay --adapter /path/to/adapter-logits
```

Use `--trial` with the speed table generator for a partial development run. The full check requires all context points and one final head per measured prompt. The HTTP check uses all 488 teacher-forced response tokens on the selected SWE turn and compares them with cold and directly restored requests.

For the additional per-layer tests at 256, 512 and 1,024 tokens, generate the complete FP32 agent history once in a new directory. The reference generator verifies all 513 logit rows against the existing fixture before saving the verification tensor.

```bash
D=/tmp/cascade-reference
W=$(realpath ../hf/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B/snapshots/382ac0c782af4bf77e1648df08cbfd219b99dcf1)
python -m "$mod.reference.trajectory_layers" "$W" "$D/agent.pt" "$D/layers29-agent"
```

The qualification driver includes these checks. Use `python -m "$mod.results" layers /path/to/accuracy/job.log --bulk` for the complete summary. The dispatcher uses the same parameters and programs as the corresponding prompt width, with the incoming residual replaced by its golden before each block.

### Single-commit qualification

Run the driver below from this checkout on the allocation described above, with the environment activated. The CPU and benchmark fixtures must be in `/tmp/cascade-reference`. Prepare an isolated [API suite](serving/README.md) and the frozen teacher replay plan as described there. Set `API_HOME` and `REPLAY_PLAN` to their absolute paths. The optional `EXACT_ADAPTER`, `EXACT_MAX` and `EXACT_PROBE` inputs point to the same-precision control logits directories and probe JSONL for bitwise comparisons.

```bash
rev=$(git rev-parse 6b99aafd2d2)
out=$(mktemp -d /tmp/cascade-qualification.XXXXXXXX)
bash "$model/qualify.sh" "$rev" "$out" accuracy
bash "$model/qualify.sh" "$rev" "$out" max
bash "$model/qualify.sh" "$rev" "$out" validate short replay
bash "$model/qualify.sh" "$rev" "$out" gpqa198 swe30 terminal
bash "$model/qualify.sh" "$rev" "$out" tau
bash "$model/qualify.sh" "$rev" "$out" sweep physical
```

Run each line independently and inspect any nonzero exit before continuing. On the reported run, `max` returned 1 on the p95 KL comparison and `tau` returned 1 on a missing reward. Their saved outputs remain available for analysis. The driver stops at the first failing suite in an invocation.

The driver binds each output directory to one commit. It rejects model overrides and refuses to overwrite any suite log. Each log identifies its actual snapshot with the device job log and results. The `physical` job takes its prompt seeds from the same run's HTTP sweep. After the [SWE audit](evals/README.md), run `bash "$model/qualify.sh" "$rev" "$out" gates`. This recomputes the seven checks in the run spec. Inspect the accuracy results, short evaluations and report-only Tau3 separately. Preserve failed runs and report any retest with its reason.

To reproduce the eval timing and traffic tables, run the following from the checkout root. Supply the completed snapshot directories identified in the job logs. The tool reconciles each evaluator's start and stop times with the asynchronous device records and counts active rows, including results discarded after a request ended.

```bash
python -m "$mod.serving.eval_grid" "$short/gpqa10" "$short/swe2" "$diamond/gpqa198" "$pro/swe30" "$terminal/terminal"
python -m "$mod.serving.grid" "$sweep/sweep.jsonl" --physical "$physical/job.log" --mixed "$validate/mixed.jsonl"
```
