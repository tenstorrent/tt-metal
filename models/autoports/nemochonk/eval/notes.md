# NemoChonk Nano evaluation

## Reference and recipe

Mistral has not published GPQA Diamond or SWE-bench Verified scores for the pinned NemoChonk Nano checkpoint. The pinned model card displays Max-effort Artificial Analysis results, including HLE-Diamond and SWE-Atlas-QnA-AA. The Hub metadata has no structured model index and the revision has no appendix artifacts. The release announcement and model documentation provide no matching results. Mistral's upstream serving repository lists GSM8K and AIME scores. No benchmark-specific prompts, grading, caps, step limits, timeouts, task lists, or SWE network policy were published for either requested benchmark. Leave the card comparison blank for both benchmarks. [Pinned model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) · [Hub revision metadata](https://huggingface.co/api/models/mistralai/NemoChonk-Nano-95B-A7B-Preview/revision/734979ee6f2e51b194a223139ce58b00f7a6dde2) · [Release announcement](https://mistral.ai/news/mistral-5/) · [Model documentation](https://docs.mistral.ai/models/mistral-5-nano) · [Upstream reference results](https://github.com/mistral/Mistral5-NemoChonk-Preview#reference-results)

Both harnesses request Max reasoning, temperature 1.0, top-p 1.0, and min-p 0.005. This uses the model card's public sampling recipe and the reasoning effort used in its main benchmark tables. Top-k is omitted and resolves to the server default. The run manifest records the harness recipe and copies the supplied server configuration. Keep the server configuration and backend commit fixed while comparing results. Verify the served tokenizer applies `max` and that the parser preserves separate reasoning and content. Measure the actual host-sampled step share with this recipe.

| Benchmark | Local setup | Card score |
| --- | --- | --- |
| GPQA-10 / GPQA-198 | One zero-shot chat request per problem, seeded option shuffle, strict final answer letter, 65,536 output tokens on standard or 122,880 on conversation, 120 s inactivity timeout on GPQA-10 and 1800 s on GPQA-198 | — |
| SWE-easy / SWE-hard / SWE-10 / SWE-100 | mini-SWE-agent 2.4.6, native bash tool, SWE-bench verifier and image builder 4.1.0, Docker bridge network, 250 model turns, 16,384 tokens per reply, 1,800 s request timeout with at most two mini-SWE attempts, 60 s shell command timeout, two-hour container lifetime, 30-minute verifier timeout | — |

Task manifests come from the run kit. GPQA Diamond uses [Idavidrein/gpqa](https://huggingface.co/datasets/Idavidrein/gpqa/tree/83022cefff930aea54f654c0b282e74b9eeda5c6) and SWE-bench uses the [pinned Verified dataset](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/tree/c104f840cc67f8b6eec6f759ebc8b2693d585d4a). GPQA full has 52 easy undergraduate, 62 hard undergraduate, 82 hard graduate, 1 postgraduate, and 1 unrated question. Visible benchmark prompts can be recovered from GPQA task records, and verifier data and agent-visible problems are in separate SWE files. The scores include 95% Wilson intervals overall and by difficulty. The GPQA short set serves as a regression test for loops, corruption, and hangs.

## Run

Before the first live run, enable vLLM request and reply logs with `--enable-log-requests --enable-log-outputs` and per-request cache counts with `--enable-prompt-tokens-details`. Check a single streaming request for prompt, reasoning/content, finish reason, response ID, cached prompt tokens, and incremental delivery. The harnesses preserve GPQA SSE events and SWE responses before tool parsing, and return summaries with cache/throughput metrics where the server provides the necessary fields. Keep unrelated traffic off the same server during the timed intervals so that `/metrics` deltas reflect the eval. Capture prefill time, prompt recomputation, the host gap, and host/device sampler step counts from the serving instrumentation.

Run these commands from this directory and set `--model` and `--api-base` if the serving alias or port differs. `--dry-run` validates GPQA task selection without contacting the server. The dataset paths default to the pinned Hub snapshots in the configured cache or the standard local cache. `--csv` and `--parquet` select explicit local files.

```sh
python gpqa.py gpqa10 --workers 4 --server-config /path/to/serve-manifest --out /tmp/nemochonk-gpqa10
```

Use a dedicated Python 3.12 environment for SWE. Preparing a run validates the dataset and generates the commands and configs. Execute the easy smoke before the hard task, and reuse the corresponding frozen task lists for later reruns. Before building images or launching concurrent agents, check the target Docker daemon, available disk and memory, and CPU headroom. The build uses local 4.1.0 images with the tag `nemochonk-swebench-4.1.0`. The verifier preserves its build cache. SWE requires the served model's native tool parser and automatic tool selection.

```sh
uv venv /tmp/nemochonk-swe-env
uv pip install --python /tmp/nemochonk-swe-env/bin/python -r requirements-swe.txt
swe_python=/tmp/nemochonk-swe-env/bin/python
swe_output=/tmp/nemochonk-swe-easy
"$swe_python" swe.py prepare swe-easy --workers 1 --server-config /path/to/serve-manifest --out "$swe_output"
"$swe_python" swe.py execute image --out "$swe_output"
"$swe_python" swe.py execute agent --out "$swe_output"
"$swe_python" swe.py execute verify --out "$swe_output"
"$swe_python" swe.py score --out "$swe_output" --report /path/to/verifier-report.json
```

Review every raw solve against its agent trajectory and response IDs. `summary.json` identifies commands that warrant inspection, including Git fetches, GitHub requests, and installs of the task repository's package. Record an audit JSON mapping each raw solved instance ID to a `verdict` of `clean` or `used_fetched_fix` and a short `evidence` string. Pass it via `swe.py score --audits`. An unresolved audit leaves the audited score pending, and a solve that used a fetched fix counts as incorrect in the audited score.

## Time and results

| Item | Estimated agent hours | Actual agent hours |
| --- | ---: | ---: |
| Reference research | 0.10 | 0.03 |
| GPQA selection, SSE logging, scoring and metrics | 0.20 | 0.04 |
| SWE preparation, agent and verifier integration, auditing and metrics | 0.35 | 0.04 |
| CPU verification and run notes | 0.15 | 0.02 |
| Total | 0.80 | 0.13 |

Run-kit wall-clock estimates are approximately 0.5–1 h for GPQA-10, 5–13 h for GPQA-198, 1 to several hours for SWE-10, and 9 to 24+ h for SWE-100. Estimate again from short-eval output tokens per task divided by aggregate served decode tokens/s at the selected concurrency. For SWE, add uncached prompt tokens divided by the measured prefill rate, and use the short run to estimate container and verifier time. Report actual wall time and known throughput limits with each served result.

CPU checks validated all 198 GPQA rows and difficulty counts, the ten fixed sample IDs, all five SWE selections and their difficulty metadata, and the separation of agent data from verifier data. A local HTTP fixture exercised GPQA streaming, answer extraction, cache and preemption counters, and SWE native tool-call serialization, response logging, verdict audit and score calculation. These initial CPU checks excluded device serving, Docker builds, live verification and measured benchmark scores.

## Optional qualified local image set

See [SWE-100 image provenance and score audit](SWE100.md) for the complete inventory, differences from the stock build, score interpretation and CPU audit commands. The preparation finished on December 18 at 11:29 UTC. The frozen set covers 86 unchanged stock tasks, 13 with build or solver adjustments, and one with a runtime NumPy override. The stock-only score on the 14 affected tasks remains unknown until a stock run succeeds. The strict summary and documentation update was estimated at 0.10–0.20 agent h and took about 0.09 h. Five new CPU tests passed. Reading the frozen and prepare-only inventories produced byte-identical summaries.

Stock preparation remains the default. In this run, the default Conda solve for Matplotlib 3.5 remained pending after three hours, a Qt activation script aborted in the scikit-learn 1.3 environment, and pip 26 could not install the historical Pylint 7277 source tree in editable mode. The alternative collection uses the separate local tag `nemochonk-swebench-4.1.0-astra-r1` for both environments and instances. The agent and the verifier read the same image references. Neither references a private build by default.

Before requesting a local tag, verify the exact 4.1.0 setup scripts against the fixed dataset, check Docker layer ancestry and record a matching build log for each digest. The tool below looks only at this run's log directories, prefers stock images and refuses to change a tag that points elsewhere. Without `--publish` it reports readiness and creates no tags. Publication requires every task in the selected set. The known base digest binds these checks to this host's original local build.

    python -B eval/test_swe_images.py
    python -B eval/freeze_images.py --root eval/_local --task-set swe100 --fixes /path/to/approved-fixes.json
    python -B eval/freeze_images.py --root eval/_local --task-set swe100 --fixes /path/to/approved-fixes.json --publish /path/to/images.json

Use the dedicated SWE environment for these commands. The fixes file is a reviewed mapping from unavailable stock image names to local build evidence. Each entry includes the private `source` and SHA256 `id`, the `recipe` directory relative to the root, `build_log` and `check_log` paths relative to `solver-dry-run`, and nonempty `deviation` and `checks` summaries. The log must identify the same built and inspected digest and a successful inspection. For example, the Pylint 7277 worker made pip 24.3.1 available only to the installer and removed it in the same layer. Runtime pip remained 26.0.1. The inspection checked the pinned Git parent, absence of future history, import from the original source and pip dependencies. Solver probes, failed installs and images with unresolved package conflicts are excluded.

Select the manifest with `serving.evaluate --swe-images /path/to/images.json` or `eval/swe.py prepare swe100 --image-manifest /path/to/images.json`. Use an absolute path when starting a server from a snapshot. Selected evidence is saved with the run and the digests are checked again before each phase. The agent still receives only the instance ID, problem statement and image name. The open bridge network, harness, task list, tests and scoring remain unchanged. Publish the actual recipe deviations alongside results.

Image gate estimate 0.16 agent h. Implementation and initial checks took about 0.10 h, including six passing CPU tests, stock SWE10 dataset equality and a local alias and digest check on the original easy Requests image. These checks ran without an agent or verifier.

The optional collection prefers existing stock tags. An approved replacement for an existing build also requires a `failed_stock_log` from a separate local import probe. Its first line must identify the exact stock tag and SHA256. The probe must identify a failed module import and exit with status one. This matters for the 2022.06 xarray environment, where the stock installer returned success but distributed failed to import after the pinned Dask downgrade. Keep the stock build recipe, failed imports and log digest in the candidate manifest. A failure entry without a replacement blocks publication. The stock images stay addressable under their original tags. No recipe change may alter the task statement, verifier tests or scoring.
