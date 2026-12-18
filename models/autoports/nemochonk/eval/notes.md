# NemoChonk Nano evaluation

## Reference and recipe

Mistral has not published GPQA Diamond or SWE-bench Verified scores for the pinned NemoChonk Nano checkpoint. The pinned model card displays Max-effort Artificial Analysis results, including HLE-Diamond and SWE-Atlas-QnA-AA. The Hub metadata has no structured model index and the revision has no appendix artifacts. The release announcement and model documentation provide no matching results. Mistral's upstream serving repository lists GSM8K and AIME scores. No benchmark-specific prompts, grading, caps, step limits, timeouts, task lists, or SWE network policy were published for either requested benchmark. Leave the card comparison blank for both benchmarks. [Pinned model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) · [Hub revision metadata](https://huggingface.co/api/models/mistralai/NemoChonk-Nano-95B-A7B-Preview/revision/734979ee6f2e51b194a223139ce58b00f7a6dde2) · [Release announcement](https://mistral.ai/news/mistral-5/) · [Model documentation](https://docs.mistral.ai/models/mistral-5-nano) · [Upstream reference results](https://github.com/mistral/Mistral5-NemoChonk-Preview#reference-results)

Both harnesses request Max reasoning, temperature 1.0, top-p 1.0, and min-p 0.005. This uses the model card's public sampling recipe and the reasoning effort used in its main benchmark tables. Top-k is omitted and resolves to the server default. The run manifest records the harness recipe and copies the supplied server configuration. Keep the server configuration and backend commit fixed while comparing results. Verify the served tokenizer applies `max` and that the parser preserves separate reasoning and content. Measure the actual host-sampled step share with this recipe.

| Benchmark | Local setup | Card score |
| --- | --- | --- |
| GPQA-10 / GPQA-198 | One zero-shot chat request per problem, seeded option shuffle, strict final answer letter, 65,536 output-token cap, 120 s inactivity timeout | — |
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

CPU checks validated all 198 GPQA rows and difficulty counts, the ten fixed sample IDs, all five SWE selections and their difficulty metadata, and the separation of agent data from verifier data. A local HTTP fixture exercised GPQA streaming, answer extraction, cache and preemption counters, and SWE native tool-call serialization, response logging, verdict audit and score calculation. Device serving, Docker image builds, the verifier inside a real container, and real benchmark scores or timings remain pending.
