# Inkling 2 Mini vLLM integration

These results use a **random stand-in** with a TP4 output projection, a small printable alphabet and a single-message chat grammar. They do not measure Inkling accuracy or performance. The launcher serves it under a separate name, `thinkingmachines/Inkling-2-Mini-standin`. Removing `--standin` selects the real text generator and checkpoint.

## Run the tests

Use the checkout's `python_env`. Set `TTI` to a private scratch directory **outside** the repository. Put the unmodified tt-inference-server checkout at commit `024254b3abed6b4e428c56d08ef9e5f17a483182` in `$TTI/tt-inference-server`, and its separate pytest environment in `$TTI/tti-env` (pytest 9.2.0, pytest-asyncio 1.5.0, requests 2.34.2, PyJWT 2.15.1). Pytest also searches the output directory's ancestors for conftest files. Keep it outside tt-metal to avoid unrelated device fixtures.

```sh
D=models/autoports/thinkingmachines_inkling_2_mini
PKG=models.autoports.thinkingmachines_inkling_2_mini.serving
python_env/bin/python -m "$PKG.check_contract"
python_env/bin/python "$D/tools/job.py" --timeout 1200 --idle 300 -- \
  env INKLING_LOCAL="$TTI" "$PWD/python_env/bin/python" -m "$PKG.verify" \
  --standin --tti "$TTI" --context 4096 --pool 65536
```

The run uses the pinned plugin and vLLM stack, mesh P300x2, FABRIC_1D, 16 slots, 128-token pages, 2,048-token chunk budget, prefix caching and host sampling for every decode step. The TT plugin reserved 528 blocks. The launcher creates local scheduler metadata for 48 layer applications. The config class resolves a 200,058-token vocabulary. Tokenizer, special tokens, generation config and chat template are links to the checkpoint. The server uses the upstream Inkling reasoning and tool parsers. The test fixture sets `reasoning_effort=none`. The CPU check covers resumed prefixes with row movement, a missing-prefix negative control, inactive rows, and a synthetic JSON tool call.

## Commit record

| Commit | Estimate (agent h) | Actual (h) | Result |
|---|---:|---:|---|
| 9ce8141f889 | 0.25 | 0.11 | Server failed during initial architecture inspection. All 22 blocked. A TT-prefixed override alone did not register the bare name. |
| 9c0042dbe62 | 0.10 | 0.04 | Bare override registered both names in API and EngineCore. First run served /v1/models, then pytest picked up tt-metal conftest. Isolating the report directory enabled all 22 tests. 18 passed and 4 failed in 5.71 seconds. |

The full report is under `$TTI/tti/1797607863247710178/parameter_report_vllm_chat_completions.json` for this run. The wrapper returned failure. The API process returned zero and the boards were released. The vLLM shutdown log reported a forced worker stop at its default zero-second timeout.

| Cases on 9c0042dbe62 | Passed | Failed |
|---|---:|---:|
| n = 2, 3 | 2 | 0 |
| max_tokens = 5, 10 | 2 | 0 |
| stop = Stop and END/DONE | 2 | 0 |
| Single and 32-way seed checks | 2 | 0 |
| Verbatim echo | 0 | 1 |
| logprobs | 1 | 0 |
| Repeatability at temperature 0, top_k 1 and top_p 0.01 | 3 | 0 |
| presence_penalty, all prompts | 3 | 0 |
| frequency_penalty, all prompts | 3 | 0 |
| repetition_penalty, all prompts | 0 | 3 |

Echo is a real coherence failure. Random weights emitted a string starting with `xI<^^4brE)`, without reproducing the sentence. The other three failures are the strict increase in unique-word ratio. Each output was one non-whitespace word, so the ratio stayed at 1.0000 on every seed. The paired draws at seed 1 show that repetition penalty changed each sample.

| Prompt | Baseline | With repetition penalty 1.5 |
|---|---|---|
| repeat_trap | `xI<^^4brE)` | `xI<^wkG5En` |
| natural_repetition | `xI<^^4b` | `xI<^wkG` |
| semantic_repetition | `xI<^^` | `xI<^w` |

No tests were waived. Real weights need a separate full suite.
