# Logged server checks and reporting

All times UTC on 2026-12-18. The device owner ran the server jobs through
the snapshot queue. CPU checks use the pinned environment and avoid device
discovery. These are diagnostic results, separate from the eval scores.

| Work | Estimated agent hours | Actual agent hours |
| --- | ---: | ---: |
| Multi-user prompt snapshots and HTTP checks | 0.3 | 0.12 |
| Streaming sweep and logged eval launcher | 0.25 | 0.10 |
| Short SWE environment and image checks | 0.25 | 0.06 plus background builds |
| API parameter suite and Mistral compatibility | 0.25 | 0.11 |
| Served-speed accounting and CPU tests | 0.15 | 0.06 |

## Correctness checks

At 315204842d concurrent sampled output diverged from solo at token 6.
B16 output matched the compact GDP B1 path at 128/128 positions and
differed from the original B1 path at 128/128. Using compact GDP throughout
gave matching solo and concurrent streams at cb880ed495. Four clients
covered simultaneous and staggered greedy and seeded min-p generation.
All five FP32 first-token comparisons passed. Of 137 decode calls, 22
used host sampling, 98 reused device state and five only updated pages.
Two prefill rows resumed after a nonzero number of prompt tokens.
This short probe does not establish stability on long agent sessions.

The first chat request at 52448ca894 failed with HTTP 400. vLLM 0.32.0
omits the mandatory force_tool_names argument of the installed
mistral-common. The launcher's in-process bridge adapts the signature
and skips the implicit Lark grammar for plain text and non-strict auto
tools. Explicit schemas, regex, grammars, named and required choices,
strict functions and restrictions on parallel tools keep their parser
path. No installed package or underlying tokenizer is changed.

At e0ee886e95 the max-effort stream worked, but the plain probe requested
unsupported effort none. The checkpoint's Tekken V15 config accepts low,
high and max. Omitting the field selects high. The smoke and API suite
therefore use low where short answers are needed. GPQA and SWE use max.

At a64c5c42ad the server returned a correct streamed answer to 23 × 37,
with reasoning separated from the answer, 171 nonempty chunks and a
byte-identical recording. The native bash tool generated a nine-character
ID and parsed arguments. JSON Schema returned exactly the requested code.

| Request | Host sampling calls | Decode calls |
| --- | ---: | ---: |
| Max, card sampling | 0 | 189 |
| Low, plain greedy | 0 | 23 |
| Low, automatic tool selection | 0 | 25 |
| Low, strict JSON schema | 110 | 110 |

## CPU reproduction

Run in the tt-metal checkout. The tokenizer probe disables the plugin and
blocks device API imports before loading vLLM. The final command reads
checkpoint headers and prints parameter counts, ceilings and floor bounds.

```sh
python -B -m models.autoports.nemochonk.serving.check_chat
python -B -m unittest models.autoports.nemochonk.serving.test_sweep models.autoports.nemochonk.serving.test_grading
python -B -m models.autoports.nemochonk.serving.grading
```

The six sweep and grading tests passed. The pinned parser accepted all
explicit constraints, and max-effort prompts encoded identically before
and after installing the bridge, both with and without tools.

For a measured run add `--input /path/to/sweep.jsonl`. Each JSON line
contains one group of repeated measurements. Only one user with a warm
server, 128 input and 128 output tokens gets a tier. For exact short-prompt
DRAM accounting add `--routes /path/to/routes.pt`, a tensor containing
the actual prefill selections shaped [repeats, prompt length, 28, 10].
An expert is counted once per layer touched by that prompt. The maximum
of the FPU and DRAM times is taken separately per repeat. One B1 decode
DRAM step is then added. Without routes the helper prints the lower and
maximum-union bounds. The exact TTFT floor is reported only when a real
route union is available or FPU time dominates the full expert read.
The model in floors.py assumes BFP8_B routed weights, BF16 cache, HiFi4
and 110 cores at 1.35 GHz. Check those assumptions on the final stack.

The pinned text checkpoint contains 95,192,439,007 parameters after
unpacking MXFP4. This excludes encoder, MTP and quantization scales.
The 10 out of 512 active experts per layer give 6,759,733,471 active
parameters including the embedding table. Reading only the selected
embedding row gives 5,954,430,175 parameters read per B1 step. The
tt-inference-server convention uses 2 bytes each over 4 × 560 GB/s for
188.0952 tokens/s and one complete weight read for 84.99325 ms TTFT.
FUNCTIONAL requires at least 18.8095 tokens/s and at most 849.9325 ms.
COMPLETE requires at least 94.0476 tokens/s and at most 169.9865 ms.
Tier checks use unrounded values. The physical DRAM floor uses each
chip's actual placement and 512 GB/s separately.

## API suite

The dedicated Python 3.12 environment uses pytest 9.2.0, pytest-asyncio
1.5.0, requests 2.34.2 and PyJWT 2.15.1. Install these under api-venv
next to a tt-inference-server checkout pinned at
560d03fc50f80b6ddbe7870872edc37c89c18bbf in eval/_local. The following
collected all 22 tests without starting a server.

```sh
local_dir="$PWD/models/autoports/nemochonk/eval/_local"
python -B -m models.autoports.nemochonk.serving.check_api "$local_dir" --collect
```

For live tests queue serving.check_api with that absolute directory and
the selected server flags, omitting --collect. Check the per-test report
parameter_report_vllm_chat_completions.json against replies/*.body and
server.json. This model offers no reasoning disable option. Inspect
truncated responses that spent the entire cap on reasoning. Keep every
failure in the report and include a direct test of the same parameter.

## SWE smoke

The separate SWE Python 3.12 environment used the pins in
eval/requirements-swe.txt, including mini-SWE-agent 2.4.6 and SWE-bench
4.1.0. The agent dataset exposed only instance ID, problem and image
name. Docker started with no matching local images. The stock builder
made sweb.eval.x86_64.psf__requests-1142:nemochonk-swebench-4.1.0.
In a separate smoke-only output directory, the verifier applied an
unrelated text-file patch and completed the instance in 18.79 s. The five
graded PASS_TO_PASS tests passed, and the lone FAIL_TO_PASS test stayed
unresolved as expected. Twenty-one ungraded historical tests produced a
strict keyword error. No environment changes were made to suppress them.
No agent score is implied.
