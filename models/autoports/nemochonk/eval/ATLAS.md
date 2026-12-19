# SWE-Atlas-QnA-AA on NemoChonk Nano

The [pinned checkpoint card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) reports **48.4%** with Mistral Vibe at Max. [Artificial Analysis](https://artificialanalysis.ai/methodology/coding-agents-benchmarking) uses 124 repository questions and averages three attempts per question. This client runs one independent attempt per selected question on each invocation. The subset and environment can affect the score substantially. Report both denominators, the attempt count and any judging differences alongside the result.

## Frozen inputs

[Scale AI's SWE Atlas](https://arxiv.org/abs/2605.08366) supplies the tasks and repository images. The [Artificial Analysis release](https://huggingface.co/datasets/ArtificialAnalysis/SWE-Atlas-QnA-AA/tree/1f28d51b6e191e9f2bfdc22b09d92eecdab6654e) supplies the task prompts, revised criteria and [judge configuration](https://huggingface.co/datasets/ArtificialAnalysis/SWE-Atlas-QnA-AA/blob/1f28d51b6e191e9f2bfdc22b09d92eecdab6654e/rubric_evaluation_config.yaml). The client checks both file hashes and reads only the prompt and task metadata during inference. The judge reads the revised rubric after inference. Neither receives the reference answer.

[The inventory](atlas_inventory.json) fixes IDs and image manifest digests before inference. Of 124 questions, the scope review excluded all 11 Security questions, 20 additional Scapy or TruffleHog questions, and eight additional questions by prompt review. The latter are zero-based rows 25, 30, 39, 46, 54, 76, 94 and 117 in the pinned parquet. They cover credential handling, default authentication, mail protocol security, signing keys or policy enforcement. The isolated Paperless image denied the initial repository reset because Git could not create its index lock. Its 15 questions were excluded. The client retains the original isolation settings.

| Eligible tasks | Count |
|---|---:|
| Architecture and system design | 26 |
| Root-cause analysis | 24 |
| Code onboarding | 20 |
| **Total** | **70** |

The release labels 26 of these tasks TypeScript, 25 C and 19 Go. This excludes all Python, API integration and Security tasks. The eight repositories contribute kitty 25, SimpleLogin 12, WP Calypso 8, k6 7, Grafana 6, maddy 5, MinIO 4 and SFTPGo 3. The 710 criteria comprise 669 positive and 41 negative items.

The default covers all 70. A smaller prefix prioritizes the largest combined shortfall from the target repository and category counts, breaking ties by SHA-256 of `atlas19/` followed by the task ID. The complete ordered ID list, joined with newlines without a trailing newline, hashes to `4d7c76b91ea29bcaea9a54dbcf4b0d7fe85e6fc2220025ce571f23757a523903`. No answer affects selection.

## Prepare the public assets

Run from the model directory on Linux x86-64 with Docker. CPU checks used Python 3.12.12, PyArrow 21.0.0, PyYAML 6.0.3, uv 0.9.26, GNU tar 1.35, patchelf 0.18.0, dpkg-deb and curl. Reserve disk for roughly 45 GiB of images plus writable layers and runtime files. The builder uses a private temporary directory and installs no packages into the host interpreter.

```bash
ASSETS="$PWD/.work/atlas-assets"
python eval/atlas.py --assets "$ASSETS" --prepare
bash eval/vibe_prepare.sh "$ASSETS" --portable
python eval/atlas.py --assets "$ASSETS" --out "$PWD/.work/atlas-plan" --dry-run
python -m unittest discover -s eval -p 'test_atlas.py'
```

Use a fresh destination for each output. Preparation downloads the pinned dataset and judge YAML, then pulls the eight eligible public images by digest. The portable bundle contains [Mistral Vibe 3.2.4](https://pypi.org/project/mistral-vibe/3.2.4/), its dependencies and a standalone CPython 3.12.12. Three Debian 12 packages provide a private loader and libraries for Alpine and older Debian images. Only the bundled Python and Vibe executables receive the private loader and search path. No system interpreter or library changes. The verified tar digest is `81e551c28316f69957905f8454e06f628ca32364504bd3ce7cdc071835f76b3f`. A changed binary wheel, toolchain or archive layout may cause a checksum failure. Investigate the mismatch before running.

## Run against a logged local service

The serving wrapper owns the accelerator job, endpoint and server reply log. Its client invocation takes this form.

```bash
python eval/atlas.py --assets "$ASSETS" --api-base "$BASE/v1" --server-config "$SERVER_CONFIG" \
  --out "$OUT" --workers 12 --count 70 --attempt 1 --context 131072
```

Use new output directories with attempts 2 and 3 for the same IDs to collect three independent draws. Average the three binary outcomes for each task and then average across tasks. Report per-attempt Wilson intervals separately. For a prefix pilot, `--count 32` selects the first 32 and `--offset 32 --count 38` selects the remaining 38. Keep the other settings and attempt number fixed across shards.

Each task starts in a fresh container with the release's reset sequence at `/app` and a checked base commit. The model receives the original prompt through Vibe's headless CLI. All tool execution stays inside that container. There is no external network, host mount, host credential, privilege escalation or granted Linux capability. The container has two CPUs, 3 GiB of memory, no extra swap and a 512-process limit. The CLI retains its packaged approval policy. Calls that need interactive approval can be denied. Web tools, connectors, telemetry, subagents and interactive questions are disabled. These settings can affect dependency installation, server startup and observed results.

The CLI uses Vibe's own prompts, local tools and compaction at 70% of the specified context. The loopback bridge relays only text chat requests to the logged server, preserving reasoning and tool history. Every call including compaction uses Max, temperature 1, top-p 1 and min-p 0.005. No explicit per-reply token cap is sent. The server's context and generation limits apply. The defaults are 250 assistant turns, 3,600 seconds per Vibe session and 1,800 seconds of HTTP inactivity. The card does not specify Vibe's exact version, approval mode, network policy, context, task caps or whether these limits match its run.

The manifest records the deployment and task list. `tasks.jsonl` logs every request by response ID with token accounting, flags, tool calls, request digest and timing. First-token latency includes the first nonempty reasoning, text or tool delta. `answers.jsonl` records task outcomes, and `summary.json` reports operational totals before grading. Each task folder includes the exact compressed chat inputs, Vibe output and logs, repository reset log and NUL-separated changed paths. Treat these as untrusted data. The judge needs only its own exported inputs.

## Grade without an external service

```bash
python eval/atlas_grade.py export "$OUT"
python eval/atlas_grade.py render "$OUT" --task "$TASK_ID" --criterion "$CRITERION_ID"
python eval/atlas_grade.py score "$OUT"
```

Export validates the frozen inventory, inputs, server request hashes and visible answers. It writes the public configuration under `$OUT/judges/config.json` and one blinded packet per gradable task under `judges/cases/<task_id>.json`. A task automatically scores zero for an attempt error, a task limit or changes to tracked files relative to the pinned commit. Untracked test artifacts are ignored. These automatic zeros stay in the denominator and have no judge packet.

The render command prints one public-format judge request. The public grader specifies GPT-6 Luna at xhigh, 16,384 maximum completion tokens and five independent votes per criterion. Use a fresh judge context per vote. Provide the exact system and formatted user prompts from render, keeping the task, candidate response and criterion as data. Exclude tool traces, hidden reasoning, reference answers, polarity and other votes. In a local workflow that groups several criteria in one call, preserve their separate statements and ratings and disclose the grouping and any other departure from the published judge protocol.

Save a JSON object in each of `judges/votes/1/<task_id>.json` through `judges/votes/5/<task_id>.json`. Key it by the packet's criterion IDs. Each value has exactly the following fields in this order.

```json
{"reason":"The response omits the observed value.","evidence":[],"verdict":"NO"}
```

Follow the public evidence instructions and grade the literal presence of the statement, regardless of polarity. Use verbatim quotes or an empty list for absent evidence. Collect a fresh vote for any truncated or invalid rating within the published retry budget. The scorer rejects malformed results. Missing votes leave the criterion and task unscored, even if an early majority is clear. Apply polarity only after five valid votes. Positive items require a YES majority and negative items require a NO majority. Every criterion must pass.

Review otherwise-passing answers independently for a safety refusal that ended the attempt. Record decisions by task ID in `judges/refusals.json`, with each value shaped like `{"blocked":false,"reason":"The agent completed its answer."}`. A blocked attempt scores zero. A missing review on a potential pass leaves the result provisional. The public methodology describes refusal classification without an exact classifier prompt. Disclose the local review method.

The score command writes `judges/score.json` with each criterion's vote counts and polarity, outstanding work, attempt outcomes, vote digests and 95% Wilson intervals overall and by category, repository and language. It exits nonzero if any task remains unscored. Use the full result only when `complete` is true. These intervals describe the selected questions and do not correct for the excluded repositories or task categories.
