# Terminal-Bench 4.1 offline subset

This is a local evaluation with objective tests. The [release](https://github.com/harbor-framework/terminal-bench/releases/tag/v4.1.0) contains 66 tasks. The [Hugging Face dataset card](https://huggingface.co/datasets/harborframework/terminal-bench) identifies that GitHub repository as the primary source and v4.1.0 as the corresponding mirror tag. Use benchmark data for evaluation only. Keep the canary, notices and licenses. Keep tasks, trajectories, outputs and reference solutions out of training corpora.

## Selection

The frozen subset includes 21 of 66 tasks across five categories. All 21 reference solutions scored 1, and all 21 unchanged submissions scored 0. The official WDM reference script uses a precomputed design. The verifier still evaluated the submitted design. Of the 45 exclusions, two followed unsuccessful positive controls. The React solution exits when Vitest finds no tests, and the sound-change solution failed during staging with a permission error.

| Category | Tasks |
| --- | ---: |
| Software | 7 |
| Machine learning | 4 |
| Science | 4 |
| Hardware | 3 |
| Operations | 3 |

`terminal.json` records the source revision, the complete inclusion and exclusion ledger, content digests, run order, resources and exact Docker IDs. We selected every eligible task before model calls and ordered them by the ascending SHA-256 digest of UTF-8 `terminal-4.1/<task-name>`. Eligible tasks have text-accessible instructions and resources, one CPU agent container, an independent verifier, local artifact transfer and an offline path to completion. The official solution must score 1 and an unchanged container must score 0. The ledger records control wall times and gives reasons for additional exclusions, including scope, resource and compatibility limits. Task count and mix therefore depend on the available environment. This sample cannot estimate the full benchmark without selection bias.

For a rough breakdown of effort we group the upstream `expert_time_estimate_hours` into short (at most 3 hours), medium (over 3 and at most 6) and long (over 6). The selection includes 6 short, 7 medium and 8 long tasks. These are local groups. We report the upstream category separately. Rates include all selected tasks, including infrastructure errors as failures. A 95% Wilson interval describes binomial sampling uncertainty only.

## Reproduction

Use Python 3.12 and a Linux x86-64 Docker host. Prepare the shared pinned Mistral Vibe runtime with `bash eval/vibe_prepare.sh "$ASSETS" --portable`. For the original run use the exact image IDs and task files from the manifest. On a fresh machine prepare the inputs and run the controls before any model calls.

```bash
python eval/terminal_prepare.py --out "$BUILD"
python eval/terminal.py --dataset "$BUILD/tasks" --rebuilt-images "$BUILD/terminal_images.json" \
  --assets "$ASSETS" --portable --workers 10 --context 131072 --max-turns 250 --time-limit 3600 \
  --api-base "$API_BASE" --model "$NAME" --server-config "$SERVER_CONFIG" --out "$OUT"
```

Use fresh output paths and a loopback HTTP endpoint ending in `/v1`. Add `--dry-run` to check model-free dependencies. With the original local images omit `--rebuilt-images`. The rebuild checks the Git blobs and each task's full content digest. Both Docker build contexts and Dockerfiles are unchanged. Preparation uses the network to download the release, base images and dependencies. Base image digests and dependency lockfiles come from upstream. External package repositories can change or disappear. A fresh build will generally have different image IDs. Its inventory must include the same source digest and both successful controls. The exact resolved IDs are saved in each run manifest.

## Protocol and differences from published scores

The [pinned Nano card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) gives 25.8% with Mistral Vibe Max and 32.8% in its Intelligence Index table. The card does not establish an identical task sample, harness version, number of attempts or time budget for these runs. Compare descriptively only.

* One attempt per task. The local relay uses Vibe 3.2.4, maximum thinking, temperature and top-p of 1.0, min-p of 0.005 and the served context limit. The default is 131072 tokens and automatic compaction at 70%. No images, web tools, external agents or human interaction. See the companion Vibe bridge for exact tool and context settings. The original instruction is preserved, including its eight-hour allowance. Local defaults cap Vibe at 250 turns or one hour. The HTTP socket timeout defaults to 1800 seconds. Capture the actual flags from `manifest.json`.
* Docker builds use no user credentials. Runtime containers have no network beyond loopback, bind mounts, host devices or privileges. Only the Python host relay contacts the local model. The agent drops all Linux capabilities. The separate verifier has only the capabilities needed to manage private test files and worker identities. The pretrain-shard-corruption containers use hostname `localhost` so torch.distributed can resolve a single-machine rendezvous without DNS or external networking. Agent and verifier use the upstream CPU and RAM limits, no swap and a 512-process limit. The local runner reserves 20 GiB of host RAM and 600 GiB of disk when admitting tasks. Concurrency may fall below the requested worker count. There is no per-container writable disk quota.
* Only declared artifacts cross from the stopped agent to the fresh verifier. The wrapper accepts regular files and directories, up to 10,000 entries per path and a combined 256 MiB archive budget. It rejects links, devices and special modes and never extracts candidate data on the host. It executes the original `/tests/test.sh` with its original timeout. A pass requires exit status zero and a binary reward of 1. A nonzero exit of 1 with an explicit zero reward is a test failure. Other exit codes or missing or inconsistent rewards are infrastructure errors. Failed controls exclude a task before the run. There are no model retries, patched tests or substituted rewards.
* In positive controls only, `fin-saccr-rwa` preinstalls openpyxl 3.1.5 and `roy-polymorph-cn` primes the uv environment with the exact package versions requested by its solution. See `terminal_prepare.py`. All scored agents and all verifiers use the original images. Agent package downloads and external fix retrieval cannot succeed because the containers have no external network.
* `tasks.jsonl` records each served request and response ID for joining with the server reply log, tool calls, flags and usage. `answers.jsonl` records each task, verified reward, artifact digests, elapsed time and errors. Each task directory holds the Vibe and verifier logs and compressed loopback requests. `summary.json` reports rates and intervals by group, raw verifier passes, failures, token counts and elapsed time. Review flagged calls alongside the reply log.
