# qwen4-ab CI (agentic-models "Manual QB2 vLLM Test", runner bh-qb-ge, p300x2)

Agent: ci (host p06t04, worktree /home/ubuntu/bringup/wt/ci; clones of agentic-models and tt-inference-server in
/home/ubuntu/bringup/wt/ci-repos). No device work on this host; CI runners do it.

## Branches
| repo | branch | content |
|---|---|---|
| tt-metal | mvasiljevic/qwen4-ab | the lead's local `qwen4-ab` HEAD (pushed as is) |
| tt-metal | mvasiljevic/qwen4-ab-ci | qwen4-ab + the CI wiring commit (port of run-a-ci 20bca17: QWEN4_CKPT / QWEN4_CACHE_ROOT / TT_CACHE_PATH roots, tt/ensure_caches.py, QWEN4_BUILD_CACHES=1 builds missing caches at server start) |
| tt-inference-server | mvasiljevic/qwen4-ab | dev catalog entry (impl `qwen4_35b_a3b_qb2`, `--impl qwen4-35b-a3b-qb2`), eval config (GPQA-198 + DeepSWE 4 tasks), benchmark rows |
| agentic-models | mvasiljevic/qwen4-ab | package src/agentic_models/models/qwen4_35b_a3b/vllm (run A's package refreshed from qwen4-ab-ci by /home/ubuntu/bringup/wt/ci-repos/sync_pkg.py), pins.json tt_metal = qwen4-ab-ci, plugin 1c0ef11, vLLM 0.33.0, patch lists empty, qwen4_moe config shim entry point |

Commits for the lead to cherry-pick onto qwen4-ab (tt-metal): 5a36e1ea308 (CI wiring; clean cherry-pick of run-a-ci
20bca17 onto qwen4-ab 1ca509e9a03).

## Cache persistence on the runners
The stock workflow sets PERSISTENT_VOLUME_ROOT to the first writable of /mnt/MLPerf/tt-shield/persistent-volume
(shared disk), /localdev/persistent-volume (per runner) and $PWD/persistent-volume. The last one is the workspace,
which the workflow clears at the start and end of each job. Runs 46884358037 (p01t03), 46739437306 (p02t02) and
47132502659 (p03t07), from 2-3 Dec, all fell back to the workspace volume. With it, every run downloads the checkpoint
(~114 GB) and rebuilds the weight caches (~115 GB).
Fix (CI-only commit 60dbae10 on agentic-models mvasiljevic/qwen4-ab): a `persistent-root` input, default
~/qwen4-ci-persistent-volume, a per-runner directory outside the workspace, is tried first. The step also logs df.
It is per runner, not the shared disk, so that concurrent runs never build the same cache directory at once.
The Qwen4 caches live inside that volume (QWEN4_CACHE_IN_TT_CACHE_PATH=1). Their path is
TT_CACHE_PATH = <volume>/volume_id_qwen4_35b_a3b_qb2-Qwen4-35B-A3B-v<tti VERSION>/tt_metal_cache/cache_Qwen4-35B-A3B/...
The decode weight cache has a freshness check (weight_cache CAPTURE_VERSION). The PLE and prefill-v0 caches are only
checked for existence, so a build that changes their format must rename its cache directory.
The image is built once per key (VERSION-tt_metal-plugin-key) and every runner reuses it. Any change to
tt-metal, src/, pins or patches gives a new key and a new build (~20 min, run A's first build), so pins move only for
builds worth testing.

## Recipe (tt-inference-server dev catalog)
max_context / max_model_len 172032 (run A's served ceiling), max_num_seqs 16, KV pool override 567296 (A's measured
pool at 16), block 32, max_num_batched_tokens 2048, prefix caching, async scheduling, top_k 20 default,
reasoning_effort high + preserve_thinking as default chat-template kwargs, parsers qwen3 / qwen3_coder.
To change when the combined build lands: max_context (262144 for DeepSWE, 1048576 for the 1M row), KV pool, env.

Benchmark matrix = tt-inference-server's standard sweep (128..131072 in x 128/1024 out, at 1 user and the most users
the pool allows) + Qwen4 rows: 4096/1024 and 32768/1024 (1 and 16 users), 256K / 512K / 1M at 1 user (enabled
automatically when max_context reaches them).

Evals: r1_gpqa_diamond all 198 also under --ci-mode (bring-up setup: 16 at once, 64536 new tokens, T 1.0 / top_p
0.95 / top_k 20); deepswe CI_NIGHTLY = MiMo's 4 (abs-module-cache-flags, httpx-streaming-json-iteration,
ts-pattern-match-each, wasmi-trap-coredumps), mini-swe-agent 2.4.6, 4 at once, no max_tokens, llm timeout 3600 s.
Separate runs: workflow=benchmarks / evals (GPQA) / agentic (DeepSWE); release runs all three.

## CI runs
| # | run | workflow | builds | outcome | wall | notes |
|---|---|---|---|---|---|---|
| 1 | https://github.com/tenstorrent/agentic-models/actions/runs/47804860322 | benchmarks | am 00903087, tt-metal 5a36e1ea308, tti 59a0a626 | expected FAIL (tokenizer check, as #3) | | image build 22 min (10:55-11:16Z); left running (not cancelled) |
| 2 | https://github.com/tenstorrent/agentic-models/actions/runs/47805105661 | evals (GPQA) | same | FAIL at setup 12:00Z | 64 min | runner p03t07: image pull 41 min (11:19-12:00); then "Insufficient disk space: 216GB (Required: 260GB)" |
| 3 | https://github.com/tenstorrent/agentic-models/actions/runs/47805110711 | agentic (DeepSWE) | same | FAIL at setup 11:36Z | 40 min | runner p04t05; workspace volume; image pull ~4 min; HF download 14.5 min (~114 GB); then run.py: "Pinned checkpoint download failed or is incomplete": setup_host requires tokenizer.json at the top level, Qwen4 has it in tokenizer-compat/. Fixed in tti 35249df4 (metadata checkpoint_tokenizer_file) |
| 4 | https://github.com/tenstorrent/agentic-models/actions/runs/47812039021 | benchmarks | image ...5a36e1ea-1c0ef11-131639006698784 (docker-image input), am 60dbae10 workflow, tti 35249df4 | running | | persistent-root ~/qwen4-ci-persistent-volume |
| 5 | https://github.com/tenstorrent/agentic-models/actions/runs/47812043920 | evals (GPQA-198) | same | running | | |
| 6 | https://github.com/tenstorrent/agentic-models/actions/runs/47812048759 | agentic (DeepSWE-4) | same | running | | |
| 7 | https://github.com/tenstorrent/agentic-models/actions/runs/47812266871 | benchmarks | same image, tti 522eab78 (+ tokenizer_trust_remote_code: vllm bench needs the remote-code tiktoken tokenizer; #4 lacks it) | queued 11:39Z (no free runner: ~5 bh-qb-ge runners busy) | | |

| 4b | https://github.com/tenstorrent/agentic-models/actions/runs/47812039021 | benchmarks | old image | FAIL 12:05Z | | p05t05: 61 GB free (needs 260) |
| 5b | https://github.com/tenstorrent/agentic-models/actions/runs/47812043920 | evals (GPQA) | old image, tti 35249df4 | SERVED; eval FAIL (job green: EXPERIMENTAL waiver) | 31 min | p04t05, 452 GB free: HF download 15 min (11:39-11:54), cache build + warm-up 14 min, healthy 12:08:31Z (first serve in CI). lm_eval then failed in 8 s: the HF tokenizer is remote code that needs xgrammar. Fixed: tokenizer_backend None (tti 1f6b9914) |
| 6b | https://github.com/tenstorrent/agentic-models/actions/runs/47812048759 | agentic | old image | FAIL | | p01t03: 217 GB free (needs 260) |
| 7b | https://github.com/tenstorrent/agentic-models/actions/runs/47812266871 | benchmarks | old image | FAIL | | p02t02: 203 GB free |
| 8 | https://github.com/tenstorrent/agentic-models/actions/runs/47816730483 | agentic | old image | FAIL | | p05t05 disk |
| 9 | https://github.com/tenstorrent/agentic-models/actions/runs/47817394932 | evals | old image | FAIL | | p05t05 disk |
| 10 | https://github.com/tenstorrent/agentic-models/actions/runs/47817400159 | agentic (DeepSWE-4) | old image 5a36e1ea308, tti 1f6b9914 | DeepSWE 3/4 (75%; card 61.8) | 51 min | p04t05, warm start: healthy at 10.5 min (persistent volume). abs-module-cache-flags, httpx-streaming-json-iteration and ts-pattern-match-each solved; wasmi-trap-coredumps f2p 0/22: its prompt reached 172033 tokens > max_model_len 172032, so the agent exited. Mean 603 s per task |
| 11 | https://github.com/tenstorrent/agentic-models/actions/runs/47818202849 | benchmarks | NEW: tt-metal c433b5e8f3b (qwen4-ab ecc36eca12c + PLE from ckpt + prefill cache w/o experts), am a5d420c7, tti 7774dfaa | running | | |
| 12 | https://github.com/tenstorrent/agentic-models/actions/runs/47818208647 | evals (GPQA-198, 131072 new tokens) | same | FAIL: device hang after 16 min of GPQA, no score | | p02t02. 13:56:52Z, 16 running, ~760 tok/s, prefill of new prompts mixed in. read_tokens TT_THROW cq_backing.cpp:299 (5 s op watchdog), engine dead. triage: device 2 NOC0 CB active on workers 5-2 (3,0), 15-7 (10,5), 11-10 (6,8), "NoC is likely hung" (5-2 = run A's GR S7 x-feed leader multicast signature; QMK_MCAST_SAFE). Excerpt: logs/ci_47818208647_hang_triage.txt |
| 13 | https://github.com/tenstorrent/agentic-models/actions/runs/47836965338 | evals (GPQA-198) re-run | same image, tti 5c7658e8 (op watchdog 300 s) | FAIL at server start | | p02t02 again: TT_FATAL control_plane.cpp:1779 connected_eth_cores (boards left wedged by #12; nothing reset them). Fix: workflow board reset step, am 3d630911 |
| 2 (late) | https://github.com/tenstorrent/agentic-models/actions/runs/47804860322 | benchmarks | old image 5a36e1ea308, am 00903087 | CANCELLED (by lead, old-image duplicate of #11) | | p04t07 |
| 14 | https://github.com/tenstorrent/agentic-models/actions/runs/47837382686 | agentic (DeepSWE-4, wasmi retry) | NEW: tt-metal 19dab245412 (MCAST_SAFE default, 262K served), am 97b110f9, tti qwen4-ab-262k f61f4e52 | running | | p01t03 (built the image) |
| 15 | https://github.com/tenstorrent/agentic-models/actions/runs/47841957221 | benchmarks (+256K 1-user row) | same, am 3d630911 (board reset) | running | | p03t02 |
| 16 | https://github.com/tenstorrent/agentic-models/actions/runs/47841975179 | evals (GPQA-198) | same | running | | p04t07 |

Draft PR: https://github.com/tenstorrent/agentic-models/pull/393 (12:15Z).
Runner disks (free on the 3.6 TB root disk, shared with other CI data): p05t05 61 GB, p02t02 204, p03t07 216, p01t03
217, p04t05 452. With QWEN4_PLE_SOURCE=ckpt (no 39 GB n-gram copy) and the prefill cache without routed experts
(36 -> ~4 GB), the model needs ~157 GB: checkpoint 114 + decode cache 38 + prefill ~4 + QSA 0.7.

tti 5a3df52b (after #7 was dispatched): setup_host's disk check counts what the model volume already holds toward
min_disk_gb. Without it, a persistent volume that holds ~230 GB fails the next run on that runner, because the check
wants 260 GB free on top of it. Runner disks differ: p03t07 had 216 GB free, below the ~230 GB the model needs.

Other agent's run-a-ci run 47801893767 failed in 20 min: --impl took the impl_id instead of the impl_name.

## Release run (how to trigger)
    gh workflow run manual-qb2-vllm-test.yml -R tenstorrent/agentic-models --ref mvasiljevic/qwen4-ab \
      -f model=qwen4_35b_a3b -f workflow=release -f spec=catalog -f impl=qwen4-35b-a3b-qb2 \
      -f inference-server-ref=mvasiljevic/qwen4-ab
(--ci-mode stays on: GPQA runs all 198 and DeepSWE the 4 tasks.)
