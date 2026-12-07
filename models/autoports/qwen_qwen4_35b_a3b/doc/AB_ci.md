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
the pool allows) + Qwen4 rows: 4096/1024 and 32768/1024 (1 and 16 users), and 256K / 512K / 1M with 1024 output
tokens so each also measures decode at that context (input = window - 1024 - 128 template: 260992 / 523136 / 1047424;
tti 01028510 qwen4-ab, 5c982eb7 -262k, 9d11abe0 -profiles, 928b48cb -deepswe-full). Each is kept by max_context
(checked with build_benchmark_config, MODEL_SPECS_ENV=dev): the 16-seat 262K profile (pool 589824) runs 256K at
1 and 2 users; the 1M profile runs 256K, 512K and 1M at 1 user. No extra concurrency rows: 1 user and the most
the pool fits is what we report (the 1-32 user curve was dropped).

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
| 11 | https://github.com/tenstorrent/agentic-models/actions/runs/47818202849 | benchmarks | tt-metal c433b5e8f3b, am a5d420c7, tti 7774dfaa | PASS. 128/128 c1: TTFT 448 ms, 82.7 t/s/u, 64.5 tok/s (16-seat server, no buckets; local 153). 1-user decode 65-72 t/s/u from 128 to 131K ctx; served prefill 1550-3000 tok/s (32K 10.8 s, 131K 84.5 s; max_num_batched_tokens 2048); c16 prefill-heavy rows TPOT 160-760 ms | | p03t07. Full table: artifact reports_output/benchmarks. Perf row (tti e589a52a): theoretical 31 ms / 337 t/s/u (bf16, #5626, ~560 GB/s) -> functional 308 ms / 33.7, complete 62 / 168.5: TTFT misses functional. Superseded 12-07: 512 GB/s roofline, see Perf targets |
| 12 | https://github.com/tenstorrent/agentic-models/actions/runs/47818208647 | evals (GPQA-198, 131072 new tokens) | same | FAIL: device hang after 16 min of GPQA, no score | | p02t02. 13:56:52Z, 16 running, ~760 tok/s, prefill of new prompts mixed in. read_tokens TT_THROW cq_backing.cpp:299 (5 s op watchdog), engine dead. triage: device 2 NOC0 CB active on workers 5-2 (3,0), 15-7 (10,5), 11-10 (6,8), "NoC is likely hung" (5-2 = run A's GR S7 x-feed leader multicast signature; QMK_MCAST_SAFE). Excerpt: logs/ci_47818208647_hang_triage.txt |
| 13 | https://github.com/tenstorrent/agentic-models/actions/runs/47836965338 | evals (GPQA-198) re-run | same image, tti 5c7658e8 (op watchdog 300 s) | FAIL at server start | | p02t02 again: TT_FATAL control_plane.cpp:1779 connected_eth_cores (boards left wedged by #12; nothing reset them). Fix: workflow board reset step, am 3d630911 |
| 2 (late) | https://github.com/tenstorrent/agentic-models/actions/runs/47804860322 | benchmarks | old image 5a36e1ea308, am 00903087 | CANCELLED (by lead, old-image duplicate of #11) | | p04t07 |
| 14 | https://github.com/tenstorrent/agentic-models/actions/runs/47837382686 | agentic (DeepSWE-4, wasmi retry; the 262K DeepSWE-4) | NEW: tt-metal 19dab245412 (MCAST_SAFE default, 262K served), am 97b110f9, tti qwen4-ab-262k f61f4e52 | success | DeepSWE-4 3/4 = 75% (PASS vs 61.8): abs-module-cache-flags, httpx-streaming-json-iteration, ts-pattern-match-each solved; wasmi-trap-coredumps 0 (graded): after 44 min / 23.7M input tokens the agent's prompt reached 262145 > 262144 (ContextWindowExceededError, model-side, not infra). Prefix cache hit 96-98% of input tokens per task; 44.5 min wall | p01t03 (built the image) |
| 15 | https://github.com/tenstorrent/agentic-models/actions/runs/47841957221 | benchmarks (+256K 1-user row) | same, am 3d630911 | FAIL: setup_host RAM 109 < 128 GB (before min_ram_gb 96) | | p03t02 |
| 16 | https://github.com/tenstorrent/agentic-models/actions/runs/47841975179 | evals (GPQA-198) | same | FAIL in the runner job-started hook (reset.sh cancelled after 15 s; runner-side abort) | | p04t07, first job after the cancel of #2 |
| 17 | https://github.com/tenstorrent/agentic-models/actions/runs/47843312999 | evals (GPQA-198) | same | CANCELLED by me: landed on wedged p02t02 | | |
| 18 | https://github.com/tenstorrent/agentic-models/actions/runs/47844610834 | evals (GPQA-198) | same | CANCELLED by me: landed on p05t05 (not used) | | |
| 19 | https://github.com/tenstorrent/agentic-models/actions/runs/47844913586 | evals (GPQA-198) | same, am be6f0cd7 (host guard) | success | FIRST GREEN GPQA-198: 88.89% (176/198, 95% Wilson CI 83.8-92.5), card 86.9, must PASS, 16 at once, no hang (MCAST_SAFE); eval 74.5 min (15:03:49-16:18:17), 22.6 s mean per question; job 87 min | p04t05 |
| 20 | https://github.com/tenstorrent/agentic-models/actions/runs/47847381192 | benchmarks (262K spec, +256K row) | same image, am be6f0cd7, tti qwen4-ab-262k 91263657 | success (91 min) | 128/128 c1: TTFT 480.5 ms, TPOT 12.1 ms = 82.6 t/s/u (functional decode PASS, TTFT 1.55x the 310 ms functional bound; same as c433's 448 ms / 82.7). c16 128/1024 TPOT 18.1 ms (55 t/s/u, 687 tok/s). Served prefill now 4.5-5.1K tok/s (32K c1 TTFT 5.4 s, was 10.8 s; 128K 54.8 s). 256K (261888/128) c1: TTFT 133 s, TPOT 15.7 ms; c2: TTFT 192 s. 256K TTFT 133 s is NOT a release number: the 19dab245412 image predates the fused K/V gather default (QSA_PF_KVTILE=1, 83d66ed9901; gather 139 -> 3.0 ms per call at 262K); locally 223K with KVTILE on takes 82 s. Perf row measured updated from this run (tti 535a2294 / c5d3796b / 367206ba / 580c763e). NOT the release build | p03t02 |
| probe | https://github.com/tenstorrent/agentic-models/actions/runs/47845178397 | runner-label=qb2-120-p03t07 | | queued 7 min, cancelled: no per-host labels | | |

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
(--ci-mode stays on: GPQA runs all 198 and DeepSWE the 4 tasks.) This single-profile release keeps working as is.

Three-profile release (am 2c7e10c5, tti mvasiljevic/qwen4-ab-profiles 533eab4f; needs the next CI image: buckets series,
QWEN4_DECODE_ASYNC_READ, 8-bit n-gram table). One dispatch, a matrix of legs, each its own job on its own runner:
- leg 0, 16-seat 262K (qwen4-35b-a3b-qb2): benchmarks, then GPQA-198 (extra profile, same impl), then the 1M profile's
  benchmarks (512K / 1M rows); the benchmark rows are merged as before (merge step unchanged).
- leg 1, 8-seat agentic (qwen4-35b-a3b-qb2-agentic, 8 seats at 262K, QWEN4_DECODE_BUCKETS=auto, async read): DeepSWE-4
  at 4 trials at once.
- optional legs 2-4: DeepSWE-113 shards k/3 on the agentic profile, full evals, 8 trials at once.

    gh workflow run manual-qb2-vllm-test.yml -R tenstorrent/agentic-models --ref mvasiljevic/qwen4-ab \
      -f model=qwen4_35b_a3b -f spec=catalog -f inference-server-ref=mvasiljevic/qwen4-ab-profiles \
      -f workflow=benchmarks -f impl=qwen4-35b-a3b-qb2 \
      -f extra-profiles="qwen4-35b-a3b-qb2:evals qwen4-35b-a3b-qb2-1m:benchmarks" \
      -f parallel-profiles="qwen4-35b-a3b-qb2-agentic:agentic" \
      [-f docker-image=<new image>]
    # + the shards: parallel-profiles="qwen4-35b-a3b-qb2-agentic:agentic qwen4-35b-a3b-qb2-agentic:agentic@1/3
    #                qwen4-35b-a3b-qb2-agentic:agentic@2/3 qwen4-35b-a3b-qb2-agentic:agentic@3/3"

A parallel leg's impl shares the volume of the impl its id extends (symlink), so it downloads nothing on a host that
already holds the 16-seat volume. An unhealthy host re-dispatches only that leg, as a run of its own on the same image.
The agentic profile's KV pool (max_tokens_all_users_override and QWEN4_KV_POOL_TOKENS) is a PLACEHOLDER 589824 until
the buckets agent reports the measured 8@262144 pool.

Pre-release dry run on the new image (one dispatch: merge step, 1M print leg and the parallel-profiles wiring; the
old-image stubbed dry run 47858573975 was cancelled 12-07 and is not re-run on the old image):

    gh workflow run manual-qb2-vllm-test.yml -R tenstorrent/agentic-models --ref mvasiljevic/qwen4-ab \
      -f model=qwen4_35b_a3b -f spec=catalog -f inference-server-ref=mvasiljevic/qwen4-ab-profiles \
      -f workflow=benchmarks -f impl=qwen4-35b-a3b-qb2 -f only-benchmark-targets=true \
      -f extra-profiles="qwen4-35b-a3b-qb2-1m:print" -f parallel-profiles="qwen4-35b-a3b-qb2-agentic:agentic" \
      -f docker-image=<new image>

NOT YET VALIDATED IN CI: the merge step (ci/merge_profile_benchmarks.py, tested only locally) and the 1M leg
(extra profile qwen4-35b-a3b-qb2-1m). The old-image dry run 47858573975 and the new-image dry run 47879426152 were both
cancelled while queued (12-07, by the lead, to free runners). They get tested in a full release rehearsal on the final
image, with the real 1M profile instead of the print stub, once long1m's 1M server works. The parallel-legs wiring is
exercised by 47880267549 (3 legs).

Agentic-profile dry run alone (single leg, no new wiring needed):

    gh workflow run manual-qb2-vllm-test.yml -R tenstorrent/agentic-models --ref mvasiljevic/qwen4-ab \
      -f model=qwen4_35b_a3b -f spec=catalog -f inference-server-ref=mvasiljevic/qwen4-ab-profiles \
      -f workflow=agentic -f impl=qwen4-35b-a3b-qb2-agentic [-f docker-image=<new image>]

## min_ram_gb (to be measured)
min_ram_gb 96 (tti 6fa4d4eb / 91263657) was set from a host (p03t02 offers 109 GB), not from the model: UNMEASURED. The host-RAM sampler (am 7bdb4d3f: MemTotal - MemAvailable every 10 s, peak and start value printed when Run tests ends) first runs in the DeepSWE-113 shards (am 8a60630c; server + 8 agent/verifier containers, the heaviest load). Rule: min_ram_gb = ceil(1.15 x max over the shards of (peak - start)); above 109 GB p03t02 drops out until rebooted. Runs before 7bdb4d3f (#14, #19, benchmarks 47847381192) logged no RAM reading beyond setup_host's free RAM at start.

## Perf targets (perf row in tti model_performance_reference.json)
One gated point, 128/128 at 1 user (tti#5626 method). Roofline at 512 GB/s per chip, the nominal per-chip DRAM
bandwidth (QB2 hardware notes: 512 GB/s nominal, best sustained ~475-480). The other P300X2 rows use ~560 GB/s; this row
is deliberately not on that convention (user decision, 2026-12-07; tti qwen4-ab-profiles 7842b36f, also qwen4-ab b0a0d850,
-262k 7291a221, -deepswe-full 60cb73e3).
- decode: 1.66 GB per chip / 512 GB/s = 3.25 ms -> theoretical 308 t/s/u; TTFT: 17.3 GB per chip / 512 = 33.7 ms -> 34 ms.

| tier | TTFT | tok/s/user |
|---|---|---|
| theoretical | 34 ms | 308 |
| functional (10x TTFT, 10% decode) | <= 340 ms | >= 30.8 |
| complete (2x TTFT, 50% decode) | <= 68 ms | >= 154 |
| measured (target, tolerance 0.3; run 47847381192, 19dab245412, no buckets) | 480.5 ms | 82.6 |

Gaps: decode complete needs >= 154 t/s/u (local bk_final 169.3 at 1 user on the 16-seat server: would pass once CI
shows it); TTFT functional needs <= 340 ms (CI 480.5 ms; local 0.45 s on bk_final).

## Running in Shield (tt-shield "On dispatch")

Prepared, not run: we may not dispatch tt-shield; the user does. tti branch mvasiljevic/qwen4-ab-profiles 902e2aed.

What our side now provides (tti 902e2aed):
- Three serving profiles of the same code_path with distinct impl names, the pattern of qwen36_blackhole /
  qwen36_blackhole_vlm in tti workflows/model_spec.py (~line 373-390: same tt-metal code, distinct impl_id only so the
  profiles of one (model, device) do not collide): qwen4-35b-a3b-qb2 (default_impl, 16 seats, 262K),
  qwen4-35b-a3b-qb2-agentic (8 seats, 262K), qwen4-35b-a3b-qb2-1m (1 seat, 1M).
- Each carries only its part of the evals (spec metadata eval_config_variant -> EVAL_CONFIG_VARIANTS): 16-seat GPQA-198,
  agentic DeepSWE, 1M none. So no profile repeats GPQA; tests/workflows/test_eval_config_variants.py covers the split.
- .github/workflows/models-ci-config.json: Qwen/Qwen4-35B-A3B with three implementations (vLLM, P300X2, schedule
  release only; nightly would cost ~3 QB2 runner-hours x 3 every night, too much for 7 shared hosts). Valid against the
  schema (the "Validate Models CI Config" check, run locally). tt-shield's generate_ci_matrix.py (run locally on this
  config, schedule release) makes three leaves on P300X2 / bh-qb-ge, one job each (leaf_slug keeps impls apart).
- The specs are dev-catalog only; Shield runs run.py with --dev-mode (dev catalog) and determine_server_type.py with
  MODEL_SPECS_ENV=dev, so no prod spec is needed. models-ci-config is read only by scheduled runs (dynamic-workflow.yml),
  not by On dispatch.

On dispatch inputs (one dispatch = one impl; the user dispatches):
| input | value |
|---|---|
| custom-model | Qwen/Qwen4-35B-A3B |
| runner-label | bh-qb-ge |
| device-type | p300x2 |
| docker-image | the agentic-models vllm-server image of the release (ghcr.io/tenstorrent/agentic-models/vllm-server:<tag>; NEW IMAGE TBD). Required: it skips Shield's build (resolve-shas and build-tt-inference-server are skipped), and Shield's own build has no agentic-models package (qwen4_vllm_shim) nor our tt-metal model code |
| tt-metal-git-ref | the image's tt-metal commit (TBD; informational when docker-image is set) |
| vllm-git-ref | the image's vllm-tt-plugin / vLLM commit (TBD; informational when docker-image is set) |
| inference-server-git-ref | mvasiljevic/qwen4-ab-profiles at a fixed SHA (TBD, >= 902e2aed); --dev-mode mounts this checkout's server code over the image's |
| workflow | release |
| impl-of-model | default (= qwen4-35b-a3b-qb2, the spec's default_impl). The agentic and 1m impls are not in tt-shield's impl-of-model choice list: adding qwen4-35b-a3b-qb2-agentic and qwen4-35b-a3b-qb2-1m there is a tt-shield change only the user can make |
| run-full-evals | false = GPQA-198 (no CI limit) and, on the agentic impl, DeepSWE CI-4; true on the agentic impl = all 113 DeepSWE tasks at 4 trials at once (the shard env is not settable from Shield) |

What a default-impl Shield release covers: the 16-seat 262K benchmark sweep (128..131072 in, 1 and max-fitting users,
the 4K/32K x 1024 rows, 256K at 1 and 2 users) and GPQA-198. It does not cover DeepSWE (agentic impl), the 512K / 1M
rows (1m impl), and its 1-user rows run on the 16-seat server (~83 tok/s/user on 19dab245412); the ~150 tok/s 1-user
rows show in the 1m impl's report. Shield reports per impl: the best-per-row merge over profiles exists only in our CI.
- Agentic impl release: its benchmark sweep (release always runs benchmarks; no per-spec switch), then DeepSWE.
- 1m impl release: benchmarks only (evals no-op). Needs the long1m / 8-bit table merge before its server starts.
- A scheduled release would list all three as separate jobs, but scheduled runs build Shield's own image from the
  scheduled tt-metal / vLLM refs, which lacks our package and model code, so they fail for this model until the model
  is in tt-metal main and the image carries the agentic-models package. Until then: one manual On dispatch per profile,
  with docker-image set.

Expected wall time per dispatch (cold host: checkpoint 114 GB download + ~29 min cache build, ~45-60 min before the
first request; warm ~10 min):
- default: start + benchmarks ~90 min + GPQA-198 ~75 min = ~3.5-4 h cold.
- agentic: start + 8-seat sweep ~75 min + DeepSWE-4 ~45 min = ~3 h cold; with run-full-evals all 113 tasks ~6-7 h more.
- 1m: start + sweep at 1 user + 256K / 512K / 1M rows = ~2-3 h (estimate, 1M prefill not yet measured served).
All within On dispatch's 1080-min test timeout.

Gaps we cannot close:
- impl-of-model choice list (tt-shield): agentic and 1m impls not selectable by On dispatch until the user adds them.
- Image pull: the agentic-models vllm-server package is not public (anonymous token 401). Shield logs in to ghcr with
  tt-shield's GITHUB_TOKEN; it can pull only if the package grants tt-shield read access (package settings, an admin) or
  the runner already has the image cached (Shield then uses the local copy). Unverified.
- Disk: Shield uses /localdev/persistent-volume (no /mnt/MLPerf on the QB2 hosts, judged from 67 job logs) on the
  root disk, ~230 GB for checkpoint + caches; hosts with ~220 GB free (p02t02, p04t05) can fail. Shield has no host
  precheck or retry, so a dispatch can land on a wedged or full host.
- Scheduled release: see above (Shield's own image).
- workflow=agentic is not a Shield workflow option; DeepSWE runs only inside release.

## QB2 CI runners (bh-qb-ge), from job logs

From every readable manual-qb2-vllm-test job log, 2026-11-30 .. 12-07 (57 test jobs, all actors; the runner list API
is 403 for us). Disk = "Free space after cleanup" at the job's end (the root disk; varies with other users' data),
RAM = setup_host's available RAM, eth = live ethernet links per chip from the runner hook's tt-smi snapshot after its
reset (healthy: 4 4 4 4). All seven run firmware bundle 19.11.0.0, eth fw 1.11.0.

| Host | Last seen | Jobs (ok) | Free disk GB | RAM GB | KMD | eth | Last result | Failure causes seen |
|---|---|---|---|---|---|---|---|---|
| p01t03 | 12-07 12:29 | 8 (5) | 208 | 186 | 2.9.0 | 4 4 4 4 | in use (DeepSWE #14) | disk (before the min_disk fix), checkpoint download (tokenizer, fixed), runner bash start error |
| p02t02 | 12-07 15:13 | 11 (2) | 218 | 224 | 2.11.0 | 4 4 3 3 at 12-01 10:47 and 12-07 14:01; 4 4 4 4 from 14:59 | excluded by name (being repaired) | device hang (#12), eth links chip 2-3 down after it (fabric init TT_FATAL; also on 12-01), disk |
| p03t02 | 12-07 14:27 | 7 (3) | 1184 | 109 | 2.9.0 | 4 4 4 4 | in use (benchmarks 47847381192) | RAM 109 < 128 (min_ram_gb now 96), bad --impl (other agent) |
| p03t07 | 12-07 12:39 | 8 (5) | 835 | 156 | 2.9.0 | 4 4 4 4 | ok (benchmarks #11) | disk (before the fix) |
| p04t05 | 12-07 12:10 | 12 (5) | 228 | 146 | 2.9.0 | 4 4 4 4 | in use (GPQA 47844913586) | runner bash start errors (12-01), checkpoint download (fixed) |
| p04t07 | 12-07 14:27 | 2 (0) | ? | ? | ? | ? | runner-side abort in the job-started hook (#16) | cancelled #2; hook abort |
| p05t05 | 12-07 15:13 | 7 (0) | 2200 after the user's Docker cleanup (was 46-61) | 202-208 | 2.9.0 | 4 4 4 4 | healthy again (disk cleaned 12-07 ~15:30) | disk (before the cleanup) |

Health precheck (am 99925294, "Check the runner host", before the image pull): free disk >= 260 GB less what the
persistent volumes already hold, MemAvailable >= 96 GB, 4 chips in /dev/tenstorrent, >= 4 live eth links per chip in
the hook's /tmp/log/smi.log (p02t02's wedge showed 4 4 3 3); p02t02 stays excluded by name until repaired. It fails
in seconds with the host and the reason.
A rejected host no longer fails the run (am 41cf39b5): the precheck prints the reason, waits 60 s, re-dispatches the same
inputs with attempt N+1 and cancels its own run (grey); at attempt 3 it fails with "no healthy runner after 3 attempts".
12-07 15:47Z (am 8a60630c): p02t02's name exclusion dropped (hook snapshots eth 4 4 4 4 since 14:59Z, user repairing it); the
generic precheck decides. Put back if a job there fails at fabric init or server start.

Six dry-run dispatches 15:00-15:13Z (47848487234, 47848562497, 47848649438, 47849113710, 47849188868, 47849535828)
all landed on p02t02 / p05t05, the only idle bh-qb-ge runners then (ours held p01t03, p03t02, p04t05; p03t07, p04t07
busy), and failed the guard in seconds; a fast fail frees the bad host for the next dispatch. Next dispatches wait for
one of our runs to free a good host.

Runs #14 and #19 ran on image tag ...-19dab24541298578648f7cec5fa42f7c0cd6adb6-1c0ef11-... (tt-metal 19dab245412, MCAST_SAFE, 262K served, tti qwen4-ab-262k f61f4e52). They are NOT the release build: the release waits for the buckets series / async read / 8-bit table image and the profiles ref.

## DeepSWE-113 in 3 shards (12-07 15:5xZ)
Full DeepSWE at DEEPSWE_COMMIT 0b9fabbb (113 tasks, tti mvasiljevic/qwen4-ab-deepswe-full 2cb83e36): workflow input
deepswe-shard=k/3 exports QWEN4_DEEPSWE_SHARD; eval_config takes a contiguous chunk of the sorted names (38/38/37),
n_concurrent_trials 8, 262K spec.

| shard | tasks | run | runner | result |
|---|---|---|---|---|
| 1/3 | abs-module-cache-flags .. happy-dom-abort-pending-body-reads (38) | 47858433549 | p02t02 (first job after the exclusion was dropped) | running |
| 2/3 | happy-dom-deterministic-intersectionobserver .. participle-grammar-conflict-analysis (38) | 47858451882 | queued | |
| 3/3 | pebble-durability-wait-apis .. ytt-jsonpath-query-api (37) | 47858472224 | queued | |

Merged score: solved / (113 - infra errors) with a 95% Wilson CI; infra-errored tasks listed apart.

## Runner notes
- Every QB2 job runs the admin job-started hook /opt/tt-forge-infra/scripts/reset.sh (tt-smi -r, ~43 s), so the workflow needs no reset step (3d630911 reverted in 9f1b4a73).
- p02t02 after the #12 hang: the hook reset succeeds but fabric init fails (TT_FATAL "Expected 2 eth links from physical chip 2 to physical chip 3"); needs a power cycle. Excluded by the workflow guard step (am 75409419), with p05t05 (be6f0cd7).
- No per-host runner labels (probe above); re-dispatch helper: re-dispatch when a run lands on an excluded host.
