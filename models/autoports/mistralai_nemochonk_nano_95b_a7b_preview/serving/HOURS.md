# Hours: serving setup agent

| item | start (UTC) | end (UTC) | note |
|---|---|---|---|
| read skills/plugin docs, install stack | 2026-12-18 02:26 | 02:35 | install script ran ~6 min (vllm sdist build) |
| stand-in selection (K2 failed, Llama via mirror) | 02:32 | 02:55 | K2 download 3 min + failed start; Llama weights 3 min |
| stub adapter, config adaptation, parsers, API tests on our tokenizer | 02:33 | 03:15 | device-free (fake ttnn) |
| bench / probe / serve scripts, README | 02:45 | 03:25 | |
| Llama stand-in device job (chat, 128/128, API tests) | queued 02:53, ran 03:12:35 | 03:20:46 | 8 min on the boards (waited 19 min on the lock); first attempt (K2) 02:32-02:35 failed |

Total: 02:26 - 03:26 UTC = about 1.0 agent-hour.

# Hours: serving-sampling agent (device sampling under the card setup), 2026-12-18
| commit | repo | start (UTC) | end (UTC) | note |
|---|---|---|---|---|
| `5a7f4920cf5` TTSampling min_p; generator grammar trace + split forward/sample; adapter device-grammar contract (decode + prefill), min_p, stats | tt-metal | 07:18 | 07:48 | read docs/plugin/vLLM parser first (07:18-07:32) |
| `8b578be` plugin: TTSamplingParams.min_p, supports_device_min_p, deferred structured prefill (supports_device_grammar_prefill), 15 tests, docs | vllm-tt-plugin | 07:33 | 07:52 | host suite before/after: 9 pre-existing failures both ways |
| `d92202e2f7b` stub mirrors the device sampler; semantics check; card_sampling_check; test_sampler_card; smoke_real sampling; serve.sh snapshot | tt-metal | 07:40 | 07:56 | stub runs 07:45-07:55 |
| (this commit) README section, evidence in results/sampling | tt-metal | 07:56 | 08:20 | device job sampling_real: queued 07:56, ran 08:06:29-08:13:39 |

Total: 07:18 - 08:20 UTC = about 1.0 agent-hour (estimate was 7.5 h).

# Hours: serving-sampling follow-up (lead decision 08:21: unset top_k + min_p on device, bound watch, prefix + grammar, GPQA probe)
| commit | repo | start (UTC) | end (UTC) | estimate | note |
|---|---|---|---|---|---|
| `dde6333` supports_device_min_p_unset_top_k + routing tests + docs | vllm-tt-plugin | 08:21 | 08:30 | 1.0 h (with the counter) | host suite: 9 pre-existing failures, 2562 pass |
| `cde5f67830e` TTSampling bound watch; adapter/stub stats; card/nominp modes; prefix_grammar_check; gpqa_minp_probe; device test | tt-metal | 08:30 | 08:55 | (above) | stub runs 08:45-08:52; job minp_prefix queued 08:27, ran 08:32-09:00 (counters void, salt bug) |
| `b82d5540ee1` watch live rows only; unique salts; single-allowed-token check | tt-metal | 09:00 | 09:08 | - | job minp_prefix2 09:09-09:28 (prefix + grammar PASS) |
| `d6636cdb368` watch flags past the batch zeroed; test reproduces the replay case | tt-metal | 09:28 | 09:33 | - | job sampler_card3 09:57 (found the test bug) |
| `56f93fc0147` test re-uploads logits before a new mask | tt-metal | 10:00 | 10:02 | - | jobs sampler_card4 + minp_watch3 10:26-10:45 (46/46; counters clean) |
| (this commit) README follow-up + outside-folder note, evidence | tt-metal | 10:42 | 10:50 | 0.2 h | |

Total: 08:21 - 10:50 UTC = about 2.5 h wall, about 1.2 agent-hours of work (estimate 2.5 h); the rest was device-lock queueing.

# Hours: 64-candidate bound (lead request 10:55) and the sampler findings
| commit | repo | start (UTC) | end (UTC) | estimate | note |
|---|---|---|---|---|---|
| `bcad671f5b9` 64 candidates behind NEMOCHONK_SAMPLER_CANDIDATES; bench_sampler_bound; test scaled to the bound | tt-metal | 10:55 | 11:15 | 1.0 h (with measurement) | job bound64 11:17-11:40 (bench + real run) |
| `7628591d77b` default back to 32 (cost) | tt-metal | 11:40 | 11:45 | - | job sampler_card5 11:51 (wide-test failures) |
| `ac703d7fb4a`, `2507067a61b`, `3518da415f0` diag_sampler_rng | tt-metal | 11:50 | 13:40 | - | jobs diag_rng 12:15, diag_rng2 12:48, diag_rng3 14:20 (queue waits 20-60 min each) |
| `53733f9ce0c` top_p >= 1 sent as 2.0 (k-th candidate never drawn with p = 1.0) | tt-metal | 13:05 | 13:10 | - | job topp_fix 13:16 |
| `0088d6e5be3` test seeds non-overlapping | tt-metal | 14:30 | 14:32 | - | job sampler_card6 14:43: 62/62 at 32 and at 64 |
| (this commit) README / HOURS, final real-model check | tt-metal | 14:35 | 15:10 | 0.2 h | job final32 14:44-15:05: shipped config, all PASS |

Work about 1.5 h (estimate 1.0 h); wall 10:55 to 15:10, mostly device-lock queueing (7 jobs).

# Hours: shared top_p fix and sampler step speed (lead request after 15:10)
Estimates written before building (README "Options and expected gains"): profile 1.0 h; option 1 (sparse grammar mask) 2.0 h;
option 2 (block top-k bench + hook) 1.5 h; option 3 (candidate stage program) 3.0 h; records 0.5 h.

| commit | repo | start (UTC) | end (UTC) | estimate | note |
|---|---|---|---|---|---|
| `cccbc600de1` TTSampling top_p >= 1 -> 2.0 (15:00); `8a898443583` made opt-in under the HEAD rule (15:41) | tt-metal | 14:55 | 15:41 | 0.2 h | job topp_shared queued 15:41 |
| `b394a6f96e4` prof_sampler + run_prof_sampler.sh | tt-metal | 14:55 | 15:00 | 1.0 h (profile) | job prof_sampler queued 15:00, ran 15:41-15:50 |
| mask structure on the stub (not committed; results/sampling/llguidance_masks.txt) | - | 15:50 | 16:12 | - | rejected the candidate-mask shortcut |
| `d6acaf703a2` GrammarMask + gmask.cpp + test_gmask (opt-in) | tt-metal | 15:30 | 15:52 | 2.0 h | job gmask queued 15:52 |
| `b74f614db21` bench_topk | tt-metal | 15:52 | 15:53 | 1.5 h (option 2) | job bench_topk queued 15:53 |
| `2f8f85da95c` README profile + options | tt-metal | 15:53 | 15:54 | 0.5 h (records) | |
| `61fb9a03bc9` TTSampling.candidate_stage hook; `bc181ee898b` CandidateStage + cand.cpp + test_cand (opt-in) | tt-metal | 15:54 | 15:59 | 3.0 h | job cand queued 15:59 |

# Hours: after the session loss (relaunch 19:00 UTC)
Estimates before building: LocalTopK review + job 0.5 h; fused draw (kernel, emulation, offline check, test) 2.5 h;
penalties note 0.3 h.

| commit | repo | start (UTC) | end (UTC) | estimate | note |
|---|---|---|---|---|---|
| `8dd8e839ff7` run_topk32.sh pipefail; LocalTopK kernel review | tt-metal | 19:00 | 19:05 | 0.5 h | job topk32 queued 19:05 (never ran before the loss) |
| `ad17c3d884f` fused draw (cand.cpp CAND_DRAW, CandidateStage.draw, TTSampling hook, sampler_draw_ref, test_draw) | tt-metal | 19:05 | 19:14 | 2.5 h | offline emulation check (draw_host_check.py, scratchpad); job draw queued 19:14 |
| `550f873ba9f` test_draw seed traps (lead) | tt-metal | 19:14 | 19:16 | - | job draw replaced by draw2 (queued 19:16) before it started |
| (this commit) README option 6 + penalties note, HOURS | tt-metal | 19:16 | 19:18 | 0.3 h | |
| `ca5dfc8f90f` LocalTopK default (topk32 + draw2) | tt-metal | 19:56 | 19:57 | - | |
| `e8ee3307138` zones + prof2 (broke the sampler build: compute zone without the profiler header) | tt-metal | 19:57 | 19:58 | - | job prof2 21:19: trisc build failure |
| `9e5a92963ab` fix; `tools/check_kernels.py` (lead) | tt-metal | 21:22 | 21:24 | 0.3 h | job prof3 queued 21:23 |
| `5e686129ef6` / `b22c27c4cd1` RC flips (lead): writer 2, draw | tt-metal | - | - | - | jobs topk2, draw2 |
| `b6ad78b3eda` merge v3 (BRISC + NCRISC split) | tt-metal | - | - | 1 h | job topk3 00:28: PASS, step 135.6 → 119.9 us |
| `05676b6dfc5` merge v3 default (lead) | tt-metal | 00:29 | 00:29 | - | smoke_sampling2 queued at it |
| `37f010b7177` grammar fold, opt-in | tt-metal | 00:30 | 00:36 | 1 h | job fold queued 00:36 |
| `08c4ed5dbaf` one all-gather, opt-in | tt-metal | 00:36 | 00:40 | 0.7 h | job ag1 queued 00:40 |
| `fdeb0114e2a` grammar fold default (lead) | tt-metal | 01:46 | 01:47 | - | job fold 01:39: PASS, grammar step 120.1 → 106.5 us (expected -20, measured -13.6 us; dense-mask reader cost 97 vs 11.5 us) |
| `a011858848a` one all-gather default (lead) | tt-metal | 01:47 | 01:48 | - | job ag1 01:40: PASS, step 99.3 → 93.0 us (expected -6, measured -6.3 us) |
| `faa0e6f190b` served B=16 gap instrumentation (step log, rows-out, served_timeline) | tt-metal | 00:45 | 01:05 | 1 h | served_prof cancelled (serve.sh at HEAD dies on the buckets L1 clash); served_prof2 queued with NEMOCHONK_DECODE_BUCKETS=16 MAX_MODEL_LEN=65536 |
| (README) served sampling re-run | tt-metal | - | - | - | job smoke_sampling4 02:25 at a011858848a: all PASS, card host share 0.0 |
| `9fb3ce75b93` served_prof.sh arg-order fix (served_prof2 failed on it: my defect) | tt-metal | 02:05 | 02:08 | - | served_prof3 03:07: B=16 23.09 ms/token, steady 21.2 ms = device step |
| `9a7f8b040a6` served_warm (warm-up holes, admission knobs; tools served_mixed, served_warmcheck, serve.sh TT_EXTRA) | tt-metal | 03:10 | 04:48 | 1.5 h | rc=1 (API 12/22, same empty-content class); warm-up cold 1421 s / warm 190 s; after warm-up 91 programs, 89 re-captures (target 0: not met); knobs: interleave off and MNBT 2048 both unchanged (expected unchanged) |
| `35ac68e50eb` served_diag (per-op compile and re-capture-cause records in step_log) | tt-metal | 04:50 | 05:00 | - | queued 05:00 |
| served_diag / served_diag2 / served_diag3 (`35ac68e50eb`, `e880520714b`, `2d2d0fdf179`) | tt-metal | 05:00 | 07:55 | 0.5 h | diag: rc=127, my path defect (snapjob runs from the snapshot root); diag2: server died in warm-up on a step_log KeyError (stats key appearing mid-call; my defect, fixed 2d2d0fdf179); diag3: server died in the P0 prefill warm-up on a DRAM OOM in mqa _mqa_prefill_stable (100 MB buffer, 29 MB free; after T0 5120) at the RC defaults (P0 warm + fp8 indexer default), reported to the lead. No allocator names yet |
