## WR.1 (perf, attempt 1, 2026-12-07): HOST_WORKER_REPIN, the dispatch workers off CPUs a foreign busy-poller holds (HW.3 wk, DS41-546)
- Expected saving per chunk (written before any code): device 0 (no device input, no program). Host: the two workers
  on the Weka CPUs 1 / 2 wait 28 ms a b2b run in the runqueue (0.9 ms after the move); every parallel_for (upload
  enqueue, mesh-wide dispatch) waits for the slowest worker. HW.3 wk: resumed cells -2.5..-3.1 ms a round (5 chunks:
  ~-0.5 ms a chunk), steady equal, pooled -0.15 %. Expect -0.0..-0.6 ms a chunk, at 131k and 1M alike (host only).
- Needs layers 0-20 (BATCH_LAYERS executed of the walls' probe): the re-pin acts on every parallel_for, including the
  engram uploads at L1 / L14 (HW.3); fewer layers would leave out the uploads the slow worker delays.
- Done:
  - Setting HOST_WORKER_REPIN (default on, call-time) and tt/worker_repin.py `ensure()`.
  - ensure() is called at model load (TtDS41Model.__init__), at every begin_chunk / begin_packed and in
    hooks.batch_call_apply. HOST_WORKER_REPIN is in batch_call_settings and the snapshot refresh.
  - on (only when the value changes) reads the live box:
    - contended CPUs: a foreign thread pinned to that one CPU and >= 50 % on-CPU over 0.25 s (schedstat);
    - our pinned threads that have run, sitting on a contended CPU, are moved with sched_setaffinity;
    - the destination is uncontended and its SMT sibling is uncontended. The least loaded by our pinned threads goes
      first, one moved thread a CPU.
  - off: back to the original CPU.
  - Fail-soft: one RuntimeWarning, nothing moved, no retry.
  - On this box: Weka on CPUs 1 / 2, workers moved to 58 / 39. The scan takes ~0.35 s at load.
- Decision (DS41-548): the destination rule differs from HW.3's prototype.
  - The process pins a thread to every CPU 0-63. Right after the mesh opens: workers 0.3 ms, the 32-63 threads
    0.02-0.09 ms on-CPU.
  - So neither "ticks > 50" nor "no pinned thread of ours on it" works at load. The rule is least-loaded and
    uncontended instead.
- Gotcha (DS41-547): after a resident reload, `from ..tt import X` returns the purged old module.
  - The probes now use importlib.import_module: test_wr1_worker_repin._wr, test_hw3_stall,
    test_iv1_interleave's `_pc` reload.
- Probe (results/probes/WR.1.json, pays, small; results/WR.1_report.md):
  - Op: an upload piece, +0.03 ms paired (10/21), no signal in an idle loop.
  - Model (12 cells x 21 rounds, rpoff / rpon, one load, 0 builds):
    - the moved workers' runqueue wait drops from 15-37 to 0 ms a run;
    - all threads' wait drops 39 -> 8 ms (resumed) and 19 -> 3 ms (steady);
    - steady cells are faster in 6/6 (-0.05..-0.77 ms a chunk, 78/126 rounds);
    - resumed cells are neutral (61/126; 8x1k 131k +3.9 ms, single 131k -2.15);
    - pooled median -0.13 %, 139/252 rounds faster, stall rate 21.0 -> 24.6 %.
- For the overseer: add `WR.1#test_wr1_worker_repin` (ISOLATION_TEST) to WR.1's gate, as UC.1's (DS41-540).
  - The shipped-on units never reach worker_repin's off path, restore or fail-soft.
- Per-chunk values (rule 20): none. ensure() reads one setting and compares it. Nothing reaches the device, no program,
  no runtime arg.
- Core map (rule 18): no op added or changed.
- Re-run: results/WR.1_report.md "Re-run". Gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate WR.1
  --spec $BRINGUP_SPEC --check`.

## WR.1 (perf, attempt 2, 2026-12-07): resumed after the node loss
- Attempt 1 was cut at 08:46 by a node loss during its gate check (supervision), not by its probe. Its edits are in
  the tree unchanged: tt/worker_repin.py, the call sites, the Setting, and the tests.
- Expected saving per chunk: as in attempt 1 (device 0; host -0.0..-0.6 ms a chunk).
- Probe: not re-measured (owner 2026-12-06 reuse: same code). Attempt 1's record was re-written for attempt 2 with
  core.probe write (results/probes/WR.1.json, pays).
  - The box state was rechecked with a host-only scan: busy_foreign_cpus() = [1, 2] (wekanode 99 %).
- results/WR.1_report.md was gone after the restart. It was rebuilt from attempt 1's raw records
  (/scratch/$USER/wr1/wr1a.json.gz, tests/perf/wr1_tables.py) and its probe record.
- The gate still lacks `test_wr1_worker_repin` (ISOLATION_TEST), unlike UC.1's. tasks.yaml is not ours to edit, so
  this is repeated for the overseer.
- Per-chunk values (rule 20): none (ensure() is one settings read and a compare a chunk).

## WR.1 (perf, attempt 4, 2026-12-07): re-apply per owner, gate only
- The overseer stopped attempt 3 (OV-131: host memory reserve lowered to 25 GB). The tree still holds attempt 2's
  change unchanged (re-applied in attempt 3): tt/worker_repin.py, HOST_WORKER_REPIN (default on), the call sites in
  tt/model.py / hooks.py, tests/perf/test_wr1_worker_repin.py (ISOLATION_TEST, BATCH_SHARED).
- Expected saving per chunk: device 0; host -0.0..-0.6 ms (steady), as recorded in attempt 1.
- Not re-measured (owner 2026-12-07): probes/WR.1.json re-written (pays) from attempt 3's record's numbers.
- Fixed DS41-548 (lacked a Cause:; that failed attempt 3's knowledge check).
- Per-chunk values (rule 20): none. Core map (rule 18): no op added or changed.
- Gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate WR.1 --spec $BRINGUP_SPEC --check`.
- Gate (first try) failed only on F339 isolation reach: the per-chunk `worker_repin.ensure()` lines in
  TtDS41Model.begin_chunk / begin_packed were reached by no isolation test (UC.1's gate had the packed suites; WR.1's
  has only the unit test). Fix (test only, the call sites stay where they are): test_wr1_worker_repin.py calls the real
  begin_chunk / begin_packed on a stand-in model that raises at its first attribute read (right after the ensure) and
  checks each one applies on (moves the worker) and off (restores it). No model load.
- Host memory: the safe runner's reserve defaults to 40 GiB (core/hostmem.py RESERVE_GB_DEFAULT); OV-131's 25 GB is
  `BRINGUP_HOST_MEM_RESERVE_GB=25` on the gate command (39.7 GiB was left, so 40 refused the run).
- Gate --check: PASS (determinism_max_abs_diff 0.0; isolation reach 21 changed functions, all reached). The unit's
  upload piece in this run: enqueue off 0.558 / on 0.509 ms, paired -0.053, on faster 18/21 (not a probe record).

## WR.1 (perf, attempt 5, 2026-12-07): re-apply per owner, gate only
- The tree held attempt 2's change (tt/worker_repin.py, HOST_WORKER_REPIN default on, call sites in tt/model.py /
  hooks.py, tests/perf/test_wr1_worker_repin.py ISOLATION_TEST + BATCH_SHARED); not redesigned, not re-measured.
- Expected saving per chunk (recorded, attempt 1): device 0; host -0.05..-0.77 ms steady, resumed neutral.
- probes/WR.1.json re-written (pays, attempt 5) from results/probes/WR.1.attempt1.json's numbers.
  results/WR.1_report.md is not in the tree any more (the revert removed it); the attempt-1 record holds the numbers.
- Attempt 4's agent process was still alive during this attempt. Its gate run (wr1gate4b) FAILED isolation reach
  (DS41-549). It then changed the unit test (stand-in model through begin_chunk / begin_packed) and re-ran the gate
  (wr1gate4c): PASS WR.1, determinism_max_abs_diff 0, isolation reach OK, 2 device opens. That run used the code now
  in the tree and the attempt-5 probe record. This attempt started no device run of its own.
- Per-chunk values (rule 20): none (ensure is a settings read + compare per chunk). Core map (rule 18): no op added.
- Gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate WR.1 --spec $BRINGUP_SPEC --check`.

## SB.1 (fix 1, OWNER 2026-12-07, measurement only): why the host stalls started (interleaved on / off of every host-threading change since 12-04)
- Needs the held layers 0-20 (one load) because the stall windows land in layer calls 2 / 8 / 14 while layer 1's and
  layer 14's engram jobs run (HW.2 / HW.3); a smaller piece would not run the code the switches change.
- Report: ledgers/galaxy_8x4-full/results/SB.1_report.md. Test files only: tests/perf/test_sb1_stall.py (probe),
  tests/perf/sb1_tables.py (offline tables). No model change.
- Probe: 6 variants (def; ida = IDS_READ_ASYNC off; cpp = HOST_SETUP_CPP off; uc = HOST_UCLAMP off; rp =
  HOST_WORKER_REPIN off; old = all four off) x {b2b, sync}. Cells 4x2k / single x 131072 / 1024000, 21 seeded rounds.
  1,008 timed runs, 0 builds. Resident runner: 1 device open, 1 model load (smoke, then the full request, 9 min held).
- Result (DS41-550): no change since 12-04 raises the stall rate.
  - b2b stall (own q25): def 9.5 %; ida 19.0, cpp 16.7, uc 10.7, rp 16.7, old 14.3 %.
  - sync: 5.6-9.5 % in every variant.
  - old is +2.2..+4.4 ms a chunk (76 / 84 rounds slower).
  - History: synced walls stall 9-16 % a day since 11-22. b2b timing began with BB.1 (12-06).
- Box: MemAvailable 42-45 GiB in runs, swap 7.8-8.0 / 8 GiB, driver unaccounted 91 GiB, MemTotal 377 GiB (566 until
  11-23). Memory PSI / swap-ins do not mark the stall runs (b2b 22 vs 17 %; clean runs have more swap-ins).
  - The Weka pollers started 12-05 21:00. HS.2's 14:29 probe already stalled 26 % b2b on the pre-12-05 code.
- (c) = (b): HOST_HIDE has no setting (always on since P.78), and the chain thread exists only under IDS_READ_ASYNC=on.
  Unswitched code: HS.3's glued_core refactor. Rebuild-free test: CPU bench of the pre-HS.3 engram_host.cpp (report).
- Knowledge used:
  - DS41-530: interleaved, 21 seeded rounds, stall rate beside the median.
  - DS41-538: every variant in one request.
  - DS41-547: importlib.import_module for host_clamp / worker_repin / ids_read in a resident process.
  - DS41-534: no nice / SCHED_IDLE variant (cannot be undone in a load).
- Gotcha: the run was ~0.5 s a timed run (9 min for 1,008), much shorter than HW.2-style probes with stamps.
- Per-chunk values (rule 20): none touched (test files only).
- Re-run: the report's "Re-run" block.

## LC.1 (fix 2-3, OWNER 2026-12-07, cleanup): qk_bf16 and the plain-LoFi path removed
- Attempt 1 was stopped by the overseer before any change (gate trimmed, OV-132); this attempt did the work.
- Fork ttnn.bringup.ds41.ring_indexer_score: option `qk_bf16` removed (attribute, hash entry, API / nanobind
  argument, the cb_qk bf16 branch in ring_indexer_score_dsa_program_factory.cpp). No kernel code was specific to it
  (the compute kernel reconfigures from the CB formats). CHANGELOG "Option qk_bf16 removed (LC.1)", README, INDEX.md.
  Fork test test_qk_transposed.py: the bf16-tile checks removed, the block-max case on qk_transposed + qk_lofi.
- Model: Setting INDEXER_QK_FIDELITY removed (tt/settings.py, hooks batch_call_settings / batch_call_apply);
  tt/indexer.py: `qk_lofi()`, `_score_ckc_lofi` and the `score_ckc` property gone, `score_ckc` is the ATTN_FIDELITY
  config built once; `score_qk` returns {} (off: the HiFi2 path, as before IL.0) or qk_transposed + qk_lofi (on).
  INDEXER_QK_LOFI values: on (default) / off. Note: before LC.1, off fell back to INDEXER_QK_FIDELITY (default lofi),
  so "off" meant plain LoFi; now off = HiFi2.
- Probes: tests/perf/test_il0_qk_lofi_probe.py deleted (measured only hifi2 vs lofi). test_il1_qk_probe.py: forms
  hifi2 / exact, a byte difference now fails, sha256 of each form's bytes in the json. test_il1_model_probe.py: off =
  INDEXER_QK_LOFI=off (HiFi2). test_iv1_interleave.py / iv1_tables.py: sides INDEXER_QK_LOFI off / on.
  test_iz1_score_zones.py: variant xb removed. REMOVED.md: two rows.
- Bytes before / after (one load, the probe): the HiFi2 call (no qk option) is untouched by the change (qk_bf16 was
  False on it, the same CB format and hash inputs), and the shipped call (qk_transposed + qk_lofi) is compared to it
  byte for byte at 131072 and 1024000; IL.1 recorded the same 0-difference before the change, so the shipped bytes
  are unchanged. Result (resident request 20261207-103451-87eac1, 1 model load): scores differ 0 / 570425344 (131k),
  0 / 4227858432 and block maxes 0 (1M); deterministic; top-512 vs native 0.8527 / 0.8143 on both forms (IL.0 / IL.1
  recorded HiFi2 0.853 / 0.814); sha256 131k 40819916..., 1M 86ce9839... (json /scratch/$USER/lc1/op_probe.json,
  copied into results/LC.1_report.md). Fork checks on the held mesh (test_il1_fork_check.py, 6 tests incl. refusals
  and the default-path block_max_compute): passed. Measured after (resident request 20261207-103451-87eac1, one load, /scratch/dnijemcevic/lc1/op_probe.json):
  131072 scores differ 0 / 570425344, sha256 4081..eff8 both forms; 1024000 0 / 4227858432, block maxes 0, sha256
  86ce..402f both; exact deterministic; top-512 overlap vs native 0.8527 / 0.8143 (limits 0.5872 / 0.4966), as IL.1.
  Fork checks (test_il1_fork_check.py, held mesh): 7 passed (lofi == hifi2 bit for bit on 32 chips, refusals).
- Gate --check: 4 of 5 units recorded PASS (determinism 0.0, no_rebuild, fast tier, chunk8192 reference); served
  isolation PASSED in pytest but was recorded "not run" (DS41-551: the two one-process groups share one plan.json);
  re-run alone with --unit: PASS. All 5 units now PASS on this code.
- Per-chunk values (rule 20): none touched (an option removed; the score call's runtime args are unchanged).
- Core map (rule 18): unchanged.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate LC.1 --spec $BRINGUP_SPEC --check`; the probe:
  resident submit --cmd "<walls env> IL1_N=1 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_il1_qk_probe.py models/demos/deepseek_v41_flash_d_p/tests/perf/test_il1_fork_check.py".

## LS.1 (fix 1, OWNER 2026-12-07, harness only): the ladder times chunks as tt-d-gen runs them
- What changed:
  - `tests/packed/ladder_common.MetaRead` is tt-d-gen's per-forward metadata read: a uint32 ROW_MAJOR DRAM tensor
    replicated on the mesh, read with `ttnn.to_torch(ttnn.get_device_tensors(t)[0])` as
    `prefill_runner._decode_metadata` reads it.
    - Its size is `prefill_chunk.metadata_size_bytes(segments, token_window=3, cached_prefix=True)`, from DS41-458's
      runner settings: 28 B single, 120 B for 4x2k, 232 B for 8x1k.
  - It is called before every timed forward in four loops: `packed_b2b`, `packed_resumed_b2b`, and
    test_skip_positions' `_b2b_single` and `_b2b_resumed_single`. The tensor is made once per timing.
  - Chains, resumed rounds, 21 runs, q25 and stall rate are unchanged. Every metric name is kept, and the b2b
    metrics now mean the runner pattern (docstrings updated).
- OV-133:
  - The three test modules call `os.environ.setdefault("TT_METAL_SHM_TRACKING_DISABLED", "1")`.
  - New metric `shm_tracking` from `ladder_common.shm_tracking()`: the /tt_device_*_memory mapping in
    /proc/self/maps.
  - DS41-553: in the resident runner only the launch env counts. Export the variable when you submit or run the
    gate; the runner then restarts once.
- Results (131072; details in results/LS.1_report.md):
  - Off runs, 4x2k steady q25: 88.9 / 88.6 / 90.2. 8x1k steady q25: 91.3 / 91.2 / 91.2.
  - Pair q25: 4x2k 177.8-178.4, 8x1k 181.0-182.8.
  - Runs 2 and 3 agree within 0.3 % on every q25, and within 1.0 % on the steady medians.
  - The runner pattern is within ~1 ms of the old queued b2b (DS41-552). Tracking on vs off is not resolvable above
    the run spread.
- Gate: `gate LS.1 --check` PASS. determinism 0, 0 builds after warm-up, 3 device opens (F269 config, the SHM
  restart, determinism's fresh process).
- Per-chunk values (rule 20): none in the model. The harness adds one D2H read per timed chunk, on a buffer made
  before the timing.
- Re-run: `export TT_METAL_SHM_TRACKING_DISABLED=1; PYTHONPATH=$PWD python -m models.demos.common.bringup gate LS.1
  --spec $BRINGUP_SPEC --check`.

## WD.3 (fix 1, 2026-12-07, measurement only): WD.2's split and non-MoE op rows on the current head

- Report: ledgers/galaxy_8x4-full/results/WD.3_report.md. 4x2k steady at 131072 and 1024000, harness + serving entry,
  head 5722a6cfbb2 (IL.0/IL.1/LC.1 exact LoFi, UC.1, WR.1, LS.1 in). Raw: /scratch/dnijemcevic/wd3/wd3.json.gz;
  printed tables /scratch/dnijemcevic/wd3/tables.md (vs WD.1), tables_vs_wd2.md.
- Needs the full 21-layer model (the host / device interplay over the layers, as WD.1 / WD.2). It reused the
  chunk-8192 model PL.11 left on the resident runner: 0 device opens, 0 loads, 89 s of device time. One request with
  WD1_PROF=4 (WD.2 needed two requests: 1 + 3 profiled runs).
- No code or test change. The probe and wd2_tables.py were used unchanged.
- Results:
  - Walls: 131k 89.4 harness / 88.9 serving (WD.2 91.3 / 90.4); 1M 105.3 / 106.9 (110.7 / 110.1).
  - Device: 131k 80.8 / 80.5; 1M 96.0 / 95.7 (WD.2 99.8).
  - Ring score: 826 / 5243 us a call (WD.2 957 / 6443).
  - The harness L1 engram wait is gone: 2.94 -> 0.01 ms (DS41-554, replaces DS41-524's observation).
  - Host prefix: 131k 6.31 / 5.16 ms.
  - attn_residual mhc_post at 131k is 4.14 ms (WD.2 3.67). It has no code change and spreads 3.82-4.42 over runs.
- Gotcha: `TT_METAL_*` inline in `resident submit --cmd` is refused ("not a command of runs that may share a
  process"). Export it in the submit's env (DS41-553); it must match the held process's launch env, or the runner
  restarts.
- Per-chunk values (rule 20): none touched (measurement only).
- Re-run: the report's "Re-run" block.

## MT.1 (fix 1): self-contained model PR maintenance (events binding + kernel_lib copies)

- Events binding: `mesh_event_wait_handle` and its C wait `mesh_event_synchronize_c` moved from
  `ttnn/cpp/ttnn-nanobind/events.cpp` into `ttnn/ttnn/bringup/ds41/namespace_nanobind.cpp` (`bind_event_helpers`), bound
  as `ttnn.bringup.ds41.mesh_event_wait_handle`; events.cpp is `origin/main`'s content again (git diff origin/main: empty).
  Caller: `tt/ids_read.PendingIds` (the engram chain gets the (fn, event) addresses; tt/csrc/engram_host.cpp unchanged).
  DS41-512 / repo_map row updated. Built with ./build_metal.sh (rc 0).
- kernel_lib copies (ds41/common/kernel_lib/README.md, DS41-555): the branch's content, in namespaces
  `ds41_compute_kernel_lib` / `ds41_dataflow_kernel_lib` with a using-directive to main's namespace for the shared
  helpers. Copied: reduce_helpers_compute.hpp/.inl (reduce(), both forms, with its detail; reduce_mean not copied),
  common_types.hpp (NoAccumulation, NoOp), tilize_helpers.hpp/.inl (tilize(), tilize_config, its detail), the device
  mcast: mcast/kernel/mcast_args.hpp/.inl (McastArgs) + pipes/pipe_common.hpp, chain_pipe.hpp/.inl, mcast_pipe.hpp/.inl.
- Includes switched: indexer_score compute_indexer_score.cpp (reduce); rms_norm rms_norm_ttnn_compute.cpp (reduce,
  tilize; `ckl` = ds41_compute_kernel_lib), rms_norm_ttnn_reader.cpp / _writer.cpp (mcast_args); sparse_sdpa
  sparse_sdpa_compute.cpp, embedding tilize_chunked.cpp, rotary compute_rope_chain.cpp, moe_block moe_tail
  owner_tilize_add_compute.cpp / worker_tilize_add_compute.cpp (tilize); moe_block moe_head
  shared_expert_row_dataflow.cpp (mcast_args). MoE: includes and the qualified names only.
- Kept shared (decision, evidence in results/MT.1_report.md): reduce_helpers_dataflow (the branch only adds functions;
  the ds41 kernels call calculate_and_prepare_reduce_scaler / prepare_reduce_scaler, identical on main);
  tilize_helpers_dataflow (no ds41 includer); host mcast/host/mcast.hpp (compiled into ttnn; main only adds a defaulted
  `observers` argument to attach(), empty in every ds41 call, and writes the same wire).
- Check that nothing else differs: the include closure of every ds41 source (results/MT.1_report.md) reaches only
  kernel_lib files identical to origin/main, apart from the two shared ones above.
- Per-chunk values: none touched (headers and a binding move; no op attribute, runtime arg or host transfer changes).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MT.1 --spec $BRINGUP_SPEC --check`.

## IL.2 (perf, attempt 1, 2026-12-07): IL.1's exact LoFi for the candidate source (L20) and the re-index layers 24-36 (INDEXER_QK_LOFI_ALL)

- Bytes: meant to stay identical (scores, L20's block maxes, the candidate pool, every layer) to the HiFi2 path.
- Expected saving (before measuring): the fork's writer epilogues (8-key fp32 max + pin, block bias) read the
  untilized strip in L1, after compute's transposed-back bf16 tile, so no kernel change. IL.1 cut the plain score
  2-3.5 % a call at 1M (DS41-542: LoFi unpacker-bound). L20's call is ~24 ms at 1M (IQ.1, ratio 1, q chunk 32/64), likely
  writer-bound by the fp32 epilogue: expected 0..-0.7 ms a call; re-index calls (bias epilogue) 0..-0.7 ms each x 4.
  Per request's LAST chunk (DECODER_SKIP=decode runs L20's indexer and L21-39 only there): ~-1..-3 ms at 1M, ~0 at
  131k. Non-last chunks (every packed ladder cell, layers 0-20): 0, since the changed calls do not run. Host 0 (the
  same launches; two options on the same call).
- Finding (DS41-556): under DECODER_SKIP=decode (serving, every packed ladder / skip-positions cell, the isolation
  units) the candidate source's indexer and the re-index layers never run in prefill (adapter: last=False every
  chunk; run_layers 0-20). The change reaches DECODER_SKIP off / exact runs only (the accuracy units, the 8192
  reference, a decoder pass). Serving walls are unchanged by construction: PL.11 stands for the on side there.
- What changed: Setting INDEXER_QK_LOFI_ALL (on / off, call-time: hooks batch_call_settings + batch_call_apply).
  tt/indexer.py: `qk_all_mode()`; TtIndexer.QK_SWITCH (the switch a kind reads in `score_qk`); `_QkAllKind` mixin of
  TtCandidateIndexer / TtReindexer: QK_SWITCH = INDEXER_QK_LOFI_ALL and QCHUNK256 a per-call property (on: q chunk 128
  at 256 rows, INDEXER_QCHUNK256's cap; off: the old 32 dynamic / 64 single). Every call site already passes
  `**ix.score_qk` and reads `ix.QCHUNK256` (TtIndexer.scores, packed_glued static + dynamic, _ranges_qc). No fork
  kernel change: the writer epilogues (8-key fp32 max + pin, block bias) read the untilized strip of the
  transposed-back bf16 tiles. Fork test test_qk_transposed.py case 6 (both epilogues on the transposed LoFi path);
  fork README / CHANGELOG / INDEX updated.
- Bytes: identical. Op (tests/perf/test_il2_qk_probe.py, held L20 indexer, dynamic glued call): 0 bytes differ in
  scores and block maxes, every chip, 131072 / 1024000, single / 4x2k / mid, q 32 / 64 / 128, deterministic. Model
  (tests/perf/test_il2_model_probe.py, DECODER_SKIP=off, every layer's output sha1, off vs on): layers 0-25 0/26
  (4 cells), 40 layers chunk 8192 0/40 (single and 4x2k at 131072 / 1024000), 40 layers chunk 5120 0/40 (single at
  131072 / 1024000); 0 builds after warm-up in every cell. Fork check (test_il1_fork_check.py, held mesh): 6 passed.
- Speed (sync wall a call, op): candidate 131k 3.63 -> 3.37, 1M 23.0 -> 19.8 (-14 %); re-index 2.83 -> 2.35, 22.1 ->
  17.5 (-21 %). HiFi2 at q128 alone is slower at 1M (DS41-557): the gain needs both. Model, device end stamp a chunk
  (off -> on): 40 layers 8192 single 182.69 -> 182.11 / 294.49 -> 286.16 (131k / 1M), 4x2k 188.08 -> 185.98 /
  302.22 -> 289.99; 5120 single 132.41 -> 131.15 / 194.21 -> 185.78. Probe record results/probes/IL.2.json (pays,
  layers 0-25 cells).
- Gotchas: (a) L20's `_kbuf` is empty on a decode-skip load (no setup): the op probe sizes T as IQ.1 (a 1M slot in
  whole stripes). (b) The served runtime's last layer is KV-only (kv_only_last_layer): layers 0-25 to run L24's
  indexer. (c) DECODER_SKIP=off refuses a chunk whose window carry another cell overwrote: fresh KV a cell. (d) A
  model probe at 5120 needs max_seq in whole 5120 chunks (the deployment's 1044480), not the 8192 ladder cap.
- Isolation (F339): the gate's isolation units run DECODER_SKIP=decode; they reach `score_qk` (every plain indexer
  call) and `_QkAllKind.QCHUNK256` / `qk_all_mode` (L20's construction at load), not the changed calls, which serving
  never runs. No isolation test covers the decoder layers under DECODER_SKIP off (before this change too).
- Per-chunk values (rule 20): none touched. The options and q chunk are program attributes from a setting (hashed,
  both values' programs built at warm-up: 0 builds); no runtime args, host tables or launches added.
- Core map (rule 18): ring_indexer_score unchanged per role: the score (matmul) cores within max_grid 11 x 10 = 110;
  q chunk 128 lights all 110 at 256 rows (IQ.1), gather workers past it or none (keys_gathered).
- Re-run: probes `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "<walls env>
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_il2_qk_probe.py"`;
  model: `<walls env with DS41_DECODER_SKIP=off> IL2M_LAYERS=40 ... tests/perf/test_il2_model_probe.py` (BRINGUP_CHUNK
  unset for 5120); accuracy `python -m models.demos.common.bringup.orchestrator measure --task IL.2 --part test`.

## MO.1 (perf, attempt 1): main's latest MoE (#67451, #68418, #67593 / #67595 parts) ported into ttnn.bringup.ds41.moe_block

- Expected saving a chunk (written before the model-level probe; the op checks ran first): device -1.5 to -3 ms at
  8192 (the "experts" section is 34.7 ms at 131k / 32.6 at 1M, WD.3 4x2k): #67451 on the flat routed expert (forwarding
  depth 6 on entries of 6+ row tiles, x per row pass, VC 3 for x, trailers by turns; DS41 has 12 experts a chip and
  half-width units, so "1 read in flight" and the start-up cap do not apply) and #68418's cheaper combine port-writer
  loop at 2 pieces a row (DS41 runs 6208 B payloads: every row is split; GLM-5.3 2-piece combine 1599 -> 1400 us).
  Host ~0 (no launch added or removed; the combine and dispatch stay one program a mesh).
- Needs the full 21-layer load (layers 0-20, DECODER_SKIP=decode) for the model probe because its off side is WD.3's
  record of the same load and cells (tests/perf/test_wd1_chunk_time.py) and the gate's units reuse that load.
- Taken from main (git log df3639eede3..origin/main -- .../experimental/moe_block): f5150b88a56 (#67451), e2f4dec3817
  (#68418), 8d386b87371 / 0ca592301f0 (build against this tree: get_device_properties, Program(device, desc) exist).
  Not taken: 5a110567cd8 (#66116; needs ttnn/tensor/tensor_utils.hpp; no behaviour): reverted (patch -R) from the
  "theirs" copy before merging.
- Method (scripts /tmp/mo1_sync, not kept): mech.py = `git archive <sha> ttnn/cpp/ttnn/operations/experimental/moe_block`
  into a fake root, fork_op.rewrite (mns ds41, name moe_block) + isolate_namespaces("bringup::ds41") +
  fix_relative_includes, then the hand fixes `tt::tt_metal::bringup::ds41(::distributed)` /
  `tt::tt_metal::distributed::bringup::ds41` -> `tt::tt_metal(::distributed)`, `ckernel::sfpu::bringup::ds41` ->
  `ckernel::sfpu`, and clang-format 19.1.4 (pre-commit's binary under ~/.cache/pre-commit) on every C++ file (DS41-559).
  Checked: the base copy (df3639eede3) differs from the fork only by its deltas. Then `git merge-file --diff3` fork /
  base / theirs per file changed upstream: 25 clean, 7 conflicts: flat plan include (kept the stand-in + main's
  mesh_device_properties include), program factory x pieces (main's + x_min_piece_bytes as a size filter on main's
  candidates), gate_up_compute (main's loops; kWT into matmul_x_block / _short), and the split-rows files (main's text
  wholesale, then the dispatch error string's op name). host/moe_weights.py (main's FLAT_PACKING_FIELDS /
  same_packing, Python-only) merged cleanly, then reverted: the first gate --check passed every unit's metrics but
  failed F339's isolation reach on same_packing / FlatRoutedExpert.__init__ - the model never builds FlatRoutedExpert
  (the adapter's _ROUTED_PACKING keys the packing), so that hunk is dead code for DS41; the gate ran again.
- Split rows: retired (main's #68418 does 2 x 5120 B at 6208 B, the trailer with the last piece: the same split). The
  head's fp32-tile payload check stays (main has none).
- x_min_piece_bytes vs #67451's x path: at DS41's shapes the plan has row passes (MT 2, RP 1), the x block is 8704 B and
  main sends one piece a row tile; min8k picks the same 1 piece (program log "1 pieces a block, 6 in flight for
  schedule entries of 6+ row tiles, else 3"). Op level 0 vs 8192 within 0.08 %, bit-identical (DS41-558): main's
  path is the one that runs either way; the option and EXPERT_X_PIECES stay (owner may retire them).
- Weight cache: test_p17_moe_plan on the new build: packing key pe43c82f09b5 at 8192 / 5120 (unchanged): no rebuild.
- No switch for the old behaviour: a C++ sync, the A/B off side is the committed code (ab.before); the probe's off
  sides are P1.7's op record and WD.3's model record of the same tests (one build cannot hold both kernels).
- Op checks (resident runner, mesh only, 0 loads, 1 device open for the C++ change): test_p17_moe_block_fork PCC
  0.99419 / 0.99415 / 0.99415 at 2048 / 5120 / 8192 (= P1.7), 5/5 repeats bit-identical each, rows split at 6208 B, no
  hang; test_p17_x_pieces flat op M 64/256/512/1024 0.541 / 0.721 / 1.337 / 2.571 ms (P1.7: 0.545 / 0.764 / 1.434 /
  2.748). test_p17_x_pieces fixed for DS.4 (ad._ForkMoEBlock -> tt/moe_block.MoEBlock) and its stale pieces predictor
  relabelled (pieces_pre_mo1_rule).
- Model probe (test_wd1_chunk_time, layers 0-20, 4x2k steady, WD1_PROF=2 FINE=0 RTL=0; off = WD.3): device 80.79 ->
  79.76 (131k), 96.00 -> 95.60 (1M); routed_experts_combine -0.90 / -0.78 ms; wall 89.42 -> 89.55, 105.25 -> 105.65
  (flat). Host enqueue +5 ms both cells is the process env (no TT_METAL_SHM_TRACKING_DISABLED in the restarted
  runner, DS41-553), not the change: the MoE ops' host times are flat. results/probes/MO.1.json (pays; "MO.1 is not a
  perf pick; nothing reads its probe record").
- Core map (rule 18): unchanged (routed 48 + 32 = 80 matmul cores; head 88 / 110).
- Per-chunk values (rule 20): none touched; row pieces / header count are compile-time from the payload at open.
- Gotcha: the restarted resident process (C++ change) runs without TT_METAL_SHM_TRACKING_DISABLED / the 25 GB host
  reserve unless the supervisor was started with them: compare host times only within one process env.
- Re-run: op checks `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "P17_CHUNKS=2048,5120,8192
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_p17_moe_block_fork.py"`
  (likewise test_p17_x_pieces.py, test_p17_moe_plan.py with P17_PLAN_DUMP=<json>); model probe: WD.3's re-run command with
  `WD1_ENTRY=harness WD1_PROF=2 WD1_FINE=0 WD1_RTL=0`, tables /tmp/mo1_sync/cmp2.py logic (per-op device from recs);
  gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MO.1 --spec $BRINGUP_SPEC --check`.

## WD.4 (fix 1, 2026-12-07, measurement only): WD.3's split and non-MoE op rows on the head with MO.1

- Report: ledgers/galaxy_8x4-full/results/WD.4_report.md. 4x2k steady at 131072 and 1024000, harness + serving entry,
  head aae21931bb4 (MO.1 MoE port in). Raw: /scratch/dnijemcevic/wd4/wd4.json.gz; tables /scratch/dnijemcevic/wd4/
  tables.md (vs WD.1), tables_vs_wd3.md; host rows /scratch/dnijemcevic/wd4/host_rows.py (mark durations and engram
  job times; reproduces WD.3's host rows from wd3.json.gz).
- Needs the full 21-layer model (host / device interplay over the layers, as WD.1-WD.3). The runner was stopped: one
  request, 0 device opens, 1 load (130 s), 128 s of cells. No code or test change.
- Results: walls 88.0 / 90.0 (131k harness / serving), 105.4 / 105.6 (1M); device 79.6 / 79.7 and 95.8 (1M serving
  101.1 median: 3 of 4 runs booked mesh_partition, K-83 / DS41-506; clean run 95.7). The device drop at 131k (-1.1 ms)
  is the experts section (MO.1: -0.6..-1.0 ms); no non-MoE row moved by code.
- Gotchas: (1) wd2_tables.py labels the new record's column "WD.2" whatever run it is. (2) Its serving rows compare
  against the reference record's harness cell (WD.1 has no serving cell). (3) `resident start` may print "dead after
  0 s" while the supervisor is still opening the mesh; `resident status` then says "starting".
- Per-chunk values (rule 20): none touched (measurement only).
- Re-run: the report's "Re-run" block.

## MG.1 (perf role, attempt 1, 2026-12-14): merge of green main 05a10441d31 (d51c8e8e72d): rebuild, fix breaks, full gate

- Expected saving a chunk (written before any device run): none intended. A merge, not a perf pick: device 0 +- 1 ms
  (main's MoE / LLK / dispatch changes since 11-30 are not ported into the ds41 forks here; the stock ops the model
  still calls may move a little), host 0 +- 2 ms. The probe checks for a regression, not a gain.
- Needs the full 21-layer load (layers 0-20, DECODER_SKIP=decode) for the model probe because its off side is WD.4's
  record of the same load and cells (tests/perf/test_wd1_chunk_time.py, no model code changed since WD.4: git diff
  aae21931bb4 4dfab5a6150 -- tt ttnn/ttnn/bringup ttnn/cpp is empty) and the gate's units reuse that one load.

## MG.1 (perf role, attempt 2, 2026-12-14): build of the merged tree + ONE case (8192 golden, 4x2k at 1M)

- Kept from attempt 1: the build (./build_metal.sh EXIT 0, no `error:` in /tmp/mg1/build1.log, _ttnn.so 14:10 after
  the merge commit 14:03; submodules umd 16c7199c2 / tt-cluster-descriptors aa1c279a5 = the tree's gitlinks) and the
  #65815 fix (`SrcA`/`SrcB` -> `p_srcs::` in ds41/sparse_sdpa and legacy sdpa kernels; JIT kernels, not ninja).
  Deprecations (#66116, #66282, #67593...) are warnings only (CMakeLists.txt -Wno-error=deprecated-declarations).
- Expected saving a chunk: none (a merge, not a pick; ab_mode none, no probe record needed): device 0 +- 1 ms, host
  0 +- 2 ms vs PL.13; identical err values expected (no model code changed since MO.1).
- Needs the full model load because the one case is the full-model golden check and the 4x2k wall at 1M (both units
  share one load through the gate).
- Gate --check (1025 s, one load for the walls + one for the golden/determinism): every metric ok; 148 of 148
  err / top5 values of the 8192 golden check bit-identical to MO.1 (err_final_hidden from0 0.1387470026021835, last
  0.13377364837023156, top5 1.0); 4x2k @ 1,024,000 b2b 106.8 ms / 76.7k tok/s (PL.13 109.7, MO.1 109.2), resumed
  103.9 ms, device 95.74 ms (MO.1 95.94), 0 new programs; determinism 0.0. Verdict FAIL only on F339 isolation reach
  (no isolation test in the reduced gate; DS41-560): owner decides waiver vs adding test_served_isolation.py.
- Per-chunk values (rule 20): none touched (enumerator rename in kernels).
- Report: results/MG.1_report.md; non-model: results/NONMODEL_inventory.md (legacy sdpa fork kernels).

## MG.2 (perf role, attempt 1, 2026-12-14): merged tree's full check (kernel-library sanity group + full model gate)

- Expected saving a chunk (written before any device run): none. A full check of the merge, not a pick (ab_mode none:
  core/probe.is_perf_pick is false, no probe record needed or written). Expected device 0 +- 1 ms and host 0 +- 2 ms
  vs PL.13 / PL.14 on 20bac00bffe (MG.1: 4x2k @ 1M device 95.74 vs MO.1 95.94, wall 106.8 vs PL.13 109.7).
- Needs the full model load because the gate is the model's full gate (every ladder cell, isolation, determinism);
  no code changed since MG.1 (ccb52cbdf05), so no piece answers it.
- Gate run 1 (merged tree as committed): every model unit passed; the sanity group failed with
  `9 failed, 1482 passed, 6 skipped, 49 deselected`, all in `toy_reduce_partial[reduce_w__*partial*]` (MAX, row
  reduce, partial width): each returned the 99.0 padding fill.
- Diagnosis (DS41-561): main #60736 (018da2428e9, BH fast reduce) unpacks only scaler face 0 for MAX REDUCE_ROW
  (llk_unpack_AB_reduce.h `per_face_scaler = REDUCE_COL`). The branch-only partial scaler masks columns 16-31 in faces
  1/3, so that mask is lost. Main has no partial row-scaler callers, so main itself is unaffected.
- Fix (NON-MODEL, results/NONMODEL_inventory.md): BH LLK template flag `per_face_row_scaler` (default false) on the
  unpack/math reduce init plus the BH llk_api wrappers. kernel_lib `reduce_init_partial_row_scaler` sets it only for
  partial MAX REDUCE_ROW calls (after reduce_init and after an accumulator reload). Decision: opt-in rather than
  changing #60736's default, so main's faster path and every model kernel stay as they were (the ds41 sparse_sdpa
  relies on the reduce MOP; the comment is in llk_math_reduce.h).
- Gate run 2: PASS, all 12 units. Sanity `1491 passed, 6 skipped, 49 deselected` (Blackhole Galaxy, one chip;
  Wormhole unverified until CI). The 306 err/top5/determinism values are bit-identical to MG.1. Every ladder b2b
  cell is 0.2-2.0 ms faster than PL.13, with 0 new programs. Report: results/MG.2_report.md.
- Per-chunk values (rule 20): none touched (JIT LLK / kernel_lib init, default off on every model path).
- Gotchas: (1) the sanity group rewrites tracked report.md files under tests/ttnn/unit_tests/operations/examples and
  ttnn/ttnn/operations/examples; restore them with git checkout after a run (they are outside the task's paths).
  (2) Any tree change reruns every unit (code key = whole tree), and the gate runs the model units before the sanity
  group, so a sanity-group fix costs the whole gate again (~2 h 15 min).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MG.2 --spec $BRINGUP_SPEC --check`.

## SP.1 (perf role, attempt 1, 2026-12-14): ds41 sparse_sdpa onto main's sparse_sdpa @ 05a10441d31

- Expected saving a chunk (written before the first device run of the new code): device -1 to -2 ms (the compressed
  layers' ROW_BFP4 sparse_sdpa, ~0.45 ms a call (DS41-378) x the compressed layers of a chunk, -5 to -10 %: main's
  QK / PV / SALAD batches over DEST columns, the q_groups == 1 exp on MATH, the split first-Q fetch; main's sink-free
  normalize and its KV staging (scaled-FP8 only) do not apply to DS41's calls, which all carry a sink); host 0 (same
  launches, same program count).
- Needs no full load for the op probe: tests/perf/test_sp1_sdpa_probe.py is mesh-only (BATCH_SHARED, synthetic DS41
  shapes); the ladder cells need the model because the walls are model-level (MG.1's ladder is the 'before' side).
- Method (DS41-559): `git archive` of stock sdpa at d8954a394ca (base) and 05a10441d31 (main) into /tmp/sp1/{base,theirs},
  each through fork_op.rewrite + isolate_namespaces("bringup::ds41") + fix_relative_includes (script /tmp/sp1/rw.py,
  not kept). The base copy equals the fork on every file the fork never changed, so `git merge-file` per file was
  exact: 2 clean, 9 with conflicts; resolved by taking main's file and porting each fork delta by hand.
- Decisions: (1) main's `sparse_sdpa::tuning` un-nested (DS41-563). (2) A per-chunk K CB on main's template-CB
  matmuls: UNPACK from the runtime CB, MATH with cb_k_in's geometry (DS41-562; replaces the fork's full_tiles variant
  in sdpa_streaming_common.hpp, DS41-414). (3) The request struct got a `window` word (TOPK / WINDOW), set on every
  request (send_gather_request writes every field: DS41-425's lesson). (4) Writer accessors: out, kv, sink, q (main),
  then the window; the staging xy words after the last accessor. (5) KV staging left scaled-FP8 only (DS41-564,
  hot131k). (6) The precision-only options (high_precision, fp32_output, fp32_scores, bf16_probs) dropped with their
  fork test: no caller since FIX.8, and main rewrote the code they patched; the output is BF16 for every q (main).
- Gotchas: (1) one build per side: the resident runner restarts on any C++ / kernel change (a device open each); the
  off side = `git stash push -- ttnn/ttnn/bringup/ds41/sparse_sdpa` + move the new untracked sparse_sdpa_tuning.hpp
  away + ./build_metal.sh, and back. Never leave sources and the built .so on different sides (the runner would JIT
  the new kernels against the old host code). (2) `resident submit --cmd` joins runs with `&&`, not `;`. (3) The
  commit-hook run (pre-commit stashes unstaged changes) lost an untracked results/*.md once: write reports after it
  or re-check they exist.
- Probe: results/probes/SP.1.json (pays): op -3.1 to -4.1 % a compressed-layer call, -1.5 % window-only, every
  output bit-identical to the committed fork; model (layers 0-20, 4x2k steady) device 79.28 -> 79.26 / 96.69 -> 96.01,
  wall flat. results/SP.1_report.md has the delta table and both tables.
- Core map (rule 18): unchanged: the op's reader / writer / compute on max_grid 11 x 10 = 110 cores (matmul on all
  110, as before); main's staging multicast is not built for DS41's formats.
- Per-chunk values (rule 20): kv / window / q / index / output addresses and KV_ROWS are common runtime args refreshed
  on a cache hit (main + the fork's window slot); the lane map is a runtime value (kv_lane_map_runtime); main's new
  program-key words (k_slabs, stage_pages, block_shift) are 0 for every DS41 call, so no program per position.
- Re-run: op probe `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "SP1_SIDE=new
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_sp1_sdpa_probe.py"`;
  gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate SP.1 --spec $BRINGUP_SPEC --check`.
- Gate --check: PASS, all 11 units (~70 min; the deep sweep 33 min). 305 / 306 accuracy metrics bit-identical to
  MG.2 (determinism_s differs: a duration); device -0.34 ms a chunk mean over the 16 ladder cells, walls in noise,
  0 new programs. Ladder side by side with MG.2 in results/SP.1_report.md.

## MO.2 (perf, attempt 1, 2026-12-14): main's MoE head (#68566) + #66734 / #66282 parts ported into ttnn.bringup.ds41.moe_block

- Expected saving a chunk (written before the first timing): device -0.4 to -1.0 ms (moe_head ~0.6-0.9 ms a MoE layer
  x 20 layers; #68566 is -3..-7 % on GLM-5.3 / K3 heads at 6-7 KB payloads: half-sync DEST lets the packer overlap
  the next window, deferred relay finishes free the 2nd row chunk's gate / up (DS41's 8192 head has 2 row chunks),
  port groups of up to 8 packets at the 6208 B payload, logits in whole 6208 B packets, not 4096 B fp32 tiles);
  host 0 (same launches, one program a mesh as before).
- Needs no model load for the op probe and the accuracy regression (mesh-only tests: tests/perf/test_mo2_head_probe.py,
  tests/test_moe_head_scatter_columns.py, tests/test_p17_moe_plan.py); the model cells need layers 0-20 because every
  MoE layer runs the head (the changed op), and the gate's walls reuse that load.
- Taken from main (git log 0ca592301f0..05a10441d31 -- .../experimental/moe_block): 09ef5b5c508 (#68566), 0b4017db0ce
  (#66282: the fork's args_table.cpp still used the deprecated no-arg mesh_command_queue), 6b3b3383965 (#66734:
  Softmax router score, flat planner ring fallbacks; DS41's plan unchanged). #66116 left out (as MO.1).
- Method (DS41-559, scripts /tmp/mo2/{mech.py, fix.py, resolve.py}, not kept): mechanical copies of 0ca592301f0 (base)
  and 05a10441d31 (theirs), #66116 reverted (patch -R) in both, fork_op.rewrite + isolate_namespaces + the
  `tt::tt_metal(::distributed)::bringup::ds41` / `ckernel::sfpu::bringup::ds41` un-nesting + clang-format 19.1.4. Base
  vs fork 649 lines (MO.1: 645): only deltas. git merge-file on the 24 changed files: 18 clean, 6 conflicts.
- Decisions: (1) the head's fp32-tile payload check retired (main's logits stream splits by bytes). (2) ReduceScatterPlan
  takes both main's defer_relay_finishes and the fork's column_halves. (3) router_canonical_sum kept: #68566 does not
  change the router's reduction order or the arrival slot layout. (4) New delta: no deferred relay finishes with
  column_halves (DS41-565): the columns scatter (packed chunks) measured +9 % with them, -0.8 % without.
- Weight cache: test_p17_moe_plan packing key pe43c82f09b5 (full key 101f3992dbfe) unchanged: no rebuild.
- Gotchas: (1) one build a side (SP.1's recipe: `git stash push -- ttnn/ttnn/bringup/ds41/moe_block`, build, probe,
  `git stash pop`, build); the resident runner restarts itself on each build. (2) Per-call wall of moe_head (~0.3 ms)
  is close to its host enqueue: time it with the real-time profiler (testing/profiler rt), not the wall. (3) The first
  mech.py run left the `::bringup::ds41` nesting in 7 files though the same replace ran: re-run fix.py and diff the base
  against the fork before merging.
- Probe: results/probes/MO.2.json (pays): moe_head 0.286 -> 0.273 ms (rows scatter), 0.264 -> 0.262 (columns scatter),
  bit-identical; model 4x2k steady device 79.26 -> 79.08 (131k), 96.01 -> 95.68 (1M), walls within noise.
- Core map (rule 18): unchanged (head 88 / 110 matmul cores; routed 80).
- Per-chunk values (rule 20): none touched; port group, logits packet bytes and deferred flags are plan / compile-time
  values fixed at open.
- No switch: a C++ sync; the off side is the committed code (as MO.1).
- Re-run: op probe `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "MO2_ITERS=100
  MO2_SAVE=/scratch/$USER/mo2/out/new scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_mo2_head_probe.py"`; regression tests/test_moe_head_scatter_columns.py,
  plan tests/test_p17_moe_plan.py (P17_PLAN_DUMP); model probe: MO.1's command with WD1_OUT=/scratch/$USER/mo2/mo2_on.json.gz;
  gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MO.2 --spec $BRINGUP_SPEC --check`.
- Gate --check: PASS, all 11 units (4457 s); err_final_hidden_c8192 0.1387470026021835 / 0.13377364837023156 (= SP.1),
  determinism 0.0, 0 builds after warm-up; ladder device -0.07 ms a cell mean vs SP.1 (noise).
- OUTPUT CHANGE (owner rule 2026-12-05, reported, not reverted): test_chunk8192_reference's err_state_topk_idx at the
  re-index layers L28 / L32 / L36 moved (0.13317502 -> 0.13317460, 0.13470972 -> 0.13471472, 0.12271196 ->
  0.12271661; a re-run on the same build repeats MO.2's values: deterministic). Every other state, every err_layer and
  the final hidden bit-identical; the moe_head op bit-identical. Not isolated (DS41-566); serving never runs those
  layers (DS41-556). Re-run: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task MO.2
  --results /scratch/$USER/mo2/rerun --cmd "BRINGUP_CHUNK=8192 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/packed/test_chunk8192_reference.py"`.

## SP.2 (perf, OWNER 2026-12-14): sparse_sdpa fork = main's sparse_sdpa + a thin diff; ROW_BFP4 in main's KV staging
- Expected saving (the estimate from SP.1's data, written down only after the op probe: an omission): device only,
  and only if the model's picks repeat:
  SP.1's synthetic hot131k (every pick in one block) bounds it at ~-4 % a compressed call (~-0.3 ms a chunk on 19
  calls), minus staging's own sample / plan / copy / two barriers; host 0 (no launch, no host work added).
- What: (1) `gather_bfp4_records` takes main's KvStage: a pick inside a staged block reads its copy in a core's L1 (a
  record = a kv page = a staged slot), the rest DRAM; the reader / writer pass `stage`; the sampler reads the top-k part
  of `[window | top-k]` lists (`window_keys`). (2) select_plan stages any kv gathered row by row from its pages
  (`OpDims::stage_row_bytes`: scaled FP8 as main, ROW_BFP4 records); main's sampler / planner / cost model / copy /
  table unchanged; the K FIFO depth sweep stays scaled-FP8 only. (3) `max_grid` left the device op: the host API turns
  it into main's `sub_core_grids` (same program; out of params / hash). (4) `kv_staging` op option (default True) +
  Setting SDPA_KV_STAGING (on): the A/B switch, read per call in tt/packed_onecall.sdpa_lanes and
  TtSparseAttention._sdpa (ROW_BFP4). NOT in hooks.batch_call_settings (bringup/hooks.py is outside SP.2's paths): a
  held model takes the value its load froze unless a test flips it (packed_common.switch, as the probe does).
- Probe (results/probes/SP.2.json, pays): synthetic random picks (test_sp2_sdpa_probe.py) +3 to +9 % with staging on;
  the model's real picks (test_sp2_model_probe.py, layer 2 captured in the chunk, 4x2k): in the chunk 0.5679 -> 0.4414
  ms (-22 %) at 131k, 0.5665 -> 0.5444 (-4 %) at 1M; walls (layers 0-2, 2 calls) paired -0.11 / -0.15 ms (noise
  +-0.8). Every layer byte-identical off / on; 0 builds after warm-up. DS41-567 (real picks are bank bound).
- Decision: SDPA_KV_STAGING default on (main's planner decides per call, no format special case). Off = SP.1's bytes
  and time (kv_staging=False: c131k 0.4171 vs SP.1 0.4162, c1m 0.4129 vs 0.4125).
- Gotcha: the 1x8k packed cell never calls sdpa_lanes (its compressed attention goes another way); the probe's
  capture only covers sdpa_lanes cells.
- Per-chunk values (rule 20): none added. The staged block list is device data (core 0's plan, multicast); the plan's
  stage_pages / block_shift depend on free L1 and the lane buffer's fixed capacity (532480 rows), not on the chunk:
  0 program builds after warm-up in the probe.
- Core map (rule 18): unchanged (110 cores, max_grid 11 x 10; staging copies are data movement on the same cores).
- Re-run: op `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task SP.2 --cmd
  "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_sp2_sdpa_probe.py"`;
  model: the same with the gate's packed env (test_packed_walls' unit) + `SP2M_LAYERS=3 SP2M_N=10` and
  tests/perf/test_sp2_model_probe.py; gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate SP.2 --spec
  $BRINGUP_SPEC --check`.
- Gate --check: PASS, all units (4633 s); all 297 accuracy metrics = MO.2 (the committed code) bit for bit;
  determinism 0.0; 0 builds after warm-up; ladder device -1.00 ms a cell mean vs MO.2 (14 of 16 lower), walls in noise
  (results/SP.2_report.md). Diff vs main: main's copy built as DS41-559 / DS41-563 (/tmp/sp2/main, not kept).

## IX.4 (perf, attempt 1): indexer_score + topk_large_indices = main @ 05a10441d31 + a thin diff

- Expected saving (written before measuring): the block path (plain indexers at >= 196608 / 262144 keys) goes from 5
  ops (PB.FBM compute maxes -> block_max_bf16 -> top blocks -> block_gather -> top-k -> block_keys) to 2 (the score with
  main's block_max_output -> main's two-level topk_large_indices): host -4 launches a block-path indexer call (~0.2-0.3
  ms host a call, ~3 plain indexer layers a chunk at 1M: ~0.5-1 ms host a chunk); device: the block top-k ~0.75 ms a
  call committed vs main's two-level (#68623: 671 us, 160 rows, 1M random) ~0.6-0.8 ms; the score's maxima main's pool
  + L1 slices vs PB.FBM's ~0.36 ms a call at 1M: +-0.2 ms. Net expected 0 to -1 ms a chunk at 1M, 0 below the block
  threshold (the plain path's programs only change by main's #68916 row MOP on the HiFi2 path, unused by default).
- What: (1) both forks re-based by a 3-way merge (DS41-559's method): base = main @ d8954a394ca (the forks' last
  sync) through fork_op's rewrite + isolate_namespaces + fix_relative_includes, theirs = main @ 05a10441d31 likewise,
  ours = the committed forks; git merge-file; topk 2 conflict hunks, indexer_score 18 (resolutions:
  results/IX.4_report.md "Mapping"). Main's block_max_output (#68623), matmul_block_k row MOP (#68916), fence per DRAM
  bank (#67984), two-level topk_large_indices come in. (2) Fork deltas on main: topk `selection_k` (two-level for any
  k <= 2048 at K' 2048); indexer_score: main's maxima pool reads the transposed-back bf16 tiles under qk_transposed
  (exact, DS41-389); the writer epilogue on main's LogicalRuns, its args after main's maxima words (CT `ep_arg0`).
  PB.FBM's block_max_compute KEPT next to main's block_max_output (main's measured slower, DS41-568).
  (3) Model: Setting INDEXER_BLOCK_TOPK (load-time; fbm default = the committed path; chain = main's maxima + the
  chain; two_level = main's maxima + main's two-level top-k), tt/indexer.py (block_topk_mode, two_level_fits,
  TtIndexer.main_maxima / bsel_epilogue / block_topk). (4) Fork tests: tests/unit/test_block_max_output.py (new),
  test_held_mesh.py runs both maxima checks; model wrapper tests/perf/test_il1_fork_check.py likewise.
- Probes: op tests/perf/test_ix4_probe.py (committed build vs rebased build, one process each: every score / epilogue /
  top-k byte equal; fbm time = committed; chain +0.6..+0.8, two_level +0.8..+0.9 ms a call at 1M); model
  tests/perf/test_ix4_model_probe.py (layers 0-2, steady + resumed, all three modes one load: chain == fbm bytes, 0
  builds; chain / two_level +0.1..+0.5 ms a 1M cell). Numbers: results/IX.4_report.md.
- Verdict: NOT written. `probe write --verdict pays` refused (summed model cells not faster: the 1M cell +0.44 ms vs
  SP.2's record is cross-load noise); the change is a merge (time-neutral, byte-identical default), the case for an
  owner / overseer `waived`; no_gain would revert the owner-mandated rebase. Gate not run (it needs the record).
- Gotchas: kernels JIT-compile from the tree: capture the committed op's numbers BEFORE switching the fork sources
  (done: /scratch/dnijemcevic/ix4/op_committed.json). Fork-folder test files are refused by the resident runner
  (plan_from_cmd): run them through a model test wrapper (tests/perf/test_il1_fork_check.py). bringup/hooks.py is not
  in this task's paths: INDEXER_BLOCK_TOPK is load-time; the probes flip the snapshot (packed_common.switch).
  ttnn.bringup.ds41.block_max_bf16 stays (fbm). Random-data block-vs-plain overlap is ~0.99 from bf16 ties at the
  512th score: judge with the tie-aware count (ids differing beyond ties = 0), K-42.
- Per-chunk values (rule 20): none added. chain / two_level: main's maxima buffer is allocated at load (setup) when the
  mode is not fbm; the two-level top-k takes each chip's valid length as the existing device tensor (packed) or the
  scalar kv_len (single, as the plain top-k), cutover 0 (a constant); 0 program builds after warm-up (model probe).
- Core map (rule 18): unchanged (the score's matmul cores within max_grid 11 x 10; main's maxima pool runs on the same
  compute cores, its slice writes are data movement; topk_large_indices has no matmul).
- Re-run: op `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task IX.4 --cmd
  "IX4_OUT=<json> <test_packed_walls' env> scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_ix4_probe.py"`; model: the same with
  tests/perf/test_ix4_model_probe.py (IX4M_CELLS, IX4M_N); fork checks: tests/perf/test_il1_fork_check.py; gate (after
  a waiver): `PYTHONPATH=$PWD python -m models.demos.common.bringup gate IX.4 --spec $BRINGUP_SPEC --check`.

## IX.4 (perf, attempt 2): the isolation test for the off-by-default INDEXER_BLOCK_TOPK modes

- Attempt 1's gate passed all 11 units and failed only on F339's isolation reach: tt/indexer.py two_level_fits and
  TtIndexer.main_maxima (INDEXER_BLOCK_TOPK chain / two_level, default fbm) are never run by the gate's isolation units
  (fast tier, deep sweep, served isolation: histories far below the block path's 196608-key threshold, mode fbm). No
  model or fork code changed in this attempt (F348); the 11 units stay kept (`gate --status`).
- Added tests/packed/test_ix4_block_topk_isolation.py (ISOLATION_TEST = True, BATCH_SHARED): the fast tier
  (test_packed_fast_tier.run_tier: its requests, chunks, bystanders and == 0 checks) with indexer.force_block_select(True)
  and indexer.block_topk_mode patched to "two_level" (monkeypatch) for the tier; bench + runtime.compile built inside.
  Why a patch, not packed_common.switch: DS41-570 (INDEXER_BLOCK_TOPK is in hooks.batch_settings, not
  batch_call_settings, so flipping its env made batch.shared_model ask for a fresh process and a 40-layer load).
- Result (8x4, resident runner, the fast tier's gate env + the gate's tracer env): 26 segments vs alone: outputs 0
  (max |diff| 0.0), served 0, acks 0, bystanders 0, fallback 0, one-ring layers [2, 8, 14], 0 programs built after
  warm-up in 31 serving calls (453 s); hits two_level_fits 254 / 256, main_maxima 468-476. (The first, switch-based
  version passed the same way in a fresh process.)
- `gate IX.4 --check`: every unit reused; still FAIL on reach, because the gate judges reach only from its own units
  and the new file is not one. NEEDS THE OVERSEER: add to IX.4's gate cmd (tasks.yaml) `BRINGUP_CHUNK=8192 <the fast
  tier's env> scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/packed/test_ix4_block_topk_isolation.py`. The other way, a test added to
  test_packed_fast_tier.py (FIX.50's pattern), stales all 11 kept units (F175: the under-test key covers every gate
  test file; checked with `gate --status`).
- Per-chunk values (rule 20): none (a test only).
- Re-run: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task IX.4 --cmd
  "BRINGUP_CHUNK=8192 <test_packed_fast_tier's gate env> scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/packed/test_ix4_block_topk_isolation.py"`.

## FK.1 (perf, attempt 1): the remaining ds41 forks of main ops = main @ 05a10441d31 + a thin diff

- Expected saving per chunk: 0 device, 0 host (a merge of main's sources; owner rule 24). The probe checks it is not
  slower and byte-identical.
- Forks with a main source not yet synced: update_padded_kv_cache (d8954a394ca -> 05a10441d31: #67064) and
  high_bw_all_gather (31ede48ef96 = main d8954a394ca content -> 05a10441d31: #66944, #67595, #68624). embedding and
  rotary_embedding_indexed: main unchanged since their d8954a394ca sync (already main + deltas; CHANGELOG note only).
  indexer_score / topk_large_indices (IX.4), sparse_sdpa (SP.1), moe_block (MO.2) were done; the rest are own ops
  (list in results/FK.1_report.md).
- Method (DS41-559): fork_op.rewrite copies of main at base and theirs (/tmp/fk1/tools/mkcopy.py), base vs fork =
  the deltas, `git merge-file` per file. upkv: 1 conflict (writer; main's shared local_cache_offset used by the PF.4
  loop); main's read_padded_kv_cache carried unchanged (needs DS41-419's qualified chip_lookup_table /
  chip_mapping_hash). hbag: main's #68624 and PF.2 both took common-arg word 8 -> main keeps 8 (active_below), the
  rank stride moves to 9; #66944's placement lambda reads send_noc's NoC from GatherPlan.placement_noc (main's capture list unchanged); main's full Python API restored
  (the cleaned entry point dropped), the fork's two options appended.
- Gotcha (DS41-571): `rsync -a` back of the rebased folders after the committed-side build kept old mtimes; ninja did
  not rebuild the host .so, the JIT did take the new kernels: host / kernel common-arg mismatch -> per-run hbag bytes,
  test_hbag_send_noc failures and a model-probe hang (box recovered by the safe runner's triage). `touch` + rebuild
  fixed it; those records are in /scratch/dnijemcevic/fk1/invalid_mixed_build/.
- Probe: op level bytes identical 26 / 26 (both rebased runs), hbag -0.2 % summed, upkv noise; model level (layers
  0-2) within the load-to-load band. The model probe's layer digests are not stable between two runs of the same
  build (rebased vs rebased_b): do not use them across builds. No probe record written (merge, time-neutral: the
  overseer's / owner's waiver, as IX.4). `gate FK.1 --check` did not refuse and ran: PASS (11 units, 319 checks,
  determinism 0.0, isolation reach ok). Never wrap `gate --check` in `timeout`: a cut client leaves its submitted
  units running in the resident and unfiled (they ran twice here).
- Per-chunk values (rule 20): none touched (hbag gathered_active_below = 0, hashed; output_rank_stride stays a
  common arg; upkv targets / windows unchanged).
- Re-run: op `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task FK.1 --cmd
  "FK1_SIDE=<side> scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_fk1_probe.py
  models/demos/deepseek_v41_flash_d_p/tests/test_hbag_send_noc.py models/demos/deepseek_v41_flash_d_p/tests/test_hbag_rank_stride.py
  models/demos/deepseek_v41_flash_d_p/tests/test_upkv_resync.py"`; model: `<test_packed_walls' env> FK1_SIDE=<side>
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_fk1_model_probe.py`;
  the committed side = `git checkout HEAD -- <the two fork folders>` + ./build_metal.sh (then restore WITH touch).

## MW.1 (perf, attempt 1): main's block_max_output writer sends batched runs

- Expected saving (written before measuring): main's maxima writer (indexer_score block_max_output) sends a q-row's
  maxima of a unit as 32 x 2-byte NoC writes (KC 1): ~16k units x 4 q-rows x 32 = ~20k writes a core a call at 1M.
  The fix: the slice cores' L1 slots become [q_row tile][entry][32 rows] (each entry's 32 row maxima one 64-byte run),
  the sender stages a run's entries (32-bit copies) and sends one write of width x 64 bytes a lane piece; the slice
  core transposes its slot to row-major rows (32-bit pair transposes) and writes main's DRAM rows unchanged (same
  output bytes, no consumer change). Expected: the score with main's maxima from +0.7..+0.9 ms a call (DS41-568) to
  ~+0.05..+0.15 over the plain score at 1M; vs fbm (score + block_max_compute + block_max_bf16), chain's total
  (no block_max_bf16, its top-k ~0.1 ms cheaper) -0.0..-0.1 ms a call at 1M, ~0 at 131k. Per chunk at 1M (~3 plain
  indexer layers on the block path): device -0.0..-0.3 ms, host -1 launch a block-path call (block_max_bf16), ~-0.1
  ms host a chunk. 0 below the block path's 196608-key threshold.
- What (fork, ds41/indexer_score; the upstream PR shape before the deletion: writer_indexer_score.cpp +124 -57, ring
  factory +8 -11, indexer_ring_schedule.hpp +9, indexer_score_common.hpp +3 -3; /scratch/dnijemcevic/mw1/writer_pr.diff):
  (1) slice slots entry-major per q-row tile [q_row][entry][32 rows] (internal L1 layout only; DRAM rows = main's);
  send_block_maxima stages a unit's runs (32-bit copies of the pooled rows 0-15 / 16-31) and sends one write of
  width x 64 bytes a run a slice core; write_slice turns the slot into row-major rows (slot_rows_to_stage: 2 rows x 2
  entries a pair of 32-bit loads / stores, 8-row stages, two of them in the scratch) and writes main's rows; the
  posted fence restages its NUM_DRAM_BANKS rows. (2) DS41-572: slices sized by the runtime valid length, not the
  capacity (first probe: 1M parity, 131k +0.15 ms; after: parity). (3) Scratch CB sized by
  indexer_ring_schedule::block_max_scratch_bytes (CT arg 11 renamed block_max_scratch_bytes).
- Then (probe pays, parity at every shape): INDEXER_BLOCK_TOPK default chain, values chain / two_level (fbm gone);
  PB.FBM's block_max_compute (I2) removed from the fork (compute row-max reduce, reader scaler, writer strip copy, CBs,
  defines, validation, hash, API arg); ttnn.bringup.ds41.block_max_bf16 deleted (folder, nanobind registration, INDEX
  entry, its test_block_select cases); tt/indexer.py: bsel_buffers holds only the gathered scores, block_topk reads
  main_maxima; model tests moved to block_max_output (test_indexer_resync, test_il1/iz1_fork_check,
  test_iz1_score_zones, the IX.4 / MW.1 probes' sides). Not touched: the legacy flat forks
  (ttnn/ttnn/bringup/indexer_score's block_max_compute, ttnn/cpp/ttnn/operations/block_max_bf16: DS41-475, F327),
  bringup/hooks.py (a comment naming INDEXER_BMAX_COMPUTE; not in this task's paths), the frozen gate test
  test_ix4_block_topk_isolation.py (its docstring still calls fbm the default).
- Probe (F340): op tests/perf/test_mw1_probe.py (/scratch/dnijemcevic/mw1/op_probe2.json), model
  tests/perf/test_mw1_model_probe.py (/scratch/dnijemcevic/mw1/model_probe.json); record results/probes/MW.1.json (pays).
  Numbers: results/MW.1_report.md.
- Per-chunk values (rule 20): the slice partition (slices.entries) is derived on the device from the writer's kv_len
  (common runtime arg / metadata mailbox, as before); no new program attribute, no host table; 0 builds after warm-up
  (model probe).
- Core map (rule 18): unchanged; the maxima pool on the score's compute cores (inside max_grid 11 x 10), the sends /
  transposes on their writer RISCs (data movement).
- Re-run: op `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task MW.1 --cmd
  "MW1_OUT=<json> MW1_MODES=chain,two_level <test_packed_walls' env> scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_mw1_probe.py"`; model: the same with test_mw1_model_probe.py;
  fork checks: tests/perf/test_il1_fork_check.py; gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate
  MW.1 --spec $BRINGUP_SPEC --check`.

## TK.1 (perf, attempt 1): main's two-level topk_large_indices narrowed for k <= 512

- Expected saving (written before measuring): the chain (top-512 of the [Sq, T / 32] maxima, block_gather of 512 x 32
  scores to a [Sq, 16384] DRAM row, top-512 of it, block_keys) is 4 launches and a DRAM round trip of the gathered
  scores (256 rows x 32 KB = 8 MB a chip a call); the narrowed two-level program does the same selection in one
  launch (stage 2 at K' 512 on the maxima, the gather into the compute's input CB, stage 3 at K' 512 on 16384
  candidates, the remap in the writer). DS41-569's 0.81 ms (K' 2048: 2048 blocks, 65536 candidates) should fall to
  ~0.45-0.55 ms a call at 1M (chain 0.65) and ~0.40-0.45 at 131k (chain 0.52). Per 1M chunk (3 plain indexer layers
  on the block path, 1x8k / 4x2k): device -0.3..-0.6 ms, host -3 launches a call (~-0.1..-0.3 ms a chunk). 0 below
  the block path's 196608-key threshold.
- What (fork ds41/topk_large_indices, the upstream PR shape: two_level.hpp +29 -12, program_factory.cpp +23 -9 (+ the
  clang-format wrap), program_factory.hpp +12 -3, device_operation.cpp +2 -2): `selection_k(k, true)` = 512 for k <= 512
  (else 2048); topk_two_level::chunk_keys = the kernel define TOPK_TWO_LEVEL_CHUNK_KEYS (the program's K', default 2048),
  everything derived from it unchanged in form; host-side `min_width_for` / `max_width_for` / `table_page_bytes_for` /
  `staging_bytes_for`(K'); the stage-3 remap reads a K' 512 index row slice for slice (it is untilized in rank order,
  32 slices); the scratch CB exists for every two-level program. Main's kernels otherwise untouched; the K' 512 stages
  run on the fork's K' 512 split segmented body (IX.4 delta T1). Widths at K' 512: [16416, 524288] (DS41's 1M capacity
  is 524288 at ratio 2 / chunk 8192: exactly the top).
- Then (probe pays at every shape): INDEXER_BLOCK_TOPK = two_level (its only value); deleted: the chain in
  TtIndexer.block_topk (signature now (logits, t, keys_vl)), bsel_buffers / _bsel (the gathered-scores buffer),
  ttnn.bringup.ds41.block_gather and block_keys (folders, their tests, nanobind registrations, INDEX.md entries);
  use_block_select and setup also require two_level_fits(t, topk) (outside the narrow widths: the plain top-k; every
  DS41 box's capacity fits). tests/test_indexer_block_select.py now reads both id lists to the host and a chip's scores
  only when a row's sets differ (it used block_gather / block_keys block 1 as device gathers). IX.4 / MW.1 probe tests:
  block_topk's new keyword, sides filtered by the setting's choices.
- Left as is (follow-ups): the glued derive still writes each chip's valid length in blocks (douts[GLUED_SEGS], the
  chain's first top-k read it; a native derive section, chunk_program) - unused now; gather_hide's TOPK_COVER_A 0.6 /
  BSEL_TOPK_COVER_MS 0.5 were measured on the chain (0.62-0.64 ms of steps at 1M; the block top-k is now ~0.44 ms):
  a re-tune candidate. The legacy native ttnn/cpp/ttnn/operations/block_gather, block_keys: not DS41's (F327).
- Probe (F340): op tests/perf/test_mw1_probe.py MW1_MODES=chain,two_level (/scratch/dnijemcevic/tk1/op_probe.json),
  model tests/perf/test_mw1_model_probe.py MW1M_SIDES=chain,two_level (/scratch/dnijemcevic/tk1/model_probe.json), both
  in one submit before the deletion; record results/probes/TK.1.json (pays). Op test: tests/test_tk1_two_level_narrow.py
  (wraps the fork's tests/unit/test_two_level_narrow.py: 12 cases, 17 s on the held mesh).
- Per-chunk values (rule 20): the keys' valid length (valid_length int on the single path, the derived per-chip
  valid_length_tensor on the glued path) is a runtime arg / device data as before; K' and the width are hashed program
  attributes fixed by k and the capacity (load-time shapes): 0 builds after warm-up in every probe cell.
- Core map (rule 18): no matmul; the top-k on the whole grid (sub_cores; a gather-hide region's compute sub-device), as
  the chain's top-k / gather / keys ops were.
- Re-run: op `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task TK.1 --cmd
  "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_tk1_two_level_narrow.py"`;
  probe (the chain side needs the pre-TK.1 tree): `MW1_OUT=<json> MW1_MODES=chain,two_level <test_packed_walls' env>
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_mw1_probe.py`;
  gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate TK.1 --spec $BRINGUP_SPEC --check` (devjob).
- Gate (`gate TK.1 --check`, one run after the hooks): every unit's metrics pass (determinism 0.0, 0 builds after
  warm-up, all err / top5 limits, isolation outputs 0); FAIL only on F339 reach: tt/indexer.py:block_topk_mode line
  244, a docstring-only hunk the check reads as code (DS41-575). block_topk_mode is dead in the model now but the frozen
  test_ix4_block_topk_isolation monkeypatches it (must exist). Not changed (F348): waiver asked in results/TK.1_report.md.
  Ladder vs MW.1: 1M tok/s +0.6..+1.5 % every cell, indexer_gather (0.9 ms a 1M chunk) gone, indexer_topk 0.75 -> 0.64.

## LF.1 (perf role, test-only): long-history paths forced on, checked vs the golden in every gate
- Expected saving per chunk: none (device 0 ms, host 0 ms): a test-only change; no model / fork code touched. ab_mode
  none: no probe record (core/probe.is_perf_pick, F304).
- Needs the full 40-layer accuracy load because the check is every layer + final norm + top-5 vs golden chunk_10 (as
  test_packed_reference); it shares that load (BATCH_SHARED, no BATCH_MAX_SEQ: test_packed_reference's max_seq).

## LF.1 (perf role, test-only, attempt 4): long-path consistency vs the served env; DS41-576 localised
- OV-142: side s of tests/packed/test_long_paths_consistency.py is now the gate's env unchanged (the packed stack incl.
  PACKED_LONG_HIDE=on); long hiding is back in the forced set of both tests (call-time PACKED_LONG_HIDE=on +
  gather_hide.Hide._long_items -> True + index_keys.DECODE_WIDE_ROWS -> 0, module hooks, no reload).
- Sides (all call-time, one load): a all off; c block forced (BSEL_CHECK tie check); s served; fe block + engine
  (GATHER_ENGINE_ALWAYS); fl block + PB.6L; fla plain top-k + PB.6L; ag (when fla != a) all off with only the
  in-region plain top-k calls of fla on the region grid (cores.nonmm_on_mm_grid), each tie-checked vs the whole grid.
  262k single: c / fe force the block top-k and the single engine (3 / 3 eligible calls taken, engine 1).
- DS41-576 finding (overseer's "real bug"): not data movement. fl == c byte for byte at 262k and 1M (the plan's pieces
  move data exactly); fla == ag byte for byte; ag's 110-core vs 120-core top-k of the same scores: 124 of 8192 rows
  differ, all 512th-value set ties, 0 mismatches (L2, the one plain top-k PB.6L puts in a ('topk', 2) region).
  DS41-427 (tie order follows core count) is the cause; the brief allows tie-only differences, so the test passes
  that case and fails any difference ag does not explain. Wide decodes: a no-op under POS_DYNAMIC=on (the decode is
  whole-grid already, index_keys._decode `whole`); the glued path decodes through batched multi-target calls.
- Bug fixed in my own test: the differing-record list was sorted by str, which hid L2 behind L10 ('out', 10 < 2).
- Harness gotchas (fixed test-side): DS41-577 (BRINGUP_POS_TOKENS tags `<m>_limit` after `_limit`: record gated names
  with it unset, `_rec` / `_untagged`, e2e_limits.check included); DS41-578 (glued chunk: lane_rows reads a short lane's
  wrong rows; final norm through rd.lane_off + model_rows); BATCH_MAX_SEQ must stay a one-line literal (core/batch
  SEQ_MARK; black wrapped it with a long comment -> shared load too small, NeedsFreshProcess); the resident drops test
  modules from sys.modules, so `importlib.reload` of another test module fails at collection; the block-top-k checker
  skips the packed chunk's padding rows (555 differ there, garbage queries).
- Gate: `gate LF.1 --check` PASS (determinism 0.0; forced reference 321 s; consistency 627 s, lc_*_paths_on 1 x 4).
  Numbers: results/LF.1_report.md.
- forced_reference: runs def (gate env) / lf (block + engine) / lf_blk (block, checked) / lf_long (block + PB.6L
  forced: plan, pieces, regions asserted); every layer on the decode-loaded model through _every_layer (host lists).
- Per-chunk values (rule 20): none (tests only). Expected saving: none (test-only).
- Re-run: `gate LF.1 --check` (devjob); DS41-576 reproducer: `LC_POS=262144 LC_CASES=4x2k <the gate env>
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/packed/test_long_paths_consistency.py`
  through `resident submit --task LF.1` (~6 min on a held model).

## PT.1 (perf role, test-only): IQ.1 q-chunk probe repointed at main's block maxima
- Expected saving per chunk: none (device 0 ms, host 0 ms): a test-only change; no model / fork code touched. ab_mode
  none: no probe record (core/probe.is_perf_pick, F304).
- Repointed, not retired: the gate's own unit is this file, and no other test does both checks. test_il2_qk_probe compares
  q chunks only for the candidate / re-index kinds (HiFi2 vs LoFi forms). test_mw1_probe / test_ix4_probe compare main's
  maxima against other epilogues, never across q chunks.
- What changed (tests/perf/test_iq1_qchunk_probe.py only): the plain indexer's block path now compares main's maxima
  (TtIndexer.bsel_epilogue -> block_max_output, [Sq, T / 32] bf16 row-major): every real row's [a:b, :kv / 32], q chunk
  32 vs 128 and 128 twice. The strip-major [Sq / 32 x NB / 8, 256] reshape is gone (MW.1 deleted block_max_compute).
  The candidate's fp32 [Sq, ceil32(T / 8)] check is unchanged in form. The calls now pass `**ix.score_qk`, as
  _index_dynamic does (IL.1 / IL.2 LoFi transposed tiles), so the test runs today's call. Every compared call writes
  its maxima into a fresh buffer that ttnn.full fills with -1e30. A block that one side leaves unwritten is therefore a
  difference, not uninitialized bytes (DS41-522 bits kept). _diag is now per row for the row-major maxima. The JSON
  rows carry `maxima` (main_bf16 / cand_fp32 / None).
- Result (gate unit PT.1, held model, /scratch/dnijemcevic/iq1/op_probe.json): iq1_mismatch 0 in all 12 cases (2
  kinds x single / 4x2k / mid x 131072 / 1024000). The block path (main_bf16) is taken at 1024000 only (below the
  packed threshold at 131072). Timings (q chunk 32 / 128, ms a call): plain 131k 0.98 / 0.88, 1M 6.66-6.84 / 6.12-6.39;
  candidate 131k 2.65-2.84 / 2.22-2.43, 1M 20.6-20.9 / 17.4-17.6.
- Per-chunk values (rule 20): none (test only). Kept the shared helpers (_bits, _layouts, _words) that
  test_il2_qk_probe imports.
- Re-run: `gate PT.1 --check` (devjob), or `resident submit --task PT.1 --cmd "BRINGUP_CHUNK=8192
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_iq1_qchunk_probe.py"`.

## CP.1 (perf role, measurement only): packed history-transfer plan cutoffs (basic / long hiding / gather engine)
- Expected saving per chunk: none (device 0 ms, host 0 ms). This is a probe: no model code, setting or default changes.
  ab_mode none: no probe record (core/probe.is_perf_pick, F304).
- Load: needs every executed layer (0-20 under DECODER_SKIP=decode, BATCH_LAYERS="executed") because the plans move
  the histories of sources 2 / 8 / 14 to readers up to layer 19. One load on the resident runner, through the gate.
- CPU bands (test_cutoff_bands, `bands()`): every packing's items are OwnedGroups, and the estimate keys on the longest
  segment history only. Long hiding from h >= 221184 (27 chunks, est 1.625 > 1.6 ms) and the engine from 393216, on
  every box. Sums 4x2k 885k / 1.57M, 4x1792s 1.11M / 1.97M, 8x1k 1.77M / 3.15M.
- Device (test_gather_cutoff_probe, gate unit CP.1, one load, 251 s): plans switched per chunk. basic = LONG_HIDE off
  + gather_engine.force(False). long = LONG_HIDE on + engine off + Hide._long_items forced True (as LC.1's fl side).
  engine = GATHER_ENGINE_ALWAYS=on. A wrapped Hide.__init__ asserts the plan each timed chunk took. Fresh traffic:
  untimed previous chunk, lanes rotate, position +0/512/1024/1536. 0 builds, 0 wrong plans.
- Result (results/CP.1_report.md): the engine is best or tied in every cell with h >= 262144: -0.6..-5.8 ms vs basic,
  -0.4..-1.75 vs long. Basic wins at 8x1k 131072 (resumed +1.1 / +1.3 for long / engine, 7/8 rounds). Exposure under
  basic follows the longest history, not the sum (DS41-579), so one cutoff on the sum cannot fit both packings. Long
  hiding wins nowhere: two modes (basic / engine) on the longest history are enough on this evidence, and the
  crossover lies in 131072..262144. No default changed (the owner decides).
- Per-chunk values (rule 20): none (test only). Re-run: `gate CP.1 --check` (devjob), or `resident submit --cmd
  "<gate env> scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_gather_cutoff_probe.py"`.
- Gotcha: the walls here (88-100 ms) are host-heavy (host enqueue 60-69 ms), so a device-side gain shows only partly.

## FIX.13 (overseer, attempt 4, 2026-12-15): already answered, nothing run
Started by the same unscoped orchestrator resume that OV-143 aborted as attempt 3. Attempt 1 (2026-10-29) answered the question on the device: rounding, not a bug (DS41-141, known_issues_detail.md "### FIX.13"). The owner closed it by hand (OV-22). FIX.19's per-position limit (DS41-193) passes the L20 check and removed that waiver. No code change, no device run (rule 22), gate not run.

## CP.2 (perf role, measurement only): which history quantity decides basic vs the gather engine (OV-146)
- Expected saving per chunk: none (device 0 ms, host 0 ms). A probe: no model code, setting or default changes.
  ab_mode none: no probe record (core/probe.is_perf_pick, F304).
- Needs every executed layer (0-20 under DECODER_SKIP=decode) because the gathered sources 2 / 8 / 14 feed readers up to
  layer 19 (as CP.1); one load on the resident runner through the gate. Needs histories up to 1024000 (OV-146 A / B).
- tests/perf/test_gather_cutoff_probe.py, default CELLS = OV-146's A (equal h 65536..1024000: 4x2k, 8x1k, 1x8k, single),
  C (`<case>_n<k>|<h>`: k long at h, the rest at 8192) and B (`_n1|1024000`, `_o<r>|<h>`, `_agentx`), in that order;
  JSON written after every cell (/scratch/$USER/cp2/probe.json; attempt 1's copy: probe_attempt1.json).
- OV-147 reuse: cells already in the JSON are not re-measured; only a plan they lack (long at 196608 / 262144, paired
  against a control basic stored as `basic_ctl`) and every plan's device ms (one profiled chunk after one discarded).
- 1x8k has no plan to switch: a lone segment is PackedChunk.trivial, no gather_hide.Hide (DS41-484): its plans are
  asserted "none" and the cell is a null A/B. single: basic = single_gather.force(False) (P.75 serial prefetch),
  engine = GATHER_ENGINE_ALWAYS=on (SINGLE_GATHER_ENGINE's engine), asserted from single_gather.STATS["chunks"].
- Stop rule (OV-146): a non-basic plan whose paired median is within 1x the IQR of the paired differences after 16
  rounds gets 16 more (once, the whole cell-kind, so the pairing holds).
- Gotcha: a gate --check after a passed gate is refused (F348) unless `--rerun-passed "<why>"`.
- Per-chunk values (rule 20): none (test only). Re-run: `gate CP.2 --check --unit CP.2 --rerun-passed "<why>"` (devjob);
  CP_REUSE=off measures every cell again.
- Result (gate CP.2 PASS, 2749 s, 0 builds, 0 wrong plans; results/CP.2_report.md): equal histories cross at 262144 (4x2k,
  8x1k; 4x1792s 327680); the count of long requests matters (one long among short: engine from 524288, 8x1k 1M); the
  sum predicts worst. Recommended: engine iff longest >= 393216 or >= 4 segments >= 229376 (regret 0.61 ms / 54 cells;
  shipped 12.6; one number: 229376, 3.4). single: engine ties 131k..786k, wins at 1M (917504 stays). 1x8k: no Hide
  (DS41-484): null A/B, |margin| <= 0.67 ms = the method's noise floor.
- Analysis scripts (offline, not in the tree): regret = sum over cells of max(0, chosen plan - better plan) with the
  mean of steady / resumed paired medians.

## CP.3 (perf role): two packed history-transfer modes (basic plan / gather engine), long hiding deleted
- Expected saving per chunk (written before the code, from CP.2's paired medians; the shipped plan in 221184..393215
  of longest history is PB.6L long hiding): chunks whose >= 4 segments all sit at 229376..393215 take the engine
  instead of long hiding, -0.3..-1.2 ms wall (4x2k 262144: long -0.89 vs engine -1.30 against basic; 229376: long
  +0.35 vs engine -1.67); chunks with 1-2 long segments in that band take the basic plan instead of long hiding,
  -0.5..-1.2 ms wall (4x2k_n1 262144 long +0.70, 8x1k_n1 +0.90, 8x1k_n2 +0.55 vs basic). Device: the exposed gathers,
  0..-1 ms; host: long hiding's planning (`_long_plan`, its pieces' launches) gone in those chunks. Every other chunk:
  0 (the rule picks what it picked before: basic below, engine at longest >= 393216).
- What changed: `tt/gather_engine.pick(hists, min_hist)` is the one rule (DS41-580, CP.2): engine iff the longest
  history >= min_hist OR (GATHER_ENGINE_RULE=count, default) >= GATHER_ENGINE_LONG_COUNT (4) histories >=
  GATHER_ENGINE_LONG_HIST (229376). Packed: `gather_engine.use(hists)` with GATHER_ENGINE_MIN_HIST (393216), called by
  `gather_hide.Hide.__init__` on `Hide.seg_histories()` (one start a segment, deduped by chunk-header lane: DS41-581)
  and by `runners/adapter.compile` (the warm-up's engine-off rerun of the layouts the engine takes). Single:
  `single_gather.use` calls `pick((start,), SINGLE_GATHER_ENGINE_MIN_HIST)` (917504 stays, CP.2). `Hide.mode`
  ("basic" / "engine") and `gather_hide.STATS["mode_*"]` record what each packed chunk ran.
- Off side kept selectable: GATHER_ENGINE_RULE=longest (the longest history alone). Long hiding itself is deleted
  (owner's task), so the committed code's band 221184..393215 cannot be re-run; its numbers are CP.2's (unchanged
  plans: the engine and the basic plan are the same code).
- Deleted (PB.6L): settings PACKED_LONG_HIDE; gather_hide `long_on`, `Hide._long_plan / _long_items / _long_gathers /
  _long_region / _long_flush / _loc_item / _range / _bw / _owners / _trim_keys`, `Split.region`'s after_last / cover /
  own, the piece-plan constants; history_gather `prefetch_mark / prefetch_gather_range`; owned_keys `Keys.ms_a_row /
  demand / use_plan` (the joint plan); index_keys `DECODE_WIDE_ROWS` and its grid choice (only PACKED_LONG_HIDE
  selected it; under POS_DYNAMIC=on every decode already runs on the whole grid, LF.1 section 3). Kept: `Hide._pack`
  (the engine's own pack step, owned groups only), `DEC_ROWS_US_WIDE`, `PACKS_A_REGION` (engine estimates).
- Gotcha: `PACKED_LONG_HIDE` stays in hooks.batch_call_settings as a retired name (DS41-461): the gate lines still set
  DS41_PACKED_LONG_HIDE=on; as a non-call variable it would make core/batch.model_key split the gate's units into
  another process / load. Settings ignore unknown env variables. Overseer: drop `DS41_PACKED_LONG_HIDE=on` from every
  tasks.yaml gate line (CP.3's 7 units and the other tasks' packed lines), then the hooks entry can go.
- Tests: test_long_paths_forced_reference drops `lf_long`; test_long_paths_consistency drops fl / fla / *_plan / *_wide
  and adds `fea` (a + engine forced, plain top-k): the served 4x2k@262144 chunk now takes the engine with the plain
  top-k in a ('topk', i) region on 110 cores (DS41-427), so s is checked against fea and fea against ag. Its
  shipped-path check uses gather_engine.pick. test_gather_cutoff_probe: plans long / wide and test_cutoff_bands gone;
  new unforced plans `rule` / `longest`, `CP_CELLS=cp3` (CP3_CELLS). test_cl1 / test_stateless switch dicts,
  test_gh1 / test_gather_engine_ab wrappers follow Split.region's signature.
- Probe (results/probes/CP.3.json, pays; /scratch/dnijemcevic/cp3/probe.json): new code, 21 layers, 0 builds, 0 wrong
  plans. 4x2k@262144 rule (engine) vs basic -1.72 ms wall / -1.80 device, exposed 2.99 -> 0.71; 8x1k@262144 -0.73 /
  -0.83, exposed 3.03 -> 1.85; 4x2k_n1@262144 basic either way (+0.23, noise). Re-run: `resident submit --task CP.3
  --cmd "<gate packed env> DS41_DECODER_SKIP=decode CP_CELLS=cp3 CP_PLANS=basic,rule CP_KINDS=steady CP_N=12
  CP_STAMPED=3 CP_OUT=/scratch/$USER/cp3/probe.json scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_gather_cutoff_probe.py::test_gather_cutoff_probe"`.
- Per-chunk values (rule 20): the segment starts (the chunk header's, already on the host for the descriptor) decide
  the mode on the host per chunk; both modes' programs are warmed at startup (runners/adapter.compile); nothing new
  reaches the device and no program key depends on the choice.
- NON-MODEL CHANGES: none. Gate: `gate CP.3 --check` (devjob).
- Gate: NOT RUN. `gate CP.3 --check` refuses before any device work (core/gate.one_load_errors, F283): "the gate needs 2
  executed-layer model loads ... [CP.3#test_served_isolation] [CP.3#test_no_rebuild, CP.3#test_packed_walls]: they
  differ in DS41_ENGRAM_TABLE". CP.3's test_served_isolation line in tasks.yaml lacks `DS41_ENGRAM_TABLE=resident`
  (every other task's line for that unit has it, 17 of 17; the test itself asserts ENGRAM_TABLE == resident,
  test_served_isolation.py:535; unset, a test reads mmap, F222). Overseer: add `DS41_ENGRAM_TABLE=resident` to CP.3's
  test_served_isolation command (and drop `DS41_PACKED_LONG_HIDE=on` from every gate line), then `gate CP.3 --check`.

## AB.2 (perf role, measurement only): paired A/B of GATHER_ENGINE_RULE=count (shipped) vs =longest
- Expected effect per chunk (written before the run, from CP.2 / CP.3's paired medians vs basic): in the band (>= 4
  segments >= 229376, longest < 393216) count takes the engine where longest takes basic: 4x2k 262144 -1.3..-1.7 ms wall,
  8x1k 262144 -0.7..-1.0, 229376 a tie (-0.2..-1.7, noisy), 327680 -1..-2 (CP.2: engine wins from 262144); device
  -0.8..-1.8 ms (the exposed gathers); host +0..+0.5 ms (the engine's host calls). Controls (4x2k 131072 both basic,
  1024000 both engine): 0, their paired median is the method's noise floor. No model code, setting or default changes.
- Load: needs every executed layer (0-20 under DECODER_SKIP=decode) because the gathered sources 2 / 8 / 14 feed readers
  up to layer 19 (as CP.1 / CP.2); one load through the gate (both units on the resident runner).
- What changed (test only): tests/perf/test_gather_cutoff_probe.py gains `CP_MODE` (default ab2; cp2 = CP.2's sweep and
  CP.1 / CP.3 with their CP_CELLS / CP_PLANS). ab2: plans `longest` (base) and `rule`, both unforced, switched per
  chunk; AB2_CELLS (4x2k|131072 control, 4x2k / 4x1792s / 8x1k at 229376 / 262144 / 327680, 8x1k_n4|262144,
  8x1k_n8|262144 (= 8x1k|262144, a replicate), 4x2k|1024000 control); cutoffs asserted at the shipped defaults; exactly
  CP_N rounds (no OV-146 extension); paired diffs rule - longest; `ab2_summary` (median, IQR, slower / faster, sign p,
  verdict). Metrics ab2_<tag>_h<h>_<side>_{steady,resumed}_ms, ..._{steady,resumed}_rule_minus_longest_ms.
- Result (gate unit AB.2, 572 s, 0 builds, 0 wrong plans; results/AB.2_report.md, raw results/AB.2_probe.json.gz):
  rule - longest < 0 in all 22 band cell-kinds, mean -1.20 ms steady / -1.31 resumed; win in 6 cells, tie in 5
  (8x1k_n4 a true tie -0.06 / -0.26), loss in none. 4x2k steady: -0.85 / -1.36 / -1.83 ms at 229376 / 262144 / 327680.
  Controls +-0.31 ms (noise floor). Exposed gathers 1.8-4.3 -> 0.4-0.8 ms. The replicate differs from its twin by up
  to 0.8 ms (DS41-582): judge over cells, not one cell's verdict.
- Gotcha: the report and the gz record sit in results/ beside CP.2's (the brief names AB.2_report.md; not in the
  allowed-path list). Per-chunk values (rule 20): none (test only). NON-MODEL CHANGES: none.

## MI.1 (perf role, investigation only): where routed_experts_combine's ~0.94 ms a layer goes
- Expected (written before the run): no change to model / settings / forks, so no saving of its own. Prior work says
  the call sits on a ~820 us floor on real text (DS41-303) of which the 12-expert weight stream at 512 GB/s is 467 us
  (DS41 detail "A light chip finishes its own experts at the DRAM floor"); the question is what the other ~350-450 us
  are (fixed cost, combine tail, imbalance).
- Load: needs the executed layers 0-20 under DECODER_SKIP=decode (one load, resident runner) because each MoE layer's
  routing comes from the real hidden states of the agentic_cc text at the 4x2k steady 131072 cell; the in-chunk op
  times are WD.6's record of the same cell and code (not re-measured).
- What was done (test only): tests/perf/test_moe_combine_probe.py. In the real 4x2k steady 131072 chunk, for each of the
  20 MoE layers it (a) reads back the routing (head.counts per chip), (b) re-calls routed_experts_combine on the same
  inputs 4x behind an eltwise filler (DS41-248; bit-identical outputs, chunk unchanged), (c) after the layer (arena
  freed) runs ttnn.bringup.ds41.moe_block.flat_routed_expert alone on the same rows / counts / regions / token index /
  weights (clamped SiLU, LoFi, down_fp32, y row-major to DRAM), (d) on layer 3 sweeps synthetic counts. Real-time
  profiler per program and chip. The op has no stamps of its own, and the device profiler needs its own mesh open (the
  resident runner refuses it), so the op's halves were timed instead.
- Result (results/MI.1_report.md, MI.1_probe.json, MI.1_probe_raw.json.gz; DS41-583): fused 20.13 ms a chunk
  (in-chunk WD.6 19.66) = 9.33 weights at DRAM peak + 1.57 stream below peak (438 GB/s) + 1.72 median chip's compute
  + 5.90 slowest-chip imbalance (87-137 vs 54 mean tiles) + 1.60 combine exposed. Flat op fixed cost 8 us; one expert
  6.7 us a 32-row tile (gate/up-bound, 85 % of 48-core LoFi peak). 11.1-12 of 12 experts active on every chip and
  layer. Ranked options (every one needs the owner's MoE word): balance -1..-3 (ideal -5.9), gate/up cores 48 -> ~72
  -1.5..-2, dispatch/experts overlap -2..-4, combine tail -0.5..-1, main's #69366 / #69365 sync 0..-0.5.
- Gotcha: the flat op alone cannot run while the block's arena is allocated (its own L1 arena), so the test runs it
  from a model.layer wrapper after the layer returns; the head's / dispatch's buffers still hold that layer's data
  until the next layer's head. Gather-hide regions bracket only attention, so no region is open there.
- Gotcha: the report sits in results/ as MI.1_report.md (a gate output glob, F292: the gate deletes it before it runs).
  It was written after the gate --check.
- Per-chunk values (rule 20): none (test only). NON-MODEL CHANGES: none. Re-run: `PYTHONPATH=$PWD python -m
  models.demos.common.bringup gate MI.1 --spec $BRINGUP_SPEC --check` (one load, ~4 min + 2 min).

## MB.1 (perf role, investigation only): MoE load balance over experts and chips on real traffic
- Expected (written before the run): no model / settings / fork change, so no saving of its own. Prior numbers: MI.1 puts
  the slowest chip's extra work at ~5.9 ms of a 4x2k 131072 chunk (ideal balance to the median chip); DS41-303 / DS41-305
  say static replicas saved ~0.2-0.6 ms of combine and the head's remap cost +0.65-1.1 ms; DS41-302 says hot experts
  follow the text. Expect: max / mean chip tiles ~1.6-2.5x, packing (4x2k / 8x1k) somewhat flatter than 1x8k, an ideal
  saving of 4-6 ms device a chunk and realistic options at -1..-3 ms device, host ~0.
- Load: needs the executed layers 0-20 under DECODER_SKIP=decode (one load, resident runner) because every MoE layer's
  routing comes from the real hidden states of the agentic_cc text; no smaller piece routes like the real model.
- What was done (test only): tests/perf/test_moe_balance_probe.py. 8 agentic_cc regions of 16384 tokens (one request,
  one slot each), read identically by 1x8k / 4x2k / 8x1k (16 chunks a cell, histories 131072 / 1024000, requests advance
  chunk by chunk). Per MoE layer the head's counts read back (owner chip's view of its experts: counts are NOT the same
  on every chip, `counts_replicated` False; rows sum to 8192 x 6 asserted). One profiled MoE layer a chunk (rotating)
  with MI.1's flat-alone / rec re-call (DS41-248 filler, first call dropped); 2 chunks a cell re-run with no reads under
  the real-time profiler (MoE programs only). Cost model refit on 3072 chip-layers: us = 64.8 + 30.7 active + 4.22
  tiles (R^2 0.902), tail 86 us (MI.1: 77 / 29.8 / 4.16, 80); two runs on the same code: routing bit-identical, device times within 5 %.
- Result (results/MB.1_report.md, MB.1_probe.json; raw 1.17 MB gz in /scratch/dnijemcevic/mb1/mb1_raw.json.gz; DS41-584):
  chip tiles max/mean 2.12 / 1.99 / 1.94 (1x8k / 4x2k / 8x1k at 131072), column 1.15; hottest expert 10-14x the mean
  expert; flat slowest - median chip 260-310 us a layer; ideal saving 4.6 ms (4x2k 131072), 4.5-5.4 over cells; packing
  evens by 0.6-0.7 ms; dispatch does not follow rows. Options (held-out tokens, modelled): static placement -2.4 (other
  sessions -1.9, at 1M -1.6), capacity 1.25x upper -3.1 (accuracy change), 32 static replicas net -0.6 (head remap,
  DS41-305), placement + replicas net -1.0 (worse than placement alone), previous-chunk replicas gross -1.6 before fill.
- Decisions: placement / replica tables learned on the first half of each region's tokens (131072 cells pooled), scored
  on the second half; a cross-session split (regions 0-3 -> 4-7) for DS41-302's text dependence. Replica cost = DS41-305's
  50 us a layer head remap. The replication branch (5,621 commits behind, pre-CL.1 MoE) does not apply: read only.
- Gotcha: the gate refused the first --check with F348 ("every unit already PASSED on earlier code") although the test
  file was new; ran `--rerun-passed "<why>"`. The report is written into results/ after the gate (F292 output glob).
- Per-chunk values (rule 20): none (test only). NON-MODEL CHANGES: none. Re-run: `PYTHONPATH=$PWD python -m
  models.demos.common.bringup gate MB.1 --spec $BRINGUP_SPEC --check` (one load ~3 min + ~100 s; determinism unit a
  fresh 40-layer load).

## IX.5 (perf role, investigation only): where the ring indexer score's time goes at long history
- Expected saving of this step: none (no model / settings / fork change). Prior: from IL.1's zones and the roofline
  (~1.1 TFLOP and ~70-140 MB of keys a call a chip at 1M), not DRAM-bound and not at the FPU floor. Options were
  expected in the -1..-5 ms a chunk range at 1M, host ~0.
- Load: needs only a held TtIndexer (its dtypes, grid, ring, compute config). The gate's layers 0-20 load on the
  resident runner, no layer run, random inputs at the real shapes (the time does not depend on values). No full-model
  load.
- What was done (test only): tests/perf/test_indexer_score_probe.py. Per position (131k / 262k / 524k / 1M) it runs
  9 forms of ttnn.bringup.ds41.ring_indexer_score: ship, resumed, plain, max, hifi2, k4, ring, d64, h16. Timing is
  the real-time profiler's program time, slowest chip, 7 calls after 2 warm-ups.
  - The per-kernel zones (IZ.1) need the device profiler at the open, which the resident runner refuses. They were
    not re-run: IL.1's zones on the same form are reused.
  - In-chunk times are WD.6's, not re-measured.
  - Golden CPU study of how many 32-key blocks a query tile's top-512 touches: from s56320's topk_idx.
- Result (results/IX.5_report.md, IX.5_probe.json; DS41-585):
  - ship 845 / 1376 / 2677 / 4790 us a call.
  - Fit in the chunk: 170 us + 9.82 us per 1k keys.
  - At 1M: block maxima +333 us, head dim 64 -300, bfp4 keys -186, ring +86, HiFi2 order +1245.
  - ~81 % of the call is per (score tile, head) overhead: the relu packs, the gate MAC calls, DEST passes, untilize /
    transpose.
  - 16 heads measured slower than 32 (not used for the split).
  - Ranked (ms a chunk, 262k / 1M):
    1. kernel per-head trim, -0.7..-1.3 / -2.4..-4.7;
    2. INDEX_K_FORMAT=bfp4, -0.36 / -0.61 (owner's call, P.40);
    3. cheaper maxima, 0 / -0.3..-0.55;
    4. k chunk 64 on LoFi, -0.1..-0.3 / -0.3..-1.0;
    5. coarse block pre-selection, approximate: golden ceiling 30-67 % of blocks still touched at 1M.
  - Sharing a score across sources departs from the reference.
- Gotcha: a resident submit without --results writes metrics.results_dir() into generated/bringup_adhoc. The probe
  json was copied to results/ by hand.
- Per-chunk values (rule 20): none (test only). NON-MODEL CHANGES: none. Re-run: `PYTHONPATH=$PWD python -m
  models.demos.common.bringup gate IX.5 --spec $BRINGUP_SPEC --check` (layers 0-20 load ~3 min + ~2.7 min probe).

## IX.6 (perf role): the indexer score's gate MAC as one blocked call a score tile (INDEX_SCORE_BLOCKED)
- Expected saving (written before measuring): the change targets only the gate MAC's unpacker overhead (IL.1 zones:
  1500-1558 of ~5900 unpacker cycles a score tile; 32 standard row-broadcast multiplies at ~47 cycles each, 8 face
  unpacks + one context handshake a head). Whole-tile unpacks in one context should bring it near the math side's
  ELWMUL time (IZ.1: ~1300 cycles a tile at HiFi2), i.e. -250..-700 cycles a tile = -5..-12 % of a call:
  device -0.2..-0.5 ms a 4x2k chunk at 262k, -0.8..-1.9 ms at 1M (3 calls); host 0 (same launches). The relu packs
  are already one 4-tile pack_block a DEST pass, so that part of IX.5's option 1 has nothing to cut.
- Load: needs only a held TtIndexer (the op probe) and layers 0-2 (the model probe: layer 2 is the first index
  source); no full-model load.
- What was done:
  - Fork option qk_blocked_mac in ds41/indexer_score: attribute (hashed), validation (needs qk_transposed), the
    factory define INDEXER_SCORE_BLOCKED_MAC, nanobind arg, kernels/indexer_gate_mac_rows.hpp.
  - Setting INDEX_SCORE_BLOCKED (tt/settings.py), read per call in TtIndexer.score_qk (tt/indexer.py). It is not in
    bringup/hooks.py batch_call_settings (outside this task's paths), so the model probe flips the snapshot itself
    (packed_common.switch).
  - Probes: tests/perf/test_ix6_score_blocked_probe.py (op, bytes + times), test_ix6_model_probe.py (layers 0-2).
    test_iz1_score_zones.py got the token xm and a fix: its cleanup used the pre-MW.1 key block_max_out.
- Result: verdict no_gain (results/IX.6_report.md, probes/IX.6.json; DS41-586).
  - Exact everywhere: 0 bytes differ.
  - Op -111 / -70 us at 1M (steady / resumed), 0 at 131k / 262k.
  - Model cells (3 layers) within +-0.2 ms.
  - The gate MAC is FPU work (math 1084-1314 cycles a tile). The relu packs were already blocked.
  - Pairing 2 q rows a mode switch: -3.5..-6 % at 1M, +2..5 % at 262k. Not kept; the kernel is saved at
    /scratch/dnijemcevic/ix6/compute_indexer_score.pair_variant.cpp.
- Gotchas:
  - The direct zones run (safe runner, device profiler) makes the resident runner yield; `resident start` it again.
  - A kernel-source edit makes the resident runner restart its process: a fresh open and load.
- Per-chunk values (rule 20): none (a compile-time option; no new runtime argument). NON-MODEL CHANGES: none.
- Re-run: see results/IX.6_report.md "Re-run".

## IX.7 (fix role, OWNER 2026-12-16): the indexer score's blocked gate MAC as the only S^T path
- What: IX.6's kernel only (results/IX.6_rejected.patch, kernel parts): ds41/indexer_score
  device/kernels/indexer_gate_mac_rows.hpp (new, from results/IX.6_indexer_gate_mac_rows.hpp) and
  compute_indexer_score.cpp: under INDEXER_SCORE_QK_T (qk_transposed) `set_mul_mode` adds the blocked unpack init and
  `mul_accum_chunk` runs one blocked unpack + one math call a score tile instead of 32 mul_tiles_bcast_rows. No option,
  attribute, hash entry, nanobind arg, setting or A/B test code (owner: small fork delta); no row-pair schedule.
- Fork diff vs main (rule 24): the S^T path is the fork's own (IL.1), so this is one fork-only delta: +1 header
  (117 lines), compute kernel +10 / -3 lines. Effect (IX.6): -2.3 / -1.5 % a call at 1M (steady / resumed), 0 at 131k / 262k.
- Core map: unchanged (the same compute cores of the score program; matmul cores stay at the 110 cap; rule 18).
- Byte identity vs HEAD (brief): tests/perf/test_ix7_score_bytes.py, layers 0-2 (no full load: layer 2 holds the first
  plain TtIndexer, enough for the op at the model's shapes), seeded inputs, the model's ship / resumed call at 131k and
  1M, each call twice: 0 of 384 per-chip hashes (score [..., :kv], block maxima) differ HEAD vs new; repeats identical.
  Gotcha DS41-587: hash only [..., :kv] (the tail is unwritten memory: the first full-tensor attempt "differed").
  HEAD's side needs HEAD's kernel in a separate process (kernel sources are built once a process): 3 extra opens here
  (one wasted by the full-tensor hash).
- Per-chunk values (rule 20): none touched (compile-time kernel path; no new runtime argument).
- NON-MODEL CHANGES: none. Rebuild: ./build_metal.sh (new kernel header, GLOB'd).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate IX.7 --spec $BRINGUP_SPEC --check`;
  bytes: `<packed env> IX7_LAYERS=0,1,2 IX7_REPEAT=2 IX7_OUT=<file> scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_ix7_score_bytes.py` (resident submit) on each side, then
  `test_ix7_score_bytes.compare(a, b)`.

## GL.1 (fix role, OWNER 2026-12-16): prepare the 512k CPU golden of layers 0-2
- What: spec rungs `s524288_l02` (seq 524288, chunk 8192, layers [0, 1, 2], text agentic_cc, step_dump_layers [],
  layer0_input dumped) and the smoke `s16384_l02` (same form, 2 chunks); `serving.max_chunk: 8192` in the spec (F67's
  5120 refused 8192 rungs; owner to confirm); results/GL.1_golden.sh (native + official concurrently on the two core
  halves, nice 19, 16 threads, then --set and the mirror sync); tests/packed/test_long_golden_l02.py.
- NON-MODEL CHANGE (framework golden tooling, allowed by the brief): reference/generate_golden.py: rung `layers`
  (golden_layers), rung `text` (rung_tokens: never repeated), `layer0_input: dumped` (layer 0's input and `embed` only at
  dumped chunks); reference/drift.py: official_golden_entries (a plain rung reads drift from `<dir>-official` instead
  of a third pass; checked identical to the replay on s16384_l02, 11 of 11 entries).
- Decisions: 8192 (the device's chunk; 524288 % 5120 != 0; the single gather engine needs >= 8192); no step dumps
  (the device test reads only outputs and states; 512k ~4.6 + 2.9 GB); the device test forces the block top-k and the
  gather engine (DS41-589: at 512k the shipped thresholds take them at most on the last chunk).
- Smoke (final code): native 81 / 85 s a chunk, official 97 / 99 s, script 233 s. Extrapolated (indexer bench
  1.43 / 1.0 us per key per 64-query block): 512k ~2.1 h wall, 1M ~4.7 h (results/GL.1_report.md).
- Gotchas: every load's max_seq is now 524288 (hooks._max_seq takes the longest rung). The GL.1 gate refuses its own
  collect-only command (DS41-588: tasks.yaml device: true; core/gate.py _python_touches_device on `-m pytest`).
  Two concurrent generate_golden passes must not share a metrics file (the script sets BRINGUP_RECORD_TASK per pass).
- Per-chunk values (rule 20): none touched (CPU tooling and a test; the test's forced paths are existing call-time
  switches).
- Re-run: `RUNG=s524288_l02 bash models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/GL.1_golden.sh`
  (smoke: RUNG=s16384_l02); device: see the test's docstring (resident submit, BRINGUP_CHUNK=8192).

## GL.3 fix 2 (2026-12-16): test_long_golden_l02 on the gate's one load
- What: tests/packed/test_long_golden_l02.py asks the loader for `S.layers()` (the determinism unit's request, OV-151 /
  F283: one model load per gate) instead of [0, 1, 2]; every chunk runs every held layer with `begin_chunk(last=False)`
  (DECODER_SKIP=decode as served: 0-19 full, 20 its KV head, 21-39 skipped); only layers 0-2 are compared (outputs of
  the last chunk, every state). The indexer hooks are taken from layers 0-2's indexers (DS41-380: the held type's
  globals and the current module). `BSEL_CHECK` is a one-slot list: set in place and restored by a finalizer
  (monkeypatch.setitem failed on it: DS41-590).
- Forced paths unchanged (block top-k on every eligible indexer call of every executed layer, gather engine every chunk
  with a history; asserted as before). Limits unchanged.
- Per-chunk values (rule 20): none touched (a test; begin_chunk's `last` is an existing per-call argument).
- Needs the full model: the gate's one load is the determinism unit's (40 layers at seq 524288); no extra load.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate GL.3 --spec $BRINGUP_SPEC --check`.

## GL.5 fix 3 (OWNER 2026-12-16): slimmed long-history tests
- test_long_golden_l02.py, the one-chunk form (default `LG_BUILD=last`, the ladder's `last` rung method): the golden's
  state at 516096 (`g.state(i, at=p0)`: fixed-size states from the snapshot, growing ones sliced) goes into the device
  caches through `state.load_prefix`, plus the slot's id history (engram tails). Then only chunk 63 runs, on layers 0-2.
  The golden had every state the device needs, so it was not rebuilt. `LG_BUILD=full` (opt-in) is the 64-chunk build on
  every held layer (GL.3's form). The forced paths are asserted on the last chunk. That chunk's block top-k calls are
  verified against the plain top-k of the same scores (`_Bsel`: tie rows counted, mismatches must be 0).
- OV-152: the existing err_state_* run over all 524288 positions, where the loaded prefix dilutes the chunk's own rows
  ~64x. New gated check `lg_chunk_err_<name>_L0i` (`_chunk_check`) covers the growing states on the chunk's rows
  (compress_kv / index_k rows [258048, 262144), topk_idx rows [516096, 524288)) and the fixed-size states in full.
  Limit = calib x max(the official golden's drift on the same rows, one rounding / one miss), using drift.py's own
  `_float_entry` / `_overlap_res` on `<rung dir>-official`. A missing official golden fails the check. CPU check: with
  the native golden as the device output, 0 failures; with the official golden, 0. With reversed chunk rows it fails:
  compress_kv 1.23 > 0.202, index_k 1.01 > 0.236, topk_idx 0.597 > 0.297. Limits at 512k: 0.202 / 0.236 / 0.297.
- The state has no row-range read-back (tt/model.py State.to_torch, outside this step's paths). So each layer's state
  is read once and shared by check_states (through `_Read`) and `_chunk_check`, instead of being read twice.
- test_long_paths_consistency.py: the shipped side `s` vs ONE forced side `f` (block top-k on every eligible call +
  gather engine at every history, BSEL_CHECK on the same grid, inside a region the region's, DS41-427). The old sides
  a / c / fe / fea / ag are gone. Tie accounting and the 'every forced path ran' assertion are kept. The previous chunk
  still runs with every long path off before each side, so both sides start from the same bytes.
- Per-chunk values (rule 20): none touched (tests only; call-time switches and load_prefix already existed).
- Needs the full model: no extra load. The gate's one load (the determinism unit's request) serves both units.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate GL.5 --spec $BRINGUP_SPEC --check`;
  the full build: `LG_BUILD=full` in front of the golden unit's command (resident submit).
- Gate (one load, 2026-12-16): determinism rc 0 in 489 s. test_long_golden_l02 passed in 36 s after the load (was
  685 s): prefix load 1.1 s, chunk 63 14.2 s, 1 block top-k call verified (8192 rows, 7796 tie rows, 0 mismatches).
  Layers rel 0.022 / 0.030 / 0.052 (limits 0.057 / 0.074 / 0.114). Chunk rows: compress_kv 0.026 (limit 0.202),
  index_k 0.029 (0.236), topk_idx 0.081 (0.297). test_long_paths_consistency passed in 273 s. Side times: s 10.7-13.9 s,
  f 26.6-51.4 s. lc_*_paths_on 1 at all 4 (case, position) pairs. At 1024000, s == f byte for byte. At 262144, s and f
  differ only from layer 2, f's first tie layer (s takes neither path there).

## GL.4 fix 1 (OWNER 2026-12-16): the packed 4x2k 512k golden check, built
- Rungs: `s524288_c2048_l02_r0..r3` (seq 524288, chunk 2048, layers 0-2, agentic_cc, `text_offset` k x 131072,
  `layer0_input: dumped`), smoke `s4096_c2048_l02_r0..r3` (`smoke: true`). Golden dirs `s<seq>_c2048_o<offset>`.
- Framework (NON-MODEL, allowed by the brief):
  - generate_golden: `text_offset` slices the text, refused past its end; recorded in the manifest and checked by
    `reuse`.
  - golden.rung_dirname: `_o<offset>`.
  - spec.py: `BRINGUP_ART`, `BRINGUP_GOLDEN` and `BRINGUP_SMOKE_CHUNKS` (a `smoke: true` rung).
- `results/GL.4_golden.sh`:
  - self-check: imports, the revision's config / index sha256, the layers 0-2 shards, the text hash and length, the
    prompt, numactl;
  - one worker per 16-physical-core NUMA slot (lscpu), pulling from a shared queue of rung x pass;
  - every pass 16 threads (DS41-241), numactl + taskset, nice 19, its metrics in its log dir;
  - `--set` per rung after both passes; mirror sync only on the Galaxy; prints the rsync and sync lines.
- `tests/packed/test_long_golden_packed_l02.py`, the one-chunk form:
  - each request's golden state at 522240 goes into its own slot (one capacity, DS41-381); ONE 4x2k chunk through
    the packed path with nothing forced, layers 0-2;
  - per request: its segment's layer outputs, check_states and _chunk_check (test_long_golden_l02's code), metrics
    tagged `_r<k>` before `_limit`;
  - asserts the shipped thresholds took the gather engine and the block top-k (verified by `_Bsel`);
  - indexer hooks on the held type's globals (DS41-380), BSEL_CHECK set in place (DS41-590), table seq raised
    (DS41-279).
- Smoke (one request, this host): native 56 / 58 s a 2048 chunk, official 59 / 59 s, script 143 s; drift as GL.1's
  smoke.
- DS41-591: a 2048 chunk costs 57 s (8192: 83 s), so a 512k pass at 2048 is ~4.5 h, and 8 passes on bgdepyc01 take
  ~9 h or more.
- Gotchas:
  - The checkpoint here lacks the vision / MTP shards (never read). The self-check requires only the shards of
    layers 0-2 and the model-level tensors (02-05, 43, 47; ~118 GB).
  - numactl is not installed on the Galaxy host (one NUMA node), so the script falls back to taskset alone.
  - Every pass of one golden runs on one machine kind: fp32 sums depend on the thread count (DS41-241) and possibly
    on the ISA.
- Per-chunk values (rule 20): none touched (CPU tooling and a test; the test uses the existing packed harness, no
  forcing).
- Needs no full load now (collect-only). The device run takes the gate's shared load later.
- Re-run:
  - smoke: `SMOKE=1 RUNGS=s4096_c2048_l02_r0 bash models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/GL.4_golden.sh`;
  - bgdepyc01: LONG_GOLDENS.md "Packed 4x2k";
  - gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate GL.4 --spec $BRINGUP_SPEC --check`.

## ND.1 fix (attempts 1-2): fixed long draws in the no-rebuild check (OWNER 2026-12-16)
- `tests/test_no_rebuild.py` now runs FIXED long draws next to the AgentX ones (14k..534k), each with its real previous
  chunk first:
  - LONG_SINGLE: single requests at histories 786432 and 1024000, steady and resumed (write_start = start + 128), in
    4 slots after every other slot (LONG_SLOTS; WALLS_FRESH_SLOTS 20 -> 24, below serving's 32). They count with the
    single draws (builds == 0).
  - LONG_PACKED: one packed 4x2k draw with histories (393216, 655424, 852032, 1015808), all 64-aligned and
    >= GATHER_ENGINE_MIN_HIST. It counts as its own packed path `long4x2k` (strict: builds == 0).
  - PathCount asserts the paths ran, using test_long_paths_consistency's counters: BSEL_CHECK calls (block top-k) > 0
    on every long draw; single_gather.STATS["chunks"] == the chunks single_gather.use picks (forced to 2 of 2 for the
    1M draws at chunk >= 8192, 0 at 786432); gather_hide.STATS["engine_chunks"] == 2 on long4x2k. BSEL_CHECK is
    hooked in place on both the held type's globals and the module's (DS41-311 / DS41-590).
  - Metrics: no_rebuild_long_paths (1 / 0, plus why), no_rebuild_long_rows, no_rebuild_long_s.
- Warm-up unchanged. runtime.compile already covers the long paths: 0 builds on every long draw. No rebuild was found.
- Attempt 1's run (same test code; 10:46): long rows block top-k 6 calls each; engine 0 / 0 at 786k, 2 / 2 at 1M
  single, 2 on long4x2k; every path PASS. Test wall after load 282.9 s vs 273.2 s before (IX.7); the timed long
  chunks take 1.7 s, and compile time varies between runs (117 vs 130 s).
- Per-chunk values (rule 20): none changed. Test-only: the new draws reach the device as the existing ones do
  (C.payload_tensor / runtime.make_packed_input before the count).
- No model code touched.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate ND.1 --spec $BRINGUP_SPEC --check`.

## ND.1 fix attempt 3: per-chunk path asserts (OV-156)
- (1) PathCount counts each chunk: rows carry `block_topk_per_chunk` / `engine_per_chunk`. long_bad needs block top-k
  > 0 on EVERY chunk of every long draw, and engine == single_gather.use(start, chunk) per chunk (at chunk >= 8192 the
  1M chunks must take it: a decline fails). long4x2k needs exactly 2 chunks, block > 0 and packed engine == 1 on each.
- (2) The docstring said long4x2k used a slot no other draw writes. Fixed: its slots are a random subset of
  PACKED_SLOTS, which the other packed paths also write.
- (3) WALLS_FRESH_SLOTS 20 -> 24 changes neither the load key nor anything sized at load. It is set by monkeypatch
  inside the test, after the batch process picked its model (not a BATCH_ITEM_VAR here). It reaches only
  params.num_users, which the model and runtime never read: grep finds num_users only in kv_contract.py and the
  adapter's slot asserts. The KV cache is allocated by the test after the load (adapter.allocate_kv_cache), at
  24 <= serving's default 32 slots.
- Gate run (11:20): PASS. Per chunk: block top-k 3 / 3 on every long chunk; engine [0, 0] at 786432, [1, 1] at 1M
  single (steady and resumed), [1, 1] on long4x2k. 0 builds everywhere.
- no_rebuild_long_s = 1.4 s. Test wall after load: 246.7 s, vs 273.2 s before ND.1 (IX.7) and 282.9 s in attempt 1.
  The difference is runtime.compile's run-to-run spread (88.8 s here vs 117-130 s), not the draws.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate ND.1 --spec $BRINGUP_SPEC --check`.

## DL.1 fix attempt 2: serving load without the decoder layers (OWNER 2026-12-16), test review OV-157
- Model code is attempt 1's, kept as is:
  - Setting `SERVING_LOAD` (auto / prefill / full; default auto = prefill when DECODER_SKIP=decode), in
    tt/settings.py `serving_load()`.
  - TtDS41Model builds no block for layers 21-39 and only a KV head (`TtDS41Block(part="kv")`: attn_hc, attn_norm,
    compressor) for layer 20.
  - `_Blocks.__missing__` and `require_full` raise in these places: `__call__` / `packed` of a KV head,
    `use_decoder_skip(off / exact / replay128)`, `begin_chunk` with a single-request chunk that is not skipped, and
    `_layer` reaching a decoder layer unskipped.
  - host_alloc reserves only attn_hc / attn_norm sites for the KV head.
  - adapter.load_model keys the shared model by the effective SERVING_LOAD, so a batch never hands a prefill load to
    a full-model run (F269: a fresh process instead).
- Test changes (tests/test_serving_load.py, OV-157):
  - (1) PathCount (test_no_rebuild's) is installed around the chunks. `_coverage` asserts, per case on both sides,
    block top-k calls > 0 on the compared chunk and gather-engine chunks > 0: single engine for steady / resumed,
    packed engine for packed.
  - (2) `_coverage` asserts the compared outputs are layers 0-19 and the served writes are layers 0-20 (layer 20
    included) for steady, resumed and every packed slot.
  - (3) runtime.compile removed. test_no_rebuild, in the same gate and environment, loads through
    `_runtime` -> adapter.load_model with DS41_DECODER_SKIP=decode and SERVING_LOAD unset. That resolves to auto,
    i.e. prefill: the slimmed layers 0-20 load. It compiles and asserts 0 rebuilds on that load.
  - `_release()` runs before the full side and after it: batch.release plus, in a resident process,
    `testing/weights.clear()`. The F281 registry otherwise keeps a released build's routed-expert tensors alive, so
    the next load's DRAM figures would count them as already resident. The prefill side stays held for
    test_no_rebuild.
- Gate run 2026-12-16 ~14:00: NOT STARTED, infra. The safe runner refused for host memory: available 231 GB, 89.7 GB
  leaked in the driver (no process holds it), test_no_rebuild needs 242.7 GB. The resident runner is dead. A node
  reboot is needed. No device result for DL.1 yet, so the freed GiB, the free DRAM at 8 x 1M and the max context
  are unmeasured. They are the test's `serving_load_dram_*` metrics.
- Per-chunk values (rule 20): none changed. The change is load-time only; served writes and acks are unchanged.
- Check before the full load: two full loads are needed, because the byte identity and the DRAM delta compare the
  all-layers load against the slim one on the same chunks.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate DL.1 --spec $BRINGUP_SPEC --check`.

## DL.1 fix attempt 3: test_serving_load in a process of its own; first device result
- Attempt 2's gate run (13:50) failed in test_serving_load: OOM allocating the KV cache after the full side's 40-layer
  load. Free was 2.8 MB of 31.83 GiB a chip.
  - Cause: the gate ran the unit in one process with test_determinism (FIX.29 / F285: determinism takes this unit's
    configuration). The determinism model (seq 524288) was still on the device after `batch.release()`.
  - The full serving load needs only ~19.2 GiB.
- Fix (test only; model code unchanged from attempts 1-2):
  - tests/test_serving_load.py declares `BATCH_SHARED = False`. Reason: a run that needs two model loads cannot share
    a process with another run's model (F269). The gate now gives it a process of its own.
  - Each side's DRAM figures are net of the DRAM before its load. The peak delta used raw peaks and printed -9.18 GiB;
    it is now net as well.
- Measured (galaxy_8x4, 8 slots at 1048576, chunk 8192, gate env):
  - Byte identity: 353 records, 0 differ. Covers the outputs of layers 0-19, the served writes of layers 0-20 and
    steady / resumed / packed on every slot.
  - Block top-k and the gather engine ran on each compared chunk, both sides: (3 calls, 1 engine chunk).
  - Every refusal raised.
  - full: after load + KV 19.235 GiB (free 12.596), peak 21.268 (free 10.564), max context for 8 slots ~4.25M tokens.
  - prefill: after load + KV 10.468 GiB (free 21.363), peak 11.269 (free 20.563), max context for 8 slots ~9.1M tokens.
  - Freed: 8.767 GiB a chip after load, 9.999 GiB at the peak (21.268 - 11.269). That run printed -9.180, from raw
    peaks; the formula is now net, but the fixed version has not run yet: a second run of the unit was refused (host
    memory: needs 247.8 GB, 234.4 GB available).
- DS41-593: the released full side left 19.179 GiB a chip, so a released DS41 model frees almost nothing. Root cause
  is not found. The prefill side's figures are allocator deltas over that residual.
- test_no_rebuild: refused, infra.
  - Host memory: needs 242.7 GB, 234.5 GB available, 93.6 GB leaked in the driver. Needs a node reboot.
  - Not run on this code. It loads through `_runtime` -> adapter.load_model with DECODER_SKIP=decode and SERVING_LOAD
    unset (auto -> prefill), i.e. the slim layers 0-20 load.
- Per-chunk values (rule 20): none changed (load-time change only).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate DL.1 --spec $BRINGUP_SPEC --check`.

## KC.1 (perf, attempt 1, 2026-12-21): fused KV compressor behind COMPRESSOR_FUSED: STOPPED at STEP 0
- Checked out the op unchanged: `git checkout f5bc86643e3 -- <the 17 files of 05a10441d31..f5bc86643e3>` (ttnn/ttnn/operations/ds41_kv_compressor, _op_contract.py, tests/ttnn/unit_tests/operations/ds41_kv_compressor). No C++ build. Listed in results/NONMODEL_inventory.md.
- Expected saving (written before the measurement, perf_guide): device: the four sources' pool + norm + RoPE + mask + pack (the owner's single-card numbers ~0.1 ms a source), plus at aligned starts the ckv SP gather, mask, to_rm, embedding and pack. That is about 0.3-0.6 ms of device time a chunk at most (~0.5 % of an 80-90 ms chunk). Host: fewer ops at aligned starts, but the op builds its ProgramDescriptor in Python every call (unmeasured; it could eat the gain).
- STEP 0 (one load, layers 0-20, DECODER_SKIP=decode, chunk 8192, the gate's packed env + DS41_COMPRESS_KV_SERVED=bfp4_rows; tests/perf/test_kc1_model_probe.py KC1_SIDES=off): single 8192 at 131072 runs (sync 82.98 ms, 0 builds, deterministic); single 5120-token chunk runs (91.76 ms); 4x2k packed FAILS in history_gather.owned_prepare -> _pack_targets -> ckv_bfp4_rows_targets on the uint8 records slab (DS41-594, the brief's known gap). The brief says STOP, so no probe, no switch, no gate.
- The integration draft (never run on device) is reverted from the tree and saved in /scratch/dnijemcevic/kc1/kc1_integration_wip.patch. Its design: one MeshProgramDescriptor range a SP row for a per-chip `valid`; records straight into the slab at start % S == 0 (the write_local order); stock RoPE of the op's latent elsewhere, because ds41.embedding takes bf16 weights only. Details: results/KC.1_report.md.
- Per-chunk values: none changed (no model code in the tree).
- Re-run STEP 0: `BRINGUP_CHUNK=8192 DS41_COMPRESS_KV_SERVED=bfp4_rows <the gate's packed env> KC1_SIDES=off KC1_N=2 scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_kc1_model_probe.py` (resident submit).

## RG.1 (fix, attempt 2, 2026-12-21): served 4-bit records through the owned gather and the gather engine
- DS41-594 fixed. `history_gather._copy_records` copies the records the slab already holds into the record buffer as
  they are (one page_copy_many), and does no pack. `_pack` (gather engine) and `_pack_targets` (owned_prepare,
  owned tails) take it when `_served_records`. The bf16 default is unchanged.
- Per-chunk values (rule 20): the source row (slab.batch*R + a), the destination row a and the row count are runtime
  values of page_copy_many (device data). No program key holds them.
- Tests: test_compress_kv_served.py `test_owned_gather_served` and `test_engine_gather_served` (ISOLATION_TEST,
  OV-160). They zero the shared record / history buffers between the S and U sides (OV-162).
- Probe test_kc1_model_probe.py: KC1_EXPECT_ENGINE asserts that the engine ran and, under bfp4_rows, that records were
  copied. Measured: all 5 cells run, deterministic, 0 builds; 4x2k@1M: engine 4, copies 96 (results/RG.1_report.md).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate RG.1 --spec $BRINGUP_SPEC --check`.

## NP.1 (perf, attempt 1, 2026-12-21): the fused KV compressor op (f5bc86643e3) ported to a native C++ TTNN op
- Expected saving (written before the port; perf_guide section 3, DS41-398 / NC.5-NC.7): device 0 (the same three
  kernels, the same cores and runtime args). Host: the Python route validates, allocates two outputs and builds a
  ProgramDescriptor (6 CBs, 3 kernels, per-core args over up to 128 cores) every call, then generic_op hashes it;
  estimate ~150-400 us a warm call -> ~30-60 us native, i.e. ~0.1-0.35 ms a call x 4 sources a chunk (layers 2 / 8 /
  14 / 20 under DECODER_SKIP=decode, one call a source on each chip's rows) = ~0.4-1.4 ms host a chunk once KC.1
  integrates the op. Today 0 a chunk: no model code calls the op yet.
- Source: `git checkout f5bc86643e3 -- <its 17 files, _op_contract.py already identical here>` in a throwaway worktree
  /scratch/dnijemcevic/native/kvc/tt-metal (branch native/kvc_port at HEAD b1b3053db7d + one commit of the op files;
  python_env copied from this checkout with its .pth / editable finder repointed; submodules via
  `git -c protocol.file.allow=always submodule update --init --recursive`). Worktree, its branches and venv removed
  at the end.
- Port: `native-migrate init --op ds41_kv_compressor --checkout <wt>` (golden = the op's unit test folder; no
  --unit-test-dir) + `run`, env TTPOOL_DEFAULT_SELECTOR=auto (every device run of the tool is a single-card
  `run_safe_pytest.sh` job, owner's yes; resident was stopped), BRINGUP_SPEC exported. Run 1: 5 rounds, not_ported on
  clang-tidy only: the pip clang-tidy wheel (20.1.0; PyPI has no 20.1.8) cannot read the build's PCH (DS41-595).
  Fixed with the apt clang-tidy-20 20.1.8 (`apt-get download` + `dpkg -x`) in the venv; resumed with
  `--budget repair_rounds=7`: round 6 green, final perf + golden pass, ported (30.3 min, $19.76 in all).
  Golden device time port/source 0.994-1.004; tool host steady 780 -> 52 us (r2_1024, one card).
- Brought in: `git diff --binary b1b3053db7d <port head> | git apply` (36 files, no conflicts) +
  `cmake --build build --target install`. On top: (1) ttnn/ttnn/operations/ds41_kv_compressor/generic/: the pre-port
  program descriptor and kernels byte for byte + the pre-port entry body as `ds41_kv_compressor_generic` (test only);
  (2) pre_migration/ds41_kv_compressor_generic.py: the host-perf test's frozen route, pointing at generic/;
  (3) pre_migration/conftest.py defaults TT_PRE_MIGRATION_MODE=native, ENTRY=ttnn:ds41_kv_compressor (the gate's
  acceptance ran mode=source on the C++ op: 9 fail, "one generic_op dispatch per call, got 0", DS41-595, DS41-399).
- Kernels: the port changed them (no compute change): named compile-time / runtime arg indices
  (device/kernels/ds41_kv_compressor_args.hpp) and the values every core shares (buffer addresses, valid, eps) read as
  common runtime args, so a program-cache hit rewrites them once (dispatch rtargs 7680 -> 2444 B a call at r2_1024).
- Entry: ttnn.operations.ds41_kv_compressor.ds41_kv_compressor IS ttnn.ds41_kv_compressor (the C++ op; same args, returns
  (latent, records); new optional `output_tensors=[latent, records]` for KC.1's preallocated buffers).
- No Setting: the allowed paths exclude tt/settings.py (as NC.1-NC.7) and no model code calls the op yet; the Python
  route stays reachable for tests only (generic/). No probe record: NP.1 is `ab_mode: none` (F304: not a perf pick;
  the gate's op test measures on / off).
- Gate test tests/kvc/test_kvc_native_layer.py (BATCH_SHARED, BATCH_LAYERS none; held 8x4, 0 model loads, 58 s):
  8 cases (ratio 2 / 1, rows 640 / 1024, valid full / partial, then another valid), every chip its own data.
  mismatch / repeat / cache growth 0 everywhere. Host a warm call native 31.6-32.5 us vs generic 1453-2233 us (the
  Python descriptor over 32 chips); native_direct 30.3-30.8. Device equal (r2_640 17.7, r1_640 14.0, r2_1024 30.3,
  r1_1024 22.9 us). Saving at 4 calls a chunk once KC.1 integrates: ~5.7 ms (5120) / ~8.5 ms (8192) host a chunk,
  device 0 (expected 0.4-1.4 ms: the Python route was 5-7x costlier on the mesh than estimated). results/NP.1_layer.md.
- Cores (rule 18): unchanged, no matmul: one unit (8 tokens) a core over the device's compute grid, as the Python
  descriptor (640 rows: 80 cores; 1024 rows: 120 cores, 8 with two units).
- Rule 20, per-chunk values: valid (and eps) are common runtime args rewritten on a cache hit (0 growth with a new
  valid in the test); addresses likewise. The program key is (ratio, rows, specs, fidelity). Nothing on the host.
- Not run: orchestrator measure (ab_mode none), any model load, fork regression suites (owner: op level only).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate NP.1 --spec $BRINGUP_SPEC --check`.

## PW.1 (fix, attempt 2, 2026-12-21): 4-bit served compressed KV by default; every served write moves records
- OWNER 2026-12-21: COMPRESS_KV_SERVED default `bfp4_rows` (tt/settings.py; `bf16` stays a switch value, its path
  unchanged). Attempt 1 left no edits in the tree (it was stopped while reading); the overseer cut the gate to
  test_compress_kv_served + test_kv_layout (+ determinism); the packed model units run in KC.1's gate.
- Encode once: TtCompressor.records(t, valid[, first]) masks the chip's OWN compressor rows (tables.mask_local: the
  same bf16 multiply by the same 0 / 1 keep the gathered path applied; `first` > 0 also zeroes the replay's rotated
  rows) and encodes them (compressor.own_records: ttnn.bringup.ds41.ckv_bfp4 on the TILE rows, 320 B records). KC.1's
  fused op hands its records in at this point.
- Moves only, no encode in a write (compressor.STATS encodes / row_moves / lane_record_writes count it):
  - aligned single (start % S == 0): TtServedRows.write_records puts the own block as it is (srv_row(0) is the own
    block), no gather;
  - unaligned / follow-up: all_gather of the records over SP (320 B a row instead of 1024 B), then
    compressor.record_rows: ttnn.bringup.ds41.embedding with the new `index_stride` = r over uint8 [rows, 320]
    (output row i = records[idx[r i] / r]: the same token-order srv / lane index rows, no second table), then
    update_padded_kv_cache;
  - replay (TtCompressor._write_from): records gathered, rotated by page copies (TtCompressor._rotate, the offset a
    runtime value), written at lo;
  - packed (packed_glued.GluedCall._compress): own rows x the SP row's part of the per-segment ckeep
    (ttnn.mesh_partition of the [1, 1, n, 1] keep: no host value), one encode, one gather; write_lanes (multi /
    window / basic) and the per-segment write take the records (TtServedRows._lane_rows); lanes_ok now asks one
    format per call instead of refusing record caches. Index keys: unchanged.
- Fork (rule 6 / 24): ds41/embedding `index_stride` (default 1: every existing call the same program) + UINT8 weights
  on the ROW_MAJOR path. Diff vs main: embedding_device_operation_types.hpp (+field, hashed), _operation.cpp
  (validation, output rows W / r), rm_program_factory.cpp (reader start position r x row, define INDEX_STRIDE),
  kernels/dataflow/embeddings.cpp (walk r id positions a row, emit every r-th, id / r), entry + binding (+arg). No
  fork suite run (owner: no fork suites on the 8x4); the model test covers every call shape. Core map: unchanged
  (data movement only, dm_grid(), no matmul). Build: `cmake --build build --target install`.
- Stock ttnn.mesh_partition instead of a fork: no INDEX entry covers it.
- Gotchas: DS41-596 (the resident keeps test modules: yield after a test edit; probe helper modules reloaded
  robustly in test_kc1_model_probe._fresh), DS41-597 (update_padded_kv_cache writes up to a 32-page-row boundary
  past ceil32(end): the replay's rotated rows must be zeroed before the encode, as HEAD's second mask did).
- Rule 20, per-chunk values this change touches: the write's start / end / slot (DeviceScalars picks or the targets
  op's runtime args, as before); the server-order / lane index rows (srv_row page copy / glued_derive srv, as before);
  the replay rotation offset (page_copy_many runtime values); the masks' valid / first (unary scalar args of ttnn.lt /
  ttnn.ge, as the gathered path's); index_stride = the cache ratio (a constant of the site). Nothing derived on the
  host per chunk.
- Test: tests/test_compress_kv_served.py PW.1 cases (mesh only, ISOLATION_TEST): single (aligned, follow-ups, last
  block), replay (rotation 128 / 640 tokens), packed 4 segments (multi / per_segment / slow; a replay segment), both
  ratios, both formats: == HEAD's device path byte for byte on every chip's whole slab, == the host model (packer
  records of the server-order rows, sentinel elsewhere); encodes 1 a chunk, 0 in a write. test_kv_layout: 320 B
  records read through the table == the host packer's.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate PW.1 --spec $BRINGUP_SPEC --check`.

## SR.1 (fix, attempt 4, 2026-12-21): why 4-bit served KV was slower than 16-bit at 4x2k / 1M
- STEP 1 measured first (OV-173). tests/perf/test_sr1_served_profile.py is test_pk82_seg_profile's harness, both
  COMPRESS_KV_SERVED sides in one load (each side allocates its KV cache and states inside its switch: the format is
  read at allocation and state build). The real-time profiler, per (section, op).
- Cause: RG.1's `_copy_records` (page_copy_many, chunk_program PAGE_MULTI) ran on page_copy's 4 cores: 3 calls, 3.99
  ms a 4x2k chunk at 1M, against the 16-bit pack's (ckv_bfp4_rows_targets on the DM grid) 1.43 ms. The gather engine's
  drain grew 0.58 -> 2.28 ms because its walk starts after the pack / copy (DS41-598). OV-174's premise holds: the
  copy was slow only because of its cores.
- Tried the owner's direction first: the owned send and the engine read the records straight from the ND-sharded slab.
  - Kernels `read_run`; the derive adds each segment's slot rows from launch values, so the template holds no slot.
  - Byte-identical on 32 chips, but slower: drain 5.9 / 7.0 ms, wall 112-119 vs 101-102. Each row goes to G-1 = 7
    chips one at a time, and a destination bank run is one 320 B read a row of the 16-row-shard slab.
  - Reverted; kept as /scratch/dnijemcevic/sr1/sr1_inplace_read.patch (OV-174: disagree, evidence in
    results/SR.1_report.md).
- Shipped: `page_copy_many(segs, grid=...)` (tt/page_copy.py). `_copy_records` passes `dm_grid()` (whole compute grid;
  a gather-hide region's compute sub-device inside one): the cores the 16-bit pack used, data movement only.
  - Fork ds41/chunk_program PAGE_MULTI: optional plan consts (grid x, grid y), and with them the segments' args as
    common runtime args (page_multi.cpp ct COMMON).
  - Per-core args on ~120 cores cost ~1.9 ms of host at 4x2k @ 131072.
  - Copy 0.82 ms / 3 calls. Every cell's wall <= bf16 (4x2k @1M 102.3 -> 101.3, @131k 88.4 -> 85.4; 1x8k @1M 99.4 ->
    98.2). Device within noise at 4x2k @1M (+0.33 / -0.34 in two runs), lower elsewhere.
- The owned send and gather engine kernels are unchanged (OV-174: their 4-core collectives stay as they are).
- Diff vs main: none (ds41/chunk_program is DS41's own op, no main counterpart). The delta in its factory: the
  optional grid consts and common args for PAGE_MULTI (page_multi.cpp: COMMON ct flag at index 4, the accessors from
  5). Every 4-const plan builds the program it built before, with flag 0.
- Rule 20, per-chunk values: the copy's source row (slab.batch R + a), destination row and count are common runtime
  args (patched a call, not in the key). The key holds the geometry, segment count and grid.
- Rule 18, core map: copy = data movement on every dm_grid core; no matmul.
- Gotcha: the resident reloads model Python in place while a queued run waits. Do not edit tt/ code while a
  measurement of HEAD is queued (attempt 4's first profile nearly ran half-applied kernels; stash first).
- Tests: test_compress_kv_served owned / engine cases. The S caches now sit at slots 2 / 0 / 1 (engine: 1) and layer
  row 1 of one engine-style slab, with decoys in the other (slot, layer)s. Buffers == the bf16 pack's, isolated.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate SR.1 --spec $BRINGUP_SPEC --check`. Profile:
  `BRINGUP_CHUNK=8192 <the gate's packed env> SR1_POS=131072,1024000 SR1_CASES=4x2k,1x8k scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_sr1_served_profile.py` (resident submit).

## SR.1 (fix, attempt 5, 2026-12-21): page_copy_many test, one copy program for every layout
- OV-175: test_compress_kv_served.py::test_page_copy_many_grids (mesh, no model). It calls page_copy_many against a
  torch copy, with grid=None (the window carry's and the compressor rotation's path), the whole compute grid (12 x 10)
  and a gather-hide region's dm_grid (11 x 10). Segments: 1, 7 and 33 rows in one segment and split over two, and 3
  segments of 1 / 31 / 100 rows from two sources. Every chip holds its own random bytes. Passed on 32 chips.
- test_no_rebuild (attempt 4's check) failed: lanes6mix 2 builds, lanes8mix 1 build, all `chunk_program` @
  page_copy.py `_many` (the plan hash). Cause: PAGE_MULTI's plan holds the segment count. A record copy has one
  segment a segment of the owned group, and a single-entry copy now takes `_many` too (before it took page_copy).
  A fresh layout's count therefore built a program (DS41-599).
  - Fix: `page_copy_many(grid=...)` always passes MAX_SEGS = 32 segment slots. The unused slots are (src0, dst0, 0, 0,
    0), which copy nothing; ckv_bfp4_rows_targets' MAX_TARGETS slots work the same way.
  - Result: one program a (geometry, grid), whatever the layout.
  - grid=None callers (2 segments each) are unchanged.
- Per-chunk values the change touches: each slot's source row, destination row and count are PAGE_MULTI common
  runtime args (values), patched every call. The buffers are io bindings. Nothing goes into the key except the
  geometry and the grid.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate SR.1 --spec $BRINGUP_SPEC --check`.

## SR.1 (fix, attempt 6, 2026-12-21): finish (OV-176)
- Deleted tests/perf/test_sr1_ladder_ops.py (attempt 5's perf test; OV-176: measurement is SR.2's). The profile test
  tests/perf/test_sr1_served_profile.py (step 1's per-op profile) stays.
- DS41-598's detail link resolves (knowledge.check prints no error for it; the section is in known_issues_detail.md).
- Gate unit SR.1#test_compress_kv_served: PASS (9 tests, test_page_copy_many_grids on 32 chips). No code change
  in this attempt; no per-chunk value touched beyond attempt 5's list.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate SR.1 --spec $BRINGUP_SPEC --check`.

## SR.1L (fix, attempt 1, 2026-12-21): the consistency test read the 4-bit served cache from `served` (None)
- Failure: test_long_paths_consistency `_chunk_rows` raised AttributeError: 'NoneType' has no `slice_rows` at the
  first compressed-cache read (p 262144). LF.1 wrote it before PW.1. It took `c.served` when `c.bfp4_served`. Under
  COMPRESS_KV_SERVED=bfp4_rows (the default since PW.1) the 320-byte records are in `c.slab`. `served` is set only for
  fp8 index keys (compressor.TtServedRows.__init__, the same pick as `_owner_shards`).
- Fix (test only): `slab = c.served if c.fp8 else (c.slab or c.served)`. The bfp4 branch still decodes the records with
  bfp4_rows_decode. No model code changed, and no per-chunk value is touched.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate SR.1L --spec $BRINGUP_SPEC --check`.

## SR.2 (fix, attempt 1, 2026-12-21): forensic 4-bit vs 16-bit served compressed KV, measured; nothing changed
- Verdict (results/SR.2_report.md): 4-bit is at parity or faster in every cell, so no model change (brief).
  - Device is faster in all 5 cells (-0.36..-1.37 ms).
  - Wall is faster beyond the spread at single@131k and 8x1k@1M, and at parity (0 inside the paired IQR) elsewhere.
- Harness: tests/perf/test_sr2_forensic.py (thin; the body is sr2_lib.py, reloaded every run: DS41-596).
  - Both formats' KV caches and states are allocated once, each in its switch, and run interleaved A B / B A.
  - Program-cache misses are refused in the measured rounds.
  - Wrappers note the record copy / 16-bit pack rows and label the gather_engine launches (region / drain / signal /
    ready / derive).
  - SR2_STAMPS adds the device-clock stamps pass (history_gather.TRACE + gather_hide.Stamps).
  - SR2_STAMP_PROF=0 runs it without the profiler (DS41-602).
  - Host analysis: tests/perf/sr2_analyze.py <dir> --stamps <dir>.
- "Single 8192" here is ChunkDescriptor.single with PACKED=off (the single_gather path). SR.1's "1x8k" was a
  one-segment GluedChunk on the packed path.
- SR.1's "drain 1.23 vs 0.63" was the rt profiler's history_gather booking of gather_engine region programs (K-83:
  layer 0's region reads 0.001-0.68 ms in either format). Stamped drains: 0.014 ms each at 4x2k@1M, both formats.
- The one 4-bit-only cost: host time of ttnn.mesh_partition in packed_glued.GluedCall._compress (1.02 ms host a packed
  chunk, 4 calls). Reported, not changed.
- Raw data: /scratch/dnijemcevic/sr2/{base,stamps,stamps_noprof}; env /scratch/dnijemcevic/sr2/env.txt.
- Per-chunk values (rule 20): none touched (no model code changed).
- Re-run: `CMD="$(cat /scratch/dnijemcevic/sr2/env.txt) SR2_POS=131072,1024000
  SR2_CELLS=4x2k|1024000,single|1024000,8x1k|1024000,4x2k|131072,single|131072 SR2_RUNS=12 SR2_WALLS=12
  SR2_DIR=<dir> scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_sr2_forensic.py"` through `resident submit`; the stamps pass
  adds SR2_RUNS=0 SR2_WALLS=0 SR2_STAMPS=12 SR2_STAMP_PROF=0. Gate: `PYTHONPATH=$PWD python -m
  models.demos.common.bringup gate SR.2 --spec $BRINGUP_SPEC --check`.
- Gate unit SR.2 (test_compress_kv_served at the spec's 5120 chunk, a fresh process) failed in two tests SR.1 had
  only run at BRINGUP_CHUNK=8192 (DS41-603). Fix, test only: test_owned_gather_served and test_engine_gather_served
  check each side (S engine slab, U own slab) with its own slab rows and its own record buffers. The comparison is
  unchanged (S == U byte for byte on rows [0, h) of every owner). Unit: PASS (9 tests, 92 s).

## MK.1 (fix, attempt 1, 2026-12-21): the packed 4-bit served write masks after the gather, no mesh_partition
- OWNER 2026-12-21: as the 16-bit path, the padding is zeroed after the SP gather. tt/packed_glued.GluedCall._compress
  (COMPRESS_KV_SERVED=bfp4_rows) now encodes the chip's own rows as they are (own_records), gathers the records, and
  hands the chunk's keep (`_ckeep(n)`, the same [1, 1, n, 1] bf16 TILE the 16-bit path multiplies its gathered rows
  by) to the record move. Gone: the per-source `ttnn.mesh_partition(keep)` and the pre-gather multiply.
- Where the zeroing runs: in the record move the writes already make (tt/compressor.record_rows ->
  ttnn.bringup.ds41.embedding, new fork option `keep`: an output row whose source record's keep is 0 is written as zero
  bytes). keep is threaded through write_lanes / _write_lanes_multi / _write_lanes_window / _lane_rows and the
  fallback TtServedRows.write -> _write_gathered_records (ckv records only; index keys unchanged, bf16 path unchanged,
  single path TtCompressor.records untouched).
- Why not a separate mask op on the gathered records: stock binary ops take no uint8 MUL. typecast u8->bf16, multiply
  by keep, typecast back is byte-identical but costs host 0.27-0.36 ms a call, against 0.23-0.30 for the
  mesh_partition + multiply it would replace (probe, first rounds). Fused into the move: +0.002 ms host and
  +0.006 ms device a call.
- Byte identity (DS41-604): a zero row's 320 B record is all zero bytes, -0.0 rows included (old side checked on all
  32 chips). The move with keep equals PW.1's masked-before-gather records moved without keep, on all 32 chips. Cases:
  ratios 2 / 4 / 1, 4 / 8 / 1 segments with ends off the group grid, 414-494 padding rows picked, negative values,
  repeated rows. Probe: tests/perf/test_mk1_mask_probe.py (mesh only).
- DS41-597 still holds: the keep zeroes every padding source row, so the rows a write rounds up to (past ceil32(end))
  are zero, as before.
- Measured (tests/perf/test_mk1_compress.py, body mk1_lib.py: SR.2's one-load interleaved harness, sides before = the
  committed _compress kept in the test only, after = HEAD + MK.1; 12 clean + 8 profiled rounds; results/MK.1_report.md):
  _compress host -1.03 ms a chunk at 4x2k@1M, -1.06 ms at 8x1k@1M (paired medians); device -0.007 / -0.010 ms; chunk
  wall at parity (0 inside the paired IQR). Raw: /scratch/dnijemcevic/mk1/summary.json.
- Per-chunk values (rule 20) this change touches: keep. It is the derive's persistent ckeep output (device data from
  the chunk header; PACKED_GLUED_DYNAMIC=on), bound as a tensor (a runtime address, never a program attribute). Only
  its presence is in the embedding's program hash. No new host transfer, no new program a layout.
- Fork: ds41/embedding `keep` (CHANGELOG MK.1). The default None leaves every existing call's program and hash as it
  was. Diff vs main: + the `keep` delta (types: 1 optional tensor; validation; factory: 1 tensor parameter, 1
  scratchpad, 2 defines; reader: the piece read + MEM_ZEROS fill). No fork suite on the 8x4 (brief; the fork has no
  carried source tests): checked by the probe and the gate's model tests.
- Re-run: probe `scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_mk1_mask_probe.py`; measurement `<the gate's packed switches>
  MK1_CELLS=4x2k|1024000,8x1k|1024000 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_mk1_compress.py`, both through `resident submit`. Gate:
  `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MK.1 --spec $BRINGUP_SPEC --check`.

## KC.1 perf (attempt 5, 2026-12-21): the fused KV compressor op behind COMPRESSOR_FUSED, on top of SR.1 / SR.2 / MK.1
- OV-171: re-applied /scratch/dnijemcevic/kc1/kc1_attempt4.patch (tt/compressor.py, tt/model.py, tt/settings.py,
  tests) and test_kc1_op_probe.attempt4.py (tests/perf/test_kc1_op_probe.py). packed_glued.py conflicted with MK.1 and
  was redone by hand.
- Expected saving (perf_guide sections 1 and 4, written before the probe): an 8192 chunk makes 4 KV-source calls.
  Device: the op (30 / 23 us at 1024 rows, NP.1) replaces pair_pool + norm + rope + mask + ckv_bfp4, about
  0.3-0.4 ms a chunk on a whole chunk. Host: 3-4 fewer launches a call, ~0.1-0.2 ms a chunk.
- Change vs attempt 4 (MK.1): a packed chunk no longer zeroes p rows before the op. MK.1 moved the packed padding
  mask after the gather (record_rows' `keep`), so under `on` the op runs on the unmasked p at valid n and its records
  go into the same masked move as the stock own_records. Gone: `_mask_p(keep=...)`, `TtCompressor.__call__(keep=)`,
  the per-source mesh_partition + repeat_interleave + typecast of attempt 4. `_mask_p` stays for single-request
  padded / replay chunks only (DS41-605).
- Per-chunk values this change touches, and how each reaches the device (rule 20):
  - start, end, write_from: host ints the model already has. They pick `_mask_p`'s thresholds, scalars of
    ttnn.lt / ttnn.ge, as PW.1's `records` does. Single-request chunks only.
  - The op's valid: always n, one program.
  - The packed keep: MK.1's device-derived `_ckeep`, unchanged, applied by the record move.
  - cos / sin: `rope.rows`, as before.
- Probe (verdict pays; results/probes/KC.1.json, attempt 5; one load, off/on interleaved, 15 rounds, medians):
  - Op section (mesh only, sync ms a call, host-bound ~1 ms): r2 -0.04..-0.09 (replay -0.01), r1 -0.06..0. On vs the
    fp32 CPU reference equals off (ckv 0.1193, k 0.0264). Rows outside each write are byte-equal, and on is
    deterministic.
  - Model (layers 0-20), wall / device ms: 4x2k@1024000 -0.76 / -0.86 (headline), single@131072 +0.02 / -0.11,
    single@1024000 -0.37 / -0.39. 0 builds, 0 nondeterministic layers, 0 masked calls.
  - Attempt 4's 4x2k gain was -0.13 / -0.14. MK.1 removed the packed p mask.
- Gate (`--check`, units in two runs plus the remaining accuracy units; run1/logs/KC.1.units.log): every unit PASS
  except two.
  - FAIL test_long_golden_packed_l02: AssertionError (8320, 8192) in history_gather.owned_tails_prepare (DS41-607).
    It comes from shapes only, before any accuracy check; not the op. Not fixed (outside this perf pick; the brief
    says stop).
  - NOT RUN test_profile: F283 refuses it in the perf process (DS41-609, a tasks.yaml issue). It also stays unrun
    because a frozen test failed (the brief: no profile then).
- Test fixes: test_history_bfp4 reads owner slots at history_gather.stride (PF.2, R + OWNER_SKEW) and compares only
  the {prefetch, tail, full} counts. test_compress_kv_served lost attempt 4's packed p-mask case. Reach metrics are
  written untagged (DS41-608).
- Re-run: op probe `DS41_COMPRESS_KV_SERVED=bfp4_rows KC1_OP_N=150 KC1_OP_CHUNKS=8192 scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_kc1_op_probe.py`. Model probe `<the
  gate's packed env> KC1_SIDES=off,on KC1_N=15 KC1_CELLS=4x2k|1024000,single|131072,single|1024000
  scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_kc1_model_probe.py`. Both go through `resident submit`, and
  KC1_CELLS must be unquoted. Gate: `python -m models.demos.common.bringup gate KC.1 --spec $BRINGUP_SPEC --check`.

## OT.1 fix.1 (2026-12-22): stopped, the fix is outside the allowed paths
- Cause (DS41-610): the packed history is sized by start + whole chunk, not by each segment's end. At 522240 of a
  524288-token slot that gives 65 x 128 = 8320 rows, against a slab of 8192.
- The same formula is in history_gather.owned_tails_prepare, gather_hide.py:560 and :754 (with the GE.1 equality
  assert at :1021), sparse_attention._compressed:188 (asserts nb*stripe <= rows; called from packed_glued.py:1426) and
  engine_derive.cpp D_TAIL. Changing history_gather alone trips GE.1 or the reader's assert. No code changed, no device run.
- Patch plan (end = min(start + chunk, SegRun.run_end); D_TAIL reads the header's actual_end): results/OT.1_report.md.
- Per-chunk values touched: none (no change). The planned fix reads actual_end from the chunk header that is
  already on the device (a runtime word, so no rebuild).
- Re-run: `python -m models.demos.common.bringup gate OT.1 --spec $BRINGUP_SPEC --check`.

## KC.1 perf (attempts 6-7, 2026-12-22): segment-end fix folded in, OV-178's isolation-case fixes, the four gate units
- Expected saving: unchanged from attempt 5 (probe pays, A/B measured; owner: nothing re-measured).
- Segment-end fix (OT.1 report, 'The fix'; DS41-610):
  - `history_gather.chunk_periods(start, chunk, end)` = ceil(min(start + chunk, end) / chunk).
  - Used at owned_tails_prepare, gather_hide :560 and :757, and sparse_attention._compressed (packed_glued passes
    r.run_end). OwnedGroup gains `ends`.
  - Device: engine_derive.cpp kind 3 D_TAIL_END. hi = ceil(min(st + C, actual_end // KV_BLOCK x KV_BLOCK) / C) M for a
    header segment; SEG_VALUE / actual_end 0 behave as kind 2. JIT kernel: no rebuild.
- Per-chunk values touched (rule 20):
  - Segment end: the host's SegRun.run_end, already used for the segment's plan.
  - Device: the chunk header's actual_end word, read by the derive kernel (runtime data; the template is keyed by kind
    and mul only, so a new end builds nothing).
- Isolation case `_segment_end` (tests/packed/test_served_isolation.py, the last case):
  - OV-178 (1): the shipped packed call runs with gather_engine.CHECK on; asserted that the derived table == the host's
    trimmed table and that it has D_TAIL_END entries.
  - Gotcha: the first run of the check read back NO table. J's 6144-token history is under GATHER_ENGINE_MIN_HIST, so
    the chunk took GH.1's basic plan and the derive was never reached. Both sides' packed calls now force
    GATHER_ENGINE_ALWAYS=on (rule 23). Their builds are recorded as served_iso_segend_engine_builds (not gated).
  - OV-178 (2): stock-side builds are recorded as served_iso_segend_stock_builds (not gated); comments say keep it last.
- test_long_golden_packed_l02 (attempt 6 run, on): past the 8320/8192 assert.
  - FAIL lg_chunk_err_topk_idx_L02_r0..r3 = 1.0 > limits 0.29421 / 0.29245 / 0.28995 / 0.30777 (DS41-611).
  - Everything else is within limits. compress_kv chunk rows: device 0.1142 / 0.1135 / 0.1138 / 0.1143, limits
    0.2025 / 0.2016 / 0.2020 / 0.2028.
  - Cause: a packed chunk never puts its segments' top-k into the request states (only model.py:705, single path), so
    the readout's chunk rows are -1. It is not the compressor op (block top-k == plain top-k, 0 mismatches; layer 2
    output rel 0.047-0.052 vs limit ~0.10). Not fixed: the owner decides.
- Re-run: `python -m models.demos.common.bringup gate KC.1 --spec $BRINGUP_SPEC --check --unit KC.1#test_served_isolation`.

## KC.1 attempt 8 (perf, 2026-12-22): OV-179, the packed 512k unit without topk_idx
- Change (test only): tests/packed/test_long_golden_packed_l02.py compares the golden through `_Served` (NOT_SERVED =
  topk_idx). Why: the top-k is not served, and only the single path puts st.topk (tt/model.py:705). The packed
  readout is -1, so lg_chunk_err_topk_idx = 1.0 by construction (DS41-611). The packed top-k stays gated by
  lgp_bsel_mismatches == 0.
- No model change and no per-chunk value touched; no device path, probe or A/B change.
- Run: `gate KC.1 --check --unit 'KC.1#test_long_golden_packed_l02'`. The unit name needs the `KC.1#` prefix: the bare
  name is refused.
  - pytest passed (rc 0) and all 4 requests are within every limit (table in results/KC.1_report.md).
  - The gate verdict is FAIL on engram_tail metrics only (value 0, limit 0.667 recorded). This is a shared-gate bug,
    DS41-612: core/gate.py:94 `_TEXT_TAG` matches `_tail...` as the text tag. It is not fixed here (shared code).
- Gotcha: a metric name holding `_t<letter>` gets no limit when the run is text-tagged (`_tagentic_cc`).

## TW.1 attempt 3 (fix, 2026-12-22, rev C c10u02): STEP 3, model-level determinism at case A
- State on arrival: STEP 1 / 2 and upstream 40d443f5bed1's header wait were already committed (15359ade2ab, 1737d867d7d).
  The tree diff was orchestrator ledger files only. The upstream object is not in this node's store, so byte-identity
  was not re-checked here; it was checked on b09u08.
- STEP 3 (OV-178): test_topk_k512_two_chunk_model, one chunk at 128000 (preceded by the real chunk at 122880) on a
  fresh 133120 state. Run twice on one load, with another prompt between.
  - Result: 0 bits differ over both final hiddens and 48 served state tensors.
  - Case A was reached: 3 index top-k calls a run at valid length 66560 (130 chunks = 32 x 4 + 2, layers 2 / 8 / 14).
- Test change: random ids (seeds 0 / 1) instead of b2b.ids. DS41-615: the novel prompt is 56320 tokens, and the first
  submit asserted after the load. DS41-596: after the test edit, `resident yield` and then start again (one more
  device open).
- Per-chunk values: none touched; test only.
- Re-run: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task TW.1 --cmd
  "TW1_MODEL_DET=1 BRINGUP_BATCH_MAX_SEQ=133120 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/test_topk_k512_two_chunk.py::test_topk_k512_two_chunk_model"`.
- Gate: `gate TW.1 --check` (the model unit skips without TW1_MODEL_DET=1).

## HT.1 attempt 1 (fix, test only, 2026-12-22, rev C c10u02): Hide.tails' basic branch isolation case (STOPPED)
- New test: tests/packed/test_tails_basic_isolation.py (ISOLATION_TEST, BATCH_SHARED, the full load with HR.1's environment).
  - Setup: HISTORY_FORMAT=bf16, COMPRESS_KV_SERVED=bf16 and COMPRESSOR_FUSED=off go into the load's frozen snapshot
    only (DS41-314: no refresh; DS41-570: the environment stays the load's, so the batch reuses the model). A fresh
    Bench is built under them.
  - Case: J [0,8192), [8192,14336), then J[14336,16384) | K | L | M [0,2048), compared vs alone and run twice.
  - Reach counters: a wrapper on Hide.tails plus tail_prepare / chunk_periods on the module that Hide.tails' globals
    read (DS41-380).
- Result: the model was reused (0 loads). Then runtime.compile asserted in packed_onecall.sdpa_lanes (bfp4 records
  only), so the basic branch is unreachable (DS41-616, results/HT.1_report.md). I stopped and changed no model code.
- Gotcha: a tail plan needs start >= chunk, because the prefetch of 0 periods returns None. The 6144-history small form
  cannot build a plan.
- Gotcha: a Bench whose __init__ raises leaks its KV cache and states in the held process. Stop or yield the resident
  runner afterwards. I ran `resident stop`.
- Per-chunk values: none touched (test only).
- Re-run, once DS41-616 is resolved: `gate HT.1 --spec $BRINGUP_SPEC --check --unit HT.1`.

## TA.1 attempt 1 (perf, 2026-12-22): upstream 40d443f5bed1's DEST-bank wait in the top-k split kernel, re-applied for the A/B
- Change: tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/experimental/ckernel_sfpu_topk_xl_split.h, +3/-5. After the edit it is byte-identical to 1737d867d7d (upstream 40d443f5bed1). `math_row` now uses `need = posted` when K == 512 && num_chunks == 2 (DS41-613). Nothing else changed.
- Expected saving a chunk (written before the edit): device ~0, host 0. This is a correctness wait, not a speed-up.
  - TW.1's op table: case A 261.1 -> 260.5 / 571.5 -> 571.6 / 854.1 -> 854.2 us a call (160 rows), 428.9 -> 431.2 us (packed 256 rows).
  - Reach: 3 calls a chunk (layers 2 / 8 / 14) only at the case-A lengths, so at most ~+0.01 ms a chunk, below the noise (perf_guide section 9).
  - The 1024000 cell takes the block path and is the control.
- Switch: none. The owner said "nothing else", and the header is JIT-compiled LLK, so it has no Setting. The 'before' side is the tree without the edit (698e352bded). DS41-614 / F380: the resident runner restarts on an LLK edit, and a hand-held process keeps the old kernels.
- Per-chunk values: none touched. The kernel's wait depends on K and num_chunks, which are compile-time args of the program it is already in, so it adds no runtime arg and no new program-cache key.
- Device runs: none, by owner order (the orchestrator measures both sides through the gate's units). I wrote no probe record (the overseer records TW.1's table) and ran no gate --check.
- NON-MODEL CHANGE: tt_metal/tt-llk/.../ckernel_sfpu_topk_xl_split.h: upstream 40d443f5bed1's fix, byte-identical (already upstream).

## HT.2 attempt 2 (fix, 2026-12-22): isolation of a packed chunk whose segment ends inside it, two variants (noeng / eng)
- Model change (kept from attempt 1): tt/gather_hide.py Hide.tails. The basic (non-owned) tail loop is replaced by a
  RuntimeError that names the reason (DS41-616: dead on HEAD, because bfp4 makes every gathered source owned). The
  owned branch and the engine branch are unchanged.
- New test: tests/packed/test_tails_isolation.py (ISOLATION_TEST, BATCH_SHARED, the gate's full load and shipped
  settings, bfp4 history). The case is J [0,8192), [8192,14336), then J[14336,16384) | K | L | M [0,2048). J's segment
  starts mid-period and ends inside the chunk, so chunk_periods trims it (2 periods, not 3).
  - noeng: the basic plan, Hide.tails' owned branch.
  - eng: the same load with GATHER_ENGINE_ALWAYS=on at call time.
- OV-187 fixes in this attempt:
  1. Before EVERY case-chunk call (alone and packed), every owned history buffer (history_gather._BUF, hist_owners set,
     bfp4) is filled with 0x77 on the device: page_copy from one junk tensor per shape. Without this, the alone J leaves
     its tail rows in the source's shared buffer.
  2. eng's packed slots are rotated (J K L M -> 3 0 1 2).
  3. Actual sends are counted: owned_tails_send calls and rows (noeng), and gather_engine.Engine.region launches with
     an oob piece (eng). Both are wrapped on the modules Hide's globals read (DS41-380). Each must be > 0, and eng must
     have 0 basic chunks.
  4. Bystander digests are taken only 3 times: before noeng, between the variants, after eng.
- Gotcha: the gate's test_determinism unit asks for a fresh process, so this unit's Bench may be the process's one model
  load. The test asserts loads <= 1 (attempt 1 asserted == 0 and failed on that alone; its isolation was clean).
- Per-chunk values: none touched. The model change only removes a dead branch, and the test's poison is test-side.
- Re-run: `gate HT.2 --spec $BRINGUP_SPEC --check --unit HT.2#test_tails_isolation`.
