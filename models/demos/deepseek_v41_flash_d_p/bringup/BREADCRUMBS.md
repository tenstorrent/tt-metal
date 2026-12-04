## NC.3 (perf, attempt 1): the per-layer fabric sends to a native C++ op (ttnn.layer_send)

- Expected saving a chunk (written before the first measurement, after the code; perf_guide: host-only change, the same
  kernels): device ~0; host: the Python prepare/run_prepared patching goes, the C++ program-cache hit stays; by DS41-398
  ~10-40 us a call (more for the calls with many value slots: glued 96, multi 15 a segment) x 20 calls a form a chunk
  (layers 0-19) = ~0.2-0.8 ms host a chunk for each form a chunk runs (single: window fused + snapshot; packed 4 x 2k:
  glued + multi).
- What: one native device op `ttnn.layer_send(io, plan, values)` in ttnn/cpp/ttnn/operations/layer_send with six
  program kinds (WindowSend.__call__ / .fused, SnapshotSend static / _call_dyn / multi, GluedSend). Every chip's program
  is the Python _build* loop body for that chip; the 11 kernel strings moved verbatim to device/kernels (generated from
  the module strings; GluedSend's `#define G_SEND/G_RECV` prefix became KernelDescriptor defines). The routes stay
  Python's (combine_rf route / mesh_plan, computed once in __init__ as before) and go to C++ once per instance as a
  `ttnn._ttnn.operations.layer_send.layer_send_plan` (its hash computed once); the static snapshot's pattern plan
  (tree / _dir / masks) ported to C++ (layer_send_program_factory.cpp pattern_plan; _dir keeps mesh_plan's order).
  Program key: the plan hash + per io tensor its buffer type / layout (sharded: memory config + padded shape, FIX.32);
  the per-call values (page0, packed ring rows / codes, ring pieces, carries) are an attribute outside the key, written
  with the io addresses into recorded runtime-arg slots by override_runtime_arguments (the Python route's io and value
  slots, one for one).
- Hand port, not tt_ops_code_gen native_migrate (NATIVE_PORT_RULES allows it "if the tool cannot"): the tool ports one
  ttnn.generic_op package with its own acceptance suite; these are four model classes (six programs) sharing fabric
  routing state and run_prepared value slots, with no op package or tests to migrate from (DS41-400). The separate
  checkout was not used.
- Model call sites unchanged (attention.py / model.py / packed_glued.py call the same methods). Each class has
  `route = "native"` (class attribute); `"python"` keeps the prepared route reachable for the op test only. No setting:
  the allowed paths exclude tt/settings.py (as NC.1 / NC.2). Guard `getattr(self, "_hops", None)` (DS41-353: a held
  instance from before a reload).
- Gate test tests/native/test_native_sends.py (BATCH_SHARED, BATCH_LAYERS none; held mesh, 0 model loads, 28 s): 10
  cases (window_fused8192 / 5120, window8192, snap_dyn / snap_static x own / mixed, snap_multi4, glued4x2k mixed /
  temps tails), fixed-seed bytes in every io tensor of every chip, the served snapshot tensor ND-sharded as
  tt/served.alloc_served. Mismatch / repeat / cache growth 0 in every case. Host a warm call native vs python: window
  fused 46.8 / 56.8 (8192), 47.5 / 57.2 (5120), window 43.2 / 47.5, snap_dyn 50.5 / 65.3-66.1, snap_static 53.5-55.2 /
  66.9-70.9, multi4 88.2 / 135.5, glued 71.3-72.0 / 121.3-121.9 us. Device: window equal (40-43 us), glued equal
  (66 us), snapshot 51-57 vs 60-64 us, multi 90 vs 130 us (same kernels and args; not investigated: op level only).
  Saving a chunk (20 calls a form): single 8192 ~0.2 (window fused) + ~0.3 (snapshot) ms host; packed 4 x 2k ~1.0
  (glued) + ~0.9 (multi) ms host; device ~0 (window / glued) to -0.2 / -0.8 ms (snapshot / multi). Report
  results/NC.3_layer.md.
- Cores (rule 18, no matmul): as the Python programs: core (0, 0) a chip (window / glued; fused copy cores (0..NC-1, 0)),
  snapshot home (0, 0) + a port core (1 + d, 0) a fabric direction.
- Rule 20, per-chunk values this touches: page0, the 4 ring rows / block codes (snapshot), the ring pieces (window
  fused, glued), the carries (active, tail slot, first page, rotation; glued), the multi segments' ring / slab
  addresses: all runtime args written on a program-cache hit (0 growth on fresh buffers with new values); the io
  addresses likewise. Nothing on the host but the values list a call (as before).
- Not run: `orchestrator measure --task NC.3` and any model load (NATIVE_PORT_RULES.md, owner: op-level checks only; the
  series' one ladder is NC.8).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate NC.3 --spec $BRINGUP_SPEC --check`; build:
  `cmake --build build --target install`.

## NC.4 (perf, attempt 1): STOPPED before any code. The three programs are not on the shipped MoE path

- Expected saving a chunk (written before any code, perf_guide section 2 "pick the target"): device 0, host 0 on the
  shipped path, because none of the three programs runs there:
  - Default `MOE_BLOCK_SRC=block` (owner 2026-11-18): tt/moe_block_adapter.py:378 -> tt/moe_block_v2_adapter.py, which
    builds models/demos/moe_block/tt/moe_block.py MoEBlock on `ttnn.bringup.moe_block` (C++ ops: moe_head,
    sparse_dispatch_2d, routed_experts_combine, moe_tail; OWN_ROWS: stock all_to_all_async_generic + to_layout + add).
    That file imports none of tail_a2a / tail_engine / fused_head. The fused head and the tail all-to-all / tail
    engine are already native C++ there (ttnn/ttnn/bringup/moe_block_ttnn/moe_head, moe_tail/device/moe_tail_plan.cpp
    make_tail_all_to_all_plan / make_tail_engine_plan).
  - tail_a2a.TailA2A, fused_head and tt/prepared_tail.ShapeKeyedTailA2A run only under `MOE_BLOCK_SRC=carried`
    (models/demos/moe_block/moe_block.py FusedTail / FusedHead; prepared_tail.install is called only in
    tt/moe_block_adapter.py TtMoEBlockLayer.block, line ~329). The "20 calls a chunk" is the carried path's count
    (P.14 census, before P.43 / 2026-11-18 moved the default).
  - tail_engine.TailEngine runs only with a latent (moe_block.py FusedTail.__init__: `model.latent_dim is None` ->
    TailA2A); DSV41_FLASH has no latent, so it never runs for this model on any path.
  - Run evidence: the last model loads (logs WA.4R.log, WA.4R5.log, 2026-11-27) log
    `models.demos.moe_block.tt.moe_block:__init__` (the block path) and no carried MoEBlock / TailA2A / fused_head line.
- Decision: no port. A hand port of three Python prepared programs (~2900 lines with inline kernels and fabric routes)
  for a non-default path is debt with 0 ms saved a chunk. The gate test test_native_moe_tail.py was not written: its
  metrics only make sense for a port. The owner decides whether to (a) drop NC.4, (b) re-point it at a prepared
  program that does run on the block path (none in the MoE block: its ops are C++), or (c) port the carried path anyway.
- No device run, no code change. Report: results/NC.4_layer.md. Known issue DS41-401.

## NC.5 (perf, attempt 1): the low-bit forks to native C++ (pair_pool, pack / unpack_fp8_rows, ckv_bfp4_rows)

- OV-82 (which programs run on the shipped path; checked before any port):
  - pair_pool: runs. TINY_KERNELS=on (default) -> tt/compressor.py TtCompressor._pool (ratio-2 KV sources 2 / 8 / 14),
    x [1, 1, S/SP, 1024] fp32 (ATTN_SP32 full rows: 1024 rows at 8192, 640 at 5120). X.10 census lists
    ttnn.bringup.pair_pool a layer.
  - pack_fp8_rows: runs. INDEX_K_SERVED=fp8_row192 (default) -> compressor.fp8_rows_tile (the served Blaze index rows).
  - unpack_fp8_rows: runs. INDEX_K_SOURCE=served (default) -> tt/index_keys._decode; with POS_DYNAMIC=on (default and
    every packed gate) whole_grid=True and COMMON_VALUE_SLOTS=on -> common_values=True.
  - ckv_bfp4 (the plain entry): DROPPED. HISTORY_FORMAT=bfp4 packs the history in tt/history_gather._pack, which under
    POS_DYNAMIC=on (default; page_copy.dyn("hist") true outside fixed-lane chunks) calls ttnn.bringup.ckv_bfp4_rows
    (_pack_rows, MB.4). The plain ckv_bfp4 program runs only in fixed-lane packed chunks (PACKED=on with
    PACKED_GLUED=off; every packed gate sets PACKED_GLUED=on) and on the non-default WINDOW_KV_FORMAT=bfp8_* /
    CKV_FORMAT=bfp4_rows paths (attention.py / compressor.py call sites). The census lines naming ckv_bfp4 (X.10,
    PB.9X `_pack_fixed`) date from before MB.4. Ported instead: ckv_bfp4_rows, the program the history pack runs.
  - bfp_round (same fork) runs on the shipped path (tt/indexer.py index query) but the task does not name it: not ported.
- Expected saving a chunk (before measuring; perf_guide: host-only, the same kernels): device ~0; host ~30-45 us a call
  (DS41-398; the pair_pool port's own bench: 74.5 -> 41.5 us at 640 x 1024) x ~3 pair_pool + ~4 pack + ~8 unpack + ~8
  history pack calls a single chunk (layers 0-20 under DECODER_SKIP=decode; KV sources 2 / 8 / 14 / 20) = ~0.7-1.0 ms
  host a chunk; packed glued 4 x 2k (24 decodes a chunk, PB.9X) ~1.5 ms.
- Ports (tt_ops_code_gen native_migrate in /scratch/dnijemcevic/native/tt-metal; dnijemcevic/native_gmm fast-forwarded
  to 8c35cf154d7; each run stacked on the previous port branch; tests.yaml golden = the entry's fork unit test;
  PATH must hold the checkout's python_env/bin, else "missing tools: clang-tidy"; `run --work-dir <dir>` reads
  init.json, `run --op` alone does not): pair_pool 27.1 min ported; pack_fp8_rows 28.7 min ported; unpack_fp8_rows
  first run not_ported in 10 min (its acceptance red on its base: the pack port had moved unpack's kernels and broken
  the compute kernel's relative include of ckv_round_bfp4.hpp, DS41-402), fixed on the pack branch (513891f1a7d:
  kernels back in fp8_rows_ttnn/kernels, include root-relative) and rerun with --fresh: 27.6 min ported;
  ckv_bfp4_rows 22.9 min ported. One entry a run: the tool ports `<pkg>:<op>` only (fp8_rows: two runs).
- Brought in with `git diff | git apply` (no conflicts) + `cmake --build build --target install`. On top: (1)
  ckv_bfp4_ttnn/kernels restored from 8c35cf154d7 (the tool moved the whole dir; ckv_bfp4 / bfp_round stay Python and
  bfp_round runs on the shipped indexer path; rotary_embedding_indexed and unpack's compute include
  ckv_round_bfp4.hpp from there) with ckv_bfp4.py's KERNELS back to ./kernels, and the C++ op's unused kernel copies
  (bfp_round_*, ckv_bfp4_reader) dropped; (2) test-only generic/ copies of the three pre-port Python modules with
  their pre-port kernels (unpack's include fixed for the deeper dir). Model call sites unchanged (same import paths,
  arguments, return values; index_keys._has_common_values still finds `common_values` in the C++ op's docstring).
- No setting: the allowed paths exclude tt/settings.py (as NC.1-NC.3); the old routes are reachable for the test only.
- Gate test tests/native/test_native_lowbit.py (BATCH_SHARED, BATCH_LAYERS none; held mesh, 0 model loads, 76 s): 10
  cases at the model's calls (pair_pool 1024 / 640 rows; pack 512 / 1024 / 320 / 640 rows; unpack whole-grid +
  common-values on ND-sharded served rows, history and chunk ranges; ckv_bfp4_rows on an ND-sharded slab, history
  and tail). Mismatch / repeat / cache growth 0 in every case (gate PASS, first run). Host a warm call native vs
  Python: pair_pool 24.1 / 73.3 and 20.0 / 60.2 us; pack 30.6-31.9 / 83.6-88.7; unpack 20.4-21.4 / 63.8-64.7;
  ckv_bfp4_rows 20.0-20.2 / 58.7-62.7. Device equal in every case. Saving a single 8192 chunk (call counts estimated:
  3 / 4 / 8 / 8) ~1.0 ms host, device 0 (expected 0.7-1.0). Report results/NC.5_layer.md.
- Cores (rule 18): unchanged (no matmul; the same grids as the Python programs, capped by the model's max_grid).
- Rule 20, per-chunk values touched: unpack's row_lo / row_hi / batch / out_row0 and ckv_bfp4_rows' src_row0 / n /
  row0 are common runtime args rewritten on a program-cache hit (0 growth with new values in the test), as the
  prepared programs' value slots were; pair_pool and pack have none (addresses only). Nothing new on the host.
- Not run: `orchestrator measure` (ab_mode none), any model load, the fork regression suites (owner: op-level only).
- Left for later: tests/perf/test_ckv_rows_host.py (a PB.MB4 perf probe, outside this task's paths) reads the removed
  `_ROWS_PREPARED`; bfp_round (shipped, indexer query) and the plain ckv_bfp4 are still Python prepared programs.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate NC.5 --spec $BRINGUP_SPEC --check`.

## NC.6 (perf, attempt 1): the indexer block-select fork (block_max_bf16, block_gather, block_keys) to native C++

- OV-82 (which programs run on the shipped path; checked before any port):
  - INDEXER_BLOCK_SELECT=on (default), INDEXER_BMAX_COMPUTE=on (default; tasks.yaml packed gates set it on too),
    INDEXER_BLOCK_SELECT_MIN / _MIN_PACKED auto = 163840 / 196608 compressed keys (tt/indexer.py BSEL_MIN_AUTO).
  - Single chunk: TtIndexer.__call__ -> use_block_select -> topk_of -> block_topk(n=int):
    block_max_bf16(strip_major=True, n=), block_gather(block=32), block_keys(block=32).
  - Packed glued (DS41_PACKED*=on, POS_DYNAMIC=on): tt/packed_glued.py:1581 use_block_select(packed=True) ->
    block_topk(n_tensor=each chip's [1] uint32) (the same three ops, the strip mode with a device length).
  - Run evidence: logs/WA.4R.shared/WA.4R_test_packed_walls.log, lanes4x2k p524288 / p786432 / p1024000: sections
    indexer_bmax 0.22-0.23 ms and indexer_gather 0.85-0.86 ms a chunk (the block path ran).
  - All three entries run: all ported. block_max_bf16's fold mode (factor=4, INDEXER_BMAX_COMPUTE=off) does not run
    on the shipped path, but it is a branch of the same entry: the port carries it (one op, two modes).
- Expected saving a chunk (before measuring; perf_guide: host-only, the same kernels): device ~0; host ~35-50 us a call
  (DS41-398 / NC.5: Python prepared 58-89 us -> native 20-32 us) x 3 ops x the index layers on the block path
  (3 index layers past the threshold, single 8192 at >= 655k tokens; packed glued 4 x 2k: 3 layers x passes) =
  ~0.3-0.5 ms host a chunk at long context, 0 below the threshold.
- Ports (tt_ops_code_gen native_migrate in /scratch/dnijemcevic/native/tt-metal; dnijemcevic/native_gmm fast-forwarded
  to d9d05d50b5c; one entry a run, each stacked on the previous port branch; golden = the fork's
  tests/unit/test_block_select.py for all three; runs under devjob): block_gather 20.9 min ported; block_keys 27.2 min
  ported (one golden-parity bounce in its final pass, fixed in round 5); block_max_bf16 22.0 min ported (both modes).
  DS41-402 hit after each of the first two runs: the tool moved the whole kernels dir and pointed KERNELS at the new
  op's dir; the siblings' kernels were put back in block_select_ttnn/kernels and KERNELS restored, committed on the
  port branch, before the next run (e47062de62f, 8dabc1d89f2).
- Brought in with `git diff --binary d9d05d50b5c HEAD | git apply` (no conflicts) + `cmake --build build --target
  install`. On top: block_select_ttnn/generic/ (test only): the pre-port block_select.py byte for byte below a note,
  and its four kernels. Model call sites unchanged (tt/indexer.py block_topk: same imports, kwargs, returns; max_grid
  is the ttnn.CoreCoord the C++ bindings take).
- No setting: the allowed paths exclude tt/settings.py (as NC.1-NC.5); the old routes are reachable for the test only.
- Gate test tests/native/test_native_block_select.py (BATCH_SHARED, BATCH_LAYERS none; held mesh, 0 model loads, 95 s):
  8 cases at the model's calls (strip transpose single 8192 / packed n_tensor / 5120; fold factor 4; gather and keys at
  8192 and 5120; T 524288 / 522240, Sq 256 / 160, max_grid). Mismatch / repeat / cache growth 0 in every case. First
  gate run failed in the test itself (DS41-403: freed the caller's output by id), fixed, then PASS.
- Measured (results/NC.6_layer.md): host a warm call native vs Python: strip 20.3-20.9 / 58.4-62.7 us, gather
  21.4-30.0 / 79.2-122.4, keys 30.9-31.1 / 87.1-88.3, fold 32.2 / 151.7. Device equal in every case (gather 246 us,
  strip 118 us, keys 33 us at 8192). Saving ~0.52 ms host a chunk on the block path (3 calls each op), 0 below the
  threshold; device 0 (expected 0.3-0.5 ms host).
- Cores (rule 18): unchanged (no matmul; the Python programs' grids, capped by the model's max_grid: 11 x 10 = 110).
- Rule 20, per-chunk values touched: block_max_bf16's n (kv_len // 32, single path) is a common runtime arg rewritten
  on a program-cache hit (0 growth with a new n in the test), as the prepared program's value slot was; the packed
  path's n_tensor is device data (each chip's length); gather / keys have none (addresses only). Nothing new on the host.
- Not run: `orchestrator measure` (op-level only, owner), any model load, the fork regression suite (owner).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate NC.6 --spec $BRINGUP_SPEC --check`.

## NC.7 (perf, attempt 1): the per-chunk prepared programs to a native C++ op (ttnn.chunk_program)

- OV-82 (which programs run on the shipped path; checked before any port; defaults + the packed gates' switches
  DS41_PACKED*=on, POS_DYNAMIC=on, PACKED_CHIPS=on default, PACKED_HIST_OWNED=on default):
  - GluedRows: runs. Single chunk: POS_DYNAMIC=on -> page_copy.dyn("rows") -> rope.RopeTable._rows / compressor
    CompressRope make one start a GluedStarts piece -> lane_rows.glued_rows (cos then sin, back to back); packed glued
    chunks: GluedGeo.starts (GluedStarts) -> the same.
  - PageCopy: runs (page_copy.dyn parts under POS_DYNAMIC=on: DeviceScalars picks, server-order row, window carry,
    history pack / tail / slab rows, replay rotation; the glued parts on packed chunks).
  - IdsReorder: runs (single chunk, POS_DYNAMIC=on: model.reorder_ids, adapter's engine input).
  - GluedIdsReorder: runs (packed_device.glued_dev_ids: glued chunk with its header, POS_DYNAMIC=on; PACKED_CHIPS=on:
    align > 0, no gather).
  - Derive: runs (packed_glued.GluedCall: dynamic_on() -> derive(...).begin; keep / ckeep / region / idx / srv; the
    MoE span's keep under PACKED_MOE=on).
  - OwnedSend: runs (PACKED_HIST_OWNED=on default with chip-aligned lanes: history_gather.owned_*; PACKED_KEYS_OWNED=on
    default: owned_keys). Run evidence: logs/WA.4R.shared/WA.4R_test_packed_walls.log lines 18-26 ("PB.HG owned
    histories: one buffer a source", "PB.KR keys: source 2 rows held ...").
  - LaneRows: DROPPED. It runs only for a tt/rope.LaneStarts start (PACKED_HOST_FAST=on fixed-lane chunks); nothing in
    tt/ constructs a LaneStarts (grep: only tests/packed/test_lane_rows.py), and PACKED_CHIPS=on makes every packed
    chunk a glued one (GluedStarts).
  - ChipRows: DROPPED. Under PACKED_GLUED_DYNAMIC=on the indexer runs packed_glued._index_dynamic, whose ChipRows calls
    (_rows_in_rows) run only for a phased pass or a pass > 0; with chip-aligned lanes (PACKED_CHIPS=on, GluedGeo.align)
    every chip holds one segment from its first row: passes == 1 (asserted, packed_glued.py:180) and the phase
    (0 - off) % R == 0, so p == 0 and not phased: `direct`, no copy. Its other callers (_index's roll / phase / keep)
    are the non-dynamic path.
- Expected saving a chunk (written before the code; perf_guide: host-only change, the same kernels): device ~0 (the
  fused derive sections run on separate cores of one program: at most -0.1 ms); host ~25-45 us a call (DS41-398 / NC.5:
  Python prepared 45-90 us -> native 20-45 us) x the calls: single 8192 ~40-80 page copies + 3 rope pairs (6 -> 3
  calls) + 1 ids reorder = ~1.5-3.5 ms; packed 4 x 2k: + the derive runs (~6-10 -> 1 at begin + the valued region /
  srv) + 1 glued ids + ~20 owned sends (fabric programs, 32 chips: ~50-100 us saved each) = ~3-5 ms host a chunk.
- What: one native device op `ttnn.chunk_program(io, plan, values)` (ttnn/cpp/ttnn/operations/chunk_program) with six
  kinds: PAGE_COPY, GLUED_ROWS (1 or 2 (table, out) pairs a program), IDS_REORDER, GLUED_IDS, DERIVE (sections),
  OWNED_SEND. Plan once per Python instance / geometry (`page_copy.native_plan`; hash computed once); program key =
  plan hash + per io its buffer type / layout / page size (sharded: memory config + padded shape, FIX.32); per-call
  values and io addresses are runtime-arg slots (common args for GluedRows' pieces and OwnedSend's values) rewritten
  by override_runtime_arguments. Program ranges as the Python MeshProgramDescriptors: whole mesh (page copy), an SP
  row (glued rows, ids), a chip (derive, owned send). Hand port (DS41-400), not native_migrate: model-internal
  classes, no op package; the separate checkout was not used.
- Kernels: page_copy / ids_reorder / glued_ids / owned_* moved verbatim from the Python strings (owned: _COMMON as
  owned_common.hpp). glued_rows.cpp = the GR_COMMON kernel with NPAIR pairs copied one after the other (each pair the
  same pages in the same order). derive.cpp = the kernel with @ACCESSORS@ replaced by ONE x_args for every output
  (all DRAM interleaved: checked by the op; the Python chain's accessors were all equal) and the section switches as
  defines.
- Fusions (bit-identical, mismatch 0): (1) RoPE cos + sin of one start in one program: rope.RopeTable._rows (dyn
  rows) and compressor.CompressRope (glued, dyn) call `lane_rows.glued_rows_many` (falls back to two calls if the
  tables' geometry differs). (2) Derive (DS41-404): `Derive.begin` runs every value-free section (keep, ckeep, idx)
  an earlier chunk used, in ONE program, each section on its own cores (region 8 x 2 from (0, 0), single-core sections
  8 a row after it); region (a layer's masked-carry bits) and srv (which segments write) take values from host chunk
  state at their call and run alone (the kernel and cores of the Python route). A section first met mid-chunk runs
  alone and joins from the next chunk on; an idx section registers with its block-select twin (rule 20, see below).
- Not done: IdsReorder as the embedding's reader (brief: "if simple"): the reorder is a one-core kernel after an SP
  all-gather; folding it into ttnn.bringup.embedding means a new reader option in that fork that re-derives each row's
  source and clamps; ~25-40 us host saved at most (one launch). Not simple; the native op already cuts its host.
- No setting: the allowed paths exclude tt/settings.py (as NC.1-NC.6); each class has `route = "native"`, `"python"`
  keeps the prepared route reachable for the op test only. LaneRows and ChipRows stay Python prepared programs
  (not on the shipped path, above).
- Gate test tests/native/test_native_chunk_programs.py (BATCH_SHARED, BATCH_LAYERS none; held mesh, 0 model loads,
  ~100 s): 16 cases at the model's calls (page copy: history records 320 B, bf16 tiles, a uint32 row, the ND-sharded
  served slab; rope 8192 / 5120 / packed 4 x 2k pieces, compressed rope 8192 / 5120 (ratio 4); ids 8192 / 5120;
  glued ids cap / end with align 256; a whole derive chunk (keep, ckeep 2048, idx plain / block-select / candidate,
  region, srv 1 and 3 segments; chunk 1 sections alone, chunk 2 the begin program); owned send history (320 B, axis
  0) and keys (1088 B, axis 1), 4 chip-aligned segments). Mismatch / repeat / cache growth 0 in every case, every
  in-place call wrote its destination. Gate PASS.
- Measured (results/NC.7_layer.md; host a warm call native / python, device native / python): page copy 19-29 /
  54-88 us, device equal; rope pair (cos + sin) 81-94 / 296-341 us, device 5.5-11.4 / 6.3-11.9 us; ids 91-131 /
  122-172 us (the SP all-gather stays); glued ids 41-42 / 65-66 us; derive chunk 246 / 498 us, device 219 / 285 us;
  owned send 89-91 / 107-110 us (its Python preamble dominates), device equal. Saving a chunk (call counts estimated,
  not counted on a model run: op-level only): single 8192 ~40-80 page copies x ~36 us + 2-3 rope pairs x ~215 us +
  ids ~35 us = ~2.0-3.6 ms host; packed 4 x 2k: the same page copies and rope + derive ~0.25 ms + glued ids ~0.02 ms +
  ~20 owned sends x ~18 us = ~2.5-4.2 ms host, device -0.07 ms (derive) and ~-1 us a rope pair. Expected 1.5-3.5 /
  3-5 ms: in range (owned send below its estimate).
- Cores (rule 18, no matmul): as the Python programs (page copy / rope 4 cores (0..3, 0); ids / glued ids (0, 0);
  derive sections from (0, 0) (a begin program: region 16 cores + up to ~10 single cores, within 8 x 4); owned send:
  the gather column, 1 + 4 x links cores).
- Rule 20, per-chunk values this touches: page copy s0 / d0 / n / nb / ss / ds; GluedRows' pieces (common args);
  IdsReorder iu / cs / valid; the derive header offset, region mask and srv segment list; the owned send's record
  buffer addresses, row ranges and chip map (common args): all runtime args rewritten on a program-cache hit (0
  growth with new values on fresh buffers in the test); the io addresses likewise. Nothing new on the host. Derive's
  begin program is keyed by its section list: it changes only when a new value-free (kind, params) appears (warm-up;
  the block-select idx is registered with its plain twin so a request crossing indexer.BSEL_MIN_AUTO does not change
  it); a new key capacity after warm-up would (one capacity a chunk, DS41-328 / DS41-381). NC.8's strict cold
  no-rebuild check covers it.
- Not run: `orchestrator measure` (ab_mode none), any model load (owner: op-level only; NC.8 is the ladder).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate NC.7 --spec $BRINGUP_SPEC --check`; build:
  `cmake --build build --target install`.

## FIX.43 (overseer fix, attempt 1): wo_a bank layout off vs on at 1M history in one load

- What: tests/woa/test_woa_offon.py takes WOA_OFFON_POS past CAP (BATCH_POS_VARS = ("WOA_OFFON_POS",): the planner's
  load reaches H + chunk). Past CAP - 8192 - 2048 it runs the "far" layout: slots / max_seq H + 8192; single 8192 =
  request 4 in slot 8 / 9, 4 x 2k = requests 0-3 at [H, H + 2048) (no chunk past H + 8192); single5120 not run. Metric
  names carry the history ("_1m"; "" at the default 139264, so the gate unit's names are unchanged). New metric
  woa_attn_ms_<case><tag>_<side> (phase attention + wo_a's woa signposts) in every mode. No model code changed.
- Why: NC.8 vs WA.4R (separate loads) showed on 121.0 / 122.8 vs off 119.95 ms at 1M 4 x 2k.
- Measured (one load, real 1M histories, median of 3 alternating): single 8192 111.64 -> 111.34 ms, 4 x 2k 127.35 ->
  126.55 ms; attention 29.27 -> 28.87 / 32.22 -> 32.19 ms; off == on and on repeat 0.0. The WA.4 gap was load-to-load
  spread. Table: results/WA.3_offon.md "FIX.43". Run: 1214 s in the resident (history 187 s, re-prefill 72 s).
- Gotcha: the old _pos() asserted H + 8192 + 2048 <= CAP, which made NC.8's WOA_OFFON_POS=1024000 run fail in 8 s.
- Rule 20: test only; no per-chunk value of the model touched.
- Re-run (1M): `WOA_OFFON_POS=1024000 <the WA.3#test_woa_offon unit's env> scripts/run_safe_pytest.sh --run-all
  --no-precompile models/demos/deepseek_v41_flash_d_p/tests/woa/test_woa_offon.py` via `resident submit`; gate:
  `gate FIX.43 --spec $BRINGUP_SPEC --check`.

## FIX.42 (overseer fix, attempt 1): wq_b / wo_b bank-layout probe on the C++ grouped_matmul (G = 1), op level

- Loads: none ("needs no model: an op probe on the resident runner's held mesh, fixed-seed bfp8 tensors of the real
  shapes"; 0 model loads, 1 device open for the C++ rebuild's new process).
- What: tests/woa/test_qbob_bank_probe.py. Today = the stock call the model makes (mm_configs.program_config in the
  same process: wq_b minimal M2 K8 N16 at 256 rows, 1D in0 at 160; wo_b 1D in0). Bank = ttnn.grouped_matmul with
  w_layout = bank.plan(G = 1, ...) on the matmul-capped 11 x 10 grid (bank b holds column tiles [b NT / 8, (b + 1)
  NT / 8), no padding), one_group, layouts band 10 / row 11 / rect 11 / band 8 (<= 88 cores). Step 0 stubs first
  (diag no_w / no_x / no_compute; KILL if the best no-weight floor >= 0.9 x today, WA.2's rule), then a knob sweep
  (block_w x depth x w_inflight), the best's repeat and rel vs fp64.
- C++ change (needed for step 0 to run wq_b at all): wq_b's 1024 column tiles give 12-16 a core, refused "rt 1 x 13
  column tiles exceed DEST". Bank path now cuts a core's columns into DEST-sized sub-blocks (gmm_compute.cpp define
  GMM_N_SUB, set only for shapes refused before: every shape that ran keeps its kernel). Fork test
  tests/unit/test_grouped_matmul_nsub.py (via tests/woa/test_gmm_fork_nsub.py): 5 passed (rt 1 vs sub-blocked rt
  bit-identical; wq_b's real shape vs fp64; repeats 0). Build: `cmake --build build --target install` (incremental).
- Gotcha: the first run's step 0 refused every wo_b layout at 256 rows (depth 4 with the planner's block_w 32 overflows
  L1: "Statically allocated circular buffers ... beyond max L1 size"); step 0 now takes the first fitting (block_w,
  knobs) from a short list.
- Measured (slowest chip, 20 calls, us):

| proj, rows | today | best no_w floor (x today) | bank best (cfg) | x today |
|---|---|---|---|---|
| wq_b 256 | 238.80 | 183.39 rect11 (0.768) | 202.92 rect11 bw4 d4 wi1 | 0.850 |
| wq_b 160 | 195.63 | 115.50 row11 (0.590) | 151.40 row11 bw4 d3 wi1 | 0.774 |
| wo_b 256 | 157.67 | 129.64 band10 (0.822) | 205.99 band8 bw8 d3 wi1 | 1.306 |
| wo_b 160 | 139.15 | 81.53 band10 (0.586) | 161.23 band8 bw8 d3 wi2 | 1.159 |

  rel vs fp64 equal to the stock call's (1.680e-3 / 1.677e-3), repeat 0.0 everywhere. Not killed by the stub rule
  (all four read-bound). wq_b: -35.9 us a call at 256 rows (x 20 calls = ~0.72 ms a 8192 chunk; WA.5 estimated 1.28),
  -44.2 us at 160 (~0.88 ms a 5120 chunk; WA.5: 0.64). wo_b: slower: with G = 1 each of the 8 clusters reads the whole
  2.2 MB x (full ~ no_compute: reader-bound on x + w; no_x 121.8 us at 256 rows); WA.5's caveat holds; it needs one
  grid-wide x multicast (new reader work, not built). DS41-405.
- Note: today's wq_b at 160 rows measured 195.6 us here vs P.81's 182.0 (ATTN_ROOFLINE config at the time); the same
  program_config the model takes in this process.
- Not done (op level only, owner): no model wiring, no Setting. The next step for wq_b would be a WQB_BANK switch in
  tt/attention.py (row 11 / rect 11, knobs by rows) and an off == on check; numbers are not bit-identical to the stock
  call (other K order, DS41-390), so judged by the reference gate.
- Known issues used: DS41-391 / DS41-396 (stubs first; placements probed, not the layout alone), DS41-393 (sender at
  the rectangle's first core), DS41-394 (one_group), DS41-382 (layouts on the 11 x 10 grid), DS41-390 (judged by rel vs
  fp64 and repeats, not bytes vs the stock call).
- Per-chunk values (rule 20): none touched in the model. In the op, x / w / y addresses are the program cache's
  override (same as before); GMM_N_SUB is a compile-time define of a program built once a shape.
- Re-run: probe `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd
  "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/woa/test_qbob_bank_probe.py"`
  (~2 min); fork test: the same with tests/woa/test_gmm_fork_nsub.py; gate `gate FIX.42 --spec $BRINGUP_SPEC --check`.

## QB.1 perf (attempt 1): wq_b on the per-bank C++ grouped_matmul (G = 1) in the model (DS41_WQB_BANK off | on)

- Expected saving per chunk (written before any code; perf_guide read: wq_b at 256 / 160 rows a chip is weight-read
  bound, DS41-191 / DS41-306; the bank layout removes read time, DS41-396 / DS41-405): device, from FIX.42's op probe,
  wq_b 238.8 -> 202.9 us at 256 rows = -35.9 us a call x 21 calls (layers 0-20, DECODER_SKIP=decode) = ~-0.75 ms a
  8192 chunk (single and packed 4 x 2k: 256 rows a chip either way); 160 rows (a 5120 load) -44.2 us a call, ~-0.9 ms
  a chunk. Host: ~0 (the C++ op on the program cache, DS41-398: ~21-29 us a call vs minimal_matmul's stock launch of
  the same order); within the wall noise.
- Loads: "needs the executed layers 0-20 once because off vs on and the on repeat must be measured on real chunks
  (DS41-390: random inputs hide K-order differences)"; the gate's other units share that load (resident runner).
- What: tt/settings WQB_BANK (call-time, off | on, default off until the owner accepts) and WQB_BANK_COPIES (selected |
  both, load-time, as WOA_BANK_COPIES); mm_configs.WQB_BANK_KNOBS by rows a chip (256: rect 11 bw4 d4 wi1 xa1; 160:
  row 11 bw4 d3 wi1 xa1, FIX.42's sweep bests), the layout picked at load from tables.geo.q_rows; tt/attention:
  wq_b copies (_wqb_host / _wqb_attach / wqb_ensure / wqb_drop / wqb_layout, one shape spec wq_b_shape for
  host_alloc), every wq_b call through `_wqb_mm` (on: ttnn.bringup.grouped_matmul with w_layout, one_group,
  max_grid(); off: today's mm.linear; a layout the load lacks raises, as does a row count other than the load's);
  tt/model sets wqb_src (checkpoint re-read); hooks: WQB_BANK in batch_call_settings, batch_call_apply refreshes it
  and adds a held model's missing copy. No op / fork change (FIX.42's GMM_N_SUB build was already installed).
- Test: tests/woa/test_wqb_offon.py (BATCH_SHARED, BATCH_LAYERS executed, layers 0-20, one load; single 8192 and
  packed 4 x 2k at H = 139264; gated wqb_repeat_max_abs_diff_<case> == 0; off vs on rel L2 a layer diagnostic;
  device / attention / wq_b ms and host us a call off vs on).
- Measured (two runs, the gate's and the A/B's): on repeats 0.0; off vs on BIT-IDENTICAL on all 20 layer outputs
  of both cases (DS41-406: the expected K-order difference did not show). wq_b 5.01 -> 4.13 ms a single 8192 chunk,
  5.00 -> 4.38 a 4 x 2k chunk; chunk device -0.89 / -0.97 ms single, -0.83 / -0.77 packed; attention -0.82..-0.89
  single; host a wq_b call 69-70 -> 42 us single, 76-78 -> 46-47 packed. Expected vs measured: device -0.75 ms a 8192
  chunk expected -> -0.87 ms wq_b, -0.9 ms chunk; host 0 expected -> about -0.6 ms a chunk (C++ op on its program
  cache vs minimal_matmul's launch).
- Gate QB.1 --check PASS (all 6 units): reference L39 0.868 / 0.662 (limits 1.49 / 1.53), final hidden 0.140 / 0.135,
  top5 1.0; strict cold no-rebuild 0 builds on every path; determinism 0.0. `orchestrator measure --task QB.1 --part
  test` and `measure --task QB.1`: the on side, rc 0 (the final measure reused the --part runs). No profile run
  (not tuning). Report: results/QB.1_ladder.md (rendered by generated/ds41_woa/qb1_ladder_report.py from
  results/QB.1.json + generated/ds41_woa/wqb_offon.json; kept out of tests/ so the code key stays).
- Gotcha: pre-commit's "Forbid models from importing the tests package" fails on files this step did not touch
  (tests/test_expert_x_pieces.py, moe_block_main); every hook on the changed files passes.
- Per-chunk values (rule 20): none touched. WQB_BANK is a per-call host branch; x / w / y addresses are the C++ op's
  program-cache overrides; layout, knobs and core set are load / compile time (the cold strict no-rebuild: 0 builds).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate QB.1 --spec $BRINGUP_SPEC --check`; the test
  alone: `gate QB.1 --check --unit QB.1#test_wqb_offon` (~7 min on the resident runner, model load included).

## NC.9 (perf, attempt 1): the remaining tiny-op fusions (NATIVE_FUSIONS on | off)

- Shipped-path check (defaults + the packed gate switches; DS41-401):
  - (1) IdsReorder -> embedding: RUNS. ENGRAM_DEVICE=off (default) and POS_DYNAMIC=on: adapter.py:312 calls
    model.reorder_ids on every single-request chunk that starts at layer 0.
  - (2) history_gather.tails_finish's page_copy + slice_write: DROPPED, not on the shipped path. Its only caller is
    gather_hide.Hide.tails (gather_hide.py:593), which returns before it when the source has an owned group
    (gather_hide.py:562-569, PB.HG). Every packed chunk is chip-aligned (PACKED_CHIPS=on) and HISTORY_FORMAT=bfp4 +
    PACKED_HIST_OWNED=on make GluedCall.owned true (packed_glued.py:1056), so owned_begin registers every gathered
    source (history_gather.py:713). NC.8's logs show the owned path ("PB.HG owned histories: one buffer a source",
    logs/NC.8.shared/NC.8_test_no_rebuild.log:214).
  - (3) compressor._write_from's replay rotation: RUNS under DECODER_SKIP=decode (the packed gates' value) on a chunk
    whose global_write_start falls inside it (dyn("replay"): POS_DYNAMIC=on). Twice a replay chunk and layer (ckv and
    index keys).
  - (4) attention._ring_carry_pages' zeros + rows: RUNS (dyn("pages")), but only for a carry at 0 < start < 128 (n < 128:
    a slot continued after a first chunk shorter than the window). Rare; fused anyway (the same new kind as (3)).
- Expected saving a chunk (perf_guide: host-bound launches, the same bytes; written after the design, before any device
  run): (1) one launch fewer (the IdsReorder kernel) and one [1, W] ids tensor fewer: ~25-40 us host, ~5-10 us device,
  single 8192 only; (3) ~15-25 us host + ~10-20 us device a pair x 2 a replay layer; (4) the same a rare carry. A
  steady single 8192 chunk: ~0.03 ms; a replay chunk ~0.5-1 ms (21 / 40 compressed layers x 2 pairs). Small, as asked.
- What: (1) ttnn.bringup.embedding option server_start / server_valid / clamp_max (fork CHANGELOG NC.9): the fused
  reader reads natural unit d of its mesh row where the IdsReorder kernel reads it (head / tail / middle cases verbatim)
  and clamps (positions >= valid, ids > vocab - 1); one program a mesh row (EmbeddingsServerOrderProgramFactory, a
  Metal 2.0 mesh-workload spec factory), start / valid as common runtime args rewritten on every hit (DS41-407).
  Model: reorder_ids returns a page_copy.ServerIds under NATIVE_FUSIONS=on; model.embed calls IdsReorder.embed (the
  SP all-gather into the kept buffer, then the embedding). (3) and (4): page_copy.page_copy_many -> ttnn.chunk_program
  kind PAGE_MULTI (kernel page_multi.cpp: page_copy.cpp's loop a segment, the segments' pages split over the same 4
  cores; one accessor config for the sources, one for the destinations, checked by the op; a different geometry falls
  back to separate calls).
- Switch: NATIVE_FUSIONS (tt/settings.py, default on, read per call): off = NC.7's sequence.
- Gate test tests/native/test_native_fusions.py (BATCH_SHARED, BATCH_LAYERS none; held mesh, 0 model loads, ~15 s):
  emb8192 / emb5120 (two (start, valid) sets, ids past the vocabulary), rot ckv 8192 / idx 8192 / ckv 5120 / ckv ratio
  128, carry (n 96 / 32). Mismatch / repeat / cache growth 0 in every case. Gate unit PASS.
- Measured (results/NC.9_layer.md; host a warm call today -> fused; device today -> fused): emb 163-165 -> 133-134 us
  (the all-gather included), device 42-48 -> 34-36 us; rotation 67-73 -> 51-54 us, device 3.9-72 -> 2.5-50 us (by
  size); carry 71.6 -> 56.7 us, device 6.0 -> 4.1 us. In the expected range.
- Cores (rule 18, no matmul): embedding unchanged (max_grid, the stock split); PAGE_MULTI 4 cores (0..3, 0) as page copy.
- Rule 20, per-chunk values this touches: the embedding's server_start / server_valid (-> iu, cs, valid) are common
  runtime args rewritten on every program-cache hit, never in the key (attribute_names); the mesh row is a per-program
  constant. PAGE_MULTI's s0 / d0 / n per segment and the io addresses are runtime-arg slots (chunk_program's patch
  list). Nothing new on the host; 0 growth on new values on fresh buffers (test).
- Gotcha: the embedding wrapper reshapes the output to [batch, W, D]; under server order batch is 1 (not SP).
- Not run: orchestrator measure (ab_mode none), any model load (owner: op-level only), the embedding fork's
  regression (NATIVE_PORT_RULES: none on the 8x4; the fork carries no source tests yet).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate NC.9 --spec $BRINGUP_SPEC --check`; build:
  `cmake build && cmake --build build --target install` (re-configure: a new kernel file joins chunk_program's glob).

## HP.1 perf (attempt 1): host idle map after the C++ ports (measurement + tooling only)
- Expected saving per chunk: 0 ms device, 0 ms host (no model code change; the test measures where the exposed host
  time of a steady 8192 chunk sits, single and packed 4x2k, at 139264 and 1024000).
- Load check (owner rule, iteration time): needs the executed layers 0-20 at the slots' capacity (1048576) because the
  map is of the whole steady chunk at 1024000; both gate units share that one load (the previous attempt's second unit
  asked for 1024000 + 8192 > the 1029120 the first had loaded: F283 refused it).
- Why attempt 1 failed: the two IDLE_POS units share one process; the plan's hint loaded seq 1029120 (1024000 + the
  spec's 5120 chunk) and the second unit asked 1032192 (F283). The test now loads at the slots' capacity
  ceil(deploy / 8192) x 8192 = 1048576 for every IDLE_POS (DS41-408), as the packed ladder.
- What: tests/perf/test_host_idle_map.py rewritten around a `Tracker`. It wraps every call of the chunk (instance,
  class and module attributes, restored after): begin_chunk / begin_packed, note_tokens, PackedChunk build / bind /
  prefetch, the engram submit / take / wait, glued_dev_ids, ids_from_input, embed, layer, end_packed. Each call leaves
  host marks with device-operation ids. Two cases at IDLE_POS: single8192 (slot 0, run_chunk under PACKED=off) and
  4x2k (ladder_common.CASES, GluedChunk, slots 0-3, rotating). Per case: warm-up, 7 clean runs (misses refused), 7
  alternating engram-before pairs, a census (main-thread op calls only; the worker's uploads apart), and 3 rt runs
  (smallest span kept). The replay charges device idle by time overlap to the host segment the host was in. Where the
  host was ahead in both runs, the rt gaps are device-side, scaled to the clean wall (_fit, DS41-409; DS41-309 is why
  the replay exists at all). Records host_wall_ms / host_device_ms / host_exposed_ms, host_idle_ms_<seg>,
  host_idle_max_ms_<seg>, host_python_ms_<seg>, host_device_gap_ms and host_map_<case>_p<pos>.
- Single8192 runs through a serving slot (runtime.state), so its wall (99 / 124 ms) is near NC.10's single serving
  wall (100.6 / 125.2), not its harness wall (94.1 / 117.6, model.new_state). 4x2k matches NC.10's ladder (105 / 131).
- Result: results/HP.1_host.md. Exposed 13-15 ms in all four cases. At 1M packed it is mostly device-side gaps
  (10.3 ms, at L2 / L3 / L8 where the engram uploads land). At 139264, engram L1 at the chunk start costs 3.3-4.4 ms,
  and the packed prologue before the first launch 2.6-3.7 ms. Launch-bound layers add ~0.
- Per-chunk values this change touches: none in the model. The test builds each chunk's descriptor and engine input
  on the host before the clock, as the ladder harness does (the packed ids reach the device as the engine's uint32
  input; the single case passes host ids, as the single ladder harness).
- Commit hooks: one hook fails ("models must not import tests"), on two files this step did not touch
  (tests/test_expert_x_pieces.py, moe_block_main). The formatter is clean.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate HP.1 --spec $BRINGUP_SPEC --check` (~10 min:
  both histories in one process, one load at 1048576). One history: the gate's env + IDLE_POS=<h>, optionally
  IDLE_CASES / IDLE_RUNS / IDLE_RT_RUNS.

## FIX.44 (overseer, OWNER 2026-11-28): host audit of a packed chunk and of the engram lookup (HP.2)

- **What.** A reading and measurement step: no model change.
  - The audit is appended to `results/HP.1_host.md` as "HP.2 (FIX.44)". The brief does not allow writing
    `results/HP.2_host_audit.md`.
  - New CPU-only bench `tests/perf/bench_engram_scaling.py`: no device and no ttnn, run with python_env directly.
- **Load check.** No model load. The bench uses the real hasher and prompt ids, and a sparse anonymous table of the
  real size, with only the rows the chunks read written: ~0.5-2 GB, not the 95 GB resident table. That is enough
  because the question is how the job scales (threads, segments, hot vs cold). The absolute in-model ms come from
  HP.1's side records.
- **Findings, short** (the full answer with numbers is in `results/HP.1_host.md`, HP.2 section).
  - **(1) Prologue.** About 2.6 / 3.7 ms before the first launch, all exposed: ids readback 0.7-0.95, 4 x
    note_tokens + begin_chunk 0.4-0.7, PackedChunk build 0.5-0.9, engram submit 0.8-0.9. The ids readback is a
    blocking read on CQ 0, so in serving it also waits for the previous chunk's tail; nothing overlaps across chunks
    today. From L1 on, the host runs ahead.
  - **(2) Engram.**
    - One Python worker, plus a C++ pool of 24 of the 64 logical CPUs.
    - Its time does not grow with history; it grows about +0.6 ms a segment (one fill_job call per segment,
      DS41-410).
    - A glued job takes the GIL back about 6 times, ~1.5 ms in the model.
    - The single path uploads 53.5 MB in one blocking pinned write (L14's upload is 14-15 ms).
  - **(3) Honesty.** No precompute, no next-chunk assumption, and no traffic-keyed caches in the code.
    - The ids readback is the one host round trip a chunk.
    - A slot whose prefix this process did not write gets wrong engram tails silently (DS41-294).
    - HP.1's walls are a best case: the same ids each run (hot rows, DS41-411), a sync before each chunk, the same
      position.
- **Levers** (estimated):
  - one C++ call per glued job: -1.5 to -2.5 ms at 4x2k 139k;
  - the ids without a blocking CQ-0 read (contract or a second CQ): 2-4;
  - uploads off CQ 0: 3-5 at 1M;
  - single-path upload_pieces: 0.1-0.5, up to 3.9;
  - 32 threads: 0.3-0.8.
- **Per-chunk values this change touches:** none (no model code changed).
- **Re-run:** `PYTHONPATH=$PWD python_env/bin/python models/demos/deepseek_v41_flash_d_p/tests/perf/bench_engram_scaling.py`
  (~25 s; `BENCH_FRESH_ONLY=1` for the cold / hot rows only).

## EH.1 perf (attempt 1): engram host path levers 1 / 4 / 5 of HP.2 + the CQ-0 probe
- Expected saving per chunk (written before measuring; HP.2 section 4): device 0 ms (no device op changes except one
  ttnn.concat a layer on the single path). Host: (1) ENGRAM_GLUED_ONECALL L1 job -2.5 to -4 ms, exposed -1.5 to -2.5
  ms at 4x2k 139k, ~0-0.5 at 1M; (2) ENGRAM_SINGLE_PIECES idle -0.1 to -0.5 ms (single8192); (3) HOST_HIDE_THREADS
  32: -0.3 to -0.8 ms on L1 at 139k.
- Load check (owner rule, iteration time): the byte-identity of both levers is checked host-only (no model, no device:
  tests/perf/test_engram_onecall.py, every box's mesh shape) and the job time on the CPU bench; only the in-model
  A/B needs the full executed stack (layers 0-20) at the slots' capacity 1048576, because the levers act on the
  exposure of a whole steady chunk at 139264 and 1024000 (HP.1's map): one load, both positions in one submit.
- What:
  - (1) `ENGRAM_GLUED_ONECALL` (default on). `csrc/engram_host.cpp:engram_glued_job` and
    `engram_host_cpp.glued_job`/`tile_ptrs` take a segment table (ids ptr, n, valid, tail ptr, want-tail ptr, row
    offset). One hash `parallel_for` runs over the 256-row blocks of every segment into one [chunk, slots] row-id
    buffer; rows no segment hashes are -1, i.e. zero bytes. One gather `parallel_for` runs over all chunk/32 tile
    rows, whose addresses are a uint64 array made once a staging. The GIL is released once. `fill_tp_glued` is now
    `stage_tp_glued` plus the upload.
  - (2) `ENGRAM_SINGLE_PIECES` (default on). `_begin_engram_async` allocates `upload_pieces(s, single=True)` pieces.
    `fill_tp` with a list stages through the new `stage_tp(pieces=p)` and does one non-blocking upload per piece.
    `take_engram_rows` concatenates them as for glued.
  - `_staging_tp` now keeps one staging per (q, pieces).
  - (3) `HOST_HIDE_THREADS` swept 24 / 32 / 48 in the model; 24 kept (DS41-413).
  - Probe: `IDLE_PROBE_CQ0`. Lever A/B: `IDLE_LEVERS` in `tests/perf/test_host_idle_map.py`.
- Result: `results/EH.1_engram.md`.
  - Lever 1, 4x2k: -3.0 ms wall at 139k, -1.9 ms at 1M.
  - Lever 4, single: -2.2 ms at 139k, -0.75 ms at 1M. L14's upload 13.7-15.8 -> 1.8-1.9 ms (DS41-332's blocking
    path avoided).
  - Both are byte-identical (`test_engram_onecall`: 56 cases, every box's mesh shape).
  - Probe: L8's gap is the L14 upload on CQ 0, L2 / L3's are not (DS41-412).
- Gotchas:
  - The one GIL re-take left still waits up to one switch interval (5 ms) when the main thread is busy in Python (bench
    spin rows ~5 ms for every variant).
  - A lever A/B that changes the upload pieces must not rebuild the staging every alternation; hence the per-(q, pieces)
    staging.
- Per-chunk values this change touches, and how each reaches the device:
  - The segment table: ids, tails, valid counts, row offsets.
  - Host-side only. It is built from what `_begin_engram_glued` already had: the engine's ids read back once and the
    slot tails.
  - It feeds the owner-approved engram host lookup. Nothing new goes to the device: the same staged bytes go up
    through the same per-layer device buffers, as 2 non-blocking writes instead of 1 on the single path.
  - No op attribute depends on the chunk. The concat's shapes are fixed by the chunk size, so no program is built
    after warm-up (the map's clean runs refuse misses).
- Commit hooks:
  - black reformatted engram.py and test_engram_onecall.py.
  - "models must not import tests" fails on two files this step did not touch (as HP.1).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate EH.1 --spec $BRINGUP_SPEC --check`.
  The A/B / probe: the gate env + `IDLE_LEVERS=ENGRAM_GLUED_ONECALL,ENGRAM_SINGLE_PIECES IDLE_SWEEP=3:24,3:32,3:48
  IDLE_PROBE_CQ0=1` at `IDLE_POS` 139264 and 1024000 (one resident submit, ~7 min after the load).

## WB.1 perf (attempt 1): wo_b bank path with a grid-wide x multicast (C++ grouped_matmul, G = 1), op level

- Expected saving (written before any code; perf_guide read: wo_b at 256 / 160 rows a chip is weight-read bound,
  DS41-191 / DS41-306; FIX.42's G = 1 bank call lost because each of the 8 clusters read the whole 2.2 MB x, DS41-405):
  floor = FIX.42's no_x stub, 121.8 us at 256 rows (weights bank-local + compute, x free). With x read once (2.2 MB,
  ~5 us of DRAM) and multicast grid-wide behind the compute, expect ~125-130 us at 256 rows vs today's 157.67 (-28 to
  -33 us a call, x 20 calls = -0.55 to -0.65 ms device a 8192 chunk); at 160 rows ~95-105 us vs 139.15 (-0.7 ms a
  5120 chunk). Host: 0 (one prepared C++ program a call either way; the mcast path adds a few common args). Risk: the
  'one' sender is bound by one core's DRAM read rate (2.2 MB per call: ~40-70 us, hidden only with read-ahead);
  'all' senders inside the bounding box wrap round the chip on NoC 0 (DS41-393).
- Loads: none ("needs no model: an op probe on the held mesh, fixed-seed bfp8 tensors of wo_b's real shapes").

## P1.1 fix (attempt 2): kernel API port after the rebase onto d8954a394ca

- Loads: none for the sweep. It needed no model: each mesh-only op test builds its own op's programs on the held mesh.
- The gate log showed one compile error: compute_indexer_score.cpp:394 `reduce_block_max_row_init<block_tiles>(out_cb)`.
  Main's #62521 (5d5bdbbfac1) made the init take `(icb, icb_scaler, ocb)`. On Blackhole the math init ignores the
  two new CBs, so behaviour is unchanged.
- Fixes (DS41-414), each ported the way main ported the stock sdpa:
  - indexer_score: `reduce_block_max_row_init<block_tiles>(acc_cb, scaler_cb, out_cb)`.
  - sdpa `compute_common.hpp:225`: `reduce_block_max_row_init<cols>(in0_cb, scale_cb, out_cb)`.
  - Both CHANGELOGs have an "API port after rebase onto d8954a394ca" entry.
- Sweep (OV-86):
  - Static: diffed main's compute / dataflow / kernel_lib / llk_api headers and grepped every changed or removed
    function in the forks, native ops and model kernels. The other changed signatures only gained defaulted
    arguments. Every quoted `#include` in the 285 kernel files resolves.
  - Runtime: 29 mesh-only op tests in one resident request (0 model loads; 1 fresh process because the kernel sources
    changed), then perf/test_block_select_probe. 29 of 30 passed. The native ops' tests showed mismatch 0.
  - test_packed/test_gather_hide_ops fails with a TypeError (`Split.region` takes lists). It is a stale test, not the
    rebase.
- ADDR_MOD_6 invariant (#63390): only the topk_large_indices fork writes the slot. It keeps its own topk_xl header
  copies, and its kernel runs no stock op that reads the slot.
- Not built at op level, so the gate's model units compile them first:
  - indexer_score itself: fork tests cannot go through the resident runner (`core/batch.shareable` accepts `models/`
    only). The new `tests/unit/test_held_mesh.py` runs it under the safe runner.
  - slice_write, and ckv_bfp4 (non-rows).
- Second break, found by the first gate check (packed group): sparse_sdpa_compute with SPARSE_SDPA_ROW_BFP4.
  - Error: `'__builtin_rvtt_ttreplay' immediate operand 3 is not known at compile time` (main's
    llk_math_matmul_custom_no_mop.h:614).
  - Cause: #67131 made the no-mop matmul's replay length an immediate derived from the operand CBs, and the fork
    picks `cb_k = bfp4_chunk ? cb_k4 : cb_k8` at run time.
  - Fix: `sdpa_matmul_block_no_mop<full_tiles>` / `blocked_matmul_and_pack<..., full_tiles>` (compute_streaming.hpp,
    default off), set only on the cb_k matmuls under ROW_BFP4 (`k_full_tiles`). The math takes the LLK's full-tile
    default geometry, the same replay as for 32x32 CBs.
  - Checked at op level: perf/test_attention_roofline_probe.py on the held mesh (0 model loads) builds it and repeats
    bit-exact (`sdpa repeat max |diff| 0.0`).
- Determinism regression (DS41-415): the first gate check's determinism group (default path, 40 layers, 4 x 8192)
  failed.
  - Measured: max |diff| 1.43, chunks 0-2 differ on 774-6094 of 8192 rows, chunk 3 always 0, every layer's served
    state bit-identical.
  - Pre-rebase gates were 0.0 (WA.2-WA.4R5, QB.1).
  - Not caused by the kernel ports: the BH reduce init ignores the new CBs, and the sdpa full-tile change came after
    that run.
  - Not localized. That needs a model-level per-layer / per-op comparison, which this step's paths do not allow.
- Gate check on the final code (second run, 944 s):
  - Passed, on the packed config: no_rebuild, packed walls (4x2k, 4x1792s), skip positions. For example
    ladder_lanes4x1792s_device_ms 90.0 at p51200 and 122.3 at p1024000.
  - FAIL: determinism_max_abs_diff 1.954 (DS41-415, second sample).
  - MISSING: err_layer / err_final_hidden / top5. test_chunk8192_reference shares the determinism process and did
    not run after it failed.
  - Note: the gate uses DS41_PACKED / glued / decoder-skip env only for the perf units. The determinism unit runs the
    default (unpacked) path.
- Per-chunk values: none touched (kernel API calls only).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.1 --spec $BRINGUP_SPEC --check`.

## P1.1 fix (attempt 3): determinism after the rebase (DS41-415 -> DS41-416)

- Cause: the topk_large_indices fork's unfused bodies leave SFPU index tracking on (SFPU_CONTROL bit 2). These are
  Classic and the K' 512 segmented body, used for k 512 over long rows.
  - The re-index layers (24 / 28 / 32 / 36) run that top-k last on its cores before the layer's moe_head.
  - The head's first call then routed 1-3 rows to other experts, run to run.
  - Not a readback race (OV-89): a sync after the read changed nothing.
- Fix (ttnn/ttnn/bringup/topk_large_indices):
  - compute.cpp: `kernel_main` = the body, then `PACK((ckernel::sfpu::_init_sfpu_config_reg()))`.
  - Program factory: main's #63526 binding (`CreateProgram(*device)`, `mesh_buffer()`).
  - Entry in the fork's CHANGELOG. The K' 512 segmented body (DS41-151 speed) is kept.
- Evidence and method: known_issues_detail.md "A top-k with SFPU index tracking on ...".
  - The probes were temporary tests on the resident model: op wrappers, per-layer / per-op digests, head repeats, and
    op orderings after the top-k. They were deleted.
  - Result before the fix: 4 / 4 sequences differ. After: 4 chunks x 3 runs x 2 prompts bit-identical, states too.
- Loads: the model stayed resident for the probes. 5 reloads came from the restart after each kernel / C++ change
  (an LLK merge, the binding, a body revert, the fix). Op-level stress tests ran on the held mesh.
- Tried and reverted: a 3-way sync of the fork's LLK copies to main (clean, no effect) and the stock K' 512 body
  selection (fixed chunks 0-2, not the Classic body of chunk 3).
- Not used: INDEX_TOPK_OP=stock is also deterministic for short rows. It is outside this step's paths, and its
  Classic body has the same unfused init.
- Per-chunk values: none touched (one SFPCONFIG at the end of a kernel; host binding only).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.1 --spec $BRINGUP_SPEC --check`.

## P1.2 (perf, attempt 1): single requests run model_bringup's computation; packed-only choices decided per chunk

- Expected saving (written before the device runs): none. This is a correctness / separation step, not a speedup.
  - Packed chunks: unchanged, 0 ms.
  - Single 8192 chunk, device: about +1 to +3 ms a chunk (slower). It loses GALAXY256 / GMM256 (PB.MM256: about
    -1.5 ms) and MHC_POST_V2 (about -0.2 ms), and gains back about 0.1 ms a layer from the source head order (no
    se all_to_all).
  - Block select: the 8192 single rungs between 163,840 and 262,144 keys run the plain top-k (+2 ms at 786432).
  - Host: about 0.
- One predicate: `tt/page_copy.packed_now()`. It is True between `begin_packed` and `end_packed` (`KIND` set by
  PackedChunk, reset in unbind), for any segment count. Every packed-only choice reads it per call:
  - MOE_HEAD_ORDER=packed (new default): free on packed chunks, source on single.
    - `_BLOCKS` is keyed by the order. Each block gets its own prepared head (`_head_ws` by block).
    - runtime.compile warms the single chunks (source) and the glued kinds (free).
  - MM_TUNED256=packed (new default): GALAXY256 / GMM256 on packed chunks only.
    - MM_TUNED160=on (model_bringup MB.9: GALAXY160 / GMM160, copied verbatim) on every chunk, as model_bringup.
    - Lookup order: GALAXY256 (when tuned256), then GALAXY160, then GALAXY. No GALAXY160 key is a GALAXY256 key.
    - `_site_config`'s memo key carries packed_now.
  - MHC_POST_V2_SINGLE=False (new): v2 on packed chunks only. Single chunks run the P.83 fast program, as
    model_bringup.
  - INDEXER_BLOCK_SELECT_MIN auto = 262144 (model_bringup MB.8), the same for BMAX_COMPUTE on and off.
    INDEXER_BLOCK_SELECT_MIN_PACKED is unchanged.
- Kept on single requests and proven bit-identical inside the model by the cross-branch gate:
  - RoPE / compressed RoPE rows (GluedRows vs model_bringup's pages_of_pair);
  - window carry (page copies vs slices);
  - COMMON_VALUE_SLOTS.
  - All are data movement or argument passing. Keeping them keeps rule 20: no program a position.
- wqb_bank_ok (model_bringup 3b9ca2e3f27) is ported: wqb_bank_knobs returns None for a row count that was not swept,
  and the interleaved call then runs. attention.py has no wqb diff against model_bringup left.
- Tests copied from model_bringup unchanged: test_cross_branch.py, cross_branch_common.py, test_mm160_offon.py,
  test_mm160_ladder_hits.py, native/test_native_mb_qb.py. ladder_common is not needed: test_mm160_offon uses
  test_skip_positions' `_device_split` / `_runtime`, which exist here.
- Fast tier: its alone side already goes through runtime.prefill_packed (isolation_common), so packed_now is True
  and it runs free order. The test is not changed.
- Result (8192): cross_branch 0 of 91 entries differ vs mb_p1_8192 (every layer, final hidden, every served record).
- Previous behaviour, for the A/B: DS41_MOE_HEAD_ORDER=free, DS41_MM_TUNED256=on, DS41_MHC_POST_V2_SINGLE=1 and
  DS41_INDEXER_BLOCK_SELECT_MIN=163840.
- Per-chunk values touched: none new. packed_now is host state from begin_packed / end_packed and only picks between
  programs built at warm-up.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.2 --spec $BRINGUP_SPEC --check`.
- Gate, P1.2 attempt 1: a whole-gate `--check` refuses to start (core/batch.one_load_errors).
  - Cause: determinism and cross_branch load the full model with ENGRAM_TABLE=mmap (the pytest default).
    test_packed_fast_tier is also a full-class unit but sets ENGRAM_TABLE=resident.
  - The units passed in `--unit` groups: [determinism, cross_branch], [packed_fast_tier], [skip_positions,
    packed_walls, no_rebuild].
- packed_fast_tier in a fresh process: correctness passed, but the wall was 466 s against the 330 s bound.
  - The timed wall included the model load (231 s) and the cold compile (142 s).
  - The re-run on the held model passed: wall 102.7 s, compile 4.9 s.
  - Segments vs alone: outputs, served, acks and bystanders all 0. 0 builds after warm-up.
  - Both MoE blocks lived in one load: source order from the single warm-up chunks, free from the glued kinds.
- Ladder vs P1.1 (phase1_compare):
  - Single 8192: +0.1 to +2.5 ms device. q_a +0.57 and attention +0.7 to 1.0 come from GALAXY256 being off for
    single requests; the residual sections moved with the head order and v2.
  - Packed: -0.3 to +1.2 ms, noise; that path has no code change.
- DS41_MHC_POST_V2_SINGLE=1 was also checked: cross_branch is again 0 of 91 vs mb_p1_8192, so v2 is bit-identical in
  the model. The default stays False (the brief prefers model_bringup's programs). True is an owner option.

## FIX.45 (overseer fix after P1.2): GALAXY256 and mhc_post v2 back on single requests
- What changed (tt/settings.py defaults only; the P1.2 path stays selectable):
  - MM_TUNED256: packed -> on. Every 256-rows-a-chip chunk, single or packed, takes GALAXY256 / GMM256 (configs keyed
    by chunk size, as the owner plan says). A 5120 chunk makes no 256-row key.
  - MHC_POST_V2_SINGLE: False -> True. v2 runs on single requests too.
  - tt/mm_configs.tuned256 docstring updated.
- Evidence that v2 is bit-identical inside the model (test_cross_branch, 40 layers, prefix 40960, DECODER_SKIP=off):
  - 8192, gate unit P1.2#test_cross_branch (DS41_MM_TUNED256=off): 0 of 91 differ vs mb_p1_8192.
  - 5120, label bt_fix45_5120: 0 of 91 differ vs mb_p1_5120.
  - Command for 5120: `BRINGUP_CHUNK=5120 CROSS_LABEL=bt_fix45_5120 CROSS_REF_LABEL=mb_p1_5120 ... test_cross_branch.py`,
    through the resident runner.
- Other packed-only programs: none left to turn on.
  - GluedRows RoPE rows, the window carry and COMMON_VALUE_SLOTS were already on for single requests since P1.2, and
    the records above prove them.
  - MOE_HEAD_ORDER=free stays packed-only: it changes the bits (DS41-417).
- Single 8192 ladder, device ms, slowest chip (P1.2 -> FIX.45; phase1_compare, results/P1.2_report.md):
  - 51200: 82.7 -> 81.5; 131072: 84.9 -> 83.8; 139264: 84.9 -> 82.9; 262144: 89.3 -> 88.2.
  - 524288: 95.1 -> 93.7; 786432: 104.1 -> 102.9; 1024000: 108.4 -> 106.0.
  - Sections: q_a 2.39 -> 1.82 ms (P1.1's value); attention -0.5 to -1.8 ms.
  - ffn_residual stays about +1.0 to +1.6 ms above P1.1 (5.3-5.9 vs 3.9-4.3). v2 is on, so this is the source
    head order (MOE_HEAD_ORDER, packed-only by P1.2 because it changes the bits), not v2.
- Per-chunk values touched: none. Both switches pick between programs built at warm-up; packed_now is host state set
  by begin_packed / end_packed.
- Results-path note: the brief asked for results/FIX_P12_ladder.md, which is not on this step's allowed paths. The
  table is in results/P1.2_report.md (FIX.45 section).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate FIX.45 --spec $BRINGUP_SPEC --check`.

## P1.3 (fix.1): main's MoE race fixes in the moe_block_ttnn fork
- The first P1.3 passed with no change (the gate reused P1.2-code runs); this attempt does the work.
- Applied to ttnn/ttnn/bringup/moe_block_ttnn only: #67047 (main 7e66f54c54a) router_compute.cpp packer drain after
  cb_push_back(cb_best); main's `noc_cmd_buf_ready(write_cmd_buf)` waits in down_core_writer.cpp (h forward) and
  y_row_major.hpp retire(). Located by diffing origin/main's flat kernels against the fork (no separate main commit:
  they came with MoE block 3/6 / 5/6). moe_block_main_ttnn (MOE_BLOCK_SRC=main fallback) left alone: brief scope.
- Kernel-only; `cmake --build build --target install` re-copies the kernels to build_Release/libexec (the runtime reads them there).
- Op check (no model load needed: the head test is mesh-only): tests/test_moe_head_scatter_columns.py through the resident
  runner, 2048 / 8192: determinism 0, PCC 0.999575 / 0.999560 / 0.999556 (= the PB.7 record).
- Per-chunk values touched: none (no host or program change).
- Gate P1.3 --check PASS: determinism 0, cross-branch 91/91 identical to P1.2, ladder within noise (results/P1.3_report.md).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.3 --spec $BRINGUP_SPEC --check`.

## P1.4 (perf.1): the core cap the way main does it (matmuls 11 x 10, data movement on the full 12 x 10 grid)
- Expected saving a chunk (written before measuring): device -0.2 to -0.8 ms (data-movement ops on 120 instead of
  110 cores: they are DRAM / NoC bound, so at most ~9 % of their own time, a few ms a chunk in total; and wo_a's
  concat written by its writer: one launch and one DRAM round trip a layer less, ~5-15 us x 40); host -0.5 to
  -1.5 ms (40 nlp_concat_heads launches a chunk gone, ~20-30 us each). Values: bit-identical (data movement only).
- Check before any full load: needs the full model only for the gate's cross-branch record (bit-identity of every
  layer and served record); op-level checks (grouped_matmul concat_out, RoPE one program) run on the held mesh alone.
- What changed (switch DM_GRID, default full; capped = the data-movement grids before P1.4):
  - tt/cores.py: `dm_grid()` = None (the op's whole grid, 12 x 10) for data movement; inside a gather-hide region
    (`nonmm_on_mm_grid`, now also tracked as `in_region()`) it answers max_grid (the region's 11 x 10 compute
    sub-device: a whole-grid program there fails, DS41-382). Used by embedding, update_padded_kv_cache,
    rotary_embedding_indexed (stock form and chain mode), ckv_bfp4 / ckv_bfp4_rows, bfp_round, pack_fp8_rows /
    unpack_fp8_rows (index-key decode), pair_pool, block_max_bf16 / block_gather / block_keys, the load-time zero fill.
  - Kept at 11 x 10 (max_grid / mm_cores): matmul program configs, sparse_sdpa, ring_indexer_score_dsa,
    grouped_matmul, the MoE engines, and rms_norm / mhc_* (compute, "keep as they are" in the plan).
  - Kept at 11 x 10 against the brief's list: topk_large_indices. Its row split depends on the core count
    (topk_large_indices_program_factory.cpp derive_core_row_assignments: whole rounds vs split rows by num_cores),
    and DS41-286 measured different ties on 99 vs 110 cores at 1M. 120 cores could change bits and break the packed-vs-
    alone identity (the long-hide top-k runs in an 11 x 10 region). It is a compute op, not data movement.
  - Retired forks nlp_concat_heads, slice_write, nlp_create_qkv_heads (dirs, nanobind registrations, INDEX rows;
    RETIRED_OPS entries). The model calls the stock ops through cores.slice_write / concat_heads / q_heads_split.
    In a region, concat_heads falls back to per-head ttnn.slice + ttnn.concat on the region grid (same bytes);
    slice_write and q_heads_split raise there (no caller on the shipped paths; q_heads_split only runs with
    ROPE_CHAINS=off, which with PACKED_GATHER_HIDE=on is now refused with a clear error).
  - wo_a (ATTN_GLUE=on, grouped_matmul on either path) writes [1, 1, S, G N] itself: new option
    ttnn.grouped_matmul(concat_out=True) (writer index (m G + g) NT + n; define GMM_CONCAT_G). This removes the
    nlp_concat_heads that ran inside the packed attention region, so 40 launches a chunk go away. host_alloc reserves
    the [1, 1, q, G N] site output.
  - RoPE: the fork's `uniform` option is removed. Its one program for the mesh is now automatic (scalar form,
    kv_actual_global 0, no subshard: the option's exact condition; hashed and re-checked on every call).
    Why not just drop it: the fork is not re-synced with main #64703 yet (step 5). Without uniform every rope_stock
    call would build 32 programs again (DS41-147: ~101 vs ~52 us host, 136 calls a chunk).
    ROPE_UNIFORM_PROGRAM=off now calls the stock op outside regions.
  - The fork options themselves (max_grid on embedding / update_padded_kv_cache / rotary / high_bw_all_gather) are
    left in the fork code. The model passes them only inside regions (rotary). Removing the option code is the step 5
    re-sync's job.
  - Text: MAX_WORKER_CORES / NONMM_MAX_CORES (settings.py), cores.py docstring, agent rule 18
    (bringup-engineer.md: matmuls only, plus sub-device regions).
- Cores: data-movement ops 110 -> 120 a chip outside regions. wo_a stays at 88 (interleaved) / 80 (bank band 10).
  Inside regions everything stays at 110.
- Op checks (resident runner, held mesh):
  - models/demos/deepseek_v41_flash_d_p/tests/woa/test_gmm_concat_out.py (wraps the fork test
    test_grouped_matmul_concat_out.py): 4 passed. Interleaved and bank paths, 160 / 256 rows, a miss, a hit and
    output_tensor, each bit-identical to stock nlp_concat_heads of the plain output.
  - Gotcha: the first version of that test used G = 2. The model's wo_a has G = 8 groups a chip (GMM160 / GMM256
    keys). The G 2 x N 1024 band-10 bank case (8 column tiles a bank over 10 cores) hung the board. The safe runner
    reset it, and the 32 dirty marks were its own. The interleaved G 2 case passed. Not a shape the model runs.
- Gate P1.4 --check, units in two groups (one engram-table mode each; see P1.2):
  - [determinism, cross_branch]: PASS. Cross-branch 0 of 91 entries differ vs bt_p13_8192. Determinism max |diff| 0.
  - [skip_positions, packed_walls, no_rebuild]: PASS. 0 builds after warm-up.
- Per-chunk values touched: none new. dm_grid picks between programs built at warm-up (the region flag is host
  state). concat_out is a structural attribute (the program key, not per chunk).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.4 --spec $BRINGUP_SPEC --check --unit <unit>`.
- Extra identity check at 5120 (the brief asks for it; the gate checks 8192 only): test_cross_branch,
  BRINGUP_CHUNK=5120, CROSS_LABEL=bt_p14c_5120 vs bt_p14_5120. That reference is P1.2 code; P1.3 was 91/91 identical
  at 8192. Result: 0 of 91 entries differ.
- Ladder vs P1.3, device ms on the slowest chip (phase1_compare; P1.4_report.md):
  - Most rungs are flat or lower: single -0.2 to -0.9, 4x2k -0.2 to -1.4, 4x1792s -0.9 to +0.3.
  - Two 1M rungs were flagged and re-measured once (SKIP_POS / LADDER_POS=1024000, same env):
    - 4x2k p1M: gate 122.80 (history_gather 5.28, one exposed gather), re-measured 120.09 vs P1.3 120.06. Noise.
    - single p1M: gate 106.69, re-measured 107.36 vs P1.3 105.91. P1.2 was 108.43 and P1.1 108.06. The growth is in
      attn_residual (5.25 -> 6.57 / 5.91), a section this change does not touch. It ranges 5.4-6.3 ms over the
      P1.1-P1.4 rungs, and P1.3's 5.12 / 5.25 at 786k / 1M were its low samples.
- Quick A/B (orchestrator measure --task P1.4, ab_mode none): skip_positions, packed_walls and no_rebuild all rc 0.

## P1.5a (perf.1): re-sync ttnn.bringup.update_padded_kv_cache to main d8954a394ca (#64703, one program per mesh)
- Expected saving a chunk (written before measuring): host -4 to -10 ms (DS41-171: ~168 calls a chunk at ~114 us host
  each, built per chip; DS41-147 measured per-chip -> one program 101 -> 52 us on RoPE, so ~50-60 us x 168 a call);
  device ~0 (same kernels, same work split; the chip's position now comes from a compile-time chip table indexed by
  the fabric chip id instead of a common runtime arg). Values: bit-identical expected (same index math).
- Check before any full load: needs the full model only for the gate (cross-branch record, ladder); the op itself is
  checked at op level on the held mesh (the fork's model cases at this model's 8x4 shapes) first.
- Plan's 'main since' re-checked on the rebased tree: the source moved by 4 commits since the 107f838f379 sync, not 1:
  #64703 (one program per mesh), #63855 (mesh_buffer()), #63526 (Program bound to its MeshDevice), #67012 (header
  moves, already in the fork by hand since af502ce8db0). All taken (full sync).
- Method (rebase-bringup skill section 3): base = source @ 107f838f379 (CHANGELOG's last sync, no skipped commits),
  upstream = source @ d8954a394ca; both copies made with fork_op.py's own rewrite() + isolate_namespaces() run on a
  `git archive` of each SHA under /tmp with ROOT patched (no worktree; fork_op.py's main() refuses an existing fork and
  edits the live tree). git merge-file per file: clean on all 5 changed files. By hand: chip_lookup_table /
  chip_mapping_hash qualified (DS41-419). Grep: no new prim::bringup:: / bringup::bringup.
- Kept: row-granular stripes (DS41-116), window + tp_axis (DS41-387), and max_grid. The plan said "drop max_grid";
  kept because the model still passes it inside gather-hide regions (tt/cores.dm_grid, the snapshot's ring grid;
  DS41-382: a whole-grid program on the 11 x 10 compute sub-device fails). Outside regions the model passes None.
- No switch: ab_mode none and the task names none; the old per-chip programs are not selectable (an upstream sync).
- Op check (held mesh, 0 model loads): tests/test_upkv_resync.py (new, BATCH_SHARED; runs the fork's model-case body on
  8x4 cases at chunk 8192 / 5120: window KV TP-dedup scalar incl. an in-stripe start, index keys r1, ratio-2 compressed
  KV metadata path incl. the 80-row stripe, a (slot, layer) slab, max_grid 11 x 10): 10 cases exact vs the fork's torch
  reference on every chip, 5 repeats + other input bit-identical. Host 20.6 us a cached call (DS41-171: ~114 us per
  chip programs). tests/test_cwrite_window_ops.py (window + tp_axis vs slice): 9/9 equal.
- Gate P1.5a --check: PASS (determinism 0; cross_branch_compared_8192 91; 0 builds after warm-up; no_rebuild 1).
  Layer records bt_p15a_8192 vs bt_p14_8192: 0 of 91 entries differ (bit-identical, as expected).
- Ladder vs P1.4 (8192; phase1_compare): most rungs within +-0.6. Flagged in the gate run: single 786k +1.3 / 1M +0.7,
  4x2k 262k +1.1, 4x1792s 131k +1.6 / 524k +0.5 / 1M +2.7, and 4x2k 1M -2.8. Re-measured once (same env, one process,
  results in /tmp): single 786k -0.8, 4x1792s 131k +0.4, 262k -1.3, 1M +1.2, 4x2k 131k +1.4 (was +0.4), 262k +1.0. The
  flags move between runs and what remains is history_gather (0.15-0.23 -> 1.7-2.2 ms, an exposed gather the change
  does not touch); the op's device work is unchanged. Read as noise.
- Per-chunk values touched: none new. slot / kv_actual_global / valid stay runtime args (scalar path) or device data
  (metadata path); the chip table is per mesh (compile-time, hashed via chip_mapping_hash), not per chunk.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.5a --spec $BRINGUP_SPEC --check`; op check:
  `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_upkv_resync.py"`.

## P1.5b (perf.1): re-sync ttnn.bringup.embedding to main d8954a394ca (keep the server order; #66604, Metal 2, runtime rows)
- Expected saving a chunk (written before measuring): device ~0 (+-0.01 ms). The model makes ~1 TILE embedding a chunk
  (tt/model.embed, ~35 us device) and ~2-3 ROW_MAJOR server-row gathers a window / compressor layer. #66604 only saves
  DRAM reads on runs of equal ids inside a 32-row block (real text: rare; the clamped pad tail of a short chunk: a run).
  Host ~0 (the same programs and runtime-arg overrides; upstream's custom program hash adds no work on our paths).
  Values: bit-identical expected (a repeated row is a local copy of the same bytes).
- Check before any full load: needs the full model only for the gate (cross-branch record, ladder); the op itself is
  checked at op level on the held mesh first (tests/test_emb_resync.py, 0 model loads).
- Plan's 'main since' re-checked on the rebased tree: the source moved by 9 commits since the 107f838f379 sync, not just
  "Metal 2, runtime rows, #66604". Also #63855 (mesh_buffer()), #66639 (dtype change on an RM output refused), #65497 /
  #62470 (validation), #63424 / #67012 (header moves; #67012 was already in the fork by hand). All taken (full sync).
  107f838f379 is not an ancestor of d8954a394ca, but it has no source commit that main lacks (cherry-pick left-only empty).
- Method (rebase-bringup skill section 3, DS41-419): base / upstream copies made by fork_op.rewrite + isolate_namespaces on
  a git archive of each SHA under /tmp/p15b (script /tmp/p15b/scripts/mk.py). git merge-file per file: 13 clean, 5 with
  API-shaped conflicts (the factory variant, the params, the signatures: upstream's runtime_rows first, then the fork's
  max_grid / server order). One deleted upstream (embeddings_common_metal2.hpp), 5 new (the runtime-rows factory and its
  kernels).
- Gotcha (DS41-420): embeddings_tilize.cpp merged CLEAN but wrong. #66604 wrapped the old token loop in `#else` (PADDED /
  BINARY) and added a two-pass dedup branch for GENERIC. The fork's SERVER_ORDER clamp stayed only in the old loop,
  while the server order is GENERIC. The clamp is now added before the comparison in both dedup passes, so a pad tail is
  one fetch.
- Gotcha: fork_op's namespace rewrite (source ns = ttnn::operations) also turned upstream's new sibling references into
  `ttnn::operations::bringup::common::hash_spec_without_rows` and `...bringup::data_movement::detail::untilize_force_native`.
  Restored by hand.
- Kept: max_grid (the model passes it inside gather-hide regions, tt/cores.dm_grid; DS41-382), plus the server order.
  max_grid also cuts the new runtime-rows factory's grid. No switch: ab_mode none; an upstream sync has no old path.
- Hash: upstream's new compute_program_hash hashes EmbeddingParams through attribute_values() on every path but
  runtime_rows, so server_start / server_valid stay out of the key (DS41-407). runtime_rows is added to attribute_names.
- Op check (held mesh, 0 model loads): tests/test_emb_resync.py (new, BATCH_SHARED), every case exact vs torch on every
  chip, 3 repeats bit-identical:
  - server order at 8192 / 5120: 4 (start, valid) sets, ids past the vocab, runs of repeated ids, whole grid and 11 x 10.
    Cache growth 0 on new values. Host 65-80 us a warm call.
  - natural-order TILE.
  - RM server-row gathers (width 512 / 128 / 32, n 1 / 4).
  The first run failed all four srv cases (35851 bits off) because the test's server layout was wrong (g mod W). The
  contract's layout (tt/attention.WindowGeometry.server_rows: the start row holds the head, then the chunk's last intra
  offsets) is what the kernel reads. The test now uses it.
- Gate P1.5b --check: PASS (determinism 0; cross_branch_compared_8192 91; 0 builds after warm-up; no_rebuild 1).
  Layer records bt_p15b_8192 vs bt_p15a_8192: 0 of 91 entries differ (bit-identical).
- Per-chunk values touched: none new. server_start / server_valid stay common runtime args rewritten on a cache hit
  (override_runtime_arguments); runtime_rows is off on every model call.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.5b --spec $BRINGUP_SPEC --check`; op check:
  `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_emb_resync.py"`.
- Ladder vs P1.5a (8192; phase1_compare, device ms on the slowest chip):
  - Gate run: 14 of 21 rungs within +-0.5. Flagged: single 524k +0.5 / 1M +0.6, 4x2k 524k +1.2 / 1M +0.7, 4x1792s
    139k +0.7 / 262k +0.7 / 786k +1.4, all in attention / attn_residual / history_gather. Down: 4x1792s 1M -2.1,
    single 786k -1.2.
  - Re-measured once (same env, one process, results in /tmp/p15b/remeasure): single 524k -0.6, 1M -0.2; 4x2k 139k
    +1.2 (history_gather 0.18 -> 1.56; not flagged in the gate run), 262k -1.1, 524k -0.2, 786k -1.2, 1M +0.6; 4x1792s
    139k +0.1, 262k +0.9, 524k -0.8, 786k +1.4, 1M -1.8.
  - Only 4x1792s 786k is flagged in both runs (115.5 -> 116.9; P1.3 / P1.4 115.8). In the same records its resumed
    chunk is lower than P1.5a's (116.52 -> 115.34 / 115.66), and the move is in the attention core (steady 33.1 ->
    34.3-34.7, resumed 33.0 -> 33.0-33.4).
  - The sections that hold this op's calls are flat: kv (window-cache write) 0.33 -> 0.33, compressor 3.00 ->
    2.98-3.02. The embedding does the same work at every history length, so a cost of its own would show on every rung.
    Read as noise of the long-context attention, as in P1.5a.
- Quick A/B (orchestrator measure --task P1.5b, ab_mode none): skip_positions, packed_walls and no_rebuild all rc 0.

## P1.5c (perf.1): re-sync ttnn.bringup.rotary_embedding_indexed to main d8954a394ca (#64703; keep chain mode)
- Expected saving a chunk (written before measuring): device ~0 (+-0.01 ms; the reader now takes its SP index from a
  compile-time chip table entry picked by the fabric chip id instead of a compile-time scalar: a few cycles a core).
  Host ~0 to -2 ms: the one program per mesh was already automatic since P1.4 for every model call (kv_actual_global
  0); upstream's override_runtime_arguments also skips the patch when the addresses and kv_actual_global repeat
  (output_tensor sites with load-time buffers), ~136 calls a chunk. Values: bit-identical expected.
- Check before any full load: the full model only for the gate (cross-branch record, ladder); the op is checked at op
  level on the held mesh first (tests/test_rope_resync.py, 0 model loads).
- Plan's 'main since' re-checked on the rebased tree: the source moved by 4 commits since the 107f838f379 sync: #64703
  (one program per mesh from a fabric-chip-id table, plus an override skip on repeated addresses), #65553 / #63424 /
  #67012 (Metal 2 API stable and header moves; already in the fork by hand since P1.1). 107f838f379 is not an
  ancestor of main; its one source commit main lacks is #55962 (the up-front-compile defer), which #65553 dropped on
  main and the branch re-applies (b684f532c7d). So the upstream copy was taken at HEAD, not at d8954a394ca, to keep
  the defer (DS41-421).
- Method (rebase-bringup skill section 3, DS41-419): base / upstream copies by fork_op.rewrite + isolate_namespaces on a
  git archive of 107f838f379 / HEAD under /tmp/p15c (script /tmp/p15c/scripts/mk.py). git merge-file: reader and .hpp
  clean, .cpp 4 conflicts (includes, hash, create_mesh_workload, a comment), resolved as upstream's code plus the
  fork's max_grid hash term. By hand: chip_lookup_table / chip_mapping_hash qualified (DS41-419). The fork's `uniform`
  attribute was dropped (its validation, hash term and prim setter): #64703's table covers every call. Grep: no new
  prim::bringup:: / bringup::bringup. DS41-420: no fork #ifdef in the merged reader.
- Kept: chain mode (its own descriptor op and kernels, untouched by the merge), output_tensor, max_grid (the model
  passes dm_grid() inside gather-hide regions, DS41-382), row_major_output. No switch: ab_mode none. ROPE_UNIFORM_PROGRAM
  text updated (since the rebase the stock op is one program a mesh too).
- Op check (held mesh, 0 model loads): tests/test_rope_resync.py (new, BATCH_SHARED), 1 passed in 96 s: the 6 rope_stock
  sites at 8192 (256 / 512 rows) and 5120 (160 / 320 rows): fork == stock on every chip (miss + hit), rotated columns
  vs torch, copied columns exact; 3 repeats, max_grid 11 x 10, output_tensor all bit-identical; chain mode (q RM at both
  chunks, indexer q bfp4, out bfp8 grouped / plain, tile + output_tensor) == the unfused chains. Host a cached call (q
  with prefix, 256 rows): fork 40.1 us, stock 39.5 us (P1.4's automatic uniform: ~52 us, README).
- Fork regression / source baseline not re-run (Phase 1 rule: no fork regression suites on the 8x4).
- Gate P1.5c --check: PASS (determinism 0; cross_branch_compared_8192 91; 0 builds after warm-up; no_rebuild 1).
  Layer records bt_p15c_8192 vs bt_p15b_8192: 0 of 91 entries differ (bit-identical, as expected).
- Ladder vs P1.5b (8192; phase1_compare, device ms on the slowest chip): 18 of 21 rungs within +0.5; 8 of them down by
  more than 0.5 (single 1M -1.6, 4x2k 524k -1.5, 4x1792s 786k -1.1, ...). Flagged: single 786k +0.9 (attention +0.34,
  attn_residual +0.17), 4x2k 131k +1.1 (history_gather 0.17 -> 1.07), 4x2k 139k +0.7 (history_gather +0.25, experts
  +0.22). The sections that hold the op's calls are flat (kv 0.39 -> 0.40, compressor 2.09 -> 2.05 / 2.79 -> 2.75).
  The flags are the same pattern P1.5a / P1.5b re-measured as noise (history_gather, long-context attention). Not
  re-measured.
- Quick A/B (orchestrator measure --task P1.5c, ab_mode none): skip_positions, packed_walls, no_rebuild all rc 0.
  (By mistake a second measure was started while the first was still running: a duplicate request of the same plan
  was queued on the resident runner.)
- Per-chunk values touched: none new. kv_actual_global stays a common runtime arg (0 on every model call), patched on
  a hit only when it or an address changed (upstream's skip); the chip table is per mesh (compile-time, hashed via
  chip_mapping_hash), not per chunk.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.5c --spec $BRINGUP_SPEC --check`; op check:
  `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_rope_resync.py"`.

## P1.5d (perf.1): re-sync ttnn.bringup.high_bw_all_gather to main d8954a394ca (#66143; keep gathered_dim_start)
- Expected saving a chunk (written before measuring): device 0, host 0. #66143 changes only the non-interleaved
  (ND-sharded) input path (link workers write the own shard; no local copy cores); the model calls the fork only in
  prefetch_gather_range on interleaved ROW_MAJOR records (PACKED_LONG_HIDE=on), which upstream left unchanged.
  Values: bit-identical expected (a data move).
- Check before any full load: no full load for the op check; tests/test_hbag_resync.py on the held mesh (0 model
  loads); the full model only for the gate (cross-branch record, packed walls, no_rebuild).
- Plan's 'main since' re-checked on the rebased tree: the source moved by 4 commits since the 6db7958e210 sync:
  #66143 (non-interleaved input: link workers write the own shard; local copy cores, conversion path and their
  semaphores removed; interleaved unchanged), #64389 (GetFabricConfig(mesh)), #63526 / #67012 (header moves, already
  in the fork by hand since the rebase, af502ce8db0). `git diff d8954a394ca HEAD -- <source>` is empty, so main is the
  upstream copy (DS41-421 n/a). The plan's "drop max_grid" is moot: the fork never had a max_grid option.
- Method (rebase-bringup section 3, DS41-419): git archive of the source at 6db7958e210 / d8954a394ca into
  /scratch/dnijemcevic/p15d_sync/{base,new}, fork_op.py there (GIT_DIR=<repo>/.git for its rev-parse), git merge-file
  per file: 16 clean, the fabric factory 3 conflicts (upstream dropped the reader / copy-writer lambdas'
  local_copy_core / blocks_converted_semaphore params beside the fork's range_defines): upstream's lambdas + the
  fork's `.defines = range_defines`. Grep: no bringup::bringup, no ttnn::experimental::bringup alias (DS41-338), no
  new prim::bringup:: beyond the fork's own prim namespace. Build: cmake --build build --target install, clean.
- Kept: gathered_dim_start (HBAG_FIRST_PAGE define, geometry [+8], validation) unchanged. No switch: ab_mode none
  (a fork sync; the old program is not kept).
- Op check (held mesh, 0 model loads, 48 s): tests/test_hbag_resync.py (new, BATCH_SHARED: 2048 and 16,256 rows a
  chip in 3 pieces, whole grid and gather column, 3 repeats) and tests/packed/test_range_gather_fork.py: 2 passed,
  every chip exact vs torch (so bit-identical to the pre-sync fork, which matched torch too), default == stock prefix.
- Fork regression / source baseline not re-run (Phase 1 rule: no fork regression suites on the 8x4).
- Gate P1.5d --check: PASS (determinism 0; cross_branch_compared_8192 91; 0 builds after warm-up; no_rebuild 1).
  Layer records bt_p15d_8192 vs bt_p15c_8192: 0 of 91 entries differ (bit-identical, as expected).
- Ladder vs P1.5c (8192; phase1_compare, device ms on the slowest chip): 18 of 21 rungs within +0.5, 9 down by
  0.5 or more. Flagged: 4x2k 524k +0.9 (attn_residual +0.6, experts +1.2), 4x2k 786k +1.6 (history_gather
  0.55 -> 2.44, attn_residual +0.5, indexer_bmax +0.4), 4x1792s 786k +0.7 (attention +1.0, ffn_residual +0.5).
  history_gather (the section with the fork's range gathers) swings 0.0-3.9 ms rung to rung over P1.5a-c too, which
  did not touch the op (e.g. 4x1792s resumed 786k 3.92 / 2.04 / 0.85; steady 4x2k 1M 1.35 / 0.37 / 1.63 / 1.01 now);
  the fork's interleaved program only gained the sender's per-chunk flag test (upstream, write_own_shard_locally off).
  Not re-measured.
- Quick A/B (orchestrator measure --task P1.5d, ab_mode none): skip_positions, packed_walls, no_rebuild all rc 0.
- Per-chunk values touched: none new. gathered_dim_start stays a runtime value (geometry common arg [+8], not hashed;
  only its presence is hashed); gathered_dim_size per piece as before.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.5d --spec $BRINGUP_SPEC --check`; op check:
  `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_hbag_resync.py
  models/demos/deepseek_v41_flash_d_p/tests/packed/test_range_gather_fork.py"`.

## P1.6a (perf.1): re-sync ttnn.bringup.ring_indexer_score_dsa to main d8954a394ca (#65125, #66265, #67130)
- Expected saving a chunk (written before the change): host -0.5 to -1.5 ms (#65125: one merged program for the mesh
  instead of 32 per-chip programs on the single-request ring calls, ~30-60 us a call x ~20 indexer calls; the lanes /
  ranges calls of packed chunks keep per-chip programs, see below), device 0 to -0.1 ms a layer (#67130 deals ring
  units round-robin across waves: better lane balance on partial waves; #66265 posts the score writes: less writer
  NoC wait). Values: bit-identical expected (scheduling, write mode and program merging do not change the math).
- Check before any full load: no full load for the op check (tests/test_indexer_resync.py on the resident runner's
  held model, its indexer objects only); the full model only for the gate.
- Plan's 'main since' re-checked on the rebased tree: the source moved by 12 commits since the 107f838f379 sync
  (107f838f379 is not an ancestor of main, but llk_helper_library never touched the source: base = main's merge-base
  b7856ed3d30's source); none of #65125 / #66265 / #67130 was in the fork. #62521 and #67012 were already in by hand
  (P1.1 / af502ce8db0) and merged identical. Also taken: #64629 (full-mesh route on a cache miss), #61481
  (full_mesh_outer_axis, default 0), #62458, #63855, #63829, #63526, #64389. `git diff d8954a394ca HEAD -- <source>`
  empty (DS41-421: upstream copy = main).
- Method (rebase-bringup section 3, DS41-419): git archive of the source at 107f838f379 / d8954a394ca into
  /tmp/p16a_sync/{base,new} (a git-init'ed root, full SHAs), fork_op.py there, git merge-file per file: 6 clean, 7
  with conflicts (CHANGELOG lists each and how). Grep: no prim::bringup::, bringup::bringup,
  ttnn::experimental::bringup::ccl; fork #ifdefs re-checked on upstream's touched paths (DS41-420): no new #else.
- Two by-hand decisions: (1) DS41-422: #65125's merged program only without lane_rows / lane_ranges (their override
  writes one device's lane values / range table per program range), so packed calls keep per-chip programs;
  (2) DS41-423: #66265 posts the score writes; the block epilogue's non-posted max writes now get their own flush
  before the max scratch is reused.
- OV-94 (block_max8): not used; main's primitive pools groups of 8 in a BF16-DEST tile and refuses fp32 accumulation,
  the fork's block_max_compute needs 32-key blocks from the fp32-DEST scoring kernel (exact via the bf16 copy,
  DS41-389). Reason in the indexer_score CHANGELOG.
- No switch: a fork sync (the old program is not kept), as P1.5a-d.
- Op check (tests/test_indexer_resync.py, new, BATCH_SHARED, the held model's indexer objects, 0 extra model loads):
  the fork's model-case body at 8x4 / chunk 8192 (ratio 2 start 8192 and ratio 1 start 0, bfp4 q / bfp8 k, 64 heads)
  vs float64 torch + determinism: pass before and after; check_block_max_compute on the mesh: 128 cases pass; the
  model's own calls (single, single + block_max_compute, the ranges ring with keys_gathered; 0 / 51200 / 139264 /
  524288): 11 of 11 hashes bit-identical before vs after (same call order), every call's repeats identical.
  tests/packed/test_ring_ranges_ops.py (lanes vs ranges bit-identical): pass after. Host a cached call (enqueue, median
  of 4): single 108-190 -> 50-64 us (merged program; one 143 us outlier), ranges 113-131 -> 100-125 us (per-chip
  programs, as designed). Device a call flat (139264: 1.318 -> 1.331 ms on a 16-rep re-time; the 4-rep 8.8 ms was a
  one-off). The re-time run's 2 cmax hash "differences" were the test hashing stale block-max columns past kv_len
  after a different call order; fixed (hash only the valid blocks).
- Gate P1.6a --check: PASS (determinism 0; cross_branch_compared_8192 91; 0 builds after warm-up; no_rebuild 1; walls).
  Layer records bt_p16a_8192 vs bt_p15d_8192: 0 of 91 entries differ (bit-identical, as expected).
- Ladder vs P1.5d (8192; phase1_compare, device ms on the slowest chip): 14 of 21 rungs within +0.5, 8 down. Flagged:
  single 131k +0.7 / 262k +1.2 / 524k +1.1, 4x2k 262k +0.6 / 524k +0.8, 4x1792s 131k +0.8 / 262k +0.8; the moving
  sections are experts (+0.4-0.8), history_gather (0.69 -> 2.45), attention, engram_rows, none of which runs this op.
  The indexer section itself: single steady 10.14 -> 10.01 ms (mean of 7 rungs, -0.13), 4x2k 10.56 -> 10.48,
  4x1792s 10.61 -> 10.64; indexer_bmax 4x2k 0.40 -> 0.28. Not re-measured.
- Quick A/B (orchestrator measure --task P1.6a): skip_positions, packed_walls, no_rebuild all rc 0.
- Per-chunk values touched: the causal geometry (chunk start, straddle q / jump) is now a per-device runtime arg of the
  merged program (SetRuntimeArgsPerDevice on a hit, only when a device's value changed); kv_len, batch offsets,
  semaphores and AG extents stay common / per-core runtime args as before; lanes / ranges tables unchanged (per-chip
  programs, runtime args). No program-cache key gained a per-chunk value (0 builds after warm-up).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.6a --spec $BRINGUP_SPEC --check`; op check:
  `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "<the walls env>
  IXR_DUMP=/tmp/ixr_after.json IXR_BASE=/tmp/ixr_before.json scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/test_indexer_resync.py
  models/demos/deepseek_v41_flash_d_p/tests/packed/test_ring_ranges_ops.py"`.

## P1.6b (perf.1): re-sync ttnn.bringup.sparse_sdpa (the sdpa fork) to main d8954a394ca (split-K, q in L1, sparse ring)
- Expected saving a chunk (written before measuring): device 0 +- 0.1 ms, host ~0. Every DeepSeek-V4.1 sparse_sdpa
  call passes the attention sink, and #64435's split-K runs only without a sink (and the fork's options keep the
  whole-token split), so the per-token work and the core split stay; what changes on our path is the Q read and the
  output drain per 32-head block (smaller cb_q_rm / cb_out_rm, the Q read after the control message) and 6 per-core
  args instead of 2. q and the output stay in DRAM (#66807 / #67309's L1 placement is opt-in). Values: bit-identical
  expected (same arithmetic per token).
- Check before any full load: no full load for the op check (tests/test_sdpa_resync.py on the resident runner's held
  model, its attention objects only); the full model only for the gate (cross-branch records, walls, no-rebuild).
- Plan's 'main since' re-checked on the rebased tree: the source moved by 27 commits since the 107f838f379 sync
  (+11251 / -1658 lines; 107f838f379 is not an ancestor of main, its source equals main's merge-base b7856ed3d30's).
  Split-K (#64435 with #64643's fused dequant), q in L1 (#66807), L1 output + sub_core_grids (#67309) and the sparse
  ring op (#63711, #65585, #66705, #66708) were not in the fork; #62521 (P1.1 port) and #67012 (header moves) were
  in by hand and merged identical. `git diff d8954a394ca HEAD -- <source>` empty (DS41-421: upstream copy = main).
- Method (rebase-bringup section 3, DS41-419): git archive of the source at 107f838f379 / d8954a394ca into
  /tmp/p16b_sync/{base,new}, fork_op.py's rewrite / isolate_namespaces / write_cmake / add_unlisted_sources there,
  git merge-file per file: 48 unchanged upstream, 39 clean, 12 with conflicts, 18 new files (CHANGELOG lists each
  and how it was resolved). The program factory was rebuilt from upstream's text with the fork's diff re-applied.
- By-hand decisions: (1) max_grid now cuts upstream's worker grid (sub_core_grids, else the first sub-device's cores)
  to the rectangle, one helper `sparse_sdpa_worker_grid` for the plain and the lanes path; (2) every fork option keeps
  the whole-token split (split-K's merge has bf16 state CBs and was never built for the fork's kernels); (3) the
  fork's gather requests set split-K's new EMPTY word to 0 (DS41-425); (4) kv_lane_rows' per-core words start after
  the 6-word split_rt_arg block (reader, writer, lanes op); (5) upstream's unconditional cb_k_in wait / pop is the
  chunk's own K CB (cb_k4 / cb_k8 on the fork's ROW_BFP4 / bfloat8_b chunks); (6) compute_streaming.hpp's moved
  helpers: the fork's 9 hunks merged into the new sdpa_streaming_common.hpp (DS41-424); (7) unity build: the sparse
  ring and ring joint factories compile as their own translation units (DS41-425); (8) spellings in the new files
  (DS41-338). Grep: no prim::bringup::bringup, bringup::bringup, nested sdpa::bringup, transformer::SparseKVFormat.
- No switch: an upstream sync (the old program is not kept), as P1.5a-d / P1.6a.
- Op check (tests/test_sdpa_resync.py, new, BATCH_SHARED, the held model's attention sink / compute config / heads,
  0 extra model loads; the before run on the pre-sync build with the old fork sources put back for it): the model's 5
  call forms (window-only BF16 region; BF16 + kv_window; ROW_BFP4 + kv_window; kv_lanes + kv_lane_map_runtime;
  kv_lanes + kv_lane_rows), 64 heads, 160 and 256 query rows a chip, every chip vs float64 torch (rel L2 0.017-0.023
  before and after, the same), 3 calls bit-identical: 10 of 10 hashes bit-identical before vs after. Device a call
  (8 calls between syncs), 256 rows: 0.225 -> 0.222, 0.460 -> 0.449, 0.461 -> 0.443, 0.470 -> 0.450, 0.497 -> 0.486
  ms (Q read / output drained per 32-head block); 160 rows: -0.002 to -0.007, lanes_rows +0.004. Host a cached call
  +5 to +20 us (the hash now runs select_plan and hashes the worker CoreRangeSet; lanes_map 83 -> 105 us at 256).
- Gate P1.6b --check: PASS (determinism 0; cross_branch_compared_8192 91; 0 builds after warm-up; no_rebuild 1;
  walls). Layer records bt_p16b_8192 vs bt_p16a_8192: 0 of 91 entries differ (bit-identical, as expected).
- Ladder vs P1.6a (8192; phase1_compare, device ms on the slowest chip): single every rung -0.9 to +0.1 (-0.7 to -0.9
  from 262k on, where sparse_sdpa's top-k part grows). Flagged (> +0.5): 4x2k 139k +0.7 / 1M +0.7, 4x1792s 524k
  +0.9 (history_gather 0.18 -> 0.71) / 1M +1.2. The attention section over all 70 rung values: mean -0.13 ms; the
  packed rungs scatter -1.3 .. +1.7 with steady and resumed of one rung often moving opposite ways (4x2k 1M: steady
  +1.66, resumed -0.62), while the op check shows the lanes calls 2-4 % faster a call. Read as noise; not re-measured.
- Quick A/B (orchestrator measure --task P1.6b): not run: the orchestrator stopped at the overseer's pause file
  ("paused before A/B on: one process for test_skip_positions, test_packed_walls, test_no_rebuild"); left for the
  orchestrator after `resume`. The gate's skip_positions / packed_walls / no_rebuild units passed on this code.
- Per-chunk values touched: none new. The worker grid (first sub-device's cores cut by max_grid) and the plan
  (split_k false, num_used = the grid's cores for every DeepSeek-V4.1 call: they all pass a sink) are per mesh /
  shape constants in the program key; tok_start / tok_count and upstream's head_c0 / tail_c1 / prev_x / prev_y are
  per-core runtime args fixed by the hashed q shape; addresses, the kv_window address, kv_lane_rows words and lane
  maps stay runtime args patched on a cache hit as before (0 builds after warm-up in test_no_rebuild).
- Build gotchas: the fork's unity batches collided after 18 new files (DS41-425: SKIP_UNITY_BUILD_INCLUSION for the
  sparse ring and ring joint factories); sparse_ring_sdpa.cpp needed prim::bringup::SPARSE_RING_SDPA_OUTPUT_IDX.
  Commit hooks: clang-format applied; check-models-do-not-import-tests fails on test_expert_x_pieces.py and
  moe_block_main (files this step did not touch).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.6b --spec $BRINGUP_SPEC --check`; op check:
  `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "SDPA_ROWS=256
  SDPA_DUMP=/tmp/sdpa_after.json SDPA_BASE=/tmp/sdpa_before.json scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/test_sdpa_resync.py"` (the before dump comes from the pre-sync build with
  the old fork sources put back).

## P1.6c (perf.1): re-sync ttnn.bringup.topk_large_indices to main d8954a394ca (main's LLK, #63538, #66654; keep K' 512)
- Expected saving a chunk (written before measuring): host -0.2 to -1 ms (#66654: a new scalar valid_length rewrites
  only the common args, not every core's runtime args; the single-request indexer passes valid_length=kv_len, which
  changes every chunk, on ~20-40 top-k calls a chunk); device 0 +- 0.1 ms (#63538's fused join of a split row's halves
  is one fused merge instead of the unfused one; main's LLK rework is instruction-level cleanup). Values: the selected
  values are the same; the id ORDER of tied keys in split rows may change (#63538 joins them in the single-core order;
  #66654 splits rows at the physical width), so downstream bits may move (DS41-170 / DS41-342: order matters).
- Check before any full load: no full load for the op check (tests/test_topk_resync.py on the resident runner's held
  mesh, 0 model loads); the full model only for the gate.
- Plan's 'main since' re-checked on the rebased tree: the source moved by 5 commits since the 107f838f379 sync (its
  source = main's merge-base b7856ed3d30's): #63538 (fused cross-core join of split rows <= 32 chunks), #66654
  (physical-width row split, a new valid_length rewrites only common args), #63526 / #63855 / #67012 (in by hand since
  P1.1 / af502ce8db0, merged identical). OV-95's #62411 / #62488 were already in (2026-11-05 sync) and are in main's
  LLK. Main's LLK moved by #65764 (TopK cleanup), #64252, #63389 / #63390 (ADDR_MOD_6 / 7 invariants), #67131.
  `git diff d8954a394ca HEAD -- <source>` empty (DS41-421: upstream copy = main).
- Method (rebase-bringup section 3, DS41-419): git archive of the source at 107f838f379 / d8954a394ca into
  /tmp/p16c/{base,new}, fork_op.py's rewrite / isolate_namespaces there (scripts in /tmp/p16c/scripts/mech.py), git
  merge-file per file: 4 clean, compute.cpp 1 conflict (reduce_split_segmented_row's signature: upstream's keep_fused
  + the fork's K 512 static_assert, both kept). Grep: no prim::bringup::, bringup::bringup,
  experimental::topk_large_indices.
- The LLK: `device/kernels/llk/` (4 headers, 6.4k lines) deleted; compute.cpp includes main's
  api/compute/experimental/topk_xl.h. Main still hard-wires one routine to K 2048 (the later segment's result move,
  static_assert K == 2048); the fork's `device/kernels/topk_segment_move.h` (~30 lines) calls main's for K 2048 and runs
  main's body with result_tiles from K for K 512. DS41-416's SFPU config reset kept at the kernel's end.
- No switch: an upstream sync (the old program is not kept), as P1.5a-d / P1.6a-b.
- Op check (tests/test_topk_resync.py, new, BATCH_SHARED, held mesh, 0 model loads; before = the pre-sync build with the
  old fork sources put back): 23 cases through the model's wrapper on mm_cores (110), rows 160 / 256 a chip, replicated
  input: chip 0 vs torch's selection, every chip equal, 3 repeats bit-identical: all pass before and after. 13 of 23
  bit-identical before vs after (every row past 32 chunks: the K' 512 body and its move unchanged); the 10 that differ
  are exactly the split rows of <= 32 chunks (#63538): rows of identical tied values now list the same ids on split
  and whole rows (one-core order); k 2048 now bit-identical with the stock op at every case. Device a call within
  +-0.003 ms (one 3-chunk case 0.054 -> 0.062).
- Gate P1.6c --check: PASS (determinism 0; cross_branch_compared_8192 91; 0 builds after warm-up; no_rebuild 1; walls).
- Layer records bt_p16c_8192 vs bt_p16b_8192: 32 of 91 entries differ, the first layer_L24 (L0-L23 and every served
  record before L25 bit-identical). Explained (DS41-426): the index sources 2 / 8 / 14 (ratio 2: 24576 keys = 48
  chunks) and L20's own k 512 (49152 keys) are long rows, unchanged; L20's candidate pool (k 2048 over 6144 blocks = 3
  chunks, valid_length) has split rows that are now joined fused, so a TIED block max at the 2048 cutoff can be another
  block; L20 does not read its pool, L24 (the first re-index layer) does.
- Ladder vs P1.6b (8192; phase1_compare): the top-k section is flat (single steady indexer_topk 1.106 -> 1.107 ms mean
  of 7 rungs; packed 1.129 -> 1.129), the indexer section 10.013 -> 10.013. Flagged (> +0.5): single 524k +0.8 / 1M
  +0.8, 4x2k 51k +1.0 / 524k +1.0 / 1M +0.6, 4x1792s 51k +0.6 / 131k +1.1 / 262k +0.5; the moving sections are
  attention, experts, residuals, history_gather (none runs this op); 8 rungs moved down by as much (single 262k -0.4,
  4x2k 262k -0.8, 4x1792s 1M -0.9). Read as noise; not re-measured.
- Per-chunk values touched: valid_length (scalar: a common runtime arg; since #66654 a new value rewrites only the
  common args, the per-core row assignment now from the physical width) and valid_length_tensor (device data); no
  program-cache key gained a per-chunk value (0 builds after warm-up).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.6c --spec $BRINGUP_SPEC --check`; op check:
  `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "TOPK_DUMP=/tmp/topk_after.json
  TOPK_BASE=/tmp/topk_before.json scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/test_topk_resync.py"`.

## P1.6d (perf, attempt 1): core caps follow the matmul kernels (OWNER 2026-12-01, rule 18)

- Expected saving a chunk (written before measuring): device: the unpacked single-request path's ring indexer score
  gets 110 instead of 100 score cores (its all-gather worker column moves to column 11): up to -9 % of that op's
  compute time, ~-0.1 to -0.4 ms a chunk at 8192 (the score is ~1-2 ms a source layer); the RoPE fork goes 120 -> 110
  cores (a COMPLIANCE fix, its compute is a matmul): up to +0.05 ms a chunk; the mHC forks without a matmul get the
  whole grid: ~0 (their units are token rows, mostly <= 110 at these shapes). Packed path: ~0 (its score has no
  all-gather (keys_gathered) and its attention runs inside gather-hide regions, whose compute sub-device IS 11 x 10).
  Host: 0. Net: roughly flat; this is a rule-conformance step, not a speed pick.
- Needs no full load for the op checks: tests/test_p16d_grids.py (mesh only) compares 11 x 10 vs 12 x 10 outputs bit
  for bit; the full load only for the gate (cross_branch = layer records vs P1.6c's, bit-identical expected).
- Audit (results/P1.6d_report.md, one row a program): "matmul" = the kernel issues FPU matmul_tiles / matmul_block
  on that core (grep of every fork's / native op's kernels). Findings beyond the brief: the RoPE fork's compute is
  llama's `matmul_tiles(x, trans_mat)` on every core, so P1.4's whole-grid RoPE was 120 matmul cores: re-capped
  (tt/cores.rope_grid). rms_norm's combine, mhc_pre's projection and mhc_post's stats also matmul on every core: kept
  capped. mhc_pre_xing (every mode, incl. pack-stats) and plain mhc_post have no matmul: tt/cores.nonmm_grid (dm_grid
  semantics: the whole grid; a gather-hide region's compute sub-device inside one).
- Fork change: ttnn.bringup indexer_score `IndexerScoreProgramConfig.ccl_beyond_grid` (default False): the fused
  ring score's all-gather worker column goes right of max_grid (column 11), the score keeps 11 x 10 = 110 matmul cores
  (was 10 x 10). tt/indexer.score_config picks it outside regions with CORE_CAPS=matmul (unpacked path; packed calls
  are keys_gathered or in regions: no effect). The workers' global semaphores already cover the full grid (tt_ccl).
- Tried and reverted: topk_large_indices on sub_cores (no matmul). Op test bit-identical on 110 / 120 (random tied
  rows), but the model's L20 candidate pool picked other tied blocks (cross_branch 40 of 91 records differ from
  layer_L20), and the site run in and out of a region built a second program (no_rebuild lanes4x1600s 1 build). Kept on
  mm_cores: DS41-427. The engram pack is not moved either: its column-block plan follows the core count.
- Switch: CORE_CAPS (matmul default / op = the grids before P1.6d). compressor.cast_core_limit: the stock fp8 cast's
  limit is the whole grid (op: 110); packed_glued's encode groups use it.
- Known issues: DS41-176 / 180 / 283 / 285 / 286 / 382 reworded to rule 18 of 2026-12-01; DS41-427 new.
- Checks: tests/test_p16d_grids.py (mesh only, 0 loads): 16 / 16 bit-identical, ms a call in the report.
  Gate P1.6d --check: PASS (cross_branch 0 of 91 differ vs P1.6c; determinism 0; no_rebuild all 1, 0 builds; walls).
  phase1_compare P1.6c -> P1.6d: flat within noise; flagged 4x2k p139264 +0.6 (experts) and p786432 +0.8 (attention,
  history_gather): neither section's programs changed on the packed path; single 524k / 786k / 1M -1.9 / -2.0 / -1.0.
- Per-chunk values touched: none. Every choice here is per-site and fixed at load or per region context (in_region),
  never per chunk; no program-cache key gained a per-chunk value (no_rebuild 0 builds after warm-up).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.6d --spec $BRINGUP_SPEC --check`; op check:
  `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_p16d_grids.py"`.

## P1.7 (perf, attempt 1): the MoE fork (ttnn.bringup.moe_block) rebased onto main's experimental/moe_block
- Expected saving a chunk (written before the measurement; the code was merged first): device -1 to -4 ms at 8192
  (40 MoE layers: #67449 writes a token as soon as its top-k rows are in, -1.5..-6.5 % of experts + combine on GLM /
  K3 ~ -10..-40 us a layer; #67433 / #67454 overlap the head's reduce-scatter with the next row chunk's x gather - the
  8192 head has 2 row chunks - ~-20..-60 us a layer; the head on 11 engine columns instead of 10 at 8192 (88 vs 80
  matmul cores) a few us); host -3 to -10 ms (#66675: one combine program a mesh, 0.60 -> 0.33 ms enqueue a layer on K3).
  Values change slightly (#67449's single-path snap rounds ties away from zero; the head's plan on 11 columns adds in
  another order): cross_branch records are not expected bit-identical to P1.6d.
- Check before any full load: no model load for the op checks (the plan, the block's dsv41_flash case on the fork, the
  head options, the x pieces): all mesh-only on the resident runner (0 loads); the full model only for the gate.
- Upstream: origin/main df3639eede3's moe_block (not d8954a394ca's: that lacks #67449 / #67450 / #66944, and OV-96 / OV-99
  ask for #67449's snap and #67450 behind an option). #66944's moe_block part plans through
  ttnn/operations/ccl/common/host/mesh_chip_exchange.hpp, which needs MeshDevice::coowner_context() - not in this tree:
  fork-local single-host stand-in common/mesh_chip_exchange.* (DS41-429).
- Method (scripts were in /tmp/p17_sync, not kept):
  1. mechanical copies (a mech.py like P1.5a's: fork_op.rewrite + isolate_namespaces on `git archive` of each SHA, then
     the fork's namespace hand fixes: tt::tt_metal::bringup::distributed -> tt::tt_metal::distributed,
     ckernel::sfpu::bringup -> ckernel::sfpu) of 71ba9f6c9b6 (the stack without split rows and snap), 5fac00ddff4 (the
     fork's base) and df3639eede3;
  2. split rows as a semantic patch (DS41-428): 125b39f54bd per file, identifier renames reverted (word-diff pairs whose
     new name is absent in the old file and whose old name's count fell by the new one's), clang-formatted, lines /
     blocks that equal the old text after the reverse rename taken back, then hunks whose token streams differ only by
     a rename pair dropped: 1,318 -> 89 changed lines (head payload check, dispatch + combine row_pieces); applied to
     main with patch (no rejects, offsets only);
  3. 3-way merge (git merge-file --diff3) base = 5fac00ddff4 copy, ours = the fork, theirs = main + split rows: 63
     clean, 6 conflicts (formatting, set_max_grid, the weights .py's module binding), resolved to main's text;
  4. dropped set_max_grid / block_grid / core_grid.* and the flat plan's 11-column fix (OV-97: main's matmul cores
     <= 110, tests/test_p17_moe_plan.py); our int32 snap -> main's #67449 (OV-99); the P1.3 drains are main's code.
- New fork option FlatLayoutOptions.down_banks_nearest (OV-96, default off): off = the pre-#67450 layout as bank patterns
  ((d + k) % 8, base d), read by main's down_weight_reader unchanged. Setting MOE_DOWN_BANKS (rotate | nearest).
- Weight cache (owner: no rebuild unless the layout really changed): the layout did not change. The adapter now keys the
  files on the plan facts the layout depends on (moe_block_v2_adapter.packing_key over _ROUTED_PACKING, + the bank
  pattern facts when not the rotation) instead of every plan fact (the cores moved: full key d6c46dc980bc ->
  e21623754742); packing key pe43c82f09b5 before and after (test_p17_moe_plan, P17_PLAN_DUMP /tmp/p17_sync/
  plan_{before,after}.json); _LEGACY_KEYS maps it to the existing d6c46dc980bc files (40 layers, /scratch tt_cache):
  no file written. df -h /scratch: 157 GB free (nothing written).
- Core map (OV-97; results/P1.7_report.md): routed experts 48 gate/up + 32 down = 80 matmul cores before (capped 11 x 10)
  and after (12 x 10); the head's shared-expert engines 10 x 8 = 80 -> 11 x 8 = 88 (chunk 8192), 10 x 10 = 100 ->
  11 x 10 = 110 (5120); movers in the last column (10 -> 11); ports, relays, injectors, accumulators: whole grid.
- Op checks (resident runner, mesh only, 0 loads, 6208 B payload: rows split into 2 packets):
  tests/test_p17_moe_block_fork.py (main's block adapter + the dsv41_flash model case on the fork; smallest first):
  chunk 2048 / 5120 / 8192 PCC 0.99419 / 0.99415 / 0.99415 vs the fp32 host reference (floor 0.98), repeats 3/3, 5/5,
  5/5 bit-identical, no hang. tests/test_moe_head_scatter_columns.py: off 1024 rows differ (main has no equivalent of
  shared_scatter_columns / router_canonical_sum), on 0 rows, 0 routing rows, determinism 0. tests/test_p17_x_pieces.py
  (x_min_piece_bytes re-measured, OV-96): min8k vs main's 4 pieces -1.2 / -15.3 / -11.3 / -10.4 % at M 64 / 256 / 512 /
  1024, bit-identical: kept; DS41_MOE_DOWN_BANKS=nearest: -2.4 / -0.1 / -0.4 / -0.2 % (min8k) - not worth a rebuild.
- moe_block_main_ttnn (181 files) kept: the shipped path still probes its .moe_main files as a cache fallback
  (moe_block_v2_adapter._main_cache_paths, only on a .moe_blk miss) and MOE_BLOCK_SRC=main / tests/test_moe_block_main_parity.py
  use it.
- Per-chunk values touched: none on the host. The combine's #66675 one program a mesh writes per-call addresses as
  common args; split rows' row_pieces is a compile-time arg from the mesh's payload (fixed at open); MOE_DOWN_BANKS is a
  load-time layout choice; nothing new enters a program-cache key per chunk.
- Gate P1.7 --check: PASS 6/6 (determinism 0; packed fast tier; cross_branch 91 compared - 88 differ from P1.6d's
  record from layer_L00 on, expected: #67449's ties-away snap and the head on 11 engine columns; skip_positions,
  packed_walls, no_rebuild 0 builds). The load hit every layer's pre-P1.7 weight files (_LEGACY_KEYS): no rebuild.
- Ladder vs P1.6d (phase1_compare): the MoE section ("experts") -0.5..-1.8 ms a chunk on single, -0.4..-1.3 on packed;
  single device -0.8..-2.2 on 6 of 7 rungs. Flagged: single p786432 +1.0 (attention / engram, not MoE) and 4x2k p131072
  +2.4 (indexer_keys); the measure run re-sampled them at 99.18 (-0.85) and 88.66 (-0.42) vs P1.6d: noise.
- orchestrator measure --task P1.7 (ab_mode none): skip_positions, packed_walls, no_rebuild rc 0.
- Gotcha: the resident runner refuses `--one-process` in a submitted command (core/batch.plan_from_cmd): submit the
  mesh-only tests one by one.
- Gotcha: check-models-do-not-import-tests is repo-wide (pass_filenames false) and fails on two files at HEAD
  (tests/test_expert_x_pieces.py, models/demos/moe_block_main/tests/test_moe_block_models.py), not touched here; the new
  test takes the profiler from tt_py_test_utils_common.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.7 --spec $BRINGUP_SPEC --check`; op checks
  (mesh only): `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_p17_moe_block_fork.py"` (likewise
  test_p17_moe_plan.py, test_p17_x_pieces.py, test_moe_head_scatter_columns.py).

## P1.8 (perf, attempt 1): the last Python prepared programs to native C++; the prepared-program mechanism removed

- Expected saving a chunk (perf_guide section 2; written after the survey, before the gate): device 0, host ~0 on the
  shipped single and packed paths. Every program that ran through prepare_program / run_prepared on them was already
  native (NC.1-NC.9). What was left ran only in a diagnostic (gather_hide.Stamps, the packed walls' profiled run:
  ~43 -> ~17 us a stamp) or at slot allocation (served.zero_fill). Gain: the mechanism is gone, not milliseconds.
- Survey (brief items 1-4; settings read from tt/settings.py and the gate commands; "runs" = on the default single
  path or under the packed gate switches):
  - (1) tt/host_alloc._alloc_arena_kept (k3.prepared_generic_op arena zero): NOT shipped. host_alloc.install_moe is
    called only from tt/moe_block_adapter.TtMoEBlockLayer.block (MOE_BLOCK_SRC=carried); the default block runs
    moe_block_v2_adapter on the C++ ttnn.bringup.moe_block (DS41-401). Now main's ttnn.generic_op.
  - (2) gather_hide: Stamps RUNS in the gate (test_packed_walls warm_stamps / stamps with history_gather.TRACE on):
    PORTED, ttnn.chunk_program kind STAMP (kernel verbatim, kernels/stamp.cpp; consts [x, y], io [slots], values
    [slot]). owned_gather / packed_glued GluedSend: native since NC.3 / NC.7; only their test-only Python routes left:
    deleted. packed_glued.ChipRows: not shipped (NC.7: chip-aligned lanes, one pass, unphased): main's generic_op.
  - (3) glued_derive: native since NC.7 on every shipped call; the Python route was test-only: deleted.
  - (4) others: served._zero_fill_capped (prepared_generic_op of main's DRAMZeroFill descriptor) RUNS at every served
    slab allocation (alloc_served, compressor fp8 rows), load / slot time only. On every box's default
    (dm_grid None since P1.4) its grid is the whole grid, i.e. exactly DRAMZeroFill.op: zero_fill calls main's op now;
    DM_GRID=capped keeps the capped descriptor on main's generic_op. Not ported to C++: it is main's own Python
    micro-op, never per chunk (host 90 us vs 45 us prepared, once a slab). tt/tail_send (DECODER_SKIP=replay128),
    lane_rows.LaneRows (no LaneStarts made), engram_device (ENGRAM_DEVICE=off), weighted_combine (off; already plain
    generic_op): main's generic_op. tt/prepared_tail.py + tt/perf_prepared_all.py (MOE_BLOCK_SRC=carried,
    PREPARED_ALL): deleted; PREPARED_ALL / TAIL_A2A_PREPARED / CKV_BFP4_PREPARED retired to their only value "off"
    (descriptions say so). ckv_bfp4 / bfp_round (fork): not shipped (INDEX_K_SOURCE=served: no k8 / _keys round;
    ROPE_CHAINS=on: no query round; WINDOW_KV_FORMAT=bf16_tiles: no window pack; POS_DYNAMIC=on: history packs via
    ckv_bfp4_rows): their `prepared` option is accepted and ignored (main's generic_op). The page_copy, lane_rows
    GluedRows, owned_gather, window_send, snapshot_send (3 forms), packed_glued GluedSend Python routes (`route =
    "python"`): deleted; each `_build` stays as the program's Python descriptor (Stamps._build takes the slot).
  - Proof that nothing on a gated path still uses the mechanism: ttnn.bringup.prepare_program / run_prepared are
    tombstones that raise (below), so any remaining call fails the gate's own units (single: determinism,
    cross_branch; packed: skip_positions, packed_walls (with stamps), no_rebuild).
- Hand port, not native_migrate (NATIVE_PORT_RULES, "if the tool cannot"; DS41-400): Stamps is a model class with a
  value slot and no op package; it is 1 kernel on 1 core, added as a 7th kind to the NC.7 hand-ported
  ttnn.chunk_program. No separate checkout made (nothing to remove).
- Removed: ttnn/ttnn/bringup/prepared_program's C++ op (prepared_program.cpp / .hpp, device/, nanobind, CMake, tests)
  and its registration in bringup_nanobind.cpp; the forks' test-only `generic/` pre-port copies (grouped_matmul,
  fp8_rows, pair_pool, block_select, ckv_bfp4, fabric_reduce_scatter). Left on purpose: (a) ttnn.bringup.prepare_program
  / run_prepared as tombstones that raise (ttnn/ttnn/bringup/__init__.py), because tests/fresh_common.PrepCount (the
  no-rebuild / skip / walls gates) and common/bringup/testing/fork_capture.py set them by name (DS41-431); they now
  count 0; (b) ttnn.bringup.prepared_program.generic_op = main's ttnn.generic_op, an import alias for modules outside
  this task's paths that import it at load: models/demos/deepseek_v3_d_p/tt/moe/tt_k3_token_split_moe.py (another
  model) and models/demos/moe_block/tt/tail_a2a.py.
- Now raise (outside the allowed paths or old probes, none on a shipped path; owner to retire): models/demos/moe_block
  fused_head / tail_engine / tail_a2a(prepared=True) (MOE_BLOCK_SRC=carried only); flat_routed_expert_ttnn
  tests/weighted_case.py, tests/microbench/test_gu_matmul_bench.py; tests/woa/test_woa_probe.py,
  tests/perf/test_ckv_rows_host.py. The NC.1-NC.7 op tests' reference side is gone: tests/native/test_native_lowbit.py,
  test_native_block_select.py, test_native_reduce_scatter.py, tests/woa/test_gmm_native_layer.py import the deleted
  `generic/` modules; test_native_sends.py / test_native_chunk_programs.py set `route = "python"`, which no class
  reads now (they would compare native with native). Their results stand in results/NC.*_layer.md; retire or
  re-point them (owner).
- generic_op (ttnn/cpp/ttnn/operations/generic, nanobind): prepared_program used only compute_program_descriptor_hash,
  which main has; no branch edit existed for it, so none was removed. Kept edits vs main (#63251 = 75f9b7ce8e8, after
  this branch's base d8954a394ca), each with why: results/P1.8_report.md "generic_op".
- Op test tests/native/test_native_p18.py (BATCH_SHARED, BATCH_LAYERS none; held mesh, 0 model loads, ~2 s): stamps
  (compute / gather core) and zero fill (snapshot slab bf16, fp8 rows uint8), mismatch / repeat / cache growth 0.
  Host a call: stamp native 16.7-20.8 us vs 43.2-43.6 prepared (route before) vs 66-90 plain generic_op; zero fill
  main's DRAMZeroFill.op 90-98 us vs 45 prepared (slot allocation only).
- Cores (rule 18, no matmul): stamp 1 core ((0, 0) or (12th column, 0)), as before; zero fill the whole grid (data
  movement), as on every box's default since P1.4.
- Rule 20, per-chunk values touched: the stamp's slot (a runtime arg of ttnn.chunk_program, rewritten on a cache hit;
  growth 0 over 16 new slots). ChipRows / LaneRows / TailSend / engram (off paths) now put their per-call values in
  runtime args of a descriptor through main's generic_op (key = structure; no rebuild of a program, a descriptor
  build on the host each call, off path). Nothing new on the host of the shipped paths.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.8 --spec $BRINGUP_SPEC --check`; op test:
  `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/native/test_native_p18.py"`; build:
  `cmake build_Release && cmake --build build --target install` (the bringup CMake globs its subfolders).
- Gate `gate P1.8 --check`: PASS (1140 s; 2 runner model loads): cross_branch 0 of 91 records differ from P1.7
  (bit-identical, as expected: the same programs), determinism 0.0, program builds after warm-up 0 on every path
  (serving, single8192, one4k / one1600, lanes 4x2k / 4x1600s / 2x3k / 6mix), walls all positive; the walls'
  profiled runs ran the native stamps. phase1_compare P1.7 -> P1.8 (device ms, slowest chip): single -1.9..+0.8, 4x2k
  -2.8..+1.4, 4x1792s -1.1..+0.4; its two flags are not this change: single p262144 +0.8 = experts 36.74 -> 37.38
  (untouched), 4x2k p1024000 +1.4 = history_gather 0.66 -> 3.54 (the pre-existing one-rung-a-run spike the owner
  queued after Phase 1). No `orchestrator measure`: ab_mode none and no switch can bring the removed mechanism back.
- pre-commit: clean on the changed files except check-models-do-not-import-tests, which fails on files this step did
  not touch (tests/test_expert_x_pieces.py, moe_block_main/tests/test_moe_block_models.py; repo-wide hook).

## P1.Z (fix attempt 1, 2026-12-01): Phase 1 final check + the prepared_program stub cleanup (OV-101)
- No gate unit had failed (the brief carried no log); the only change is OV-101: ttnn/ttnn/bringup/prepared_program
  (P1.8's alias-only stub: `generic_op` = `ttnn.generic_op`) deleted. Importers fixed in this step's paths:
  combine_rf/sparse_all_gather_2d.py (cache hit calls `ttnn.generic_op`, the same call as before), tests/native/
  test_native_p18.py (dead `python_prepared` zero-fill route: `_has_prepared()` was already False), tests/perf/
  test_core_audit.py (skip list). INDEX.md retired entry and the `__init__.py` tombstone messages point at INDEX.md.
- Kept: the `prepare_program` / `run_prepared` tombstones in ttnn/ttnn/bringup/__init__.py: test_no_rebuild /
  tests/fresh_common.PrepCount and common/bringup/testing/fork_capture.py wrap them.
- Left outside this step's paths (owner/overseer): models/demos/moe_block/tt/tail_a2a.py:35 and
  models/demos/deepseek_v3_d_p/tt/moe/tt_k3_token_split_moe.py:59 still import `ttnn.bringup.prepared_program` and
  now fail at import. Both are reached only from the carried block (MOE_BLOCK_SRC=carried; lazy imports in
  moe_block/moe_block.py), which already raised in `run_prepared` since P1.8 (moe_block/tt/fused_head.py:764). The
  shipped MOE_BLOCK_SRC=block (tt/moe_block_v2_adapter.py -> moe_block/tt/moe_block.py) imports neither. Fix: import
  `ttnn.generic_op` there.
- Gate `gate P1.Z --check`: PASS (1456 s, 7/7; 2 shared processes). Cross-branch vs mb_p9_8192 (model_bringup
  2d013d0477a): 0 of 91 differ (DS41-417: MM_TUNED256 on at 8192 on both). Determinism 0. 8192 reference: final
  hidden rel 0.139 / 0.135, top5 1.0. Packed fast tier isolation 0 diff, 0 builds in 22 serving calls. No rebuild:
  0 builds after warm-up on every path. phase1_compare P1.8 -> P1.Z (device ms, slowest chip): single -0.6..+2.1,
  4x2k -1.7..+1.4, 4x1792s -0.4..+0.4. No device program changed in this step, so the flagged rungs are run-to-run
  noise (single p1024000 +2.1 = attention / experts / residual sections all +0.3-0.9; 4x2k p51200 +1.4 = the
  history_gather spike P1.8 already noted).
- Rule 20: no per-chunk value touched.
- pre-commit: clean on the changed files except check-models-do-not-import-tests (repo-wide hook; fails on
  tests/test_expert_x_pieces.py and moe_block_main/tests/test_moe_block_models.py, not touched; as at P1.8).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate P1.Z --spec $BRINGUP_SPEC --check`.

## HG.1 (perf, attempt 1, 2026-12-01): section-time jitter (history_gather / indexer_keys spikes), measurement only
- Expected saving per chunk: 0 ms device, 0 ms host (tests-only step, no model change, no switch).
- Needs the full 21-layer model because the spikes are per (layer, chip) inside real ladder chunks at 131k-1M
  histories; the smoke uses the same load (resident runner) with JITTER_N=2 on two cells first.
- Test tests/perf/test_section_jitter.py (BATCH_SHARED, BATCH_LAYERS executed, BATCH_MAX_SEQ 1032192): cells
  lanes4x2k p131072 / p1024000 (ChunkDescriptor.packed), lanes4x1792s p786432 (GluedChunk), single8192 p524288
  (begin_chunk / layer, as test_skip_positions._point). Each of the N = 40 iterations: the real previous chunk, the
  timed chunk (wall), the previous chunk again, then a profiled chunk with history_gather.TRACE on (as the ladder's
  profiled run). One profiled run is discarded per cell because it builds the stamp programs. Layers are told apart by
  device-op ids recorded in run_chunk's on_layer, so the sections are booked per (section, layer, chip) from the raw
  rt records. Packed cells also read the gather_hide.LOG stamps (exposed gather ms per chip and region layer; the
  _region_exposed rule).
- Smoke first (JITTER_N=2-3 on 1-2 cells, the same resident load). It found a shadowed variable in analyse. Two gate
  runs (A without the stamp read, B final). 313 s device for the 4 cells.
- Result (DS41-432; results/HG.1_report.md): the rt history_gather spikes are frequent (18-30 % of profiled runs at
  786k-1M, max 3.8 ms) but they are booking (DS41-331): correlation with the wall is -0.3..+0.3, with the stamp
  exposure ~0, and the per-layer median is 0.001. One profiled run per rung (the ladder) draws a spike about 1 rung in
  4. indexer_keys: no spike in 320 runs. The real cost is the exposed gathers (stamps): 7.8 / 5.8 / 1.0 ms per chunk
  at 4x2k 1M / 4x1792s 786k / 4x2k 131k, mostly in the layer 1 / 5 / 2 / 9 / 3 regions (the layers that carry
  indexer_keys). Next step candidates are in the report, section 4.
- The profiled walls show 3-6 outliers of 360-400 ms per cell (host stalls with the profiler and stamps on). The
  unprofiled walls do not: max 106.5 / 137.3 / 130.5 / 102.9 ms.
- Rule 20: no per-chunk value touched (tests only). No `orchestrator measure`: ab_mode none, no switch.
- pre-commit: clean on the changed files except check-models-do-not-import-tests (repo-wide; untouched files, as at
  P1.Z).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate HG.1 --spec $BRINGUP_SPEC --check`; knobs
  JITTER_N / JITTER_MIN_N / JITTER_CELLS / JITTER_BUDGET_S / JITTER_RAW (default /tmp/hg1_section_jitter.json).

## GH.1 (perf, attempt 1, 2026-12-01): the exposed history gathers of a packed chunk (plan per region, then fix)
- Expected saving per chunk (written before measuring): device critical path -3 to -5 ms at 4x2k 1M / 4x1792s 786k
  (HG.1: 7.8 / 5.8 ms exposed, about half in the layer-1 region and the rest beside the index-key / top-k regions),
  -0.3 to -0.6 ms at 4x2k 131k (1.0 exposed); serial gathers moved to the table add back ~1/2.4 of the overrun they
  replace. Host: ~0 (planning only, once a chunk, < 0.1 ms).
- Needs the full 21-layer load because the plan spans every region of layers 0-20 at real 131k-1M slot histories
  (pieces, key sends, top-k / decode regions all depend on them); one resident load serves the probe and every A/B
  side (call-time switches through packed_common.switch, code reloaded in place).
- Measured first (tests/perf/test_gh1_gather_plan.py, one load): per region, the planned history and index-key send
  pieces next to the stamps. The exposed regions (attn 1 3.0 ms, attn 5 1.5, tails 2 0.9, attn 3 0.8, attn 9 0.9 at
  1M; attn 1 0.97 at 131k) are where owned_keys.Keys.make_plan laid the PB.KR key sends on top of a history plan that
  already filled the region's cover (DS41-433). The owned sends run at the alone rate beside the decodes / top-k too,
  so the "beside-DRAM 2x" premise of DS41-337 (high_bw_all_gather) does not apply to the PB.HG path.
- Change: setting GATHER_PLAN (letters; on = gather_hide.GATHER_PLAN_ON = "b"; off = before). b = one
  earliest-deadline plan for history and key pieces in the same per-region budget (gather_hide._long_plan
  place_joint; Keys.demand / use_plan); at short histories Keys.make_plan(spread=True). c = remainders serially at
  the reader instead of overrunning; a = decodes' cover 1.0x, block-select top-k 0.6 ms. The same bytes at the same
  rows (only when / beside what each piece is sent).
- A/B (two rounds, one load each, walls median of 12 / 16): b -0.3 / -0.2 (131k), -3.1 / -2.4 (1M), -2.9 / -2.8
  (786k) ms; bc / abc / ab within 0.5 ms of b; c alone 0 (an owned send serially costs what its overrun did). Default
  b. Stamped exposure 7.9 -> 4.2 (1M), 5.7 -> 3.4 (786k), 1.0 -> 0.4 (131k). What is left at 1M is source 2: ~10 ms
  of sends before layer 2 against ~7.4 ms of compute to hide them (next lever: layer 0 / 1 MoE as regions).
- (d) no: the column's 9 of 10 cores are the owned send's home + 4 x 2 link ports; the rate is the links'.
- Gotchas: a new setting is not in bringup/hooks.py batch_call_settings (outside this step's paths): a run that sets
  DS41_GATHER_PLAN in its environment needs its own load. In one load use packed_common.switch, as the probe does. The
  resident runner may drop a test helper module from sys.modules: import_module, then reload in a try.
- Rule 20: per-chunk values touched: the pieces' row ranges and their regions. They are host plan values that reach
  the device as the owned send's common value slots (tt/owned_gather.OwnedSend: one program a geometry), as before;
  no program-cache key gained a per-chunk value (probe: 0 program builds during every side's rounds).
- Re-run: report results/GH.1_report.md ("Re-run"); gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate
  GH.1 --spec $BRINGUP_SPEC --check`.

## C12.1 (perf, CPU only, 2026-12-01): the idle 12th column, sized from the kept profiles

- Expected (written before the analysis): matmul-only programs (column 11 idle, 110 cores on matmul) ~12-16 ms of a
  ~80-105 ms single 8192 chunk, position-independent (projections only); column-11-idle time including the capped
  fused ops (sparse_sdpa, rope, rms_norm, mhc_post with stats, top-k) ~35-40 ms. Movable CCL / data movement with no
  dependency on the matmul beside it: mainly the single request's serial history all-gather (the engram_rows section)
  plus the compressor's gathers and engram_kv's all_to_all: upper bound ~2 ms (139k) to ~6 ms (1M) device a chunk;
  packed: what GH.1 left exposed (~4.3 ms at 1M, ~0.5 at 131k). Host: 0 (no model change in this step).
- No device, no model load: everything comes from kept files (needs no full load: the question is answered by the
  per-op rows already recorded).
- Done: tests/perf/c12_idle_column.py classifies the newest kept per-op rows (X.8 single 8192 / X.7 single 5120,
  2026-11-19; none newer exist) by P1.6d's core map. Its MM rows take today's per-call times (QB.1 wq_b, WA.4 / 5
  wo_a, WB.1 wo_b). The other classes are scaled to P1.Z / P1.Zb's sections at 139264 / 1024000. Its candidates
  follow reference/ds41_ref.block_steps' dependencies, with the packed regions from results/GH.1_report.md.
  results/C12.1_report.md: MM 12.7 ms (8192), 10.0 (5120), 12.8 (4x2k); idle column 37.5-38.8 / 26.5 / 43.8-70.9;
  saving a chunk upper bound 4.3-8.8 ms, realistic 1.8-7.1 ms (table in the report).
- Versus the expectation: MM as expected (12.7). The single-request history gather at 1M (4.9 ms, DS41-434) is the
  largest movable item. Data movement on 10 cores (assumed 12x) pays little.
- Gotchas: the per-op rows predate P1.x, so their non-matmul shares are only scaled. The engram_rows split over the
  sources is assumed even. Per-candidate covers are allocated per layer first, then to history sources (no double
  counting). Run the unit test as plain Python functions or through the safe runner; it needs no device.
- Rule 20: no model change, no per-chunk value touched.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.deepseek_v41_flash_d_p.tests.perf.c12_idle_column --md /tmp/t.md`;
  gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate C12.1 --spec $BRINGUP_SPEC --check`.
- Gate (DS41-435): `gate C12.1 --check` FAILs as defined. The gate unlinks results/C12.1_*.md before
  `test -s results/C12.1_report.md` and restores it afterwards (F292 / F300). So the report text now lives in
  tests/perf/c12_report.md, and test_c12_idle_column.py::test_kept_profiles writes the report (as WA.5 does).
  Gate command that works: `scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_c12_idle_column.py && test -s <report>` (CPU only).

## GE.1 (perf, attempt 1, 2026-12-01): device-side gather engine for packed chunks (PACKED_GATHER_ENGINE)
- Expected saving per chunk (written before any code): after GH.1 (b) a 4x2k 1M chunk still exposes ~4.2 ms in the
  regions (each region's pieces planned to a 1.6 ms cover against 1.3-1.45 ms of compute: 0.14-0.8 ms past, ~20
  regions) plus ~1.1 ms of serial sends at the tables; 786k ~3.4 + 0; 131k ~0.4. An engine that stops at the compute's
  end (one quantum, ~0.05-0.1 ms past) and walks one table without a launch or a cross-chip start a piece turns the
  overruns into rows for the next region; what is left at a deadline runs then. The source-2 deficit at 1M (~10 ms of
  sends against ~7.4 ms of compute before layer 2, GH.1 section 1) stays. Expected: device critical path -1.5 to
  -2.5 ms at 786k / 1M, ~0 to -0.3 at 131k. Host: -(pieces - regions) launches of a 32-program op (~0.1-0.2 ms each)
  + one signal launch a region (~0.03 ms) + one table write a chunk (~0.05-0.1 ms): ~-1 ms at 1M, ~+0.3 at 131k.
- Needs the full 21-layer load for the A/B (the table spans every region of layers 0-20 at real 131k-1M slot
  histories); the engine's correctness and its placement bench first at op level on the resident runner's mesh (no
  model: synthetic history / key buffers of the real geometry, one deadline, short histories first).
- Built (design as built; results/GE.1_report.md): a new native C++ op `ttnn.bringup.gather_engine`
  (ttnn/ttnn/bringup/gather_engine_ttnn: engine = home core + one port core a fabric direction and link on column 11,
  the owned send's cores; signal = one core of the compute side writes the engine's control word). The host writes the
  chunk's piece table once (tt/gather_hide.Hide._e_init: per deadline source s in reader order H(s) history, K(s)
  decoded index keys, T(s) tails out of band; deadline slots 2k / 2k+1; ready bits for the packs and the decodes). One
  engine launch a gather-hide region (attention phases, decodes, top-k, tails), STOP written after the region's
  compute (+ its trailing packs); each core keeps its cursor in an L1 word across launches; receivers count pages a
  slot; the drain at s's first reader (before the owned key finish, else the table) sends what is left and waits for
  the slots' arrivals. PACKED_GATHER_ENGINE=on (default; off = GH.1's plan), GATHER_ENGINE_SKIP=est (a region launches
  the engine only while a host simulation of the walk has ready work), GATHER_ENGINE_QUANTUM_US=60,
  GATHER_ENGINE_BACKOFF=none, GATHER_ENGINE_PLACE=col11 (row0: bench only).
- Why not ONE launch a chunk (owner's design point 1): the MoE between the regions uses the whole grid (column 11
  too) and the fabric, and must not change (OV-103); a program on column 11 cannot stay resident across it, and a
  second fabric client beside the MoE's dispatch / combine is not safe. So: one launch a region, the walk resumes
  from the device cursors; no per-piece host launch.
- Kept from the owner's design: static deadline-sorted table built at chunk start from runtime data (a runtime-arg /
  device buffer; no program a layout); pacing on the device (STOP / BACK-OFF words; a started quantum completes); no
  lookahead past a deadline (strict table order: at 131k K(2) blocks H(8) until the decodes, DS41-439); every chip
  the same table, no consensus (pages counted at the receiver); bounded waits; payload <= 6208 B; smallest shape first
  (op test R 64, then 2176, then 8192 before the model).
- Placement (DS41-438): row 0 ~6 % faster alone, no better beside the top-k / DRAM pass, and the projections cannot
  run off (0, 0) (no matmul takes an offset grid); column 11 kept, no re-tune (MoE untouched). ge_region_types_measured
  = 2 (projections x row 0 not measurable): reported for the owner.
- Gotchas: a new nanobind source must skip the `ttnn` unity build (DS41-436). The resident runner keeps state after an
  aborted packed chunk (index-key buffer KeyError on the next run): use `submit --fresh`. A stamp program on the
  gather sub-device after the engine waits for the compute too (in-order dispatch, DS41-331): the bench takes the
  engine's rate beside from a STOP + timed drain. Quanta below ~60 us collapse the rate (DS41-437).
- Rule 20 (per-chunk values this change touches): the piece table (buffer addresses, row ranges, destination maps,
  ready bits, slots, quanta) is built on the host at the chunk's start and written into one load-time DRAM buffer
  (one host-to-device write a chunk; owner 2026-12-01's design); every launch's values (mode, generation, ready mask,
  upto, slot mask, tag, piece count, out-of-band piece) and the signal word are runtime args of one program a plan
  (no program key holds a per-chunk value; ge_program_builds 0 during the timed rounds). Cursors and counters are
  device L1 words (global semaphores, load time).
- Core map: engine 9 cores of column 11 ((11, 0) home, (11, 1..8) ports), no matmul; signal 1 core ((0, 0)), no
  matmul; the regions' compute on the 11 x 10 matmul grid (110 matmul cores at most at once, agent rule 18).
- Measured (gate A/B, one load, 10 walls / 4 stamped / 6 profiled runs a side; results/GE.1_report.md): exposed
  gathers off -> on 0.82 -> 0.74 (4x2k 131k), 2.85 -> 1.28 (4x2k 786k), 5.51 -> 2.40 (4x2k 1M), 3.48 -> 1.28 (4x1792s
  786k) ms; walls -0.78 / +0.86 / +1.61 / +0.17 ms gain; 0 of 21 layer outputs differ; 0 program builds. Versus the
  expectation (-1.5 to -2.5 ms device critical path at 786k / 1M): exposure -1.6 to -3.1 (better), walls -0.9 to
  -1.6 (in range); host as expected (~4.5 ms of engine calls at 1M, about what GH.1's ~25 owned-send launches cost).
- Gate (`gate GE.1 --check`, before the last diagnostic-only edit of the A/B test): every unit's thresholds ok except
  FAIL ge_compute_worse = 3 (need == 0): rt-profiled compute on - off +3.1 / +3.6 / +3.3 ms at 786k / 1M / 4x1792s;
  the device clock stamps of the same regions say ~+0.3 ms (attention phases 2-7 +3 %), a second load's 1M cell
  +0.62 ms (not "worse"); the on side's profiled runs spike (K-83 / DS41-331 booking of two sub-devices). And
  FAIL ge_region_types_measured = 2 (need >= 3): projections x row 0 cannot be measured (no matmul with an offset
  grid). Both for the owner (report sections 3, 4). Defaults kept on (brief: never revert on a failed test).
- Re-run: gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate GE.1 --spec $BRINGUP_SPEC --check`; the A/B
  alone: report "Re-run" (knobs GE_CELLS / GE_SIDES / GE_N / GE_STAMPED / GE_PROF / GE_SKIP_PLACE / GE_SKIP_MODEL);
  op level tests/packed/test_gather_engine_op.py (GE_ROWS / GE_PLACES / GE_TIME_ROWS).

## GE.1 (perf, attempt 2, 2026-12-01): the overseer's notes on attempt 1 (its engine and measurements kept)
- Expected (written before measuring): the engine's per-chunk host calls (~0.25 ms a region launched, ~2-4.5 ms a
  chunk) cost more than it hides where GH.1 exposes little: 131k measured -0.78 ms wall (attempt 1). A per-chunk choice
  by the chunk's longest segment history (GATHER_ENGINE_MIN_HIST, runtime data) keeps GH.1's plan below the break-even
  (expected between 262k and 524k: GH.1's exposed ~0.8 ms at 131k, ~2.9 at 786k): walls at and below it ~0 change
  (the same path), 786k / 1M as attempt 1 (+0.9 / +1.6 ms wall, -1.6 / -3.1 ms exposed). Device: the stamped compute
  of the regions +0.3-0.5 ms at 786k-1M (the engine sends beside more of the compute than GH.1's sized pieces).
- Needs the full 21-layer load (the A/B spans every region of layers 0-20 at real slot histories); one load on the
  resident runner for the decision run (131k / 262k / 524k, engine at every history vs off) and the gate's A/B.
- Decision run (one load, engine at EVERY history vs off, GATHER_ENGINE_MIN_HIST=0; 10 walls, 8 stamped a side): wall
  gain 131k -1.49, 262k -0.83, 524k +0.30 (noise) ms; exposed gain +0.11 / +0.66 / +1.05. With attempt 1's 786k
  +0.86 / 1M +1.61: GATHER_ENGINE_MIN_HIST = 655360 (the engine only for a chunk whose largest segment start is
  >= 640k; runtime data, the chunk header's). Both paths' programs at warm-up: runners/adapter.compile runs the glued
  kinds the engine takes once more under gather_engine.force(False) (GH.1's long plan at those histories).
- DS41-440 (found here): the first gate A/B lost wall at 786k / 1M (-0.43 / -1.44 ms) with exposure -1.6 / -3.0: in
  ~1/3 of the engine's runs region attn 6 took 6.5-9.7 ms on every chip (1.5 usual) and the later drains were empty.
  ENGRAM_ASYNC's worker uploads layer 14's rows at a random time; a host write's default stall group is every
  sub-device, so the queue waited until the engine had walked all its ready work. Fix: set_sub_device_stall_group(
  [SubDeviceId(0)]) after the engine region's sub-device load (GATHER_ENGINE_STALL=compute; the next load resets
  it). Safe: the engine never touches the engram rows (or any buffer a host write targets inside a region). After the
  fix (one load): 1M wall +0.41, 4x1792s 786k +1.18 ms; stamped compute on - off -1.0 / -0.8 ms, no spike.
- Overseer (2): ge_compute_worse from the stamps: the regions' compute spans (start to the end of the region's OWN
  steps: a new diagnostic stamp ``end_own`` before the history packs a region carries; the two plans put the packs in
  different regions, GH.1's sometimes in unstamped ones), summed over the regions both sides stamped, worst chip a
  run, median / p90 over 8 stamped runs. rt-profiled device ms kept as a diagnostic (GE_PROF 4).
- Overseer (3): cells 4x2k 262144 / 524288 added; ge_wall_worse recorded. Overseer (4): README '## How to call'.
- Rule 20 (attempt 2): the engine-or-GH.1 choice is a host decision from the chunk header's segment starts (no device
  value, no program key); the stall group is a host-side dispatch setting (no program).
- Re-run: the gate (`gate GE.1 --check`); the decision run: the A/B test with GE_CELLS=lanes4x2k_p131072,
  lanes4x2k_p262144,lanes4x2k_p524288 GE_SIDES=off:PACKED_GATHER_ENGINE=off,on:PACKED_GATHER_ENGINE=on+
  GATHER_ENGINE_MIN_HIST=0 GE_PROF=0 GE_SKIP_PLACE=1.
- Gate (`gate GE.1 --check`, 3rd run, after the DS41-440 fix and the ABBA / 20-round walls): PASS. A/B (one load):
  wall gain 786k +0.78, 1M +2.12, 4x1792s 786k +0.66 ms; exposed gain +1.55 / +3.22 / +2.27 ms; stamped compute on - off
  -0.88 / -0.56 / -0.60 ms; 131k / 262k / 524k run GH.1 on both sides (+0.44 / -0.58 / -0.27 ms, noise).
  ge_compute_worse 0, ge_wall_worse 0, ge_output_mismatch 0, ladder 4x2k 1M 65,016 / 4x1792s 1M 63,504 tok/s,
  no_rebuild all PASS. The 2nd gate run (10 rounds, off always first) flagged the same-path 262k cell at -1.44 ms:
  noise, hence the ABBA order.
- Core map unchanged from attempt 1 (engine 9 cores of column 11, no matmul; signal (0, 0); compute 11 x 10, <= 110
  matmul cores at once).
- Final check `orchestrator measure --task GE.1` (a second load, switch on): wall gain 786k +1.02, 1M +0.78, 4x1792s
  786k +0.31 ms; exposed gain +1.68 / +3.32 / +2.28; ge_compute_worse 0, ge_wall_worse 0, ge_output_mismatch 0; walls
  and no_rebuild rc 0.

## GS.1 (perf, attempt 1, 2026-12-01): GE.1's gather engine on single requests (SINGLE_GATHER_ENGINE)
- Expected saving per chunk (written before any code): today the single path's three KV-source history gathers
  (sources 2 / 8 / 14, 4-bit records, one high_bw_all_gather each) run serially at layer 1's engram wait: 0.95 ms
  (139k) / 4.89 ms (1M) at 8192, 0.90 / 4.50 at 5120 (C12.1). With the engine (column 11) walking a 3-piece table
  beside the attention phases (wq_b .. wo_b, ~1.2-1.4 ms a layer at 8192, ~0.8-0.9 at 5120) of layers 0-13 and a
  drain at each source's first reader (L2 / L8 / L14): source 2 has L0 + L1 (~2.6 ms at 8192) against ~2.7 ms of
  engine sends at 1M (the engine ~29 GB/s a chip, ~1.6x slower than the serial gather), sources 8 / 14 have 6 phases
  each. Device critical path: -3.5 to -4.5 ms at 1M (8192), -3 to -4 (5120), ~-0.5 to -0.9 at 139k. Host: + ~0.25 ms
  a launched region (sub-device load / clear, launch, STOP signal) + ~0.1 ms a drain + one table write: ~+1.5-2.5 ms at
  1M (est-skip: ~6-8 regions), ~+0.8 ms at 139k (3 regions). The 1M chunk is device-bound (wall gain ~-2 to -4 ms);
  the 139k 8192 chunk has ~10 ms of exposed host time, so the host cost shows there: expect ~0 or a loss at 139k, hence
  a per-chunk threshold by the chunk's history (runtime data, as GE.1's GATHER_ENGINE_MIN_HIST) decided by measurement.
- Needs the full 21-layer load (DECODER_SKIP=decode) because the engine's table spans sources 2 / 8 / 14 whose readers
  are layers 2 / 8 / 14, the regions are layers 0-13's attention phases, and bit-identity is checked on every layer's
  output at real 139k-1M histories; the resident runner's one load serves the smoke (one position, 1-2 rounds) and every
  A/B side (call-time switch). The 5120 chunk needs a second load (the window tables are built for the load's chunk).
- Built (results/GS.1_report.md):
  - tt/single_gather.py: SingleEngine. One table a chunk, one piece a source. Regions: the attention phase of every
    executed layer (tt/attention.py, tt/sparse_attention.py `single_gather.phase`) and the first engram wait
    (`idle`). Drains in history_gather.gather (`before_read`); leftovers drained at the next begin_chunk (`finish`).
  - Hooks in tt/model.py: `_sg_start`, begin in take_engram_rows (SINGLE_GATHER_AT=engram) or in _layer (layer0).
  - Warm-up in runners/adapter.compile: force("all") / force(False).
  - Settings SINGLE_GATHER_ENGINE / _MCAST / _AT / _IDLE / _COVER_MS / _ENGINE_MIN_HIST / _MIN_CHUNK.
  - New op option F_MCAST in gather_engine_ttnn (engine_port.cpp, engine_common.hpp; kernel only, the flag off = GE.1).
- First model run (unicast, begin at layer 0): bit-identical but no gain. 1M exposed 3.78 -> 3.79 ms, wall -3 ms. The
  engine's unicasts run at 31 MB/ms a chip vs 140 for the serial high_bw_all_gather (DS41-441). So F_MCAST: 60 MB/ms,
  byte-exact (tests/test_single_gather_op.py, three chunks in a row, so the arrival counters return to 0).
- Begun at layer 0 the table + pack sit on the host before any device work: -3 to -5 ms wall at 1M. Begun at the
  first engram wait with a region around it: +0.95 / +2.00 ms (DS41-442).
- A/B (one load a chunk size, the engine at every rung): device +0.5 to +1.3 ms at 524k-1M, exposed -0.3 to -1.5 ms,
  0 of 21 layers differ everywhere. Walls gain only at 8192 1M (+2.00). Elsewhere -0.57 to -3.08: the engine's host
  work (~2.5-4.5 ms a chunk; ~0.3 ms a region) on a chunk with ~8 ms of host slack (wall - device). Default
  (owner: on only where walls and device drop): SINGLE_GATHER_ENGINE_MIN_HIST=917504 and SINGLE_GATHER_MIN_CHUNK=8192.
  Every 5120 chunk and every 8192 chunk below 896k runs the serial path as before.
- Gotchas:
  - A new setting is not in bringup/hooks.py batch_call_settings: in one load switch it through packed_common.switch
    (the A/B's GS_SIDES).
  - A settings.py or kernel change restarts the resident runner's process (a model reload, ~3 min).
  - The A/B's stamps book an idle region's host wait as "packs" (end_own -> end_compute): the walls are what count.
  - The table build at the engram wait competes for the GIL with the engram worker: 0.25-0.3 ms alone, up to 1.7 ms
    contended.
- Rule 20 (per-chunk values this change touches):
  - The piece table: buffer addresses, h, slots, quanta, the multicast flag. Built on the host at the chunk's begin
    from runtime data (the start), one host-to-device write into the engine's load-time table buffer.
  - The launch values: mode, generation, ready mask, upto, slot mask, tag. Runtime args of one program a plan.
  - Which phases launch the engine, and the engine-or-serial choice (start >= MIN_HIST, the load's chunk). Host
    decisions on runtime data; both paths are warmed at startup.
  - No program key holds a per-chunk value: gs_program_builds 0 in every timed round.
- Core map: engine 9 cores of column 11 ((11, 0) home, (11, 1..8) ports), no matmul; signal (0, 0), no matmul; the
  attention phase on 11 x 10, at most 110 matmul cores at once (rule 18).
- Re-run: report section 5; gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate GS.1 --spec $BRINGUP_SPEC
  --check`.
- Op regression with F_MCAST off (bringup-fork-op skill section 3): GE.1's tests/packed/test_gather_engine_op.py
  passes on the new kernel (col11). Engine drain 2.751 ms at R 8192, the recorded 2.75 ms; byte-equal to the owned
  send. Also fixed the op's tests/unit/test_gather_engine.py: `parents[5]` resolved <repo>/ttnn, so GE.1's unit
  test could not be collected from the op's folder; now `parents[6]`.
- Engine-forced cross-branch on this branch (DS41_SINGLE_GATHER_ENGINE_MIN_HIST=0 DS41_SINGLE_GATHER_MIN_CHUNK=0,
  bt_gs1_8192_engine vs final_bt_8192; 40 layers, DECODER_SKIP=off, four KV sources): 0 of 91 entries differ.
- model_bringup: done in a worktree at /scratch/$USER/gs1/tt-metal; committed 9bc9342fefc on dnijemcevic/model_bringup
  (not pushed); worktree removed.
  - The op, F_MCAST, the Engine wrapper, single_gather (with its own Split), the cores.py region parts, the model
    hooks and the settings, ported as files (model_bringup has no gather_hide / owned_gather / packed path).
  - Built with build_metal.sh -c (about 25 min).
  - Its cross_branch 5120: mb_gs1_5120 vs mb_p9_5120 0 of 91; the engine forced, mb_gs1_5120_engine 0 of 91.
  - Its 5120 ladder at 51200 .. 1M: PASS, walls 64.6 .. 78.8 ms vs MB.P9 64.4 .. 78.0. The same serial path at 5120;
    the differences are run-to-run.
  - Its op test: the same rates as here.
  - Gotchas: worktree submodules need `git -c protocol.file.allow=always submodule update --init --recursive`. Run it
    with `PYTHONPATH=$W:$W/ttnn TT_METAL_HOME=$W BRINGUP_SPEC=$W/...spec.yaml` (the python env's ttnn points at this
    checkout). Its safe runner waits for this checkout's resident runner until that is told to `yield`.
- Gate (`gate GS.1 --check`, after the last code edit and the hooks): PASS.
  - cross_branch_mismatch_8192 0 of 91, repeat 0.
  - steady_tok_s 88.8k (51200) .. 72.6k (1M; device 101.93 ms vs P1.Z 104.02).
  - no_rebuild_pass_single8192 1, 0 builds; determinism 0.
- `orchestrator measure --task GS.1`: stopped at "paused before A/B on" (rc 4: the run is paused; `resume` is the
  orchestrator's). Not forced: the gate ran the same units on this code.
- pre-commit: clean on the changed files except check-models-do-not-import-tests (repo-wide; untouched files, as at
  P1.Z).

## IX.1 (perf, attempt 1, 2026-12-01): index first, then gather only what is needed (layer 2), steps 1-2 only
- Expected saving per chunk (written before any device work, from GE.1's report): at most the source-2 drains at
  layer 2's deadline, ~2.0 ms device at 4x2k 1M and <= 1.3 at 786k, ~0 below 655k (GE.1 off, GH.1's exposure there is
  key pieces). Minus a serial fetch after layer 2's top-k (union rows / send rate) and a request exchange (~0.1-0.2 ms),
  plus host: 1-2 more launches a chunk (~0.3-0.6 ms, OV-110). Decide from steps 1-2 before building anything.
- Step 1 (CPU, no device, no model: the golden's top-k answers it): tests/perf/ix1_union_study.py on the s56320
  golden's topk_idx (layers 2 / 8 / 14, 28k-row histories), power-law fit U = c H^a per 256-query block, scaled to
  131k-512k rows. Layer 2, per chip at 1M: 6.0-7.5 % of the history (bounds 1.6-29.5 %); per 8-chip segment 31 %; the
  newest 27 % of the history (where GE.1's un-arrived remainder is: owners send local rows in global order) 15 %.
  Layer 8: 12-13.5 % (segment 54 %); layer 14: 5.5-6 % (31 %). Strong clustering (a = 0.45-0.61).
- Step 2 (mesh only, resident runner, 0 opens; no full load needed: the rate is a property of the fabric send, not of
  the model): tests/perf/test_ix1_send_rate.py, the gather engine with K (pages a packet) forced to 1 = an index-driven
  send's per-row cost. K = 1: 8.4 k rows/ms a chip (2.7 GB/s); K = max: 99.7 k (31.9 GB/s); K = 2 / 4: 16.2 k / 28.4 k
  rows/ms (a 4-chunk scatter-write ceiling). Packet-rate bound (DS41-443). Beside top-k / matmul stand-ins: same rate,
  compute +2.1-2.6 %.
- Decision: (A) / (B) NOT built. The specified send (selected rows one a packet to their table rows) needs 3.7-4.6 ms
  at 1M for (A) and 2.5-3.4 ms for (B), against ~2.0 ms removable: a loss at every rung. A 4-chunk scatter write would
  at best be +0.5-1.1 ms at 1M (inside the ~1 ms wall noise), ~0 at 786k. Only compaction (rows packed into full
  payloads into a compact staging table + an on-device id remap for sparse_sdpa of layers 2-7; three new native ops)
  predicts +1.3-1.6 ms device at 1M / +0.6-0.8 at 786k: sized in results/IX.1_report.md section 3 for the owner.
- No model code, setting or switch changed; no orchestrator A/B (ab_mode none; nothing to switch). Rule 20: no
  per-chunk value touched (tests only).
- Gotchas: the s56320 golden's topk_idx_cache_layer_{2,8,14} hold every position's selection ([56320, 512], ratio-2
  compressed rows, -1 = none): enough for union studies without running anything. The engine's piece words can be
  edited after Engine.piece (w[W_K]) for rate probes; outputs stay byte-equal for every K.
- Re-run: report section 4; gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate IX.1 --spec $BRINGUP_SPEC
  --check`.
- Gate (`gate IX.1 --check`, after the hooks): PASS (cross_branch_mismatch_8192 0, no_rebuild all 1 / 0 builds, determinism 0). `orchestrator measure --task IX.1` not run: ab_mode none and no switch (nothing built).

## GZ.1 (perf, attempt 1, 2026-12-01): packed exposed gathers toward zero (per-consumer deadlines, score window, lookahead)
- Expected saving per chunk (written before any code, from GE.1's raw A/B /tmp/ge1_engine_ab.json, 4x2k 1M on side):
  exposed 2.53 ms = regions 0.58 + drains at the key readers L2 1.07 / L8 0.29 / L14 0.50 (+ key finishes ~0.1-0.3).
  The drains are H(s) + K(s) sent in one slot before the indexer score although H(s) is read only by sparse_sdpa
  after the score + top-k. Per-consumer slots (K(s) drained before the score, H(s) / T(s) before sparse_sdpa), the
  score as an engine region (ms-scale at 1M a source layer) and OV-108's lookahead (the next READY piece when the
  head is not ready) should take the L2 drain to the K(2) remainder only (~0.3-0.7 ms) and the L8 / L14 drains to
  ~0: exposed 2.5 -> ~1.0-1.5 ms at 1M, ~1.3 -> ~0.6-0.9 at 786k; walls -0.5 to -1.2 ms at 786k-1M. Host: +1 region
  a source layer (the score: ~0.3 ms) and +1 drain a source (~0.1 ms) minus regions the est-skip then skips:
  ~+0.5 to +1 ms host a chunk at 1M (OV-110: measured next to the walls). Below 640k nothing changes (GH.1's path).
- Needs the full 21-layer load for the A/B (deadlines at layers 2 / 8 / 14 of real 786k-1M slot histories); the
  kernel change (per-piece progress, lookahead) is checked first at op level on the runner's mesh
  (tests/packed/test_gather_engine_op.py, no model).
- Result (stamped medians, ABBA, one load; results/GZ.1_report.md): 786k-1M exposure 1.33-2.70 -> 0.63-0.71 ms,
  walls -1.9..-2.7 ms, every drain 0.014 ms, 0 of 21 layers differ, 0 builds, host enqueue flat (OV-110). Each switch
  pays alone at 1M (exposure): ORDER 0.80, LOOKAHEAD 0.98, SCORE 1.63, KEYS_EARLY 1.06 ms. GATHER_ENGINE_MIN_HIST
  655360 -> 393216 (engine + GZ.1 beats GH.1's plan at 393k / 524k: walls +0.2..+1.8; 262k -0.3 / -0.4: stays GH.1).
  Rejected: GATHER_ENGINE_QUANTUM_US 30 (rate halves: h14 drains 5-6.5 ms).
- Decisions: (c) the first source's sends from the chunk's first op not done: h2 slack +6 ms after (a)/(b)/(d), k2 is
  readiness-bound, and host work before layer 0 lands on the wall (DS41-442). K(2)'s readiness fixed instead by
  KEYS_EARLY (decodes source by source + a device ready word, Engine.ready_bits).
- Gotchas: DS41-445 (a walk that spins on the ready word hung once: the walk now ends when nothing is selectable).
  The A/B test's monkeypatched `_e_region` must pass new kwargs through (`dyn`), or the first dyn region raises.
  stock ttnn ops: none added (ring_indexer_score_dsa unchanged, only wrapped in a region).
- Rule 20, per-chunk values this change touches and how they reach the device: piece table (row ranges, slots, ready
  bits, deadline order; from the chunk header's segment layout) -> one host write of the DRAM table a chunk (as
  GE.1); launch values (gen, ready mask, upto, slot mask, look / dyn, progress page base) -> runtime args of the
  native gather_engine op; ready word ((gen << 8) | bits) -> runtime arg of the one-core signal program (rplan);
  progress pages -> zeroed by the same table write. No op attribute depends on the chunk; the score's program is the
  same in and out of a region (score_config(gathered=True) skips the in-region grid change). 0 builds measured.
- Re-run: see results/GZ.1_report.md "Re-run" (test_gather_engine_ab.py with GE_SIDES off/on) and
  `python -m models.demos.deepseek_v41_flash_d_p.tests.perf.gz1_feasibility <GE_RAW json> --md out.md`.

## PK8.1 (perf, attempt 1, 2026-12-02): 8 requests a packed chunk (PACKED_SEGS_MAX 8; 6 = before)
- Expected per chunk (written before any device run), 8 x 1024 vs 4 x 2048 at the same history, the same 8192 rows:
  device ~+0.5 to +1.5 ms (the row-local work is the same; each chip still receives ONE segment's history a source, so
  the gather bytes a chip are the same; what grows is per segment: 8 snapshot sets in the one multi program, 8 served
  writes, 8 decoded index-key sets (half the rows each), the derive's 8 entries); host ~+1.5 to +4 ms (OV-110: the
  engram job is one C++ call a segment, +0.6 ms a segment on the worker, DS41-410; more gather-engine pieces, ~2 x the
  per-segment Python of the packed call), so walls +1 to +4 ms (tok/s -1 to -4 %). 4 x 2048 itself: ~0 (the cap only
  sizes load-time buffers; the derive / glued ids / glued send programs take the 8-slot form, a few more scratch key
  shards and lanes in the ring indexer / sparse_sdpa calls). DRAM: ~+0.2 GiB a chip of index keys at 1M and +0.16 GiB
  a slot of served caches (P.32: 0.156 GiB a slot at 1M) over 4 segments; 8 expected to fit at 1M.
- Needs the full 21-layer load (the walls ladder at 51200 .. 1024000, both cases, in ONE load; DRAM at each rung in
  the same run) because the costs that move are the per-segment history gathers, the decoded keys and the served
  writes of real slot histories; correctness first on the cold no-rebuild (8-segment layouts) and the fast tier.
- Where the cap lives: tt/packed.GLUED_MAX (now PACKED_SEGS_MAX), packed_glued.GLUED_SEGS (carry blocks, ring slots,
  scratch tails / rings, key buffers, sdpa lanes), glued_derive.GLUED_SEGS / HDR_WORDS (32 -> 48 words: n + 4 x 8 = 33)
  / slot(), snapshot_send.MAX_SEGS (4 arrival counters a segment), owned_gather.NS, gather_engine.NS (piece words 43
  of 64 at 8), lane_rows.GMAXP (segments + 2), runners/adapter.compile's warm slots (min(GLUED_MAX, num_users)),
  packed_device.warm_glued_chunks (counts 1..8), history_gather's tail buffer (2 x GLUED_MAX stripes). And in two
  NATIVE ops outside this task's paths (ttnn/cpp/ttnn/operations/chunk_program: derive.cpp / glued_ids.cpp
  `NSEG = 6` and a 128-byte header read; ttnn/cpp/ttnn/operations/layer_send: glued_send.cpp `tail[6]`, accessors
  t0..t5): forked (agent rule 6) as ttnn.bringup.chunk_program / layer_send (chunk_program_ttnn, layer_send_ttnn), the
  cap a plan option (default 6 = the source's programs); the model calls the forks everywhere.
- Results (results/PK8.1_report.md): op tests at 8 (forks on the mesh): derive 50 layouts x 2 header sources, glued
  ids 50 layouts, glued send 2 runs (segments 6-7 active): 0 mismatches. Cold no-rebuild strict + lanes8x1k / lanes8mix:
  0 builds. Fast tier with an 8-segment 5th chunk: bit-exact vs alone after DS41-446 (an idle segment kept the slot's
  stale engram tails: begin_packed now calls note_tokens(ids[:0], run_end, run_end) for it). Ladder 8x1k vs 4x2k:
  walls +5 to +11 ms (tok/s -4 to -8 %), device +4 to +10 ms, exposed host flat (1/2/4/6/8 segments at 131k: 10.0 /
  12.0 / 12.9 / 13.5 / 13.0 ms). The expected saving above was too optimistic on device (+1.5 ms expected; measured
  ~+1.2 ms a segment at 131k, and at 1M attention +5.5 ms), right on host.
- DRAM: every history-long buffer is sized by the slot CAPACITY at the load, so the measured peak is the same at
  every rung (within 0.06 GiB); 8 slots at 1M capacity: 23.29 GiB a chip serving, 8.55 GiB free of 31.83; 4: 21.92 /
  9.91; 8 slots would reach the allocator at ~3.06M tokens a slot (weights 18.8 GiB fixed, +4.5 GiB per 1M). The walls'
  old projection (_Unloaded.bytes with the slot state) charged the served-cache tensor (one per config, every layer
  and slot) per layer and per slot since the engine-cache states: the ladder probe charges weights + history + served
  of the missing layers instead (test_packed_walls._ladder_dram_probe; _Unloaded unchanged for the cases).
- Gather hiding at 8 (test_gather_engine_ab, call-time sides, one load): the engine gains more than at 4 (786k +1.85
  ms, 1M +3.66 ms; 524k +0.34 ms over 20 rounds, a 10-round -1.75 was noise; 262k with MIN_HIST 0: +0.06): one
  default kept (engine on from 393216) for every segment count.
- Per-chunk values this change touches (rule 20): the chunk header's segment fields (n + slot / start / end / gws a
  segment, 8 now: 48 header words = 192 B after the W ids) ride in the engine's uint32 input [SP, 1, W + 48] that the
  server uploads; the derive kernel reads them on the device (HDR_BYTES a compile-time define, the same for every
  chunk) and derives every table (ids order, piece tables, lane rows, snapshot / served ranges); the glued ids / glued
  send / gather-engine programs take their per-segment entries from those device tables (8 slots always, unused ones
  inert); no per-chunk value enters a program key. Segment counts warmed: 1..8 (runtime.compile ->
  warm_glued_chunks; 8 needs a slot capacity >= 139712). An idle segment's engram tail is host state of its slot
  (note_tokens: the host engram path's own tail, as before).
- Core maps: unchanged by the forks (derive, glued ids, glued send: data movement only, the same cores as the source
  ops; no matmul core added).
- Re-run: `gate PK8.1 --spec .../galaxy_8x4-full/spec.yaml --check`; host vs segments: the walls test with
  LADDER_POS=131072,524288 LADDER_CASES=1x8k,2x4k,4x2k,6x1k3,8x1k; gather hiding at 8: test_gather_engine_ab with
  GE_CELLS=lanes8x1k_p262144,...,lanes8x1k_p1024000 (commands in the report).

## CL.1 (perf role, OWNER 2026-12-01: cleanup only, both branches; no behaviour change, no perf work)
- Expected saving per chunk: 0 ms device, 0 ms host (only code nobody runs is removed; the default path's modules move
  unchanged). The A/B can show only noise. No previous-behaviour switch: the removed paths are not selectable any more
  (MOE_IMPL / MOE_BLOCK_SRC keep only "block"), by the owner's order.
- Before any change: the default path's layer outputs recorded at the start commit fbdbe16a32d (tests/
  test_cl1_layer_identity.py CL1_ROLE=before; layers 0-24 = every block kind, one single 8192 chunk at history 40960
  + one glued 4 x 2048 packed chunk at histories 16k-40k with the packed gate's switches; 273 entries, repeat 0):
  /scratch/$USER/bringup/deepseek_v41_flash_d_p/cl1/dnijemcevic_model_bringup_batching_8192_before.json.
- Needs only layers 0-24 (every block kind, each a MoE layer), not the full model: the cleanup is bit-identity at
  layer level; the cross-branch unit is the only 40-layer load.
- What went: the flat MoE steps (tt/router.py, experts.py's TtExperts, weighted_combine.py, shared_expert.py,
  moe_add.py and their perf_* / tests), the carried block (models/demos/moe_block's Python ops, tt/moe_block_adapter.py,
  prepared_tail, se_engine3, tail_a2a), the main block (models/demos/moe_block_main, ttnn.bringup.moe_block_main,
  tt/moe_block_main_adapter.py), the combine_rf fork, deepseek_v3_d_p tt_k3_token_split_moe, and 13 settings
  (ROUTER_IMPL, COMBINE_ACC, COMBINE_PLANNER, EXPERTS_SUM, EXPERTS_LAYOUT, EXPERTS_PREFETCH, EXPERTS_PROGRAM_KEY,
  EXPERTS_XG_PINNED, SE_PACK_PRECISE, MOE_TAIL, MESH_PROGRAMS, TAIL_A2A_PREPARED, PREPARED_ALL). MOE_IMPL, MOE_HEAD,
  MOE_BLOCK_SRC keep one value each. tt/MOE_BLOCK.md lists it all.
- Moved first, unchanged: `mesh_plan` / `route` -> tt/mesh_plan.py (owned_gather, packed_glued, engram_device,
  snapshot_send, tail_send, window_send, gather_engine); `persist_l1` -> flat_routed_expert_ttnn/persist_l1.py; the
  Ethernet / NoC maps matmul_reduce_scatter reads -> ttnn/ttnn/operations/matmul_reduce_scatter/eth_maps.py.
- Routed-weight cache (A)(b): on 8x4 bfp4_mse the block already reads its own `.moe_blk.d6c46dc980bc` files (the legacy
  key of pe43c82f09b5); the deleted main block's `.moe_main.79cf38c77b96` files are byte-identical, so they are read
  as an alias (`_MAIN_ALIAS` in tt/moe_block_v2_adapter.py, counted in ROUTED_CACHE_STATS). Nothing renamed (/data is
  read-only).
- Kept, other models import them: moe_ag (glm53 experts_ag), unified_routed_expert_ffn (glm53, gemma4_a4b, hy4, mimo,
  xing40), deepseek_v3_d_p tt/moe_block/flat_gather.py (kimi_k3 moe_block_ffn), and the stock edit moe_grouped_topk
  fp32_selection (glm53 tt/router.py:99; op check in test_cl1_layer_identity). Reverted to main d8954a394ca: generic_op
  (one-element io_tensors, ProgramSpec form, generic_op_spec_factory) and freeze_program_hashes. The toy ops call
  `ttnn.experimental.generic_op(io, spec, run_args)` with `run_args.tensor_args` (main #63251).
- Import-time work found by test_tree_imports: DS41-447 (study tools ran at import), DS41-448 (git grep option order),
  DS41-449 (main's generic_op needs >= 2 io tensors).
- Per-chunk values touched: none (no serving-path code changed; only imports moved and dead code removed).
- Batching identity after: 0 of 273 entries differ vs the start commit, repeat 0, routed-weight cache 25 hits / 0
  misses, topk op check 0 set mismatches, deterministic.
- model_bringup is done in a worktree (/scratch/$USER/cl1/tt-metal): its runs need PYTHONPATH=$WT:$WT/ttnn and
  TT_METAL_HOME=$WT (else the venv's editable ttnn loads this checkout's _ttnn.so), and the resident must be asked to
  yield (`python3 -I models/demos/common/bringup/resident.py yield`): the worktree's run_safe_pytest.sh does not see
  its holder.json. Wrapper: /scratch/$USER/cl1/mb_run.sh (logs host RAM per open to /scratch/$USER/cl1/mb_ram.log).
- Re-run: `gate CL.1 --spec .../galaxy_8x4-full/spec.yaml --check`; identity alone: `BRINGUP_CHUNK=8192
  DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/test_cl1_layer_identity.py` (through the resident).
- Gotcha: the gate runs one model load per gate (spec tests.one_load, F283). A unit that asks for another layer list
  fails with NeedsFreshProcess instead of getting a fresh process. test_cl1_layer_identity therefore loads the
  spec's full layer list (the model test_determinism / test_cross_branch hold) and runs layers 0-24 through it.
  run_once and run_chunk take the layer list, and DECODER_SKIP=decode does not depend on the decoder count (only
  exact's last_rows does). The batching baseline came from a 25-layer load and has the same entries. The
  model_bringup copy (0b09a80c16f) still loads 0-24: it ran there directly, not in a gate.

## FIX.46 (overseer): deep sweep import on the resident runner (CL.3)
- Symptom: CL.3's gate failed at import: `importlib.reload(_ft)` in tests/packed/test_packed_deep_sweep.py raised
  ImportError "module ...tests.packed.test_packed_fast_tier not in sys.modules". Cause (DS41-311): the resident
  runner's purge drops leaf modules from sys.modules but leaves the package attribute, so
  `from pkg import mod` hands back the stale module object, which `reload` refuses.
- Change (test-only, no model code): test_packed_deep_sweep.py and test_packed_fast_tier.py take their helper modules
  (isolation_common, test_packed_fast_tier) through `_fresh(mod)`: reload when `sys.modules[mod.__name__] is mod`,
  else `importlib.import_module(mod.__name__)` (the WA.4 pattern of tests/woa/test_wqb_offon.py). The resident
  runner's intent stays: each request takes this file's helpers, never an earlier request's.
- Re-run: `gate FIX.46 --spec .../galaxy_8x4-full/spec.yaml --check` (units FIX.46#test_determinism, CL.3).
- Second cause, found once the import worked: the gate's batch plan reads `BATCH_MAX_SEQ = <int>` from the file text
  (core/batch.py SEQ_MARK). The deep sweep wrote `BATCH_MAX_SEQ = _ft.BATCH_MAX_SEQ`, which the plan could not read,
  so it grouped CL.3 with test_determinism's load and F283 refused CL.3 (NeedsFreshProcess, "needs another model").
  Fix: the literal `BATCH_MAX_SEQ = 147456` plus an import-time assert that it equals test_packed_fast_tier's.
- Gate (FIX.46 --check): PASS, one load (40 layers, seq 147456, 146 s); determinism_max_abs_diff 0.0; CL.3 deep sweep
  484 segments vs alone: outputs 0 mismatches (max |diff| 0.0), served 0, acks 0, bystanders 0, fallback 0; builds
  after warm-up 0 in 183 serving calls; hide regions 221; sweep wall 1075 s (orders 48 chunks 459 s, fuzz 19 chunks 203 s).
- Per-chunk values: none touched (test-only change).

## PK8.2 (perf, attempt 1, 2026-12-02): the per-segment device cost of a packed chunk (8 x 1k toward 4 x 2k)
- Expected per chunk (written after the attribution profile, before the change): the glued window send's per-segment
  copies (attn_region: 3.06 ms 4 x 2k, 5.00 ms 8 x 1k at every rung) down to ~1.5-2 ms for both; device 8 x 1k
  ~-3 ms, 4 x 2k ~-1 ms; host 0 (the same one call a layer, 48 more values). Snapshot / served writes / decodes: not
  touched (below).
- Attribution (tests/perf/test_pk82_seg_profile.py, median of 3-5 rt-profiled runs, one load, 21 layers): 8 x 1k - 4 x
  2k at 131k: attn_region +1.94, ffn_residual +1.25 (the multi-segment snapshot send: each segment's 128-row served
  snapshot to every chip's slab, a served-cache layout), compressor +0.89 (per-segment served writes: calls double,
  update_padded_kv_cache 32 -> 64, ckv_bfp4_rows 12 -> 24), engram_rows +0.77 (the first engram wait's index-key
  decodes, one a segment's history: 12 -> 24 calls), attention +0.6, indexer +0.2. At 1M attention +5.1..5.7 also with
  PACKED_GATHER_ENGINE=off (DS41-452): the history decodes (unpack_fp8_rows ~7.5 ms in 24 calls) and packs run in
  gather-hide regions beside sparse_sdpa and are booked there (K-83); their work is per history (8 x 1M vs 4 x 1M),
  not the lanes. sparse_sdpa itself: one call a layer with 8 lane tensors for both layouts (lbufs padded to
  GLUED_SEGS), per-chip time flat across chips.
- The glued send (DS41-451): one program a chip, its values common to all chips. RISCV_0 copied every active
  segment's 128-row carry into every chip's region; RISCV_1 copied every segment's ring pieces (its last <= 192 rows,
  named by the OWNER chip's local rows) on every chip. Op bench (test_pk82_glued_send_bench, slowest chip a call):
  pieces dominate, 0.033 ms + ~0.024 a segment slot; 8 carries + 8 pieces 0.228 ms. A carry-only filter (first try)
  moved nothing in the model (3.18 ms = 3.18): the pieces were the cost.
- Change: GLUED_CARRY_CHIPS (tt/settings.py, call-time, default on): GluedGeo.carry_chips() (a slot's chip range =
  the chips of its first min(rows, 128) rows: every carry-block read of region_lists, checked on CPU for 8x4 / 4x4 /
  2x4 / 2x2) and each ring piece's owner chip (the 4th value of _write_own_glued's pieces) ride as per-call values of
  the layer_send fork's glued kind with plan const 11 = 1 (option GLUED_CHIP_FILTER: a chip copies a carry only in its
  range and a piece only if it owns it). off = the plan without the const (the program before). Op bench: 8 + 8 0.228
  -> 0.061 ms a call; test_glued_ops run 2 (ranges, owners, every-chip pieces): 0 chips differ.
- Model, one load, switch off -> on (median of 10 walls; device: median of 3 rt-profiled runs):
  | rung | 4x2k wall | 8x1k wall | 4x2k device | 8x1k device | 8x1k - 4x2k wall / device |
  |---|---|---|---|---|---|
  | 131072 | 100.3 -> 98.9 | 105.6 -> 102.9 | 89.73 -> 87.62 | 94.79 -> 91.13 | +5.3 / +5.1 -> +4.0 / +3.5 |
  | 524288 | 110.2 -> 108.8 | 116.8 -> 114.0 | 104.23 -> 102.01 | 104.79 -> 101.19 | +6.6 / +0.6 -> +5.2 / -0.8 |
  | 1024000 | 121.3 -> 121.4 | 134.5 -> 130.1 | 110.12 -> 108.59 | 121.67 -> 117.17 | +13.2 / +11.6 -> +8.7 / +8.6 |
  attn_region 4x2k 3.06 -> 1.70-1.79, 8x1k 5.00 -> 1.75-1.80 ms. Bit-identical by construction (only blocks no window
  row or ring read takes are left unwritten): checked by the fast tier / cross branch / determinism units.
- Left (not in this step): the snapshot broadcast (+1.2 ms at 8: every chip's slab gets every segment's snapshot; a
  served layout), the per-segment served writes and history packs (+0.9: one update_padded_kv_cache / ckv_bfp4_rows
  a segment; a multi-target fork call would batch them), the decodes (per history: inherent at the same rows).
- Per-chunk values this change touches (rule 20): the chip range of each segment slot and each ring piece's owner
  chip, derived on the host from the chunk's segment layout (as the carry pages / rotations and ring pieces already
  were) and written as runtime values of the cached layer_send program (never in its key: one plan a mode, built at
  warm-up); no new program per layout (test_no_rebuild).
- Core map: unchanged (the glued send: core (0, 0) a chip, RISCV_0 / RISCV_1 data movement; no matmul core).
- OV-111: ttnn/ttnn/bringup/flat_routed_expert_ttnn/persist_l1.py takes `configure(small=False, sem_slots=48)`, no
  environment read (defaults unchanged; no caller sets them).
- Re-run: `gate PK8.2 --spec .../galaxy_8x4-full/spec.yaml --check`; attribution / A/B: `<the gate's packed switches>
  PK82_POS=131072,524288,1024000 PK82_SIDES=off:GLUED_CARRY_CHIPS=off,on:GLUED_CARRY_CHIPS=on scripts/run_safe_pytest.sh
  --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_pk82_seg_profile.py`; op level:
  `BRINGUP_CHUNK=8192 ... tests/packed/test_glued_ops.py` and `test_pk82_seg_profile.py::test_pk82_glued_send_bench`.
- Gotcha: bringup/hooks.py (batch_call_settings / batch_call_apply) is outside this task's paths, so GLUED_CARRY_CHIPS
  is not listed there: tests switch it with packed_common.switch (snapshot too); an A/B by environment needs the
  orchestrator to treat it as load-time or the hook list extended.

## IX.2 (perf, attempt 1, 2026-12-02): index first, then a bulk fetch of only the selected history rows (PACKED_SELECTIVE_FETCH)
- Expected saving per chunk (written before any code, from IX.1 / GZ.1's reports): after GZ.1 a packed chunk at
  786k-1M exposes only 0.6-0.7 ms of gathers (drains at their 0.014 ms floor), so IX.1's "+1.3-1.6 ms at 1M" (sized
  against GE.1's 2.0 ms drains) no longer applies. What the change removes: source 2's history H(2) and tails T(2)
  from the engine (4.2-5.5 ms of sends a chip at 786k-1M, 81 MB a chip at 1M, hidden today; the tails part of the
  ~0.3 ms serial exposure), which frees the engine for H(8) / H(14) and the DRAM / NoC the sends share with the
  compute. What it adds, serially between layer 2's top-k and its sparse_sdpa: one launch (request bitmaps from the
  top-k on ~32 cores, exchange, each owner's selected records packed 19 a packet per destination, id remap; ~35k of
  512k rows a chip at 1M): ~0.25-0.45 ms device at 1M, ~0.1-0.2 at 262k; host +1 launch (~0.05-0.1 ms). Expected:
  device -0.3 to +0.4 ms (gain) at 786k-1M, a small loss (-0.1 to -0.3 ms) at 262k-524k (nothing exposed to remove
  there); host ~+0.1 ms a chunk. So the default is expected per case (runtime choice by the chunk's longest history).
- Iteration (before any full load): the op was developed and checked at op level on the runner's mesh only
  (tests/packed/test_selective_fetch_op.py, no model; 4 slab sizes x 3 chunks, every chip, 0 wrong). Needs the full
  21-layer load for the model A/B because the switch changes layers 2-7's history at real 262k-1M slot histories and
  the bit-identity check covers every layer's output: one load (test_gather_engine_ab with GE_SIDES / GE_KINDS) for
  the smoke + the decision run.
- Built: `ttnn.bringup.gather_engine` kind SELECT (native C++; gather_engine_ttnn/device/kernels/select_*.cpp; the
  engine / signal kinds unchanged), tt/selective_fetch.py (`Select`, one plan a geometry), gather_hide.Hide (a
  selective source has no H / T piece: its tails are packed into the same record locs; `fetch`), packed_glued
  (`_sel_rows`: one fetch a source after `_topk_rows`, memoized for the enc_reuse layers 3-7). Switches (tt/settings.py,
  call time): PACKED_SELECTIVE_FETCH (default on = source 2; off = the old gather-all path; "2,8" / all),
  SELECTIVE_FETCH_MIN_HIST (0). Applies on the gather engine's path only (longest history >= 393216).
- Deviation: the source's records are still packed whole (the packs hidden in the engine regions, as before); only
  the sends are selective. An owner-side pack of only the selected rows would run serially after the top-k.
- Measured (one load, ABBA, steady + resumed, 4x2k / 4x1792s / 8x1k at 262k-1M; results/IX.2_report.md): 0 of 21
  layers differ in 24 / 24 cell-kinds, 0 builds; walls neutral (case means 524k-1M +0.36 / -0.08 / -0.26 ms, none
  beyond its p10-p90); exposure -0.1..-0.25 ms, stamped region compute +0.2..+0.7 ms (the serial launch); host flat.
  Sources 8 / 14 too ("all"): -2.6 ms walls (serial launches for sends already hidden): not shipped.
- Op (R 8192, 18.8k rows a chip): 0.75 ms back to back vs 2.56 ms whole-history drain; phase split (IX2_DIAG):
  skeleton 0.13, merge 0.14, remap 0.02, record reads 0.26 (issue-bound on the busiest direction's ports), sends 0.14.
  DS41-453 (header pool 8 a RISC: the first launch hung), DS41-454 (ctz / popcount / runtime div are library calls:
  0.80 -> 0.75 ms).
- Decision: shipped on (source 2): bit-identical, no case loses beyond noise, the knob SELECTIVE_FETCH_MIN_HIST is
  the runtime per-case choice. Next lever (report section 4): the port reads on the second RISC / idle cores reading
  for the busy ports; then sources 8 / 14.
- Per-chunk values this change touches (rule 20): the generation, R and its reciprocal, the chip -> segment map and
  every segment's record-buffer addresses and A / B split h: runtime common args of the one cached SELECT program a
  (mesh, top-k shape, request page) plan; the top-k ids, history buffer and scratch: io tensors (addresses patched).
  The requests, ranks and remapped ids are computed on the device. No host table, no host transfer, no program key
  holds a per-chunk value (test_no_rebuild; the A/B counted 0 builds over every cell).
- Core map (SELECT, per chip): home core + 8 port cores = the engine's column 11 cores (data movement, fabric
  senders on the ports); 32 worker cores at rows 0-2, columns 0-10 (data movement only). No matmul core (rule 18).
- Gotchas: kernels are read from build_Release/libexec: `cmake --build build --target install` after a kernel edit
  (the resident runner restarts on kernel / .so changes). test_gather_engine_ab's GE_KINDS=steady,resumed is new
  (OV-115); `_summary` keys the sides by SIDES (off / on names).
- Re-run: gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate IX.2 --spec $BRINGUP_SPEC --check`; op and
  A/B: results/IX.2_report.md section 5.
- Gate (`gate IX.2 --check`, after the hooks): PASS (cross_branch_mismatch_8192 0 of 91 compared, repeat 0;
  determinism 0; no_rebuild every case 1 / 0 builds after warm-up; ladder tok/s > 0 at every rung, e.g. 4x2k 1M
  67,647, 8x1k 1M 63,113). `orchestrator measure --task IX.2`: test_no_rebuild rc 0 (reused), test_packed_walls rc 0.

## ST.1 (perf role, test only, 2026-12-02): stateless gate test for the bounded-replay path
- Expected saving per chunk: none, device 0 ms / host 0 ms (test only; no model code, no default changed: OWNER
  2026-12-02, stateless is not the default).
- Full load: needs the gate's one 40-layer load (8192, BATCH_MAX_SEQ 147456) because the identity cases run the serving
  entry (runtime.compile's packed warm-up needs the slots' capacity, DS41-372) and part (2) needs every layer for
  final_hidden / top-5; all of it through the resident runner (one load).
- Did: tests/test_stateless.py (test only). test_stateless: on the serving entry (isolation_common.Bench, runtime +
  engine KV, DECODER_SKIP=decode) R's 3 chunks on the replay path ([P-128, P-128+L), gws P, the 3 engram tail ids fed by
  note_tokens) in worlds intact / other (a prefix-hit request Q in R's slot between chunks) / wiped (Q, then the slot's
  state freed + rebuilt and every device carry (ring, pin, rtail, tail buffer) scrambled); every computed layer output
  and served record compared. Negative controls (stateless_control_*): no tail ids, and the steady path with Q between.
  test_replay_accuracy: golden state at 51200, one replay chunk [51072, 59264) gws 51200, every layer (decode mode, last
  not given; the test holds layer 20's history-gather buffer, which decode mode drops), drift-last limits.
- Results (results/ST.1_report.md): mismatch 0 in all 6 (case, world) cells (1680 / 840 / 210 compared); controls fire
  (8x1k 976 / 992 of 1680, single 120 / 124 of 210); replay accuracy err_final_hidden 0.1554 (limit 0.2422; steady
  0.1345), top5 1.0, every layer <= 0.63 of its limit. DS41-455 (F1: the engram tail ids have no runtime input).
- Not run: model_bringup single 5120 (a 5120 load = a new resident process = a device open; leak 75.1 GB). Recommended
  inside CV.1 (report section 6).
- Gotchas: the resident submit refuses `-k` (use file::test); per-chunk values the test touches: none in model code
  (slot, start, end, gws reach the device as before through the adapter).
- Gate: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate ST.1 --spec $BRINGUP_SPEC --check`: PASS (1429 s).

## FIX.47 (overseer fix, OWNER 2026-12-02): IX.2 selective fetch removed
- What: exact code revert of 7fd694c2b9e: every non-record file it changed restored to 7fd694c2b9e^ (tt/gather_hide.py,
  tt/packed_glued.py, tt/settings.py, tests/perf/test_gather_engine_ab.py, gather_engine_ttnn device op / types /
  program factory / gather_engine.cpp / README.md, bringup INDEX.md, this model's repo_map.md); deleted tt/selective_fetch.py,
  tests/packed/test_selective_fetch_op.py, device/kernels/select_{common.hpp,home,port,worker}.cpp,
  gather_engine_ttnn/tests/unit/test_select.py. SELECT kind, PACKED_SELECTIVE_FETCH, SELECTIVE_FETCH_MIN_HIST gone.
  Kept: results/IX.2_report.md, the ledger, the CHANGELOG's IX.2 section (+ one removal entry), DS41-453/454 (now point
  at 7fd694c2b9e). `git diff 7fd694c2b9e^ -- tt tests gather_engine_ttnn INDEX.md` = ST.1's tests/test_stateless.py
  (added after IX.2, untouched) + the CHANGELOG lines only.
- Why: IX.2 neutral everywhere (every A/B cell inside its noise band, all three sources -2.6 ms) though the op is fast
  in isolation (bulk select 0.75 ms vs 2.56 ms drain of the whole history, ~7.5 % of a 1M slot's layer-2 rows): after
  GZ.1 the history send is hidden (DS41-456). Less to port when mainlining.
- Lost with the revert: test_gather_engine_ab.py's GE_KINDS=steady,resumed (OV-115) was added by IX.2; a later A/B on
  that harness must re-add the resumed side.
- Gotcha: the fork's CMakeLists globs device/kernels at configure time: after deleting kernels, `cmake build` before
  `cmake --build build --target install` (else install fails "cannot find select_common.hpp").
- Per-chunk values touched: none added; the restored path is the pre-IX.2 one (history sent ahead by the engine).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate FIX.47 --spec $BRINGUP_SPEC --check`.
- Gate `FIX.47 --check`: PASS (1268 s, 1 device open, 1 model load). Walls (tok/s, steady) after vs IX.2: 4x2k 131k
  79380 / 80789, 1M 67148 / 67647; 8x1k 131k 76920 / 75572, 1M 62919 / 63113; 4x1792s 131k 81351 / 80630, 1M 65799 /
  66494: within noise, as IX.2's A/B said. no_rebuild 1, builds after warm-up 0, determinism 0.

## CV.1 (perf role, measurement only, OWNER 2026-12-02): convergence check before model_bringup is reset to this branch
- Expected saving per chunk (perf_guide): none, device 0 ms and host 0 ms: no model change (the brief: measurement and
  tests only; a single-path difference is reported with its code site, not fixed). No switch: nothing to keep selectable.
- Needs the full 40-layer model (the records hash every layer and every served record; the ladder is the deployment's
  5120 serving shape); one load a chunk size a branch: BT 8192 on the resident's held 8192 model, BT 5120 one load for
  the records + walls + gate units, MB one 5120 and one 8192 process in the worktree.
- Done (results/CV.1_report.md):
  - Records: tests/test_cross_branch.py got CROSS_SKIP=decode. It runs two chunks under decode, every chunk not-last:
    - a cap chunk: actual end 40 rows short, so the snapshot stops at decode's cap;
    - a 128-row encoder-replay chunk with global_write_start = PREFIX (a prefix hit).
    It records layers 0-19 and every served record, 140 entries. The default workload is unchanged.
  - tests/test_cv1_records.py (CPU): BT vs MB over bt_cv1_{5120,8192}{,_decode}. 0 of 462 entries differ, repeats 0.
    mb_cv1_8192 = mb_p9_8192 and mb_cv1_5120 = mb_cl1_5120 (the worktree reproduces MB).
  - Ladder 5120 BT vs MB: device -1.07 .. +0.46 ms at every rung, steady and resumed; walls within noise.
  - 524k serving wall over 60 runs a branch (tests/perf/test_cv1_serving_wall.py): BT 71.2 / p90 74.2, MB 71.5 /
    73.7, 5 outliers each. The outliers are host stalls in engram-layer calls or the runtime's Python, the device
    waiting (DS41-457).
  - Gate `CV.1 --check`: PASS (no_rebuild cold 0 builds, determinism 0).
- How MB ran:
  - Worktree /scratch/$USER/cv1/tt-metal (git worktree add on dnijemcevic/model_bringup; `git -c
    protocol.file.allow=always submodule update --init --recursive`; build_metal.sh -c ~25 min). Removed at the end.
  - Runs: wrapper /scratch/$USER/cv1/mb_run.sh. It sets BRINGUP_BATCH_CMD and runs tests/test_batch.py, so several
    `&&` runs with per-run env share one load. Yield the resident first.
  - Gotcha: without TT_METAL_CACHE the worktree's JIT kernels go into this checkout's built/tt-metal-cache<N> (8 GB).
    Its suffix differs from this checkout's, so they stay separate (records identical); delete it after.
- Gotchas:
  - A resident left "yielded" by a gate refuses `submit` ("not running (yielded); start it first"): `resident start`
    first.
  - A 5120 batch with test_skip_positions + test_cross_branch shares one load only with BRINGUP_RUN_LAYERS=all.
    skip_positions loads 0-20 otherwise and cross_branch needs all 40 (F269 fresh process).
- Per-chunk values touched: none (test-only; the records drive begin_chunk(last=False, write_start=g) and layer(..,
  end) through the model's existing API).
- OV-3: nothing padded or inflated (measurement only).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate CV.1 --spec $BRINGUP_SPEC --check`. The records
  and serving wall commands are in the report, section 6.

## CO.1 perf attempt 1 (2026-12-02): carry model_bringup's unique content onto this branch

- Expected saving per chunk: 0 ms device, 0 ms host. Content move only (tests, a call-time list in hooks.py, docs,
  archive files); no model code path changes. (Written after the first edits, not before: the step has no
  performance hypothesis to state.) No full load needed: the gate is CPU-only (test_tree_imports); no device run made.
- Source: `dnijemcevic/model_bringup_backup_20261202` = `0b09a80c16f` (the old model_bringup head).
- Tests:
  - tests/ladder_common.py (MB) is the single-request subset of tests/packed/ladder_common.py (D2HAcks, HostSplit,
    time_kind, SPLIT_RUNS all there). Not re-added: its two importers point at tests.packed.ladder_common
    (tests/perf/test_mb4_history_probe.py fixed; test_mb6_bsel_crossover.py ported with that import).
    tests/perf/test_cv1_serving_wall.py already tries both.
  - tests/native/mb_nc_report.py and tests/perf/test_mb6_bsel_crossover.py copied verbatim (mb6: import only). Their
    dependencies exist here (indexer.force_block_select, test_skip_positions._runtime / _device_split,
    profile.PositionGolden / warm_up / misses_allowed). No native test on this branch calls mb_nc_report.
  - tests/perf/test_matmul_sweep.py = MB's file (the HEAD -> MB diff was only MB.9's additions: P23_WIDE, BIG, the
    wider candidate sets, GALAXY160 / GMM160 table names, gmm rel_vs_fp64) + a PB.MM256 8192 recipe paragraph in the
    docstring beside MB.9's 5120 one.
- hooks.py: MM_TUNED160 added to batch_call_settings (beside MM_TUNED256) and to batch_call_apply's snapshot refresh.
  tt/mm_configs.tuned160() reads settings.get("MM_TUNED160"), so a held load's snap now follows the run's value.
- results/MB_ledger/: MB's results/MB.* (27 files), knowledge_use/MB.* (19), ladder_5120_20261121.md verbatim;
  tasks_MB.yaml = the 20 MB.* entries of MB's tasks.yaml (text slice, verbatim); state_MB.json = MB.* keys of MB's
  state.chunks (20), history_state.chunks (7), state_metrics.chunks (20); README.md. The gate's results globs are
  non-recursive (core/gate.py:482), so the subdirectory is not read as this ledger's results.
- DEEPSEEK41_README.md: one branch (model_bringup = this branch, model_bringup_batching an alias); section 3 = CV.1's
  gate ladder unit (steady 78.5k / 75.2k / 72.0k / 66.1k at 51k / 139k / 524k / 1M = 5120 / 65.2, 68.1, 71.1, 77.5 ms),
  resumed, device, serving rows from CV.1.json; accuracy = MB.P9 (bit-identical code, CV.1); section 12 = 8192 single
  and packed (4x2k, 4x1792s, 8x1k) as the experimental showcase; 12.6 rewritten (MM_TUNED160 here, block-select 262144
  single / 196608 packed).
- Per-chunk values touched: none.
- OV-3: n/a (nothing padded).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate CO.1 --spec $BRINGUP_SPEC --check`.

## DG.1 (perf role, OWNER 2026-12-02): Jonathan Azpur's tt-d-gen glue on the converged branch
- Expected saving per chunk (perf_guide): device 0 ms, host ~0 ms. This is a serving-glue port, not a speed change:
  every new path is off by default (COMPRESS_KV_SERVE=sources, COMPRESS_KV_SERVED=bf16, PREFILL_TOKEN_WINDOW 0,
  PREFILL_CACHED_PREFIX 0). The only change on the default path: the history gather's topology fixes now take a
  cached topology object (tt/served.served_topology, one per mesh) instead of reading the slab's: host-metadata calls
  only, the same count as before. No device op added or removed.
- Full loads planned (one line each, owner iteration rule): 8192 load: test_cross_branch (off + decode vs CV.1's
  bt_cv1_8192 records) + test_header_tail. Needs the full model because the records hash all 40 layers and the
  header test runs the serving entry. 5120 load: the gate (cross_branch vs mb_cl1_5120 + determinism) + the contract
  tests. The runner tests (frozen test_runner_contract + new test_runner_dsv4disag) each start their own runner
  process; that is the serving path itself and cannot be a piece.
- Done: the 4 commits of origin/jazpur/dsv41-prefill-engram ported (69da148 / 15d373c / 269a4a2 / 88104fa; report
  results/DG.1_report.md). New paths OFF by default: COMPRESS_KV_SERVE=sources, COMPRESS_KV_SERVED=bf16 (tt/settings.py),
  PREFILL_TOKEN_WINDOW=0 / PREFILL_CACHED_PREFIX=0 (common/prefill runner / producer env: the 12-byte record).
- Decisions: prefill_chunk.py layout arguments are keywords (his positional token_window collided with our max_refs;
  media refs follow the widened records). The runner reads the layout per call (`_layout()`), not frozen at import
  (the runner tests monkeypatch the globals). His three topology fixes all still apply; the topology comes from
  tt/served.served_topology (one object per (mesh, dedup), also used by alloc_served) at every full-mesh gather
  input: the slab in `_gather_full`, `_tail_part`, `_pack`, `_pack_rows`, `tails_input` (not at the top of
  gather(): the packed default path never gathers the slab). `lanes_ok` refuses packed write_lanes for a bfp4 slab.
  Not ported (outside DG.1's paths): his hooks.py / migration_configs.md edits; `TtServedRows(bfp4_served=False)`
  default keeps the hooks' component path bf16.
- Gotchas: (DS41-458) tt-d-gen dsv4-disag with replay_window / prefill_token_window needs the runner set to
  PREFILL_CACHED_PREFIX=1, PREFILL_TOKEN_WINDOW=3 and DS41_DECODER_SKIP=decode; the shared driver
  (common/bringup/testing/dgen_prefill_driver.py) sets no RuntimeConfig fields and sends a 12-byte shutdown:
  tests/bringup/contract/dgen_driver_cfg.py wraps it (run under tt-d-gen's venv without -I, else no tt_engine) and
  test_runner_dsv4disag sends the 28-byte sentinel. Cross-branch decode records: CV.1's 8192 one is CROSS_SKIP=decode
  with the model loaded off; DS41_DECODER_SKIP=decode alone is the wrong switch (the test asserts the mode).
- Per-chunk values this change touches (rule 20): prev_token_ids (the record's 3 ids -> DS41DeviceState
  .take_engram_tail -> the engram layers' host tail, the owner-approved engram host input; nothing new on the device)
  and global_write_start (the record's cached_prefix -> begin_chunk's write_start, a runtime arg as before). The
  topology objects are host metadata built once per mesh. Nothing rebuilt per chunk.
- Re-run:
  `BRINGUP_SERVER_REPO=/scratch/$USER/tt-d-gen-dsv4disag scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/bringup/contract/test_runner_dsv4disag.py` (direct: its runner opens the mesh);
  `BRINGUP_CHUNK=8192 scripts/run_safe_pytest.sh --run-all --no-precompile .../tests/test_header_tail.py` (resident);
  `BRINGUP_CHUNK=8192 CROSS_LABEL=bt_dg1_8192 CROSS_REF_LABEL=bt_cv1_8192 ... test_cross_branch.py` (+ CROSS_SKIP=decode).
- Results: test_runner_dsv4disag (real dsv4-disag engine, 5120, replay_window/handoff_tail 128, token window 3) PASS;
  frozen test_runner_contract + test_runner_smoke vs dsv4-disag PASS; test_cross_branch 8192 vs bt_cv1_8192 0/91
  differ, CROSS_SKIP=decode vs bt_cv1_8192_decode 0/140 differ. STOPPED on INFRA: the safe runner refuses device opens
  (MemAvailable - load = 39.8 GiB < 40 GiB reserve, 88 GiB driver leaks; reboot needed). Not run: gate DG.1 (5120
  cross_branch + determinism), test_header_tail (needs its own model: BATCH_MAX_SEQ 147456), test_compress_kv_served,
  5120 contract tests, `orchestrator measure --task DG.1`. Details: results/DG.1_report.md.

## GR.1 (perf, attempt 1, 2026-12-02): gather-engine per-region overhead (GATHER_ENGINE_MERGE)
- Step 0, the map (tests/perf/test_gr1_region_map.py, one traced chunk a cell on the resident load, the gate's
  packed switches; every top-level ttnn call that launched a device op, the engine's regions, drains, layers).
  Launched regions a chunk: 4x2k 1M 19 (L0 attn; L1 dec, attn; L2 tails, score, topk, attn; L3-L7 attn; L8 tails,
  score, topk, attn; L9-L10 attn; L14 tails), 4x2k 524k 14, 8x1k 1M 15 (L8 topk skipped by the walk's estimate).
  Between two regions of one layer:
  - tails(s) -> score(s): 6 ops (8x1k: 10): the index-key decodes (unpack_fp8_rows on the full grid), the keys'
    drain (the engine itself) and the owned key send (chunk_program on column 11, fabric).
  - score(s) -> topk(s): 0 ops: BACK TO BACK (L2 and L8 at 4x2k 1M; L2 at 524k and at 8x1k 1M).
  - topk(s) -> attn(s): 30 ops (the sparse-attention prep on the full grid, the glued window send layer_send =
    fabric, the history drain).
  - dec -> attn(1): 15 ops (norms, the engram CCLs high_bw_all_gather / all_to_all, projections).
  - every other pair: the MoE between (the engine exits before it, as now).
  So under the owner's core rule (no capping non-matmul ops) only score -> topk can share one launch.
- Expected saving a chunk (written before building), GE.1 host costs from the probe (a region: load + stall group
  0.063, launch 0.096, STOP 0.038, clear 0.024 ms = ~0.22 ms host): 4x2k 1M / 786k 2 merges = host -0.44 ms; 524k,
  8x1k 1M, 4x1792s: 1-2 merges = -0.22 to -0.44 ms; 262k: 0 (the engine is off below GATHER_ENGINE_MIN_HIST).
  Device: per merge one STOP / started-quantum / clear barrier / relaunch fewer (GZ.1: a region's fixed cost
  0.02-0.04 ms): -0.02 to -0.08 ms. The chunk is device-bound (host enqueue ~80 ms vs wall ~120 ms), so walls ~0
  (within noise); a launch-count win by construction (perf_guide s10). Steady and resumed alike (the same regions).
- (2), the done word from our forks, estimated and NOT built: after (1) the regions that end with one of our forks
  are tails (the query rope), the merged score+topk (block_keys), the decodes (our own ready-word program), and
  the attention regions carrying packs: ~6-8 a chunk x 0.038 ms host of the signal launch = -0.25..-0.3 ms host and
  ~0.03 ms device (a 1-core program launch each), on a device-bound chunk; it needs an option + runtime args in
  3+ forks' kernels and program factories, C++ builds and each fork's regression. Does not pay (brief: build only
  where it pays): reported, not built.
- Built (1) for score -> topk only: GATHER_ENGINE_MERGE (tt/settings.py, call-time, default on; off = GZ.1).
  gather_hide.Hide._e_region(hold=key) keeps a launched region open (no STOP, no clear); the next _e_region with
  that key joins it (_e_join: its steps, a control word only if the back-off state changes, then the end).
  _e_end does the packs and STOP, and _e_clear does the clear. Any other engine entry (another region,
  drain_for, close) first ends a held region (_e_close_held). packed_glued._index_dynamic passes then=("topk", i)
  to Hide.score only when nothing between launches a device op: no candidate pool (its typecast), the derive's idx
  tables already made by the begin program (dv._ran == ()), and pass 0 needs no phase copy.
- DS41-382 decides the condition: an op spanning both sub-devices fails inside a region, so a held region allows 0
  ops between. DS41-440: the stall group stays set at the (single) load. DS41-445: no new device wait (the
  boundary is no launch). K-83: device ms from rt profiles is diagnostic only; the stamps judge exposure.
- Measured (results/GR.1_report.md; one load, 24 cells, 4x2k / 4x1792s / 8x1k x 262k-1M x steady / resumed, ABBA,
  12 walls / 4 stamped / 2 profiled a side): regions -1 / -2 a chunk as mapped; 0 of 21 layers differ; 0 builds;
  walls / host enqueue / exposure / device flat (wall gain mean -0.13, median -0.21, range -0.84..+0.66 ms where the
  engine runs; the 262k cells, identical paths, show +-1.9 ms of noise). Versus the expectation (host -0.2..-0.4,
  device -0.02..-0.08, walls ~0): as expected, below the noise. Kept on as a launch-count win by construction; the
  owner decides from the on / off table.
- A/B test change: test_gather_engine_ab cells take a trailing "r" = resumed (write_start = start + 128, OV-115);
  its Tag.score wrapper passes kwargs (then=).
- Gotchas: DS41-459 (a test's ttnn wrappers must keep docstrings, or PACKED_KEYS_OWNED silently falls off). And as
  PK8.2: GATHER_ENGINE_MERGE is not in bringup/hooks.py batch_call_settings (outside this task's paths), so tests
  switch it with packed_common.switch in one load.
- Rule 20, per-chunk values touched: none new. The hold decision is host-side (indexer kind, derive state, pass-0
  phase flag from the chunk layout); the engine's launch values and the STOP word are runtime args as before.
- Core map: unchanged (engine column 11, 9 cores, no matmul; signal (0, 0); compute 11 x 10, <= 110 matmul cores).
- Re-run: gate `PYTHONPATH=$PWD python -m models.demos.common.bringup gate GR.1 --spec $BRINGUP_SPEC --check`; map
  and A/B commands in results/GR.1_report.md "Re-run".

## CU.1 (fix.1, 2026-12-02): cleanup step 1, Python and tests

- What was done:
  - 69 Settings were removed. Every item, with its last commit (0907aa07265), is in bringup/REMOVED.md; the details
    are in results/CU.1_report.md.
  - The method had two phases. Phase A folded every read of a removed switch to its shipped value. That is
    bit-identical by construction. Phase B then deleted the unreachable arms (rope / q / output, WINDOW_KV_KEEP full,
    the engram device path, DEEP_LAYERS, LaneRows, the dead ProgramDescriptor builders, wo_a interleaved).
- Kept with one value, because tests read them (DS41-461):
  - WINDOW_KV_KEEP=snapshot128 and PREFILL_END=cap: the frozen contract helper tests/bringup/contract/caches.py reads
    them.
  - PACKED_CHIPS=on: CU.1P's gate tests read it.
- Kept with every value:
  - HISTORY_GATHER and HISTORY_GATHER_HIDE: VF.1's test_compress_kv_served reads them, and test_skip_hang_loop flips
    gather_rows.
  - PACKED_HOST_FAST, PACKED_LANE_BALANCE and PACKED_GLUED_DYNAMIC: the 5120 single path reads their off value, and
    the packed gates set them on.
- hooks.devfmt_component now rounds the expert weights with tt/experts.expert_weight_round(), which applies every
  EXPERTS_IMPL value's rounding. Before, bfp4_mse got none.
- batch_call_settings: the 18 call-time switches that remain, plus DECODER_SKIP unless it is replay128.
- Gotchas:
  - A "cut between two markers" edit dropped indexer.force_block_select, bsel_blocks and use_block_select. They were
    restored and are byte-equal to HEAD. After a bulk deletion, diff the module-level names against HEAD.
  - git stash also stashes the orchestrator's ledger files; do not use it while a task runs.
- The full model was not loaded for iteration. Only CPU import checks ran; the gate runs the device units.
- Rule 20: no per-chunk value is new or changed, because each folded switch was a host-side constant.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate CU.1 --spec $BRINGUP_SPEC --check`.

## CU.2 (fix.1, 2026-12-02): cleanup step 2, C++ (native ops, fork copies, fork options)

- Removed (each item with its last commit, 38cc2102a44, in bringup/REMOVED.md; details in results/CU.2_report.md):
  - native `ttnn.chunk_program` / `ttnn.layer_send` (ttnn/cpp/ttnn/operations/{chunk_program,layer_send}, their
    nanobind registration and CMake wiring) and tests/native. The forks chunk_program_ttnn / layer_send_ttnn have
    their own kernels and headers; grep found no include or link of the native copies.
  - the high_bw_all_gather_ttnn fork (`gathered_dim_start`): its only caller was a non-owned bfp4 history.
    PACKED_CHIPS=on makes every packed chunk chip-aligned, so bfp4 histories are always owned groups (owned_range).
    bf16 histories have no records (src None) and take `_gather_full`. prefetch_gather_range now asserts src None.
  - chunk_program_ttnn kind IDS_REORDER (NATIVE_FUSIONS=off) and derive.cpp's `#elif D_CKEEP` (CWRITE_FAST=off).
  - native block_max_bf16's reduce (factor) path: strip_major=True is required.
  - native grouped_matmul's interleaved path: w_layout is required.
- Kept, and why:
  - moe_tail: `MoEBlock.__init__` (models/demos/moe_block/tt/moe_block.py) calls `mb.plan_moe_tail` on every block
    build. `_own_rows` also falls back to `blk()` (moe_tail) for splits, row blocks or pad rows. That file is outside
    this task's paths.
  - ckv_bfp4 `prepared=`: tt/history_gather.py:364 still passes it, and fork_calls_block.json records it.
  - fabric_reduce_scatter exact_fp32_add: tt/ccl.py still calls it; CU.1 left that arm for a follow-up.
  - derive.cpp ALIGN_ROWS=0 arms; flat_routed_expert down_weights_bf4 (MoE, owner: do not touch); grouped_matmul
    one_group=False (a bank option with a default).
- Gotchas:
  - `git rm` stages the deletions. The clang-format hook then refuses ("files would be modified but have unstaged
    changes"). Fix: `git reset -q`, then run clang-format -i on the changed C++, then the hooks again.
  - After clang-format, run an incremental build_metal.sh (3 units, under a minute) so the binary matches the source.
  - `ttnn.chunk_program` still resolves after the deletion: it is the fork's op. The fork binds under the native
    name, and ttnn/__init__ attaches it at the top level too.
- Build: one full ./build_metal.sh (rc 0), plus one incremental rebuild after the formatter.
- Rule 20: no per-chunk value changed. The removed paths were unreachable, so the shipped programs and their runtime
  args are the same (glued ids: the same descriptor).
- No full model load for iteration: the checks were CPU-only (py_compile, ttnn import and binding checks, model
  imports). The gate runs the device units.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate CU.2 --spec $BRINGUP_SPEC --check`.

## MN.1 (fix.1, 2026-12-02): DS4.1 standalone on main's kernel_lib and LLK

- What moved where (kernel_lib/* and tt_metal LLK untouched):
  - rms_norm_ttnn: the AccumulateViaAdd reduce subset (BulkWaitBulkPop, REDUCE_ROW SUM, cross-chunk fp32 carry with
    CopySeedSfpuAdd / CopySeedPairs) from kernel_lib/reduce_helpers_compute.inl -> `kernels/rms_norm_reduce_local.hpp`
    (`rms_norm_reduce::accumulate_via_add`); TILE `read_sticks_for_tilize` / `write_sticks_after_untilize` from
    kernel_lib/tilize_helpers_dataflow.inl -> `kernels/rms_norm_sticks_local.hpp`. ReduceTile path = main's
    `ckl::reduce<8 targs>(shape, layout, Accumulate::at(cb, b), post)`. Partial-width branch dropped (kernel
    static_assert PARTIAL_W == 0, Python ValueError): every DS4.1 norm width is a multiple of 32.
  - mhc_pre_ttnn: `compute_kernel_lib::matmul_block<...>` (one call, project_block) -> direct
    `ckernel::matmul_block_init` / `ckernel::matmul_block` / `pack_block`, the same calls in the same order; include
    kernel_lib/matmul_block_helpers.hpp -> api/compute/{compute_kernel_api,cb_api,matmul}.h.
  - ckv_bfp4 (fork kernel and native op ckv_bfp4_rows kernel): `_llk_pack_untilize_configure_addrmod_()` (its slots
    differ on main) -> local `ckv_rows_pack::configure_addrmod()` with the branch's ADDR_MOD_0/1/2 values.
- (4) survey, every fork under ttnn/ttnn/bringup and the branch-added native ops (ckv_bfp4_rows, pair_pool,
  unpack_fp8_rows, pack_fp8_rows, block_*, grouped_matmul, fabric_reduce_scatter): after the change no kernel or host
  file names a symbol main's kernel_lib / LLK lacks (grep of the identifiers the 6 edited kernel_lib files add, the
  branch-only kernel_lib files and the pack-untilize LLK additions; no `reduce<` call with > 8 template args). Left
  as is, with the reason: the sdpa fork's sparse readers / writers include the stock
  `operations/pool/device/kernels/experimental_device_api.hpp`, which the helper library migrated onto
  kernel_lib/local_copy_helpers_dataflow.hpp; the names the fork uses (`experimental::read_with_state`, ...) are the
  same on main (defined in that header there), so the fork depends on a stock header, not on the branch.
  The other kernel_lib headers DS4.1 includes (mcast/, eltwise/, dest_helpers, l1_helpers, untilize_helpers,
  reduce/tilize helpers' main API) are on main.
- Bit identity: every change issues the same compute-API / LLK calls with the same arguments in the same order; the
  gate's cross-branch check (0 diffs) and determinism (0) are the proof.
- Rule 20: no per-chunk value touched (kernel internals only). Rule 18: no new matmul cores (mhc_pre's projection on
  its existing cores).
- Iteration: no op-level device run (owner: no fork suites on the 8x4); the gate's model-level checks need the full
  model because they compare the whole model's records across branches.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate MN.1 --spec $BRINGUP_SPEC --check`.

## FIX.49 (overseer, 2026-12-03): MN.1 follow-up, the last two llk_helper_library-only dependencies

- (a) `ttnn/api/ttnn/up_front_compile.hpp` (absent on origin/main): the rotary fork
  (`ttnn/ttnn/bringup/rotary_embedding_indexed/device/rotary_embedding_indexed_device_operation.cpp`) now includes it
  under `#if __has_include("ttnn/up_front_compile.hpp")` and only then calls `should_defer_compile()` and the
  3-argument `Program(mesh, spec, defer_compile)`; otherwise the 2-argument `Program(mesh, spec)` (exists on main),
  no deferral. On this branch the header exists, so the compiled code is the same as before (deferral schedules
  compiles only, output-neutral).
- (b) `ttnn/ttnn/operations/_op_contract.py` (absent on origin/main): new shared `ttnn/ttnn/bringup/_contract.py`
  re-exports `SupportRefusal` / `UnsupportedAxisValue` / `ExcludedCell` from `_op_contract` when it exists (the very
  same class objects: checked `is` on this branch) and else defines the same hierarchy (SupportRefusal <-
  NotImplementedError). mhc_pre.py, mhc_post.py, rms_norm_ttnn.py, their three unit tests and the three nanobind
  exception translators (`nb::module_::import_("ttnn.bringup._contract")`) use it. Host check with `_op_contract`
  blocked (as on main): the three fork modules import, `UnsupportedAxisValue.__mro__` = [.., SupportRefusal,
  NotImplementedError, ..].
- Survey (MN.1 entry addendum): `git ls-tree` of origin/main vs origin/llk_helper_library -> 425 llk-only files;
  every `#include` / `import` / `import_module` / nanobind `import_` of every file this branch adds over main under
  ttnn/ttnn/bringup, ttnn/cpp/ttnn/operations and models/demos/deepseek_v41_flash_d_p/tt (1347 files) matched against
  them: only the two above were real. Left as is (no dependency): comments naming `_op_contract` in
  pack_fp8_rows / fabric_reduce_scatter nanobind and block_gather / block_keys types (they translate to
  AssertionError, never import it); the stock `experimental/deepseek_prefill/rotary_embedding_indexed` op includes
  up_front_compile.hpp on this branch but is a stock op (main's version has no include), DS4.1 calls the fork;
  `sparse_kv_push` (llk/main-shared GLM op) is only named in a comment in tt/gather_hide.py.
- Gotcha: a bulk sed of `from ttnn.operations._op_contract import` also rewrote the new module's own try-import into a
  self-import (circular ImportError -> silent fallback, so the classes were NOT the branch's). Fixed; check
  `ttnn.bringup._contract.UnsupportedAxisValue is ttnn.operations._op_contract.UnsupportedAxisValue` -> True.
- Rule 20: no per-chunk value touched. Rule 18: no core change. One rebuild (`./build_metal.sh`, rc 0).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate FIX.49 --spec $BRINGUP_SPEC --check`.
- Gate --check: PASS FIX.49 (cross-branch 5120: 0 mismatches / 0 repeat / 91 compared; determinism 0 on every variant; contract 0 failed).

## FIX.48 (overseer, 2026-12-03): test_cache_starts under WINDOW_KV_KEEP=snapshot128 (owner-approved frozen-test edit)

- Why: the test treated 0_window_kv as a linear [0, end) cache through state.served (tt/model.py served ->
  TtWindowCache.to_host = the 192-row ring in natural order, zeros where it evicted). It went stale at P.42
  (09295c85752); diagnosis results/analysis_20261202/cache_starts_diag.md (layer 0 PCC ~0.17 over [0, 6089), 192 /
  128-row "changed" counts = ring eviction exactly).
- Change (tests/bringup/contract/parts.py, test_cache_starts.py), branched on the config's `snapshot` flag only
  (caches.served_configs; a config without it behaves as before):
  - new parts.snapshot_records(state, layer, cfg, end): every chip's `snapshot_host()` [128, 512] bf16; chip 0's bytes
    as the table's 4 records {(layer, pos): bytes}; fails if the chips differ, `snap_cap != C.snapshot_cap(end)`, or
    `snap_missing` is set.
  - parts.check_turn(..., snapshot=None): a snapshot config skips the three per-position rules (rows below start, rows
    vs golden, pad rows) and runs C.snapshot_failures(kvc, gk, cfg, snapshot, layer, C.snapshot_cap(end), thr, ..).
  - test: logs the per-position window rules n/a once per scenario (as test_runner_contract ~361); skips the window
    config in the pulled-back "rows of [start, lo) unchanged" rule and layer 0's same-bytes rewrite; compressed KV /
    index K rules unchanged.
  - Optional ring check (last min(192, end - start) rows of to_host vs golden) NOT added: the ring of the main state
    does not hold the last rows on a replay128 decoder-tail chunk (tt/model.py layer(): the tail state's ring), and
    the ring only holds [ceil32(end) - 192, end) by 32-row blocks (_ring_natural), so the rule would need model
    internals per path; the snapshot is what is served.
- First device run (snapshot rules only): every per-position compressed / index check and every snapshot comparison
  passed; the only failures were golden COVERAGE (116 lines): (a) 0_window_kv of the 32 layers without dumps in
  cold_mid_end / follow_block / follow_tile: the golden holds their window rows only at [4992, 5120) and
  [10016, 10240) (ring snapshots at 5120, 10208, 10240), and those turns' snapshot ranges ([5952, 6080),
  [2368, 2496), [5888, 6016), [2688, 2816)) hold none; pulled_back (cap 10112) covers all 40. (b) 4_index_k_r1 of
  the re-index layers 24 / 28 / 32 / 36 in every scenario: P.39 puts them in served_configs' index config (``of``),
  but layer_configs(i) / state.served give them no index_k (their rows are layer 20's): stale since P.39, unrelated to
  snapshot128. Fix: test_cache_starts.coverage_configs drops both kinds from the coverage list, each printed with
  its reason; no comparison rule changed.
- serving_contract.md: the Input "Tests" line (seed and galaxy_8x4 starts), the KV cache Tests line and the
  test_cache_starts plan line (galaxy_8x4 plans: cold (0,5120)(5120,6089); 2536 then (2496,6072); 2866 then
  (2848,6073); 2536 then (2496,7616)(5120,10144)).
- Rule 20: no per-chunk value or model code touched (tests and docs only).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate FIX.48 --spec $BRINGUP_SPEC --check --unit VF.1`.
- Gate --check --unit VF.1: PASS (958 s, safe runner: the test builds its own 40-layer model, not BATCH_SHARED):
  cold_mid_end / follow_block / follow_tile / pulled_back 0 failures each; snapshot compared for all 40 layers at
  every turn's cap; golden coverage n/a printed for 32 window layers (no golden row in range) in the first three and
  for index layers 24/28/32/36 in all four. FIX.48#test_determinism not run here (brief: VF.1 only on the device).

## CU.3 (fix.1, 2026-12-03): dead arms deleted, single-valued switches folded (OWNER "I don't need dead code")
- Deleted (one row each in bringup/REMOVED.md, last commit c2b9d61951b): mhc fpu Sinkhorn + TP gather; norm off
  branch; residual addcmul / unfolded arms; engram_add non-fused arms; common tp_sum(how) / bf16_activations /
  attn_sp32 / own_rows / sum_cols; ccl prepared / fabric / bf16_sums / sum_cols and the stock arms; lean set_mode;
  CHEAP_CCL legacy snapshot gather (_snapshot_rows etc.); WindowTables._carry (now `keeps_tail`); attention _out_wo
  non-sp32 / glue arms; indexer candidates_of / bias_of; rope / compressor / kv / q_a stock arms; packed_glued's
  back-to-back layout (rolls, phases, passes, rows_map, kv_lane_rows); chips_on; GluedIdsReorder's gather; Settings
  PACKED_CHIPS, MOE_IMPL, MOE_HEAD, MOE_BLOCK_SRC. C++: sdpa fork kv_lane_rows; chunk_program derive ALIGN_ROWS 0 +
  phase tables, glued_ids ALIGN 0. One rebuild (+ an incremental one after clang-format).
- Kept on purpose: the exact fabric_reduce_scatter (`tp_sum(exact=True)`): the component harness builds engram_add
  with own_rows=False and TP_SUM_BLOCKS=rows takes it. The MoE adapter is untouched (owner), so `lean.ON`,
  `ccl.glue_fold()` and EXPERTS_PRECISION stay. WINDOW_KV_KEEP / PREFILL_END stay (frozen caches.py, DS41-461).
  WO_A_GMM_DEPTH stays (free-valued; mm.gmm_knobs still returns it, the bank path uses mm.woa_bank_knobs' depth).
  tt/packed.py's GluedChunk align-0 host arms stay (host descriptor; as_run_desc always aligns).
- Reachability: under chip-aligned lanes GluedGeo has one pass and off % R == 0, so Call.roll is False and every
  phase 0; _index_dynamic runs only with PACKED_GLUED_DYNAMIC=on, where self.dv is set; the derive's phased tables
  equal the plain ones. ChipRows keep copies stay (several ring calls a layer on the static path).
- Broken tests: tests/woa/test_woa_probe.py deleted (WA.2 step 0, decided; helpers -> tests/woa/probe_common.py for
  test_qbob_bank_probe); tests/packed/test_chunk8192_ops.py deleted (PB.2, decided; imported a fork test CU.2
  deleted); tests/perf/test_matmul_sweep.py `_sweep_gmm` ported to bank.upload on tt/attention.woa_layout (bank.plan)
  with w_layout / one_group and the model's woa_bank_knobs; it imports and lists its 4 tests on the CPU.
- Rule 20: no per-chunk value changed path; the glued ids input is each mesh row's own page (as before under align),
  the derive tables are device data from the chunk header, the sdpa lane map a runtime arg (kv_lane_map_runtime).
- Core map: no op added; sparse_sdpa keeps max_grid 11 x 10 (110 cores run its matmuls); the derive / glued ids
  programs are data movement only.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate CU.3 --spec $BRINGUP_SPEC --check`.

## PM.1 (perf.1, 2026-12-03): mhc_post's FFN_FEED port cores past the matmul cap (FFN_FEED_PORTS)
- Expected saving (written before measuring), from the fork's own plan (device/mhc_post_stats_device_operation.cpp
  mhc_post_stats_plan, which already sizes B for 110 cores, not 106): attn_residual [160, 5120] a chip: B = 8, NB = 20,
  RT = 5 -> 100 units, already ONE unit a core on 100 cores with the ports inside (v2's 21 port-free column
  segments >= NB = 20: columns 0-9 hold the 20 segments either way, roots on column 10's spare cores either way). So
  beyond changes only where the 4 port cores sit ((10, 6..9) -> (11, 6..9)): expected device ~0 us a call (+-1-2 us of
  NoC distance for the landing writes / fabric sends), host 0. Packed 8192 [256, 5120]: RT = 8, 160 units, at most
  2 a core on 106 or 110 cores (54 -> 50 cores with 2): the slowest core's work unchanged, expected ~0. No B < 8 fits
  110 cores (B = 7: 115 units at 5120), so there is nothing to re-tune. Expected total: ~0 ms a chunk device and host.
  Kill criterion (brief): the op probe not faster -> report, no change.
- Op probe (tests/perf/test_mhc_post_probe.py, new MHCP_PORTS=both; MHCP_SITES=attn MHCP_FAST=v2 MHCP_T=160,256
  MHCP_CALLS=6; 8x4, FABRIC_2D_TORUS_XY, device profiler, slowest chip, median of 6): [160, 5120] grid 136.6 ->
  beyond 136.2 us (noise, as estimated); [256, 5120] (packed 8192) 239.0 -> 209.3 us (-29.7 us, -12 %). Every output
  bit-identical (X', stats, hc, y, feed). The estimate missed the 8192 case: the plan picks B = 6 there (cost
  2 x (6 + 4) < 2 x (8 + 4)), so 27 blocks x RT 8 = 216 units sized for 110 cores (<= 2 a core); with the ports inside
  only 106 cores are free, so 4 cores ran 3 units and the rows' roots waited on them (rd_rootwait median 37.8 -> 12.2
  us, c_root 22.5 -> 10.3 us). Beyond: 110 cores, at most 2 a core. Expected per chunk: 40 attn_residual calls x
  ~30 us = ~-1.2 ms device at 8192, ~0 at 5120; host 0 (one more bool in the hash).
  The device probe opened its own mesh through the safe runner (the profiler must be on at the open; not
  BATCH_SHARED), one open.
- Model A/B at 8192 needs the packed model (DECODER_SKIP=decode, 21 layers) because the saving is ~30 us on each of the
  executed layers' attn_residual calls and the owner decides on the packed chunk wall; one position (139264), the
  OV-114 cases 4x2k,4x1792s,8x1k, steady + resumed (OV-115), LADDER_SERVING=0, FFN_FEED_PORTS=grid then beyond.
- Change: fork option `feed_ports_beyond` (mhc_post_ttnn CHANGELOG 2026-12-03): ports at (grid.x, full.y - 1 - s)
  when the device grid has a column past max_grid, else in the grid as before; grid_ports = 0 so the v2 W segments and
  the non-v2 split see all of max_grid. Feed table / fabric channels / semaphores / landing all follow the `ports`
  vector: no kernel change; the MoE head's arrival contract is unchanged (the op still returns once feed_output is
  complete). Model: Setting FFN_FEED_PORTS (beyond default | grid), tt/ffn_feed.ports_beyond() (beyond and not in a
  gather-hide region, DS41-382: an op spanning both sub-devices fails there), tt/model.py _ffn_feed_kwargs passes
  `feed_ports_beyond`; tt/ffn_feed.prepare makes the 2 global semaphores over the whole compute grid (setting-
  independent, so both values share one load's addresses).
- Not done: listing FFN_FEED_PORTS in bringup/hooks.py batch_call_settings (outside this task's paths): a held model
  keeps the load's value (F269 reloads for the other), reported in results/PM.1_report.md.
- Core map (8x4, attn_residual, feed 2 links): ports 4 cores (11, 6..9), fabric reader + sender, no matmul; units
  inside 11 x 10: [160, 5120] 100 unit cores + 5 spare-core roots, [256, 5120] 110 unit cores (roots on unit cores).
  At most 110 cores run the stats matmul (rule 18).
- Rule 20: no per-chunk value touched; the new flag is an op attribute fixed per load / call kind (hashed once), the
  port placement is fixed per program; no host table.
- Model A/B 8192 (p139264, grid -> beyond): 4x2k steady 99.4 -> 98.4, resumed 99.4 -> 98.1 ms; 4x1792s 100.0 -> 98.9 /
  101.1 -> 100.1; 8x1k 104.7 -> 101.7 / 104.0 -> 101.8; attn_residual section 4x2k 5.87 -> 4.91 / 6.01 -> 5.10 ms
  (results/PM.1_report.md).
- Checks: test_mhc_post_ports_beyond (resident) 4/4 bit-identical; packed fast tier PASS (129.5 s with the model held;
  a first run with the model load inside the test's clock took 450 s > 330: the load, not the change); strict
  no-rebuild PASS (0 builds, 3 layouts); `measure --task PM.1` rc 0 (F285: only test_skip_positions under the runner).
- Re-run: op probe `MHCP_SITES=attn MHCP_FAST=v2 MHCP_PORTS=both MHCP_T=160,256 MHCP_CALLS=6 scripts/run_safe_pytest.sh
  --run-all models/demos/deepseek_v41_flash_d_p/tests/perf/test_mhc_post_probe.py` (own open, profiler); bit-identity
  `resident submit --cmd "scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/test_mhc_post_ports_beyond.py"`; gate
  `PYTHONPATH=$PWD python -m models.demos.common.bringup gate PM.1 --spec $BRINGUP_SPEC --check`.

## CC.1 (fix.2, 2026-12-03): no op but matmuls on the 110-core cap (OWNER 2026-12-03)
- Attempt 1 was interrupted with no change in the tree; this attempt started clean.
- Audit (tests/perf/test_core_audit.py, now BATCH_SHARED / BATCH_LAYERS executed): every row classified matmul
  (whole: every core runs a matmul phase; fused: matmul + other roles, only the matmul cores capped: MoE block, ring
  indexer score, mhc_post with the feed) or not, and capped by the grid argument the call passed (a sub_core_grids /
  max_grid / core_grid of max_worker_cores cores, or any grid inside a gather-hide region, counted apart); a call with
  no grid argument on exactly 110 cores also counts (a fork capping itself). Metrics cores_over_cap,
  cores_nonmatmul_capped, cores_nonmatmul_capped_outside_regions, cores_nonmatmul_in_regions,
  cores_unclassified_on_cap (+ CORES_TAG). CORES_AUDIT_REGIONS=report: region-only rows do not fail. Packed mode
  (PACKED=on, chunk 8192): one glued CORES_PACKED_CASE chunk (lanes4x2k default) at CORES_PACKED_POS (1024000, capped
  at the load's max_seq) through the serving runtime's held model, after its previous chunk.
- Audit bugs fixed on the way (DS41-465): the records' runtime_id is 16 bits (F262), so every stock op fell into
  "(no call)"; the ids are unwrapped from the first marker. Records give a core count only: three indexer
  conversions at 160x7040 ran on exactly 110 cores from their own split (1100 tiles, 10 a core) with the whole grid
  passed: not capped.
- Found (5120, before): topk_large_indices (indexer.py, both sites, mm_cores), mhc_pre_xing_pack engram mode
  (engram_add.py, max_grid). Code read (every max_grid / mm_cores / worker_grid / rope_grid / nonmm_on_mm_grid use in
  tt/*.py): also compressor.ckv_records' ckv_bfp4 (max_grid; not on the audited chunk). Everything else with max_grid
  is a matmul program (grouped_matmul, sparse_sdpa, the RoPE fork, the rms_norm fork, mhc_post with stats, the ring
  score's matmul cores, mm_configs' worker_grid, host_alloc's plan mirrors of rms_norm / mhc_post).
- Fix: top-k on sub_cores (12 x 10; the region grid inside a region), the engram pack on nonmm_grid, ckv_bfp4 on
  dm_grid. NONMM_MAX_CORES removed (only 0 was used; REMOVED.md), cores.nonmm_max_cores with it;
  tests/test_skip_hang_loop.py watches non-matmul programs against the chip's grid; tests/test_topk_resync.py's stock
  comparison on sub_cores. No new switch.
- DS41-427 / DS41-464: the same top-k site runs in a gather-hide region (11 x 10) on some chunks and outside (12 x 10)
  on others (runtime data): the held-process strict packed no-rebuild built 1 top-k program on lanes4x1600s. Fix:
  runtime.compile runs under indexer.warm_topk_grids (each top-k also builds its other grid: the 11 x 10 twin on the
  same input outside a region, the whole-grid twin on zeros of the in-region call's spec after the warm-up). Cold
  (--fresh) strict packed no-rebuild: 9 / 9 paths PASS, 0 builds, runtime.compile 91.9 s.
- Packed 8192 audit (lanes4x2k at 1024000, report mode): 0 non-matmul rows capped outside regions, 0 matmul rows over;
  8 non-matmul rows also run inside gather-hide regions on the 11 x 10 compute sub-device (ckv_bfp4_rows,
  unpack_fp8_rows, block_max_bf16, topk_large_indices, block_gather, block_keys, multiply, typecast): they are the
  regions' cover; a program runs on one sub-device, so none can use column 11 while the gathers run (DS41-382).
- Rule 20: no per-chunk value touched; the twins run in runtime.compile only.
- Core map after (rule 18): topk_large_indices 120 cores, rows split over cores, 0 matmul; mhc_pre_xing_pack engram
  mode 120 cores, SFPU sums, 0 matmul; ckv_bfp4 (ckv_records) the whole grid, 0 matmul. Inside a region all three
  keep the compute sub-device's 110.
- Bits / accuracy: cross_branch bt_cc1_5120 vs mb_cl1_5120 87 of 91 differ from layer_L01 (engram pack, then the
  top-k's ties from L02); determinism all 0, repeat mismatch 0, contract 0, outside history 0; ladder err_final_hidden
  0.1334 -> 0.1351 (limit 0.2422), L39 0.523 -> 0.768 (limit 1.533), window_kv_L20 0.126 -> 0.135 (limit 0.151).
  Device ms of the moved ops at 5120: top-k 0.5474 -> 0.5473 (4 calls) and 0.0501 -> 0.0499, engram pack 0.3359 ->
  0.3332 (2 calls): no speed change. Gate CC.1 --check PASS. results/CC.1_report.md.
- Re-run: audit `resident submit --cmd "BRINGUP_CHUNK=5120 DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident
  BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode CORES_TAG=_cc1_5120 scripts/run_safe_pytest.sh --run-all
  --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_core_audit.py"`; gate
  `PYTHONPATH=$PWD python -m models.demos.common.bringup gate CC.1 --spec $BRINGUP_SPEC --check`.

## DS.1 (fix.1, 2026-12-03): ds41 op folder inventory and move plan (report only)

- What: results/DS.1_report.md. It has one row per custom op folder DS41 calls (20), the 9 native ops and the binding
  the branch added outside ttnn/ttnn/bringup, the Python-built programs, how `ttnn.bringup.ds41` registers, and a move
  plan in 8 batches (B0-B7). No code change, no device.
- Method: AST scan of every `ttnn.bringup.*` call in tt/ (kwargs and file:line); kwargs passed through dicts read by
  hand (mhc.py collapse_kwargs / feed_kwargs, norm.py `_fork`). Other users from a grep of `models/demos/*/tt`. Stock
  means origin/main d20579bf5ff (merge base d8954a394ca; the branch's own C++ = `git diff d8954a394ca HEAD`).
  Shipped = the settings.py defaults plus CC.1P's packed switches.
- Gotchas found: the spec has no `forks.namespace`; doc-string probes (DS41-466); the core audit's name classifier
  and package shadowing (DS41-467); `ckv_bfp4` / `bfp_round` still `generic_op` but off the shipped paths (P1.8);
  `grouped_matmul_ttnn/bank.py:32` imports moe_block_ttnn; `ckv_round_bfp4.hpp` is included from 3 places by root path.
- `bringup/results/fork_calls.json` is from 2026-11-18 (stale); B0 records it again before any cleaning.
- Untracked leftovers `ttnn/ttnn/bringup/{fabric_all_gather_ttnn,moe_grouped_topk}/` (only `__pycache__`), not touched.
- Rule 20: no per-chunk value touched (report only).
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate DS.1 --spec $BRINGUP_SPEC --check`.
- Gate: `gate DS.1 --check` FAIL, not from this step's files. tree_import_errors = 0 (ok, 1658 modules), but the
  test's dead-MoE-reference check finds `"combine_rf"` in `tests/perf/test_core_audit.py:75` (added by CC.1
  910018dc83c), on this checkout and on model_bringup (DS41-468). The fix is a one-word test edit outside DS.1's paths.

## DS.2 (fix 1): ds41 folder B0 + B1 (topk_large_indices, update_padded_kv_cache, embedding, rotary_embedding_indexed)

- Full load check (owner rule, iteration time): the B0 capture needs the full model because it is the record of every
  layer's fork calls at the shipped settings (5120: test_cross_branch, 40 layers; packed 8192: test_packed_fast_tier);
  a piece would miss the per-layer-type calls (compress ratios, indexer layers, the packed sites). Run directly on the
  safe runner under devjob: the resident runner refuses a command with `-p` (core/batch.py FLAGS), and the capture is a
  pytest plugin.
- B0 capture, tree d952ddb31f3, before any change. The 5120 run (test_cross_branch, CROSS_REF_LABEL=bt_cc1_5120): 0 of
  91 entries differ, 191 distinct fork calls. The packed 8192 run (test_packed_fast_tier with CC.1P's switches): 1123
  calls; every isolation check 0, only the 330 s wall assert failed under the plugin (370 s). Merged into
  results/fork_calls.json, folded on integer scalars to 267 entries / 413 KB, because 2.1 MB fails the 500 KB hook
  (DS41-470).
- B1: four copies made with `fork_op.py --from ttnn/ttnn/bringup/<op> --model ds41 --task DS.2`; the first one created
  the ds41 namespace. What each copy lost, on the capture's evidence:
  - embedding: `runtime_rows` (its factory and 3 kernels) and the tilized-indices program (every call's ids are uint32
    ROW_MAJOR).
  - rotary_embedding_indexed: `row_major_output`, and the up_front_compile `__has_include` arm (no such header here).
    ROW_MAJOR_OUTPUT stays defined "0", because the reused llama compute kernel reads it with `#if`.
  - topk_large_indices and update_padded_kv_cache: nothing. 8192 uses topk's `valid_length_tensor`, and both upkv
    forms plus the input row window. upkv's rope / scales arms are woven through the kernels' compile-time arg
    positions: a later cleanup.
- Shared kernel header: ds41/common/kernels/ckv_round_bfp4.hpp, included by the rotary chain compute kernel. The
  unpack_fp8_rows / ckv_bfp4 includers stay on the legacy path until their batch.
- The legacy folders, their binds in bringup_nanobind.cpp and their INDEX.md entries are gone. The model and its tests
  call `ttnn.bringup.ds41.*` (/scratch/$USER/ds2/switch_model.sh: one sed over tt/ and tests/). fork_scope went from
  203 to 180 refusals: the 23 lines of these four ops.
- DS41-466 (doc probes): none of the six probes names one of these four ops, so nothing changed. DS41-468: "combine_rf"
  dropped from test_core_audit._MM_FUSED.
- Gotcha (DS41-471): tests/ttnn/unit_tests/operations/ds41_topk/test_profile_topk.py names the deleted legacy op at
  import, and its folder is outside DS.2's paths.
- Gotcha: perf/c12_idle_column.py matches the old names "bringup.rotary_embedding_indexed" / "bringup.topk_large_indices"
  against the November X.7 / X.8 profile records, so it was left as is. New profiles name the ops bringup.ds41.*.
- Tests:
  - The 4 DS41-shape resync tests on the resident runner: 4 passed.
  - The ds41 fork tests on the safe runner (one open; the resident runner shares only models/ tests): 25 passed on
    8x4, 109 skipped. The skips are the seed's 2x2 / 2x4 cases, which need exactly that device count.
- Rule 20: no per-chunk value changed. The same ops, options and runtime args, under new names.
- Re-run:
  `PYTHONPATH=$PWD python -m models.demos.common.bringup gate DS.2 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`.
- Gate `DS.2 --check` (one open, one load): 7 of 8 units PASS. cross_branch_mismatch_5120 0 of 91, repeat 0,
  determinism 0, contract 0, outside_history 0, ladder within noise. test_tree_imports: tree_import_errors 0, but
  dead_moe_refs_mb 1. On this checkout MB_REF is HEAD, which still has "combine_rf" until the commit (DS41-472).

## DS.3 (fix 1): ds41 folder B2-B5 (chunk_program, layer_send, gather_engine; the DS41 natives; rms_norm, mhc_pre, mhc_post; sparse_sdpa, ring indexer score, fabric_reduce_scatter)

- No full load was needed for the moves. The one full load was for the check: test_cross_branch at 5120 compares all
  40 layers against bt_cc1_5120. It ran twice on the resident runner, after B2 + B3 and after B4 + B5: 0 of 91 entries
  differ both times. Report: ledgers/galaxy_8x4-full/results/DS.3_report.md.
- Copies: `fork_op.py --from <legacy> --model ds41 --task DS.3` (B2, B4, B5), `fork_op.py ttnn/cpp/ttnn/operations/<op>
  --model ds41` (B3 natives). The B4 sources are Python packages, so fork_op refuses the op's own name: copied as
  `<op>_cp`, cleaned to C++ only, then renamed. Per-op notes:
  - The scripts that switched the model to the ds41 names (tt/, tests/, hooks): /scratch/$USER/ds3/{switch,switch3,switch45}.py.
  - Natives (DS41-473): fork_op leaves the API in `namespace ttnn` and leaves relative `operations::<op>::` names. Fixed
    by moving the API to `ttnn::bringup::ds41` and giving every bind_function the prefix "ttnn.bringup.ds41.". Without
    the fix, the fabric_reduce_scatter copy would have run the native's device op.
  - fork_op also nested the kernel namespace (`ckernel::sfpu::bringup::ds41`) of ckv_bfp4_rows' private header. That
    copy now uses ds41/common/kernels/ckv_round_bfp4.hpp, as unpack_fp8_rows and bfp_pack do.
  - mhc_pre: the copy has no `deepseek`, `clamp_min` or `clamp_max`; `deepseek = !coefficients_given`, as every DS41
    call (capture 74 / 74). tt/mhc.py drops `deepseek=True`.
  - fabric_reduce_scatter: no cache_descriptors / program_hash / prepared. tt/ccl.py calls
    `ttnn.bringup.ds41.fabric_reduce_scatter_prepare`, and its link count reads `mesh.dram_grid_size()` instead of
    fabric_all_gather_py._num_banks.
- DS41-466, the doc probes: all six are deleted. The values are now constants: index_keys `cv = whole`,
  owned_keys.on() True, packed_glued MAX_BUFS [8] / RANGES [True], packed_onecall LANE_KV / ONE_RING [True]. On the
  legacy ops the probes returned these same values (checked on the legacy docs this session).
- DS41-467: test_core_audit has no mhc_pre rule now. DS41-471: test_profile_topk moved to
  ds41/topk_large_indices/tests/perf and names the ds41 op.
- Gotcha (DS41-475): ckv_bfp4_ttnn, block_select_ttnn and the natives ckv_bfp4_rows / block_* stay. The legacy sdpa
  test test_sparse_sdpa_row_bfp4 loads ckv_bfp4_ttnn/tests/reference.py at import (tree_import_errors 1 without it),
  and the legacy indexer test_block_max_compute calls ttnn.bringup.block_max_bf16. F327 forbids editing those forks.
- Gotcha (DS41-474): a model test wrapper must load a fork test by path. `from ttnn.bringup.ds41.<op>.tests...` would
  turn the folder into the `<op>` attribute and hide the op.
- Gotcha (DS41-476): DS.2's fork_calls.json misses fabric_reduce_scatter / chunk_program / layer_send / gather_engine,
  whose Python names were `ttnn.<op>`. The ds41 bindings fix that for the next capture.
- Deleted test suites: the natives' pre-migration suites (their Python routes are gone; the golden suites moved), and
  the ds41_ckv_bfp4 probes.
- Rule 20: no per-chunk value changed. These are the same ops, options and runtime args under new names; the removed
  options were no-ops or never passed.
- Tests:
  - DS41-shape op tests, resident runner: 26 + 12 passed. test_indexer_resync's fork case and
    packed/test_ring_ranges_ops need the 8192 chunk (Sq 256, T 65536); they were not run at 5120.
  - fork_scope: 180 -> 15 refusals, all MoE (B6).
- Re-run:
  `PYTHONPATH=$PWD python -m models.demos.common.bringup gate DS.3 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`.
- Final gate DS.3 --check (after the last edit and the hooks): PASS. Determinism 0, cross-branch 0 of 91, tree imports 0.

## DS.4 (fix attempt 1): the ds41 op folder, B6 + B7 (MoE, rule-21 ports, close)

- MoE: `fork_op.py --from ttnn/ttnn/bringup/moe_block_ttnn --model ds41 --task DS.4 --name moe_block`. Legacy folder and
  bind deleted. Two hand fixes (DS41-477): sed `tt::tt_metal::bringup::ds41(::distributed::bringup::ds41)` back to
  `tt::tt_metal(::distributed)`, and drop the fake top-level `bind_flat_routed_expert` from namespace_nanobind.cpp.
  Python weight prep -> ds41/host/moe_weights.py (DS41-474). pinned_upload -> ds41/host/expert_upload.py plus the two
  limit bindings in the moe_block module. DS41 never fills bank_major's stager (the old log said "0.0 GiB staged"
  too).
- Python block: `git mv` to tt/moe_block/moe_block.py (calls ttnn.bringup.ds41.moe_block; no run-time swap) and
  tests/moe_block/. flat_gather + its test, Kimi's moe_block_ffn.py and test_moe_block_ffn_packing deleted.
  test_p17_moe_block_fork keeps a test-local `_fork_ops` (main's block on the fork).
- Ports (rule 21, hand port; the NC.5 / NC.3 ops were the template):
  - ckv_bfp4 / bfp_round: native ops in ds41/bfp_pack.
  - TailSend / ChipRows: layer_send kinds TAIL (6) and CHIP_ROWS (7); kernels moved verbatim to device/kernels.
  - The Python routes are kept only for tests/test_ds4_native_ports.py, in tests/ds4_python_routes.py.
- Gotcha DS41-478: the Python TailSend's generic_op route fails on a second (a, n) pattern. The parity test clears
  the program cache before each Python pattern.
- Gotcha DS41-479: the ttnn target's unity batches shifted. update_padded_kv_cache.hpp needed its own includes, and
  the bfp_pack nanobind file is built outside the batches.
- get_neighbor_eth_directions: ttnn.bringup.ds41.get_neighbor_eth_directions is in namespace_nanobind.cpp and
  tt/mesh_plan.py calls it. The core binding stays: ttnn/ttnn/__init__.py:170 is outside the paths, and glm53's legacy
  planner calls it (owner: report).
- fork_scope 0: the 9 left were test tools walking `ttnn.bringup` (fresh_common, glued_dynamic_probe, core_audit,
  gr1_region_map, pk82_seg_profile). They now walk ttnn.bringup.ds41; they had wrapped no DS41 op since DS.2 / DS.3.
- One line before any full load: needs the full model because the bit-identity bar is the 40-layer cross-branch
  record. Op parity ran mesh-only (no load).
- Results:
  - cross_branch 5120 (MoE move): 0 of 91.
  - cross_branch 8192: 0 of 91.
  - cross_branch 8192 decode: 0 of 140.
  - test_ds4_native_ports: 63 / 63 zero.
  - test_ds4_switch_parity (CKV_FORMAT=bfp4_rows, WINDOW_KV_FORMAT=bfp8_blocks, STATIC_TABLES=on,
    INDEX_K_SOURCE=private, one 5120 chunk): 84 ckv_bfp4 + 4 bfp_round calls, 0 of 91 entries differ Python vs native.
  - test_p17_moe_block_fork: PCC 0.9942, repeats identical.
  - test_moe_head_scatter_columns: as P1.3.
  - test_glued_ops: device PASS. Its CPU test_glued_region_lists_cpu fails at packed_glued.py:154 (GluedGeo, untouched).
- Not run: the model-level check of DECODER_SKIP=replay128 (TailSend: the tail model) and of PACKED_GLUED_DYNAMIC=off
  (ChipRows: the packed 8192 path). Op-level parity covers both at the model's shapes, on every chip.
- Rule 20 (per-chunk values): TailSend's a / n reach the device as a plan per (a, pieces), made once per pattern and
  cached (as before: a program per pattern); the buffer addresses are patched. ChipRows' table offset and byte count
  are per-call values (runtime args). ckv_bfp4's row0 and bfp_round's page0 are runtime args (before: frozen with
  compact). No new per-chunk value.
- Re-run: `PYTHONPATH=$PWD python -m models.demos.common.bringup gate DS.4 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`;
  op parity: `scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_ds4_native_ports.py`
  (resident submit).

## NB.1 (perf): high_bw_all_gather on the gather-hide column sends / writes on NoC0 (HBAG_SEND_NOC), attempt 1

- Expected saving, written before any measurement:
  - By reading the code, the 8x1k chunks of the gate (51,200 and 1,024,000) run no high_bw_all_gather on the
    gather-hide sub-device. Chip-aligned packed chunks take owned sends (chunk_program, tt/owned_gather.sender) for
    histories, tails and keys, and the gather engine from 384k (DS41-480).
  - Expected: device 0 ms and host ~0 a chunk (one settings.get per hbag call, a few us), so the A/B should be flat.
  - If some region call does reach hbag (a non-owned source's tail via tails_gather): the column-11 gather ran 1.6-2.4x
    serial (DS41-286, DS41-337). The flip can save at most the exposed part of those gathers, ~0.1-0.5 ms a chunk, and
    nothing where the gather is hidden.
- The fork: `fork_op.py ttnn/cpp/ttnn/operations/experimental/high_bw_all_gather --model ds41 --task NB.1` makes
  ttnn/ttnn/bringup/ds41/high_bw_all_gather.
  - Cleaned at the Python / C++ entry to DS41's arguments. Device op, factory and kernels are stock; the dropped
    arguments go in at their stock defaults.
  - Deleted the copied `ttnn::experimental` alias (DS41-338: it does not build).
  - Built clean: ./build_metal.sh, rc 0.
- Option `send_noc` (default 1 = stock), hashed:
  - 0 puts the sender and the local-copy writer on NoC0 (factory .noc at the former :941-943 / :956-958), the reader
    on NoC1, and places link workers by NoC0 hops (get_closest_worker_to_eth_core / get_worker_noc_hop_distance with
    the senders' NoC, former :595-607).
  - The reader moves too because two DM kernels of a core must not share a dedicated NoC. They would share its
    command buffers and its NIU ack counters, which every barrier reads. This is also the owner's "reads NOC0 / writes
    NOC1 is the slow pairing for a column".
- Model:
  - tt/ccl.hbag wraps every high_bw_all_gather call: ccl.all_gather plus 4 calls in tt/history_gather.
  - send_noc=0 only for calls with sub_core_grids (the gather-hide sub-device, column 11) and HBAG_SEND_NOC=noc0.
    Every other call keeps the stock NoCs.
  - HBAG_SEND_NOC (noc1 | noc0, default noc1 = today) is a Setting in tt/settings.py, read per call. It is in
    hooks.batch_call_settings and refreshed in batch_call_apply's snapshot, so both A/B sides share one load.
  - Diagnostic: ccl.HBAG_STATS {region, serial} counts calls since load. A loguru line "[NB.1] first
    high_bw_all_gather call of kind region|serial (send_noc n)" appears once per kind and NoC. If the A/B run's log
    has no "kind region" line, the switch reached no call.
- Rule 20 (per-chunk values): none added. send_noc is in the program hash, so each NoC value has one cached program.
  It is fixed per run, and flipping it in a held process builds the other program once, in the first (warm-up) chunk.
- Test added: tests/test_hbag_send_noc.py, mesh only, BATCH_SHARED.
  - Records over the whole mesh, a prefix of them (gathered_dim_size), and a bf16 SP-axis tail.
  - Each with send_noc 1 and 0, on the gather sub-device and on the full grid, byte for byte vs the host on every chip.
  - Then the per-call time on column 11 for both NoCs.
- NOT RUN, infrastructure:
  - The resident runner restarted after the C++ build and the safe runner refused to start it: "host memory too low;
    MemAvailable 238.3 GiB - expected load 200.2 GiB = 38.0 GiB left, reserve 40 GiB; unaccounted (driver leaks)
    90.0 GiB ... The fix is a REBOOT of the node".
  - A direct safe-runner run of the mesh-only test got the same refusal (the preflight takes the 200 GiB need).
  - Not run: the op test, the gate units, `orchestrator measure --task NB.1`. Nothing about the change was measured.
  - Needs a node reboot, then:
    `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_hbag_send_noc.py"`,
    then `PYTHONPATH=$PWD python -m models.demos.common.bringup gate NB.1 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`
    and `python -m models.demos.common.bringup.orchestrator measure --task NB.1`.
- Not done (brief: no fork regression suites): the source-test baseline. tests/source.yaml lists the stock fabric
  suite without test_metadata_traced, for F.1 to record.

## PK.1 (fix role, investigation, OWNER 2026-12-03): 1x8k vs one 8192 request on the single path, op by op

- No model change. Probe: tests/perf/test_pk1_single_vs_packed.py (BATCH_SHARED, through the resident runner; one
  device open, one model load, three passes, ~18 min of device time in all). Report: results/PK.1_report.md. Raw
  json: /scratch/dnijemcevic/pk1/profile*.json (analysis scripts /scratch/dnijemcevic/pk1/an/).
- Full 21-layer load needed: the question is the whole chunk's per-layer ops at 51k / 1M histories (the gate shape);
  one load served every pass.
- Cases: single_priv (PL.3's single ladder loop over a private new_state), single_slot (runtime._run over slot 0, the
  serving entry without acks), 1x8k / 2x4k / 4x2k / 4x1792s / 8x1k (ladder harness chunks). Every call tagged with its
  layer (model.layer wrapped), so ops match by (layer, op) whatever the sections say.
- Findings:
  - Most of PL.3's gap is the single ladder's private state (DS41-481 / DS41-482): the served single path is +1.9..3.5
    ms device (unwritten history) and +5..10 ms wall over it.
  - Against the served single path, 1x8k is +0.7..2.5 ms device and -0.1..-4.1 ms wall. Two items:
    - MOE_HEAD_ORDER=free's extra TP all_to_all a layer: ~1 ms, every packing (DS41-483).
    - At >= 393216, whole-mesh history gathers without a gather engine (DS41-484).
  - PL.3's section labels: the one-segment path runs attention inside q_a's override; indexer_topk stays open over the
    next attention ops.
- K-83 applied: rt-summed device overstates chunks with gather-hide regions; walls are the judge. No device-profiler
  run (another device open).
- Gotchas:
  - `_env_list` returns the default for an empty value: use PK1_CPROF=none to skip the cProfile.
  - PK1_FILL at 1M with 8 slots takes ~125 s (1116 chunks at ~0.11 s).
  - With real 1M history every path's wall - device rose 5-9 ms with device flat; not traced to the model's Python
    (cProfile: ttnn dispatch and sync rose). Open.
- Per-chunk values touched (rule 20): none (no model code changed).
- Re-run: see the report's "Re-run" (PL.3's packed env + PK1_* vars, submitted to the resident runner).

## PF.0 (fix role, OWNER 2026-12-03, PK.1 fix 8): the single ladder measures the serving entry

- tests/test_skip_positions.py gained SKIP_ENTRY: served (default), private, or both.
  - served: runtime.prefill_chunk over slot 0 of the adapter's runtime. The slot is a real slot's capacity (deploy in
    whole chunks). The engine payload is made before the clock. No D2H ack.
  - private: today's private new_state(p + chunk). Its metrics carry a `_private` suffix.
  - both: served then private, in one load. It also records `skip_entry_diff`.
  - Test change only. Report: results/PF.0_report.md.
- DS41-481 is why the default changed. DS41-359 is why the private run now sets `model.state = state` itself and the
  served call puts model.state back.
- The runtime and the KV cache are built when SKIP_ENTRY needs served even with LADDER_SERVING=0. The cache has 1 slot
  then, and 1 + SPLIT_RUNS with the serving column. The private state is allocated only for the private entry, or for
  PB.9C's host split at SPLIT_POS.
- serving_extra_ms_p<p> is now measured over the first entry's steady wall: the D2H ack's cost under served.
- Gate check: PASS, 527 s, model loaded once. Served is +3..9 ms wall and +1.8..3.8 ms device over private, as PK.1
  found.
- Needs the full 21-layer load because the gate unit is the whole chunk at 51k / 1M. It ran once.
- Per-chunk values (rule 20): none changed. The test passes the chunk start, end and global_write_start to
  prefill_chunk as the engine does.
- Re-run: `gate PF.0 --check` (the spec above), or the gate env with SKIP_ENTRY=served|private|both.

## PF.2 (perf, OWNER 2026-12-03, PK.1 fix 6): sparse_sdpa over a slot's history buffer

- Expected (written late: after the op probe and the code change, before any model-level measurement of it): device -1.3..-2.3 ms a chunk at 51,200 on both
  serving paths (the brief's range; probe: -0.13 ms a call on layer 2 x 18 compressed layers ~ -2.3 ms), ~0 at 1M
  with real history (wide owner bands cover every bank already); host 0 (no op added on the default path).
- Iteration on a piece: the op probe (tests/perf/test_pf2_sdpa_capacity.py) captures ONE layer's sparse_sdpa inputs
  from a held-model chunk and times the op alone (seconds); the full gate measure only once at the end. "Needs the
  held 21-layer model because the inputs are the real slot / private tables and ids at 51,200."
- Finding (DS41-485, closes DS41-482's open cause): the buffer's capacity is not the cost, its owner stride is.
  Layer 2 at 51,200, the op alone, 20 calls: private 0.574 ms, slot 0.684-0.705, the private ids in a 524288-row
  buffer 0.574, the slot rows compacted to the private layout 0.571. Stride sweep (same rows and ids): 1024 0.575,
  2048 0.560, 4096 0.567, 8192 0.614, 16384 0.702, +8 0.720, +64 0.666, +256 0.557, +512 0.559, +1024 0.575,
  +2048 0.560. 32 owner bands of ~460 rows at a power-of-two stride alias onto the same DRAM banks; the reader, the
  top-k range and the buffer size play no part (the reader's work is index-driven: nothing scales with T).
- So the fix is in the gathered history's layout, not in sparse_sdpa (the brief: "if the cost is elsewhere, fix it
  there under the same switch"): SDPA_HIST_READ=history (default) puts owner q at q (R + 256); capacity = q R (today).
  - tt/history_gather.HistoryBuffer: a history buffer (owners > 1) is allocated once with owners x (R + 256) rows
    (+2.6 MiB a bfp4 buffer); `stride(buf)` gives R + OWNER_SKEW or R per SDPA_HIST_READ, read per call; every writer
    and reader takes it: the full / prefetch gathers (high_bw_all_gather output_rank_stride), the tails (the 4-D view
    has R + 256 rows an owner: slice_write as before on the default side; capacity: one strided page_copy), the owned
    sends and both gather engines (eng.piece / OwnedSend R = the stride; their record buffers keep R rows), and the
    table rows (gather() returns the stride: _topk_rows, packed lane strides).
  - Fork ds41/high_bw_all_gather: `output_rank_stride` (a ninth common geometry word, runtime, not hashed; one program
    for both strides). CHANGELOG / README / INDEX updated. Test: tests/test_hbag_rank_stride.py (mesh only).
  - Bits: the same rows and ids under either stride: attention bit-identical (the probe compares every layer's
    sparse_sdpa output, history vs capacity).
- Per-chunk values touched (rule 20): the owner stride is a per-buffer constant chosen per call from a setting (not a
  per-chunk value): the gather's stride is a common arg (runtime), the tail page_copy's offsets runtime args, the
  engines' R a table word; the index arithmetic's stride scalar as before. No allocation or program per history.
- Re-run the probe: the gate's packed env + `PF2_POS=51200,1024000 PF2_SIDES=history,capacity` (optional
  `PF2_STRIDES=...`) through the resident runner, scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_pf2_sdpa_capacity.py.
- Measured (PK.1 probe, one load, capacity then history; results/PF.2_report.md): sparse_sdpa -1.4..-3.6 ms a chunk
  and device -1.2..-4.4 ms in every case (single slot, 1x8k, 4x2k, 4x1792s, 8x1k), kind (steady, resumed) and
  position (51,200 / 262,144 / 1,024,000; the ladder's unwritten history); walls -0.5..-7 ms. Served slot path: every
  layer's sparse_sdpa output bit-identical between the sides.
- `measure --task PF.2 --part test` then `measure --task PF.2`: the change-on side's frozen walls, no_rebuild and
  skip_positions all rc 0, no failed check.
- Gotchas: tests/packed/packed_common.switch is a generator context manager (enter it once: build one per run);
  PK1_SIDES keys are setting names without the DS41_ prefix (the probe adds it); a probe hook that clones / reads back
  inside a gather-hide region (1M) is refused (sub-device manager loaded): skip those calls.

## PF.3 (perf, PK.1 fix 7): the single serving entry reads the chunk's ids back once

- Expected (written before the code change): host -1.5..-3 ms exposed a single chunk (PK.1 section 6: the 8 blocking
  `to_torch` per SP row of `adapter._host_ids` cost 2.0-3.7 ms before the engram job starts; enqueued back to back
  with one wait, as `packed_device.ids_from_input` under PACKED_HOST_FAST=on, they cost one round trip + 8 small
  copies). Device 0 (no op added or removed; the same reads). Packed path unchanged (it never calls `_host_ids`).
- The engine's prev window (`prev_token_ids`, serving_contract.md: PREFILL_TOKEN_WINDOW=3) is the 3 ids BEFORE the
  chunk, not the chunk's ids: the engram hash still needs the chunk's own ids, so the readback stays; only its form
  changes.
- Change: `tt/runners/adapter.py::_host_ids` under SINGLE_IDS_READBACK=once (default) enqueues column 0's SP row reads
  back to back (`ttnn.from_device(..., blocking=r == sp - 1)`), one wait; per_row = the old blocking to_torch loop.
  Setting in tt/settings.py; call-time (hooks.batch_call_settings + the batch_call_apply snapshot refresh, DS41-314).
- Iteration on a piece: the readback alone on the held model's runtime (tests/perf/test_pf3_ids_readback.py, no
  forward, no KV: seconds after the load). The PK.1 probe ran only single_slot for the walls.
- Measured: readback alone 1.70 -> 0.62 ms (51,200) / 1.53 -> 0.58 ms (1,024,000), ids identical. Serving-entry
  device times unchanged; walls within noise (results/PF.3_report.md). The saving is ~1 ms, not the brief's 1.5-3 ms:
  the first read still waits for the device's backlog. Only the 7 later round trips go.
- Per-chunk values touched (rule 20): none reaches the device differently. start / end feed only the host un-shuffle
  (server_rows(start), PAD tail), as before. No program, allocation or op changed.
- Gotcha (DS41-314): a probe that flips a call-time switch on the held model sets settings.snap[key] only. My first
  probe run called settings.refresh(); that was harmless only because the model had loaded in that same request's
  environment. The probe was fixed before the measure.
- `measure --task PF.3 --part test`: test_no_rebuild rc 0, test_skip_positions rc 0, no failed check.
- Re-run: see results/PF.3_report.md "Re-run".
- `measure --task PF.3` (final, after the last code edit): test_no_rebuild rc 0, test_skip_positions rc 0, no failed check.
