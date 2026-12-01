# indexer_score (fork)

- Source: `ttnn/cpp/ttnn/operations/experimental/indexer_score`
- Source SHA: `2761111778f18601772ccce3a8e03b8c0fe8ea8d`
- Python: `ttnn.bringup.*` (was `ttnn.experimental.*`)
- Forked for: hy4_preview_d_p C.dense_full.indexer
- Used by: hy4_preview_d_p, glm53_flash_d_p

Mechanical fork changes (fork_op.py): namespace `ttnn::operations::bringup`, CMake target `ttnn_op_bringup_indexer_score`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on (default = source behaviour).
- Why: the symptom it fixes or the feature it adds.
- Needed by: <model> <task>
- Files: <paths inside this folder>
-->

### fp32 DEST for DSA scoring (opt-in), with the mask srcA reconfig it needs
- What: `indexer_score_dsa` / `ring_indexer_score_dsa` accept `compute_kernel_config.fp32_dest_acc_en=True` for DSA
  scoring (num_groups 1, block_size 0, learned gates); MSA and block pooling still reject it. The factories already
  sized DEST (4 tiles half-sync) and the qk / accumulator CBs (Float32) for fp32 DEST; the device op only forbade it.
  The compute kernel gains one `reconfig_data_format_srca(cb_qk, cb_mask)` before the causal mask on the non-fused
  path, compiled only under `INDEXER_SCORE_FP32_DEST`, a define the host sets only when fp32 DEST is on. Default
  (fp32_dest_acc_en False) = the source behaviour, the same kernels, defines, compile args and CBs.
- Why: on the Hy4 layer-0 indexer golden (s4096 chunk 1, 32 heads x 128, top-2048 of 4096 keys) the source op's
  logits have rel error 0.024 vs fp32 (every row ~1.7% low: the bf16 DEST MAC truncates; plus ~1.5% per product from
  the blocked custom multiply, see below) and the top-k set overlap is 0.985, under the 0.99 gate. With fp32 DEST
  alone the mask broke: the mul phase leaves srcA in cb_qk's format (Float32 under fp32 DEST) and the bf16 -inf mask
  tiles were unpacked as fp32 (rows 16..31 of full tiles unmasked, diagonal tiles wrong, -inf in causal cells). With
  the reconfig, at k_chunk 32: logits rel 0.0036, overlap 0.99708 (fp32 scores rounded to bf16: 0.99705).
- Note (unchanged, documented): with k_chunk_size > 32 the head reduction uses the blocked custom bcast-col multiply
  (`_llk_math_bcast_cols_reuse_custom_`), which issues one ELWMUL per face with no fidelity phases, so it multiplies
  at LoFi-like precision whatever the requested fidelity (HiFi2 and HiFi4 gave the same logits). k_chunk_size 32
  takes the per-column path, whose `mul_tiles_bcast_cols` honours the fidelity. Random inputs, 32 heads: per-column
  fp32 DEST rel 0.0019, bf16 DEST 0.0118; blocked fp32 DEST 0.029, bf16 DEST 0.023.
- Needed by: hy4_preview_d_p C.dense_full.indexer
- Files: device/indexer_score_device_operation.cpp (validate), device/indexer_score_program_factory.cpp and
  device/ring_indexer_score_dsa_program_factory.cpp (the define), device/kernels/compute_indexer_score.cpp (the
  reconfig), tests/unit/test_fp32_dest.py; tests/source.yaml (source selection; the one expected divergence is
  test_indexer_score_rejects_fp32_dest_acc).

### Build fix after fork_op.py
- What: `ttnn::experimental::bringup::ccl::` back to `ttnn::experimental::ccl::` (FusedOpSignalerMode,
  AllGatherFusedOpSignaler) in device/ring_indexer_score_dsa_program_factory.cpp: fork_op.py nested a sibling op's
  namespace reference.
- Needed by: hy4_preview_d_p C.dense_full.indexer
- Files: device/ring_indexer_score_dsa_program_factory.cpp

### Value repr for IndexerScoreProgramConfig
- What: `IndexerScoreProgramConfig.__repr__` returns
  `IndexerScoreProgramConfig(q_chunk_size=.., k_chunk_size=.., head_group_size=..)` (was the default
  `<... object at 0x...>`). No op change.
- Why: the fork-call capture (models/demos/common/bringup/testing/fork_capture.py) records non-tensor arguments by
  str(), so every captured ring_indexer_score_dsa call had a new signature on every run and no test case could match
  it. With this repr (and a value repr for the global semaphore handle, set in ttnn/ttnn/bringup/__init__.py) the
  model's three per-layer calls collapse to one stable signature.
- Needed by: hy4_preview_d_p O.1
- Files: indexer_score_nanobind.cpp

### Tests: fork test suite with a first model case
- What: `tests/` model-case suite (cases.py, reference.py, test_indexer_score.py) with a random-input case for the
  ring_indexer_score_dsa call hy4_preview_d_p makes (2x2 mesh, SP 2 x TP 2, 4-chip striped block-cyclic key cache,
  q 1280 rows x 32 heads x 128, T 56320, chunk start 51200, HiFi4 + fp32 DEST, q 64 x k 32) (bringup-fork-tests
  skill). No op change.
- Why: task O.1, every call a model makes to a fork gets a case.
- Needed by: hy4_preview_d_p O.1
- Files: `tests/cases.py`, `tests/reference.py`, `tests/test_indexer_score.py`

### Upstream bug fixes ported (source @ `73027b6e6ff`, 2026-10-01)
- What: three source fixes since the fork's SHA, applied unchanged (fork namespaces kept):
  (a) #56992 / #58363 fused full-mesh validation checks per-device sequence EXTENTS (K-local x ring = gathered K;
  Q and weights share Sq) instead of shard placements, which under-counted for activations whose shard dim names the
  axis they were created on (`indexer_score_device_operation.cpp`, both entry points);
  (b) #58363 full-mesh causal geometry on mid-slab chunk starts: queries regroup into (SP rank, TP window) via
  `query_geometry_split` / `query_geometry_ranks` (`indexer_score_host_common.hpp`), and the ring factory hands the
  reader the same split and ranks (`ring_indexer_score_dsa_program_factory.cpp`);
  (c) pooled-output scratch rows strided at the full unit width so each row's NoC write keeps its destination's
  alignment, also for a partial last k-band (`kernels/writer_indexer_score.cpp`).
  Not taken: #58122 (GLM-5.2 -> 5.3 comment rename only).
- Default behaviour: (a)/(b) only change the fused full-mesh mode (hy4's ring call is not full-mesh); (c) changes
  only block-pool output layouts the source wrote misaligned.
- Needed by: rebase onto origin/malimpic/llk_helper_library_rebased_0110_2 (keep the fork's bug fixes current)
- Files: `device/indexer_score_device_operation.cpp`, `device/indexer_score_host_common.hpp`,
  `device/kernels/writer_indexer_score.cpp`, `device/ring_indexer_score_dsa_program_factory.cpp`

### Upstream sync to source @ `bdc576fa652` (2026-10-12): compressed-key indexer, MSA KV dedup
- What: a 3-way merge (base = fork_op.py's mechanical copy of the source @ `73027b6e6ff` without #58122, the fork's
  last sync; theirs = the same copy @ `bdc576fa652`; ours = this fork), no conflicts, of #57194 (compressed-key
  indexer_score and the CSA indexer), #58812 (MSA index_k cache stored once over TP), and #58122 (GLM-5.2 -> 5.3
  comment rename, skipped at the last sync). The fork is now the source @ `bdc576fa652` plus its own changes.
- Default behaviour: the fork's own changes (opt-in fp32 DEST for DSA scoring, k_chunk 32, config `__repr__`) are
  kept; the new source modes are opt-in.
- Needed by: rebase onto origin/llk_helper_library @ `bdc576fa652` (2026-10-12)
- Files: 12 merged files under `device/` and `indexer_score_nanobind.cpp`

### Tests: glm53_flash_d_p ring case (O.1, 2026-10-13)
- GLM's captured ring_indexer_score_dsa call (2x2 full-mesh snake ring, key_compression_ratio 4, chunk start 51200, kv_len 14080) replaces its planned 2x4 sig-None case, with a new `test_ring_indexer_score_dsa_key_stride` model-case test; the 2x4 config moved inline into `tests/unit/test_key_stride_ring.py`. No op change.

### key_compression_ratio 2 and natural_query_blocks (opt-in), 2026-10-16
- What: (a) `key_compression_ratio=2` accepted by `indexer_score_dsa` / `ring_indexer_score_dsa` (the validations
  allowed 1 or 4; the mask, partial-mask index and work split were already generic for any ratio dividing 32: ratio 2
  gives residues {0, 16}). The refusal text keeps its old prefix ("must be 1 or 4, or 2 in the bring-up fork"), so
  the source's and the fork's refusal tests match unchanged. (b) `ring_indexer_score_dsa(..., natural_query_blocks=
  False)`: True = the queries are NATURAL contiguous blocks at any tile-aligned start (device at SP rank d, TP rank c
  holds positions chunk_start_idx + d * block_cyclic_chunk_local + c * Sq + [0, Sq)) while the keys keep the
  block-cyclic cache layout: `device_causal_geometry` returns that linear diagonal with no straddle. New attribute
  `natural_query_blocks` (hashed), refused without a block-cyclic layout on an axis ring and with the metadata
  (`chunk_start_idx_tensor`) path. Default False = the source's rotation-exact geometry; ratio 1 / 4 untouched.
- Why: DeepSeek-V4.1's index keys pool 2 tokens (causal t < (pos + 1) // 2). Its layers compute natural blocks of
  the chunk (row r = positions start + r W) at every 32-aligned start (serving contract), while the served index-key
  cache is block-cyclic by position. The source geometry assumes the server's rotated query order at a mid-slab start:
  at start 32 on 2x2 (S 2048, W 1024, Sq 512) 16384 future columns of one device came out finite
  (tests/unit/test_natural_query_blocks.py with the option off). With it: every start (0, 32, 1088, 2048, 2592, 4064)
  masks exactly, visible columns PCC 0.9999985, rel 0.00186 vs fp32 torch on the same bf16 inputs; the model's
  component gate C.enc_source.indexer err 0.0174 <= 0.0329.
- Regression, option off: tests/unit 17 passed, 1 skipped (the 2x4 case on this 2x2 box); model cases 2 passed;
  fork_source 134 tests, 0 regressions vs baseline (the one failure is the recorded test_indexer_score_rejects_fp32_dest_acc).
- Needed by: deepseek_v41_flash_d_p C.enc_source.indexer
- Files: device/indexer_score_device_operation.cpp (validations, launch, ring entry, hash),
  device/indexer_score_device_operation.hpp, device/indexer_score_device_operation_types.hpp,
  device/indexer_score_host_common.hpp (geometry), indexer_score_nanobind.cpp, tests/unit/test_natural_query_blocks.py

### Block epilogue: block_bias / block_max_out / block_max_pin (opt-in), 2026-10-20
- What: `ring_indexer_score_dsa(..., block_keys=0, block_bias=None, block_max_out=None, block_max_pin=False)`. With
  `block_keys` > 0 (a divisor of 32; exactly when a tensor is given) the WRITER works on each untilized score strip in
  L1 before its rows go out, per fragment of consecutive logical key tiles: `block_bias` [1, 1, Sq, NB] bf16
  TILE (NB block_keys >= T, NB % 32 == 0; a strip reads its row block's bias tile(s), 2 KB each, issued before the
  strip arrives and kept while the next strip needs the same tile): every score of a block (block_keys adjacent
  logical keys) whose bias is nonzero (-inf) is written -inf, 0 keeps it;
  `block_max_out` [1, 1, Sq, NBm] fp32 ROW_MAJOR (NBm block_keys >= T, NBm % 4 == 0, block_keys <= 8 so a tile's run
  is 16-byte aligned), written in place: the max of each block's written bf16 scores, exactly widened to fp32, for
  the blocks of the first kv_len keys (later columns untouched); `block_max_pin`: +inf there at each query's own
  block (its newest visible key (pos + 1) // ratio - 1). New attributes `block_keys`, `block_max_pin` and
  tensor_args `block_bias`, `block_max_out` (presence and widths hashed); the factory adds the writer define
  `INDEXER_SCORE_BLOCK_EPILOGUE`, two scratch CBs after every other CB, appended writer CT args and two common args
  after the shard order, only when the option is on. Off (default): the same kernels' code paths, args and CBs.
- Why: DeepSeek-V4.1's candidate pool (layer 20: max over each block of 8 keys of the [Sq, T] scores, the newest
  block pinned) took 8 strided slices of [512, 55296] bf16 + 7 maximum + the pin ops (~9 ms of a chunk, glue report
  item 3); its re-index layers (24-36) added a 0 / -inf block bias by repeat_interleave x 8 + add (~3.2 ms, item 8).
- Speed (2x2 p150, layer 20's shapes: Sq 512 x 32 heads x 128, T 55296, kv_len 55296, HiFi2 + fp32 DEST, q 64 x k
  32, 30 synced calls): plain 1.68 ms; + block max and pin 1.96 (first scalar version 3.07: per-value branches and
  16-bit loads; now 32-bit loads and Zbb max / min on the fp32 bit patterns); + bias 1.69 (first version with
  ROW_MAJOR bias rows, one 64-byte read per query row per strip: 2.16). In the model (P.16 plain profile) the indexer
  section fell 25.15 -> 12.94 ms a chunk.
- Exactness: tests/unit/test_block_epilogue.py (2x2, ratio 1, natural blocks, block-cyclic keys, T 6144, starts 0 /
  32 / 1088 / 2048 / 2592 / 4064, block_keys 8 and 4): biased scores, block maxes (plain and biased) and the pin equal
  the plain call's scores bit for bit; columns past kv_len / block_keys keep a sentinel; 7 refusals. Negative
  controls by hand (a corrupted max, a bias that skips a key): both fail.
- Needed by: deepseek_v41_flash_d_p P.16
- Files: device/indexer_score_device_operation_types.hpp, device/indexer_score_device_operation.hpp,
  device/indexer_score_device_operation.cpp (launch validation, hash), device/ring_indexer_score_dsa_program_factory.cpp,
  device/kernels/writer_indexer_score.cpp, indexer_score_nanobind.cpp, tests/unit/test_block_epilogue.py

### Tests: deepseek_v41_flash_d_p ring cases (O.1, 2026-10-23)
- What: 3 random-input cases for the ring_indexer_score_dsa calls deepseek_v41_flash_d_p makes (2x2, natural query
  blocks, last chunk of 55296 tokens, HiFi2 + fp32 DEST: ratio 2; ratio 1 with block_bias; ratio 1 with block_max_out
  + pin), run by test_ring_indexer_score_dsa_ds41 (excluded from the key-stride test): -inf / finite exact, visible
  scores within noise_limit with the FPU's operand bits at HiFi2 (reference.dsa_score_at(fidelity=): measured 7.7e-3,
  the model's own 7.7e-3, limit 1.55e-2), block max bit-exact vs the op's own scores, determinism with fresh k / max
  buffers. No op change.
- Why: task O.1, every call a model makes to a fork gets a case.
- Needed by: deepseek_v41_flash_d_p O.1
- Files: tests/cases.py, tests/reference.py, tests/test_indexer_score.py
- Follow-up (O.1 attempt 4): test_ring_indexer_score_dsa_ds41 writes every call's fresh k buffer (garbage) before the
  first call is enqueued. Writing it from the host per call raced: a peer that finished call N starts N+1 and writes
  its shard into this chip's new buffer while this chip still runs N; the host write queued after N then overwrites
  it. Probe (ratio 2 case, 2 cycled semaphore sets): 4 of 299 calls on chip 3 (the most causal work) wrong on all
  13824 remote-shard columns (or a few tiles); pre-written buffers 0 of 299 and 0 of 599. The model's buffer is
  written once at load (tt/indexer.py _kbuf). No op change. The hy4 / glm53 ring tests (_call, _call_key_stride)
  still write per call (latent; they passed). DS41-111.

### Upstream sync to source @ 6b80daf43e3 (rebase onto llk_helper_library, owner: full sync, 2026-10-27)
- Taken: two kernel include changes, the arch read from the device. Clean merge, no behaviour change.

### q / k as bfloat4_b
- What: q and k (and k_local) may be BFLOAT4_B (validation; the CB formats come from the dtypes, not a bf16 / bfp8
  switch). The default fidelity is LoFi when both are block float (bfloat8_b or bfloat4_b), else HiFi2, as before for
  bfloat8_b; a caller config overrides it (DeepSeek-V4.1 passes HiFi2: at LoFi the gate step reads relu(q.k) with 4
  bits).
- Why: deepseek_v41_flash_d_p lowbit, the index keys and query at the reference's fp4 width (owner 2026-10-29). bf16 /
  bfloat8_b programs unchanged (same formats).
- Tests: two ds41 ring cases (2x2, ratio 2 / 1, 55296-token context) with bfloat4_b q / k on the host packer's grid
  (`reference.bfp_grid`): within the noise limit, deterministic. Whole folder: 27 pass, 1 skipped (test_key_stride_ring
  needs 8 devices).
- Time, one p150b (indexer_score_dsa, 32 heads x 128, 512 queries, HiFi2 + fp32 DEST): T 27648 787 -> 774 us, T 55296
  1519 -> 1507 us (-1.7 %; compute-bound). The ring's key traffic drops 3.6x (bfloat4_b tile 576 B vs bf16 2048 B), not
  measured on one card.
- Needed by: deepseek_v41_flash_d_p DS41-150 (lowbit phase 1)
- Files: device/indexer_score_device_operation.cpp, device/indexer_score_program_factory.cpp,
  device/ring_indexer_score_dsa_program_factory.cpp, tests/cases.py, tests/reference.py, tests/test_indexer_score.py

### max_grid: the op's cores inside a rectangle (deepseek_v41_flash_d_p FIX.15)
- What: option `max_grid_x` / `max_grid_y` (int, default 0 = no limit) in `ttnn.bringup.IndexerScoreProgramConfig` (indexer_score_dsa, ring_indexer_score_dsa): every program of the op places its cores (and splits its work) inside (0, 0) .. (x - 1, y - 1) of the compute grid. Default: the device's whole grid, the call as before (same program, same hash).
- Why: agent rule 18 (owner 2026-10-30): a Galaxy chassis' power supply trips when a chip's current rises too fast (di/dt); no op may run on more than 110 of a chip's 120 Tensix cores. DeepSeek-V4.1 passes tt/cores.max_grid() = 11 x 10 on a Galaxy, None elsewhere.
- Measured: 8x4 Galaxy, one 5120-token chunk (ring_indexer_score_dsa): 114 -> 110 cores a chip (tests/perf/test_core_audit.py in deepseek_v41_flash_d_p); per-op device time in that model's BREADCRUMBS FIX.15.
- Needed by: deepseek_v41_flash_d_p FIX.15
- Files: device/indexer_score_device_operation.cpp, device/indexer_score_device_operation_types.hpp, device/indexer_score_program_factory.cpp, device/ring_indexer_score_dsa_program_factory.cpp, indexer_score_nanobind.cpp

### natural_query_rows: the queries' own rows per SP rank (deepseek_v41_flash_d_p P.31)
- What: option `natural_query_rows` (int, default 0 = `block_cyclic_chunk_local`) of `ring_indexer_score_dsa` with
  `natural_query_blocks=True`: device (d, c) holds query positions chunk_start_idx + d natural_query_rows + c Sq +
  [0, Sq) (device_causal_geometry, indexer_score_host_common.hpp); the keys keep the cache's block-cyclic layout
  (`block_cyclic_chunk_local`). Tile-aligned and >= Sq, else refused; hashed. Default: the program and its runtime
  arguments as before (the same first query tile).
- Why: DeepSeek-V4.1 DECODER_SKIP=replay128 (owner 2026-11-03): the decoder tail runs the last 128 positions as a
  1024-token chunk (one tile row a chip on 8x4) whose indexers score the index keys the 5120-token chunks wrote (stripe
  640 tokens a SP rank, queries 128).
- Tests: `tests/unit/test_natural_query_rows.py` (BRINGUP_TEST_MESH, 8x4 in P.31): 1024-token queries over keys of
  5120-token chunks at 4 starts, every device vs a float32 reference (future columns -inf, PCC / rel L2), the refusal.
  8x4: pass, 128 (start, device) pairs, min PCC 0.9999984, worst rel 0.00193 (limits 0.9999 / 0.004). The option's
  checks run before the block-cyclic query checks (whose q_isl test reads natural_query_rows when it is set). No fork
  regression suite on the 8x4 (OV-25: F.1 runs it).
- Needed by: deepseek_v41_flash_d_p P.31
- Files: device/indexer_score_device_operation.cpp, device/indexer_score_device_operation.hpp,
  device/indexer_score_device_operation_types.hpp, device/indexer_score_host_common.hpp, indexer_score_nanobind.cpp,
  tests/unit/test_natural_query_rows.py, README.md

### Upstream sync to source @ `107f838f379` (2026-11-05): full sync, is_allocated()
- What: a 3-way merge per file (base = fork_op.py's mechanical copy of the source @ `6b80daf43e3`, the fork's last sync / fork point, no skipped commits; upstream = the same copy @ `107f838f379` (origin/llk_helper_library); ours = this fork). 1 file merged clean. Taken (1 commit): `19da1202a49` #62567 (`tensor.buffer() != nullptr` -> `tensor.is_allocated()` in validation).
- Behaviour: none.
- Files: device/indexer_score_device_operation.cpp; README.md (sync SHA)

### P.40 (deepseek_v41_flash_d_p, 2026-11-07): a test case for a bfloat4_b query with bfloat8_b keys
- What: `tests/cases.py` gains `deepseek_v41_flash_d_p-2x2-ring-natural-ratio2-...-q-bfp4-k-bfp8` (ring op, ratio 2,
  q bfloat4_b, k_local and the ring's k buffer bfloat8_b, limits from the noise floor at bfp4 / bfp8 / bf16);
  `test_ring_indexer_score_dsa_ds41` reads optional `q_dtype` / `k_dtype` (default `qk_dtype`) and puts each input on
  its own block-float grid (reference.bfp_grid mbits 3 / 7). The op is unchanged: q and k already take their own
  formats (ring_indexer_score_dsa_program_factory.cpp "q / k bf16, bfloat8_b or bfloat4_b, each in its own format").
- Why: the model's INDEX_K_FORMAT=bfp8 A/B (keys bfloat8_b, query INDEX_Q_FORMAT=bfp4) feeds the op mixed formats.
- Run: not on the 8x4: a 2x2 FABRIC_2D sub-mesh of the Galaxy fails the router handshake (K-68); the model's quick A/B
  on the 8x4 exercises the path (rung last, every layer against the golden). Runs on a 2x2 box / in F.1.
- Files: tests/cases.py, tests/test_indexer_score.py

### PB.3A (deepseek_v41_flash_d_p, 2026-11-20): natural_query_lane and the one-call lanes ring (packed prefill)
- What: two opt-in options of `ring_indexer_score_dsa` (runtime values except the lane -> buffer map):
  `natural_query_lane_lo / hi` (with natural_query_blocks): the devices whose natural chunk offset lies in [lo, hi) score
  at chunk_start_idx + (offset - lo) (one lane of a packed chunk; the others keep today's offsets); `lane_rows`,
  `lane_starts`, `lane_kv_lens`, `lane_buffer`, `k_extra`, `k_local_extra`: ONE fused ring over every lane, each device
  scoring its lane's queries against its lane's key buffer with its lane's start and kv_len; the co-scheduled
  ring_attention all-gather takes up to 4 inputs (every lane buffer's k_local -> k / k_extra), partial readiness off
  (the AG writer's one-input rule), its extent the largest lane's (kv_len); the cache-hit override re-patches every
  input's extent and each range's lane values (lane_attributes, host_common). lane_buffer (lane -> buffer map) is
  hashed: each device's program binds its lane's buffers by position, so a cache hit with another map would read
  the first map's buffers (found on the oracle: packed2's lane 3 read lane 0's keys); one program a map (<= 16).
  Every lane buffer must have k's / k_local's shape: lanes of different key capacities (the AG's per-input extents
  clamped, the override re-patching each input's) scored wrong keys on the smaller lanes (the model's
  tests/packed/test_onecall_sizes.py; cause not isolated); the model takes per-segment rings there.
- Why: deepseek_v41_flash_d_p PB.3A (owner 2026-11-19, PACKED_DESIGN.md s5 v2): the packed chunk's indexer as one call
  instead of one per segment over the full geometry.
- Default: off (hi 0, lane_rows 0): the program and its hash unchanged.
- Run: the model's packed oracle on the 8x4 (tests/packed/test_packed_oracle.py, PACKED_ATTN_ONECALL=on: lanes vs the
  segment alone, bit-identical); no fork unit test on the 8x4 (brief: no fork suites on the 8x4).
- Files: device/indexer_score_device_operation_types.hpp, device/indexer_score_host_common.hpp,
  device/indexer_score_device_operation.cpp, device/indexer_score_device_operation.hpp,
  device/ring_indexer_score_dsa_program_factory.cpp, device/ring_indexer_score_dsa_program_factory.hpp,
  indexer_score_nanobind.cpp, README.md

### PB.3M (deepseek_v41_flash_d_p, 2026-11-20): lane_own_extent, each lane buffer gathered to its own lanes' extent
- What: opt-in `ring_indexer_score_dsa(lane_own_extent=False)` (with `lane_rows`): the lanes ring's all-gather moves
  each lane buffer only to the largest kv_len of the lanes that read it (`lane_buffer_valid_height_tiles`, the per-input
  valid-pages field of the ring_attention all-gather, re-patched every cache-hit call), not every buffer to the call's
  kv_len (the largest lane's). The consumer is unchanged: a lane reads its own buffer up to its own kv_len only, which
  its buffer's extent still covers. The first call of a program (cache miss) gathers the call's extent (correct, as
  before); every later call its own lanes'. Hashed (one program a value).
- Why: deepseek_v41_flash_d_p PB.3M (PACKED_LANE_BALANCE): a mixed packed chunk (61k / 139k / 308k / 547k) moved 4 x
  the 547k lane's index keys around the SP ring; the lanes' own extents are ~1.9 x it.
- Default: off (false): the program, its hash and the gather unchanged.
- Run: the model's packed oracle / walls on the 8x4 (no fork unit test on the 8x4: brief).
- Files: device/indexer_score_device_operation_types.hpp, device/indexer_score_device_operation.cpp,
  device/indexer_score_device_operation.hpp, device/ring_indexer_score_dsa_program_factory.cpp,
  indexer_score_nanobind.cpp, README.md

### PB.7B (deepseek_v41_flash_d_p, 2026-11-20): the lanes ring takes up to 8 key buffers (was 4)
- What: `ring_indexer_score_dsa(lane_rows=...)` accepts up to 7 `k_extra` / `k_local_extra` (8 key buffers, one
  all-gather input each); only the validation limit changed (the ring_attention all-gather and the per-device lane
  programs already handle any input count: one descriptor block an input).
- Why: deepseek_v41_flash_d_p PB.7B (glued packing v2, PACKED_GLUED_ONECALL): a glued chunk holds up to 6 segments and
  its indexer runs with each chip its own lane (lane_rows = rows a chip); with 4 buffers a pass of 5-6 segments took two
  ring calls.
- Default: unchanged for every call with <= 4 buffers (same programs, same hash).
- Run: the model's glued oracle on the 8x4 (tests/packed/test_glued_oracle.py, PACKED_GLUED_ONECALL=on: glued vs the
  segment alone, bit-identical) and walls; no fork unit test on the 8x4 (PACKED_RULES: no fork suites on the 8x4).
- Files: device/indexer_score_device_operation.cpp, device/indexer_score_device_operation_types.hpp,
  device/ring_indexer_score_dsa_program_factory.cpp, indexer_score_nanobind.cpp, README.md

### PB.7C (deepseek_v41_flash_d_p, 2026-11-20): lane_ranges, several query-row ranges a device in ONE ring call
- What: opt-in `ring_indexer_score_dsa(lane_ranges=[...])` (with k_extra / k_local_extra): per device up to 8
  (row_lo, row_hi, buffer, start, kv_len) ranges of its query rows. Kernels (define INDEXER_SCORE_RANGES, named arg
  ranges_base): the reader, compute and writer look up each group's range in their common args
  (`kernels/indexer_score_ranges.hpp`): the reader its key buffers (every buffer's gathered and local address bound in
  its common args) and kv_len, compute its kv_len and causal geometry (chunk_start_tiles = start / 32 - row_lo / 32,
  natural blocks: no straddle), the writer its kv_len and the block epilogue's chunk start. Host: one program a device
  with the call's tensors; the table is built from the call's ranges at creation and re-patched every call in the
  override (the last words of each kernel's common args); every buffer gathered to the largest kv_len of the ranges
  reading it (one slab when none reads it); key multicast off in this mode; partial readiness off (several inputs).
  Only the presence is hashed: no program a range map (the lanes ring hashes its lane -> buffer map).
- Why: deepseek_v41_flash_d_p PB.7C (owner 2026-11-20 16:10, PACKED_GLUED_DYNAMIC): a glued chunk's indexer in ONE
  ring call (PB.7B made a second call for chips holding two segments: 5.6 ms at 139k, 15.8 ms on a 35k-444k mix) and no
  program a layout (fresh AgentX layouts every chunk in serving).
- Default: off (empty): the programs and their hashes unchanged (the new define, named arg, common args and the
  multicast switch are only in the lane_ranges program).
- Run: the model's op test `models/demos/deepseek_v41_flash_d_p/tests/packed/test_ring_ranges_ops.py` (8x4, random
  data, the model's indexer settings): 1128 (chip, range) pairs bit-identical to PB.7B's per-chip lanes calls on
  host-rolled rows (q_chunk 64), scores and the candidate layer's block maxes; two segments meeting inside a chip at
  every tile-row offset, a fresh segment at position 0 mid-chip, short / long histories, six segments in one ring;
  every key buffer scrambled before each call and every call repeated (bit-identical). No fork regression suite on
  the 8x4 (PACKED_RULES).
- Files: device/kernels/indexer_score_ranges.hpp (new), device/kernels/reader_indexer_score.cpp,
  device/kernels/compute_indexer_score.cpp, device/kernels/writer_indexer_score.cpp,
  device/ring_indexer_score_dsa_program_factory.cpp, device/indexer_score_device_operation.cpp,
  device/indexer_score_device_operation.hpp, device/indexer_score_device_operation_types.hpp,
  indexer_score_nanobind.cpp, README.md

### PB.KR (deepseek_v41_flash_d_p, 2026-11-22): keys_gathered, the lane_ranges ring without its all-gather
- What: opt-in `ring_indexer_score_dsa(keys_gathered=False)` (needs `lane_ranges`): `k` already holds every SP shard
  of the keys each device reads (the caller moved them there before the call). The program has no all-gather kernels
  (create returns after the reader / writer / compute; the override skips the AG argument plans and extents), the
  reader (define INDEXER_SCORE_KEYS_GATHERED) never waits on a shard's arrival and reads its own shard from `k` too
  (k_local only fixes the shard geometry), no partial readiness, and the all-gather's reserved worker column computes
  (the factory reserves 0 columns: 11 x 10 = 110 cores on the Galaxy's capped grid instead of 10 x 10). Compute,
  schedule order aside, is the ranges program's: the same scores. Hashed.
- Why: deepseek_v41_flash_d_p PB.KR (OWNER 2026-11-21, option 1, PACKED_KEYS_OWNED): a chip-aligned packed chunk's
  ranges ring moved EVERY segment's keys around the SP ring to every chip (4 x ~62 MB received a chip a layer at 1M);
  the model now sends each segment's decoded keys only to the chips it owns (tt/owned_keys.py, ahead of the layer,
  beside the attention phases) into one gathered buffer and scores locally.
- Measured (8x4, op level, the model's indexer objects and configs, random data, a 1M slot, 4 chip-aligned 2048-row
  segments at 1024000, kv_len 516096; tests/perf/test_kr_probe.py test_kr_score): keys_gathered 9.0-9.8 ms a call vs
  the ranges ring 10.9-11.2 ms (same run); scores over [0, kv_len) bit-identical on every chip (columns past kv_len are
  not written by either program).
- Default: off (false): the programs and their hashes unchanged.
- Run: models/demos/deepseek_v41_flash_d_p/tests/perf/test_kr_probe.py (KR_PARTS=score) and the model's packed oracle /
  fast tier / walls; no fork regression suite on the 8x4 (PACKED_RULES).
- Files: device/indexer_score_device_operation_types.hpp, device/indexer_score_device_operation.cpp,
  device/indexer_score_device_operation.hpp, device/ring_indexer_score_dsa_program_factory.cpp,
  device/kernels/reader_indexer_score.cpp, indexer_score_nanobind.cpp, README.md

### PB.FBM (deepseek_v41_flash_d_p, 2026-11-22): block_max_compute, the 32-key block maxes on the compute kernel
- What: opt-in `ring_indexer_score_dsa(block_max_compute=False)` (needs `block_keys=32` and `block_max_out`, no pin,
  no bias): `block_max_out` is a strip-major `[1, 1, Sq / 32 * NB / 8, 256]` bf16 ROW_MAJOR tensor (512-byte pages of 8
  blocks). Compute (define INDEXER_SCORE_BMAX_COMPUTE), per unit after the causal mask and before the untilize:
  copy_tile + pack_tile of each fp32 accumulator tile to a bf16 tile (cb_bmax_tmp: the untilize's own unpack and packer,
  i.e. the written scores), reduce MAX / REDUCE_ROW of it with a 1.0 scaler (cb_bmax_scaler, made once by the reader)
  into cb_bmax_out (column 0 = each query row's max of the tile's 32 keys). The writer (the epilogue path) copies the 32
  row maxes of each of its strip's tiles into a 64-byte run and writes it to byte (strip x NB + logical key tile) x 64
  (one write per page run) instead of the fp32 8-key maxes of every row. New CBs only in this mode (scaler 1 tile,
  out 2 QC KC tiles, tmp QC KC tiles, scratch KC x 64 B). Hashed; works in the single, lane_ranges and keys_gathered
  forms (the epilogue's fragments as before).
- Why: deepseek_v41_flash_d_p PB.FBM (OWNER 2026-11-22): the writer-core block max (one RISC-V compare a score) made
  the block pre-selected top-k a loss on packed chunks (lane_ranges ring +1.3 ms a layer at 139264) and below ~111k
  keys on single chunks; the compute kernel's FPU reduce costs ~1 % of a unit.
- Exactness: a reduce straight from the fp32 accumulator gave maxes 1 bf16 ulp low on ~1 % of the blocks (8x4 probe,
  DS41-389): the row reduce does not round as the score's pack does; reducing the bf16 copy is exact.
- Measured (8x4, the model's indexer objects, random data, a 1M slot, tests/perf/test_fbm_probe.py, ms a call, same
  run): single ring 139264 off 1.36 / writer max 1.79 / compute max 1.39; ranges (keys_gathered) 1.31 / 2.14 / 1.36;
  at 1024000 9.6 / 12.36 / 12.06 and 9.07 / 11.94 / 11.83 (back-to-back calls; with both new steps disabled the 1M
  call still costs +1.5 ms, i.e. the epilogue's presence, not the reduce; PB.BM saw the writer path +0.67 ms a layer
  in the model vs +2.75 in this probe). Compute maxes vs the writer path's folded maxes: 0 of 132,120,576 differ.
- Tests: tests/unit/test_block_max_compute.py (check_block_max_compute: compute maxes == writer path's == torch on
  every chip, scores unchanged, nothing past kv_len, the strip transpose; ratio 2 and 1; refusals); run on the 8x4
  through the model's probe (check part: 128 chip cases, 4 starts). No fork regression suite on the 8x4 (PACKED_RULES).
- Default: off (false): the programs and their hashes unchanged.
- Files: device/indexer_score_device_operation_types.hpp, device/indexer_score_device_operation.cpp,
  device/indexer_score_device_operation.hpp, device/ring_indexer_score_dsa_program_factory.cpp,
  device/kernels/compute_indexer_score.cpp, device/kernels/reader_indexer_score.cpp,
  device/kernels/writer_indexer_score.cpp, indexer_score_nanobind.cpp, tests/unit/test_block_max_compute.py, README.md

### API port after rebase onto d8954a394ca (reduce_block_max_row_init)
- What: `block_max_pool_batched` calls `reduce_block_max_row_init<block_tiles>(acc_cb, scaler_cb, out_cb)`: main's
  #62521 (5d5bdbbfac1) gave the init the input and scaler CBs before the output CB (the math init configures the ALU
  formats from them on Quasar; on Blackhole `llk_math_reduce_block_max_row_init` ignores them, so the programs do the
  same thing). The same port main made to the stock sdpa (`compute_common.hpp`). Behaviour unchanged.
- Why: after the rebase every compile of compute_indexer_score failed (`no matching function for call to
  'reduce_block_max_row_init<block_tiles>(long unsigned int)'`, -Wtemplate-body), which stopped the model's gate.
- Needed by: deepseek_v41_flash_d_p P1.1 (batching branch baseline after the rebase)
- Tests: tests/unit/test_held_mesh.py (new: test_block_max_compute's checks on the spec's mesh, BATCH_SHARED).
- Files: device/kernels/compute_indexer_score.cpp, tests/unit/test_held_mesh.py

### Upstream sync to source @ `d8954a394ca` (2026-12-01, deepseek_v41_flash_d_p P1.6a): full sync
- Method (rebase-bringup skill section 3): base = fork_op.py's mechanical copy of the source @ `107f838f379` (the last
  sync; not an ancestor of main, but the source there equals main's merge-base `b7856ed3d30`'s: llk_helper_library
  never touched it); upstream = the same copy @ `d8954a394ca` (the branch carries no change to the source: `git diff
  d8954a394ca HEAD -- <source>` empty, DS41-421 checked). `git merge-file` per file: 13 files changed upstream, 6 merged
  clean, 7 with conflicts (below). Full sync: everything upstream did taken.
- Taken (12 commits): `4cfe207b507` #65125 (one program per mesh: the ring factory's per-chip programs merged into one
  with per-device runtime args; the causal geometry words per device, `per_device_runtime_args_words`, set on a cache
  hit with SetRuntimeArgsPerDevice only when a device's value changed; ring ends' shorter AG writer args padded);
  `d339aabc68f` #66265 (the writer posts its score writes to DRAM, waits for them to be flushed instead of acked, and
  ends with a fence: one non-posted write per DRAM bank re-writing the last strip's first words); `82049e56533` #67130
  (ring units dealt to lanes round-robin across waves; `schedule_rotate` and the rotation geometry removed);
  `30f3c5c82bc` #64629 (the full-mesh route proved on a program-cache miss, not in invoke); `19b7182cbda` #61481
  (`full_mesh_outer_axis`: column-major tensor ranks on a full mesh, default 0); `89646f94971` #62458
  (index_cache_num_layers > 0); `d2ec50872cf` #63855 (`mesh_buffer().address()`); `40ceb23eba7` #63829 (the reader's
  multicast into its CB); `a06f7c42416` #63526 (programs bound to their MeshDevice); `4d702e8184b` #64389
  (GetFabricConfig(mesh)); `5d5bdbbfac1` #62521 and `eaaac823501` #67012 (already in the fork by hand since the rebase:
  merged identical, the header conflicts were alignment only).
- Plan's "main since" re-checked: none of #65125 / #66265 / #67130 was in the fork (its ring factory, writer and
  schedule equalled the base on those lines).
- Conflicts and how: include alignment (factory, host_common: upstream's); the nanobind / invoke / declaration
  argument lists (the fork's options, then upstream's `full_mesh_outer_axis` last); the writer (upstream's posted
  writes + fence globals, then the fork's block epilogue block); the ring factory: `build_ring_program_descriptor`
  (fork, lanes) and `resolve_full_mesh_route` (upstream) both kept; shared_variables_t (upstream's per-coordinate
  `device_indices` / `tp_indices` / `geometry` + the fork's `lane`); create_mesh_workload (upstream's per-coordinate
  loop + the fork's lane / keys_gathered lines); the override (the fork's range table and lane kv_len + upstream's
  per-device geometry, computed from the lane's attributes).
- By hand: (1) programs are merged only without `lane_rows` / `lane_ranges` (PB.3A / PB.7C): those programs bind each
  device's lane buffers or patch each device's range table on a hit from one device's values a range, so they keep one
  program per coordinate (create_mesh_workload without MergePerDevicePrograms; a TT_FATAL guards one device a range in
  the override). Every other call (the model's single-request ring, with or without the block epilogue) is merged
  when the per-chip descriptors differ only in runtime args (the adapter falls back to per-chip programs otherwise).
  (2) the block epilogue's block-max writes stay non-posted (the fence covers only the score writes' banks); since the
  strip's own wait now flushes the posted writes only, the epilogue flushes the non-posted ones
  (`noc.async_writes_flushed()`) before it rewrites its max scratch (`cb_ep_max`), and the kernel's last
  `async_write_barrier` acks them, as before.
- Grep after the merge: no `prim::bringup::`, no `bringup::bringup`, no `ttnn::experimental::bringup::ccl`; the fork's
  `#ifdef`s (INDEXER_SCORE_BLOCK_EPILOGUE / BMAX_COMPUTE / RANGES / KEYS_GATHERED / FP32_DEST) re-checked on every path
  upstream touched (DS41-420): upstream added no `#else` branch.
- Kept: key_compression_ratio 2, natural_query_blocks / natural_query_rows / natural_query_lane_*, the block epilogue
  (block_keys, block_bias, block_max_out, block_max_pin, block_max_compute), lanes (lane_rows, k_extra, lane_own_extent,
  lane_ranges, keys_gathered), max_grid, fp32 DEST, bfloat4_b q / k.
- main's block_max8 (OV-94: tt_metal/hw/inc/api/compute/experimental/block_max8.h, #59924 SFPU / #60813 GMPOOL) not
  used: it pools groups of 8 consecutive scores of a BF16-DEST tile (128 maxima a tile) and refuses FP32 accumulation
  ("runtime FP32 accumulation ... unsupported"); this fork's block_max_compute needs 32-key blocks (one tile row: 32
  maxima a tile, BSEL_BLOCK) from a kernel that scores with fp32 DEST (the model's DSA scoring, fp32_dest_acc_en), and
  reduces the bf16 copy of each accumulator tile (DS41-389: exact). Using block_max8 would need bf16 DEST for the whole
  scoring kernel (a precision change) and a second fold of 4 groups (the writer path's w8 + fold, which PB.FBM
  replaced). The writer path (block_keys 8, fp32 maxes on the RISC-V) is not a compute-kernel path either.
- Behaviour: values unchanged (scheduling, write mode and program merging; checked bit-identical below). Host: one
  program for the mesh on the merged calls.
- Tests (8x4, the model's tests/test_indexer_resync.py on the resident runner's held model, 0 model loads): the fork's
  own model-case body (test_ring_indexer_score_dsa_ds41) at the model's 8x4 shapes (chunk 8192, ratio 2 and 1, bfp4 q /
  bfp8 k) vs float64 torch + determinism; check_block_max_compute on the mesh; the model's own calls (single, single +
  block_max_compute, the ranges ring with keys_gathered, at 0 / 51200 / 139264 / 524288) hashed before and after the
  sync. No fork regression suite on the 8x4 (Phase 1 rule).
- Measured (8x4): the fork cases pass vs torch (before and after); 128 block-max cases pass; the model's calls 11 of
  11 bit-identical before vs after; host a cached single-request call 108-190 -> 50-64 us (one program for the mesh),
  the ranges calls ~110-125 us both (per-chip programs); device a call flat (139264: 1.318 -> 1.331 ms). The model's
  gate (P1.6a): layer records 0 of 91 differ vs P1.5d; the indexer section -0.13 ms a single chunk, flat packed.
- Files: device/indexer_score_device_operation.{cpp,hpp}, device/indexer_score_device_operation_types.hpp,
  device/indexer_score_host_common.hpp, device/indexer_score_program_factory.cpp,
  device/ring_indexer_score_dsa_program_factory.{cpp,hpp}, device/ring_indexer_score_schedule.hpp,
  device/kernels/{compute,reader,writer}_indexer_score.cpp, device/kernels/indexer_ring_schedule.hpp,
  indexer_score_nanobind.cpp, README.md, ../INDEX.md.

### ccl_beyond_grid: the fused all-gather's workers past max_grid (P1.6d)
- What: `IndexerScoreProgramConfig.ccl_beyond_grid` (default False = the program it was). With it, max_grid set, the
  fused all-gather present and the device grid holding the reserved column(s) right of max_grid, the ring factory
  keeps every max_grid column for the score and lays the workers from column max_grid_x down (COL_MAJOR, as before);
  `ring_compute_cols` (device_operation_types.hpp) is the one place that decides, shared by the factory and the
  performance model. The workers' global semaphores already cover the whole grid (the model's tt_ccl).
- Why: agent rule 18 (owner 2026-12-01): at most 110 cores of a Galaxy chip run MATMUL; a fused op caps only the cores
  of its matmul phases. Before, max_grid 11 x 10 held the workers too: 10 x 10 = 100 score cores + 1 worker column.
- Needed by: deepseek_v41_flash_d_p P1.6d
- Files: device/indexer_score_device_operation_types.hpp, device/ring_indexer_score_dsa_program_factory.cpp,
  device/indexer_score_device_operation.cpp, indexer_score_nanobind.cpp, README.md

### Port of the entries above to model_bringup (MB.P1A)
- What: the batching branch's P1.1 changes to this fork (a4a2644508b), brought over unchanged: the fork files were
  identical on both branches (the code hunks applied cleanly).
- Why: model_bringup has the same rebase onto d8954a394ca and the same breaks (DS41-409 / DS41-411 on this branch).
- Needed by: deepseek_v41_flash_d_p MB.P1A (model_bringup Phase 1 step 1)
- Run: the MB.P1A gate (test_determinism, 40 layers, chunk 5120), which builds the fork's kernels.

### Brought to model_bringup (2026-12-01, deepseek_v41_flash_d_p MB.P9)
- What: the batching branch's Phase 1 step 6a / 6d for this fork (50c8e9fac69, 9babf6954a1), brought to model_bringup in MB.P9's one
  batch (OWNER 2026-11-30 Phase 1 step 9): the batching tip's fork taken whole (code, README, this file): this branch's fork was the batching one minus the packed options (natural_query_lane_*, lane_rows / lane_ranges / keys_gathered and their kernels), so a per-file merge would have re-cut the #65125 factory by hand; those options come along, default off (no caller on this branch). ccl_beyond_grid (P1.6d) is used here (tt/indexer.score_config).
- Why: one fork state on both branches (op maintenance only; the single-request path runs the same op code at 8192).
- Needed by: deepseek_v41_flash_d_p MB.P9 (model_bringup)
- Checked: the MB.P9 gate (40 layers, chunk 5120: determinism, ladder, cross_branch vs MB.P1).
