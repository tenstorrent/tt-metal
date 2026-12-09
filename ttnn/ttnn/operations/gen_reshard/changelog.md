# Changelog: gen_reshard

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). PULL regime: each out-block holder pulls the pieces of in0 overlapping its block straight into its out shard. Two issuers per core, piece walk on device, maximal runs, one read barrier per issuer, no CB, no compute kernel, one `ttnn.generic_op` dispatch. The NoC per issuer comes from a route-model (`balanced`) policy.
- **SUPPORTED at Phase 0**: dtype=[bfloat8_b], layout=[TILE_LAYOUT], no shape-derived axes, every legal BLOCK_SHARDED L1 placement pair. `TARGET − SUPPORTED = ∅`.
- **Accuracy achieved**: bit-exact. PCC=1.000000, max_abs_err=0, mean_abs_err=0, relative RMS=0, max ULP=0, 0 bit mismatches, got/true ratio 1.0 everywhere. Measured on 4 placement pairs (P, I3, I5, O1) of the production shape via `test_gen_reshard_precision_baseline.py`.
- **Golden suite at Phase 0**: 9 / 9 registry cells passing (12 / 12 tests incl. 3 data-distribution regression tests). Verifier CLI: 0 supported_fail, 0 xpass_drift, 0 xfail_wrong_mode (`eval_results/gen_reshard_verifier/verifier_report.json`).
- **Perf at Phase 0 (P, Blackhole)**: 1637 ns Tracy `DEVICE KERNEL DURATION` (warm median); 1980–2041 ns golden `device_kernel_ns`; stock 1990 ns.
- **Issues encountered**:
  - Verifier fixes. `_build` now takes the issuer count from the plan, so the knob is read once per build.
  - Adopted the working-tree reader change that moves arg loads inside the `RESHARD-ISSUE` zone (BB-21).
  - Removed a broken untracked scratch test (`probes/test_floor_scratch.py`) whose `/tmp` kernel source no longer exists.
  - No drift fixes were needed.
- **Tests added**: `test_gen_reshard.py`, `test_gen_reshard_precision_baseline.py`, `test_gen_reshard_device_perf.py`, `test_gen_reshard_noc_policy_perf.py`

## Refinement 1 — Cut P's busiest NoC link
- Date: 2026-11-27
- What was done:
  - Checked the route model against the device first. Single-call A/B, then 5-call medians, device kernel ns. The model's busiest link ranks the per-issuer policies the same way the device does on P: fixed 104 → 2456, wrap_free / balanced 64 → ~1660, split/issuer 48 → ~1510. It does not rank the intra-issuer `cut` shape. `cut` lowers the modeled link to 40 but measures 1698 on P (no win) and 2007 on I5 (+20% vs 1671).
  - Ablation of the cut: an issuer that reads its rows as two segments on one NoC costs nothing (P 1501). A cross-NoC cut at the same modeled busiest link (48, wrap weight 2) costs +330 cycles of issue time per issuer (P 1671). So the cost is switching NoC inside one issuer, which the model (response bytes per link) cannot see.
  - Shipped the per-issuer p-norm search as the default: `SPLIT_SHAPE` changed from `cut` to `issuer`. P's busiest link drops from 64 to 48. The greedy `balanced` policy had stopped at 64 in a local optimum, so per-issuer choice was not floored there. The search stays at 48 from 12 random starts.
  - `cut` stays a live, non-default knob. Added `SPLIT_WRAP_WEIGHT` (default 1.0, plan unchanged, in the cache key). It weights wrapped routes in the split search. At 2.0 it stops the I5 cut regression, but it also drops the wrapped single-issuer moves that win on P.
  - No kernel change, no CB change, and the L1 ledger and data-movement budget are unchanged.
  - Reused: the existing split search, segment encoding and kernel. Added: the default flip, the wrap-weight knob, and perf-test repeat/filter env vars with three new settings. Also added host-only device-log and A/B summarizers under `probes/`.
- Perf (Blackhole, 1350 MHz):
  - Fresh kernel cache, 5-call medians, Tracy `DEVICE KERNEL DURATION`, Phase-0 `balanced` → new default:

    | case | before (ns) | after (ns) | change |
    |---|---|---|---|
    | P | 1641 | 1532 | −6.6% (two earlier sessions: −9% to −10%) |
    | O1 | 2845 | 2688 | −5.5% |
    | I0 | 930 | 933 | unchanged |
    | I3 | 2209 | 2202 | unchanged |
    | I5 | 1693 | 1686 | unchanged |

    I0, I3 and I5 plans are identical to Phase 0's.
  - Golden `device_kernel_ns`, same-session control → new default: P test_op 1996 → 1782 (−10.7%), P loose 1942 → 1821 (−6.2%), O1 3087 → 2833 (−8.2%).
  - Stock is 1990 ns.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on P, I0, I3, I5, O1. Every acceptance and A/B call asserts bit equality.
- Golden test progress: the slice that was run passed 4/4: P test_op, P loose, O1 test_op, and the I0 placements_one_process loose case, which covers the I3/P/O1/P/I5 cache keys. The full suite is the harness's run.
- Issues encountered: the tree's default before this refinement was `split`/`cut`, which regressed I5 (+20%) and did not beat `balanced` on P. Launch skew (~600–750 cycles, dispatch side) moves single-call P numbers by ±4%, so every decision used 5-call medians. The device log reports physical NoC columns (2 harvested Tensix columns), while the model uses translated ones. Column order is the same in both, so modeled link maxima are unchanged.
- Tests added: no new test file. `test_gen_reshard_noc_policy_perf.py` gained `G6_PERF_REPEATS` / `G6_PERF_PLACEMENTS` / `G6_PERF_SETTINGS` and three settings: `split_issuer2_halved` (same-NoC segment ablation), `split_issuer2_w2` and `split_cut2_w2`.

## Refinement 2 — Trim P's per-issuer fixed cost and co-tune issue order
- Date: 2026-11-27
- What was done:
  - Attributed P's issuer timeline first, using a zoned probe copy of the kernel (`probes/make_zoned_kernel.py`) and per-core Tracy timelines.
    - Each `noc_async_read` costs ~60–100 cycles to issue, even on I0's idle NoC. It is ~25 instructions, six of them NIU register stores, plus a command-buffer poll.
    - Each piece adds ~95 cycles. Setup before the first read is ~250 cycles.
    - BRISC starts 86–152 cycles after NCRISC on every core.
    - In dynamic NoC mode each RISC's read barrier waits on the NIU's shared response counter. So both issuers of a core end together, at BRISC's last read + ~300 cycles.
    - Before this refinement, P's critical path was BRISC's issue loop.
  - **Shipped `STATEFUL_READS` (default on).**
    - Per piece, `noc_async_read_one_packet_set_state` once, then `noc_async_read_one_packet_with_state` per row: 3 register stores instead of 6.
    - Compiled in only for placement pairs that have per-row runs whose shard row fits one packet (the ≤ 15-tile cap). I0/I3/I5 (merged 16-tile runs) build the plain kernel, byte-identical to before.
    - A 4-row piece now issues in ~180 cycles instead of ~330.
  - **Shipped `EARLY_FIRST_RUN="single_run"`.**
    - The walk's first run (page id, out offset, bytes, NoC: 4 O(1) per-core args) is issued right after the accessor is built, and the walk then skips it.
    - Enabled only when every issuer reads exactly one run. That run is then all of the issuer's work, and the walk is dropped.
    - `"on"` (every issuer) is a live knob. It measured +5–6% on P: an extra address resolution on an issue-bound RISC.
  - **Built, measured and parked as live non-default knobs**, all correct (bit-exact on all five placements):
    - `ISSUER_SPLIT="runs"` (mid-row cut with a start lag): P +2–10%; the cut adds a piece to both issuers.
    - `ISSUER_SPLIT="balanced"` (modeled row cut, and which RISC takes which half, `ISSUER_COST`): P +3% over stateful, I0 +22%, I3 +10%.
    - `PIECE_ORDER="stagger"` (bank_stagger): P +4–7%.
    - `PIECE_ORDER="local_last"`: P +6–10%.
    - Ablation: two same-NoC segments per issuer cost nothing (P 1409 = 1409). So the order itself is what loses, not segment overhead; the natural top-left start is fastest.
  - Kernel: explicit block-column origin arg, a NoC bitmask for barriers (any segment count), the stateful branch and the early-run branch. Host: issuers are lists of rectangles (segments); three new knobs plus the cost model are in the cache key.
  - Reused: the segment encoding, the NoC search and the kernel walk. Added: the knobs above, `has_row_runs` / `first_run_args` / `early_first_run`, `issuer_rects` / `order_rects`.
  - No CB, L1 or data-movement-budget change: same runs, same bytes.
- Perf (Blackhole, 1350 MHz, Tracy `DEVICE KERNEL DURATION`, medians of 3):
  - Fresh kernel cache, same session. `plain` is the Refinement 1 issue path; `default` is the new defaults:

    | case | plain (ns) | default (ns) | change |
    |---|---|---|---|
    | P | 1533 | 1408 | −8.2% |
    | I0 | 913 | 904 | −1% |
    | I3 | 2241 | 2199 | −1.9% |
    | I5 | 1653 | 1651 | 0% |
    | O1 | 2593 | 2558 | −1.4% |

  - Stateful alone on P in four other sessions: −7.1%, −6.9%, −9.0%, −9.4%.
  - `single_run` on the I cases in one session: I0 −5%, I3 −2.7%, I5 −2.8%. In the fresh-cache session it was within noise.
  - Golden `device_kernel_ns`, same-session control → new (two runs): P test_op 1829 → 1718 / 1768; P loose 1831 → 1737 / 1779; O1 3184 → 2994 / 2828; I0 998 → 913 / 930.
  - Refinement 1 recorded P at 1532 (Tracy) and 1782 / 1821 (golden).
- Bottleneck now: 53 of 64 P cores finish issuing >350 cycles before their last data lands, and end times cluster at ~1750 cycles regardless of launch time (71–529 cycles). P is link-bound on NoC1's westward row links (Refinement 1's busiest link: 48 tiles ≈ 816 cycles, fed below saturation), plus ~450 ns of dispatch launch skew. The late-launched west cores are still issue-bound.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on P, I0, I3, I5, O1. Every acceptance, A/B and golden call asserts exact equality.
- Golden test progress: the slice that was run passed 7/7: test_op P/I0/I3/I5/O1, P loose, and I0 placements_one_process (cache keys for I3/P/O1/P/I5). The full suite is the harness's run.
- Issues encountered:
  - The first `runs` split applied BRISC's lag to an empty issuer and handed I0's whole block to one RISC (+22%); fixed.
  - I3 measured +2% with the stateful branch compiled in but never taken, so the switch is path-gated on host.
  - The zoned probe's markers cost ~18 cycles each, and the compiler moves address math across them. Per-piece numbers from it are approximate.
- Tests added:
  - `test_gen_reshard_noc_policy_perf.py` gained 18 settings: `default`, `plain`, `stateful`, `runs_lag1-3`, `stagger`, `local_last`, `balanced`, `st_*` combinations, `early`, `st_early*`, `st_single`, `st_halved`, `zoned`, `zoned_stateful`. All are bit-exact (150/150).
  - `probes/make_zoned_kernel.py` + `probes/kernels/reader_zoned.cpp` (timing probe).

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `gen_reshard` now takes every call form ttnn.reshard takes (same positional and keyword arguments). The generated entry point is kept as `_gen_reshard_strict`; the public `gen_reshard` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `reshard` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 3 — gen_reshard answers every ttnn.reshard call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - `SUPPORTED["dtype"]` widened from bfloat8_b to bfloat8_b, bfloat4_b, bfloat16, float32, uint8, uint16, uint32, int32 (TILE). The kernel already copies whole tile pages by `buffer_aligned_page_size()`, and the stateful path is gated on `in_row_stride_bytes <= NOC_MAX_BURST_SIZE`, so no kernel or descriptor change was needed.
  - Native fallback removed: `_gen_reshard_strict` is the public `gen_reshard`; `NATIVE_FALLBACK`, `FALLBACK_CALLS`, `_prefer_native` and the `ttnn.reshard` call are gone. The golden conftest (read-only for this run) still saves and restores `module.NATIVE_FALLBACK`, so a module `__getattr__` reads that removed name as False. There is no switch behind it. The golden conftest fixture should be deleted by whoever owns the suite. The unit-test conftest fixture is deleted.
  - `gen_reshard` takes ttnn.reshard's argument forms: `(input_tensor, output_memory_config, output_tensor=None)`, with the placement given positionally, as `memory_config=` or as `output_memory_config=`. A given `output_tensor` is written in place and returned; it must match the input and the placement.
  - Reused: the whole program descriptor and kernel. Added: the dtype list, the argument handling and the output_tensor path.
- Accuracy achieved: bit-exact against ttnn.reshard (`torch.equal`, plus shape, padded shape, dtype, layout and memory config) on: [1,1,224,384] and [1,1,64,384] bfloat16 1x3→1x4; the 224 case in float32, bfloat4_b, uint16, uint32 and int32; P [1,1,2048,1024] bfloat16.
- ttnn's own tests: `test_core.py::test_reshard_conv` (the 2 calls in `ttnn_unit_test_refusals.md`) passes 2/2 with `probes/reshard_shim_plugin.py` (`-p tests.ttnn.unit_tests.operations.gen_reshard.probes.reshard_shim_plugin`): answered=2, refused=0. The ccl `test_new_all_reduce.py` calls (WIDTH_SHARDED, mesh-only) were not reached in r19 and were not run here. gen_reshard is BLOCK_SHARDED-only, so it would refuse them.
- Perf (Blackhole, Tracy `DEVICE KERNEL DURATION`, single fresh runs):

  | case | g6 (ns) | stock ttnn.reshard (ns) | change |
  |---|---|---|---|
  | P bfloat16 [2048x1024] (2048 tiles) | 1979 | 3505 | −44% |
  | reshard_conv bfloat16 224x384, 1x3→1x4 (84 tiles) | 1005–1037 | 784–850 | **+20–30% (loses)** |
  | reshard_conv bfloat16 64x384 (24 tiles, below the 32-tile bar) | 548 | 424 | loses |

  - bfloat8_b production cases (P, I0, I3, I5, O1): device code and plan unchanged, so device time is unchanged. Host-side, the try/except wrapper is gone.
  - Conv loss analysis: the empty-kernel ablation measures 130 ns, so ~870 ns is data movement. Every knob lands at 976–1267 ns: one issuer, fixed / wrap_free / balanced NoC, plain reads, early first run. All remote traffic runs east along one core row, and the out core on in core 0 copies all 21 of its tiles locally over NoC loopback. Next lever: a placement-aware plan for tiny grids. Not done because this shape is a ttnn unit-test case, not a model production scenario.
- Golden test progress: slice `-k "P or I3"` passed 12/12 (with the conftest reading the removed switch). The full suite is the harness's run.
- Issues encountered: the Tracy wrapper needs `TT_METAL_HOME` set to this checkout, because the shell's profile points at another tree. The kernel source path is not in the program cache key, so a monkeypatched probe kernel poisons later settings in the same session.
- Tests added: `test_gen_reshard_ttnn_calls.py` (12 cases: both conv calls, 3 argument forms, 6 dtypes, P bfloat16; each compared with ttnn.reshard). `probes/reshard_shim_plugin.py` (pytest plugin shim, counts answered and refused calls). `probes/perf_conv_knobs.py` + `probes/kernels/reader_empty.cpp` (knob A/B and empty-kernel ablation vs stock).

## Refinement 4 — ttnn.reshard on ROW_MAJOR tensors
- Date: 2026-12-09
- What was done:
  - `SUPPORTED["layout"]` now has ROW_MAJOR. `_check_inputs` takes HEIGHT, WIDTH and BLOCK sharded inputs in L1 or DRAM, and HEIGHT, WIDTH and BLOCK sharded outputs in L1. The output must be L1 because PULL lands each row in the holder's own shard. ROW_MAJOR has no multiple-of-32 rule.
  - Page-based units. `Placement` now counts tiles for TILE and (rows, elements) for ROW_MAJOR. A ROW_MAJOR page is one shard row. The page id of row r, column c is `r * pages_per_row + c / page_width`, and per-side row strides are `round_up(shard_w * elem, read alignment)`. HEIGHT/WIDTH placements map shards to cores in orientation order (`_shard_cores`). The kernel takes `in_pages_per_row`, `unit_bytes`, `in_page_width` and the in/out row strides as CT args. For TILE they fold to the old tile walk (`in_page_width == 1`), and the TILE device time is unchanged (table below).
  - Rows merge into one run only when the shard widths and the row strides both match. DRAM→L1 has 64 B vs 16 B strides, so it reads per row.
  - Scratch path, needed by the 12 DRAM cases. A NoC read needs source ≡ destination modulo the read alignment (64 B for DRAM on Blackhole, 16 B for L1). `needs_scratch()` detects the reads where that fails. The out-address class `out_addr % align` is now in the cache key, because a cached program only rewrites addresses.
    - **PUSH helpers** (`PUSH_HELPERS`, default on when every row agrees modulo 16). Each out block's rows are cut into tasks of `PUSH_ROWS_PER_ISSUER` = 2 rows, which never cross a source shard row. Each task goes to one issuer of a worker core. The issuer reads its rows from DRAM into its own scratch, then NoC-writes each row into the holder's out shard (write barrier at the end).
    - **Single read** (`push_single`): each task is one source piece. The host names that read in the first-run slots, so the DRAM read is issued right after the accessor is built, before the rest of setup, and the walk is skipped.
    - Fallback when PUSH does not apply (column cuts at byte offsets that disagree modulo 16): the holders read into scratch and copy each row, by RISC (≤ `RISC_COPY_MAX_BYTES`) or by NoC loopback, with `invalidate_l1_cache()` after each barrier.
  - Fixed a latent cache bug. `_placement_key` ignored buffer type and memory layout, so a DRAM input could reuse the cached L1 program of the same grid and shard shape (wrong data).
  - Built and measured, parked as live non-default knobs:
    - `PUSH_NOCS=(read, write)`: dynamic NoC mode costs ~200 ns on these cases with every combination.
    - One issuer per helper core, on either NoC: +5–15%.
    - `PUSH_ROWS_PER_ISSUER` 1 / 4 / 8 / 16: 4 and 8 are equal to 2 on narrow pages, slower on 65 channels; 1 and 16 are slower.
  - Reused: the PULL walk, the segment encoding, the NoC policies, the stateful and early-first-run paths, the TensorAccessor (sharded DRAM included) and the descriptor cache. Added: the page-unit fields of `Placement`, HEIGHT/WIDTH core order, the scratch CB and its three kernel branches (PUSH single, PUSH walk, holder copy), the helper task split, and the knobs `SCRATCH_BYTES`, `RISC_COPY_MAX_BYTES`, `PUSH_HELPERS`, `PUSH_ROWS_PER_ISSUER` and `PUSH_NOCS`, all in the cache key.
- Accuracy achieved: bit-exact (`torch.equal` against ttnn.reshard and torch; memory config, shape, padded shape, dtype and layout equal):
  - All 24 scratch_race forms: [1,1,128,C], C ∈ {1,2,3,4,5,6,7,9,10,17,33,65}, L1 and DRAM input.
  - height→block, block→width and width 8→16 (L1); height with 25-row shards; DRAM height and DRAM width; bfloat16 and float32 each.
  - A width cut at misaligned byte offsets (20→30 wide). Stock refuses this one, so it is checked against torch only.
- Perf (Blackhole, Tracy `DEVICE KERNEL DURATION`, median of 11 launches, stock and ours in the same session):
  - L1 input (12 cases): ours 341–399 ns vs stock 841–1116 ns, −56% to −68% on every case.
  - DRAM input (12 cases): ours 986–1055 ns vs stock 1040–1188 ns, −2.7% to −16% on every case.
    - Path history: holder-only scratch measured 1.5–6.1 µs (the per-row copy dominates), PUSH 1.07–1.21 µs, PUSH plus the single early read ~1.0 µs.
    - Ablation (D1 / D17): kernel launch and setup on the helpers ~390 ns, DRAM read +385 ns, helper→holder write +285 ns. The three are serial.
  - TILE path, before (this refinement's diff reversed) → after, medians of 11: P 1293 → 1287 / 1299, I0 644 → 642 / 643, I3 1950 → 1941 / 1933, I5 1422 → 1376 / 1400, O1 2451 → 2382 / 2460. All within noise.
- Golden test progress: the slice that was run (`-k "P or I3 or O1 or I0"`) passed 12/12. The full suite is the harness's run.
- ttnn's tests with the op swapped in (shim, no fallback, strict): the 24 pinned `test_reshard_unaligned_height_sharded_scratch_race` ids pass 24/24, each answered by gen_reshard (`ops reshard [1,0,0,0]`).
- Issues encountered:
  - The cache-key bug above.
  - Stock refuses some ROW_MAJOR width cuts that this op takes (20→30 wide). DRAM block-sharded inputs need a one-row bank grid (`core.y == 0`).
  - The DRAM margin over stock is thin on some cases (−2.7% on C=2 and C=17). The remaining wall is DRAM read latency plus one write round trip. A next lever would be to place helpers next to their source DRAM bank and their holder.
  - The `--profile` CSV had no `OP CODE` column in this session, so rows are matched by test order.
- Tests added:
  - `test_gen_reshard_row_major.py` (37 cases: the 24 scratch_race forms vs ttnn.reshard, 6 wider forms × 2 dtypes, the misaligned width cut vs torch).
  - `probes/perf_row_major_ab.py` (stock vs ours A/B, knob overrides through `G6_AB_SET`) and `probes/ab_rows.py` (CSV medians).
  - `probes/make_zoned_kernel.py` anchors updated and `reader_zoned.cpp` regenerated.
