# flat_routed_expert_ttnn (ttnn.bringup.flat_routed_expert, ttnn.bringup.flat_routed_expert_plan)

- Current source: this same folder, `ttnn/ttnn/bringup/flat_routed_expert_ttnn`, on Marko Staletovic's `mstaletovic/combine-lean-sender-llk` @ `856d97d5864` (he develops the op here, same namespace and CMake target; synced 2026-10-27, below). Earlier syncs: `mstaletovic/galaxy-unified-k3-v41-combine` @ `f080c8df021` (imported 2026-10-17 in 9003c0fd2ca for deepseek_v41_flash_d_p P.3) and `e4d239c6d81` (dc556fa6726, with combine_rf); `mstaletovic/mimo-v2-dp` @ `b45a923d73c` (below). (Until 2026-10-27 this line named `ttnn/cpp/.../deepseek_prefill/flat_routed_expert`, which does not exist on his branches.)
- Source: `ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/flat_routed_expert` on `mstaletovic/mimo-v2-dp` @ `b45a923d73c`. New op: it exists on that branch only, not in ttnn/cpp on this tree (no source op to keep in sync,
  no upstream tests to carry: `tests/source.yaml` is empty).
- Python: `ttnn.bringup.*` (was `ttnn.experimental.*` on the source branch)
- Brought in for: glm53_flash_d_p_lb (MoE on the LoudBox, the MiMo-V2 all-gather MoE design: same hidden / expert
  width / top-8 as MiMo-V2.6)
- Used by: glm53_flash_d_p (tt/experts_ag.py, GLM_EXPERTS_MODE=ag; the whole model on the LoudBox via glm53_flash_d_p_lb)

Flat spatially pipelined routed experts (Blackhole): every local expert's SwiGLU FFN in one program that streams each
expert's weights once (DRAM bank readers -> gate/up cores, x relays, down cores writing bfp8 y at each expert's region);
counts and regions read on device, so one cached program serves every routing; bfp8 or bfp4 weights; activations
silu / swigluoai / situ / clamped_silu (DeepSeek-V4 limit 10, GLM-5.3's) / gelu_tanh.
The folder is not named flat_routed_expert: it is also a Python package (a package of the op's own name would shadow
ttnn.bringup.flat_routed_expert). Python side, from the source branch's `models/demos/mimo_v2_d_p/tt/flat_expert.py`:
`flat_expert.py` (`FlatRoutedExpert`: weights in the op's bank layout and the per-device expert tables, the
model-facing wrapper; `FlatExpert`: the Python ProgramDescriptor builder, the parity reference), its research kernels
in `py_kernels/stream_mm` (outside device/kernels, not installed with the op), the three helpers it took from MiMo perf
tests in `_helpers.py`, and the design / measurements log `FLAT_EXPERT_WORKLOG.md` (paths in it are the source branch's).

Mechanical changes (fork_op.py on a temporary checkout of the source folder): namespace `ttnn::operations::bringup`,
CMake target `ttnn_op_bringup_flat_routed_expert_ttnn`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.`.

Tests: `tests/unit/` (the source branch's `models/demos/mimo_v2_d_p/tests/unit/test_flat_*`: op vs Python builder, indexed
shapes, mesh, row-major y).

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on (default = source behaviour).
- Why: the symptom it fixes or the feature it adds.
- Needed by: <model> <task>
- Files: <paths inside this folder>
-->

### fp32 DEST down projection (`down_fp32`)
- What: `down_fp32=True` (op keyword, `FlatRoutedExpert.__call__`; config attribute, so a separate cached program)
  compiles the down computes (se6_dcompute on the down cores and the reader tails) with `SE_DN_FP32` +
  `SE_DN_FULL_SYNC` and `fp32_dest_acc_en` / `dst_full_sync_en`: the Python builder's `MIMO_FL_DN_ACC=fp32full`, which
  the C++ op did not expose. Default off: the source program, unchanged. No effect on the plan or the weight layout.
- Why: bf16 DEST over K = I inflates y with bfp4 weights (FLAT_EXPERT_WORKLOG.md: "flat (fp32 gate/up, bf16 down)"
  q norm 1.030-1.042). GLM-5.3 at its shape (H 4096, I 2048, 36 experts, bfp4): one chip, N(0, 0.02) weights vs the
  quantized-weight reference, coefficient 1.0337 -> 1.0105 (rel 0.071 -> 0.057); layer 4's golden through the whole
  MoE, 1.048 -> 1.024 (unified 1.003); same kernel time at chunk 2048 (2.34 ms per MoE call). With bfp8 weights
  it overshoots (1.0017 -> 0.9796): the rest of the gain is elsewhere (bfp8 x / h), so it is opt-in.
- Needed by: glm53_flash_d_p (tt/experts_ag.py, GLM_AG_DOWN_FP32=1 default)
- Files: device/flat_routed_expert_plan.hpp, device/flat_routed_expert_program_factory.cpp, flat_routed_expert.cpp /
  .hpp, flat_routed_expert_nanobind.cpp, flat_expert.py

### Import @ f080c8df021 (2026-10-17, commit 9003c0fd2ca)
- What: the op re-imported from `mstaletovic/galaxy-unified-k3-v41-combine` @ `f080c8df021` (V4.1-tuned), with
  combine_rf (`../combine_rf/`, Python): DRISC readers (`device/flat_drisc.{hpp,cpp}`, `flat_drisc_stop` /
  `flat_drisc_dump`), the uneven gate/up split (DeepSeek-V4.1 I 2304), 16-column units, the combine overlap
  (`flat_routed_expert_with_program`, `device/flat_with_program_device_operation.{hpp,cpp}`), `FLAT_COMBINE_OVERLAP_WORKLOG.md`
  and `tests/unit/test_flat_uneven_split.py`. Copied as is (repo formatters applied); one adaptation: MathFidelity is
  namespaced on this tree (`using tt::tt_metal::MathFidelity;` in the program factory).
- Why: owner decision 2026-10-17 (routed experts only): try the flat routed expert against the fused
  unified_routed_expert (P.2).
- Results (commit 9003c0fd2ca message): builds; unit suite on the 2x2 QuietBox 18 passed / 14 failed, every V4.1 / GLM /
  K3 uneven-split case passing; the failures: the 12 tp2 / tp4 `p.nsg == 1` cases the previous copy (2026-10-13)
  already had, the mimo perf baseline and test_flat_expert_mesh (cq_id 0 out of range).
- Needed by: deepseek_v41_flash_d_p P.3
- Files: the whole folder (CMakeLists.txt, device/, device/kernels/, flat_expert.py, flat_routed_expert.{hpp,cpp},
  flat_routed_expert_nanobind.cpp, the two worklogs, tests/unit/test_flat_uneven_split.py)

### DeepSeek-V4.1 expert numerics: routing weight on h, fp8 q(h), [N, K] weights, wide x rows
- What: four opt-in arguments of `ttnn.bringup.flat_routed_expert` (and `FlatRoutedExpert`), all off by default (the
  program, its kernels, runtime args and CBs are then the previous ones; the new config fields are in the program key):
  - `routing_weights` (FLOAT32 TILE [rows of x, 32], DRAM; row i column le = dispatched row i's routing weight for local
    expert le): h = act(gate, up) of each row times its weight (fp32 SFPU) before the down projection. The gate/up
    receiver (se5_recv.cpp, `SE_RH_W`) reads the sub-block's 4 KB tile of the tensor and spreads column le (the entry's
    local expert) over faces 0 / 2 of a Float32 tile; the gate/up compute (se3_compute.cpp) copies it straight into the
    fp32 DEST (UnpackToDestFp32, exact) next to the gate/up tiles before the K loop; `se_rh.hpp:rh_wmul` on the pack
    thread multiplies every h tile.
  - `fp8_act_quant`: h (after the weight) quantized / dequantized to fp8 e4m3 per 32 values with a ue8m0 scale, round
    to nearest even, before the down projection (DeepSeek's act_quant(h, 32, 'ue8m0'); `se_rh.hpp:rh_quant`, the math
    of unified_routed_expert_ffn's `calculate_routed_h`). A plan of odd 16-column units (DeepSeek-V4.1 I 2304: 3 units
    a core, 48 cores) splits every third h tile over two cores, and a block's scale needs all 32 values: the lead core
    (first h tile a right half) packs its half as Float32 and its receiver writes it into the tail core's ring (CB 11,
    semaphores 2 / 3); the tail core merges both halves in DEST (`rh_merge`), quantizes the whole tile and sends it to
    the down cores (`SE_RH_X`). Quantizing on the down cores instead would repeat it on every down core.
  - `weights_nk` (+ `FlatRoutedExpert(weights_nk=True)`, `flat_weight_regions(..., nk=True)`): the weights are laid out
    from nn.Linear's [N, K] matrices, every tile the transpose of the x @ W tile at the same place, and every weight
    matmul transposes its in1 tile back (`SE_W_NK`, se_meta.hpp `SE_WT`; se3_compute / se6_dcompute). A bfp8 tile
    then shares its exponents along K: DeepSeek's e2m1 x ue8m0 experts are exact (in x @ W orientation bfp8 rounds
    48 of that run's 2304 matrices, DS41-35). `FlatRoutedExpert(check_exact=True)` / `block_float_exact` assert it.
  - `hidden`: x rows wider than H (x_pages_per_row 1): the relays read each row's first H values in place (a
    dispatch buffer whose rows carry the routing pieces after the token).
  - The plan (`routed` in the plan key; `flat_routed_expert_plan(..., routed=True)`): with either h option, 32-row
    sub-blocks in one gate/up pass in the half-sync fp32 DEST (gate/up width + the weight tile <= 4 tiles), and a
    36 KB h-option region in the gate/up arena. Refused: subgrids, M-groups, bf16 gate/up DEST, h units, two x
    streams (MIMO_FL_X2), token_index, row-major y; routing_weights not FLOAT32 TILE DRAM [rows of x, 32].
- Why: DeepSeek-V4.1's routed expert is w2(q(r * act(w1 x, w3 x))) (q(r h) != r q(h)); P.3 runs it on this op.
- Measured (deepseek_v41_flash_d_p P.3, 2x2 p150, 11 x 10 grid, chunk 2048, 24 experts per chip, layer 0, plan nu 3,
  48 gate/up + 32 down cores, mt 1, bf16 x / h / y, HiFi4, fp32 DEST): the expert op (incl. the routing-rows matmul)
  3.76 ms bfp8 / 3.66 ms bfp4 per layer vs the unified fork 6.37 / 5.99 (tt/perf_experts.py::test_kernels); in the
  model the experts section 149.3 ms (bfp8) / 148.0 ms (bfp4) per chunk vs 176.8 / 173.7 (unified).
- Tests: `tests/unit/test_ds41_h_options.py` (2x2 FABRIC_2D, 7 cases): identity-down with selection weights (exact
  GEMMs) weight + quant / quant only / weight only / a pinned schedule: y == fp8_act_qdq(reference h) bit for bit
  (one near-tie value over 1528 rows; 2848 rows pinned), negative controls (round toward zero, scale / 2, no quant,
  another expert's weight column, per-half scales of the split tiles) all rejected; [N, K] with weights_nk ==
  [K, N] without, bit for bit (bfp8 exact both ways); DeepSeek-V4.1 shapes (H 5120, I 2304, 24 experts, e2m1 x 2^e
  weights, wide x rows) vs the float64 reference: rel 0.0032-0.0053, PCC >= 0.99998, worst row <= 0.019; refusals.
- Regression (options off, 2026-10-18, final tree, build 06:28): `tests/unit/` (the five files carried with the
  import) 19 passed / 13 failed; the import commit 9003c0fd2ca had 18 passed / 14 failed. Every failure is
  pre-existing: 12 TP2 / TP4 subgrid cases (TT_FATAL `p.nsg == 1`, flat_schedule_defines, the same assert at the
  import, program_factory.cpp:91 there) and the MiMo indexed_perf band, which this box runs FASTER than its lower
  bound (1710341 ns vs 1720090; 1700296 at the import). GLM-5.3's case (`tests/test_flat_bench.py`, preset
  glm53flash: 4096 x 2048, 36 experts, clamped_silu, indexed x, default options) passes: 2048 rows 9.558 ms, 5120
  rows 23.721 ms. `tests/source.yaml` carries no source tests (`tests: []`).
- Needed by: deepseek_v41_flash_d_p P.3 (tt/experts.py `_flat`, EXPERTS_KERNEL=flat)
- Files: `flat_routed_expert.{hpp,cpp}`, `flat_routed_expert_nanobind.cpp`, `flat_expert.py`,
  `device/flat_routed_expert_{plan.hpp,plan.cpp,types.hpp,device_operation.cpp,program_factory.hpp,program_factory.cpp}`,
  `device/kernels/{se3_compute.cpp,se5_recv.cpp,se6_dcompute.cpp,se_meta.hpp,se_rh.hpp}`,
  `tests/unit/test_ds41_h_options.py`, `tests/test_flat_bench.py` (commit 2bbb41e2bb8, 2026-10-18)

### Sync to e4d239c6d81 (2026-10-19, commit dc556fa6726)
- What: synced with combine_rf to `mstaletovic/galaxy-unified-k3-v41-combine` @ `e4d239c6d81` (22 commits after
  `f080c8df021`): a three-way merge onto the DeepSeek-V4.1 options above, one conflict (flat_expert.py weight packing),
  both sides kept (the source's pack-once replicate + the [N, K] layout and exactness check). Brings the se_yrm
  small-ring hang fix, the stream_linear atomic barrier fix, DRISC-only and uneven-split plans, relay_words, and
  combine_rf's accumulators on port cores.
- Why: keep the fork on the source's fixes.
- Results (commit dc556fa6726 message): build OK. 2x2 QuietBox: unit suite 26 passed / 13 failed (the same 13 as at the
  import: 12 x `p.nsg == 1`, the mimo perf band); test_ds41_h_options 7/7; deepseek_v41 test_c_swa_experts PASS, vs CPU
  rel 0.00224936 (0.00225 before), same plan (nu=3 mt=1 gate/up=48 down=32, no DRISC).
- Needed by: deepseek_v41_flash_d_p
- Files: device/flat_routed_expert_{plan.cpp,program_factory.cpp}, device/flat_with_program_device_operation.{hpp,cpp},
  device/kernels/{se11_xmc.cpp,se_drisc_post.hpp,se_yrm.hpp}, flat_expert.py, flat_routed_expert.{hpp,cpp},
  flat_routed_expert_nanobind.cpp, the two worklogs; ../combine_rf/

### flat_routed_expert_with_program: math_fidelity, weights_nk (2026-10-19, deepseek_v41_flash_d_p P.8)
- What: `flat_routed_expert_with_program(..., math_fidelity=0, weights_nk=False)`: the flat expert's matmul fidelity
  and the [N, K] weight tiles (as for flat_routed_expert); both in the program-cache key. Defaults = the program before
  (LoFi, [K, N] tiles).
- Why: DeepSeek-V4.1's experts run at HiFi4 (owner rule) on bfp8 [N, K] weights (exact e2m1 x ue8m0, DS41-35) with
  combine_rf's weighted combine appended (EXPERTS_COMBINE=weighted).
- Results: see ../combine_rf/CHANGELOG.md (P.8): layer 0, 2x2, the fused call at full precision (HiFi4, bf16 x / h):
  2 passes x ~2.1 ms; experts call 6.1 ms vs separate 8.5 ms (synced wall, one layer).
- Regression (options off, 2026-10-19, after the build): `tests/unit/` 25 passed / 14 failed: the known 13 (12 TP2 /
  TP4 `p.nsg == 1`, the MiMo indexed_perf band) + test_flat_expert_mesh[2x2], which passed in the run's precompile pass
  (min PCC 1.00000) and failed in the real pass on its module-level `_BETWEEN` tensors of the precompile pass's closed
  mesh (K-52); alone with --no-precompile: 1 passed (min PCC 0.99804). So: the baseline's 26 / 13.
- Needed by: deepseek_v41_flash_d_p P.8 (tt/weighted_combine.py)
- Files: flat_routed_expert.{hpp,cpp}, flat_routed_expert_nanobind.cpp

### se5_recv: drain the write command buffer before polling a transaction id (from Marko Staletovic's 318b7ca5403)
- What: the x and h chains wait for `noc_cmd_buf_ready(noc_index, write_cmd_buf)` before
  `ncrisc_noc_nonposted_write_with_transaction_id_flushed`; right after issuing, the last write can still sit in the
  command buffer and its id reads "done" (stale x / h, ~1 in 1e5 calls; his stress: 1.0M calls bit-exact after).
  Only this fix is taken from that commit (not the unicast x snakes: they reuse gate/up semaphores 2/3 that the
  DeepSeek-V4.1 routing_weights / fp8_act_quant path uses). Always on (a bug fix).
- Needed by: deepseek_v41_flash_d_p (2026-10-20, overseer), test_ds41_h_options 7/7.
- Files: device/kernels/se5_recv.cpp

### Removed: the DeepSeek-V4.1 h options `routing_weights`, `fp8_act_quant` and the plan's `routed` (2026-10-22, FIX.9)
- What: the two `flat_routed_expert` / `FlatRoutedExpert.__call__` arguments added in P.3, `flat_routed_expert_plan(...,
  routed=)` / `FlatRoutedExpert(routed=)` and the plan dict's `routed`, and everything only they used: the config's
  `routed_weight` / `fp8_act_quant` (and their program-cache and plan-cache key fields), the `routing_weights` input,
  its validation and `AddrSrc::RoutingWeights`, the plan's h-options branch (mt 1, 4 fp32 DST tiles, no row passes) and
  its 36 KB gate/up arena region (`kRhXd`, `kRhTiles`, `rh_off`), the factory's RH_* CBs / semaphores / runtime args /
  defines and the compute CBs unpacked to fp32 DEST (`cp`'s `fp32_unpack_cbs`), the kernels' `SE_RH_W` / `SE_RH_Q` /
  `SE_RH_X` blocks (se3_compute.cpp: weight tile into DEST, SFPU multiply and fp8 q-dq, split-tile merge; se5_recv.cpp:
  routing-weight tile staging, the partner-half ring), and `device/kernels/se_rh.hpp`. `weights_nk` and `hidden` stay.
  Against the commit before P.3 (`git diff 2bbb41e2bb8^`) the factory and kernels now differ only by weights_nk /
  hidden and the later syncs.
- Why: deepseek_v41_flash_d_p FIX.9 (overseer, precision_debt_report.md J2): the options existed only for DeepSeek's
  official arithmetic (q(r h) before w2), which the model no longer emulates (agent rule 17, F137); its separate
  combine path (the only caller of routing_weights) is deleted, the routed experts run flat_routed_expert_with_program
  + the weighted combine. No other model calls them (grep of every model's code and the forks' tests, 2026-10-22).
  Option-off behaviour unchanged: every removed line was behind `p.routed`, `cfg.routed_weight` / `cfg.fp8_act_quant`
  or an SE_RH define; the weight-cache key never contained `routed` (WEIGHT_LAYOUT_KEYS), so existing caches stay
  valid.
- Tests: `tests/unit/test_ds41_h_options.py` deleted; `tests/unit/test_weights_nk.py` keeps the remaining P.3 options'
  checks without the h options: [N, K] with weights_nk == [K, N] bit for bit, DeepSeek-V4.1 shapes (H 5120, I 2304, 24
  experts, e2m1 x 2^e, wide x rows via hidden) vs float64, block_float_exact.
- Regression (options off, 2026-10-22, after the build, 2x2 QuietBox, --no-precompile per file): the five carried
  `tests/unit/` files 19 passed / 13 failed, the recorded baseline exactly (12 x TT_FATAL `p.nsg == 1` in the TP2 / TP4
  subgrid cases of test_flat_routed_expert_op / _yrm / _indexed_shapes, and the MiMo indexed_perf band, DS41-63);
  test_flat_expert_mesh and test_flat_uneven_split all pass; `tests/unit/test_weights_nk.py` 3 passed (V4.1 shapes rel
  0.0024, PCC 0.9999971 on dev 0 expert 0). GLM-5.3's case (`tests/test_flat_bench.py`, glm53flash): 2048 rows
  9.556 ms, 5120 rows 23.725 ms (9.558 / 23.721 before). deepseek_v41_flash_d_p: its 8 expert / shared-expert
  component tests print the same check values as before the change (bit-identical metrics), L.last per-layer errors
  equal FIX.8's, plain profile device 104.28 ms a chunk (104.31), 7800 programs.
- Needed by: deepseek_v41_flash_d_p FIX.9
- Files: `flat_routed_expert.{hpp,cpp}`, `flat_routed_expert_nanobind.cpp`, `flat_expert.py`,
  `device/flat_routed_expert_{plan.hpp,plan.cpp,types.hpp,device_operation.cpp,program_factory.hpp,program_factory.cpp}`,
  `device/kernels/{se3_compute.cpp,se5_recv.cpp}`, `device/kernels/se_rh.hpp` (deleted),
  `tests/unit/test_ds41_h_options.py` (deleted), `tests/unit/test_weights_nk.py`

### Tests: fork model-case suite with deepseek_v41_flash_d_p cases (O.1, 2026-10-23)
- What: tests/cases.py, reference.py, test_flat_routed_expert_ttnn.py, weighted_case.py: the shared expert's
  flat_routed_expert call (bfp8, I 1280, one always-on expert, token index) and the routed experts'
  flat_routed_expert_with_program call with the weighted combine fused in (bfp4, 24 of 96 experts a chip, top 6, one
  pass of 1024 home tokens, bf16 sums; weighted_case.py ports the model's WeightedCombine wiring onto the combine_rf
  builders). Random weights at exact block-float values (check_exact); limits from noise_limit at the op's formats
  (bfp8 x / h tiles, LoFi operand bits, fp32 sums; reference.ffn(formats=)): shared 4.0e-2 vs 9.9e-2, routed 2.0e-2 vs
  2.95e-2; zero rows exact for unseen home tokens; determinism 5 x A. A halved block of rows fails (checked by hand).
  ttnn/ttnn/bringup/__init__.py: a value repr for MeshProgramDescriptor (`extra`), so the fork-call capture gives one
  signature for the 8 layers' calls instead of one per object address and run. No op change.
- Why: task O.1, every call a model makes to a fork gets a case.
- Needed by: deepseek_v41_flash_d_p O.1
- Files: tests/cases.py, tests/reference.py, tests/test_flat_routed_expert_ttnn.py, tests/weighted_case.py,
  ttnn/ttnn/bringup/__init__.py
- Follow-up (O.1 attempt 4): the routed case's sig is the F179 stable one, 3fc158f72b (the capture now leaves out
  extra_key, an id()-derived program-cache key, DS41-110). Same call as the earlier 284a4a9ead / 31755c8401, which
  differ only in extra_key (checked by re-hashing the captured entry). No op change.

### Intermediate widths with no subgrid split, and a down K of any tile count (2026-10-26, deepseek_v41_flash_d_p FIX.1)
- What: (1) `device/flat_routed_expert_plan.cpp`: an It <= 32 that the 2 / 3 subgrids cannot split (no gate/up split
  for any x ring size on their 16-cell rectangles: at H 5120, Ht 160, two pairs' weight ring alone fills the 1.40 MB
  gate/up budget) now plans on one subgrid, where the uneven pair split covers it: It 18 -> np 1 on 18 gate/up cores,
  It 36 -> np 1 on 36 (Galaxy chip, bfp8 / bf16 x). Before: TT_FATAL "no gate/up split for N tile columns". (2)
  `device/kernels/se6_dcompute.cpp`: the `kt_d % hk == 0` term of the static_assert removed. hk (8) is only
  matmul_block's kt_dim with rt_dim 1, which the LLK never reads (llk_unpack_AB_matmul.h: reuse_a, t = 0), so K 18 / 36
  tiles compile and compute right. se3_compute's same assert stays (it compiles with KT_D 0 there; its in-core down
  path uses hk as the h_all layout).
- Why: owner order (OV-3): never zero-pad a weight around a kernel limit. deepseek_v41_flash_d_p padded its shared
  expert's TP slice to the op's limits: TP 4 576 -> 1280 (2.2x the work), TP 2 1152 -> 1280 (DS41-76, DS41-115).
- Option-off behaviour: no option. Both changes only reach inputs that failed before (the planner TT_FATAL, the kernel
  static_assert); every input that planned / compiled before gets the same plan, kernels and args (the subgrid check
  runs only when the old rule picks 2 / 3 subgrids and keeps them whenever they split; se6_dcompute.cpp changes its
  source hash, not its code).
- Tests: `tests/unit/test_flat_widths.py` (new): H 5120, I 576 / 1152 (one always-on expert, m 640 / 1024; 576 also
  with 3 experts, one empty), bfp8 weights_nk, clamped SwiGLU, glm (LoFi, bfp8 x / h) and full (HiFi2, bf16 x / h),
  vs float64 within noise_limit, plus determinism; the routed width I 2304 (4 experts, bfp4), skipped on a Galaxy
  chip (DS41-119). Galaxy card: rel 0.0400 / 0.0398 / 0.0401 (glm, limits 0.099) and 0.0104 / 0.0105 (full, limits
  0.021); a wrong h (probe MIMO_FL_NO_ACT=1) fails it (rel 1.475).
- Regression (tests/unit/, once, after the build, one Galaxy card, --run-all): 11 passed / 26 failed / 4 skipped. Not
  the 2x2 QuietBox baseline's box: 10 x TT_FATAL `p.nsg == 1` (the TP2 / TP4 subgrid cases of indexed_shapes / yrm:
  as the baseline; their small-H subgrids split, so the plan is unchanged); 4 x test_flat_routed_expert_op's Python
  builder asserting the p150's 11 x 10 grid (12-10 here); 11 first-call hangs on a single Galaxy card (mimo,
  test_flat_uneven_split's six; It > 32, a plan this change never reaches; glm_e12 hangs the same way on the code
  before this change, DS41-119); the k2 indexed perf band, 1573083 ns vs its upper bound 1572413 (+0.04 %, another
  grid). Passed: k2 indexed determinism, test_flat_expert_mesh, test_weights_nk (V4.1 I 2304 shapes on a 2x2 mesh), the
  five new 18 / 36-column cases. Model cases (tests/test_*.py) not run: they need the 2x2 mesh exactly.
- Needed by: deepseek_v41_flash_d_p FIX.1 (tt/shared_expert.py: no padding)
- Files: `device/flat_routed_expert_plan.cpp`, `device/kernels/se6_dcompute.cpp`, `tests/unit/test_flat_widths.py`,
  `README.md`, `../INDEX.md`

### The schedule leader found by its logical coordinate: no hang on Galaxy cards (2026-10-26, deepseek_v41_flash_d_p FIX.2)
- What: `device/kernels/se_dyn.hpp` (SE_DYN_PULL): reader 0's BRISC knows it is the schedule leader by
  `get_absolute_logical_x() / _y()` against the new defines `SE_DYN_LLX / SE_DYN_LLY` (reader 0's logical core), set in
  `device/flat_routed_expert_program_factory.cpp`; `SE_DYN_LPX / SE_DYN_LPY` (its physical NoC0 xy, `flat_worker_noc0`)
  are gone. `flat_expert.py` `_layout` (the Python parity builder): the `rcols == [0, 1, 6, 7] and grid == 11 x 10`
  assert is now the C++ plan's rule (readers in columns 0, 1, E, E + 1, E >= 6, grid >= 11 + E - 6 wide, 10 rows) and the
  east rectangle / east relays move by E - 6 as in flat_routed_expert_plan.cpp. tests/unit/test_flat_widths.py: the I
  2304 skip on a 12-column grid removed.
- Why (cause, from tt-triage of test_flat_uneven_split[glm_e12] on one Galaxy chip, 5 s dispatch timeout): every role
  core sat in se_dyn_load's poll of the leader's semaphore SE_DYN_LSEM (36.9 M completed NoC reads, one in flight;
  se10_fwd / se_reader / se5_recv / se6_drecv / se6_dw in noc_async_read_barrier, the computes in llk_wait_tiles), and
  no core had set it. The leader compared `my_x[0] / my_y[0]` with a physical NoC0 coordinate, but Blackhole firmware
  fills my_x from `NOC_ID_LOGICAL`, the translated coordinate. They agree only when no Tensix column west of reader 0
  (logical (0, 9)) is harvested: true on the 2x2 QuietBox's p150s, false on Galaxy cards with physical column 1
  harvested (triage: logical (0, 5) at physical 2-7; reader 0 physical (2, 11), translated (1, 11)). Probes:
  `MIMO_FL_DYN_PULL=0` passed the same case; `MIMO_FL_DRISC=0` and `MIMO_FL_COLS=11` (the p150's core count) still
  hung. The glm_e12 shape also hung on the full 8x4 FABRIC_2D mesh (so DS41-119's "mesh runs pass" was wrong: those
  runs only used plans without SE_DYN_PULL, i.e. with reader tails or a combine attached, as every deepseek_v41
  call does).
- Option-off behaviour: no option. On a chip where the old check found the leader (physical == translated for reader
  0) the new one selects the same core: same schedule, same kernels apart from the define names. Plans without
  SE_DYN_PULL (reader tails, `flat_routed_expert_with_program`, subgrids) are unchanged.
- Tests (one Galaxy chip, tests/unit/, --run-all, after the build): 24 passed / 14 failed / 3 skipped (the 2x2-mesh
  tests skip on one card); before: 11 first-call hangs. Failures: 12 x TT_FATAL `p.nsg == 1` (TP2 / TP4 subgrid cases;
  the same 12 as the QuietBox baseline, DS41-63) and 2 perf bands calibrated on the QuietBox p150, slow on the Galaxy
  chip: mimo indexed_perf 1843456 / 1838520 ns (upper bound 1826488; it failed fast on the QuietBox, 1710341) and k2
  indexed_rm 1573274 / 1575501 ns (upper 1572413; k2 has reader tails, so this change does not reach it: 1573083 ns in
  FIX.1, before it). test_flat_routed_expert_op mimo / k2 now pass on the 12 x 10 grid (C++ plan == Python layout,
  bit-identical y). The glm_e12 shape (64 tokens an expert) runs on the 8x4 mesh (probe). Not run on a QuietBox (not
  on this box).
- Needed by: deepseek_v41_flash_d_p FIX.2 (overseer: root-cause the flat op's Galaxy hangs, DS41-119)
- Files: `device/flat_routed_expert_program_factory.cpp`, `device/kernels/se_dyn.hpp`, `flat_expert.py`,
  `tests/unit/test_flat_widths.py`, `README.md`

### Subgrid plans run again in the plain op; perf bands per chip class
- What: `flat_schedule_defines` (device/flat_routed_expert_program_factory.cpp) no longer asserts `p.nsg == 1`; the
  check moved to its only consumer that needs it, `flat_combine_overlap` (device/flat_combine_overlap_device_operation.cpp:
  TT_FATAL "flat_combine_overlap: one subgrid only"). tests/unit/test_flat_expert_indexed_shapes.py: `_PERF_EXPECTED_NS`
  keyed by chip class `(arch, grid x, grid y)` (`_chip_class`), the old table as `("BLACKHOLE", 11, 10)`, a new
  `("BLACKHOLE", 12, 10)` table measured on a Galaxy p150b chip.
- Why: (a) the op side was wrong, not the tests. Upstream c485d15bbae (flat_combine_overlap: combine walks experts in
  flat's completion order) moved the plain program's SE_RPS / SE_MAX_E / SE_GU_NREG / pin defines into
  `flat_schedule_defines` so combine could rebuild the schedule, and put the overlap's one-subgrid assert inside it:
  `FlatRoutedExpertProgramFactory::create` calls it for every plan, so every 2 / 3 subgrid plan (TP4 / TP2 cases, which
  the planner builds and the kernels support via SE_SG) died at program build. The defines it returns are the ones
  create set inline before that commit, for any nsg. (b) the bands were QuietBox p150 (11 x 10) timings; the Galaxy chip
  (12 x 10) runs mimo +3.4 %, k2 +0.9 %, tp2 +4.3 % (flat) at the same plan family; one table cannot hold both.
- Option-off behaviour: no option. One-subgrid plans (every deepseek_v41_flash_d_p call: DS41-115) get the same defines
  and the same program; flat_combine_overlap refuses the same plans as before, with its own message.
- Tests (one Galaxy chip, tests/unit/, --run-all): 34 passed / 0 failed / 7 skipped before the Galaxy table (the 4 perf
  cases had no baseline on 12 x 10; 3 tests need a 2x2 mesh); with it 38 passed / 0 failed / 3 skipped (2x2-mesh
  tests), the second run within -0.9 .. +0.6 % of each 12 x 10 baseline. Galaxy RT-CAL (ns, median of 3): mimo flat 1834370, k2 indexed_rm 1578919, tp4 flat 928769, tp2 flat
  1452958, tp2 indexed_rm 1706179 (+17 % over its flat; on 11 x 10 they were equal). Not run on a QuietBox.
- Needed by: deepseek_v41_flash_d_p FIX.2 (overseer, reopened: tests/unit/ must pass on a Galaxy chip)
- Files: `device/flat_routed_expert_program_factory.cpp`, `device/flat_combine_overlap_device_operation.cpp`,
  `tests/unit/test_flat_expert_indexed_shapes.py`, `README.md`

### Tests: deepseek_v41_flash_d_p unpadded shared-expert case (O.1, 2026-10-27)
- What: tests/cases.py: a case for the shared-expert call at the chip's real 1152 intermediate columns on 2x2 (sig
  a274529a9f; the model dropped the zero padding to 1280 in FIX.1), otherwise the existing i1280 case's call. rel
  0.040 per chip vs float64 (limit 0.099 = 2 x the formats' noise), determinism. No op change; no other case touched.
- Why: task O.1, every call a model makes to a fork gets a case.
- Needed by: deepseek_v41_flash_d_p O.1
- Files: tests/cases.py

### Rebase onto llk_helper_library 6b80daf43e3: kernel API port (2026-10-27)
- What: `tools/profiler/kernel_profiler.hpp` -> `api/debug/kernel_profiler.hpp` (#60172) in the 8 device kernels
  that include it and the 8 research kernels under `py_kernels/stream_mm`; the weighted-combine test kernel includes
  `hostdev/fabric_edm_packet_header.hpp`.
- Why: kernel compile error.
- Needed by: rebase 2026-10-27
- Files: `device/kernels/{se_dyn.hpp,se_reader.cpp,se3_compute.cpp,se5_recv.cpp,se6_dcompute.cpp,se11_tz.cpp,
  se11_xmc.cpp,se11_xrd.cpp}`, `py_kernels/stream_mm/{se_compute,se_forward,se_recv,se2_bcast,se2_compute,se2_xread,
  se8_xmc,tzb_compute}.cpp`, `tests/weighted_case.py`

### Removed: flat_combine_overlap (owner 2026-10-27; to be rebuilt on upstream's merged combine later)
- What: `ttnn.bringup.flat_combine_overlap` is gone: its device operation
  (`device/flat_combine_overlap_device_operation.{hpp,cpp}`), the host function and declaration, the nanobind
  registration, the CMake entry, and what only it used: `flat_combine_overlap_walk_steps` and the factory's
  schedule-entry report order (`SE_CMB_STEPS`). With `cmb_rt` set (only `flat_routed_expert_with_program` sets it now)
  the writers report in slot order, the define set that op always got (it forces `MIMO_FL_CMB_SLOT_ORDER`), so its
  program is unchanged. `flat_routed_expert` and `flat_routed_expert_with_program` are unchanged and still rely on
  `Program::append`. The kernel helper `se_cmb_done.hpp` keeps its step-order and `go`-handshake modes (no host path
  sets them now). Tests removed: `models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_flat_combine_overlap.py` and
  its `flat_combine_tools/`. FLAT_COMBINE_OVERLAP_WORKLOG.md stays as the design / measurement record.
- Why: the branch takes upstream's merged combine_fabric2d (#58093), which has none of the overlap's hooks
  (`routed_expert_extra_cores`, `routed_expert_schedule_defines`, `CMBF2D_WALK_STEPS`, `CollectorTarget::worker_virtual`,
  `DevicePlacement::collector` as a struct).
- Needed by: rebase 2026-10-27
- Files: `CMakeLists.txt`, `flat_routed_expert.{hpp,cpp}`, `flat_routed_expert_nanobind.cpp`,
  `device/flat_routed_expert_program_factory.{hpp,cpp}`, `device/flat_routed_expert_plan.hpp` (comment),
  `device/kernels/se_cmb_done.hpp` (comment), `README.md`

### Combine trailer hang fix from Marko (9fef7b00dd1), ahead of the full sync
- What: se_yrm.hpp stages a row-major tile's combine trailers in L1, then a `fence`, before the NoC writes read them
  (they were written row by row next to the NoC writes). No option: a fix.
- Why: a trailer write could carry the stage's previous words (a zeroed tr[7]); the row was never taken at its home and
  the combine hung (~1 in 10 GLM prefills on Marko's side). Perf ~0.5-0.8% lower there.
- Checked (2x2, 2026-10-27): the fork's model cases 4/4 (determinism included); DeepSeek-V4.1 L.s4096 / L.last PASS,
  32 err metrics bit-identical to before.
- Files: device/kernels/se_yrm.hpp (applied by hand: our copy uses noc_index where Marko's has ynoc)

### Sync with Marko @ 856d97d5864 (2026-10-27)
- What: a three-way merge of this folder, base `e4d239c6d81` (the last sync point, an ancestor of his branch), ours
  `bab52a1a844`, theirs `origin/mstaletovic/combine-lean-sender-llk` @ `856d97d5864` (87 commits on the folder, 42
  not worklog-only). Per file `git merge-file`; files only in his tree added; `flat_combine_overlap` stays deleted
  (owner, 2026-10-27, although his tree keeps and ports it).
- Taken from Marko:
  - The typed layout options: `FlatLayoutOptions` (`device/flat_routed_expert_options.{hpp,cpp}`, in the plan key and
    every program hash) and `flat_layouts.py` (presets `LEGACY`, `DRISC_ONLY`, `GLM_FLASH`, `GLM_FLASH_AG`,
    `k3_gu64()`; `flat_layout`, `layout_from_env` for test harnesses). The layout `MIMO_FL_*` variables are no longer
    read by the op; perf / debug probes are read in one place (`FlatProbes`). `layout=` on `flat_routed_expert`,
    `flat_routed_expert_with_program`, `flat_routed_expert_plan` and `FlatRoutedExpert`; `FlatRoutedExpert.replanned(m)`.
  - New defaults (`FlatLayoutOptions{}`; `layout=None`): DRISC-only gate/up readers (no Tensix fallback; plans that
    cannot use DRISC, e.g. 2 / 3 subgrids, TT_FATAL), DRISC inside `_with_program`, even splits (gate/up on <= 64
    cores, down on <= 32, no reader down columns). Preset `LEGACY` = the plan before these (dual / hybrid DRISC, no
    DRISC inside `_with_program`, first-fitting split, reader tails). Not a pure revert: what `LEGACY` leaves unset
    applies under every layout where the plan allows it: x delivery (`x_path` -1: unicast snakes; `x_once` -1: x
    read from DRAM once), two K blocks per gate/up handshake (`gu_kgroup` -1 = 2, bit-exact by his tests), the
    "most sub-blocks first" expert order (also in `se_dyn_from_counts`), the DRISC slot placement by hops.
  - `output=` (a caller's y), `single_subgrid`, `rows_hint`; `_with_program(y_l1=)`, `x_ready`; the plan dict's
    `static_l1_bytes`, `even_split`, `role_offsets`, `role_bytes`, `y_writers`.
  - The se_yrm trailer fix `9fef7b00dd1` (stage the combine trailers, fence, then let the NoC read them; ~1 in 10 GLM
    prefills hung on stale trailer words), on the L1 hand-off DeepSeek-V4.1's weighted combine uses.
  - Kernels: `se5_xfwd.cpp` (new), `se13_xhelp`, `se_drisc_go`, `se_drisc_gu` (off-by-default "lean" sender probe),
    `se_drisc_post`, `se_glu_faces`, `se11_xrd` / `se11_xmc`, the review fixes (relay chain credit wait, one-snake
    join guard, FW_SLOTS range); the off-by-default probes (DRISC x emulation, units in flight, x through the DRISC,
    half-bytes x, weights after x, zones).
  - Tests: `tests/unit/test_closeout_plans.py`, `tests/unit/test_closeout_flat.py` (his defaults, on device),
    `tests/microbench/`; `test_flat_routed_expert_op.py` with `LEGACY`; `test_flat_bench.py` with `layout_from_env`.
    Docs: the two worklogs, `TS_HANG_WORKLOG.md`, `closeout_models.py`.
- Kept from ours: `weights_nk` / `hidden` / `check_exact` / `block_float_exact`, `_with_program(math_fidelity,
  weights_nk)`, `down_fp32`, the x / h / y bf16 options, FIX.1 (narrow widths on one subgrid, se6 down K of any tile
  count), FIX.2 (schedule leader by logical coordinate; `_layout` parity for a 12 x 10 grid; `flat_schedule_defines`
  takes subgrid plans), the weight-cache key (FIX.4: `nk` added to the packing key as before, so a `LEGACY` plan
  keeps its cache file names), the kernel include port (`api/debug/kernel_profiler.hpp`), the removal of
  `flat_combine_overlap`, our tests and model cases.
- Conflicts (40 hunks in 10 files) and their resolution:
  - `flat_routed_expert.hpp` (2): his arguments first, ours appended: `flat_routed_expert(..., layout, output,
    weights_nk, hidden)`, `_with_program(..., y_l1, layout, math_fidelity, weights_nk)`; his `flat_combine_overlap`
    declaration dropped.
  - `flat_routed_expert.cpp` (6): the same argument order; config `.layout` then `.weights_nk`; his
    `flat_combine_overlap` body dropped; `_with_program`'s program key = his fields + `layout.key()`, then ours
    (`math_fidelity`, `weights_nk`).
  - `flat_routed_expert_nanobind.cpp` (3): his `layout` / `output` / `y_l1` bindings and docs plus ours; his
    `flat_combine_overlap` binding dropped.
  - `device/flat_routed_expert_plan.hpp` (3): his config fields (`y_l1`, `cmb_no_go`, `cmb_slot_order`, `layout`)
    then `weights_nk`; the same order in `attribute_names` / `attribute_values`.
  - `device/flat_routed_expert_plan.cpp` (4): `nsg = layout.single_subgrid ? 1 : <old rule>`, then FIX.1's
    automatic one-subgrid fallback, its `std::getenv("MIMO_FL_GU_SPLIT" / "_GU_BF16")` ported to
    `cstr(pr.gu_split)` / `cstr(pr.gu_bf16)`; the DRISC-pure choice and two probe reads (`FlatProbes`): his.
  - `device/flat_routed_expert_program_factory.cpp` (5): MathFidelity spelling and the x multicast / snake args
    (`xswap` gone) and the x-forwarder kernel: his; the writers' report order: ours (`if (cfg.cmb_rt)` -> slot order;
    `flat_with_program` always sets `cmb_slot_order`, `SE_CMB_STEPS` belonged to the removed overlap); one duplicated
    `add_rt` of the gate/up readers removed (both sides had moved it).
  - `flat_expert.py` (7): `FlatRoutedExpert(..., layout=None, weights_nk=False, check_exact=False)` and
    `__call__(..., output=None, hidden=0)`; the cache key = his `_weight_packing(lay, nk=weights_nk)` (an `nk`
    argument added to it: the same key our inline code built).
  - `device/flat_drisc.cpp` (2), `device/kernels/se_drisc.hpp` (1), `device/kernels/se_drisc_gu.cpp` (2): our side
    was only the repo formatter's reflow: his file taken whole, then clang-format.
- Merge fix (no textual conflict): his new K-group loop in `se3_compute.cpp` (`SE_GU_KG > 1`, on by default in every
  layout) called `matmul_block(..., false, ...)`; now `SE_WT`, as every other weight matmul (without it a
  `weights_nk` plan with gate/up row passes multiplies untransposed [N, K] tiles).
- After the merge: clang-format (repo style file) on every changed C++ file, black 23.10.1 on the Python files. No
  `tools/profiler/kernel_profiler.hpp`, `fabric/fabric_edm_packet_header.hpp` or `<tt-metalium/...>` include left in
  the kernels; every compute init the kernels call exists on this base. No `SE_DYN_LPX`, `routing_weights`,
  `fp8_act_quant`, `AddrSrc::RoutingWeights` or `flat_combine_overlap` code left.
- Who keeps the old plan (`layout=LEGACY`): deepseek_v41_flash_d_p `tt/experts.py`, `tt/shared_expert.py`,
  `tt/perf_experts.py`; `tt/weighted_combine.py` passes `layout=fe.layout` to `flat_routed_expert_with_program` (the
  op re-plans per call: the plan the weights were laid out with). glm53_flash_d_p `tt/experts_ag.py` and the
  glm53_flash_d_p_lb flat tests (`test_flat_{scale_probe,stress,stage_probe,balanced_sweep,vs_unified_accuracy,
  xpath_probe,plan}.py`): no record says GLM-5.3 follows the new defaults. In this folder: the model cases
  (`tests/cases.py` `"layout": "LEGACY"`, `test_flat_routed_expert_ttnn.py`, `weighted_case.py`) and the unit tests
  with recorded baselines (`test_flat_expert_indexed_shapes` / `_yrm` / `_mesh`, `test_flat_uneven_split`,
  `test_flat_widths`, `test_weights_nk`). `test_flat_bench.py`: `FLAT_BENCH_LAYOUT=LEGACY` for the recorded GLM-5.3
  numbers (default: his defaults). His closeout tests run his defaults.
- Option-off behaviour: `layout` defaults to his new defaults (`FlatLayoutOptions{}`), so a caller that passes no
  layout changes plan; every caller in the repo passes one (above). The program-cache keys change (new fields), so
  every program recompiles once. The model cases' captured sigs gain `layout`: re-capture at the next O.1.
- Not done here (no build, no device): the build; the plan identity check (`flat_routed_expert_plan` with `LEGACY` vs
  the previous build's plan dict and `_weight_packing` for each DeepSeek-V4.1 call); every test.
- Needed by: deepseek_v41_flash_d_p (the se_yrm fix; keep the fork on the source), owner 2026-10-27
- Files: the whole folder; `../../../models/demos/deepseek_v41_flash_d_p/tt/{experts,shared_expert,weighted_combine,
  perf_experts}.py`, `../../../models/demos/glm53_flash_d_p/tt/experts_ag.py`,
  `../../../models/demos/glm53_flash_d_p_lb/tests/test_flat_*.py`

### flat_routed_expert_with_program: patch_addresses (address-free program-cache key), 2026-10-27
- What: new options `patch_addresses=False` / `extra_addrs=[]`. With patch_addresses the program hash holds no buffer
  address (plan key, extra_key, writers, collector, l1_args sizes, every tensor's spec, the optional tensors'
  presence), and `override_runtime_arguments` (a no-op before) re-applies on a hit what moved since the cached
  program last ran: each buffer's address args (the flat program's AddrPatch list, grouped by buffer, RuntimeArgsData
  pointers cached at the miss), the flat and appended arena-backed CBs when the arena moved, the y writers' report
  (counts_addr) and L1 hand-off args when they changed, and the appended programs' runtime args copied from `extra`
  when `extra_addrs` differ (TT_FATAL without `extra`). On a miss the appended descriptor's globally allocated CBs are
  bound to the call's arena (the caller's descriptor may name a freed arena tensor of the same address); a global
  circular buffer there is refused. `extra` is now held as a non-owning view for the call (was a deep copy of the
  MeshProgramDescriptor per call). Default False: the program, its key and its hit path as before.
  `FlatRoutedExpertProgramFactory::apply_addresses` split out of override_runtime_arguments (same writes).
  tests/weighted_case.py: `patch_addresses` option (as the model wires it) and the model's DS41-118 column-barrier fix
  (one fabric connection per direction a chip has; the padded duplicate hung the harness on 8x4's column ends).
- Why: the address-keyed program missed the cache whenever one activation buffer landed elsewhere (DeepSeek-V4.1 on
  8x4: the gathered x moves every call, +20..40 programs a 40-layer chunk, ~0.55 s of host each, never warm under
  F196). Owner order 2026-10-27.
- Measured (8x4, DeepSeek-V4.1 layer 0, chunk 5120, models/demos/deepseek_v41_flash_d_p/tt/perf_flat_program_key.py):
  op host per hit 0.41 ms (address-keyed) vs 0.44 / 0.46 ms (patched, same / moved x), miss ~0.55 s; a new x address
  every call: +1 program a call vs +0; outputs bit-identical to the address-keyed op on every call (24 / 24). The
  first version (re-apply every patch on every hit) cost 2.0 ms a hit: 26496 arg / CB writes over 32 chips.
  DeepSeek-V4.1 F196 warm wall (40 layers, one 5120 chunk): warm after 1 run (237 -> 237 entries), 10 timed runs with
  misses refused, median 999.8 ms; address-keyed: 9 warm-up runs (+40 +36 +37 +38 +23 +34 +18 +2 +0, 316 -> 504
  entries, 17-30 s each), then a timed run missed (refused): never warm.
- Tests: tests/unit/test_with_program_patch.py (new; BRINGUP_TEST_MESH=8x4 PASS: bit-identical vs the address-keyed
  op, moved x +0 programs, moved arena (extra_addrs changed, args copied) +0 programs); tests/unit/ on one Galaxy
  chip: 38 passed, 4 skipped (the 2x2-mesh tests; FIX.2's 38 / 3 plus the new one, which defaults to 2x2).
- Needed by: deepseek_v41_flash_d_p FIX.5
- Files: device/flat_with_program_device_operation.{hpp,cpp}, device/flat_routed_expert_program_factory.{hpp,cpp},
  flat_routed_expert.{hpp,cpp}, flat_routed_expert_nanobind.cpp, tests/weighted_case.py,
  tests/unit/test_with_program_patch.py, README.md

### Cap the y writers: `max_y_writers` (2026-10-27, deepseek_v41_flash_d_p galaxy_8x4-full, overseer-directed fix)
- What: `max_y_writers=0` (plan config attribute; `flat_routed_expert_plan`, `flat_routed_expert`,
  `flat_routed_expert_with_program`, `FlatRoutedExpert(max_y_writers=)` which passes it to the plan and every call):
  at most this many y writers (down cores + reader tails). In the auto-shaped one-subgrid plan the kept down cores are
  cut to the first `max_y_writers - tails` (the plan's own order) before the columns per core are chosen; other plans
  keep each subgrid's first `cap / nsg`. The cut cells idle (free cells for the appended op). In the plan cache key and
  flat_with_program's flat_key. Default 0: the plan, keys and programs as before.
- Why: on a Galaxy chip whose east DRAM readers sit in column 7 (bh-glx-110-c10u02; column 6 on bh-glx-120-b06u08)
  V4.1-Flash plans 40 down cores of 4 columns; the appended combine's L1 hand-off takes 32 writers (combine_rf
  `L1_MAX_WRITERS`: the receivers' landed counters, MISC words 128..159 / 160..191, and their wx / hwx[32]), so the
  model did not build. Capped at 32 the chip gets the column-6 chip's 32 x 5 down split, so the same weight-layout
  cache key (owner: no ~75 min expert-cache rebuild when moving between Galaxies).
- Results (bh-glx-110-c10u02, east column 7): tests/unit/test_max_y_writers.py 2 / 2 (plan unchanged at 0 and above
  the writers; capped cores = the uncapped plan's first ones; cap 32 -> nd 32, pcds 5, col0s 0..155, the column-6
  layout keys; capped op (27 cores) vs the bfp4 reference min PCC 0.998). Model layer 0 on 8x4: plan down=32,
  EXPERTS_LOAD cache=hit on the b06u08 cache (lay9c3da689dd35).
- Needed by: deepseek_v41_flash_d_p (tt/experts.py, tt/weighted_combine.py)
- Files: device/flat_routed_expert_plan.{hpp,cpp}, flat_routed_expert.{hpp,cpp}, flat_routed_expert_nanobind.cpp,
  flat_expert.py, tests/weighted_case.py, tests/test_flat_routed_expert_ttnn.py, tests/unit/test_with_program_patch.py,
  tests/unit/test_max_y_writers.py, README.md

### Tests: hot-expert routings through flat_routed_expert_with_program (2026-10-27, deepseek_v41_flash_d_p K.1 hang, overseer-directed fix)
- What: tests/unit/test_hot_experts.py: the model's wiring (tests/weighted_case.py, patch_addresses, bf16 sums, multi
  planner, LoFi, max_y_writers 32) on the box's mesh (BRINGUP_TEST_MESH), one bfp4-exact expert in every slot, the
  call's arena and the 16 KB below it filled with random bits first; routings: pad6 (the K.1 call's PAD pattern: 128
  real tokens, every other token on the same 6 experts, ~4900 of a column's 5120 rows each), one_chip (every token on 6
  experts of one chip: 30720 rows, rows_cap 31104), full_column (every column's tokens on experts of that column), and
  a captured routing (HOT_CAPTURE=<moe dump .pt>). Every chip's combine output vs the CPU model (with one expert in
  every slot: sum of the token's weights on the column's experts x ffn(x)). No op change.
- Why: the K.1 stand-in decode hung on its first MoE call (hot experts from PAD rows were suspected). The op passes
  every such routing on a correctly opened mesh; the cause was the mesh's fabric payload (combine_rf CHANGELOG
  2026-10-27, deepseek_v41_flash_d_p DS41-127). Kept as the regression test for hot routings.
- Results (Galaxy 8x4, bh-glx-110): 3 / 3 synthetic + the captured K.1 routing, min PCC 0.99989 on every chip, ~6-9 s a
  case; with the mesh at the router default payload the captured replay hangs with the model's triage signature.
- Needed by: deepseek_v41_flash_d_p K.1
- Files: tests/unit/test_hot_experts.py, README.md

### Merge: patch_addresses (FIX.5), max_y_writers and the hot-expert tests on the Marko sync (2026-10-28, deepseek_v41_flash_d_p galaxy_8x4-full)
- What: the galaxy branch's three entries above, ported onto the 856d97d5864 sync (typed layout, y_l1, DRISC):
  patch_addresses / extra_addrs and max_y_writers after `layout` in flat_routed_expert_with_program (C++, nanobind;
  `y_l1` and `layout.key()` stay in flat_key, max_y_writers appended); max_y_writers after `layout` in the plan config,
  its attributes and the plan cache key; `FlatRoutedExpert.replanned` passes `max_y_writers` too. The sync's
  setenv-free y_l1 replaces the old `MIMO_FL_Y_L1` setenv; patch mode still keeps every address out of the key (the
  synced factory's DRISC job args go through AddrSrc as before). The non-owning `extra` view (FIX.5) replaces the
  sync's copy. tests: test_with_program_patch.py and test_hot_experts.py run at `LEGACY` and at the model's marko
  layout; test_max_y_writers.py pins `LEGACY` for the 40-core case and adds test_plan_cap_marko.
- Why: keep both sides' features (owner, 2026-10-28).
- Found: under the marko layout (even split, one subgrid) the down cores are at most 32 and the reader tails off, so the
  y-writer cap of 32 is a no-op (plan bit-identical, test_plan_cap_marko); on this east-column-7 Galaxy chip the
  marko plan packs the weights exactly as the capped LEGACY plan (weight key lay9c3da689dd35): no new weight cache.
- Results (Galaxy 8x4, east column 7): test_max_y_writers 4 / 4, test_with_program_patch legacy + marko (bit-identical,
  +0 program-cache entries on a moved x / arena), test_hot_experts 6 / 6 + the captured K.1 routing (min PCC 0.99989
  on 32 chips), test_flat_widths 6 / 6, test_closeout_flat / plans 10 / 10. Not from the merge (the merged plain op is
  origin's plus max_y_writers off): test_flat_routed_expert_op[mimo] (arena_tiles C++ 604 vs the Python builder 570)
  and [tp4] ((16, 1, 6, 2), before the merge too); test_flat_expert_indexed_perf k2 / tp4 "flat" +21.7% / +8.2% at
  LEGACY (the pre-merge run on this node: k2 indexed_rm +4.7% only).
- Needed by: deepseek_v41_flash_d_p (flat and MOE_IMPL=block)
- Files: device/flat_routed_expert_plan.{hpp,cpp}, device/flat_with_program_device_operation.cpp,
  device/flat_routed_expert_program_factory.cpp, flat_routed_expert.cpp, flat_routed_expert_nanobind.cpp,
  flat_expert.py, tests/test_flat_routed_expert_ttnn.py, tests/weighted_case.py, tests/unit/test_with_program_patch.py,
  tests/unit/test_hot_experts.py, tests/unit/test_max_y_writers.py, README.md

### 2026-11-02 deepseek_v41_flash_d_p P.27: down weights bfp4 under bfp8 gate/up (down_weights_bf4, wdtype "bf8d4")
- What: the down weights (and the reader tails' down weights) may be bfloat4_b while gate/up are bfloat8_b. The op
  reads the down format from the down tensors' dtype (`down_weights_bf4_of`, validated: bf8 / bf4 only, bf4 down only
  under bf8 gate/up, reader-tail down = down); the plan (`FlatRoutedExpertConfig::down_weights_bf4`, a plan-cache and
  program-hash field; `flat_routed_expert_plan(down_weights_bf4=False)`) has `wd_tile` for the down rings (h_off), the
  down / rotated / reader-tail regions; the program factory gives the down rings their own CB format and tile size,
  se6_dw its tile bytes, se9_rdown its down block bytes (define SE9_WD_TILE, only when the two differ). Python:
  `W_PAIRS` / `weight_formats(wdtype)`, `FlatRoutedExpert(wdtype="bf8d4")` packs w_gu bfp8 and w_d / w_rd bfp4 (fake,
  check_exact and `.replanned` too); cache files carry "bf8d4". FlatExpert (the Python builder) refuses it.
- Why: EXPERTS_IMPL=bfp8_down4 (owner 2026-11-02): w1 / w3 exact in bfp8, w2 bfp4 (with the model's least-squares
  exponent rounding on the host), A/B-ed against bfp4 / bfp8 / bfp4_mse by P.28 / P.29.
- Off (default, down tiles = gate/up tiles): the plan, kernels' compile args / defines, the plan-cache key and the
  program keys of every existing caller unchanged (the new flat_key word only when on).
- Test: tests/unit/test_down_bf4.py (bf8d4 bit-identical to bf8 on bfp4-exact down weights, vs float64; the plan's
  packing / down cores equal to bf8's, bfp4 gate/up refused). No fork regression run (OV-25: the suites run in F.1).
- Results (Galaxy 8x4, BRINGUP_TEST_MESH=8x4 FABRIC_2D): test_down_bf4 2 / 2 (bf8d4 == bf8 bit for bit on 32 chips,
  worst rel vs float64 0.0204). Model: tests/test_experts_formats.py layer 0 through the MoE block, bfp8_down4 rel
  0.0206 vs golden (bfp8 0.0152, bfp4 0.0350).
- Needed by: deepseek_v41_flash_d_p (EXPERTS_IMPL=bfp8_down4, flat and MOE_IMPL=block)
- Files: device/flat_routed_expert_plan.{hpp,cpp}, device/flat_routed_expert_program_factory.cpp,
  device/kernels/se9_rdown.cpp, flat_routed_expert.cpp, flat_routed_expert_nanobind.cpp, flat_expert.py, README.md,
  tests/unit/test_down_bf4.py

### Port to llk_helper_library `107f838f379` (2026-11-05): removed compute init shims (#60881)
- `copy_tile_to_dst_init_short(cb)` -> `copy_init(cb)` (and `init_sfpu(icb, ocb)` / `copy_tile_init(cb)` ->
  `compute_kernel_hw_startup(icb, ocb); copy_init(icb)`): the new base removed the deprecated shims; same calls
  underneath, no behaviour change.

### Bank-major weight cache + pinned staging upload (2026-11-06, deepseek_v41_flash_d_p load time)
- Why: a cache hit (load_tensor_flatbuffer(path, device)) spent ~4.4 s a layer on 7.6 GB (bfp4, 8x4 Galaxy): the
  WIDTH_SHARDED weight tensor's bank pages are 576 B host ranges, so tt-metal's pinned (device pull) write path refuses
  it (dispatch.cpp batch_large_enough) after enqueue_write_tensor has pinned the mmapped file shard by shard (serial
  page fault-in, cold from disk at ~2.6 GB/s), and the data then goes through the issue queue tile by tile.
- New `bank_major.py`: the same bytes per DRAM bank as a HEIGHT_SHARDED [1, banks x rows, 32] tensor (one contiguous
  host range per bank); `<stem>.bm.bin` twins of the cache files (raw shards, page-aligned); `PinnedStager`: persistent
  host staging tensors (allocate_tensor_on_host, pinned once by PinnedMemoryCache), 8-thread preads, a background read
  ahead (`prefetch_cached`). The op reads its weights by address and dtype only, so its programs are unchanged.
- flat_expert.py: `_load_cached_set` loads the twins when all exist (FLAT_CACHE_BANK_MAJOR=1, default), else the
  .tensorbin path; `_bank_sharded` writes the twin on a miss; `FlatRoutedExpert.cache_files`.
- Needs TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES >= FLAT_CACHE_STAGING_DEPTH (2) x 8 GiB for every chip to be pinned
  (default 4 GiB: the rest take the issue-queue copy, still bank-contiguous).
- Test: /scratch/dnijemcevic/rebase/upload/test_upload_bench.py (device bytes bit-identical per DRAM bank to the
  .tensorbin path; GB/s of each path).
- Needed by: deepseek_v41_flash_d_p (tt/experts.py EXPERTS_PREFETCH)
- Files: bank_major.py, flat_expert.py

### One weight cache layout: bank-major .bm.bin only (2026-11-06, owner: one copy per thing, one layout)
- A cache hit = every laid-out weight file of the layer is a complete `<cache_prefix>.flat.<dtype>.lay<key>.<name>.bm.bin`
  (`FlatRoutedExpert.cache_files` now names them); its 4 KiB header carries everything the loader needs (rows, banks,
  dtype, the width-sharded shape, tile bytes, mesh, shard bytes, stride), so no other file is read. A miss writes
  only the .bm.bin (`bank_major.write_from_host`, tmp + rename); the .tensorbin flatbuffer dump is gone.
- The loader never reads a .tensorbin. A miss whose old-layout `<stem>.tensorbin` files are present logs one
  `FLAT_CACHE miss` warning naming them and the migration: models/demos/deepseek_v41_flash_d_p/tools/
  convert_expert_cache.py (host only, ~11 s a layer; kept for boxes that still have .tensorbin-only caches; it now
  skips a complete .bm.bin, --force rewrites, and writes the same bytes as the miss path).
- Removed: `FLAT_CACHE_BANK_MAJOR` (one layout), `_load_cached` (the .tensorbin load), `_adopt_legacy` and
  `FLAT_CACHE_NO_ADOPT` (it hard-linked pre-layout-key .tensorbin sets: nothing reads those any more).
- `PinnedStager` logs one line when TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES (unset: tt-metal's 4 GiB) is below its
  staging (depth x a layer): the upload stays correct (issue-queue copy for the chips past the limit), only slower.
  The model sets it before the mesh opens (deepseek_v41_flash_d_p tt/settings.py export_pinned_limit). The upload
  asserts the file's mesh is the device's.
- Users of the cache (cache_prefix): deepseek_v41_flash_d_p (tt/experts.py, tt/moe_block_adapter.py) and
  glm53_flash_d_p (tt/experts_ag.py, GLM_EXPERTS_CACHE): both now hit only on .bm.bin; an existing .tensorbin cache
  converts with the tool (positional file args) or is repacked once on its first miss. Every other FlatRoutedExpert
  caller passes no cache_prefix (no change).
- Test: tests/unit/test_bank_major_cache.py (CPU: file round trip / completeness, the permutation, hit = all .bm.bin,
  a missing or damaged file misses the whole layer, a .tensorbin never read and named in the miss line, the pin-limit
  line once); deepseek_v41_flash_d_p/tests/test_expert_cache_layout.py (the converter's file == the miss path's,
  under tt-metal's mock cluster).
- Files: bank_major.py, flat_expert.py

### Pinned host memory raised only during the expert upload, released after (2026-11-06, owner)
- What: four bindings on `ttnn._ttnn.operations.bringup` (device/flat_pinned.cpp, compiled with tt_metal's internal
  include dirs like flat_drisc.cpp): `pinned_memory_limit(device)`, `set_pinned_memory_limit(device, bytes) -> previous`
  (the mesh's MetalEnvImpl rtoptions, read by PinnedMemoryCache::try_pin at every pin request),
  `release_pinned(host_tensor) -> bytes` (PinnedMemoryCache::release of every shard's host address: the pin is undone
  now, or when a transfer still holding it lets go) and `pinned_cache_entries()`. `bank_major.pinned_upload(mesh,
  limit_bytes=None)`: a nesting window per mesh; the first window given a limit raises tt-metal's limit to it (not when
  TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES is set: an explicit value, e.g. 0, is kept; never lowered); the outermost
  exit (try/finally, also on an error) waits for read-ahead, unpins every staging shard, frees the staging
  (`PinnedStager.release`, the stager dropped) and restores the previous limit. One `FLAT_CACHE pinned limit raised`
  line and one `FLAT_CACHE pinned staging released` line (bytes staged, cache entries dropped, limit restored).
  `PinnedStager`'s below-the-limit line reads tt-metal's actual limit (was the environment variable).
- Why: the model set TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES (16 / 32 GiB) for the whole process before the mesh
  opened, and the staging (2 layers of experts) stayed pinned until the process ended. Lowering the limit alone frees
  nothing (the cache evicts only when a later pin needs room), hence the explicit release. Freeing a staging tensor
  without it was already safe (HostBuffer's final-release hook drops the cache entry before the memory goes); the
  release makes the unpin explicit and immediate.
- Needed by: deepseek_v41_flash_d_p (tt/experts.py: a window around each layer's expert load with
  2 x a layer's experts, held by tt/model.py over the layer loop; the global setting in bringup/hooks.py
  device_params and tt/runners/adapter.py removed). glm53_flash_d_p uses the stager without a window (unchanged:
  default limit, staging kept).
- Test: tests/unit/test_bank_major_cache.py (CPU: raised only inside the outermost window, staging unpinned before it
  is dropped, limit restored, also on an error; an explicit / higher limit kept; the real bindings under tt-metal's
  mock cluster).
- Files: device/flat_pinned.cpp, device/flat_pinned.hpp, flat_routed_expert_nanobind.cpp, CMakeLists.txt,
  bank_major.py, tests/unit/test_bank_major_cache.py

### CL.1: combine_rf deleted; persist_l1 moved in; the combine cases and tests removed (2026-12-02)
- What: `persist_l1.py` moved here unchanged from `../combine_rf/` (flat_expert.py imports it; L1_SMALL persistent
  words, PERSIST_L1). Removed with combine_rf: the two flat_routed_expert_with_program model cases (tests/cases.py:
  the weighted combine and the MoE block exchange) and `test_flat_routed_expert_with_program` /
  `test_flat_routed_expert_exchange`, tests/weighted_case.py, tests/unit/test_hot_experts.py,
  test_with_program_patch.py and test_closeout_plans.py (each built the weighted combine of combine_rf or sized it);
  tests/unit/test_max_y_writers.py keeps the model's cap as a constant (32, the old L1 hand-off's landed counters).
  The op itself (C++ and FlatRoutedExpert) is unchanged.
- Why: owner 2026-12-01, deepseek_v41_flash_d_p CL.1: the flat and carried MoE paths and combine_rf are deleted (their
  only users); the fork is kept (owner: keep flat_routed_expert_ttnn).
- Needed by: none of the shipped paths (deepseek_v41_flash_d_p runs the MoE block, moe_block_ttnn); glm53_flash_d_p
  tt/experts_ag.py and glm53_flash_d_p_lb tests still call the op.
- Files: persist_l1.py (moved), flat_expert.py (import), tests/cases.py, tests/test_flat_routed_expert_ttnn.py,
  tests/unit/test_max_y_writers.py, tests/weighted_case.py, tests/unit/test_hot_experts.py,
  tests/unit/test_with_program_patch.py, tests/unit/test_closeout_plans.py (deleted)

### persist_l1: the mode an argument, no environment read (OV-111)
- What: `persist_l1.configure(small=False, sem_slots=48)` sets where the persistent words live and the packed
  semaphore pool's slots; `small()` / `SEM_SLOTS` read that, never `PERSIST_L1` / `PERSIST_L1_SEMS` from the
  environment. Defaults unchanged (L1, 48 slots): no behaviour change for any caller (none sets either today).
- Why: agent rule 10 (one place for switches; a fork takes behaviour as an op argument), overseer note OV-111 on
  deepseek_v41_flash_d_p PK8.2.
- Needed by: deepseek_v41_flash_d_p PK8.2 (settings lint)
- Files: persist_l1.py
