# Compute-kernel API ordering: reviewed corpus findings

Corpus: **1,058 kernel files**, 6,348 units (2 architectures × 3 threads), **0 coverage
holes**, **100%** of the discovered kernels analysed.  The full report is
`compute_api_order_corpus.md`; the exact verdict map is
`compute_api_order_corpus_triage.yaml`.

Error findings: **142 reviewed, 142 true positives, 0 false positives (0.0%)**.
The 3,515 `loop-invariant-init` warnings are advisory, are reported in a
separate table, and are excluded from the error total and false-positive rate.
No per-site false-positive overrides remain in the triage file; every reported
error finding is a reviewed true positive.

## True positives

### Deprecated API — 12 findings across 2 source sites

`[[deprecated]]` is read from the called declaration; no issue-specific name list
is involved.  Both sites call the deprecated non-templated
`copy_dest_values` overload:

- `models/autoports/zai_org_glm_5_3_flash/tt/kernels/router_tail/compute.cpp:55`
  (6 findings: UNPACK/MATH/PACK × Wormhole/Blackhole);
- `ttnn/cpp/ttnn/operations/experimental/deepseek/moe/moe_gate_mm/device/kernels/compute.cpp:244`
  (6 findings: UNPACK/MATH/PACK × Wormhole/Blackhole).

Migrate to the `copy_dest_values<DataFormat>` overload.

### Operand format reconfiguration mismatch — 30 findings across 3 source files

The unpack format state records which operands the last
`llk_unpack_reconfig_data_format*` put on SrcA/SrcB.  Matmul maps argument 0 to
SrcB and argument 1 to SrcA, so the natural-order `reconfig_data_format(in0, in1)`
puts each operand's format on the wrong source when the formats differ.  The
corpus reports the reversed pattern in:

- `ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/mhc_split_sinkhorn/device/kernels/compute/mhc_split_sinkhorn_compute.cpp:175,178,180,182,183,188,194`
  (14 findings: 7 matmul sites × both architectures);
- `ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/mhc_split_sinkhorn/device/kernels/compute/mhc_split_sinkhorn_compute.cpp:176,179,181,183,184,189,195`
  (14 findings: 7 matmul sites × both architectures);
- `tt-train/sources/ttml/metal/ops/sdpa_bw/device/kernels/compute/sdpa_bw_kv_compute_kernel.cpp:314`
  (2 findings: UNPACK × both architectures).

In all three files the matmul helper calls `reconfig_data_format(a, CONSTS)`
(or `reconfig_data_format(cb_query, cb_key)`) before `matmul_tiles(a, CONSTS, ...)`
where `CONSTS`/`cb_key` is the matmul's second operand (SrcA) and `a`/`cb_query`
is its first operand (SrcB).  Reconfigure in the matmul's SrcA/SrcB order (or use
`SrcOrder::Reverse` consistently).  This is the pattern tracked by #39199 and
#39945; the historical fixtures `history_39199_reconfig_order_mismatch.cpp` and
`history_39199_reconfig_order_ok.cpp` pin the reversed and correct order.

### CB window over-push — 2 findings at 1 source site

- `tt_metal/programming_examples/add_2_integers_in_compute/kernels/compute/add_2_tiles.cpp:49`
  (2 findings: PACK × Wormhole/Blackhole): `pack_tile` and
  `cb_push_back(cb_out0, 1)` are called without a preceding
  `cb_reserve_back(cb_out0, 1)`.  Add the reserve before packing/pushing.

### DST window imbalance — 1 finding at 1 source site

- `models/demos/deepseek_v3_b1/micro_ops/sdpa/kernels/sdpa_compute.cpp:111`
  (1 finding: PACK × Wormhole): `tile_regs_release()` executes while
  `tile_regs_wait()` is commented out on line 110, closing a PACK DST window
  with no preceding wait.  Restore the wait (and pair it with the commit).

### Missing required uninit — 74 findings across 21 source files

The curated uninit contract (tilize, untilize, broadcast, fast tilize) is not met
before the kernel ends or switches operation groups.  Groups by operation:

- **Broadcast** (`unary_bcast_init` without `unary_bcast_uninit`, 48 findings):
  `models/demos/blackhole/qwen38_flash_next/.../compute_qkv.cpp`,
  `gdn_step/.../compute.cpp`, `gr_write/.../compute.cpp`,
  `ple/.../gate_compute.cpp`, `shared_expert/.../compute_shared_eltwise.cpp`;
  `tt-train/.../cross_entropy_bw`, `cross_entropy_fw`, `layernorm_bw`,
  `polynorm_bw`, `polynorm_fw`, `rmsnorm_bw`, `softmax` kernels;
  `ttnn/.../experimental/conv3d/device/kernels/compute.cpp`;
- **Tilize** (`tilize_init` / `pack_untilize_dest_init` without the matching
  uninit, 16 findings): `models/demos/deepseek_v3_b1/micro_ops/tilize_8x32/.../tilize_8x32_kernel.cpp`,
  `models/demos/glm53_flash/custom_ops/topk_rows/.../compute_topk_rows.cpp` and
  `compute_topk_rows_seg.cpp`,
  `tests/.../compute_kernel_sentinel.cpp`;
- **Pack-untilize** (10 findings): `ttnn/.../experimental/moe_block/flat_routed_expert/.../down_compute.cpp`,
  `ttnn/.../experimental/topk_large_indices/.../compute.cpp:607,856` (the initial
  `arm_untilize_pack` site at line 607 and the re-arm site at line 856, both
  architectures),
  `ttnn/.../pool/generic/.../compute_pool_2d.cpp`,
  `ttnn/.../pool/upsample/.../bilinear.cpp`.

Fix by calling the matching uninit (`unary_bcast_uninit`, `tilize_uninit`,
`pack_untilize_uninit`) before the kernel exits or switches operation group.

### Init / operation argument mismatch — 5 findings across 2 source sites

- `models/demos/glm53_flash/custom_ops/paged_sparse_sdpa/kernels/compute_paged_sparse_sdpa.cpp:209`
  (1 finding, Wormhole UNPACK): the packed-field tilize helper initializes
  `llk_unpack_tilize_init` with `BlockCtDim = physical_ct_dim` but executes
  `llk_unpack_tilize` with `BlockCtDim = field_ct_dim`.  The partial-field case
  uses different init and execute block widths; make the init/execute
  `BlockCtDim` agree or use the API's intended partial-width mechanism.
- `tt-train/sources/ttml/metal/ops/sdpa_bw/device/kernels/compute/sdpa_bw_kv_compute_kernel.cpp:314`
  (4 findings: UNPACK/MATH × Wormhole/Blackhole): the unpacker/datacopy init and
  execute use different compile-time arguments (`UnpackToDest` / datacopy
  configuration).  This is the static form of the #39184/#39945 LLK unpack
  configuration assert; re-initialize with the execute's arguments or make them
  agree.

### Missing init — 6 findings across 2 source files

Operations with no matching init on the path:

- `tests/.../eltwise_copy_block.cpp:32` (2 findings: PACK × both architectures):
  the copy/pack loop calls `copy_tile`/`pack_tile` without
  `compute_kernel_hw_startup`, `copy_init`, or `pack_init`;
- `tt-train/.../sdpa_bw_kv_compute_kernel.cpp:314` (4 findings:
  UNPACK/MATH × both architectures): `unary_bcast` is used without
  `unary_bcast_init` on the softmax-statistics broadcast path (a raw LLK init is
  used instead).

Each site should call `compute_kernel_hw_startup` and the operation's init (or the
matching `unary_bcast_init`), or document why the path is unreachable.

### Stale/alternate init — 12 findings, 3 sites

- `tests/.../eltwise_copy_3m.cpp:68` (2 findings: PACK × both architectures)
  calls `llk_pack_init` before `llk_pack_hw_configure`; the configure call
  invalidates the init snapshot.  The LLK contract is that `configure_pack`
  owns the format/strides and must run before the packer init; reorder the two
  calls.
- `tests/.../3T/matmul_large_block_zm/zm_3m_pack.cpp:138,141,146,150`
  (8 findings: 4 `llk_pack` sites × both architectures) runs
  `llk_pack_hw_configure` after `llk_pack_init`, invalidating the seated packer
  init before those `llk_pack` calls.
- `tests/.../3T/matmul_large_block_zm/zm_3m_math.cpp:105`
  (2 findings: MATH × both architectures) reaches `llk_math_matmul` with the
  FPU still seated for `math.datacopy` instead of a valid matmul init.

## False positives eliminated / modelling fixes

The previous corpus revision had 27 triaged false positives plus 24
missing-init findings that were **not** real missing startup calls.  All were
eliminated by checker fixes in the final run:

### Newly triaged false positives fixed — 21 findings

- **Blackhole-only `custom_mm` on Wormhole (8 findings):**
  `models/demos/gpt_oss/tt/fused_decode/kernels/{lm_rescore,stream_down_union,stream_gate_up,stream_gate_up_union,stream_matmul,stream_matmul_split,stream_qkv_rope}_compute.cpp`.
  `custom_mm_block_init` is defined only under `#if defined(ARCH_BLACKHOLE)`;
  on Wormhole the call is unresolved and its `llk_pack_init` body is compiled
  out.  Unresolved calls now mark analysis state unknown instead of assuming a
  no-op, so the Wormhole run no longer reports a false missing-init; Blackhole
  is clean.
- **Namespace `inline bool` startup guard (4 findings):**
  `models/autoports/zai_org_glm_5_3_flash/tt/kernels/mla/owner_b_c.cpp` and
  `owner_c.cpp`.  Namespace-scope `inline bool g_started = false` now folds its
  initializer for condition evaluation, selecting the first-call full startup
  path instead of also exploring the reconfiguration-only else branch.
- **Loop-carried conditional init guards (7 findings):**
  `models/demos/glm53_flash/custom_ops/mhc_post_mix/kernels/compute_mhc_post_mix.cpp`
  (4, `if (r != cur_r)` with `cur_r` initialized to `0xFFFFFFFF`), and
  `models/demos/gpt_oss/tt/fused_decode/kernels/stream_prefill_compute.cpp`
  (3, `if (rt != init_rt || ct != init_ct)` with counters starting at 0).
  Inits recorded inside a conditional in a loop are now remembered per loop
  across path runs, so the infeasible skipped-init path no longer re-reports
  missing-init for an operation in the same loop.
- **Experimental LLK init unmodeled by the sanitizer (2 findings):**
  `models/demos/deepseek_v3_b1/micro_ops/sdpa_tail/kernels/sdpa_tail_compute.cpp`
  and `tests/.../sdpa_tail_reconciliation.cpp`.  Experimental LLK APIs whose body
  carries `SAN_HOOK(unsupported())` (outside the rule model, e.g.
  `llk_unpack_A_sdpa_init`) now mark state unknown instead of leaving the prior
  `copy_init` snapshot in place.

### Previously triaged false positives fixed — 6 findings

- **Legacy 2.0 differential kernels (4):** `pack_block_2_0.cpp` and
  `reconfig_srca_2_0.cpp` call the unmodeled id-free 2.0
  `experimental::copy_init`; the unresolved template call is now treated as
  unknown instead of a no-op.
- **Dependent transpose init (2):** `transpose_wh_dest.cpp` uses the Metal 2.0
  generated argument/dataflow-buffer bindings (`get_arg(args::...)`,
  `dfb::...`); unresolved bindings made `transpose_dest_init` unresolvable.
  Unresolved calls now mark state unknown.

### Metal 2.0 generated-binding false missing-init removed — 24 findings

Seven Metal 2.0 kernels using `experimental/kernel_args.h` generated `args::` /
`dfb::` bindings previously produced 24 `missing-init` findings for
`llk_pack` because the generated names are unavailable in synthetic discovery
and `compute_kernel_hw_startup(...)` failed overload resolution (unresolved
call).  All seven kernels do call `compute_kernel_hw_startup` before packing:
`eltwise_binary_sfpu_no_bcast.cpp`, `eltwise_binary_sfpu_scalar.cpp`,
`eltwise_where_sfpu.cpp`, `sdpa_flash_decode.cpp`, `softmax_large_tensor.cpp`,
`topk.cpp`, and `gated_delta_attn.cpp`.  Treating unresolved calls as unknown
removed these false positives; the true `sdpa_bw_kv`/`eltwise_copy_block`
missing-init findings remain.

### New-rule false positives eliminated — 10 findings

- **`cb-balance` (2):** `tests/ttnn/unit_tests/kernel_lib/reduce/kernels/reduce.cpp:102`
  (UNPACK × both architectures) pops the scaler after `reduce()` waited on it
  through a `DataflowBuffer::wait_front` method call and an unresolved
  kernel-local template helper.  DataflowBuffer/CircularBuffer method waits and
  kernel-local unresolved helpers now make CB credits unknown instead of
  assuming zero.  The two `add_2_tiles.cpp` over-push findings remain true
  positives.
- **`dst-balance` (4):** three Blackhole-only/experimental helper kernels
  (`generic_moe_gate_compute.cpp` on Wormhole, `sdpa_compute.cpp`,
  `top32_rm_dev_compute.cpp`) had unresolved template
  `tile_regs_commit`/`tile_regs_release` calls represented as
  `UNEXPOSED_EXPR` overload references; the missing close looked like an open
  DST window.  Balance-event recognition now handles unresolved overload calls
  too.
- **`sfpu-clobber` (4):** `models/tt_dit/layers/kernels/aa_snake_compute.cpp`
  initializes `snake_beta_tile` once and executes it twice; `snake_beta_tile`
  (and `logsigmoid_tile`) are outside the generated SFPU pair table, so the
  generic `op-init` allowed-owner set was empty.  Their requirements now name
  `snake_beta_tile_init` / `logsigmoid_tile_init` explicitly.

`sfpu-clobber` and `llk-assert-failed` have no corpus findings after these
fixes; `dst-balance` has only the reviewed true positive above.

### `loop-invariant-init` — 3,515 warnings, all advisory

These are warning-only.  The init is intentionally re-run after a reconfiguration
or to restore per-iteration SFPU state; hoisting is not valid in the general case.
They are excluded from the error false-positive rate.

### Earlier modelling fixes retained

- **Blackhole fast-tilize:** the original five findings in
  `tilize_16x32_kernel.cpp` were eliminated by correlating conditions that differ
  only by redundant parentheses; regression
  `test_blackhole_fast_tilize_fallback_has_no_false_positives`.
- **Groupnorm `wrong-init`:** the eight false positives were eliminated by
  folding the helper-local `is_sfpu_reduce_path<...>()` constexpr; regression
  `test_helper_local_constexpr_reduce_path_has_no_false_positive`.
- **Macro-local expansion OOM:** profiler kernel `zones_compute.cpp` exposed
  mutable locals inside a macro being misclassified as `const`, recursively
  expanding canonical text until memory exhaustion.  `_decl_is_const` now
  inspects only the declaration's type/prefix; regression `macro_local_const.cpp`
  and the previously missing `zones_compute.cpp` units are clean.
- **Prelude compile-time arguments:** `get_compile_time_arg_val` and
  `get_named_compile_time_arg_val` are now expanded by the analysis prelude from
  a constexpr array covering indices up to 64 (synthetic discovery and captured
  compile flags alike), with source-slice fallback for macro-expanded cursors
  with empty token streams.  This removed the `dit_layernorm_fused_compute.cpp`
  init mismatch, `update_cache.cpp` sequence finding and other path artifacts.
