# Compute-kernel API ordering: reviewed corpus findings

Corpus: **985 kernel files**, 5,910 units (2 architectures × 3 threads), **0 coverage
holes**, **100%** of the discovered kernels analysed.  The full report is
`compute_api_order_corpus.md`; the exact verdict map is
`compute_api_order_corpus_triage.yaml`.

Error findings: **176 reviewed, 149 true positives, 27 false positives (15.3%)**.
The 3,163 `loop-invariant-init` warnings are advisory, are reported in a
separate table, and are excluded from the error total and false-positive rate.

## True positives

### Deprecated API — 10 findings across 2 source sites

`[[deprecated]]` is read from the called declaration; no issue-specific name list
is involved.  Both sites call the deprecated non-templated
`copy_dest_values` overload:

- `models/autoports/zai_org_glm_5_3_flash/tt/kernels/router_tail/compute.cpp:55`
  (6 findings: UNPACK/MATH/PACK × Wormhole/Blackhole);
- `ttnn/cpp/ttnn/operations/experimental/deepseek/moe/moe_gate_mm/device/kernels/compute.cpp:244`
  (4 findings: UNPACK/MATH × Wormhole/Blackhole).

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

### Missing required uninit — 72 findings across 21 source sites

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
- **Pack-untilize** (8 findings): `ttnn/.../experimental/moe_block/flat_routed_expert/.../down_compute.cpp`,
  `ttnn/.../experimental/topk_large_indices/.../compute.cpp`,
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

### Missing init — 30 findings across 9 source files

Operations with no matching init on the path:

- `tests/.../eltwise_copy_block.cpp:32` (2): pack loop with no
  `compute_kernel_hw_startup` / `pack_init`;
- `tt-train/.../sdpa_bw_kv_compute_kernel.cpp:314` (4): `unary_bcast` without
  `unary_bcast_init` on the broadcast path;
- `ttnn/.../eltwise/binary_ng/.../compute/eltwise_binary_sfpu_no_bcast.cpp:146,153`
  (4), `eltwise_binary_sfpu_scalar.cpp:140,146,152` (6),
  `eltwise_where_sfpu.cpp:120` (2): pack path skips `pack_init` / startup;
- `ttnn/.../experimental/quasar/transformer/sdpa_decode/.../sdpa_flash_decode.cpp:827`
  (2), `ttnn/.../normalization/softmax/.../softmax_large_tensor.cpp:733,818,823`
  (6), `ttnn/.../reduction/topk/.../topk.cpp:534` (2),
  `ttnn/.../transformer/gated_delta_attn/.../gated_delta_attn.cpp:434` (2): same
  pack/startup path.

Each site should call `compute_kernel_hw_startup` and the operation's init, or
document why the path is unreachable.

### Stale pack init — 2 findings, 1 site

`tests/.../eltwise_copy_3m.cpp:68` calls `llk_pack_init` before
`llk_pack_hw_configure`; the configure call invalidates the init snapshot.  The
LLK contract is that `configure_pack` owns the format/strides and must run
before the packer init; reorder the two calls.

## Triaged false positives

### `missing-init` checker limitations — 25 findings

- **Legacy 2.0 differential kernels (6 findings):**
  `pack_block_2_0.cpp:46` and `reconfig_srca_2_0.cpp:40` (4, Blackhole) use the
  id-free 2.0 `experimental::copy_init`, which is outside the modelled API
  surface so the legacy `copy_tile` init is not seen; `transpose_wh_dest.cpp:37`
  (2) has libclang emit the dependent `transpose_dest_init` call as an
  `UNEXPOSED_EXPR`, so its LLK init is not followed.
- **Multi-phase startup guard (4 findings):** `owner_b_c.cpp:70` and
  `owner_c.cpp:95` (2 each, PACK × both architectures) wrap
  `compute_kernel_hw_startup` in an `inline bool g_started = false` guard.  The
  checker explores the guard's else path without the once-per-program startup;
  the first phase actually performs full startup.
- **Blackhole-only custom_mm kernels analysed on Wormhole (8 findings):**
  `models/demos/gpt_oss/tt/fused_decode/kernels/{lm_rescore,stream_down_union,stream_gate_up,stream_gate_up_union,stream_matmul,stream_matmul_split}_compute.cpp`
  (1 each) and `stream_qkv_rope_compute.cpp:93,133` (2).  `custom_mm_block_init`
  lives under `#if defined(ARCH_BLACKHOLE)`; on Wormhole its body (and its
  `llk_pack_init`) is not defined, while the Blackhole analysis is clean.
- **Infeasible first-iteration guard paths (7 findings):**
  `mhc_post_mix/.../compute_mhc_post_mix.cpp:107` (4) has `copy_init` inside
  `if (r != cur_r)` where `cur_r` starts `0xFFFFFFFF` and the first token tile is
  always taken; `stream_prefill_compute.cpp:62` (3) has `matmul_block_init` inside
  `if (rt != init_rt || ct != init_ct)` with both init counters starting at 0.
  The bounded path analysis explores the skipped-init branch even though it is
  infeasible on the first iteration.

### `init-arg-mismatch` checker limitation — 2 findings

`models/demos/deepseek_v3_b1/micro_ops/sdpa_tail/kernels/sdpa_tail_compute.cpp:43`
and `tests/tt_metal/tt_metal/test_kernels/compute/sdpa_tail_reconciliation.cpp:33`
(1 each, Blackhole UNPACK) use the experimental `llk_unpack_A_sdpa_init`, whose
sanitizer hook is `unsupported()` and which is outside the modelled API surface.
The custom init does not replace the earlier `copy_init` snapshot even though its
`llk_unpack_A` execute matches the custom init.

### `loop-invariant-init` — 3,163 warnings, all advisory

These are warning-only.  The init is intentionally re-run after a reconfiguration
or to restore per-iteration SFPU state; hoisting is not valid in the general case.
They are excluded from the error false-positive rate.

### Previously triaged false positives and fixed modelling gaps

- **Blackhole fast-tilize:** the original five findings in
  `tilize_16x32_kernel.cpp` were eliminated by correlating conditions that differ
  only by redundant parentheses; regression
  `test_blackhole_fast_tilize_fallback_has_no_false_positives`.
- **Groupnorm `wrong-init`:** the eight false positives were eliminated by
  folding the helper-local `is_sfpu_reduce_path<...>()` constexpr;
  regression `test_helper_local_constexpr_reduce_path_has_no_false_positive`.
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
