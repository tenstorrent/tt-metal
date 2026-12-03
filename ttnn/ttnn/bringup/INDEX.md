# Derived TTNN ops (bring-up forks)

When a model bring-up needs a change to an existing TTNN op, the op is copied here and changed here. The original op
is never edited.

Every model has its own fork folder, `ttnn/ttnn/bringup/<ns>/`, where `<ns>` is the short namespace its spec declares
(`forks: {namespace: <ns>}`, e.g. `ds41`). Each of its ops is a folder `<ns>/<op>/`, registered as
`ttnn.bringup.<ns>.<op>`, and is made for and tested with that model only. An op enters a model's folder only as a
copy, in one of three ways:
- forked from a stock TTNN op;
- copied from another model's folder, or from a legacy flat fork, to extend it;
- copied from there to use as-is.

A model never calls, shares or edits another model's copy or a legacy flat fork; those are sources to copy from. The
copy is cleaned to what the model uses and named without model history (no `_<model>`, no `_v2`); its `README.md`
records where it came from (`## Origin`). For a model whose spec declares `forks.namespace`, the orchestrator refuses
an agent step that calls another `ttnn.bringup.*` op or changes another fork folder
(`models/demos/common/bringup/testing/fork_scope.py`).

The flat folders `ttnn/ttnn/bringup/<op>/` (list "Legacy flat forks" below) are the legacy shared forks, registered as
`ttnn.bringup.<op>`. Models without `forks.namespace` still call the ones they use; no new op is added there.

Before forking, check this list: a model's own section first (extend its op behind an option), then the other models'
sections and the legacy list (copy the op into your folder). Each fork's `CHANGELOG.md` lists its origin (source path
and SHA) and every change made to it (what, why, which task).

Python ops (a ProgramDescriptor op in a subfolder, no C++ build) are listed in `PYTHON_OPS`: a model's in
`<ns>/__init__.py` (`ttnn.bringup.<ns>.<name>`), the legacy ones in `__init__.py`; they load and register on first
use. Their own unit suite lives in `<fork>/tests/unit/`; the model cases (bring-up task O.1) are the top-level
`tests/test_*.py`.

How to fork: `models/demos/common/bringup/skill/bringup-fork-op/SKILL.md`. In short: `python
ttnn/ttnn/bringup/fork_op.py <stock op folder> --model <ns> --task <task>` (or `--from <bring-up op folder>`), then
clean the copy, make the change, fill the changelog, `./build_metal.sh`, and run the fork's tests (`<fork>/tests/`). A
fork of a stock op also carries a best-effort selection of its source op's own tests (`tests/source.yaml`, run in place
with `testing/fork_source.py`; baseline in `tests/source_baseline.json`). The model adds a random-input case to those
tests for each call it makes: `models/demos/common/bringup/skill/bringup-fork-tests/SKILL.md` (bring-up task O.1).

A person decides later whether a fork is ported back to the original op. When it is (or the original op now covers
the same problem), the fork is deleted, its users are switched back, and it is listed under "Retired forks" and
in `RETIRED_OPS` (`__init__.py`), so a model's fork-call capture made before that still reads (`fork_cases.py`).

## Model forks

One section per model namespace, `### \`ttnn.bringup.<ns>.*\` (<ns>/): <model>`, made by fork_op.py with the model's
first op; each entry as in the legacy list, its folder `<ns>/<op>`. This section stays above "Retired forks".

### `ttnn.bringup.ds41.*` (ds41/): deepseek_v41_flash_d_p

- `ttnn.bringup.ds41.topk_large_indices` (ds41/topk_large_indices): per-row top-k ids (uint32) of a bf16 ROW_MAJOR tensor, Blackhole; main's own top-k LLK (synced d8954a394ca: MATH / PACK and core-pair row split, #63538 fused join) plus the K' 512 split segmented body (k 512 rows past 32 x 512: Classic -> fused, 1.8-2.4x). Moved from the legacy flat fork by DS.2.
  Consider instead of: ttnn.experimental.topk_large_indices. -> ds41/topk_large_indices/README.md
- `ttnn.bringup.ds41.update_padded_kv_cache` (ds41/update_padded_kv_cache): the stock KV cache write (synced d8954a394ca: one program for the whole mesh); ROW_MAJOR copy calls may write per-chip stripes / cache depths that are whole rows, not 32-row tiles (TP-dedup ratio-2 caches over 4 columns); the input row window (input_row_offset / input_rows) also with tp_axis; `max_grid`. Moved from the legacy flat fork by DS.2.
  Consider instead of: ttnn.experimental.deepseek_prefill.update_padded_kv_cache (ROW_MAJOR caches with non-tile stripes). -> ds41/update_padded_kv_cache/README.md
- `ttnn.bringup.ds41.embedding` (ds41/embedding): the stock ttnn.embedding (synced d8954a394ca) with `max_grid` (its cores inside a rectangle of the grid) and the server order (`server_start` / `server_valid` / `clamp_max`, NC.9: every mesh row's ids in the server's row order in, each chip's natural-order rows out; start / valid runtime values). Moved from the legacy flat fork by DS.2, upstream's `runtime_rows` removed.
  Consider instead of: ttnn.embedding. -> ds41/embedding/README.md
- `ttnn.bringup.ds41.rotary_embedding_indexed` (ds41/rotary_embedding_indexed): indexed RoPE (the stock op, synced d8954a394ca: one program for the whole mesh). Opt-in `output_tensor` (caller's buffer), `max_grid`; chain mode: `input_heads` (heads read in place from a projection's [B, 1, S, H W] TILE output), a ROW_MAJOR input (tilized in the op), `output_layout=ROW_MAJOR`, `output_dtype` bfloat8_b / bfloat4_b (nearest even), `group_heads`: split / to_layout / concat / cast chains around a RoPE as one op. Moved from the legacy flat fork by DS.2, upstream's `row_major_output` removed.
  Consider instead of: ttnn.experimental.deepseek_prefill.rotary_embedding_indexed (with per-chip pre-sliced cos / sin); nlp_create_q_heads_split + rotary + untilize / bfp_round; to_layout + rotary + nlp_concat_heads + typecast. -> ds41/rotary_embedding_indexed/README.md
- `ttnn.bringup.ds41.chunk_program`, `chunk_program_plan` (ds41/chunk_program): deepseek_v41_flash_d_p's per-chunk programs as one native op (NC.7): page copy, glued rows / ids, derive, owned send, stamps; a load-time plan, the per-chunk values runtime args. Moved from the legacy chunk_program_ttnn by DS.3.
  Consider instead of: a Python ProgramDescriptor per-chunk program. -> ds41/chunk_program/README.md
- `ttnn.bringup.ds41.layer_send`, `layer_send_plan` (ds41/layer_send): deepseek_v41_flash_d_p's per-layer fabric sends as one native op (NC.3): window send / fused window write, snapshot broadcast (static / dyn / multi), glued window send, the DECODER_SKIP=replay128 tail send (kind TAIL) and the glued chip-row copies (kind CHIP_ROWS; DS.4, rule 21: were Python programs in tt/). Moved from the legacy layer_send_ttnn by DS.3.
  Consider instead of: a Python ProgramDescriptor per-layer fabric send. -> ds41/layer_send/README.md
- `ttnn.bringup.ds41.gather_engine`, `gather_engine_plan` (ds41/gather_engine): a device-side download manager (GE.1): one launch a gather-hide region walks a static piece table from per-core cursors and sends row ranges to the chips a 4-bit map names (2D fabric). Moved from the legacy gather_engine_ttnn by DS.3.
  Consider instead of: ttnn.bringup.ds41.chunk_program kind OWNED_SEND launched once a piece from the host. -> ds41/gather_engine/README.md
- `ttnn.bringup.ds41.pair_pool` (ds41/pair_pool): softmax-gated pooling of row pairs, [.., R, 2 hd] fp32 = [kv | gate] -> [.., R / 2, hd] in one program (the ratio-2 compressor's pooling). Moved from the native ttnn.pair_pool by DS.3.
  Consider instead of: ttnn.reshape + ttnn.slice + ttnn.maximum + ttnn.subtract + ttnn.exp + ttnn.add + ttnn.divide + ttnn.multiply chains. -> ds41/pair_pool/README.md
- `ttnn.bringup.ds41.pack_fp8_rows` (ds41/pack_fp8_rows): per_token_cast_to_fp8's e4m3 rows + fp32 scales -> Blaze decode's 192-byte indexer key rows (all-zero pad rows stay zero). Moved from the native ttnn.pack_fp8_rows by DS.3.
  Consider instead of: ttnn.experimental.deepseek_prefill.pack_scaled_fp8_kv_cache; host-side packing. -> ds41/pack_fp8_rows/README.md
- `ttnn.bringup.ds41.unpack_fp8_rows` (ds41/unpack_fp8_rows): Blaze's 192-byte rows [.., R, 192] (rows [lo, hi) of a batch) -> e4m3 x scale rounded to nearest even onto bfloat8_b tiles, in place at a tile row. Moved from the native ttnn.unpack_fp8_rows by DS.3.
  Consider instead of: ttnn.experimental.deepseek_prefill.per_token_cast_back + slices / bitcasts + tilize + bfp_round. -> ds41/unpack_fp8_rows/README.md
- `ttnn.bringup.ds41.block_gather` (ds41/block_gather): each row's chosen blocks of B adjacent scores (one 64-byte DRAM read a block) for an exact block pre-selected top-k. Moved from the native ttnn.block_gather by DS.3.
  Consider instead of: ttnn.gather on long ROW_MAJOR rows (whole row in L1 a core). -> ds41/block_gather/README.md
- `ttnn.bringup.ds41.block_keys` (ds41/block_keys): the second top-k's positions back to key ids (ids[pos / B] B + pos % B). Moved from the native ttnn.block_keys by DS.3.
  Consider instead of: ttnn.gather + integer ttnn ops. -> ds41/block_keys/README.md
- `ttnn.bringup.ds41.block_max_bf16` (ds41/block_max_bf16): ROW_MAJOR fp32 block maxes (strip-major) -> bf16 [Sq, NB]. Moved from the native ttnn.block_max_bf16 by DS.3.
  Consider instead of: ttnn.typecast of ROW_MAJOR fp32 block maxes (tilize + typecast + untilize); strided ttnn.slice + ttnn.maximum block folds. -> ds41/block_max_bf16/README.md
- `ttnn.bringup.ds41.ckv_bfp4_rows` (ds41/ckv_bfp4_rows): a ROW_MAJOR bf16 row tensor's rows (a served cache slab) -> 320-byte bfloat4_b row records, tilized on the core; source row / record row / row count runtime values. Moved from the native ttnn.ckv_bfp4_rows by DS.3.
  Consider instead of: ttnn.slice / page copy + ttnn.to_layout(TILE) + ckv_bfp4. -> ds41/ckv_bfp4_rows/README.md
- `ttnn.bringup.ds41.ckv_bfp4`, `bfp_round` (ds41/bfp_pack, native C++ since DS.4): bf16 TILE rows -> bfloat4_b / bfloat8_b row records or bfloat8_b window blocks (options rounded, prefix, compact, max_grid), and bf16 TILE -> bfloat4_b / bfloat8_b TILE (new or in place at a row), SFPU-rounded to nearest even. Moved from the legacy ckv_bfp4_ttnn by DS.3; ported from its Python ProgramDescriptor programs by DS.4 (same kernels, same bytes).
  Consider instead of: ttnn.typecast to bfloat4_b / bfloat8_b (+ a tile -> row reshuffle); host-side packing. -> ds41/bfp_pack/README.md
- `ttnn.bringup.ds41.grouped_matmul` (ds41/grouped_matmul): batched matmul with one weight per group, bank-local weights (`w_layout`, host helpers ttnn.bringup.ds41.host.gmm_bank), `concat_out`, fp32 partials. Moved from the native ttnn.grouped_matmul by DS.3.
  Consider instead of: ttnn.matmul with per-batch weights at small M. -> ds41/grouped_matmul/README.md
- `ttnn.bringup.ds41.fabric_reduce_scatter`, `fabric_reduce_scatter_prepare` (ds41/fabric_reduce_scatter): reduce-scatter over the 2D fabric, DRAM to DRAM, plan and counters per mesh in C++ (prepare at load), opt-in `exact_fp32_add`. Copied from the native ttnn.fabric_reduce_scatter (it stays for glm53) by DS.3, without the no-op cache_descriptors / program_hash / prepared.
  Consider instead of: ttnn.reduce_scatter, ttnn.experimental.reduce_scatter_minimal_async. -> ds41/fabric_reduce_scatter/README.md
- `ttnn.bringup.ds41.rms_norm` (ds41/rms_norm): the AI-generated RMSNorm (C++ host side): `weight`, `input_window`, `dtype`, `pack_precise`, `bfp8_twin`, `output_tensor`, `max_grid`, the split program (`stats_out` / `partial_stats`). Copied from the legacy rms_norm_ttnn (it stays) by DS.3, without the Python builder.
  Consider instead of: ttnn.rms_norm; ttnn.add + ttnn.rms_norm; ttnn.rms_norm_pre_all_gather + all_gather + ttnn.rms_norm_post_all_gather; ttnn.slice (+ ttnn.typecast) + ttnn.rms_norm of a column block. -> ds41/rms_norm/README.md
- `ttnn.bringup.ds41.mhc_pre`, `mhc_pre_pack` (ds41/mhc_pre): mHC coefficients (DeepSeek-V4's split / Sinkhorn, fp32 SFPU) + collapse from the reduced row (`collapse_pre`, `partials`, `coefficients_given`), and the partial row / engram pack. Copied from the legacy mhc_pre_ttnn's mhc_pre_xing / mhc_pre_xing_pack (it stays) by DS.3, without the plain mhc_pre, the Xing math and the Python builder.
  Consider instead of: matmul + sigmoid + Sinkhorn op chains + mul / add collapse; ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn; ttnn.multiply + ttnn.slice + ttnn.sum chains of per-stream dot products / sums of squares. -> ds41/mhc_pre/README.md
- `ttnn.bringup.ds41.mhc_post` (ds41/mhc_post): fused mHC residual mix X' = post * F + comb^T X, fp32, with `stats_weight` (the next hc step's partial row), `collapse_pre` + `norm_weight` + the FFN feed (`fast`, `v2`, `feed_ports_beyond`), output buffers. Copied from the legacy mhc_post_ttnn (it stays) by DS.3, without the Python builder.
  Consider instead of: per-stream ttnn.mul + ttnn.addcmul chains (an identity comb: residual adds h_k + g_k v); mhc_post + ttnn.matmul + mhc_pre_pack on the new streams; ttnn.slice of post / comb out of the mixes; ttnn.typecast of a bf16 F to fp32; mhc_post(stats_weight=) + ttnn.bringup.mhc_pre_xing(collapse_pre=) on its outputs; ttnn.bringup.rms_norm of that collapsed y; ttnn.experimental.all_to_all_async_generic of that y over a mesh axis. -> ds41/mhc_post/README.md
- `ttnn.bringup.ds41.sparse_sdpa`, `SparseKVFormat` (ds41/sparse_sdpa): sparse MLA prefill over the top-k latents with the 4-bit row records (ROW_BFP4 / ROW_BFP8) plus a bf16 window (`kv_window`), packed lanes (`kv_lanes` / `kv_lane_of_chip` / `kv_lane_map_runtime`), `max_grid`, sink. Copied from the legacy sdpa fork (it stays) by DS.3: sparse_sdpa only, the rest of the SDPA family not copied.
  Consider instead of: ttnn.transformer.sparse_sdpa (bf16 / fp8 kv only). -> ds41/sparse_sdpa/README.md
- `ttnn.bringup.ds41.ring_indexer_score`, `IndexerScoreProgramConfig` (ds41/indexer_score): the fused ring DSA indexer score (fp32 DEST): natural query blocks / rows over the block-cyclic key cache, block epilogue (block_keys / block_max_out / block_bias / block_max_compute), packed one-call ring (lane_rows, lane_ranges, keys_gathered, up to 8 key buffers). Copied from the legacy indexer_score fork's ring_indexer_score_dsa (it stays) by DS.3, without the non-ring / MSA entry points.
  Consider instead of: ttnn.experimental.ring_indexer_score_dsa; ttnn.all_gather + ttnn.experimental.indexer_score_dsa; strided ttnn.slice + ttnn.maximum block pools. -> ds41/indexer_score/README.md
- `ttnn.bringup.ds41.moe_block.moe_head`, `sparse_dispatch_2d`, `routed_experts_combine`, `moe_tail`, `flat_routed_expert`, `moe_block_plan`, `moe_block_arena_spec`, `MoEBlockResources`, `pinned_memory_limit` (ds41/moe_block; Python block models/demos/deepseek_v41_flash_d_p/tt/moe_block/moe_block.py, weight prep ds41/host/moe_weights.py): main's MoE block (synced to origin/main df3639eede3 by P1.7) plus split rows (a token row in two fabric packets below a row's payload). Options: weights_nk, x_min_piece_bytes, down_banks_nearest; MoEBlockConfig.shared_scatter_columns and router_canonical_sum (a token row's bits independent of its TP chip, PB.7). No core cap of its own (main's plans keep matmul cores <= 110). Moved from the legacy moe_block_ttnn (deleted) by DS.4.
  Consider instead of: ttnn.experimental.moe_block (no options). -> ds41/moe_block/README.md
- `ttnn.bringup.ds41.high_bw_all_gather` (ds41/high_bw_all_gather): the stock all-gather (@ 31ede48ef96) with `send_noc` (the senders' / local-copy writers' NoC, readers on the other, link workers placed by its hops; default 1 = stock), Python API cleaned to the model's arguments. NB.1: the gather-hide calls on grid column 11 (HBAG_SEND_NOC).
  Consider instead of: ttnn.experimental.high_bw_all_gather. -> ds41/high_bw_all_gather/README.md

## Retired forks

Deleted; use the op named instead. Their history is in git (the fork's CHANGELOG.md before the retiring commit).
This section stays above the legacy list: op-gen (plan/op_export.py) appends its ops at the end of the file.

- retired `ttnn.bringup.nlp_concat_heads`, `ttnn.bringup.slice_write`, `ttnn.bringup.nlp_create_qkv_heads` /
  `nlp_create_q_heads_split` (forks nlp_concat_heads, slice_write, nlp_create_qkv_heads; 2026-12-01, owner Phase 1
  step 4, deepseek_v41_flash_d_p P1.4) -> `ttnn.experimental.nlp_concat_heads`, `ttnn.experimental.slice_write`,
  `ttnn.experimental.nlp_create_qkv_heads` / `nlp_create_q_heads_split`: cap-only forks (the stock op + `max_grid`,
  FIX.15). Main's convention caps matmuls only, so data movement runs on the whole grid. Their only user,
  deepseek_v41_flash_d_p, calls the stock ops through tt/cores.py (`slice_write`, `concat_heads`, `q_heads_split`);
  its wo_a writes the concatenated heads itself (`ttnn.grouped_matmul(concat_out=True)`), so no stock op without a
  grid runs inside its gather-hide sub-device regions.
- retired `ttnn.bringup.high_bw_all_gather` (high_bw_all_gather_ttnn; 2026-12-02, owner, deepseek_v41_flash_d_p CU.2) ->
  `ttnn.experimental.high_bw_all_gather`: the stock all-gather with a row range (`gathered_dim_start`, PB.6L). Its
  only caller, deepseek_v41_flash_d_p's non-owned bfp4 history range gather (PACKED_HIST_OWNED=off), went with that
  switch (CU.1); owned histories take tt/history_gather.owned_range. Last commit with it: 38cc2102a44.
- retired `ttnn.bringup.prepare_program` / `run_prepared` (2026-12-01, owner): Python-built programs are native C++
  ops now (or main's `ttnn.generic_op` off the shipped paths). The raising tombstones went too (deepseek_v41_flash_d_p
  CL.1, 2026-12-02): the names no longer exist. History: git log of ttnn/ttnn/bringup/prepared_program.
- retired `ttnn.bringup.combine_rf.<module>` (combine_rf; 2026-12-02, owner, deepseek_v41_flash_d_p CL.1): the
  token-split MoE pieces around the flat expert (weighted fabric combine, sparse 2D dispatch, combine planner, router
  top-k, ...). Its users were deepseek_v41_flash_d_p's flat and carried MoE paths and Kimi-K3's
  tt_k3_token_split_moe, all deleted; the shipped MoE is the MoE block (`ds41/moe_block` since DS.4). Moved out unchanged first:
  `mesh_plan` / `route` to models/demos/deepseek_v41_flash_d_p/tt/mesh_plan.py, `persist_l1` to
  flat_routed_expert_ttnn/persist_l1.py, the Ethernet / NoC maps matmul_reduce_scatter reads to
  ttnn/ttnn/operations/matmul_reduce_scatter/eth_maps.py.
- retired `ttnn.bringup.moe_block_main.*` (moe_block_main_ttnn; 2026-12-02, owner, deepseek_v41_flash_d_p CL.1) ->
  `ttnn.bringup.ds41.moe_block.*` (ds41/moe_block): Marko Staletovic's older reworked block (fused head / tail), with its
  Python block models/demos/moe_block_main; deepseek_v41_flash_d_p's MOE_BLOCK_SRC=main was its only user. Its
  routed-weight cache files (`.moe_main.<plan>`) are still read where the new block lays the weights out the same
  (tt/moe_block_v2_adapter.py `_MAIN_ALIAS`).
- retired `ttnn.bringup.moe_grouped_topk` (2026-11-06, owner): the fused MoE gate fork with fp32_selection's 23-bit
  sort and opt-in fp32_activation (the fp32 softplus for sqrtsoftplus routers). Upstream #60550 (`e5e853c3cd1`) made
  the stock `ttnn.experimental.deepseek_prefill.moe_grouped_topk` select in fp32 (keys, bias add, its own
  fp32-accurate sqrt(softplus) on Blackhole); this branch's stock `fp32_selection` normalizes the weights in fp32. Its
  user deepseek_v41_flash_d_p tt/router.py and that model case (tests/test_router_stock_topk.py) were deleted with the
  flat MoE path (CL.1, 2026-12-02); the stock `fp32_selection` edit stays for glm53_flash_d_p tt/router.py.
- retired `ttnn.bringup.fabric_all_gather` (fabric_all_gather_ttnn; 2026-11-06, owner) ->
  `ttnn.experimental.high_bw_all_gather` (#61387): the fabric all-gather from `mstaletovic/mimo-v2-dp` @ `b45a923d73c`
  (link-rate program: NoC1-placed port cores, counter-gated relays). Upstream #61387 (`f5985995a23`) rewrote the stock
  op on the same program; the fork had API ports only, same Python signature, shared validation. 8x4 A/B of
  deepseek_v41_flash_d_p's 7 calls: outputs bit-identical on every chip, device 3161 us (stock) vs 3014 us (fork) a
  chunk. Its users (glm53_flash_d_p tt/common.py, tt/mla_attention.py, tt/experts_ag.py; deepseek_v41_flash_d_p
  tt/ccl.py) call the stock op with the same arguments. Its 19 model cases moved to
  `models/demos/deepseek_v41_flash_d_p/tests/test_all_gather_stock.py` and
  `models/demos/glm53_flash_d_p/tests/test_all_gather_stock.py` (bit-exact, on the stock op). The Python prototype and
  its `plan()` moved to `fabric_reduce_scatter_ttnn/fabric_all_gather_py.py` (fabric_reduce_scatter plans with it).

## Legacy flat forks

Shared forks `ttnn.bringup.<op>` (folder `<op>/`), called by models without `forks.namespace`; a source to copy from
for every model. Each folder's `README.md` has what the op does, its options, measured numbers, limits, a sample call and the models
that use it. Its `CHANGELOG.md` has the source path and SHA and every change.

- `ttnn.bringup.unified_routed_expert_moe` (unified_routed_expert_ffn): all local experts' gated FFN (down(act(x Wg, x Wu))) over the flat dispatched buffer in one program; adds GeluTanh, weights_transposed ([N, K] weights); precision only (rule 7): opt-in high_precision.
  Consider instead of: ttnn.experimental.deepseek_prefill.unified_routed_expert_moe; a per-expert ttnn.linear + activation loop. -> unified_routed_expert_ffn/README.md
- `ttnn.bringup.dispatch` (dispatch): MoE token dispatch of each token's rows to its top-k experts' chips into a flat per-chip buffer + metadata; adds a 1-device dispatch axis (no fabric).
  Consider instead of: ttnn.experimental.deepseek_prefill.dispatch; ttnn.all_gather + per-expert gathers. -> dispatch/README.md
- `ttnn.bringup.combine` (combine): inverse of dispatch, expert outputs back to [token, top-k slot] on the origin chip (unweighted; the caller does the weighted sum); adds a 1-device dispatch axis.
  Consider instead of: ttnn.experimental.deepseek_prefill.combine; per-expert insert + all-to-all. -> combine/README.md
- `ttnn.bringup.offset_cumsum` (offset_cumsum): expert histograms -> dispatch offsets, total counts, expert region offsets and every device's offsets row; skips the all_gather on a 1-device dispatch axis.
  Consider instead of: ttnn.experimental.deepseek_prefill.offset_cumsum; ttnn.all_gather + ttnn.cumsum + host math. -> offset_cumsum/README.md
- `ttnn.bringup.rms_norm` (rms_norm_ttnn): AI-generated perf-optimized drop-in for ttnn.rms_norm (residual add, weight, bias, any placement, TILE / ROW_MAJOR), opt-in returned residual sum; at fp32 DEST also accuracy fixes (no option); opt-in split program: a norm over rows split across chips (`stats_out` partials, all_gather, `partial_stats`), a column window of a wider input, the output dtype. Opt-in `output_tensor` (caller's buffer, same bytes; P.16); opt-in `pack_precise` (bfp8 output in one rounding) and `bfp8_twin` (a second bfloat8_b output = typecast of the bf16 one; P.21). Tile-aligned widths only since MN.1 (main's kernel_lib; fork-local AccumulateViaAdd reduce).
  Consider instead of: ttnn.rms_norm; ttnn.add + ttnn.rms_norm; ttnn.rms_norm_pre_all_gather + all_gather + ttnn.rms_norm_post_all_gather; ttnn.slice (+ ttnn.typecast) + ttnn.rms_norm of a column block. -> rms_norm_ttnn/README.md
- `ttnn.bringup.scaled_dot_product_attention`, `chunked_scaled_dot_product_attention`, `sparse_sdpa`, `ring_mla` and the rest of the SDPA family (sdpa): SDPA fork: V narrower than K, ring_mla / ring joint with kv_actual_isl=0; precision only (rule 7): sparse_sdpa high_precision / fp32_output / fp32_scores / bf16_probs, ring_mla at fp32 DEST. sparse_sdpa kv_format BF16 + kv_window (KV_WINDOW: a bf16 history table + a bf16 window tensor, [window | top-k] lists; deepseek_v41_flash_d_p P.38); kv_format ROW_BFP4 + kv_window: bfloat4_b row records (ckv_bfp4) gathered by NoC reads and turned into bfp4 tiles by the unpacker, a bf16 window tensor (or 576 B bfloat8_b window records, or bfloat8_b window blocks of 32 consecutive rows a page) for the first k_chunk (deepseek_v41_flash_d_p 4-bit compressed KV); kv_format ROW_BFP8: a window-only layer's bfloat8_b records; kv_lanes: one kv tensor a device (deepseek_v41_flash_d_p PB.3A packed prefill), kv_lane_map_runtime: the lane map a runtime value (PB.9G chip-aligned lanes; CU.3 removed kv_lane_rows). Synced to main d8954a394ca (P1.6b): also upstream's sparse_sdpa split-K, q / output in L1, sub_core_grids (max_grid cuts the worker grid), and sparse_ring_sdpa. Sparse attention (DSA / MLA, DeepSeek-V4.1's window attention with its sink): the stock ttnn.transformer.sparse_sdpa is the realistic choice, not this fork.
  Consider instead of: ttnn.transformer.* SDPA ops (with V zero-padded to K's width), ttnn.transformer.ring_mla; not for ttnn.transformer.sparse_sdpa (the fork's options are precision only). -> sdpa/README.md
- `ttnn.bringup.indexer_score_dsa`, `ring_indexer_score_dsa`, `indexer_score_msa`, `IndexerScoreProgramConfig` (indexer_score): lightning-indexer scorer fork: key_compression_ratio 2, ring natural_query_blocks over a block-cyclic key cache (natural_query_rows: queries of another chunk than the keys'), an opt-in block epilogue in the ring op (a 0 / -inf per-block bias, per-block max of the scores with the own block pinned); natural_query_lane and the one-call lanes ring (each device its lane's keys, start and kv_len: deepseek_v41_flash_d_p PB.3A; lane_own_extent: each lane buffer gathered to its own extent, PB.3M; up to 8 key buffers, PB.7B; lane_ranges: several query-row ranges a device in one ring call, every value runtime, PB.7C; keys_gathered: the ranges ring on keys the caller already moved to each device, no all-gather, PB.KR; block_max_compute: 32-key block maxes on the compute kernel's FPU, strip-major bf16, PB.FBM); bfloat4_b q / k (the reference's fp4 index query / keys); ccl_beyond_grid: the fused all-gather's workers past max_grid, the score cores keep all of it (rule 18 of 2026-12-01: only matmul cores capped; deepseek_v41_flash_d_p P1.6d); precision only (rule 7): opt-in fp32 DEST for DSA scoring; synced to main d8954a394ca (P1.6a: #65125 one program per mesh except the lanes / ranges calls, #66265 posted score writes, #67130).
  Consider instead of: ttnn.experimental.indexer_score_dsa / ring_indexer_score_dsa; ttnn.all_gather + ttnn.experimental.indexer_score_dsa; strided ttnn.slice + ttnn.maximum block pools or ttnn.repeat_interleave + ttnn.add block biases of the scores. -> indexer_score/README.md
- `ttnn.bringup.mhc_pre`, `mhc_pre_xing`, `mhc_pre_xing_pack` (mhc_pre_ttnn): fused mHC pre step (RMS statistic, projection, pre / post / Sinkhorn coefficients, collapse sum of pre_i x_i) in one program; the xing entries work from a mesh-reduced partial row (Xing4.0 or DeepSeek-V4 math); opt-in `collapse_pre` (coefficients + a collapse with a given / previous pre in one program), `partials` (a TP group's gathered partial rows summed in the op, exact fp32) and an engram mode of `mhc_pre_xing_pack` (per-stream sum h w k, h^2, k^2 in one pass, exact fp32) with opt-in `engram_gate_eps` (the engram gates from the whole sums in the same program, P.24); the xing entries take bf16 streams (exact fp32 sums, bf16 y). Opt-in `hc_output` / `y_output` on the xing entries (caller's buffers, same bytes; P.16).
  Consider instead of: matmul + sigmoid + Sinkhorn op chains + mul / add collapse; ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn; ttnn.multiply + ttnn.slice + ttnn.sum chains of per-stream dot products / sums of squares; rsqrt / sqrt / where / sigmoid chains of engram gates. -> mhc_pre_ttnn/README.md
- `ttnn.bringup.mhc_post` (mhc_post_ttnn): fused mHC residual mix X' = post * F + comb^T X (or comb as stored) over n streams in one program, fp32 accumulation; opt-in `stats_weight` also returns the next hc step's partial row (X' @ W + sum X'^2) from the same pass (fp32 or bf16 F); `post_col` / `comb_col` read post / comb from the packed mixes; bf16 streams with `stats_weight` (bf16 F). Opt-in `output_tensor` / `stats_output` / `stats_scratch` (caller's buffers, same bytes; P.16). Opt-in `collapse_pre` (+ the next step's scalars): also the next hc step's hc (Sinkhorn on the row root) and its collapsed bf16 input y from the same pass (bit-identical to mhc_pre_xing on its outputs; P.34). Opt-in `norm_weight` (with collapse_pre): that y comes out RMS-normalized (exact fp32 row statistic, rsqrt on the row root; P.35). Opt-in `feed_output` (with norm_weight): that y also goes over the fabric into the TP peers' column-split buffer, as an all-to-all would (bit-identical; P.36). Opt-in `fast` (with collapse_pre): the same outputs from a pipelined program (columns streamed in, W read once a block and shared through L1, coefficients built on the SFPU, feed reads 12 packets deep): 137.6 -> 110.8 us a call at [160, 5120] on the 8x4, 179.7 -> 141.0 with the feed; X' / y / feed bit-identical, the sum of squares in another fp32 order (P.83). Opt-in `v2` (with fast): the feed's tiles land in the ports' L1 and stream as units publish, W shared by multicast on column segments, the root's hc transposes on the SFPU; bit-identical to fast; 111.1 -> 102.6 us without the feed, ~143-150 -> 138.4 with it (PB.8). Opt-in `feed_ports_beyond` (with feed_output): the feed's port cores in the grid's first column past max_grid, the units over the whole max_grid; bit-identical; [256, 5120] 239.0 -> 209.3 us (PM.1).
  Consider instead of: per-stream ttnn.mul + ttnn.addcmul chains (an identity comb: residual adds h_k + g_k v); mhc_post + ttnn.matmul + mhc_pre_xing_pack on the new streams; ttnn.slice of post / comb out of the mixes; ttnn.typecast of a bf16 F to fp32; mhc_post(stats_weight=) + ttnn.bringup.mhc_pre_xing(collapse_pre=) on its outputs; ttnn.bringup.rms_norm of that collapsed y; ttnn.experimental.all_to_all_async_generic of that y over a mesh axis. -> mhc_post_ttnn/README.md
- `ttnn.bringup.flat_routed_expert`, `flat_routed_expert_plan`, `flat_routed_expert_with_program`; Python `flat_expert.FlatRoutedExpert` (flat_routed_expert_ttnn): every local expert's gated FFN in one spatially pipelined Blackhole program per chip, weights streamed once, counts read on device; typed layout options (`layout=`, presets in flat_layouts.py: default DRISC-only / even split, `LEGACY` the older plan every model here pins); opt-in weights_nk, hidden, down_fp32, max_y_writers, bfp4 down weights under bfp8 gate/up (down_weights_bf4 / wdtype bf8d4, from the down tensors' dtype) (at most N y writers: an appended combine's L1 hand-off on any Galaxy harvesting); flat_routed_expert_with_program with math_fidelity / weights_nk, and patch_addresses (no buffer address in its program-cache key, every one patched on a hit; DeepSeek-V4.1 FIX.5); any intermediate with a gate/up split, unpadded (I 576 / 1152 at H 5120 on one subgrid, FIX.1); 2 / 3 subgrid plans (TP4 / TP2 at H 7168) in the plain op; precision only (rule 7): x_bf16 / h_bf16 / y_bf16 tiles, pack_stochastic_rounding.
  Consider instead of: ttnn.bringup.unified_routed_expert_moe, a per-expert ttnn.linear loop. -> flat_routed_expert_ttnn/README.md
- `ttnn.bringup.moe_ag_route_plan`, `moe_ag_local_reduce`, `moe_ag_sum_rows_tiled`, `moe_ag_add_rows`, `moe_ag_untilize_active`, `moe_ag_untilize_x` (moe_ag): device programs of the all-gather MoE block (route plan, weighted local reduce with fused send-back, row sums / adds, untilizes): MoE without dispatch / combine.
  Consider instead of: ttnn.bringup.dispatch + expert compute + ttnn.bringup.combine; ttnn.mul + ttnn.sum weighted combine. -> moe_ag/README.md
- `ttnn.bringup.fabric_reduce_scatter` (fabric_reduce_scatter_ttnn): reduce-scatter over the fabric, the native C++ op ttnn.fabric_reduce_scatter since NC.2 (plan, counters and scratch per mesh in C++, program cache; host 46 us a call vs 73 us as the earlier Python prepared program on the 8x4, bit-identical, device equal; the Python route deleted by P1.8); mesh axis or whole-mesh snake; line, ring or two Hamiltonian cycles, row or column blocks, load-time `prepare()`; `cache_descriptors` / `program_hash` / `prepared` kept as accepted no-ops (their refusals only); precision only (rule 7: cross-chip sums in bf16): opt-in exact fp32 adds. The Python all-gather prototype and planner `fabric_all_gather_py.py` stay here (deepseek tt/ccl.py `_num_banks`, glm53 `plan`).
  Consider instead of: ttnn.reduce_scatter, ttnn.experimental.reduce_scatter_minimal_async, ttnn.all_gather + ttnn.add for exact fp32 sums (precision only). -> fabric_reduce_scatter_ttnn/README.md
- `ttnn.bringup.ckv_bfp4`, `bfp_round`, `ckv_bfp4_rows` (ckv_bfp4_ttnn): bf16 TILE rows [.., n, 512] -> 320-byte bfloat4_b (or 576-byte bfloat8_b) row records (32 exponents twice + the values, written by the packer) written in place into a uint8 row table at row0 (or, blocks=True, bfloat8_b blocks of 32 rows a page), rounded to nearest even like the host packer (SFPU round before the pack; the packer alone truncates bfp4 in effect); optional bf16 output of the rounded values. bfp_round: bf16 TILE -> bfloat4_b / bfloat8_b TILE by the same rounding, new or in place at a tile row. `prepared` (ckv_bfp4 and bfp_round): retired by P1.8 (accepted, ignored: main's ttnn.generic_op every call). Opt-in `prefix` (ckv_bfp4: a second input written first, [prefix | ckv] in one call) and `compact` (both: merged core ranges, no per-core runtime args, row0 frozen; ~46-60 us host a call on 32 chips vs ~150); opt-in `dynamic_row0` (ckv_bfp4, compact: row0 a common arg, one program for every row0). `ckv_bfp4_rows` (deepseek_v41_flash_d_p MB.4): the records of a ROW_MAJOR bf16 row tensor's rows (a served cache slab, interleaved or ND-sharded) tilized on the core, source row / record row / row count runtime values (one program), the native C++ op ttnn.ckv_bfp4_rows since NC.5 (host ~20 vs ~60 us a call; the Python route deleted by P1.8; ckv_bfp4 and bfp_round stay Python).
  Consider instead of: ttnn.typecast to bfloat4_b (truncates in effect) / bfloat8_b (half away) (+ a tile -> row reshuffle); host-side packing; ttnn.slice / page copy + ttnn.to_layout(TILE) + ckv_bfp4 of a row tensor's rows (ckv_bfp4_rows). -> ckv_bfp4_ttnn/README.md
- `ttnn.bringup.block_gather`, `block_keys`, `block_max_bf16` (block_select_ttnn): the data-movement steps of an exact block pre-selected top-k: each row's chosen blocks of B adjacent scores (one 64-byte DRAM read a block), the second top-k's positions back to key ids, (strip_major, PB.FBM; the only form since CU.2 removed the fp32 `factor` fold) the score's strip-major bf16 maxes -> [Sq, NB] (length a runtime value or a device tensor); the native C++ ops ttnn.block_gather / block_keys / block_max_bf16 since NC.6 (program cache, host 21-31 vs 63-122 us a call, bit-identical; the Python route deleted by P1.8) (deepseek_v41_flash_d_p PB.BM, INDEXER_BLOCK_SELECT).
  Consider instead of: ttnn.gather on long ROW_MAJOR rows (whole row in L1 a core); ttnn.typecast of ROW_MAJOR fp32 block maxes (tilize + typecast + untilize on a capped grid); strided ttnn.slice + ttnn.maximum block folds. -> block_select_ttnn/README.md
- `ttnn.bringup.prepare_chunk_recurrence` (prepare_chunk_recurrence): KDA chunk preparation with opt-in precise_gate_factors (exact anchored gate exponents, no TF32 bias near the -5 gate bound; a bias fix, realistic). Source @ 6b80daf43e3: upstream's #63309 rewrite (chunk prep -45 us) not merged yet (CHANGELOG, 107f838f379 sync).
  Consider instead of: ttnn.experimental.kda.prepare_chunk_recurrence. -> prepare_chunk_recurrence/README.md
