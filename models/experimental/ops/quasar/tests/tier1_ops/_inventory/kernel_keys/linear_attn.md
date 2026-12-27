# linear_attn kernel keys

Covers the linear-attention / gated-delta-rule / indexer family:
`ttnn.experimental.kda.*` (8 ops), `ttnn.experimental.gdn.gdn_decode_step`,
`ttnn.transformer.chunk_gated_delta_rule`, `ttnn.transformer.fused_recurrent_gated_delta_rule`,
`ttnn.experimental.indexer_score_{dsa,msa}`, `ttnn.experimental.ring_indexer_score_dsa`,
plus the Quasar copies `ttnn.experimental.quasar.kda.*` / `ttnn.experimental.quasar.indexer_score_*`.

- `sparse_sdpa` / `sparse_sdpa_msa` are already in `sdpa.py` OPS, so they are left out here.
- `ring_indexer_score_dsa` (mainline and quasar) is delegated to `ccl.py` (`_key_ring_indexer`,
  mesh policy `("axis", None, False)`) through importlib, so both files give the same key.

Paths below are relative to `ttnn/cpp/ttnn/operations/`. Self-check: `python3 linear_attn.py`
(hand-built records for every op, plus all 75 extracted records from qwen36, glm53_flash and minimax_m3,
with 0 mismatches).

## Quasar status

None of these ops has an `ARCH_QUASAR` guard in its kernels (grep of kda, gdn, indexer_score,
chunk_gated_delta_rule, fused_recurrent_gated_delta_rule and their quasar copies came back empty).

| op | Quasar copy | builds/runs on Quasar? |
|---|---|---|
| kda.affine_exclusive_scan | yes (quasar/kda) | **no**: TT_FATAL arch==BLACKHOLE, `experimental/kda/affine_exclusive_scan/device/affine_exclusive_scan_device_operation.cpp:37` (same in the quasar copy :37) |
| kda.chain_affine_transforms | yes | **no**: BH-only TT_FATAL `.../chain_affine_transforms_device_operation.cpp:32` (both copies) |
| kda.prepare_chunk_recurrence | yes | **no**: BH-only TT_FATAL `.../prepare_chunk_recurrence_device_operation.cpp:48` (quasar copy :33) |
| kda.qkv_causal_conv1d_silu | yes (no slab path) | m2/DFB with no arch guard; whether it builds has not been checked |
| kda.qkv_causal_conv1d_silu_with_carry | **no copy** | mainline only: m2 plus fabric exchange; unported |
| kda.recurrent_chunk_scan | yes | m2/DFB with no arch guard; build not checked |
| kda.sigmoid_gated_rms_norm | yes | m2/DFB with no arch guard; build not checked |
| kda.summarize_chunk_recurrence | **no copy** | mainline only; unported |
| gdn.gdn_decode_step | **no copy** | m2/DFB with no arch guard (not ported or verified) |
| transformer.chunk_gated_delta_rule | **no** | legacy ProgramDescriptor/CB kernels; **unported**. AUTO wy_inverse uses SFPU only on BH with C==32, else HORNER; the model uses HORNER on Quasar |
| transformer.fused_recurrent_gated_delta_rule | **no** | legacy CB kernels; **unported** |
| indexer_score_dsa / _msa | yes (quasar/indexer_score, metal2 kernels) | **no**: validate requires arch==BLACKHOLE, `experimental/indexer_score/device/indexer_score_device_operation.cpp:540` (the quasar copy has the same check at :494); `test_quasar_op_copies.py` marks it `_BLACKHOLE_ONLY` |
| ring_indexer_score_dsa | yes | same BH guard; key comes from ccl.py |

**Unported or blocked on Quasar:** chunk_gated_delta_rule, fused_recurrent_gated_delta_rule,
gdn_decode_step, qkv_causal_conv1d_silu_with_carry, summarize_chunk_recurrence, the slab path of
qkv_causal_conv1d_silu, and the BH-guarded affine_exclusive_scan, chain_affine_transforms,
prepare_chunk_recurrence, indexer_score_dsa/msa and ring_indexer_score_dsa.

## Per-op selection

### KDA (mainline `experimental/kda`, Metal 2.0 ProgramSpec + DFB)
| op | factory | key props |
|---|---|---|
| affine_exclusive_scan | AffineExclusiveScan | value_blocks>1 → mcast_shared (`kda/factory/` value-block distribution) |
| chain_affine_transforms | ChainAffineTransforms | mcast_shared = value_blocks>1 |
| recurrent_chunk_scan | RecurrentChunkScan | mcast_shared; late_on_writer = mcast && !summary; summary output on/off |
| summarize_chunk_recurrence | (recurrent scan, summary mode) | summary on |
| prepare_chunk_recurrence | PrepareChunkRecurrence | optional inputs present/absent |
| sigmoid_gated_rms_norm | SigmoidGatedRmsNorm | gate present; RM vs TILE |
| qkv_causal_conv1d_silu | QkvCausalConv1dSilu | token_paged, slab (`qkv_causal_conv1d_silu_program_factory.cpp:45-52`), actual_end, RM input → to_layout composite (`rm_input_tilize`) |
| qkv_causal_conv1d_silu_with_carry | QkvCausalConv1dSilu + exchange | extra history-exchange kernel on core (grid.x-1,0) over fabric; `sp_size==1` collapses it with `if constexpr` |

The sequence-parallel (SP) mesh axis only feeds runtime chronology args
(`kda/factory/chronology_binding.hpp`), so every single-device op shrinks to mesh [1,1].

### gdn_decode_step (`experimental/gdn/gdn_decode_step`)
Key: fast_mode source selection, `GDN_FP32_STATE` (fp32_state && fast_mode; TT_FATAL
`gdn_decode_step_device_operation.cpp:245`), `GDN_STATE_PAGE_IDX`, `GDN_*_POOL2`, dtb/nea fp32.
There is one core per value head. All 4 real records are UNRESOLVED (state layout comes from an expr).

### chunk_gated_delta_rule (`transformer/chunk_gated_delta_rule`)
| condition | factory |
|---|---|
| config forces mono | ChunkGdnMono |
| config forces phased, or the cost model prefers phased | ChunkGdnPrep + ChunkGdnScan (`chunk_gdn_phased*.cpp`) |
| `plan_fused_waves` (`chunk_gdn_device_operation.cpp:790`, called from `chunk_gated_delta_rule.cpp:322/401`) is cheaper | ChunkGdnFusedProgramFactory |

- Phased scan: `GDN_MCAST_SENDER/RECEIVER` when `use_mcast && NV>1` (`chunk_gdn_phased_program_factory.cpp:440,532,543`).
- The host composite also tags permute_qk, permute_v, repeat_interleave and pad_concat+slice (when T % C != 0).
- The cost model is ported to Python in double precision; float32 tie-breaks may differ.
- Real records: Fused for HV=8 with T in {512, 1024, 2048}; Phased otherwise.

### fused_recurrent_gated_delta_rule (`transformer/fused_recurrent_gated_delta_rule`)
- Key CT props: per_token (`output_per_token_state`), ring (`initial_state_block_idx`; device_operation.cpp:170,210), has_state, bf16 vs fp32 for in/g/b, and norm.
- One (B,HV) unit per core, with slices from default_num_slices (`kMaxCoresFourSlices=72`).
- Real records give 4 keys. All of them shrink to B=T=H=HV=1 with num_slices=1, which is 1 core.

### indexer_score_dsa / msa (`experimental/indexer_score/device/indexer_score_program_factory.cpp`)
| prop | source |
|---|---|
| k_mcast = group_rows>1 | :143 |
| q_mcast = cols_used>1 | :144 |
| fuse_single = plane_heads==1 && !relu && !bfp8_q | :166 |
| fused_stream_k = fuse_single && !k_mcast && !q_mcast | :168 |
| stream_heads (HB<Hi), qk_col_batch>1, apply_relu (DSA) / synthesize_gate (MSA), block_pool | factory schedule |
| block_cyclic (sp>1 or tp split>1, from mesh shape on block_cyclic_sp_axis) | device_operation |

Also: bpu must be a multiple of 8 and ≤32, and fp32_dest_acc must be false.
`chunk_start_idx` and `kv_len` are runtime-only, so they collapse.

## Shrink rules and >2-core cases
- bfp8 inputs (MSA records) → BFLOAT16, because the op accepts no MX format. The key did not change.
- **indexer**: Hi→1–2, Sq→64, T→512, q/k_chunk 32/256, block 32. Turning k_mcast and q_mcast on together needs a 2x2 core grid, so **4 cores** is the minimum. block_cyclic needs **mesh [2,1]** on the SP axis.
- **chunk GDN**: searches H, HV, T (keeping a partial last chunk when padding is present) and K=V∈{orig,64,32}.
  - Phased shrinks to **2 cores** (scan NV=2 keeps the mcast).
  - Fused needs BH*nv plus producer cores, so its best case is **~6 cores** (H=HV=1, T=768, K=V=32) and up to 14 cores for the T=512 record. It cannot shrink to 2.
- **qkv_causal_conv1d_silu_with_carry**: needs sp>1, i.e. mesh [2,1], plus the exchange core.
- **gdn_decode_step**: cores = num_value_heads, and the heads are tied to the qkv width. Real records are UNRESOLVED and left unchanged.
- **chain_affine / recurrent_chunk_scan**: at V=128 the mcast_shared path uses about 4 cores (value blocks) unless V is reduced.

## Unmodelled
- Fabric 1D vs 2D for the with_carry exchange.
- float32 tie-breaks in the GDN fused/phased cost model.
- Records whose shapes depend on an expr: 1 DSA, 4 gdn_decode_step, plus the affine, chain, recurrent, summarize and 1 prepare record (from glm53 text_demo). These are UNRESOLVED and their shapes are not changed.
