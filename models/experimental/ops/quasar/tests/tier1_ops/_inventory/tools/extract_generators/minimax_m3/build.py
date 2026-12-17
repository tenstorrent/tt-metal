# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json, collections
import lib

OUT = "/localdev/bbradel/tt-metal/models/experimental/ops/quasar/tests/tier1_ops/_inventory/extract/minimax_m3.json"
RUNTIME = {
    "kv_actual_global",
    "kv_actual_isl",
    "logical_n",
    "chunk_start_idx",
    "kv_len",
    "valid_length",
    "gathered_dim_size",
    "input_batch_index",
    "slot_idx",
    "kv_cache_batch_idx",
    "layer_idx",
    "kv_cache_layer_idx",
}


def nkey(r):
    kw = {k: v for k, v in r["kwargs"].items() if not (k in RUNTIME and v.get("k") == "lit")}
    return json.dumps([r["op"], r["args"], kw, r["mesh"]["shape"]], sort_keys=True)


groups = collections.OrderedDict()
for r in lib.RECS:
    k = nkey(r)
    gr = groups.setdefault(k, {"first": r, "vals": collections.defaultdict(list)})
    for kk, vv in r["kwargs"].items():
        if kk in RUNTIME and vv.get("k") == "lit" and vv["v"] not in gr["vals"][kk]:
            gr["vals"][kk].append(vv["v"])
for r in lib.RECS:
    first = groups[nkey(r)]["first"]
    for kk in list(r["kwargs"]):
        if kk in RUNTIME and r["kwargs"][kk].get("k") == "lit":
            r["kwargs"][kk] = first["kwargs"][kk]
recs = lib.merge(lib.RECS)
for r in recs:
    vals = groups[nkey(r)]["vals"]
    multi = {k: v for k, v in vals.items() if len(v) > 1}
    if multi:
        r["notes"] = (
            r["notes"]
            + " | runtime scalars collapsed (lit shows first value; values seen: "
            + "; ".join(
                f"{k}={sorted(v, key=lambda x: (x is None, x if x is not None else 0))}" for k, v in multi.items()
            )
            + ")"
        ).strip(" |")
    if len(r["notes"]) > 1500:
        r["notes"] = r["notes"][:1490] + " ..."
skipped = [
    {
        "op": "DRAMZeroFill.op (deepseek_v3_b1 micro_op, ttnn.generic_op)",
        "source": "models/demos/minimax_m3/tt/attention/kv_cache.py:133; models/demos/deepseek_v3_d_p/utils/kv_cache_utils.py:1194",
        "reason": "generic_op micro-op zeroing each freshly allocated KV cache (allocate_kv_caches / init_kvpe_cache); excluded by brief",
    },
    {
        "op": "ttnn.allocate_tensor_on_device",
        "source": "models/demos/minimax_m3/tt/attention/kv_cache.py:130",
        "reason": "allocation only (packed ND-sharded KV caches)",
    },
    {
        "op": "ttnn.experimental.minimal_matmul_strided_reduce_scatter_async (fused o_proj+RS)",
        "source": "models/demos/minimax_m3/tt/attention/prefill.py:394",
        "reason": "not reached: use_fused_rs requires CCLManager topology Ring; every covered test builds CCLManager with Topology.Linear",
    },
    {
        "op": "ttnn.begin_trace_capture / end_trace_capture / execute_trace / copy_host_to_device_tensor",
        "source": "tests/unit/test_ring_joint_cache_read_sp_vs_ref.py:392; tests/unit/test_media_splice_vs_ref.py (fixed_height)",
        "reason": "trace/host-transfer plumbing; the traced ops are recorded",
    },
    {
        "op": "ttnn.reset_global_semaphore_value / create_global_semaphore / create_sub_device_manager / load/clear_sub_device_manager",
        "source": "models/demos/minimax_m3/tt/ccl.py; tt/moe/shared_overlap.py",
        "reason": "semaphore / sub-device management",
    },
    {
        "op": "ttnn.experimental.deepseek_prefill.hybrid_routed_expert_moe / moe_fused_swiglu / extract / routed_expert_ffn / insert",
        "source": "models/demos/deepseek_v3_d_p/tt/moe/tt_routed_expert.py:800-921",
        "reason": "not reached: BH path with bf8 expert weights uses unified_routed_expert_moe only (hybrid threshold None)",
    },
    {
        "op": "ttnn.all_gather / ttnn.sum / ttnn.zeros (router bias) / ttnn.pad (allreduce)",
        "source": "tt/mlp.py:288; tt/moe/tt_reduce.py:97; tt/topk.py:160; config.py:87",
        "reason": "fallback branches not taken in covered tests (ccl manager present, post_combine_reduce on, bias present, hidden tile-aligned)",
    },
    {
        "op": "(test) test_vision_*, test_media_splice host-only / fake-device tests",
        "source": "models/demos/minimax_m3/tests/unit/",
        "reason": "host-only selected tests (rotated_chunk_layout, packed_forward_layout, model_variants, checkpoint_dequant, router_precision, precision_configs, shared_overlap_config, adapter_packed_forward, vision preprocess/helpers/config/loader/guards/program-config/placement tests) use host math or fakes: no device ops",
    },
    {
        "op": "(test) test_post_splice_vs_hf",
        "source": "tests/unit/test_media_splice_vs_ref.py",
        "reason": "importorskip transformers.models.minimax_m3_vl (not in the pinned transformers) -> expected SKIPPED",
    },
    {
        "op": "(test) test_fused_gate_vs_ref",
        "source": "tests/unit/test_fused_gate_vs_ref.py",
        "reason": "param id 'device_params0' matches neither '1x1' nor '8x4' -> not selected by any minimax_m3 manifest entry",
    },
    {
        "op": "(test) test_prefill_runtime_packed / test_prefill_runtime_multiturn_resume",
        "source": "tests/unit/",
        "reason": "pytest.skip without HF_MODEL (CI env leaves it unset)",
    },
    {
        "op": "(test) test_model_sp_moe_vs_ref / test_model_sp_tokens_vs_ref / test_model_sp_msa_vs_ref",
        "source": "tests/unit/test_model_sp_vs_ref.py",
        "reason": "@pytest.mark.skip",
    },
    {
        "op": "(test) msa_layer tests; test_indexer_score_msa_accuracy; M3_VISION_ALL_GRIDS-only params (fused_gelu, extra grids, l1 clash)",
        "source": "tests/unit/",
        "reason": "excluded by -k ('not msa_layer') / skipif RUN_INDEXER_ACCURACY / env-gated params",
    },
]
notes = (
    "Static analysis of models/demos/minimax_m3/tests/unit (60 files) for 4 manifest entries. "
    "bh_p150 entries: CI=true + parametrize_mesh_with_fabric -> only '1x1' params run (8x4-only tests yield a skipped '1x1' placeholder); "
    "bh_galaxy entry -k '8x4' -> (8,4) mesh, SP=8 rows x TP=4 cols, FABRIC_1D, CCLManager Topology.Linear, num_links 2. "
    "Config: models/demos/minimax_m3/configs/MiniMax-M3/config.json (HF_MODEL unset): hidden 6144, 64q/4kv heads x128, partial rotary 64, MSA block 128 top-16, "
    "precise_matmuls/norms OFF -> matmul & rms compute_kernel_config None; sharded residual ON (gather_first norms); embed 2D default. "
    "Per-device shapes: TP=4 -> 16 q heads/1 kv head, wqkv [6144,2304], o_proj [2048,6144], attention/MLP close with reduce_scatter_minimal_async dim3 axis1 -> [..,1536]. "
    "Assumed BH 12x10 worker grid (ring-joint SDPA grid (11,10)+ccl offset (11,0); vision linear/SDPA configs and MoE shared sub-device (12,9) configs re-derived in pure python). "
    "Runtime scalars (kv_actual, logical_n, chunk_start, kv_len, gather sizes, slot/layer idx) are hash-excluded/per-call and collapsed: lit = first value, all values in notes. "
    "KV caches: ND_SHARDED DRAM [users*layers,1,cap/8,128], shard [1,1,32,128] over 8 DRAM banks. MoE (EP=32) dispatch/combine/routed-expert internals only partly derived -> unresolved exprs. "
    "Vision: 1x1, grids h16w16 (256 patches) / h36w36 (1296); tower placement l1_interleaved@256, l1_sharded_mlp@1296 (block-shard spec left null)."
)
out = {"cluster": "minimax_m3", "records": recs, "skipped": skipped, "notes": notes}
json.dump(out, open(OUT, "w"), indent=1)
c = collections.Counter(r["confidence"] for r in recs)
print(len(recs), c, len(set(r["op"] for r in recs)))
print(sorted(set(r["op"] for r in recs)))
