# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json

P = "/tmp/claude-1211405880/s/892938608155/scratchpad/parts/D_fused.json"
skus = ["bh_quietbox_2", "bh_galaxy"]
skipped = [
    {
        "op": "ttnn.generic_op",
        "source": "models/demos/gpt_oss/tt/fused_decode/stream.py:1089",
        "reason": "LinearStream router (out_mode=4, hidden 2880 -> 32 experts, top-4, bf8 DRAM width-sharded streamed weights over 8 banks, x [1,1,32,2880] bf16 TILE L1; ids [1,32] uint16 RM L1, scores [1,32] bf16 RM L1); 2 calls (default + ROUTER_FAST_TOPK define) x 4 cases",
        "reached_from": [
            "models/demos/gpt_oss/tests/unit/test_router_fast_topk_device.py::test_router_fast_topk_matches_default[{random,tie_at_k,all_equal,tie_below_top}-1x1]"
        ],
        "mesh": {"shape": [1, 1], "skus": skus},
    },
    {
        "op": "ttnn.generic_op",
        "source": "models/demos/gpt_oss/tt/fused_decode/stream.py:672",
        "reason": "ExpertGateUpStream (H=2880, INTER=768, 8 experts, top-4, split MXFP4 BFP4+BFP2 streams or native bfloat4_b; x flat [1,1,32,96] bf16 TILE L1 width-sharded on core (0,1); ids/w [1,32] RM L1; act [4,768] bf16 RM L1)",
        "reached_from": [
            "models/demos/gpt_oss/tests/unit/test_split_expert_streams_device.py::test_split_expert_streams_match_reference[{exact,r1,r0,r0_native}-1x1]"
        ],
        "mesh": {"shape": [1, 1], "skus": skus},
    },
    {
        "op": "ttnn.generic_op",
        "source": "models/demos/gpt_oss/tt/fused_decode/stream.py:787",
        "reason": "ExpertDownStream (INTER=768 -> H=2880, top-4; out = flat partial [1,1,32,96] bf16 TILE L1 width-sharded on core (0,1))",
        "reached_from": [
            "models/demos/gpt_oss/tests/unit/test_split_expert_streams_device.py::test_split_expert_streams_match_reference[{exact,r1,r0,r0_native}-1x1]"
        ],
        "mesh": {"shape": [1, 1], "skus": skus},
    },
]
notes = """Fork D (BH fused decode path). RESULT: no non-generic ttnn device ops are reached from the fused-decode scope in gpt-oss-120b tier-1 CI; 0 records.
Gating: fused_decode_layout_supported (tt/fused_decode/config.py:24) and dense_moe_decode_layout_supported require num_experts == 32 (gpt-oss-20b), mesh (1,4), tp=4, ep=1, BH, 8 DRAM banks, system_devices==4. gpt-oss-120b has 128 experts -> model.fused_decode / mlp.indexed_decode / mlp.dense_decode / layer.batched_decode are all False on every SKU (BH QB2 1x4 demo prefill_128 decode, BH galaxy 4x8 demo and test_decoder decode_low_latency, WH). So the demo and test_decoder/test_model decode use the ORIGINAL (non-fused) decode path -> covered by forks A/B/C. use_qk_fused=False too.
Release defaults (settings.py): RELEASE_DEFAULTS_20B only apply to gpt-oss-20b with a real checkpoint on QuietBox 2 (P300_X2, 1x4); 120b and config-only/dummy weights get none -> every GPT_OSS_* switch at its default (off) for this cluster.
test_fused_decode.py: test_fused_decode_matches_reference and test_stock_logits_layout are both @skipif(CI=='true') -> skipped in CI (would also skip for 120b since fused path needs 32 experts). test_reset_params_passes_log_probs_enable_temperature is host-only (monkeypatched TTSampling).
test_router_fast_topk_device.py (BH, pinned [(1,1)], runs on bh_quietbox_2 and bh_galaxy since 1x1 fits; skips on WH) and test_split_expert_streams_device.py (BH 1x1, 4 modes) only launch ttnn.generic_op custom stream programs (listed in skipped) plus from_torch/as_tensor uploads (DRAM width-sharded stream weights, L1 width-sharded flat buffers) and to_torch readbacks, which are excluded by the rules. Note: they use gpt-oss-20b shapes (32 / 8 experts, INTER 768) hard-coded, independent of HF_MODEL.
Host-only/mocked (no device ops): test_fused_decode_config, test_expert_parallel_config (MagicMock ttnn), test_decode_expert_layer (SimpleNamespace mesh, fake split loader), test_mxfp4_split, test_prefill_proj_config (MagicMock mesh_device), test_release_defaults (monkeypatched cluster type), test_lazy_state_dict, test_weight_cache_dense_moe, test_weight_cache_marker, test_weight_source_sums, test_row_sharded_prefill (SimpleNamespace model).
Uncertainty: whether a graph capture would show ttnn.empty / ttnn.as_tensor uploads or generic_op entries for the 1x1 BH stream tests; whether bh_galaxy CI actually opens a 1x1 mesh for the [(1,1)]-pinned tests (assumed yes: 1 <= 32 devices, CI largest-of-one)."""
json.dump({"records": [], "skipped": skipped, "notes": notes}, open(P, "w"), indent=1)
json.load(open(P))
print("ok")
