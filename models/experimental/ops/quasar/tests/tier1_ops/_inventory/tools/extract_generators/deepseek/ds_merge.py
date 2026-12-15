# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json, copy

OUT = "/localdev/bbradel/tt-metal/models/experimental/ops/quasar/tests/tier1_ops/_inventory/extract/deepseek.json"
a = json.load(open("demo_attn.json"))
m = json.load(open("demo_moe.json"))
u = json.load(open("unit_t3k.json"))
k = json.load(open("ds_kimi.json"))
# reconcile MoE decode output spec at the residual add (sibling: MoE out WIDTH_SHARDED [32,32] on [[0,0,3,6]])
extra = []
for r in a["records"]:
    if r["op"] == "ttnn.add" and r["source"].endswith("decoder_block_2d_base.py:157") and r["phase"] == "decode":
        r["notes"] += " | applies to dense layers 0-2 only (reconciled at merge)"
        r["count_hint"] = "x3 dense layers per decode step"
        n = copy.deepcopy(r)
        n["args"][1]["mem"]["shard"]["grid"] = [[0, 0, 3, 6]]
        n[
            "notes"
        ] = "residual x += moe_out for MoE layers 3-4; MoE decode output WIDTH_SHARDED [32,32] on [[0,0,3,6]] per MoE-side analysis (reconciled at merge)"
        n["count_hint"] = "x2 MoE layers per decode step"
        n["confidence"] = "inferred"
        extra.append(n)
a["records"] += extra
recs = {}


def key(r):
    return json.dumps([r["op"], r["args"], r["kwargs"], r["mesh"]], sort_keys=True)


for d in (a, m, u, k):
    for r in d["records"]:
        kk = key(r)
        if kk in recs:
            e = recs[kk]
            ps = e["source"].split("; ")
            for p in r["source"].split("; "):
                if p not in ps:
                    ps.append(p)
            e["source"] = "; ".join(ps)
            for x in r["reached_from"]:
                if x not in e["reached_from"]:
                    e["reached_from"].append(x)
            for x in r["models"]:
                if x not in e["models"]:
                    e["models"].append(x)
            if r.get("notes") and r["notes"] not in e.get("notes", ""):
                e["notes"] = e.get("notes", "") + " | " + r["notes"]
        else:
            recs[kk] = r
records = list(recs.values())
req = [
    "op",
    "source",
    "reached_from",
    "models",
    "phase",
    "mesh",
    "multi_device",
    "args",
    "kwargs",
    "outs",
    "confidence",
]
bad = [i for i, r in enumerate(records) if any(f not in r for f in req) or (r["multi_device"] and "ccl" not in r)]
print("bad", bad[:10])
notes = (
    "COVERAGE. (1) DeepSeek-V3 decode stress e2e, wh_galaxy_perf, MESH_DEVICE=TG -> mesh (4,8): test_demo[tg_stress] (32 users/row) and test_demo[tg_upr8] (8 users/row), 5 layers (3 dense + 2 MoE), no trace, no MTP, on-device sampling; FABRIC_1D / Topology.Linear (USE_TORUS_MODE unset -> moe.py MoE, not moe_optimized; no deepseek_moe_fast_reduce_nc/reduce_scatter); every other demo case requires DUAL/QUAD or is deselected by -k. "
    "(2) DeepSeek-V3 unit tests, wh_llmbox, MESH_DEVICE=T3K -> deepseek mesh_device fixture always opens [1,8] (ignores indirect params); root `device` fixture tests are [1,1]. Skipped: test_all_gather (skip_with_watcher, CI sets TT_METAL_WATCHER), DRAM-sharded matmul 32x7168x256 (watcher #36314), TG-only tests (reduce_scatter test_nd, interleaved_to_sharded_deepseek, deepseek_moe_post_combine_tilize, rmsnorm_distributed_mesh_device), test_tilize_fp8 (BH only); 2 concat params hit the test's own invalid-shape skip. test_rms_norm.py: test_forward_pass (7 variants x decode32/prefill512) + batch-8 decode. "
    "(3) DeepSeek-V3 module 'host-side' (wh_n150, -m t3k_compat): marker selects only test_lazy_state_dict, test_hf_model_utils, test_generator_vllm, test_row_batched_model, test_get_weight_config, test_config_helpers (test_rms_norm/test_cache_specs_harness ignored). All host-only (fake mesh devices / monkeypatched model __init__); test_generator_vllm opens a real 1x1 mesh via the fixture but DeepseekV3ForCausalLM.__init__ is monkeypatched -> no device ops. ZERO records. "
    "(4) Kimi-K2.7 fused RMSNorm (bh_galaxy 8x4, -k linear-1d) and (5) Kimi-K3.1 media splice (bh_p150 1x1; test_media_splice_host.py is host-only) - see [kimi] note. "
    "DEMO ASSUMPTIONS (inferred): prefill per user (batch 1), prompts padded to 32 tokens -> 8 rows/device after SP split over 4 rows (64 if any prompt >32 tokens); decode residual FP32; WH galaxy compute grid 7x10 (column dispatch); num_links=4; wkv_b1/wkv_b2 activation shard grids depend on runtime DRAM-bank lookup (shard null); topk index dtype assumed UINT16. MLP/MoE decode input is [1,1,B,896] WIDTH_SHARDED [32,128] on 56 cores [[0,0,6,7]] (a 7168-wide config on an 896-wide tensor, both sides agree); dense MLP out WIDTH_SHARDED [32,32] on [[0,0,6,3]], MoE out [32,32] on [[0,0,3,6]] (residual add split at merge). "
    "with_dram_sharded_cores_per_bank imported but absent from models/common/tensor_utils.py in this checkout; treated as no-op (only active with TT_DRAM_SHARDED_MULTICORE=1). Unit-test reached_from ids are descriptive, not exact pytest node ids. "
    "SUB-NOTES: [demo-attn] "
    + a["notes"]
    + " [demo-moe] "
    + m["notes"]
    + " [unit-t3k] "
    + u["notes"]
    + " "
    + k["notes"]
)
out = {
    "cluster": "deepseek",
    "records": records,
    "skipped": a["skipped"] + m["skipped"] + u["skipped"] + k["skipped"],
    "notes": notes,
}
json.dump(out, open(OUT, "w"), indent=1)
from collections import Counter

print(len(records))
c = Counter(r["op"] for r in records)
print(len(c))
print(sorted(c))
print(Counter(r["confidence"] for r in records))
print(Counter(r["mesh"]["skus"][0] for r in records))
