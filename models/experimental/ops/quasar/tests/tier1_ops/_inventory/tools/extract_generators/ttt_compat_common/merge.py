# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json, collections

P = "/tmp/claude-1211405880/s/892938608155/scratchpad/"
parts = [
    ("A", P + "A_ttt_unit.json"),
    ("B", P + "B_ttt_e2e.json"),
    ("C", P + "C_tttv2.json"),
    ("D", P + "tttc/D_common.json"),
]
recs = {}
skipped = []
notes = []
for tag, f in parts:
    d = json.load(open(f))
    notes.append(f"[{tag}] " + d.get("notes", ""))
    skipped += d.get("skipped", [])
    for r in d["records"]:
        r["op"] = {
            "ttnn.__getitem__": "ttnn.Tensor.__getitem__",
            "ttnn.div": "ttnn.divide",
            "ttnn.mul": "ttnn.multiply",
            "ttnn.sub": "ttnn.subtract",
        }.get(r["op"], r["op"])
        key = json.dumps([r["op"], r.get("args"), r.get("kwargs"), r["mesh"]["shape"]], sort_keys=True)
        if key not in recs:
            recs[key] = r
            continue
        m = recs[key]
        for s in r["source"].split("; "):
            if s not in m["source"].split("; "):
                m["source"] += "; " + s
        for fld in ("reached_from", "models"):
            for x in r.get(fld, []):
                if x not in m[fld]:
                    m[fld].append(x)
        for s in r["mesh"]["skus"]:
            if s not in m["mesh"]["skus"]:
                m["mesh"]["skus"].append(s)
        if r.get("notes") and r["notes"] not in m.get("notes", ""):
            m["notes"] = (m.get("notes", "") + " | " + r["notes"]).strip(" |")
        order = ["resolved", "inferred", "unresolved"]
        if order.index(r["confidence"]) > order.index(m["confidence"]):
            m["confidence"] = r["confidence"]
cov = (
    "COVERAGE (ttt_compat_common). A=Llama-3.1-8B unit (wh_n150 1x1); B=simple_text_demo e2e (wh_n150/bh_p150 1x1, wh_galaxy_perf DP submeshes); "
    "C=tt-transformers module tests (wh_llmbox submeshes 1x1/1x2/1x4/1x8, galaxy 8x4/4x8); D=models/common/tests on wh_llmbox: device ops only from test_metrics (1x1, 4 layout/dtype combos), "
    "test_validation_tools (1x1), test_tt_sampling (mesh_device=1 only; (4,8) params skip on T3K), test_sampling (1x1 TTSampling/force-argmax/untilize tests; 1x8 LogProbsCalculator tests; TG/galaxy-only and BH-only routed tests skipped). "
    "Host-only/no device ops: models/common/tests/host/*, test_auto_compose & test_distribute_as (from_torch/to_torch only, also the galaxy auto-compose run), test_lazy_weight, test_tensor_utils, test_decode_update_contract, test_tt_sampling_logprob_dispatch (mocked), "
    "test_mesh_fixture_policy, test_device_utils, other mocked/host tests; models/common/multimedia_store/tests (no ttnn); Qwen3-32B galaxy ttt_compat test_attention_utils/test_distributed_norm_utils/test_model_config_utils (monkeypatched/host-only). "
    "moe ignored by --ignore. D assumes WH compute grid 8x8 (sub_core_grids=[[0,0,7,7]], sampling cores [[0,0,7,3]]); ttnn.topk indices UINT16 inferred; full reductions -> rank-0 shape inferred. "
)
out = {
    "cluster": "ttt_compat_common",
    "records": list(recs.values()),
    "skipped": skipped,
    "notes": cov + " ".join(notes),
}
dst = "/localdev/bbradel/tt-metal/models/experimental/ops/quasar/tests/tier1_ops/_inventory/extract/ttt_compat_common.json"
json.dump(out, open(dst, "w"), indent=1)
c = collections.Counter(r["confidence"] for r in out["records"])
ops = sorted(set(r["op"] for r in out["records"]))
print(len(out["records"]), dict(c), len(ops))
print(ops)
