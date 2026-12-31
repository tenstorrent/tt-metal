# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json

DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}
L1 = {"layout": "INTERLEAVED", "buffer": "L1", "shard": None}


def t(shape, dtype="BFLOAT16", layout="TILE", mem=DRAM):
    return {"k": "t", "shape": shape, "dtype": dtype, "layout": layout, "mem": mem}


def m(mem):
    return dict(mem, k="mem")


def lit(v):
    return {"k": "lit", "v": v}


records, skipped = [], []

# ---------------- Kimi-K2.7 fused RMSNorm (bh_galaxy 8x4, -k linear-1d) ----------------
RN = "models/demos/deepseek_v3_d_p/tt/tt_distributed_rms_norm.py"
TF = "models/demos/deepseek_v3_d_p/tests/pcc/test_rmsnorm_fused.py"
MESH84 = {"shape": [8, 4], "skus": ["bh_galaxy"]}
cases = [
    ("kimi", 5120, 7168, DRAM, "kimi-dram"),
    ("glm-width-short-sequence-l1", 1024, 6144, L1, "l1"),
    ("glm-chunk-attn-norm-l1", 5120, 6144, L1, "l1"),
    ("glm-chunk-ffn-norm", 5120, 6144, DRAM, "dram"),
]
for cid, S, E, outmem, _ in cases:
    tid = f"{TF}::test_kimi_fused_rmsnorm[{cid}-linear-1d]"
    s, w = S // 8, E // 4
    base = dict(reached_from=[tid], models=["kimi-k2.7-rmsnorm"], phase="prefill", mesh=MESH84)
    x = t([1, 1, s, w])
    # setup: fused weight reshape + to_layout
    records.append(
        dict(
            base,
            op="ttnn.reshape",
            source=f"{RN}:246",
            phase="setup",
            multi_device=False,
            args=[t([1, 1, E // 32 // 4, 32], layout="ROW_MAJOR"), lit([1, 1, 1, w])],
            kwargs={},
            outs=[t([1, 1, 1, w], layout="ROW_MAJOR")],
            count_hint="x2 per param (two norms) + x2 unfused-init? no: fused norms only",
            confidence="resolved",
            notes="gamma [E] -> [1,1,E/32,32] RM bf16 DRAM, ShardTensor2dMesh dims (None,2) over cluster_axis=1 (4) -> per-device [1,1,E/128,32]; reshaped to a tiled affine row for the fused op",
        )
    )
    records.append(
        dict(
            base,
            op="ttnn.to_layout",
            source=f"{RN}:246",
            phase="setup",
            multi_device=False,
            args=[t([1, 1, 1, w], layout="ROW_MAJOR"), {"k": "layout", "v": "TILE"}],
            kwargs={},
            outs=[t([1, 1, 1, w])],
            count_hint="x2 per param (two fused norms)",
            confidence="resolved",
            notes="fused affine weight tilize",
        )
    )
    # fused op
    records.append(
        dict(
            base,
            op="ttnn.experimental.dit_fused_distributed_rmsnorm",
            source=f"{RN}:316",
            multi_device=True,
            ccl={"cluster_axis": 1, "topology": "Linear", "num_links": 2, "ring_size": 4},
            args=[x, lit(1), lit("mesh_device"), lit("[global_semaphore]")],
            kwargs={
                "topology": lit("Linear"),
                "epsilon": lit(1e-5),
                "weight": t([1, 1, 1, w]),
                "persistent_output_buffer": {
                    "k": "expr",
                    "v": "stats buffer from ttnn.experimental.dit_fused_distributed_rmsnorm_create_stats_buffer (None when !use_mux)",
                },
                "num_preferred_links": lit(2),
                "dtype": {"k": "dtype", "v": "BFLOAT16"},
                "memory_config": m(outmem),
            },
            outs=[t([1, 1, s, w], mem=outmem)],
            count_hint="16 eager + 2 re-enabled + traces (1 and 3 captured calls) x (4 iterations eager + replays)",
            confidence="inferred",
            notes="FABRIC_1D, Topology.Linear, cluster_axis=1 (TP ring of 4), num_links=2. Input x [1,1,S,E] bf16 TILE DRAM sharded dims (2,3) over (8,4). Stats persistent buffer spec computed in C++ (compute_sizing/make_stats_tensor_spec) -> not resolved.",
        )
    )
    # unfused path (set_fused_enabled(False) on fused norms + independently constructed use_fused=False norms)
    records.append(
        dict(
            base,
            op="ttnn.rms_norm_pre_all_gather",
            source=f"{RN}:347",
            multi_device=False,
            args=[x],
            kwargs={"dtype": {"k": "dtype", "v": "BFLOAT16"}, "program_config": lit(None)},
            outs=[t([1, 1, s, 32])],
            count_hint="x4 per param (2 opt-out calls + 2 unfused norms)",
            confidence="resolved",
            notes="unfused fallback; stats = one tile width per device (sum x^2)",
        )
    )
    records.append(
        dict(
            base,
            op="ttnn.experimental.high_bw_all_gather",
            source=f"{RN}:371",
            multi_device=True,
            ccl={"cluster_axis": 1, "num_links": 2, "dim": 3, "ring_size": 4},
            args=[t([1, 1, s, 32])],
            kwargs={"dim": lit(3), "output_tensor": t([1, 1, s, 128]), "cluster_axis": lit(1), "num_links": lit(2)},
            outs=[t([1, 1, s, 128])],
            count_hint="x4 per param",
            confidence="resolved",
            notes="input tensor topology is 2D (ShardTensor2dMesh dims (2,3)) so _supports_high_bw_all_gather is True -> high_bw path (not ttnn.all_gather). output_tensor preallocated via ttnn.empty (DRAM) once per norm instance; no topology kwarg passed.",
        )
    )
    records.append(
        dict(
            base,
            op="ttnn.rms_norm_post_all_gather",
            source=f"{RN}:396",
            multi_device=False,
            args=[x, t([1, 1, s, 128])],
            kwargs={
                "epsilon": lit(1e-5),
                "weight": t([1, 1, E // 128, 32], layout="ROW_MAJOR"),
                "dtype": {"k": "dtype", "v": "BFLOAT16"},
                "memory_config": m(outmem),
                "program_config": lit(None),
                "use_2d_core_grid": lit(None),
            },
            outs=[t([1, 1, s, w], mem=outmem)],
            count_hint="x4 per param",
            confidence="resolved",
            notes="weight is the RM [1,1,E/128,32] per-device gamma; post_use_2d_core_grid False -> None",
        )
    )
    records.append(
        dict(
            base,
            op="ttnn.clone",
            source=f"{TF}:150",
            multi_device=False,
            args=[x],
            kwargs={},
            outs=[x],
            count_hint="x1 per param",
            confidence="resolved",
            notes="trace input buffer",
        )
    )
    records.append(
        dict(
            base,
            op="ttnn.copy",
            source=f"{TF}:158; {TF}:163",
            multi_device=False,
            args=[x, x],
            kwargs={},
            outs=[],
            count_hint="x16 per captured_calls value (4 iterations x (1+3))",
            confidence="resolved",
            notes="copy next input into the traced input buffer",
        )
    )
skipped.append(
    {
        "op": "ttnn.experimental.dit_fused_distributed_rmsnorm (bad_x width E-128)",
        "source": f"{TF}:190",
        "reason": "expected-error call: per-device width (E-128)/4 raises 'Weight last dim' in validation; no kernel runs",
    }
)
skipped.append(
    {
        "op": "ttnn.experimental.dit_fused_distributed_rmsnorm_create_stats_buffer / ttnn.empty / ttnn.create_global_semaphore",
        "source": "models/demos/deepseek_v3_d_p/tt/tt_ccl.py:247-248; " + f"{RN}:364",
        "reason": "buffer/semaphore allocation only (no compute)",
    }
)

# ---------------- Kimi-K3.1 media splice (bh_p150 1x1) ----------------
PE = "models/demos/deepseek_v3_d_p/tt/tt_parallel_embedding.py"
SP = "models/demos/common/prefill/media/splice.py"
MS = "models/demos/deepseek_v3_d_p/tt/kimi_k3/media_splice.py"
TS = "models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice.py"
TT = "models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice_traced.py"
MESH11 = {"shape": [1, 1], "skus": ["bh_p150"]}
EAGER = f"{TS}::test_kimi_embed_splice_matches_torch"
TRACED = f"{TT}::test_traced_splice_1x1_matches_torch"


def emb_records(rf, S, vocab, hidden, phase_note):
    base = dict(reached_from=[rf], models=["kimi-k3.1"], phase="prefill", mesh=MESH11, multi_device=False)
    ids = t([1, 1, S], "UINT32", "ROW_MAJOR")
    out = []
    out.append(
        dict(
            base,
            op="ttnn.minimum",
            source=f"{PE}:243",
            args=[ids, lit(vocab - 1)],
            kwargs={},
            outs=[ids],
            confidence="inferred",
            notes=f"clamp token ids to vocab-1 ({phase_note})",
        )
    )
    out.append(
        dict(
            base,
            op="ttnn.embedding",
            source=f"{PE}:244",
            args=[ids, t([vocab, hidden], layout="ROW_MAJOR")],
            kwargs={"layout": {"k": "layout", "v": "TILE"}, "memory_config": m(DRAM)},
            outs=[t([1, 1, S, hidden])],
            confidence="resolved",
            notes=f"TtParallelEmbedding on 1x1 (tp=1): full [vocab,hidden] bf16 RM DRAM weight ({phase_note})",
        )
    )
    out.append(
        dict(
            base,
            op="ttnn.unsqueeze_to_4D",
            source=(f"{TS}:63" if rf == EAGER else f"{TT}:174"),
            args=[t([1, 1, S, hidden])],
            kwargs={},
            outs=[t([1, 1, S, hidden])],
            confidence="inferred",
            notes="embedding output assumed already 4D; unsqueeze is a no-op view",
        )
    )
    return out


def splice_records(rf, src_emb, src_tl, src_where, S, height, hidden):
    base = dict(reached_from=[rf], models=["kimi-k3.1"], phase="prefill", mesh=MESH11, multi_device=False)
    out = []
    out.append(
        dict(
            base,
            op="ttnn.embedding",
            source=src_emb,
            args=[t([1, 1, S], "UINT32", "ROW_MAJOR"), t([1, height, hidden], layout="ROW_MAJOR")],
            kwargs={"layout": {"k": "layout", "v": "TILE"}, "dtype": {"k": "dtype", "v": "BFLOAT16"}},
            outs=[t([1, 1, S, hidden])],
            confidence="inferred",
            notes="media table gather: lookup uint32 RM DRAM [1,1,s_local], table bf16 RM DRAM [1,height,hidden/tp] (row 0 zeros); output mem default (assumed DRAM interleaved); ttnn.unsqueeze_to_4D only if output is 3D (assumed not)",
        )
    )
    out.append(
        dict(
            base,
            op="ttnn.to_layout",
            source=src_tl,
            args=[t([1, 1, S, 1], "UINT32", "ROW_MAJOR"), {"k": "layout", "v": "TILE"}],
            kwargs={},
            outs=[t([1, 1, S, 1], "UINT32")],
            confidence="resolved",
            notes="is_img mask tilize (where needs TILE condition)",
        )
    )
    out.append(
        dict(
            base,
            op="ttnn.where",
            source=src_where,
            args=[t([1, 1, S, 1], "UINT32"), t([1, 1, S, hidden]), t([1, 1, S, hidden])],
            kwargs={},
            outs=[t([1, 1, S, hidden])],
            confidence="inferred",
            notes="condition [1,1,S,1] uint32 TILE broadcast over width; true=gathered image rows, false=token embedding",
        )
    )
    return out


# eager: case A text-only 64 (no splice), case B 64 tokens 28 image rows (height 32), case C 128 tokens/2 chunks 28 rows (height 32)
records += emb_records(EAGER, 64, 128, 96, "cases text-only and one-chunk, VOCAB=128 HIDDEN=96")
records += emb_records(EAGER, 128, 128, 96, "case spanning two 64-token chunks")
records += splice_records(EAGER, f"{SP}:153", f"{SP}:156", f"{SP}:157", 64, 32, 96)
records += splice_records(EAGER, f"{SP}:153", f"{SP}:156", f"{SP}:157", 128, 32, 96)
# traced 1x1: VOCAB=64 HIDDEN=128, s_total = 4 chunks x 32 = 128, table height traced_table_height(128)=160
records += emb_records(TRACED, 128, 64, 128, "traced: warm pass + 2 captures, replays re-run captured programs")
records += splice_records(TRACED, f"{MS}:250", f"{MS}:249", f"{MS}:253", 128, 160, 128)


# merge identical encodings
def key(r):
    return json.dumps([r["op"], r["args"], r["kwargs"], r["mesh"]], sort_keys=True)


merged = {}
for r in records:
    k = key(r)
    if k in merged:
        e = merged[k]
        for f in ("source",):
            parts = e[f].split("; ")
            for p in r[f].split("; "):
                if p not in parts:
                    parts.append(p)
            e[f] = "; ".join(parts)
        for x in r["reached_from"]:
            if x not in e["reached_from"]:
                e["reached_from"].append(x)
        if r["notes"] not in e["notes"]:
            e["notes"] += " | " + r["notes"]
    else:
        merged[k] = r
recs = list(merged.values())
for r in recs:
    if r.get("count_hint", "").startswith("x2 per param (two norms) + "):
        r["count_hint"] = "x2 per param (two fused norms)"

notes = (
    "[kimi] Kimi-K2.7 fused RMSNorm (bh_galaxy, -k linear-1d): covered test_kimi_fused_rmsnorm[{kimi,glm-width-short-sequence-l1,glm-chunk-attn-norm-l1,glm-chunk-ffn-norm}-linear-1d] on mesh (8,4), "
    "FABRIC_1D/Topology.Linear, cluster_axis=1, num_links=2; per-device x = [1,1,S/8,E/4]. torus-xy params deselected by -k; test_fused_rmsnorm_ring_ring_4x4_perf deselected by -k (and needs 4x4 + high power). "
    "Kimi-K3.1 media splice (bh_p150 1x1): test_media_splice_host.py is HOST-ONLY (docstring 'No device'; build_runtime(mesh_device=None), mocks) -> no ops. "
    "test_media_splice.py::test_kimi_embed_splice_matches_torch and test_media_splice_traced.py::test_traced_splice_1x1_matches_torch open a 1x1 BH mesh (fabric off): "
    "ops = TtParallelEmbedding (minimum clamp + embedding) and the media splice (embedding gather from a RM table, to_layout of the is_img mask, where). "
    "Table heights from plan_media_splice/table_height (28 image rows -> 32) and traced_table_height(128)=160."
)
out = {"cluster": "deepseek", "records": recs, "skipped": skipped, "notes": notes}
json.dump(out, open("/tmp/claude-1211405880/s/892938608155/scratchpad/ds_kimi.json", "w"), indent=1)
print(len(recs))
