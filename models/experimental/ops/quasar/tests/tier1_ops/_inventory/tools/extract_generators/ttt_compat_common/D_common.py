# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Static op records for models/common/tests (tt-transformers-common entry, wh_llmbox)."""
import json

DRAM = {"layout": "INTERLEAVED", "buffer": "DRAM", "shard": None}


def T(shape, dtype="BFLOAT16", layout="TILE", mem=DRAM):
    return {"k": "t", "shape": list(shape), "dtype": dtype, "layout": layout, "mem": dict(mem)}


def M(mem=DRAM):
    d = dict(mem)
    d["k"] = "mem"
    return d


def L(v):
    return {"k": "lit", "v": v}


def DT(v):
    return {"k": "dtype", "v": v}


def LY(v):
    return {"k": "layout", "v": v}


GRID88 = [[0, 0, 7, 7]]  # WH compute_with_storage_grid_size 8x8 (T3K, eth dispatch)
SAMP_GRID = [[0, 0, 7, 3]]  # num_cores_to_corerangeset_in_subcoregrids((0,0), 32, 8x8, row_wise)

records = {}
MODEL = "tt-transformers-common"


def rec(
    op,
    src,
    reached,
    args,
    kwargs=None,
    outs=None,
    mesh=(1, 1),
    phase="unit",
    conf="resolved",
    notes="",
    count_hint=None,
    multi_device=False,
    ccl=None,
):
    kwargs = kwargs or {}
    key = json.dumps([op, args, kwargs, list(mesh)], sort_keys=True)
    if key in records:
        r = records[key]
        for s in src.split("; "):
            if s not in r["source"].split("; "):
                r["source"] += "; " + s
        for x in reached:
            if x not in r["reached_from"]:
                r["reached_from"].append(x)
        if notes and notes not in r["notes"]:
            r["notes"] = (r["notes"] + " | " + notes) if r["notes"] else notes
        return r
    r = {
        "op": op,
        "source": src,
        "reached_from": list(reached),
        "models": [MODEL],
        "phase": phase,
        "mesh": {"shape": list(mesh), "skus": ["wh_llmbox"]},
        "multi_device": multi_device,
    }
    if ccl:
        r["ccl"] = ccl
    r.update({"args": args, "kwargs": kwargs, "outs": outs or [], "confidence": conf, "notes": notes})
    if count_hint:
        r["count_hint"] = count_hint
    records[key] = r
    return r


# ---------------------------------------------------------------- metrics (models/common/metrics.py)
MET = "models/common/metrics.py"
TM = "models/common/tests/test_metrics.py"


def layout_invariant(x, op, src, reached, extra_kwargs=None, out_dtype=None, notes=""):
    """_ttnn_op_layout_invariant: TILE -> op(x); ROW_MAJOR -> to_layout(TILE), op, to_layout(RM)."""
    extra_kwargs = extra_kwargs or {}
    od = out_dtype or x["dtype"]
    if x["layout"] == "TILE":
        rec(op, src, reached, [x], extra_kwargs, [T(x["shape"], od, "TILE")], notes=notes)
        return T(x["shape"], od, "TILE")
    xt = T(x["shape"], x["dtype"], "TILE")
    rec(
        "ttnn.to_layout",
        MET + ":434",
        reached,
        [x, LY("TILE")],
        {},
        [xt],
        notes="metrics layout-invariant wrapper (RM input)",
    )
    rec(op, src, reached, [xt], extra_kwargs, [T(x["shape"], od, "TILE")], notes=notes)
    rec(
        "ttnn.to_layout",
        MET + ":434",
        reached,
        [T(x["shape"], od, "TILE"), LY("ROW_MAJOR")],
        {},
        [T(x["shape"], od, "ROW_MAJOR")],
        notes="metrics layout-invariant wrapper (RM input)",
    )
    return T(x["shape"], od, "ROW_MAJOR")


def scalar_reduce(x, which, reached):
    """_ttnn_{max,mean,min}_scalar_all_dtype: typecast->bf16 (layout invariant) then full reduction."""
    xb = layout_invariant(x, "ttnn.typecast", MET + ":438", reached, {"dtype": DT("BFLOAT16")}, out_dtype="BFLOAT16")
    line = {"max": 449, "mean": 471, "min": 487}[which]
    rec(
        "ttnn." + which,
        f"{MET}:{line}",
        reached,
        [xb],
        {},
        [T([], "BFLOAT16", xb["layout"])],
        conf="inferred",
        notes="full reduction (dim=None) -> scalar tensor (rank-0, shape inferred), then .item()",
    )


def sub(a, b, reached, src=MET + ":54"):
    out = T(a["shape"], a["dtype"], a["layout"])
    rec("ttnn.subtract", src, reached, [a, b], {}, [out])
    return out


def max_abs(a, b, reached):
    d = sub(a, b, reached, MET + ":54")
    ad = layout_invariant(d, "ttnn.abs", MET + ":55", reached)
    scalar_reduce(ad, "max", reached)


def mean_abs(a, b, reached):
    d = sub(a, b, reached, MET + ":91")
    ad = layout_invariant(d, "ttnn.abs", MET + ":92", reached)
    scalar_reduce(ad, "mean", reached)


def pcc_device(a, b, reached, full=True):
    for x in (a, b):
        ax = layout_invariant(x, "ttnn.abs", MET + ":260", reached)
        scalar_reduce(ax, "max", reached)
    if not full:
        return
    for x in (a, b):
        scalar_reduce(x, "min", reached)
        scalar_reduce(x, "max", reached)
    for x in (a, b):
        scalar_reduce(x, "mean", reached)
    for x in (a, b):
        rec(
            "ttnn.subtract",
            MET + ":301",
            reached,
            [x, L("<python float mean>")],
            {},
            [T(x["shape"], x["dtype"], x["layout"])],
            notes="x - scalar mean (python float)",
        )
    c = T(a["shape"], a["dtype"], a["layout"])
    f = T(a["shape"], "FLOAT32", a["layout"])
    rec(
        "ttnn.multiply",
        MET + ":306",
        reached,
        [c, c],
        {"dtype": DT("FLOAT32")},
        [f],
        notes="centered products (numerator, impl^2, ref^2)",
    )
    rec(
        "ttnn.sum",
        MET + ":306",
        reached,
        [f],
        {},
        [T([], "FLOAT32", a["layout"])],
        conf="inferred",
        notes="full reduction -> rank-0 scalar (shape inferred)",
    )
    s = T([], "FLOAT32", a["layout"])
    rec("ttnn.multiply", MET + ":309", reached, [s, s], {"dtype": DT("FLOAT32")}, [s], conf="inferred")
    rec("ttnn.sqrt", MET + ":309", reached, [s], {}, [s], conf="inferred")


def allclose(a, b, reached):
    d = sub(a, b, reached, MET + ":186")
    diff = layout_invariant(d, "ttnn.abs", MET + ":186", reached)
    scalar_reduce(diff, "max", reached)
    ab = layout_invariant(b, "ttnn.abs", MET + ":189", reached)
    rec("ttnn.divide", MET + ":189", reached, [diff, ab], {}, [T(a["shape"], a["dtype"], a["layout"])])
    scalar_reduce(T(a["shape"], a["dtype"], a["layout"]), "max", reached)
    masks = {}
    for nm, op, line in (("nan", "ttnn.isnan", 193), ("inf", "ttnn.isinf", 197), ("sign", "ttnn.sign", 199)):
        for x in (a, b):
            masks[nm] = layout_invariant(x, op, f"{MET}:{line}", reached)
    m = masks["nan"]
    for op, line in (("ttnn.logical_and", 195), ("ttnn.eq", 201), ("ttnn.logical_or", 205)):
        rec(op, f"{MET}:{line}", reached, [m, m], {}, [m])
    layout_invariant(m, "ttnn.logical_not", MET + ":207", reached)
    rec(
        "ttnn.multiply",
        MET + ":210",
        reached,
        [ab, L(1e-05 if True else None)],
        {"dtype": DT("BFLOAT16")},
        [T(a["shape"], "BFLOAT16", a["layout"])],
        conf="inferred",
        notes="ref.abs() * rtol (rtol in {1e-5 default, 1e-6, 0.2})",
    )
    rec(
        "ttnn.add",
        MET + ":210",
        reached,
        [T(a["shape"], "BFLOAT16", a["layout"]), L(1e-08)],
        {},
        [T(a["shape"], "BFLOAT16", a["layout"])],
        conf="inferred",
        notes="+ atol (1e-8 default, 1e-6, 0.6)",
    )
    rec("ttnn.le", MET + ":211", reached, [diff, T(a["shape"], "BFLOAT16", a["layout"])], {}, [m])
    rec("ttnn.logical_and", MET + ":212", reached, [m, m], {}, [m])
    rec("ttnn.logical_or", MET + ":214", reached, [m, m], {}, [m])
    fm = layout_invariant(m, "ttnn.logical_not", MET + ":215", reached)
    layout_invariant(fm, "ttnn.where", MET + ":218", reached, {"true_value": L(1.0), "false_value": L(0.0)})
    scalar_reduce(fm, "max", reached)


COMBOS = [
    ("ROW_MAJOR", "BFLOAT16", "row_major_bf16"),
    ("TILE", "BFLOAT16", "tile_bf16"),
    ("TILE", "BFLOAT8_B", "tile_bf8b"),
    ("TILE", "BFLOAT4_B", "tile_bf4b"),
]
ABS_CASES = [
    ("identical_random", [32, 64]),
    ("known_diff_max_0.5", [2, 3]),
    ("uniform_diff_0.5", [2, 2]),
    ("orthogonal_vectors", [1, 2]),
    ("opposite_vectors", [1, 16]),
    ("large_128x256", [128, 256]),
    ("edge_all_zeros", [16, 16]),
    ("edge_all_ones", [16, 16]),
]
for lay, dt, cid in COMBOS:
    for case, shp in ABS_CASES:
        rf = [f"{TM}::test_abs_metrics_vs_pytorch[{case}-{cid}-1x1]"]
        a = T(shp, dt, lay)
        max_abs(a, a, rf)
        mean_abs(a, a, rf)
    for shp in ([32, 32], [32, 64], [128, 256]):
        pcc_device(T(shp, dt, lay), T(shp, dt, lay), [f"{TM}::test_pcc_ttnn_native[{cid}-1x1]"], full=True)
    # constant/NaN/zero cases: stop before mean (min/max of constant tensors)
    pcc_device(
        T([32, 32], dt, lay),
        T([32, 32], dt, lay),
        [
            f"{TM}::test_pcc_constant_tensors[{cid}-1x1]",
            f"{TM}::test_pcc_all_nan_and_mixed_nan[{cid}-1x1]",
            f"{TM}::test_pcc_zero_vs_nonzero[{cid}-1x1]",
        ],
        full=False,
    )
    for shp in ([2, 4], [2, 2], [2], [3]):
        allclose(T(shp, dt, lay), T(shp, dt, lay), [f"{TM}::test_comp_allclose_ttnn_native[{cid}-1x1]"])

# ---------------------------------------------------------------- validation_tools tests
TV = "models/common/tests/test_validation_tools.py"
rv = [f"{TV}::test_validation_rmsnorm_host_and_device[1x1]"]
x = T([1, 1, 8, 64])
col = T([1, 1, 8, 1])
w = T([1, 1, 64])
rec("ttnn.multiply", f"{TV}:76; {TV}:101; {TV}:113", rv, [x, x], {}, [x], notes="toy RMSNorm x*x (3 calls)")
rec("ttnn.mean", f"{TV}:77; {TV}:102; {TV}:114", rv, [x], {"dim": L(-1), "keepdim": L(True)}, [col])
rec("ttnn.add", f"{TV}:78; {TV}:103; {TV}:115", rv, [col, L(1e-06)], {}, [col])
rec("ttnn.sqrt", f"{TV}:78; {TV}:103; {TV}:115", rv, [col], {}, [col])
rec("ttnn.reciprocal", f"{TV}:79; {TV}:104; {TV}:116", rv, [col], {}, [col])
rec("ttnn.multiply", f"{TV}:79; {TV}:104; {TV}:116", rv, [x, col], {}, [x])
rec("ttnn.multiply", f"{TV}:80; {TV}:105; {TV}:117", rv, [x, w], {}, [x])
# compare_to_ttnn default tolerances {max_abs_error, pcc}: both ttnn -> device metrics
max_abs(x, x, rv)
pcc_device(x, x, rv, full=True)
mm = lambda a, b, o: (a, b, o)
for sa, sb, so, tests in [
    ([1, 1, 16, 12], [1, 1, 12, 24], [1, 1, 16, 24], ["test_validation_matmul"]),
    (
        [1, 1, 8, 6],
        [1, 1, 6, 10],
        [1, 1, 8, 10],
        [
            "test_validation_matmul_metric_spec",
            "test_validation_non_decorator_class_vs_class_torch",
            "test_validation_non_decorator_class_vs_class_ttnn",
            "test_return_reference_output_torch",
            "test_validation_non_decorator_host",
        ],
    ),
    (
        [1, 1, 8, 8],
        [1, 1, 8, 8],
        [1, 1, 8, 8],
        ["test_validation_enable_disable", "test_validation_raises_on_reference_exception"],
    ),
]:
    rec(
        "ttnn.matmul",
        f"{TV}:136; {TV}:149; {TV}:262; {TV}:295; {TV}:357; {TV}:411",
        [f"{TV}::{t}[1x1]" for t in tests],
        [T(sa), T(sb)],
        {},
        [T(so)],
        notes="validation-tools demo matmul (output metrics computed on host)",
    )
ra = [f"{TV}::test_validation_attention[1x1]"]
rec("ttnn.transpose", f"{TV}:192", ra, [T([1, 1, 8, 16]), L(-2), L(-1)], {}, [T([1, 1, 16, 8])])
rec("ttnn.matmul", f"{TV}:192", ra, [T([1, 1, 8, 16]), T([1, 1, 16, 8])], {}, [T([1, 1, 8, 8])])
rec("ttnn.multiply", f"{TV}:193", ra, [T([1, 1, 8, 8]), L(0.25)], {}, [T([1, 1, 8, 8])])
rec("ttnn.softmax", f"{TV}:194", ra, [T([1, 1, 8, 8])], {"dim": L(-1)}, [T([1, 1, 8, 8])])
rec("ttnn.matmul", f"{TV}:195", ra, [T([1, 1, 8, 8]), T([1, 1, 8, 16])], {}, [T([1, 1, 8, 16])])

# ---------------------------------------------------------------- sampling (models/common/sampling)
TS = "models/common/sampling/tt_sampling.py"
TP = "models/common/sampling/tt_penalties.py"
TL = "models/common/sampling/tt_log_probs.py"
TTS = "models/common/tests/test_tt_sampling.py"
TSA = "models/common/tests/test_sampling.py"


def sc(G):
    return L(G)


def topk_path(V, nsplit, G, reached, has_mask, notes_extra="", logits_dtype="BFLOAT16"):
    """TTSampling.forward top-k path on 1x1 (multi_step_reduction). Returns (values, global_idx) specs."""
    x = T([1, 1, 32, V], logits_dtype)
    if has_mask:
        rec(
            "ttnn.add",
            TS + ":736",
            reached,
            [x, T([1, 1, 32, V])],
            {"memory_config": M(), "sub_core_grids": sc(G)},
            [x],
            notes="_mask_invalid_vocab_logits: full-width additive invalid-vocab mask (sub_core_grids set -> no tail-mask path); vocab 32000 padded to 32768",
        )
    cw = V // nsplit
    rec(
        "ttnn.split",
        TS + ":1287",
        reached,
        [x, L(cw)],
        {"dim": L(3)},
        [T([1, 1, 32, cw])] * nsplit,
        notes=f"single-device multi-step top-k: {nsplit} chunks of {cw}" + notes_extra,
    )
    idx_dt = "UINT16" if cw <= 65536 else "UINT32"
    rec(
        "ttnn.topk",
        TS + ":1309",
        reached,
        [T([1, 1, 32, cw])],
        {"k": L(32), "dim": L(-1), "sub_core_grids": sc(G), "stable": L(False)},
        [T([1, 1, 32, 32]), T([1, 1, 32, 32], idx_dt)],
        count_hint=f"x{nsplit} per sample",
        notes="route_full_row False on WH (topk_would_route_to_large_indices is BH-only); indices dtype UINT16 inferred (width<=64K)",
    )
    W = 32 * nsplit
    rec(
        "ttnn.concat",
        TS + ":1324",
        reached,
        [{"k": "tlist", "v": [T([1, 1, 32, 32])] * nsplit}],
        {"dim": L(3)},
        [T([1, 1, 32, W])],
    )
    rec(
        "ttnn.concat",
        TS + ":1325",
        reached,
        [{"k": "tlist", "v": [T([1, 1, 32, 32], idx_dt)] * nsplit}],
        {"dim": L(3)},
        [T([1, 1, 32, W], idx_dt)],
    )
    rec(
        "ttnn.typecast",
        TS + ":1421",
        reached,
        [T([1, 1, 32, W], idx_dt)],
        {"dtype": DT("INT32"), "sub_core_grids": sc(G)},
        [T([1, 1, 32, W], "INT32")],
    )
    rec(
        "ttnn.add",
        TS + ":1434",
        reached,
        [T([1, 1, 32, W], "INT32"), T([1, 1, 32, W], "INT32")],
        {"dtype": DT("UINT32"), "memory_config": M()},
        [T([1, 1, 32, W], "UINT32")],
        notes="+ per-chunk index offsets (tt_indices_device_offsets)",
    )
    rec(
        "ttnn.to_memory_config",
        TS + ":1443",
        reached,
        [T([1, 1, 32, W], "UINT32"), M()],
        {},
        [T([1, 1, 32, W], "UINT32")],
    )
    rec(
        "ttnn.untilize",
        TS + ":1446",
        reached,
        [T([1, 1, 32, W], "UINT32")],
        {"use_multicore": L(True), "sub_core_grids": sc(G)},
        [T([1, 1, 32, W], "UINT32", "ROW_MAJOR")],
    )
    tiebreak(W, G, reached)
    SG = SAMP_GRID if G is not None else None
    rec(
        "ttnn.manual_seed",
        TS + ":1465",
        reached,
        [],
        {"seeds": T([32], "UINT32", "ROW_MAJOR"), "user_ids": T([32], "UINT32", "ROW_MAJOR"), "sub_core_grids": sc(SG)},
        [],
    )
    rec(
        "ttnn.sampling",
        TS + ":1470",
        reached,
        [T([1, 1, 32, W]), T([1, 1, 32, W], "UINT32", "ROW_MAJOR")],
        {
            "k": T([32], "UINT32", "ROW_MAJOR"),
            "p": T([32], "BFLOAT16", "ROW_MAJOR"),
            "temp": T([32], "BFLOAT16", "ROW_MAJOR"),
            "sub_core_grids": sc(SG),
            "output_tensor": L(None),
        },
        [T([1, 1, 1, 32], "UINT32", "ROW_MAJOR")],
        conf="inferred",
        notes="output shape [1,1,1,32] uint32 RM inferred",
    )
    return T([1, 1, 32, W]), T([1, 1, 32, W], "UINT32")


def tiebreak(W, G, reached):
    v = T([1, 1, 32, W])
    c = T([1, 1, 32, 1])
    i32 = T([1, 1, 32, W], "INT32")
    k = {"sub_core_grids": sc(G)}
    rec(
        "ttnn.max",
        TS + ":999",
        reached,
        [v],
        {"dim": L(3), "keepdim": L(True), **k},
        [c],
        notes="_adjust_values_for_tiebreak",
    )
    rec("ttnn.eq", TS + ":1000", reached, [v, c], k, [v])
    rec("ttnn.lt", TS + ":1001", reached, [v, c], k, [v])
    rec("ttnn.abs", TS + ":1004", reached, [c], k, [c])
    rec("ttnn.multiply", TS + ":1006", reached, [c, L(2**-6)], k, [c])
    rec("ttnn.add", TS + ":1008", reached, [c, L(1e-30)], k, [c])
    rec("ttnn.typecast", TS + ":1024", reached, [T([1, 1, 32, W], "UINT32"), DT("INT32")], k, [i32])
    rec("ttnn.multiply", TS + ":1025", reached, [v, L(2**24)], k, [v])
    rec("ttnn.typecast", TS + ":1027", reached, [v, DT("INT32")], k, [i32])
    rec("ttnn.add", TS + ":1029", reached, [i32, i32], k, [i32])
    rec("ttnn.min", TS + ":1031", reached, [i32], {"dim": L(3), "keepdim": L(True), **k}, [T([1, 1, 32, 1], "INT32")])
    rec("ttnn.eq", TS + ":1034", reached, [i32, T([1, 1, 32, 1], "INT32")], k, [i32])
    rec("ttnn.typecast", TS + ":1037", reached, [i32, DT("BFLOAT16")], k, [v])
    rec("ttnn.multiply", TS + ":1039", reached, [v, v], k, [v])
    rec(
        "ttnn.multiply",
        TS + ":1044; " + TS + ":1046",
        reached,
        [v, c],
        k,
        [v],
        notes="x _greedy_col [1,1,32,1] and x delta [1,1,32,1]",
    )
    rec("ttnn.add", TS + ":1050", reached, [v, v], k, [v])


def logprobs_single(V, G, reached, indices, scale=True, mesh=(1, 1), D=1, ccl=None, src_tag=""):
    """LogProbsCalculator.calculate_log_probs (old single-token path)."""
    k = {"sub_core_grids": sc(G)} if G is not None else {}
    x = T([1, 1, 32, V])
    c = T([1, 1, 32, 1])
    row = T([1, 1, 1, 32])
    if scale:
        rec(
            "ttnn.multiply",
            TL + ":571",
            reached,
            [x, T([1, 1, 32, 1])],
            k,
            [x],
            mesh=mesh,
            notes="x _scale_logprobs (1/T per row)",
        )
    rec("ttnn.max", TL + ":374", reached, [x], {"dim": L(-1), "keepdim": L(True), **k}, [c], mesh=mesh)
    rec("ttnn.sum", TL + ":405", reached, [x], {"dim": L(-1), "keepdim": L(True), **k}, [c], mesh=mesh)
    rec("ttnn.subtract", TL + ":401", reached, [x, c], k, [x], mesh=mesh)
    rec("ttnn.exp", TL + ":402", reached, [x], k, [x], mesh=mesh)
    if D == 1:
        g = c
    else:
        g = T([1, D, 32, 1])
        rec(
            "ttnn.all_gather",
            TL + ":298",
            reached,
            [c],
            {"dim": L(1), "memory_config": M(), "cluster_axis": L(1)},
            [g],
            mesh=mesh,
            multi_device=True,
            ccl=ccl,
            notes="LogProbsCalculator._perform_all_gather (tt_ccl=None -> ttnn.all_gather) of local max / sum(exp)",
        )
    gr = T(g["shape"], "BFLOAT16", "ROW_MAJOR")
    rec("ttnn.to_layout", TL + ":386; " + TL + ":417", reached, [g, LY("ROW_MAJOR")], k, [gr], mesh=mesh)
    rec(
        "ttnn.reshape",
        TL + ":391; " + TL + ":421",
        reached,
        [gr, L([1, 1, D, 32])],
        k,
        [T([1, 1, D, 32], "BFLOAT16", "ROW_MAJOR")],
        mesh=mesh,
    )
    rec(
        "ttnn.to_layout",
        TL + ":392; " + TL + ":422",
        reached,
        [T([1, 1, D, 32], "BFLOAT16", "ROW_MAJOR"), LY("TILE")],
        k,
        [T([1, 1, D, 32])],
        mesh=mesh,
    )
    rec("ttnn.max", TL + ":394", reached, [T([1, 1, D, 32])], {"dim": L(2), "keepdim": L(True), **k}, [row], mesh=mesh)
    rec("ttnn.sum", TL + ":424", reached, [T([1, 1, D, 32])], {"dim": L(2), "keepdim": L(True), **k}, [row], mesh=mesh)
    rec(
        "ttnn.to_layout",
        TL + ":396",
        reached,
        [row, LY("ROW_MAJOR")],
        k,
        [T([1, 1, 1, 32], "BFLOAT16", "ROW_MAJOR")],
        mesh=mesh,
    )
    rec(
        "ttnn.reshape",
        TL + ":397",
        reached,
        [T([1, 1, 1, 32], "BFLOAT16", "ROW_MAJOR"), L([1, 1, 32, 1])],
        k,
        [T([1, 1, 32, 1], "BFLOAT16", "ROW_MAJOR")],
        mesh=mesh,
    )
    rec(
        "ttnn.to_layout",
        TL + ":398",
        reached,
        [T([1, 1, 32, 1], "BFLOAT16", "ROW_MAJOR"), LY("TILE")],
        k,
        [c],
        mesh=mesh,
    )
    # _prepare_relevant_logits
    it = T([1, 1, 1, 32], indices["dtype"], "TILE")
    rec("ttnn.to_layout", TL + ":445", reached, [indices, LY("TILE")], k, [it], mesh=mesh)
    rec("ttnn.typecast", TL + ":448", reached, [it, DT("FLOAT32")], k, [T([1, 1, 1, 32], "FLOAT32")], mesh=mesh)
    rec(
        "ttnn.remainder",
        TL + ":451",
        reached,
        [T([1, 1, 1, 32], "FLOAT32"), L(V)],
        {"memory_config": M(), **k},
        [T([1, 1, 1, 32], "FLOAT32")],
        mesh=mesh,
    )
    rec(
        "ttnn.typecast",
        TL + ":459",
        reached,
        [T([1, 1, 1, 32], "FLOAT32"), DT("UINT32")],
        k,
        [T([1, 1, 1, 32], "UINT32")],
        mesh=mesh,
    )
    rec(
        "ttnn.to_layout",
        TL + ":461",
        reached,
        [T([1, 1, 1, 32], "UINT32"), LY("ROW_MAJOR")],
        k,
        [T([1, 1, 1, 32], "UINT32", "ROW_MAJOR")],
        mesh=mesh,
    )
    rec(
        "ttnn.reshape",
        TL + ":463",
        reached,
        [T([1, 1, 1, 32], "UINT32", "ROW_MAJOR"), L([1, 1, 32, 1])],
        k,
        [T([1, 1, 32, 1], "UINT32", "ROW_MAJOR")],
        mesh=mesh,
    )
    rec(
        "ttnn.to_layout",
        TL + ":464",
        reached,
        [T([1, 1, 32, 1], "UINT32", "ROW_MAJOR"), LY("TILE")],
        k,
        [T([1, 1, 32, 1], "UINT32")],
        mesh=mesh,
    )
    rec(
        "ttnn.gather",
        TL + ":467",
        reached,
        [x],
        {"dim": L(3), "index": T([1, 1, 32, 1], "UINT32"), **k},
        [c],
        mesh=mesh,
    )
    rec(
        "ttnn.to_layout",
        TL + ":470",
        reached,
        [c, LY("ROW_MAJOR")],
        k,
        [T([1, 1, 32, 1], "BFLOAT16", "ROW_MAJOR")],
        mesh=mesh,
    )
    rec(
        "ttnn.reshape",
        TL + ":472",
        reached,
        [T([1, 1, 32, 1], "BFLOAT16", "ROW_MAJOR"), L([1, 1, 1, 32])],
        k,
        [T([1, 1, 1, 32], "BFLOAT16", "ROW_MAJOR")],
        mesh=mesh,
    )
    rec(
        "ttnn.to_layout",
        TL + ":473",
        reached,
        [T([1, 1, 1, 32], "BFLOAT16", "ROW_MAJOR"), LY("TILE")],
        k,
        [row],
        mesh=mesh,
    )
    if D > 1:
        f = T([1, 1, 1, 32], "FLOAT32")
        rec(
            "ttnn.divide",
            TL + ":483",
            reached,
            [f, L(V)],
            {"rounding_mode": L("floor"), "memory_config": M()},
            [f],
            mesh=mesh,
        )
        rec(
            "ttnn.eq_",
            TL + ":492",
            reached,
            [f, T([1, 32], "BFLOAT16", "ROW_MAJOR")],
            {},
            [f],
            mesh=mesh,
            conf="inferred",
            notes="mask [D,B] sharded dims (None,0) -> per-device [1,32] bf16 RM",
        )
        rec("ttnn.multiply", TL + ":495", reached, [row, f], {}, [row], mesh=mesh)
        rec(
            "ttnn.all_gather",
            TL + ":298",
            reached,
            [row],
            {"dim": L(1), "memory_config": M(), "cluster_axis": L(1)},
            [T([1, D, 1, 32])],
            mesh=mesh,
            multi_device=True,
            ccl=ccl,
        )
        rec(
            "ttnn.to_layout",
            TL + ":505",
            reached,
            [T([1, D, 1, 32]), LY("ROW_MAJOR")],
            {},
            [T([1, D, 1, 32], "BFLOAT16", "ROW_MAJOR")],
            mesh=mesh,
        )
        rec(
            "ttnn.reshape",
            TL + ":508",
            reached,
            [T([1, D, 1, 32], "BFLOAT16", "ROW_MAJOR"), L([1, 1, D, 32])],
            {},
            [T([1, 1, D, 32], "BFLOAT16", "ROW_MAJOR")],
            mesh=mesh,
        )
        rec("ttnn.sum", TL + ":512", reached, [T([1, 1, D, 32])], {"dim": L(2), "keepdim": L(True)}, [row], mesh=mesh)
    rec("ttnn.subtract", TL + ":521", reached, [row, row], k, [row], mesh=mesh)
    rec("ttnn.log", TL + ":522", reached, [row], k, [row], mesh=mesh)
    rec("ttnn.subtract", TL + ":524", reached, [row, row], {"output_tensor": row, **k}, [row], mesh=mesh)


def logprobs_topk(V, G, W, reached):
    k = {"sub_core_grids": sc(G)}
    x = T([1, 1, 32, V])
    c = T([1, 1, 32, 1])
    row = T([1, 1, 1, 32])
    rec("ttnn.max", TL + ":374", reached, [x], {"dim": L(-1), "keepdim": L(True), **k}, [c])
    rec("ttnn.subtract", TL + ":401", reached, [x, c], k, [x])
    rec("ttnn.exp", TL + ":402", reached, [x], k, [x])
    rec("ttnn.sum", TL + ":405", reached, [x], {"dim": L(-1), "keepdim": L(True), **k}, [c])
    rec(
        "ttnn.topk",
        TL + ":658",
        reached,
        [T([1, 1, 32, W])],
        {"k": L(32), "dim": L(-1), "sub_core_grids": sc(G)},
        [T([1, 1, 32, 32]), T([1, 1, 32, 32], "UINT16")],
        notes="calculate_topk_log_probs over gathered candidates",
    )
    rec(
        "ttnn.typecast",
        TL + ":666",
        reached,
        [T([1, 1, 32, 32], "UINT16"), DT("UINT32")],
        k,
        [T([1, 1, 32, 32], "UINT32")],
    )
    rec(
        "ttnn.to_layout",
        TL + ":667",
        reached,
        [T([1, 1, 32, 32], "UINT32"), LY("ROW_MAJOR")],
        k,
        [T([1, 1, 32, 32], "UINT32", "ROW_MAJOR")],
    )
    rec(
        "ttnn.to_layout",
        TL + ":668",
        reached,
        [T([1, 1, 32, 32], "UINT32", "ROW_MAJOR"), LY("TILE")],
        k,
        [T([1, 1, 32, 32], "UINT32")],
    )
    rec(
        "ttnn.gather",
        TL + ":669",
        reached,
        [T([1, 1, 32, W], "UINT32")],
        {"dim": L(-1), "index": T([1, 1, 32, 32], "UINT32"), "out": T([1, 1, 32, 32], "UINT32"), **k},
        [T([1, 1, 32, 32], "UINT32")],
    )
    for ln, sh in ((396, None),):
        pass
    rec(
        "ttnn.to_layout",
        TL + ":386; " + TL + ":417",
        reached,
        [c, LY("ROW_MAJOR")],
        k,
        [T([1, 1, 32, 1], "BFLOAT16", "ROW_MAJOR")],
    )
    rec(
        "ttnn.reshape",
        TL + ":391; " + TL + ":421",
        reached,
        [T([1, 1, 32, 1], "BFLOAT16", "ROW_MAJOR"), L([1, 1, 1, 32])],
        k,
        [T([1, 1, 1, 32], "BFLOAT16", "ROW_MAJOR")],
    )
    rec(
        "ttnn.to_layout",
        TL + ":392; " + TL + ":422",
        reached,
        [T([1, 1, 1, 32], "BFLOAT16", "ROW_MAJOR"), LY("TILE")],
        k,
        [row],
    )
    rec("ttnn.max", TL + ":394", reached, [row], {"dim": L(2), "keepdim": L(True), **k}, [row])
    rec("ttnn.sum", TL + ":424", reached, [row], {"dim": L(2), "keepdim": L(True), **k}, [row])
    rec(
        "ttnn.to_layout",
        TL + ":396; " + TL + ":602; " + TL + ":608",
        reached,
        [row, LY("ROW_MAJOR")],
        k,
        [T([1, 1, 1, 32], "BFLOAT16", "ROW_MAJOR")],
    )
    rec(
        "ttnn.reshape",
        TL + ":397; " + TL + ":603; " + TL + ":609",
        reached,
        [T([1, 1, 1, 32], "BFLOAT16", "ROW_MAJOR"), L([1, 1, 32, 1])],
        k,
        [T([1, 1, 32, 1], "BFLOAT16", "ROW_MAJOR")],
    )
    rec(
        "ttnn.to_layout",
        TL + ":398; " + TL + ":604; " + TL + ":610",
        reached,
        [T([1, 1, 32, 1], "BFLOAT16", "ROW_MAJOR"), LY("TILE")],
        k,
        [c],
    )
    rec("ttnn.log", TL + ":607", reached, [row], k, [row])
    rec(
        "ttnn.subtract",
        TL + ":614; " + TL + ":615",
        reached,
        [T([1, 1, 32, 32]), c],
        {"output_tensor": T([1, 1, 32, 32]), **k},
        [T([1, 1, 32, 32])],
    )


def force_argmax(V, valid, G, reached, live_rows=None, logprobs=False, chunks=1):
    """TTSampling.forward force-argmax path on 1x1."""
    x = T([1, 1, 32, V])
    if logprobs and valid < V:
        rec(
            "ttnn.add",
            TS + ":736",
            reached,
            [x, T([1, 1, 32, V])],
            {"memory_config": M(), "sub_core_grids": sc(G)},
            [x],
            notes="mask logits for the logprob normaliser",
        )
    w = V
    if valid < V and valid % 32 == 0:
        rec(
            "ttnn.slice",
            TS + ":808",
            reached,
            [x, L([0, 0, 0, 0]), L([1, 1, 32, valid])],
            {"memory_config": M(), "sub_core_grids": sc(G)},
            [T([1, 1, 32, valid])],
            notes="force-argmax: trim padded vocab before argmax",
        )
        w = valid
    if chunks > 1:
        cw = -(-w // chunks)
        cw = -(-cw // 32) * 32
        rec(
            "ttnn.split",
            TS + ":1076",
            reached,
            [T([1, 1, 32, w]), L(cw)],
            {"dim": L(3)},
            [T([1, 1, 32, cw])] * chunks,
            notes=f"_untilize_for_argmax chunked ({chunks} chunks)",
        )
        rec(
            "ttnn.untilize",
            TS + ":1083",
            reached,
            [T([1, 1, 32, cw])],
            {"use_multicore": L(True), "sub_core_grids": L(None)},
            [T([1, 1, 32, cw], "BFLOAT16", "ROW_MAJOR")],
            count_hint=f"x{chunks}",
        )
        rec(
            "ttnn.concat",
            TS + ":1090",
            reached,
            [{"k": "tlist", "v": [T([1, 1, 32, cw], "BFLOAT16", "ROW_MAJOR")] * chunks}],
            {"dim": L(3), "sub_core_grids": L(None)},
            [T([1, 1, 32, w], "BFLOAT16", "ROW_MAJOR")],
        )
    else:
        rec(
            "ttnn.untilize",
            TS + ":1098",
            reached,
            [T([1, 1, 32, w])],
            {"use_multicore": L(True), "sub_core_grids": L(None)},
            [T([1, 1, 32, w], "BFLOAT16", "ROW_MAJOR")],
        )
    xr = T([1, 1, 32, w], "BFLOAT16", "ROW_MAJOR")
    if live_rows:
        rec(
            "ttnn.slice",
            TS + ":1057",
            reached,
            [xr, L([0, 0, 0, 0]), L([1, 1, live_rows, w])],
            {},
            [T([1, 1, live_rows, w], "BFLOAT16", "ROW_MAJOR")],
        )
        rec(
            "ttnn.argmax",
            TS + ":1058",
            reached,
            [T([1, 1, live_rows, w], "BFLOAT16", "ROW_MAJOR")],
            {"dim": L(-1), "keepdim": L(False)},
            [T([1, 1, live_rows], "UINT32", "ROW_MAJOR")],
        )
        rec(
            "ttnn.reshape",
            TS + ":1060",
            reached,
            [T([1, 1, live_rows], "UINT32", "ROW_MAJOR"), L([1, 1, 1, live_rows])],
            {},
            [T([1, 1, 1, live_rows], "UINT32", "ROW_MAJOR")],
        )
        rec(
            "ttnn.pad",
            TS + ":1061",
            reached,
            [T([1, 1, 1, live_rows], "UINT32", "ROW_MAJOR"), L([[0, 0], [0, 0], [0, 0], [0, 32 - live_rows]]), L(0)],
            {},
            [T([1, 1, 1, 32], "UINT32", "ROW_MAJOR")],
        )
        rec(
            "ttnn.copy",
            TS + ":1063",
            reached,
            [T([1, 1, 1, 32], "UINT32", "ROW_MAJOR"), T([1, 1, 1, 32], "UINT32", "ROW_MAJOR")],
            {},
            [],
            conf="inferred",
            notes="tt_out_tok from_torch uint32 default layout (RM) [1,1,1,32]",
        )
        return
    rec(
        "ttnn.argmax",
        TS + ":1225",
        reached,
        [xr],
        {"dim": L(-1), "output_tensor": L(None), "keepdim": L(False), "sub_core_grids": L(None)},
        [T([1, 1, 32], "UINT32", "ROW_MAJOR")],
    )
    if logprobs:
        rec(
            "ttnn.reshape",
            TS + ":1236",
            reached,
            [T([1, 1, 32], "UINT32", "ROW_MAJOR"), L([1, 1, 1, 32])],
            {},
            [T([1, 1, 1, 32], "UINT32", "ROW_MAJOR")],
        )
        logprobs_single(V, G, reached, T([1, 1, 1, 32], "UINT32", "ROW_MAJOR"), scale=False)


def penalties_apply(V, G, reached, in_dtype="BFLOAT16", keep_input=False):
    k = {"sub_core_grids": sc(G)} if G is not None else {}
    x4 = T([1, 1, 32, V], in_dtype)
    x2 = T([32, V], in_dtype)
    b = T([32, V])
    i = T([32, V], "INT32")
    col = T([32, 1])
    rec("ttnn.reshape", TP + ":402", reached, [x4, L([-1, V])], {}, [x2])
    if in_dtype != "BFLOAT16":
        rec(
            "ttnn.typecast",
            TP + ":404",
            reached,
            [x2, DT("BFLOAT16")],
            k,
            [b],
            notes="block-float logits -> bf16 before penalties",
        )
    rec("ttnn.add", TP + ":36", reached, [i, i], k, [i], notes="prompt_mask + output_mask")
    rec("ttnn.typecast", TP + ":37; " + TP + ":55; " + TP + ":60", reached, [i, DT("BFLOAT16")], k, [b])
    rec("ttnn.where", TP + ":39; " + TP + ":40", reached, [b, col, L(1.0)], k, [b])
    rec(
        "ttnn.typecast",
        TP + ":43; " + TP + ":57; " + TP + ":62",
        reached,
        [b, DT("BFLOAT16")],
        k,
        [b],
        notes="bf16->bf16 typecast (still dispatched)",
    )
    rec("ttnn.gt", TP + ":44", reached, [b, L(0)], k, [b])
    rec("ttnn.where", TP + ":45", reached, [b, b, b], k, [b])
    rec("ttnn.multiply", TP + ":49", reached, [b, b], {"output_tensor": (L(None) if keep_input else b), **k}, [b])
    rec("ttnn.multiply", TP + ":54; " + TP + ":61", reached, [b, col], k, [b], notes="mask*presence, counts*frequency")
    rec("ttnn.subtract", TP + ":58; " + TP + ":63", reached, [b, b], {"output_tensor": b, **k}, [b])
    rec("ttnn.reshape", TP + ":406", reached, [b, L([1, 1, 32, V])], {}, [T([1, 1, 32, V])])


def penalties_update(V, G, reached):
    k = {"sub_core_grids": sc(G)} if G is not None else {}
    rec(
        "ttnn.reshape",
        TP + ":350",
        reached,
        [T([1, 1, 1, 32], "UINT32", "ROW_MAJOR"), L([32, 1])],
        k,
        [T([32, 1], "UINT32", "ROW_MAJOR")],
        notes="update_output_tokens fast path",
    )
    rec(
        "ttnn.scatter_add",
        TP + ":363",
        reached,
        [T([32, V], "INT32", "ROW_MAJOR"), L(1), T([32, 1], "UINT32", "ROW_MAJOR"), T([32, 1], "INT32", "ROW_MAJOR")],
        k,
        [T([32, V], "INT32", "ROW_MAJOR")],
    )
    rec(
        "ttnn.tilize",
        TP + ":365",
        reached,
        [T([32, V], "INT32", "ROW_MAJOR")],
        {**k, "use_low_perf": L(G is not None)},
        [T([32, V], "INT32")],
    )
    rec(
        "ttnn.add",
        TP + ":369",
        reached,
        [T([32, V], "INT32"), T([32, V], "INT32")],
        {"output_tensor": T([32, V], "INT32"), **k},
        [T([32, V], "INT32")],
    )
    rec(
        "ttnn.slice",
        TP + ":372",
        reached,
        [T([32, V], "INT32"), T([2], "INT32", "ROW_MAJOR"), T([2], "INT32", "ROW_MAJOR")],
        {"output_tensor": T([32, V], "INT32"), "slice_dim": L(1), "num_devices": L(1), **k},
        [T([32, V], "INT32")],
        notes="tensor-arg slice (slice_start/slice_end from_torch int32, default layout)",
        conf="inferred",
    )
    rec(
        "ttnn.gt",
        TP + ":381",
        reached,
        [T([32, V], "INT32"), L(0)],
        {"output_tensor": T([32, V], "INT32"), **k},
        [T([32, V], "INT32")],
    )


def penalties_reset(V, G, reached):
    k = {"sub_core_grids": sc(G)} if G is not None else {}
    rec(
        "ttnn.multiply",
        TP + ":324; " + TP + ":325; " + TP + ":326",
        reached,
        [T([32, V], "INT32"), L(0)],
        {"output_tensor": T([32, V], "INT32"), **k},
        [T([32, V], "INT32")],
        notes="reset_output_tokens: zero output_mask/counts/counts_gathered (ttnn.mul)",
        count_hint="x3 per reset",
    )


def grammar(V, G, reached):
    k = {"sub_core_grids": sc(G)}
    P = V // 32
    rec(
        "ttnn.reshape",
        TS + ":575",
        reached,
        [T([32, P], "INT32", "ROW_MAJOR"), L([32, P, 1])],
        k,
        [T([32, P, 1], "INT32", "ROW_MAJOR")],
    )
    rec(
        "ttnn.bitwise_right_shift",
        TS + ":580",
        reached,
        [T([32, P, 1], "INT32", "ROW_MAJOR"), T([32], "INT32", "ROW_MAJOR")],
        k,
        [T([32, P, 32], "INT32", "ROW_MAJOR")],
        conf="inferred",
        notes="broadcast packed words against arange(32)",
    )
    rec(
        "ttnn.bitwise_and",
        TS + ":585",
        reached,
        [T([32, P, 32], "INT32", "ROW_MAJOR"), L(1)],
        k,
        [T([32, P, 32], "INT32", "ROW_MAJOR")],
        conf="inferred",
    )
    rec(
        "ttnn.reshape",
        TS + ":592",
        reached,
        [T([32, P, 32], "INT32", "ROW_MAJOR"), L([1, 1, 32, V])],
        k,
        [T([1, 1, 32, V], "INT32", "ROW_MAJOR")],
    )
    rec(
        "ttnn.to_layout",
        TS + ":597",
        reached,
        [T([1, 1, 32, V], "INT32", "ROW_MAJOR"), LY("TILE")],
        k,
        [T([1, 1, 32, V], "INT32")],
    )
    rec("ttnn.typecast", TS + ":604", reached, [T([1, 1, 32, V], "INT32"), DT("BFLOAT16")], k, [T([1, 1, 32, V])])
    rec("ttnn.where", TS + ":611", reached, [T([1, 1, 32, V]), L(0.0), L("-inf")], k, [T([1, 1, 32, V])])
    rec("ttnn.add_", TS + ":617", reached, [T([1, 1, 32, V]), T([1, 1, 32, V])], k, [T([1, 1, 32, V])])


# ---- test_tt_sampling.py (mesh_device=1 runs; (4,8) skipped on T3K: 32 > 8 devices)
V = 32768
G = GRID88
tts_topk = [
    f"{TTS}::{n}"
    for n in [
        "TestGrammarSampling::test_eager_mask_targets_selected_rows[1]",
        "TestGrammarSampling::test_traced_mask_clears_stale_rows[1]",
        "TestGrammarSampling::test_eager_mask_clears_stale_rows[1]",
        "TestPrefillWithDifferentParams::*[1]",
        "TestRepetitionPenaltyPerRequest::*[1]",
        "TestPresencePenaltyPerRequest::*[1]",
        "TestFrequencyPenaltyPerRequest::*[1]",
        "TestSeededSamplingPerRequest::*[1]",
        "TestBatchIsolation::*[1]",
        "TestBatchSizeVariations::*[1]",
        "TestMixedParameterBatches::*[1]",
        "TestSingleGreedyLaneInStochasticBatch::*[1]",
        "TestPenaltyLogprobs::test_selected_token_logprob_ignores_penalties[sampling-*-1]",
        "TestSingleDevicePaddedVocabLogprobs::test_padded_vocab_logprobs[single_token_path-1]",
        "TestSingleDevicePaddedVocabLogprobs::test_padded_vocab_logprobs[topk_path-1]",
    ]
]
topk_path(V, 2, G, tts_topk, has_mask=True)
pen_tests = [
    f"{TTS}::{n}"
    for n in [
        "TestRepetitionPenaltyPerRequest::*[1]",
        "TestPresencePenaltyPerRequest::*[1]",
        "TestFrequencyPenaltyPerRequest::*[1]",
        "TestPenaltyLogprobs::*[1]",
        "TestSingleGreedyLaneInStochasticBatch::test_one_greedy_lane_with_penalties[*-1]",
        "TestMixedParameterBatches::test_all_parameter_types_in_batch[1]",
    ]
]
penalties_apply(V, G, pen_tests)
penalties_apply(
    V, G, [f"{TTS}::TestPenaltyLogprobs::test_selected_token_logprob_ignores_penalties[*-1]"], keep_input=True
)
penalties_update(V, G, pen_tests)
penalties_reset(V, G, pen_tests)
grammar(V, G, [f"{TTS}::TestGrammarSampling::*[1]"])
# logprobs, single-token path (topk pipeline): raw logits masked, scale_logprobs applied
lp_single = [
    f"{TTS}::TestSingleDevicePaddedVocabLogprobs::test_padded_vocab_logprobs[single_token_path-1]",
    f"{TTS}::TestPenaltyLogprobs::test_selected_token_logprob_ignores_penalties[sampling-*-1]",
]
logprobs_single(V, G, lp_single, T([1, 1, 1, 32], "UINT32", "ROW_MAJOR"), scale=True)
logprobs_topk(V, G, 64, [f"{TTS}::TestSingleDevicePaddedVocabLogprobs::test_padded_vocab_logprobs[topk_path-1]"])
# force argmax (model_config SAMPLING_AG_CONFIG allow_force_argmax=True)
fa = [
    f"{TTS}::TestSingleDeviceGreedyLogprobs::test_greedy_with_logprobs_keeps_force_argmax_and_returns_tensor[1]",
    f"{TTS}::TestSingleDevicePaddedVocabLogprobs::test_padded_vocab_logprobs[argmax_path-1]",
    f"{TTS}::TestPenaltyLogprobs::test_selected_token_logprob_ignores_penalties[force_argmax-*-1]",
]
force_argmax(V, 32000, G, fa, logprobs=True)
force_argmax(
    V,
    32000,
    G,
    [
        f"{TTS}::TestSingleDeviceGreedyLogprobs::test_greedy_without_logprobs_still_force_argmax[1]",
        f"{TTS}::TestSingleGreedyLaneInStochasticBatch::test_force_argmax_needs_every_lane_greedy[*-1]",
    ],
)
force_argmax(
    V,
    32000,
    G,
    [f"{TTS}::TestSingleDeviceGreedyLogprobs::test_decode_force_argmax_fills_only_live_token_slots[1]"],
    live_rows=1,
)
# penalties on block-float logits / combined order (vocab 1024, no sub_core_grids)
penalties_reset(
    1024,
    None,
    [
        f"{TTS}::TestPenaltiesOnBlockFloatLogits::test_bfloat8_b_logits_leave_other_tokens_unchanged[1]",
        f"{TTS}::TestCombinedPenaltiesOrder::test_repetition_applies_before_presence_and_frequency[1]",
    ],
)
penalties_apply(
    1024,
    None,
    [f"{TTS}::TestPenaltiesOnBlockFloatLogits::test_bfloat8_b_logits_leave_other_tokens_unchanged[1]"],
    in_dtype="BFLOAT8_B",
)
penalties_apply(
    1024, None, [f"{TTS}::TestCombinedPenaltiesOrder::test_repetition_applies_before_presence_and_frequency[1]"]
)

# ---- test_sampling.py single-device TTSampling (padded == vocab -> no mask)
for vs, ns in ((32768, 2), (32000, 2), (151936, 4), (256000, 4)):
    ids = [f"{TSA}::test_ttsampling_topk_matches_argmax_on_single_device[1x1-v{vs}*]"]
    if vs == 32768:
        ids.append(f"{TSA}::test_ttsampling_duplicate_request_seeds_sample_diverse_tokens[1x1]")
    topk_path(vs, ns, G, ids, has_mask=False)
topk_path(
    128256,
    2,
    None,
    [f"{TSA}::test_ttsampling_greedy_tied_max_picks_lowest_index[1x1-v128256]"],
    has_mask=False,
    notes_extra="; args without sub_core_grids -> all sub_core_grids None",
)
force_argmax(
    151936,
    151936,
    G,
    [f"{TSA}::test_ttsampling_force_argmax_matches_row_max_on_wide_vocab[1x1-v151936_chunked_untilize]"],
    chunks=4,
)
force_argmax(
    256000,
    256000,
    G,
    [f"{TSA}::test_ttsampling_force_argmax_matches_row_max_on_wide_vocab[1x1-v256000_chunked_untilize_gemma]"],
    chunks=4,
)
ru = [f"{TSA}::test_uneven_untilize_preserves_logits_and_argmax_under_trace[1x1]"]
rec(
    "ttnn.split",
    TS + ":1076",
    ru,
    [T([1, 1, 32, 262208]), L(52448)],
    {"dim": L(3)},
    [T([1, 1, 32, 52448])] * 4 + [T([1, 1, 32, 52416])],
)
rec(
    "ttnn.untilize",
    TS + ":1083",
    ru,
    [T([1, 1, 32, 52448])],
    {"use_multicore": L(True), "sub_core_grids": L(None)},
    [T([1, 1, 32, 52448], "BFLOAT16", "ROW_MAJOR")],
)
rec(
    "ttnn.untilize",
    TS + ":1083",
    ru,
    [T([1, 1, 32, 52416])],
    {"use_multicore": L(True), "sub_core_grids": L(None)},
    [T([1, 1, 32, 52416], "BFLOAT16", "ROW_MAJOR")],
)
rec(
    "ttnn.concat",
    TS + ":1090",
    ru,
    [
        {
            "k": "tlist",
            "v": [T([1, 1, 32, 52448], "BFLOAT16", "ROW_MAJOR")] * 4 + [T([1, 1, 32, 52416], "BFLOAT16", "ROW_MAJOR")],
        }
    ],
    {"dim": L(3), "sub_core_grids": L(None)},
    [T([1, 1, 32, 262208], "BFLOAT16", "ROW_MAJOR")],
)
rec(
    "ttnn.argmax",
    "models/common/tests/test_sampling.py:2265; models/common/tests/test_sampling.py:2272",
    ru,
    [T([1, 1, 32, 262208], "BFLOAT16", "ROW_MAJOR")],
    {"dim": L(-1), "keepdim": L(False)},
    [T([1, 1, 32], "UINT32", "ROW_MAJOR")],
    notes="eager + trace-captured (trace_region_size 2MB)",
)

# ---- LogProbsCalculator direct tests
logprobs_single(
    4096,
    None,
    [
        f"{TSA}::test_log_probs_calculation_single_device[1x1-unpadded]",
        f"{TSA}::test_log_probs_calculation_single_device[1x1-padded-96-tail]",
    ],
    T([1, 1, 1, 32], "INT32"),
    scale=False,
)
rec(
    "ttnn.add",
    TSA + ":1640",
    [f"{TSA}::test_log_probs_calculation_single_device[1x1-padded-96-tail]"],
    [T([1, 1, 32, 4096]), T([1, 1, 32, 4096])],
    {"memory_config": M()},
    [T([1, 1, 32, 4096])],
    notes="test-side invalid-vocab mask",
)
ccl8 = {"cluster_axis": 1, "topology": "Linear", "num_links": None, "dim": 1, "ring_size": 8}
for Vd, tests in (
    (
        18992,
        [
            "test_log_probs_calculation[fabric_linear-shape0]",
            "test_log_probs_calculation_scale_logprobs[fabric_linear-shape0]",
            "test_log_probs_returns_none_when_disabled[fabric_linear-shape0]",
        ],
    ),
    (4096, ["test_log_probs_calculation_shard_tensor_2d_mesh_1x8[fabric_linear-1x8]"]),
):
    logprobs_single(
        Vd, None, [f"{TSA}::{t}" for t in tests], T([1, 1, 1, 32], "INT32"), scale=False, mesh=(1, 8), D=8, ccl=ccl8
    )
rec(
    "ttnn.multiply",
    TL + ":571",
    [f"{TSA}::test_log_probs_calculation_scale_logprobs[fabric_linear-shape0]"],
    [T([1, 1, 32, 18992]), T([1, 1, 32, 1])],
    {},
    [T([1, 1, 32, 18992])],
    mesh=(1, 8),
    notes="scale_logprobs (1/0.7 on even rows)",
)

out = {
    "cluster": "ttt_compat_common",
    "records": list(records.values()),
    "skipped": [],
    "notes": "",
}
json.dump(out, open("/tmp/claude-1211405880/s/892938608155/scratchpad/D_common.json", "w"), indent=1)
print(len(records))
