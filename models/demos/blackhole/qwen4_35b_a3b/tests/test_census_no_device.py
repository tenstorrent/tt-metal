# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP7 CENSUS host checks (no device, no ttnn): naming / classification / alignment / in-trace slots / aggregation / the report on synthetic programs.

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest tests/test_census_no_device.py
"""

import json

import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.census import census_report as CR
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.census import census_tables as CT


def test_kernel_label_uses_the_package_directory_above_kernels():
    assert CT.kernel_label(["/x/ttnn/fused/gdn_step/kernels/reader.cpp", "/x/y/z.cpp"]) == "generic:gdn_step"
    assert CT.kernel_label(["/x/ttnn/fused/qsa_q4/kernels/compute/sel.cpp"]) == "generic:qsa_q4"
    assert CT.kernel_label(["/x/a/b/plain.cpp"]) == "generic:plain"
    assert CT.kernel_label(["#include <x>\nvoid k() {}"]) == "generic:?"
    assert CT.kernel_label([]) == "generic:?"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("matmul", "matmul"), ("typecast", "typecast"), ("rms_norm", "norm"), ("layer_norm", "norm"), ("binary_ng", "eltwise"), ("add", "eltwise"),
        ("unary", "unary"), ("silu", "unary"), ("tilize_with_val_padding", "layout"), ("untilize", "layout"), ("interleaved_to_sharded", "layout"),
        ("slice", "layout"), ("concat", "layout"), ("permute", "layout"), ("paged_update_cache", "layout"), ("embedding", "embedding"),
        ("topk", "topk"), ("softmax", "reduce"), ("reduce", "reduce"), ("all_reduce", "ccl"), ("generic:gdn_step", "custom"), ("padded_slice", "layout"),
        ("mystery_op", "other"),
    ],
)  # fmt: skip
def test_op_type(name, expected):
    assert CT.op_type(name) == expected


def test_clean_name_and_generic_naming_in_dispatch_order():
    assert CT.clean_name("ttnn::prim::matmul") == "matmul"
    raw = ["ttnn::prim::matmul", "ttnn::prim::generic_op", "ttnn::prim::typecast", "ttnn::prim::generic_op"]
    assert CT.name_programs(raw, ["generic:gr_read", "generic:gdn_step"]) == [
        "matmul",
        "generic:gr_read",
        "typecast",
        "generic:gdn_step",
    ]
    assert CT.name_programs(raw[:2], []) == ["matmul", "generic:?"]


def test_family_rules():
    f = CT.family_of
    assert f("GDN", "generic:gdn_step") == "GDN" and f("QSA", "generic:qsa_q4") == "QSA" and f("GDN", "matmul") == "GDN"
    assert (
        f("GDN", "rms_norm") == "norms"
        and f("QSA", "typecast") == "typecasts"
        and f("MoE", "binary_ng") == "adds / muls (eltwise)"
    )
    assert f("MoE", "generic:moe_front") == "router" and f("MoE", "topk") == "router"
    assert f("MoE", "generic:experts_stream") == "MoE experts" and f("MoE", "generic:moe_block") == "MoE other"
    assert f("HC read", "generic:gr_read") == "HC read" and f("HC write", "generic:gr_write") == "HC write"
    assert (
        f("PLE", "typecast") == "PLE"
        and f("embedding", "embedding") == "embedding"
        and f("head tail", "matmul") == "head tail"
    )
    assert f("QSA", "slice") == "layout / data movement" and f("QSA", "softmax") == "reduce / softmax"
    assert (
        CT.block_of(dict(sub="mixer", kind="gdn")) == "GDN"
        and CT.block_of(dict(sub="hc_write_mlp")) == "HC write"
        and CT.block_of(dict(sub="tail")) == "head tail"
    )


def test_align_reports_a_count_mismatch():
    assert CT.align(["a", "b"], 2) == (["a", "b"], True)
    assert CT.align(["a", "b", "c"], 2) == (["a", "b"], False)
    assert CT.align(["a"], 3) == (["a", "?", "?"], False)


def prog(kernel_ns, start, end):
    return dict(kernel_ns=kernel_ns, fw_ns=kernel_ns + 500, start_ns=start, end_ns=end, cores=64)


def test_replay_slots_gap_and_timestamp_unit():
    # timestamps in cycles at 1.35 GHz: end - start = 1.35 x the duration in ns; slots are converted back with that ratio
    progs = [prog(1000, 0, 1350), prog(2000, 2700, 5400), prog(500, 5400, 6075)]
    s = CT.replay_slots(progs)
    assert [round(x["slot_ns"]) for x in s] == [2000, 2000, 500]  # start-to-start; the last = its own duration
    assert [round(x["gap_ns"]) for x in s] == [0, 1000, 0]
    # same unit (scale 1): untouched
    s = CT.replay_slots([prog(100, 0, 100), prog(100, 150, 250)])
    assert [round(x["slot_ns"]) for x in s] == [150, 100] and round(s[1]["gap_ns"]) == 50


def rows_for(B=4):
    seg = lambda label, layer, kind, sub: dict(label=label, layer=layer, kind=kind, sub=sub)  # noqa: E731
    out = []
    plan = [
        ("A", seg("emb", -1, "", "embed"), ["embedding"], [3000]),
        ("A", seg("L00.hc_read_attn", 0, "gdn", "hc_read_attn"), ["generic:gr_read"], [20000]),
        (
            "A",
            seg("L00.mixer", 0, "gdn", "mixer"),
            ["matmul", "generic:gdn_step", "typecast", "rms_norm"],
            [30000, 60000, 2000, 3000],
        ),
        ("A", seg("L00.hc_write_attn", 0, "gdn", "hc_write_attn"), ["generic:gr_write"], [9000]),
        (
            "A",
            seg("L00.moe", 0, "gdn", "moe"),
            ["generic:moe_front", "generic:experts_stream", "binary_ng"],
            [4000, 70000, 3000],
        ),
        ("A", seg("L03.mixer", 3, "qsa", "mixer"), ["generic:qsa_q4", "slice", "typecast"], [15000, 2000, 2000]),
        ("B", seg("head", -1, "", "head_logits"), ["matmul"], [50000]),
    ]
    for stage, sg, names, ks in plan:
        progs = [prog(k, 0, k) for k in ks]
        rows, ok = CT.make_rows(B, stage, sg, progs, names)
        assert ok
        out += rows
    return out


def test_aggregate_ranking_and_floor_columns():
    rows = rows_for()
    fam = {a["key"]: a for a in CT.aggregate(rows, lambda r: r["family"])}
    assert fam["typecasts"]["programs"] == 2 and fam["typecasts"]["small"] == 2
    assert fam["typecasts"]["floor_adj_us"] == pytest.approx(
        2 * CT.FLOOR_US
    )  # a 2 us typecast still holds the device for the floor
    assert fam["GDN"]["programs"] == 2 and fam["GDN"]["kernel_us"] == pytest.approx(90.0)
    ranked = [a["key"] for a in CT.aggregate(rows, lambda r: r["family"])]
    assert ranked[0] == "GDN" and ranked[1] == "MoE experts" and ranked.index("GDN") < ranked.index("norms")
    by_stage = {a["key"]: a["programs"] for a in CT.aggregate(rows, lambda r: r["stage"])}
    assert by_stage == {"A": 13, "B": 1}


def test_attach_slots_only_when_counts_match_and_rank_prefers_the_trace():
    rows = rows_for()
    a_rows = [r for r in rows if r["stage"] == "A"]
    replay = {
        "A": [prog(r["kernel_ns"], i * 10000, i * 10000 + r["kernel_ns"]) for i, r in enumerate(a_rows)],
        "B": [prog(1, 0, 1)] * 3,
    }
    status = CT.attach_slots(rows, replay)
    assert status == {"A": (13, 13, True), "B": (1, 3, False)}
    assert all(r.get("slot_ns") is not None for r in a_rows) and rows[-1].get("slot_ns") is None
    assert CT.rank_us(a_rows[0]) == pytest.approx(10.0)  # in-trace slot (10 us start to start), not the 3 us kernel
    assert CT.rank_us(rows[-1]) == pytest.approx(50.0)  # no replay profile: its kernel time


def test_layer_kind_table_and_summary():
    rows = rows_for()
    t = CT.layer_kind_table(rows)
    assert t["gdn"]["layers"] == 1 and t["qsa"]["layers"] == 1
    assert t["gdn"]["per_layer"]["mixer"]["programs"] == 4 and t["gdn"]["total_per_layer"]["programs"] == 9
    s = CT.step_summary(rows, timing=dict(replay_only_median_us=400.0), host=dict(copies=3))
    assert s["programs"] == 14 and s["by_stage"] == {"A": 13, "B": 1}
    assert s["trace_minus_kernel_us"] == pytest.approx(400.0 - s["kernel_us"])


def test_report_end_to_end(tmp_path):
    rows = rows_for(4)
    ev = [dict(ev="start", mode="eager")]
    ev += [dict(ev="row", **{k: v for k, v in r.items() if k not in ("block", "optype", "family")}) for r in rows]
    ev.append(
        dict(
            ev="eager_done",
            programs=len(rows),
            rest_programs=0,
            mismatch=[],
            host=dict(copies=30, bytes=700000, host_us=900.0),
        )
    )
    (tmp_path / "census_eager_B4.jsonl").write_text("\n".join(json.dumps(e) for e in ev) + "\n")
    # a second run appended to the same file: only the last run counts
    (tmp_path / "census_eager_B4.jsonl").write_text(
        json.dumps(dict(ev="start"))
        + "\n"
        + json.dumps(dict(ev="row", **{k: v for k, v in rows[0].items() if k not in ("block", "optype", "family")}))
        + "\n"
        + "\n".join(json.dumps(e) for e in ev)
        + "\n"
    )
    a_rows = [r for r in rows if r["stage"] == "A"]
    rep = [dict(ev="start")] + [
        dict(
            ev="replay_stage",
            stage="A",
            progs=[prog(r["kernel_ns"], i * 9000, i * 9000 + r["kernel_ns"]) for i, r in enumerate(a_rows)],
        )
    ]
    (tmp_path / "census_replay_B4.jsonl").write_text("\n".join(json.dumps(e) for e in rep) + "\n")
    (tmp_path / "census_time_B4.jsonl").write_text(
        json.dumps(dict(ev="start")) + "\n" + json.dumps(dict(ev="timing", replay_only_median_us=500.0)) + "\n"
    )
    CR.main(tmp_path)
    md = (tmp_path / "census.md").read_text()
    assert (
        "## B = 4" in md
        and "families ranked by us" in md
        and "MoE experts" in md
        and "host-feed copies" in md
        and "per layer kind" in md
    )
    lines = [json.loads(x) for x in (tmp_path / "census.jsonl").read_text().splitlines()]
    assert (
        sum(x["ev"] == "program" for x in lines) == 14 and lines[-1]["ev"] == "summary" and lines[-1]["programs"] == 14
    )
    assert lines[-1]["slotted_programs"] == 13 and lines[-1]["trace_minus_kernel_us"] > 0
