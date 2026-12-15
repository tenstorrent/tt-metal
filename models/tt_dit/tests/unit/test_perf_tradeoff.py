# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the trade-off tool: collecting specs and runs, the frontier, tables and plots."""

from __future__ import annotations

import json
from pathlib import Path

from models.tt_dit.perf import tradeoff
from models.tt_dit.perf.spec import SPECS_ROOT
from models.tt_dit.perf.tradeoff import Point, frontier
from models.tt_dit.tools import perf_tradeoff

CPU = {"name": "cpu", "arch": "cpu", "system": "host", "mesh_shape": None, "topology": None}

# mode -> (total_s, imaging_quality, pcc vs bf16, speedup vs bf16)
MODES = {
    "bf16": (300.0, 0.64, None, None),
    "ff1_bf8": (290.0, 0.63, 0.88, 1.03),
    "all_bf8": (250.0, 0.60, 0.80, 1.20),
    "bad": (295.0, 0.58, 0.70, 1.02),  # slower and worse than ff1_bf8
    "lofi": (200.0, 0.50, 0.60, 1.50),
}


def config(mode: str, **perf) -> dict:
    return {
        "model_name": "fake",
        "model_component": {"name": "pipeline"},
        "accuracy_mode": {"name": mode} if mode == "bf16" else {"name": mode, "quant": {"ff1": {"dtype": mode}}},
        "machine_spec": CPU,
        "input_spec": {"case": "c", "seed": 0},
        "output_spec": {"kind": "video"},
        "perf_spec": {k.replace("__", "."): {"baseline": v} for k, v in perf.items()},
    }


def write_tree(root: Path) -> Path:
    for mode, (total, iq, pcc, speedup) in MODES.items():
        d = root / f"case_{mode}" / "cpu"
        d.mkdir(parents=True)
        cfg = config(mode)
        cfg["perf_spec"] = {
            "time.total_s": {"high": 600.0, "unit": "s", "baseline": total},
            "quality.vbench.imaging_quality": {"low": 0.1, "baseline": iq},
        }
        (d / "test_config.json").write_text(json.dumps(cfg))
        if pcc is not None:
            vs = d / "vs_bf16"
            vs.mkdir()
            (vs / "reference_config.json").write_text(json.dumps(config("bf16")))
            ref_perf = {
                "note": "against bf16",
                "quality.pcc": {"gate": "report", "baseline": pcc},
                "time.speedup": {"gate": "report", "baseline": speedup},
            }
            (vs / "reference_perf_spec.json").write_text(json.dumps(ref_perf))
    return root


def test_frontier_is_monotonic_and_drops_dominated_points():
    pts = [Point(m, t, q) for m, (t, q, _, _) in MODES.items()]
    front = frontier(pts, speed_dir=-1, quality_dir=1)
    assert [p.label for p in front] == ["lofi", "all_bf8", "ff1_bf8", "bf16"]
    assert not next(p for p in pts if p.label == "bad").on_frontier
    times, quals = [p.speed for p in front], [p.quality for p in front]
    assert times == sorted(times) and quals == sorted(quals)  # slower only when better


def test_frontier_ties_keep_the_faster():
    pts = [Point("a", 1.0, 0.5), Point("b", 2.0, 0.5), Point("c", 3.0, 0.6)]
    assert [p.label for p in frontier(pts, speed_dir=-1, quality_dir=1)] == ["a", "c"]
    # higher-is-better speed (a speedup) flips the walk
    assert [p.label for p in frontier(pts, speed_dir=1, quality_dir=1)] == ["c"]


def test_collect_spec_tree(tmp_path):
    c = tradeoff.collect([write_tree(tmp_path)])
    assert len(c.entries) == len(MODES)  # the bf16 reference is the bf16 test entry
    bf16 = next(e for e in c.entries.values() if e.mode == "bf16")
    assert not bf16.is_reference_only
    assert list(c.references) == [bf16.id]
    ff1 = next(e for e in c.entries.values() if e.mode == "ff1_bf8")
    assert ff1.value("quality.pcc", bf16.id) == 0.88
    assert bf16.value("quality.pcc", bf16.id) == 1.0  # identity
    assert bf16.value("quality.psnr", bf16.id) == float("inf")  # identical outputs


def test_result_overrides_baseline(tmp_path):
    tree = write_tree(tmp_path / "specs")
    cfg = tree / "case_ff1_bf8" / "cpu" / "test_config.json"
    ref = tree / "case_ff1_bf8" / "cpu" / "vs_bf16" / "reference_config.json"
    run = tmp_path / "run"
    run.mkdir()
    test_id = next(i for i, e in tradeoff.collect([cfg]).entries.items() if e.mode == "ff1_bf8")
    result = {
        "test_id": test_id,
        "reference_id": "fake.pipeline/bf16/cpu/c",
        "test_config": str(cfg),
        "reference_config": str(ref),
        "metrics": [
            {"name": "time.total_s", "side": "test", "value": 280.0, "status": "pass", "unit": "s"},
            {"name": "quality.pcc", "side": "comparison", "value": 0.9, "status": "unbounded"},
            {"name": "quality.psnr", "side": "comparison", "value": "inf", "status": "unbounded"},
        ],
    }
    (run / "result.json").write_text(json.dumps(result))
    c = tradeoff.collect([run, tree])  # runs win whatever the order given
    e = c.entries[test_id]
    assert e.value("time.total_s") == 280.0 and e.metrics["time.total_s"].source == "run"
    assert e.value("quality.vbench.imaging_quality") == 0.63  # baseline kept
    assert e.value("quality.pcc", "fake.pipeline/bf16/cpu/c") == 0.9


def test_plots_one_per_quality_metric(tmp_path):
    c = tradeoff.collect([write_tree(tmp_path)])
    ps = tradeoff.plots(c, ["time.total_s", "time.speedup"])
    assert [(p.quality, p.speed) for p in ps] == [
        ("quality.vbench.imaging_quality", "time.total_s"),
        ("quality.pcc", "time.total_s"),
    ]
    assert [p.label for p in ps[0].frontier] == ["lofi", "all_bf8", "ff1_bf8", "bf16"]
    by_speedup = tradeoff.plots(c, ["time.speedup"], ["quality.pcc"])[0]
    assert len(by_speedup.points) == len(MODES)  # bf16 at (1, 1)
    assert [p.label for p in by_speedup.frontier] == ["lofi", "all_bf8", "ff1_bf8", "bf16"]


def test_table_groups_and_marks(tmp_path):
    c = tradeoff.collect([write_tree(tmp_path)])
    t = tradeoff.table(c)
    assert [col.metric for col in t.free] == ["time.total_s", "quality.vbench.imaging_quality"]
    (ref,) = t.based
    assert [col.metric for col in t.based[ref]] == ["time.speedup", "quality.pcc"]
    bf16 = next(e for e in t.entries if e.mode == "bf16")
    lofi = next(e for e in t.entries if e.mode == "lofi")
    assert t.cell(bf16, t.based[ref][1]) == ("1.0000 (ref)", "ref")
    assert "best" in t.cell(lofi, t.free[0])[1]  # fastest
    html = tradeoff.render_html_table(t)
    assert "Reference-free" in html and "Reference-based: vs <b>bf16</b>" in html
    md = tradeoff.render_markdown(t)
    assert "[vs bf16 · quality] pcc ↑" in md and "[free · timing] total_s (s) ↓" in md and "**200.0" in md
    assert html.count('class="cat ') == 4  # timing and quality, in each of the two groups
    assert ">Timing<" in html and ">Quality<" in html and ">total_s (s) ↓<" in html


def test_describe_mode_folds_layers():
    mode = {"name": "x", "quant": {"a": {"dtype": "bf8", "fid": "LoFi"}, "b": {"dtype": "bf8"}}, "dbcache": None}
    assert tradeoff.describe_mode(mode) == "quant.{a,b}.dtype=bf8; quant.a.fid=LoFi"
    assert tradeoff.describe_mode({"name": "d", "dbcache": None}) == "defaults"


def test_cli(tmp_path, capsys):
    tree = write_tree(tmp_path / "specs")
    assert perf_tradeoff.main(["table", str(tree), "--format", "csv"]) == 0
    assert capsys.readouterr().out.startswith("model,component,accuracy mode")
    out = tmp_path / "report.html"
    assert perf_tradeoff.main(["report", str(tree), "--out", str(out)]) == 0
    assert out.read_text().count("<svg") == 2
    png = tmp_path / "p.png"
    assert perf_tradeoff.main(["plot", str(tree), "--quality", "quality.pcc", "--out", str(png)]) == 0
    assert png.read_bytes().startswith(b"\x89PNG")
    assert perf_tradeoff.main(["table", str(tree), "--mode", "nope"]) == 2


def test_shipped_specs_tabulate():
    c = tradeoff.collect([SPECS_ROOT])
    assert c.entries
    tradeoff.render_markdown(tradeoff.table(c, include_empty=True))


def test_labels_rename_modes_for_display_only(tmp_path, capsys):
    tree = write_tree(tmp_path / "specs")
    assert perf_tradeoff.main(["table", str(tree), "--label", "bf16=baseline main", "--mode", "baseline main"]) == 0
    out = capsys.readouterr().out
    assert "| baseline main |" in out and "fake.pipeline/bf16/cpu/c" not in out  # one row, by its label
    c = tradeoff.collect([tree])
    c.names = {"bf16": "baseline main"}
    t = tradeoff.table(c)
    assert "Reference-based: vs <b>baseline main</b>" in tradeoff.render_html_table(t)
    assert "fake.pipeline/bf16/cpu/c" in c.references  # ids keep the spec's name
    (iq, pcc) = tradeoff.plots(c, ["time.total_s"])
    assert "baseline main" in [p.label for p in iq.points]
    assert perf_tradeoff.main(["table", str(tree), "--label", "oops"]) == 2


def test_baseline_point_is_marked_on_every_plot(tmp_path):
    c = tradeoff.collect([write_tree(tmp_path)])
    c.baselines = {"bf16"}
    for plot in tradeoff.plots(c, ["time.total_s"]):
        (base,) = [p for p in plot.points if p.is_baseline]
        assert base.label == "bf16"
    assert perf_tradeoff.main(["plot", str(tmp_path), "--baseline", "bf16", "--out", str(tmp_path / "p.svg")]) == 0


def test_infinite_psnr_is_left_off_plots(tmp_path):
    c = tradeoff.collect([write_tree(tmp_path)])
    ref = next(iter(c.references))
    for e in c.entries.values():
        if e.mode != "bf16":
            e.comparisons[ref]["quality.psnr"] = tradeoff.Value(20.0 + len(e.mode))
    (plot,) = tradeoff.plots(c, ["time.total_s"], ["quality.psnr"])
    assert "bf16" not in [p.label for p in plot.points]
    t = tradeoff.table(c)
    bf16 = next(e for e in t.entries if e.mode == "bf16")
    psnr = next(col for col in t.based[ref] if col.metric == "quality.psnr")
    assert t.cell(bf16, psnr)[0] == "∞ (ref)"
