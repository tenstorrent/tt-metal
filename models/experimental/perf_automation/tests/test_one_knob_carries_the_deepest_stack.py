# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Coverage measured per stack reaches the profiler intact, and discovery uses what the operator gave.

GLM-5.3-Flash on a BH Galaxy, 2026-12-07. Coverage measured the vision stack at 2 and the text stack
at 4 (its first MoE layer is block 3) -- correct. Three hand-offs then lost it:

1. The depth bridge collapsed {stack: depth} into TT_PERF_LAYERS with next(iter(...)) -- the FIRST
   stack, 2 -- while before_loop and the coverage cache used the largest. Hidden on every earlier
   model because their stacks needed the same depth (Voxtral: 2 and 2).
2. Discovery regenerated the perf test even with --perf-test given, writing over the operator's
   working test at the same path.
3. The stack survey that tells the generator a model has several stacks found its PCC test only by
   NAME, and the --pcc-test the operator supplied never reached it: no survey, single-knob test.

Every stack, stage, task and test name below is invented, so nothing passes because of a name.
"""

import sys
from pathlib import Path

_PA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PA))

from agent.layer_depth import ENV  # noqa: E402 -- the knob name, owned by layer_depth


# ------------------------------------------------------------------ 1. one knob, deepest stack


def test_one_depth_is_the_largest_whatever_the_order():
    from agent.layer_depth import window_depth

    assert window_depth({"s_shallow": 2, "s_deep": 4}) == 4
    assert window_depth({"s_deep": 4, "s_shallow": 2}) == 4
    assert window_depth({"only": "3"}) == 3
    assert window_depth(5) == 5
    assert window_depth({}) == 0


def _bridge(monkeypatch, cov, stage_depths=None):
    import cc_optimize.run as run

    probed = []
    monkeypatch.setattr(run, "_depth_cache_get", lambda *a, **k: None)
    monkeypatch.setattr(run, "_depth_cache_put", lambda *a, **k: None)
    monkeypatch.setattr(run, "_model_root_from_node", lambda *a, **k: Path("/nonexistent/model"))

    def _probe(repo_root, env, devices, node, case, k):
        probed.append(dict(env))
        return None, None, ["capped"]

    monkeypatch.setattr(run, "_run_op_sigs", _probe)
    monkeypatch.setattr(run, "_work_signal", lambda seq: 10)
    monkeypatch.setattr(run, "_blocks_ran", lambda seq: 2)
    env = run._bridge_depth_env(
        Path("/nonexistent"),
        {},
        "all",
        "tests/t.py",
        "case",
        cov,
        full_hint=100,
        full_blocks=40,
        knob={ENV: "0"},
        stage_depths=stage_depths,
    )
    return env, probed


def test_the_bridge_writes_the_deepest_stack_into_the_shared_knob(monkeypatch):
    for cov in ({"s_shallow": 2, "s_deep": 4}, {"s_deep": 4, "s_shallow": 2}):
        env, probed = _bridge(monkeypatch, cov, stage_depths={"st_a": 2, "st_b": 4})
        assert env[ENV] == "4", env
        assert probed and probed[-1][ENV] == "4", "the verifying probe ran a different cap"
        # the per-stage values are unchanged: each stage keeps its own depth
        from agent.layer_depth import stage_layers_var

        assert env[stage_layers_var("st_a")] == "2" and env[stage_layers_var("st_b")] == "4"


def test_a_single_stack_is_unchanged(monkeypatch):
    env, _ = _bridge(monkeypatch, {"s_only": 3})
    assert env[ENV] == "3"
    env, _ = _bridge(monkeypatch, 3)
    assert env[ENV] == "3"


# ------------------------------------------------------------------ 2+3. discovery


def _model(tmp_path, gate_fn="test_widgets_agree_with_reference"):
    """A repo holding the tool dir (the survey looks for it) and a model with one demo task whose
    PCC test name the name-search cannot match."""
    (tmp_path / "models" / "experimental" / "perf_automation").mkdir(parents=True)
    root = tmp_path / "models" / "demos" / "m"
    (root / "demo").mkdir(parents=True)
    (root / "demo" / "demo_fold_widgets.py").write_text("# demo\n")
    (root / "tests" / "e2e").mkdir(parents=True)
    (root / "tests" / "e2e" / "test_e2e_fold.py").write_text("def %s():\n    pass\n" % gate_fn)
    return root


def _stub(monkeypatch):
    import agent.perf_test_gen as gen
    import agent.stack_survey as sv

    calls = {"gen": [], "survey": []}

    def _gen(root, task, demo_rel, force=True, stacks=None, **k):
        calls["gen"].append({"task": task, "stacks": stacks})
        return "tests/e2e/test_%s_perf.py::test_%s_perf" % (task, task)

    def _survey(repo, node, **k):
        calls["survey"].append(str(node))
        return [sv.Stack("x.blocks", 4)]

    monkeypatch.setattr(gen, "generate_perf_test", _gen)
    monkeypatch.setattr(sv, "survey", _survey)
    return calls


def test_an_explicit_perf_test_is_not_regenerated(tmp_path, monkeypatch):
    from agent import model_files as mf

    root = _model(tmp_path)
    calls = _stub(monkeypatch)
    out = mf._enumerate_pipelines(root, pcc_node="tests/e2e/test_e2e_fold.py::x", keep_perf_test=True)
    assert calls["gen"] == [] and calls["survey"] == [], "generation (or its survey) still ran"
    assert [p["task"] for p in out] == ["fold_widgets"] and out[0]["perf_test"] is None


def test_the_supplied_gate_feeds_the_survey_when_the_name_search_finds_nothing(tmp_path, monkeypatch):
    from agent import model_files as mf

    root = _model(tmp_path)
    assert mf._find_pcc_for_task(root, "fold_widgets") is None, "fixture no longer exercises the gap"
    calls = _stub(monkeypatch)
    mf._enumerate_pipelines(root, pcc_node="tests/e2e/test_e2e_fold.py::test_widgets_agree_with_reference")
    assert len(calls["survey"]) == 1 and calls["survey"][0].endswith(
        "test_e2e_fold.py::test_widgets_agree_with_reference"
    ), calls
    assert calls["gen"][0]["stacks"], "the generator was not told about the surveyed stacks"


def test_with_nothing_supplied_discovery_is_as_before(tmp_path, monkeypatch):
    from agent import model_files as mf

    root = _model(tmp_path)
    calls = _stub(monkeypatch)
    out = mf._enumerate_pipelines(root)
    assert calls["survey"] == [], "a survey ran with no node to walk"
    assert len(calls["gen"]) == 1 and calls["gen"][0]["stacks"] is None
    assert out[0]["perf_test"].startswith("tests/e2e/test_fold_widgets_perf.py")


def test_a_name_match_still_wins_over_the_supplied_gate(tmp_path, monkeypatch):
    from agent import model_files as mf

    root = _model(tmp_path, gate_fn="test_e2e_fold_widgets")
    calls = _stub(monkeypatch)
    mf._enumerate_pipelines(root, pcc_node="tests/e2e/other.py::test_other")
    assert calls["survey"][0].endswith("test_e2e_fold.py::test_e2e_fold_widgets"), calls


def test_read_model_files_forwards_the_gate_and_the_explicit_test(tmp_path, monkeypatch):
    from agent import model_files as mf

    seen = {}
    monkeypatch.setattr(mf, "_validate", lambda pm, root, **k: seen.update(k) or {})
    mf.read_model_files(
        tmp_path, runner=lambda p: "{}", pcc_override={"path": "tests/g.py::t", "threshold": 0.99}, keep_perf_test=True
    )
    assert seen == {"pcc_node": "tests/g.py::t", "keep_perf_test": True}
    seen.clear()
    mf.read_model_files(tmp_path, runner=lambda p: "{}")
    assert seen == {"pcc_node": None, "keep_perf_test": False}, "the defaults changed"
