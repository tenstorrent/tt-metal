"""A capture is bounded by ops x chips, and what exceeds the bound is taken from the heaviest stage.

Measured on a 32-chip Galaxy (2026-11-21/22): the depth caps sized for coverage still left ~66,000 op
invocations in one eager forward, ~91% of them in the stages that run once. The only thing the op
budget ever turned was the token count, so the profiled worker was OOM-killed three times and no
device report existed. These tests pin the rule that replaced it, with stage names the tool has never
heard of: nothing here may depend on what a model calls its stages.
"""

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

_PERF = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PERF))
sys.path.insert(0, str(_PERF.parent.parent.parent))

from agent import capacity, layer_depth, marker_vocab  # noqa: E402


@pytest.fixture()
def run(monkeypatch):
    for var in ("PERF_MCP_STATE_DIR", "PERF_MCP_LEDGER_DIR", "PERF_MCP_RUN_ID"):
        monkeypatch.delenv(var, raising=False)
    spec = importlib.util.spec_from_file_location("_run_capacity", str(_PERF / "cc_optimize" / "run.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["_run_capacity"] = m
    spec.loader.exec_module(m)
    return m


def _seq(**stage_ops):
    out = []
    for stage, n in stage_ops.items():
        out.append(marker_vocab.STAGE + stage)
        out.extend(["ttnn.op"] * n)
    return out


def test_a_mesh_up_to_the_reference_size_keeps_the_budget_it_always_had():
    for chips in (0, 1, 4, capacity.REFERENCE_CHIPS):
        assert capacity.op_budget(chips) == capacity.OP_BUDGET
    assert capacity.op_budget("junk") == capacity.OP_BUDGET


def test_a_bigger_mesh_gets_a_proportionally_smaller_budget():
    assert capacity.op_budget(capacity.REFERENCE_CHIPS * 4) == capacity.OP_BUDGET // 4
    assert capacity.op_budget(capacity.REFERENCE_CHIPS * 1000) >= 1


def test_ops_are_counted_per_stage_with_elided_runs_and_without_markers(run):
    seq = _seq(alpha=3, beta=2)
    seq.insert(2, marker_vocab.BLOCK + "stack0:0")  # structure, not an op
    seq.append(marker_vocab.ELIDED + "10")  # stands for ten ops of the last stage
    assert run.ops_by_stage(seq) == {"alpha": 3, "beta": 12}
    assert sum(run.ops_by_stage(seq).values()) == run._work_signal(seq)


def test_ops_before_the_first_stage_marker_belong_to_no_stage(run):
    assert run.ops_by_stage(["ttnn.op"] * 5 + _seq(alpha=2)) == {"alpha": 2}


def test_the_heaviest_stage_gives_way_and_never_below_one_block():
    cut = capacity.shrink_stage_depths({"p": 900, "q": 100}, {"p": 4, "q": 2}, 500)
    assert cut == {"p": 1, "q": 2}  # 900 -> 500 needs 4 * 500/900 = 2.2 -> a cut of at least one block
    assert capacity.shrink_stage_depths({"p": 900}, {"p": 4}, 899)["p"] == 3  # always at least one block off
    assert capacity.shrink_stage_depths({"p": 900}, {"p": 4}, 1)["p"] == 1  # never below one


def test_nothing_is_cut_when_it_fits_or_when_nothing_can_give_more():
    assert capacity.shrink_stage_depths({"p": 10}, {"p": 4}, 10) is None
    assert capacity.shrink_stage_depths({"p": 900, "q": 5}, {"p": 1, "q": 1}, 10) is None
    assert capacity.shrink_stage_depths({"p": 900}, {}, 10) is None  # a stage with no known depth is not guessed at


def _env():
    return {layer_depth.ENV: "2", layer_depth.stage_layers_var("pre"): "4"}


def test_fit_cuts_until_the_probe_says_it_fits(run, monkeypatch):
    probes = []

    def fake_probe(repo_root, env, devices, node, case, k):
        probes.append(dict(env))
        # the heavy stage's ops follow its depth: 5000 per block; the light one is fixed
        depth = int(env[layer_depth.stage_layers_var("pre")])
        return None, "", _seq(pre=5000 * depth, post=100)

    monkeypatch.setattr(run, "_run_op_sigs", fake_probe)
    chips = capacity.REFERENCE_CHIPS * 4  # budget = OP_BUDGET // 4
    start = _seq(pre=20000, post=100)
    out = run._fit_to_capacity(Path("."), {}, "all", "n", None, 2, _env(), start, chips)
    assert int(out[layer_depth.stage_layers_var("pre")]) < 4
    assert sum(run.ops_by_stage(fake_probe(None, out, None, None, None, 0)[2]).values()) <= capacity.op_budget(chips)
    assert 1 <= len(probes) <= capacity.MAX_FIT_ROUNDS + 1


def test_fit_leaves_a_small_mesh_alone_and_spends_no_probe(run, monkeypatch):
    monkeypatch.setattr(run, "_run_op_sigs", lambda *a, **k: pytest.fail("a small mesh must not be re-probed"))
    env = _env()
    assert (
        run._fit_to_capacity(Path("."), {}, "all", "n", None, 2, env, _seq(pre=10**6), capacity.REFERENCE_CHIPS)
        == env
    )


def test_fit_stops_at_the_floor_when_no_stage_can_shrink(run, monkeypatch):
    monkeypatch.setattr(run, "_run_op_sigs", lambda *a, **k: pytest.fail("nothing to cut, nothing to probe"))
    env = {layer_depth.ENV: "1"}
    big = capacity.REFERENCE_CHIPS * 4
    assert run._fit_to_capacity(Path("."), {}, "all", "n", None, 1, env, _seq(pre=10**6), big) == env


def test_fit_without_stage_markers_leaves_the_depths_as_they_were(run, monkeypatch):
    monkeypatch.setattr(run, "_run_op_sigs", lambda *a, **k: pytest.fail("no stages, no probe"))
    env = _env()
    assert run._fit_to_capacity(Path("."), {}, "all", "n", None, 2, env, ["ttnn.op"] * 10**6, 32) == env


def test_a_cached_depth_is_reused_only_for_the_mesh_size_it_was_sized_for(run, tmp_path):
    node = "models/somewhere/a_demo/tests/e2e/test_it.py"
    (tmp_path / run.CC_DIR).mkdir(parents=True)
    (tmp_path / node).parent.mkdir(parents=True)
    (tmp_path / node).write_text("def test_it():\n    pass\n")
    run._depth_cache_put(tmp_path, node, {"X": "1"}, 32)
    assert run._depth_cache_get(tmp_path, node, 32) == {"X": "1"}
    assert run._depth_cache_get(tmp_path, node, 64) is None
    # an entry from before the budget counted chips does not say what fits a big mesh...
    run._depth_cache_put(tmp_path, node, {"X": "2"})
    assert run._depth_cache_get(tmp_path, node, 32) is None
    # ...but a small mesh never asked, so it keeps reading what it always read
    assert run._depth_cache_get(tmp_path, node) == {"X": "2"}
    assert run._depth_cache_get(tmp_path, node, 4) == {"X": "2"}


def test_the_token_budget_follows_the_mesh_too(monkeypatch):
    from agent import measure, probes

    class _Run:
        @staticmethod
        def coverage_cache_get_ops_per_step(*a, **k):
            return 1000

    monkeypatch.setattr(probes, "_cc_optimize", lambda name: _Run)
    small = measure._capacity_scaled_osl(None, Path("."), "n", None, 128, chips=4)
    big = measure._capacity_scaled_osl(None, Path("."), "n", None, 128, chips=64)
    assert small is not None and big is not None
    assert int(big[0]) < int(small[0])
