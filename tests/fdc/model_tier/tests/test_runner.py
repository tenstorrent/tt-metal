# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json
import re
import shlex
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tests.didt.runner.chips import Chip
from tests.didt.runner.checks import Status
from tests.didt.runner.steps import REPO, TIMEOUT_RC
from tests.fdc.model_tier import fdc_model_runner as runner_mod
from tests.fdc.model_tier.config import load
from tests.fdc.model_tier.fdc_model_runner import (
    SUBTORUS_DEVICES,
    SUBTORUS_MGD,
    Load,
    UsageError,
    main,
    process_chips,
    resolve_load,
    run,
    run_dir_for,
    select,
)
from tests.fdc.model_tier.verdict import Limits, classify, fdc_lines

HERE = Path(__file__).parent
TESTDATA = HERE / "testdata"
LOGS = TESTDATA / "logs"
TRIAGE_HANG = REPO / "tests" / "didt" / "runner" / "testdata" / "crash_triage_hang.csv"
CFG = load(HERE.parent / "config.json")
CHIP_MAP = json.loads((TESTDATA / "chip_map_8x4.json").read_text())
CHIPS = sorted(
    (Chip(e["dev"], e["bdf"], e["tray"], e["asic"], e["asic_id"], e["kmd"]) for e in CHIP_MAP), key=lambda c: c.dev
)
BY_DEV = {c.dev: c for c in CHIPS}
TESTS = list(CFG.data["tests"])


def _log(name: str) -> str:
    return (LOGS / name).read_text()


def _rows(hot: dict | None = None, base: int = 1280, rows: int = 8, cols: int = 4) -> list:
    """Per-chip MoE rows: `base` each, or the counts in hot {(r, c): n} with every other chip at 0."""
    if hot is None:
        return [[r, c, base] for r in range(rows) for c in range(cols)]
    return [[r, c, hot.get((r, c), 0)] for r in range(rows) for c in range(cols)]


def _load_doc(moe, idx=None, iterations=(0,)) -> dict:
    return {"achieved": [{"iteration": i, "moe_rows": moe, **({"idx_picks": idx} if idx else {})} for i in iterations]}


def _lim(**kw) -> Limits:
    base = dict(
        mode="smoke",
        duration_s=300,
        timeout_s=1200,
        determinism_reps=3,
        pcc_min=0.965,
        hot_share_min=0.99,
        avg_max_over_mean=1.5,
        pattern="hot-chip",
        hot_mesh=[(0, 0)],
        indexer="none",
        chips=32,
    )
    return Limits(**(base | kw))


HOT_OK = _load_doc(_rows({(0, 0): 40960}))
HOT_OK_IDX = _load_doc(_rows({(0, 0): 40960}), _rows({(0, 0): 2048}))


def _classify(log="smoke_pass.txt", rc=0, csv=None, load_doc=HOT_OK, chip_map=None, **lim):
    return classify(rc, _log(log), csv, load_doc, chip_map, BY_DEV, _lim(**lim))


# --- verdicts, one per row of PLAN.md section 5 -------------------------------------------------------------------


def test_pass_hot_chip_with_pcc():
    r, devices, m = _classify()
    assert (r.status, r.reason, devices) == (Status.PASS, "5 iterations in 303.6 s", [])
    assert m == {
        "iterations": 5,
        "duration_s": 303.6,
        "pcc": 0.9991,
        "determinism_checks": 4,
        "deterministic": True,
        "load_check": {"result": "ok", "moe_hot_share": 1.0, "limit": 0.99},
    }


def test_pass_prefix_test_needs_no_pcc_line():
    text = _log("smoke_pass.txt").replace("FDC pcc value=0.9991\n", "")
    r, _, m = classify(0, text, None, HOT_OK, None, BY_DEV, _lim(pcc_min=None))
    assert r.status == Status.PASS and "pcc" not in m


def test_pass_average():
    r, _, m = _classify(load_doc=_load_doc(_rows()), pattern="average", hot_mesh=None)
    assert r.status == Status.PASS
    assert m["load_check"] == {"result": "ok", "max_over_mean": 1.0, "limit": 1.5}


def test_pass_soak_checks_iteration_0_and_last():
    doc = _load_doc(_rows({(0, 0): 40960}), iterations=(0, 12))
    soak = dict(mode="soak", duration_s=3600, timeout_s=4800, determinism_reps=0, pcc_min=None)
    r, _, m = _classify("soak_pass.txt", load_doc=doc, **soak)
    assert (r.status, m["iterations"], m["determinism_checks"]) == (Status.PASS, 13, 12)


def test_soak_without_the_last_iteration_load_fails():
    soak = dict(mode="soak", duration_s=3600, timeout_s=4800, determinism_reps=0, pcc_min=None)
    r, _, _ = _classify("soak_pass.txt", **soak)
    assert (r.status, r.reason) == (Status.FAIL, "load.json has no achieved load for iteration 12")


def test_warn_hot_share_miss():
    doc = _load_doc(_rows({(0, 0): 38000, (0, 1): 2960}))
    r, _, m = _classify(load_doc=doc)
    assert (r.status, r.reason) == (Status.WARN, "load miss: moe_hot_share 0.9277 < 0.99")
    assert m["load_check"]["result"] == "miss" and m["deterministic"] is True


def test_warn_hot_ubb_counts_every_chip_of_the_ubb():
    ubb0 = [(r, c) for r in range(4) for c in range(2)]
    doc = _load_doc(_rows({m: 5120 for m in ubb0}))
    assert _classify(load_doc=doc, pattern="hot-ubb", hot_mesh=ubb0)[0].status == Status.PASS
    assert _classify(load_doc=doc, hot_mesh=[(0, 0)])[0].status == Status.WARN


def test_warn_steered_indexer_share_miss_and_missing_picks():
    idx_miss = _rows({(0, 0): 1900, (4, 0): 148})
    r, _, m = _classify(load_doc=_load_doc(_rows({(0, 0): 40960}), idx_miss), pcc_min=None, indexer="crafted")
    assert (r.status, r.reason) == (Status.WARN, "load miss: idx_hot_share 0.9277 < 0.99")
    assert m["load_check"]["idx_hot_share"] == 0.9277
    r, _, _ = _classify(pcc_min=None, indexer="injected")
    assert (r.status, r.reason) == (Status.WARN, "load miss: no indexer picks in load.json")


def test_warn_average_miss():
    doc = _load_doc(_rows({(r, c): 2560 if (r, c) == (0, 0) else 1200 for r in range(8) for c in range(4)}))
    r, _, m = _classify(load_doc=doc, pattern="average", hot_mesh=None)
    assert (r.status, r.reason) == (Status.WARN, "load miss: max/mean 2.060 > 1.5")


def test_average_indexer_spread_is_info_only():
    idx = _rows({(r, c): 500 if (r, c) == (0, 0) else 50 for r in range(8) for c in range(4)})
    r, _, m = _classify(load_doc=_load_doc(_rows(), idx), pattern="average", hot_mesh=None, indexer="crafted")
    assert r.status == Status.PASS and m["load_check"]["idx_max_over_min"] == 10.0


def test_fail_pcc_low():
    r, _, m = _classify("smoke_pcc_low.txt")
    assert (r.status, r.reason, m["pcc"]) == (Status.FAIL, "pcc 0.9512 < 0.965", 0.9512)


def test_pass_without_pcc_line():
    text = _log("smoke_pass.txt").replace("FDC pcc value=0.9991\n", "")
    r, _, m = classify(0, text, None, HOT_OK, None, BY_DEV, _lim())
    assert r.status == Status.PASS and "pcc" not in m


def test_fail_not_bit_exact_names_the_chips():
    r, devices, m = _classify("smoke_differ.txt", chip_map=CHIP_MAP)
    assert (r.status, r.reason) == (Status.FAIL, "output differs from iteration 0 at iteration 3 (2 of 4 checks)")
    assert r.details == ["iteration 3 differs on mesh 1,2;5,3", "iteration 4 differs on mesh 1,2"]
    assert m["deterministic"] is False
    by_mesh = {tuple(e["mesh"]): e for e in CHIP_MAP}
    for d, mesh in zip(devices, [(1, 2), (5, 3)]):
        assert d["mesh"] == list(mesh) and d["bdf"] == by_mesh[mesh]["bdf"] and d["dev"] == by_mesh[mesh]["dev"]
        assert {"tray", "asic", "asic_id"} <= set(d)


def test_fail_not_bit_exact_without_chip_map_keeps_mesh_only():
    _, devices, _ = _classify("smoke_differ.txt")
    assert devices == [{"mesh": [1, 2], "differs": True}, {"mesh": [5, 3], "differs": True}]


def test_fail_exception():
    r, _, _ = _classify("smoke_exception.txt", rc=1)
    assert r.status == Status.FAIL
    assert r.reason == "TT_THROW: Out of Memory: Not enough space to allocate 1073741824 B DRAM buffer across 8 banks"


def test_fail_runner_timeout_before_duration():
    r, _, _ = _classify("runner_timeout.txt", rc=TIMEOUT_RC)
    assert (r.status, r.reason) == (Status.FAIL, "timeout after 1200 s")


@pytest.mark.parametrize("csv", [None, ""])
def test_fail_dispatch_timeout_without_triage_data(csv):
    r, devices, _ = _classify("dispatch_timeout.txt", rc=-9, csv=csv)
    assert (r.status, r.reason, devices) == (Status.FAIL, "timeout, no triage data", [])


def test_hang_only_from_a_triage_csv():
    r, devices, _ = _classify("dispatch_timeout.txt", rc=-9, csv=TRIAGE_HANG.read_text())
    assert r.status == Status.HANG
    (d,) = devices
    assert (d["dev"], d["tray"], d["asic"], d["hung"], d["op"]) == (27, 3, 4, True, "MinimalMatmulDeviceOperation")
    assert d["bdf"] == BY_DEV[27].bdf and r.details == []


def test_fail_stopped_before_duration():
    r, _, _ = _classify("smoke_short.txt")
    assert (r.status, r.reason) == (Status.FAIL, "stopped at 120.4 s of 300 s")


def test_fail_too_few_determinism_checks():
    r, _, _ = _classify("smoke_few_reps.txt")
    assert (r.status, r.reason) == (Status.FAIL, "2 determinism checks, need 3")
    text = _log("smoke_pass.txt").replace("FDC determinism n=2 result=match\n", "")
    r = classify(0, text, None, HOT_OK, None, BY_DEV, _lim())[0]
    assert (r.status, r.reason) == (Status.FAIL, "3 determinism checks for 5 iterations")


def test_fail_no_done_line():
    text = re.sub(r"^FDC done .*\n", "", _log("smoke_pass.txt"), flags=re.M)
    assert classify(0, text, None, HOT_OK, None, BY_DEV, _lim())[0].reason == "no FDC done line"


@pytest.mark.parametrize(
    "doc, reason",
    [
        (None, "no load.json"),
        ({"achieved": []}, "load.json has no achieved load for iteration 0"),
        (_load_doc(_rows(rows=4)), "load.json moe_rows has 16 chips, the stage has 32"),
    ],
)
def test_fail_broken_load_json(doc, reason):
    r, _, _ = _classify(load_doc=doc)
    assert (r.status, r.reason) == (Status.FAIL, reason)


def test_physical_target_takes_hot_mesh_from_load_json():
    doc = {"requested": {"hot_mesh": [[3, 3]]}, **_load_doc(_rows({(3, 3): 40960}))}
    assert _classify(load_doc=doc, hot_mesh=None)[0].status == Status.PASS


def test_fdc_lines_ignore_other_text():
    text = "x FDC done iterations=1 duration_s=1\nFDC done iterations=2 duration_s=3.5\n"
    assert fdc_lines(text, "done") == [{"iterations": "2", "duration_s": "3.5"}]


# --- runner: selection, load, run dir -----------------------------------------------------------------------------


def test_select_mode_adds_collect_steps():
    keys, mode = select(CFG, "smoke", set(), set())
    assert mode == "smoke" and keys == [f"{t}:collect" for t in TESTS] + [f"{t}:smoke" for t in TESTS]


def test_select_only_mixed_modes_is_custom():
    keys, mode = select(CFG, "smoke", {"glm-5.3-l6:smoke", "kimi-k3.1-l1:soak"}, set())
    assert mode == "custom"
    assert keys == ["glm-5.3-l6:collect", "kimi-k3.1-l1:collect", "glm-5.3-l6:smoke", "kimi-k3.1-l1:soak"]


def test_select_skip_and_co():
    keys, _ = select(CFG, "smoke", set(), {"glm-5.3-l7:smoke"})
    assert "glm-5.3-l7:collect" not in keys and len(keys) == 6
    keys, mode = select(CFG, "smoke", {"glm-5.3-l6:soak"}, set(), co=True)
    assert (keys, mode) == (["glm-5.3-l6:collect"], "collect")


@pytest.mark.parametrize(
    "only, skip, message",
    [
        ({"glm-5.3-l6:smok"}, set(), "unknown step keys: glm-5.3-l6:smok"),
        (set(), {f"{t}:smoke" for t in TESTS}, "no steps selected"),
    ],
)
def test_select_refuses(only, skip, message):
    with pytest.raises(UsageError, match=message):  # allow-pytest.raises: --noconftest, no expect_error fixture
        select(CFG, "smoke", only, skip)


def _args(**kw) -> Namespace:
    none = {"stage": None, "load": None, "hot_chip": None, "hot_ubb": None, "hot_asic": None, "hot_tray": None}
    return Namespace(**(none | kw))


def test_resolve_load_defaults_and_targets():
    ld = resolve_load(CFG, _args(), CHIPS)
    assert (ld.pattern, ld.stage, ld.hot_from, ld.hot_mesh) == ("average", "8x4", None, None)
    ld = resolve_load(CFG, _args(load="hot-chip"), CHIPS)
    assert (ld.hot_chip, ld.hot_mesh, ld.hot_from) == ((0, 0), [(0, 0)], "mesh")
    ld = resolve_load(CFG, _args(load="hot-ubb", hot_ubb=2), CHIPS)
    assert sorted(ld.hot_mesh) == [(r, c) for r in range(4) for c in range(2, 4)]
    ld = resolve_load(CFG, _args(load="hot-chip", hot_asic=(1, 3), stage="4x4-subtorus"), CHIPS)
    assert (ld.hot_from, ld.hot_mesh, ld.env()["FDC_HOT_ASIC"]) == ("physical", None, "1,3")
    assert ld.header() == {
        "pattern": "hot-chip",
        "stage": "4x4-subtorus",
        "sp_axis": 0,
        "placement": "e//epc -> mesh (n//4, n%4), sp_axis 0",
        "hot_from": "physical",
        "hot_asic": [1, 3],
    }


@pytest.mark.parametrize(
    "kw, message",
    [
        ({"stage": "4x4"}, "tray-half binding is not in the runner yet"),
        ({"load": "hot-chip", "hot_chip": (8, 0)}, "outside the 8x4 mesh"),
        ({"load": "hot-chip", "hot_asic": (5, 1)}, "tray 5 is out of range"),
        ({"load": "hot-chip", "hot_asic": (1, 1), "stage": "4x4-subtorus"}, "tray 1 asic 1 is not on the 4x4-subtorus"),
        ({"load": "hot-ubb", "hot_ubb": 0, "stage": "4x4-subtorus"}, "holds no whole UBB"),
        ({"hot_chip": (0, 0)}, "does not match --load average"),
    ],
)
def test_resolve_load_refuses(kw, message):
    with pytest.raises(UsageError, match=message):  # allow-pytest.raises: --noconftest, no expect_error fixture
        resolve_load(CFG, _args(**kw), CHIPS)


def test_process_chips_follow_the_visible_list_on_the_subtorus():
    assert process_chips(CHIPS, "8x4") == BY_DEV
    sub = process_chips(CHIPS, "4x4-subtorus")
    assert [c.dev for c in sub.values()] == list(SUBTORUS_DEVICES) and list(sub) == list(range(16))


def test_subtorus_copy_matches_harness():
    text = (REPO / "models/demos/deepseek_v3_d_p/tests/attn_res/model/harness.py").read_text()
    visible = re.search(r'"TT_VISIBLE_DEVICES": "([\d,]+)"', text).group(1)
    assert tuple(int(d) for d in visible.split(",")) == SUBTORUS_DEVICES
    assert Path(SUBTORUS_MGD).name in text and (REPO / SUBTORUS_MGD).is_file()


class _Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 24, 13, 5, tzinfo=timezone.utc).astimezone(tz)


def test_run_dir_is_utc_and_unique(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_mod, "host", lambda: "bh-glx-x")
    monkeypatch.setattr(runner_mod, "repo_commit", lambda: "abc")
    monkeypatch.setattr(runner_mod, "datetime", _Clock)
    a, b = run_dir_for(tmp_path), run_dir_for(tmp_path)
    assert (a.name, b.name) == ("LOG_2026_12_24_13_05_bh-glx-x_abc", "LOG_2026_12_24_13_05_bh-glx-x_abc_2")


# --- runner: whole runs with a fake shell -------------------------------------------------------------------------


class FakeShell:
    """Stands in for steps.sh: collect, reset and pytest commands write what a real run would leave."""

    def __init__(self, missing=(), reset_rc=0, step_log="smoke_pass.txt", raise_on=None, load_doc=HOT_OK_IDX):
        self.missing, self.reset_rc, self.step_log, self.raise_on, self.load_doc = (
            missing,
            reset_rc,
            step_log,
            raise_on,
            load_doc,
        )
        self.calls = []

    def __call__(self, cmd, log, env, cwd, timeout):
        self.calls.append({"cmd": cmd, "env": env, "timeout": timeout})
        log.parent.mkdir(parents=True, exist_ok=True)
        if cmd.startswith("pytest --collect-only"):
            ids = shlex.split(cmd)[5:]
            gone = [i for i in ids if any(m in i for m in self.missing)]
            if gone:
                log.write_text("".join(f"ERROR: not found: /repo/{i}\n" for i in gone))
            else:
                log.write_text("\n".join(ids) + f"\n\n{len(ids)} tests collected in 1.0s\n")
            return 4 if gone else 0
        if cmd.startswith("tt-smi"):
            log.write_text("reset\n")
            return self.reset_rc
        if self.raise_on and self.raise_on in cmd:
            raise KeyboardInterrupt("SIGTERM")
        log.write_text(_log(self.step_log))
        out = Path(env["FDC_OUT"])
        (out / "load.json").write_text(json.dumps(self.load_doc))
        (out / "chip_map.json").write_text(json.dumps(CHIP_MAP))
        return 0


def _status(run_dir: Path) -> dict:
    return json.loads((run_dir / "status.json").read_text())


def _run(tmp_path, shell, mode="smoke", only=(), ld=None, co=False):
    keys, m = select(CFG, mode, set(only), set(), co)
    ld = ld or Load("hot-chip", "8x4", 2.0, 1234, hot_chip=(0, 0), hot_from="mesh", hot_mesh=[(0, 0)])
    rc = run(CFG, tmp_path, CHIPS, ld, keys, m, shell=shell, snap=lambda: CHIPS)
    return rc, _status(tmp_path)


def test_smoke_run_all_pass(tmp_path):
    shell = FakeShell()
    rc, st = _run(tmp_path, shell)
    steps = {s["key"]: s for s in st["steps"]}
    assert rc == 0 and st["tool"] == "fdc_model_runner" and st["mode"] == "smoke" and st["current"] is None
    assert st["load"]["hot_mesh"] == [[0, 0]] and len(st["chips"]) == 32
    assert [steps[f"{t}:smoke"]["status"] for t in TESTS] == ["PASS"] * 4
    assert [steps[f"{t}:collect"]["status"] for t in TESTS] == ["PASS"] * 4
    assert {steps[f"{t}:soak"]["reason"] for t in TESTS} == {"by user"}
    assert steps["kimi-k3.1-l1:smoke"]["metrics"]["pcc"] == 0.9991
    assert "pcc" not in steps["glm-5.3-l6:smoke"]["metrics"]
    assert steps["glm-5.3-l6:smoke"]["fallbacks"] == []
    assert json.loads((tmp_path / "kimi-k3.1-l1_collect" / "load_plan.json").read_text())["hot_mesh"] == [[0, 0]]
    assert not list(tmp_path.glob(".status.*"))


def test_step_env_and_command(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "5")
    shell = FakeShell()
    _run(tmp_path, shell, only={"glm-5.3-l6:smoke"})
    (call,) = [c for c in shell.calls if c["cmd"].startswith("pytest '")]
    assert call["cmd"] == "pytest 'tests/fdc/model_tier/test_fdc_model_layers.py::test_fdc_layer[blackhole-glm-5.3-l6]'"
    env = call["env"]
    assert "TT_VISIBLE_DEVICES" not in env and env["TT_METAL_OPERATION_TIMEOUT_SECONDS"] == "300"
    assert "tt-triage.py" in env["TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE"]
    want = {
        "FDC_MODE": "smoke",
        "FDC_DURATION_S": "300",
        "FDC_DETERMINISM_REPS": "3",
        "FDC_LOAD": "hot-chip",
        "FDC_HOT_CHIP": "0,0",
        "FDC_HOT_BIAS": "2",
        "FDC_SEED": "1234",
        "FDC_STAGE": "8x4",
        "FDC_PREFIX_TOKENS": "527360",
        "FDC_KV_CACHE_ROWS": "532480",
        "FDC_INDEXER": "crafted",
        "FDC_OUT": str(tmp_path / "glm-5.3-l6_smoke"),
    }
    assert {k: env[k] for k in want} == want and "FDC_PROGRESS_S" not in env
    assert call["timeout"] == 1200


def test_subtorus_step_env(tmp_path):
    shell = FakeShell()
    ld = Load("average", "4x4-subtorus", 2.0, 1234)
    _run(tmp_path, shell, only={"kimi-k3.1-l1:smoke"}, ld=ld)
    (call,) = [c for c in shell.calls if c["cmd"].startswith("pytest '")]
    assert call["env"]["TT_VISIBLE_DEVICES"] == ",".join(map(str, SUBTORUS_DEVICES))
    assert call["env"]["TT_MESH_GRAPH_DESC_PATH"] == str(REPO / SUBTORUS_MGD)


def test_collect_failure_skips_only_that_test(tmp_path):
    rc, st = _run(tmp_path, FakeShell(missing=("glm-5.3-l7",)))
    steps = {s["key"]: s for s in st["steps"]}
    assert rc == 1
    assert (steps["glm-5.3-l7:collect"]["status"], steps["glm-5.3-l7:collect"]["reason"]) == ("FAIL", "collect failure")
    assert (steps["glm-5.3-l7:smoke"]["status"], steps["glm-5.3-l7:smoke"]["reason"]) == ("SKIP", "collect failed")
    assert [steps[f"{t}:smoke"]["status"] for t in TESTS if t != "glm-5.3-l7"] == ["PASS"] * 3


def test_co_opens_no_device(tmp_path):
    shell = FakeShell()
    rc, st = _run(tmp_path, shell, co=True)
    assert rc == 0 and st["mode"] == "collect"
    assert all(c["cmd"].startswith("pytest --collect-only") for c in shell.calls)
    assert sorted(p.parent.name for p in tmp_path.glob("*/load_plan.json")) == [f"{t}_collect" for t in sorted(TESTS)]


def test_reset_failure_fails_the_step_and_the_run_goes_on(tmp_path):
    rc, st = _run(tmp_path, FakeShell(reset_rc=1), only={"glm-5.3-l6:smoke", "kimi-k3.1-l1:smoke"})
    steps = {s["key"]: s for s in st["steps"]}
    assert rc == 1
    for k in ("glm-5.3-l6:smoke", "kimi-k3.1-l1:smoke"):
        assert (steps[k]["status"], steps[k]["reason"]) == ("FAIL", "reset failed 3x: tt-smi -glx_reset_auto")
        assert steps[k]["log"].endswith("reset.retry3.log")


def test_warn_alone_exits_0(tmp_path):
    rc, st = _run(
        tmp_path, FakeShell(load_doc=_load_doc(_rows({(0, 0): 30000, (1, 1): 10960}))), only={"kimi-k3.1-l1:smoke"}
    )
    assert rc == 0 and {s["key"]: s["status"] for s in st["steps"]}["kimi-k3.1-l1:smoke"] == "WARN"


def test_interrupt_marks_the_step_and_saves(tmp_path):
    with pytest.raises(KeyboardInterrupt):  # allow-pytest.raises: --noconftest, no expect_error fixture
        _run(tmp_path, FakeShell(raise_on="glm-5.3-l7"))
    steps = {s["key"]: s for s in _status(tmp_path)["steps"]}
    assert (steps["glm-5.3-l7:smoke"]["status"], steps["glm-5.3-l7:smoke"]["reason"]) == ("FAIL", "interrupted")
    assert steps["kimi-k3.1-l1:smoke"]["status"] == "PENDING" and _status(tmp_path)["current"] is None


# --- main: exit 2 before any device work ----------------------------------------------------------------------------


def test_list(capsys):
    assert main(["--list"]) == 0
    assert len(re.findall(r"^\S+:(collect|smoke|soak)$", capsys.readouterr().out, re.M)) == 12


@pytest.mark.parametrize(
    "argv, chips, message",
    [
        (["--only", "nope:smoke"], CHIPS, "unknown step keys"),
        ([], [], "0 chips"),
        ([], CHIPS[:31], "31 chips"),
        (["--stage", "4x4"], CHIPS, "tray-half binding"),
        (["--load", "hot-chip", "--hot-asic", "1,1", "--stage", "4x4-subtorus"], CHIPS, "not on the 4x4-subtorus"),
    ],
)
def test_main_exit_2(argv, chips, message, capsys, tmp_path):
    assert main(argv + ["--out", str(tmp_path)], snap=lambda: chips) == 2
    assert message in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_main_bad_config(tmp_path, capsys):
    bad = tmp_path / "c.json"
    bad.write_text("{}")
    assert main(["--config", str(bad)]) == 2
    assert "config:" in capsys.readouterr().err
