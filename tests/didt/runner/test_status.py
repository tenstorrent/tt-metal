# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json
import os

import pytest

from tests.didt.runner import status
from tests.didt.runner.checks import Status
from tests.didt.runner.status import Attempt, StepState, write

RUN = "LOG_2026_11_27_09_10_bh-glx-110-a06u02_d9006726d27"
HEADER = {
    "tool": "didt_runner",
    "host": "bh-glx-110-a06u02",
    "run": RUN,
    "mode": "real",
    "commit": "d9006726d27",
    "run_dir": f"/data/x/{RUN}",
    "config": {"path": "tests/didt/runner_configs/weekly.json", "sha256": "ab"},
    "chips": [{"dev": 19, "bdf": "0000:84:00.0", "tray": 4, "asic": 4, "asic_id": "0x81caba39768f9912", "kmd": 27}],
}


def _steps() -> list[StepState]:
    hang = Attempt(
        name=None,
        env={},
        opts=[],
        status=Status.HANG,
        reason="triage x/nd/minimal/crash_triage.csv",
        details=["device 27 bdf=0000:c4:00.0 tray=3 asic=4: hung in MinimalMatmulDeviceOperation"],
        devices=[{"dev": 27, "bdf": "0000:c4:00.0", "hung": True}],
        log="x/nd/minimal/log",
        start=1.0,
        end=2.0,
    )
    throttle = Attempt("throttle", {"TT_MM_THROTTLE_PERF": "5"}, [], Status.PASS, "1 passed", [], [], "y", 3.0, 4.0)
    pending = Attempt(None, {}, [], Status.PENDING, "", [], [], "", None, None)
    return [StepState("nd:minimal", hang, [throttle]), StepState("nd:ff1", pending, [])]


def test_shape_matches_spec(tmp_path):
    path = tmp_path / "status.json"
    write(path, HEADER, _steps(), "nd:ff1")
    doc = json.loads(path.read_text())
    assert list(doc) == ["tool", "host", "run", "mode", "commit", "run_dir", "config", "chips", "current", "steps"]
    assert doc["current"] == "nd:ff1"
    step = doc["steps"][0]
    assert list(step) == ["key", "status", "reason", "details", "log", "start", "end", "devices", "fallbacks"]
    assert step["status"] == "HANG" and step["devices"][0]["dev"] == 27
    fb = step["fallbacks"][0]
    assert list(fb) == ["name", "env", "opts", "status", "reason", "details", "devices", "log", "start", "end"]
    assert fb["name"] == "throttle" and fb["status"] == "PASS" and fb["env"] == {"TT_MM_THROTTLE_PERF": "5"}
    assert doc["steps"][1] == {
        "key": "nd:ff1",
        "status": "PENDING",
        "reason": "",
        "details": [],
        "log": "",
        "start": None,
        "end": None,
        "devices": [],
        "fallbacks": [],
    }


def test_write_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    write(path, HEADER, _steps(), None)
    before = path.read_text()

    def boom(obj, f, **kwargs):
        f.write('{"tool": "didt_ru')
        raise KeyboardInterrupt

    monkeypatch.setattr(status.json, "dump", boom)
    try:
        write(path, HEADER, _steps(), "nd:ff1")
    except KeyboardInterrupt:
        pass
    else:
        pytest.fail("write swallowed the interrupt")
    assert path.read_text() == before and json.loads(before)["current"] is None
    assert os.listdir(tmp_path) == ["status.json"]


def test_status_json_readable_by_others(tmp_path):
    # mkstemp makes the file owner-only; status.json is read by others on the shared filesystem, whatever the umask
    old = os.umask(0o077)
    try:
        write(tmp_path / "status.json", HEADER, _steps(), None)
    finally:
        os.umask(old)
    assert (tmp_path / "status.json").stat().st_mode & 0o777 == 0o644
