# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline regressions for the experimental verdicts."""

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

# The experiment drivers are standalone scripts that import their siblings.
with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parent))
    import run_single_host
    from fabric_census import COUNTERS, link_changes, lock_owner_records
    from fabric_rerun_experiment import passed_ranks


def test_umd_owner_record_requires_matching_layout(tmp_path):
    known = tmp_path / "known"
    unknown = tmp_path / "unknown"
    known.write_bytes(bytes(40) + struct.pack("@Qii", 0x5454554D444D5458, 7, 5))
    unknown.write_bytes(bytes(56))
    assert lock_owner_records([known, unknown]) == {"known": {"tid": 7, "pid": 5}, "unknown": None}


def test_missing_endpoints_and_required_counters():
    link = dict.fromkeys(COUNTERS, 0) | {"Link": "Up", "RX Link Up": "Up", "Port Status": "Up"}
    before = {"port": link}
    assert not link_changes(before, before)["issues"]
    assert link_changes(before, {})["issues"]
    assert link_changes({}, {})["issues"]
    for changed in ({"Link": "Down"}, {"Retrain Count": 1}, {"CRC Errors": None}, {"Uncorr CW": 1}):
        assert link_changes(before, {"port": link | changed})["issues"]
    change = link_changes(before, {"port": link | {"RXQ Drops": 2, "TXQ Resends": None}})
    assert not change["issues"]
    assert change["deltas"]["port"]["RXQ Drops"] == 2
    assert change["unavailable"] == ["port: TXQ Resends"]


def test_rank_success_requires_distinct_ranks_and_executed_traffic():
    case = {"rank_success": "All tests completed successfully", "require_traffic_count": True}
    rank0 = "[1,0]<stdout>: Tests: 1 executed, 0 failed\n[1,0]<stdout>: All tests completed successfully\n"
    rank1 = rank0.replace("[1,0]", "[1,1]")
    assert passed_ranks(rank0 * 2, case) == {0}
    assert passed_ranks(rank0 + rank1.replace("1 executed", "0 executed"), case) == {0}
    assert passed_ranks(rank0 + rank1, case) == {0, 1}


def test_failed_rerun_keeps_final_census_and_stops(tmp_path, monkeypatch):
    output = tmp_path / "results"
    checkpoints = []
    link = dict.fromkeys(COUNTERS, 0) | {"Link": "Up", "RX Link Up": "Up", "Port Status": "Up"}

    def sample(folder, name):
        checkpoints.append(name)
        return {"visible_device_holders": [], "links": {"port": link}, "shm": []}

    def workload(command, log, timeout):
        if log.stem == "rerun":
            raise subprocess.CalledProcessError(1, command)
        (log.parent / "run.json").write_text('{"open_s": 1.0, "close_s": 0.1}')

    monkeypatch.setattr(run_single_host, "snapshot", sample)
    monkeypatch.setattr(run_single_host, "run_logged", workload)
    monkeypatch.setattr(sys, "argv", ["run_single_host", "idle", str(output), "--pairs", "2"])
    with pytest.raises(subprocess.CalledProcessError):
        run_single_host.main()
    pairs = json.loads((output / "summary.json").read_text())["pairs"]
    assert checkpoints == ["C0", "C1", "C2"]
    assert len(pairs) == 1 and pairs[0]["r5"] is False and pairs[0]["r6"] is None
    assert not (output / "pair-002").exists()
