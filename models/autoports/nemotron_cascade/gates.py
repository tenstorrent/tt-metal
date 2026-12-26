# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the seven release comparisons from a single set of committed snapshots."""

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from .evals.score import score
from .results import table
from .roofline import DRAM, SPEC, decode, observed_storage
from .serving.settings import compare
from .serving.summary import report
from .stages import read

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text())


def revision(snapshot):
    with (snapshot / "job.log").open("rb") as stream:
        rev = stream.readline().split()[0].decode()
        stream.seek(max(0, stream.seek(0, 2) - 1024))
        end = stream.read().splitlines()[-1]
    if not re.fullmatch("[0-9a-f]{40}", rev) or not end.startswith(b"exit 0 elapsed "):
        raise ValueError(f"Snapshot lacks a clean exit or a full revision: {snapshot}")
    return rev


def phase(snapshot, name):
    with (snapshot / "validation.jsonl").open() as stream:
        a, b = [e for e in map(json.loads, stream) if e["test"] == name]
    assert a["status"] is None and b["status"] == 0
    for key in ("host", "steps"):
        assert b[key] - a[key] == b["test_" + key]
    return b


def api(snapshot):
    result = load(snapshot / "api" / "parameter_report_vllm_chat_completions.json")
    assert result["model_name"] == "nemotron-cascade-3" and result["task_name"] == "vllm_chat_completions"
    tests = [t for group in result["results"].values() for t in group]
    assert len(tests) == len(set(t["test_id"] for t in tests)) == 22
    passed = sum(t["status"] == "passed" for t in tests)
    if passed == 22:
        phase(snapshot, "api")
        assert re.search(r"^22 passed in ", (snapshot / "api.log").read_text(), re.M)
    return passed


def dram(snapshot):
    target = SPEC["dram_util_target"]
    events = list(read(snapshot / "job.log"))
    (config,) = [row for row in events if "storage" in row]
    (row,) = [
        e
        for e in events
        if e.get("real_prefix") and e["batch"] == target["batch"] and e["context"] == target["context"]
    ]
    traffic = decode(row["batch"], row["context"], row["unions"][0], **config["storage"])
    assert row["bytes"] == traffic and row["ms"] == statistics.median(row["samples"])
    util = sum(traffic.values()) * 1000 / DRAM / row["ms"]
    assert math.isclose(util, row["util"])
    return util, config["storage"], config["mhz"]


def served(path, storage, mhz):
    run = phase(path.parent, path.stem)
    with path.open() as f:
        rows = [row for row in map(json.loads, f) if "steps" in row]
    assert all(r["model"] == "nemotron-cascade-3" for r in rows)
    assert run["test_steps"] == sum(r["steps"] for r in rows)
    assert run["test_host"] == sum(r["host"] for r in rows)
    return next(report(path, storage, mhz))


def validate_suite(path):
    ev = HERE / "evals"
    tasks = load(ev / "tasks.json")
    run = load(path / "run.json")
    assert run["server_git"] == revision(path.parent)
    assert run["selection_sha256"] == hashlib.sha256((ev / "tasks.json").read_bytes()).hexdigest()
    assert run["model"] == "nemotron-cascade-3" and run["thinking"] == "server default"
    for key, value in SPEC["card_sampling"].items():
        assert run[key] == value
    name = run["suite"]
    assert name == path.name
    if name.startswith("gpqa"):
        rows = load(ev / "gpqa_ids.json")["rows"]
        gp = tasks["gpqa"]
        order = gp["long_rows"] if name == "gpqa198" else [r["row"] for r in gp["short"]]
        assert run["revision"] == gp["revision"]
        assert run["tasks"] == [rows[i]["id"] for i in order]
        assert run["prompt_hashes"] == [rows[i]["prompt_sha256"] for i in order]
    elif name.startswith("swe"):
        assert run["tasks"] == tasks["swe"]["long" if name == "swe30" else "short"]
    else:
        assert name == "terminal" and run["tasks"] == tasks[name]["long"]
    audit = name.startswith("swe")
    verdicts = load(path / "audit.json") if audit else {}
    data = score(path, verdicts)
    if data != load(path / ("audited_score.json" if audit else "score.json")):
        raise ValueError(f"Saved score disagrees with the task records for {name}")
    return data["audited"]


def main(args):
    rev = revision(args.api)
    jobs = [args.physical, args.served.parent, args.gpqa.parent, args.swe.parent, args.terminal.parent]
    if any(revision(folder) != rev for folder in jobs):
        raise ValueError("The gate snapshots span different server commits")
    compare([args.api, *jobs[1:]])
    rows = []

    def gate(label, needed, measured, met):
        rows.append((label, needed, measured, "Met" if met else "Missed", rev[:11]))

    count = api(args.api)
    gate("API parameter tests", "22/22", f"{count}/22", count == 22)
    util, storage, mhz = dram(args.physical)
    for folder in [args.api, *jobs]:
        if observed_storage(folder) != storage:
            raise ValueError(f"Loaded weight formats disagree with the physical measurement in {folder}")
    target = SPEC["dram_util_target"]
    gate(
        f'DRAM B{target["batch"]} at {target["context"]}',
        f'≥{target["util"]:.0%}',
        f"{util:.3%}",
        util >= target["util"],
    )
    client = served(args.served, storage, mhz)
    gate(
        "128/128 single-user decode", "≥174 tokens/s", f'{client["tps_per_user"]:.3f} tokens/s', client["spec_tps_met"]
    )
    gate("128/128 first token", "≤56 ms", f'{client["ttft_ms"]:.3f} ms', client["spec_ttft_met"])
    for path, key, label in [
        (args.gpqa, "gpqa198", "GPQA Diamond"),
        (args.swe, "swe30", "SWE-bench Pro V1"),
        (args.terminal, "terminal", "Terminal-Bench 2.1"),
    ]:
        assert path.name == key
        rule = SPEC["gates"][label]
        n = rule["tasks"]
        result = validate_suite(path)
        assert result["total"] == n
        required = int(re.fullmatch(r"at least (\d+)", rule["pass"])[1])
        k = result["passed"]
        gate(label, f"≥{required}/{n}", f"{k}/{n}", k >= required)
    table(["Gate", "Needed", "Measured", "Status", "Commit"], rows)
    if any(r[3] == "Missed" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("api", "physical", "served", "gpqa", "swe", "terminal"):
        parser.add_argument("--" + flag, type=Path, required=True)
    main(parser.parse_args())
