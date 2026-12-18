# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Export only numerical results. Reject incomplete runs and inconsistent tensor digests."""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def parse(path: Path) -> dict:
    text = path.read_text()
    rev = text.splitlines()[0]
    assert re.fullmatch("[0-9a-f]{40}", rev)
    assert "SAFE_PYTEST_RESULT: PASS" in text and text.strip().endswith("wrapper_rc=0")
    # The Tracy wrapper may report PASS on a failed pytest process.
    assert re.search(r"\b1 passed\b", text) and not re.search(r"^FAILED|\b[1-9]\d* failed\b", text, re.M)
    data = dict(revision=rev, upload_s={}, methods={})
    # The initial harness produced invalid FP32 correlations on large vectors.
    # Retain only its digests and timings, then compare its hashes with FP64-verified runs.
    old = rev.startswith("ad236c5f921")
    if old:
        data["projection_scores"] = "discarded FP32 reduction, check digests against FP64 runs"
    method = "baseline"
    for line in text.splitlines():
        if "ENGRAM51 {" not in line:
            continue
        event = json.loads(line.split("ENGRAM51 ")[-1])
        kind = event["kind"]
        if kind == "setup":
            if "fixture" in event:
                data["fixture"] = event["fixture"]
            data["upload_s"][str(event["layer"])] = event["upload_s"]
            continue
        if kind == "method":
            method = event["name"]
            continue
        m = data["methods"].setdefault(method, dict(digests={}, timing_ms={}, projections={}, checks=0))
        if kind == "rows" or kind == "projection":
            key = event.get("case", kind) + str(event["layer"])
            assert m["digests"].setdefault(key, event["sha256"]) == event["sha256"]
            m["checks"] += 1
        if kind == "rows":
            assert event["mismatches"] == 0
        elif kind == "projection" and not old:
            assert 0.999 <= event["pcc"] <= 1.0 + 1e-12 and event["relative_l2"] <= 0.02
            m["projections"][str(event["layer"])] = [event["pcc"], event["relative_l2"]]
        elif kind == "timing":
            m["timing_ms"][event["stage"]] = event["ms"]
        elif kind == "verified":
            m["configuration"] = {k: v for k, v in event.items() if k != "kind"}
        elif kind == "cycles":
            m.setdefault("cycles_by_chip", []).append(event["chips"])
    assert len(data["upload_s"]) == 2 and data["methods"]
    for name, m in data["methods"].items():
        assert m["checks"] == 14 and len(m["digests"]) == 10 and len(m["timing_ms"]) == 4
        assert old or len(m["projections"]) == 2
        for stage, x in m["timing_ms"].items():
            assert np.isfinite(x).all() and min(x) > 0
            print(path.name, name, stage, len(x), np.percentile(x, [10, 50, 90]).round(5), "ms")
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    results = {p.stem: parse(p) for p in args.logs}
    signatures = [m["digests"] for run in results.values() for m in run["methods"].values()]
    assert all(s == signatures[0] for s in signatures)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
