# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Summarize completed trace benchmark logs and retain samples for review."""
import json
import re
import sys
from pathlib import Path

import numpy as np


def summarize(path: Path) -> dict:
    log = path.read_text()
    assert "SAFE_PYTEST_RESULT: PASS" in log and "wrapper_rc=0" in log and "1 passed" in log
    revision = log.splitlines()[0]
    assert re.fullmatch("[0-9a-f]{40}", revision)
    data = [
        json.JSONDecoder().raw_decode(line.split("ENGRAM51 ", 1)[1])[0]
        for line in log.splitlines()
        if 'ENGRAM51 {"kind":' in line
    ]
    setup = [x for x in data if x["kind"] == "setup"]
    assert len(setup) == 2
    model = json.loads((Path(__file__).parent / "results/model.json").read_text())
    result = {}
    for x in data:
        if x["kind"] != "trace_compare":
            continue
        method = x["method"]
        probe = x["unit"] == "cycles"
        key = f"{method}_{x['stage']}_{x['batch']}"
        assert key not in result
        record = result[key] = {}
        for mode in ("eager", "trace"):
            a = np.asarray(x["samples"][mode])
            summary = record[mode] = {}
            if probe:
                assert a.shape == (12, 32, 5)
                stages = a[np.arange(len(a)), a.sum(axis=2).argmax(axis=1)] / 1350
                times = stages.sum(axis=1)
                bounds = x.get("boundaries", {}).get(mode)
                if bounds:
                    intervals = np.asarray(bounds) / 1350
                    assert intervals.shape == (12, 2)
                    assert (intervals.sum(axis=1) <= stages[:, 2]).all()
                    summary["mean_request_us"], summary["mean_overlap_window_us"] = (
                        intervals.mean(axis=0).round(3).tolist()
                    )
                summary["mean_critical_stages_us"] = stages.mean(axis=0).round(3).tolist()
                # The second wave adds a 64-byte completion for every peer.
                if method == "direct_balanced":
                    traffic = json.loads((Path(__file__).parent / "results/link_traffic.json").read_text())
                    floor_us = traffic["peak_link_B"] / 25000
                elif method in ("direct64", "direct96", "direct_dual", "direct_pipeline", "direct_flow", "direct_fast"):
                    traffic = json.loads((Path(__file__).parent / "results/pipeline_traffic.json").read_text())
                    floor_us = traffic["responses"]["peak_directed_link_B"] / 25000
                else:
                    floor_us = model["direct48" if method.startswith("direct") else method]["return_link_floor_us"]
                summary["link_pct"] = round(100 * floor_us / np.median(times), 3)
                summary["link_exchange_pct"] = round(100 * floor_us / np.median(stages[:, 2]), 3)
            else:
                assert a.shape == (30,) and x["unit"] == "us"
                times = a
            summary["p10_p50_p90_us"] = np.percentile(times, [10, 50, 90]).round(3).tolist()
            summary["samples_us"] = times.round(3).tolist()
    methods = [item["name"] for item in data if item["kind"] == "method"]
    assert methods and len(set(methods)) == len(methods)
    assert len(result) == len(methods) * (1 if probe else 4)
    return dict(revision=revision, setup=setup, probe=probe, measurements=result)


if __name__ == "__main__":
    print(json.dumps({p.stem: summarize(p) for p in map(Path, sys.argv[1:])}, indent=2))
