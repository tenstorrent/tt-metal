# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Emit JSONL layout sensitivities. See uncertainty.md for assumptions and interpretation."""

import argparse
import json
import sys
from collections.abc import Iterator
from dataclasses import replace

from models.demos.deepseek_v3_d_p.analysis.dsv41 import layouts, requests, residuals
from models.demos.deepseek_v3_d_p.analysis.dsv41.reference import Layer, stage_ns


def _service(layers: list[Layer], mode: str, fit: dict[str, float] | None) -> float:
    if fit is not None:
        # Historical residuals include unknown losses. Never also charge contention or grant prefetch.
        return sum(
            cost.ideal_ns * fit.get(key, 1.0)
            for layer in layers
            for key, work in layer.items()
            if (cost := work.bounds()) is not None
        )
    if mode.startswith("contended"):
        layers = [
            {key: replace(w, fabric_bytes=2 * w.fabric_bytes) if w.fabric_bytes else w for key, w in layer.items()}
            for layer in layers
        ]
    elif mode == "balanced_head":
        layers = [layer.copy() for layer in layers]
        for layer in layers:
            if head := layer.get("moe_head"):
                layer["moe_head"] = replace(head, fabric_bytes=head.fabric_bytes // 2)
    return stage_ns(layers, overlap=mode.endswith("prefetch"))


def _timing(runs: list[layouts.Scenario], mode: str, fit: dict[str, float] | None) -> dict:
    stages = [[_service(s.layers, mode, fit) / 1e6 for s in run.stages] for run in runs]
    # Boundary relay is fabric limited (4 payloads at 50 B/ns vs 2 at 512 B/ns).
    handoff = sum(run.handoff_ns for run in runs) * (2 if mode.startswith("contended") else 1) / 1e6
    first = sum(map(sum, stages)) + handoff
    return dict(
        stage_ms=stages,
        handoff_ms=handoff,
        first_ms=first,
        interval_ms=max(stages[0]) + handoff if len(runs) == 1 else first,
    )


def comparison(primary: dict, repeat: dict) -> Iterator[dict]:
    """Compare each placement against the fastest admitted alternative for each metric."""
    modes = dict.fromkeys(("serial", "prefetch", "contended", "contended_prefetch", "balanced_head"))
    cases = {
        "resumed": [dict(tokens=5120, prefix=131072, lanes=1, slots=2)],
        "packed": [dict(tokens=2048, prefix=131072, lanes=4, slots=8)],
        "packed_deep": [dict(tokens=2048, prefix=1024000, lanes=4, slots=8)],
        "mixed": [chunk.scenario_inputs() for chunk in requests.examples()["mixed"]],
    }
    for case, chunks in cases.items():
        history = 1024000 if case == "packed_deep" else 131072
        modes.update(ra1=residuals.factors(primary, history), ra3=residuals.factors(repeat, history))
        rows = []
        for cut in (None, 8, 10, 14):
            devices = 16 if cut else 32
            for tp in (1, 2, 4, 8) if cut else (None, 1, 2, 4, 8):
                row = dict(case=case, cut=cut, tp=tp, sp=devices // tp if tp else None, ep=devices)
                if (tp or 1) * chunks[0]["lanes"] > devices:
                    yield dict(row, rejected="TP group crosses packed lanes")
                    continue
                runs = [layouts.scenario(**chunk, cut=cut, tp=tp) for chunk in chunks]
                rows.append((dict(row, unsupported=sorted({gap for run in runs for gap in run.unsupported})), runs))
        for mode, fit in modes.items():
            results = [dict(row, mode=mode, **_timing(runs, mode, fit)) for row, runs in rows]
            for result in results:
                for metric in ("first_ms", "interval_ms"):
                    other = min(r[metric] for r in results if r is not result)
                    result["margin_" + metric] = other - result[metric]
                yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repeat", type=argparse.FileType("r"))
    args = parser.parse_args()
    for record in comparison(json.load(sys.stdin), json.load(args.repeat)):
        print(json.dumps(record))
