# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Device service sensitivities for 41 calls. See scaling.md for transfer assumptions."""

import json
from collections.abc import Iterator
from dataclasses import replace

from models.demos.deepseek_v3_d_p.analysis.dsv41 import attention, experts, layouts


def _estimate(run: layouts.Scenario, times: dict[str, float]) -> dict:
    # Serial stages only. Retain the model's handoff and pipeline semantics.
    stages = []
    cohort = dict.fromkeys(times, 0.0)
    index = 0
    for stage in run.stages:
        delta = 0.0
        for layer in stage.layers:
            for name, ns in times.items():
                if name not in layer or (name == "sdpa" and index < 2):
                    continue
                ideal = layer[name].bounds().ideal_ns
                cost = max(ideal, ns)
                cohort[name] += cost / 1e6
                delta += cost - ideal
            index += 1
        stages.append(replace(stage, ns=stage.ns + delta))
    scaled = replace(run, stages=tuple(stages))
    return dict(
        cohort_ms=cohort,
        stage_ms=[s.ns / 1e6 for s in stages],
        latency_ms=scaled.latency_ns / 1e6,
        interval_ms=scaled.interval_ns / 1e6,
    )


def scaling(tokens: int, prefix: int, *, lanes: int = 1) -> Iterator[dict]:
    """Compare all placements for a chunk, reserving two sets of independent slots."""
    for cut in (None, 8, 10, 14):
        devices = 16 if cut else 32
        for tp in (None, 1, 2, 4, 8) if cut is None else (1, 2, 4, 8):
            row = dict(
                tokens=tokens, prefix=prefix, lanes=lanes, cut=cut, tp=tp, sp=devices // tp if tp else None, ep=devices
            )
            if (tp or 1) * lanes > devices:
                yield dict(row, rejected="TP group crosses packed lanes")
                continue
            run = layouts.scenario(tokens, prefix, lanes=lanes, tp=tp, cut=cut, slots=2 * lanes)
            rows = tokens * lanes // devices
            skew = experts.traffic_skew(lanes, prefix)
            routed = experts.routed_ns(rows, devices, skew)
            cluster = attention.times_ns(tokens, prefix, lanes=lanes, tp=tp, cut=cut)
            staged = attention.times_ns(tokens, prefix, lanes=lanes, tp=tp, cut=cut, staged=True)
            held = attention.times_ns(tokens, prefix, lanes=lanes, tp=1, cut=cut)
            cluster["routed_experts_combine"] = routed
            yield dict(
                row,
                unsupported=run.unsupported,
                handoff_ms=run.handoff_ns / 1e6,
                skew=skew,
                baseline=_estimate(run, dict.fromkeys(cluster, 0.0)),
                cluster=_estimate(run, cluster),
                staged=_estimate(run, dict(staged, routed_experts_combine=routed)),
                balanced=_estimate(run, dict(cluster, routed_experts_combine=experts.routed_ns(rows, devices))),
                held=_estimate(run, dict(cluster, sdpa=held["sdpa"])),
            )


if __name__ == "__main__":
    for tokens, lanes in ((5120, 1), (2048, 4)):
        for prefix in (131072, 1024000):
            for result in scaling(tokens, prefix, lanes=lanes):
                print(json.dumps(result))
