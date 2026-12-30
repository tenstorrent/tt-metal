# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time and report GLM-5.4 two-bank roles for MLA and TransformerBlock benchmarks."""

from models.common.ci_failure import PerfGateFailure, assert_perf_gate
from models.demos.deepseek_v3_d_p.tests.measure.gate import gate
from models.demos.deepseek_v3_d_p.tests.measure.report import report_timings
from models.demos.deepseek_v3_d_p.tests.measure.trace import measure_host


def measure_roles(case, roles, *, transformer_block=False, batches=1):
    """Prepare each role immediately before timing it. The roles share the same two bank A buffers."""
    measured = {}
    for role in roles:
        prepare, step = case.role_steps(role, transformer_block=transformer_block)
        runs = [
            measure_host(case.mesh, step, prepare=prepare, attach=case.attach, detach=case.detach)
            for _ in range(batches)
        ]
        # The gate takes the minimum within each batch. Keep the middle batch per mode,
        # including its raw samples, and the worst per-device PCC across all batches.
        eager, traced, pcc = zip(*runs)
        if batches > 1:
            print(f"{role} batch minima (ms), untraced {list(map(min, eager))}, traced {list(map(min, traced))}")
        measured[role] = sorted(eager, key=min)[batches // 2], sorted(traced, key=min)[batches // 2], min(pcc)
    return measured


def report_roles(measured, *, names, box, scenario, targets, margins, metadata, weights, distinct_rows):
    """Emit the two-bank role metrics before combining their timing verdicts."""
    role_results = []
    for role, (untraced, traced, pcc) in measured.items():
        metric = names[role]
        label = f"{metric} two-bank {box} {scenario}"
        results = report_timings(
            label,
            key=(metric, box, scenario),
            samples={"untraced": untraced, "traced": traced},
            targets=targets,
            margins=margins,
            metadata={
                **metadata,
                "role": role,
                "weights": weights[role],
                **distinct_rows[role],
                "trace_pcc": pcc,
            },
        )
        role_results.append((label, results, pcc))
    gate_roles(role_results)


def gate_roles(roles):
    """Report all timing misses as one deterministic failure. Propagate correctness and runtime errors."""
    timing_failures = []
    for label, results, trace_pcc in roles:
        try:
            gate(label, results, trace_pcc=trace_pcc)
        except PerfGateFailure as error:
            timing_failures.append(str(error))
    assert_perf_gate(not timing_failures, "\n".join(timing_failures))
