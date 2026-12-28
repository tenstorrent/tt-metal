# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Report host timing samples using the same targets and margins as the performance gate."""

from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN, MODES, band_failure
from models.demos.deepseek_v3_d_p.utils.prefill_summary_utils import emit_perf_metrics


def report_timings(label, *, key, samples, targets, margins, metadata, run_name=None, mode_metrics=None):
    """Emit one record per mode and return the gate inputs. The key is (case, box, scenario)."""
    case, box, scenario = key
    if run_name is None:
        run_name = f"{case.replace('-', '_')}_{box.lower()}_{scenario}"
    results = {}
    for mode in MODES:
        values = samples[mode]
        measured = min(values)
        target = targets.get((*key, mode))
        margin = margins.get((*key, mode), MARGIN[mode])
        results[mode] = (values, measured, target, margin)
        record = {
            **metadata,
            "box": box,
            "scenario": scenario,
            "mode": mode,
            "samples_ms": values,
            "measured_ms": measured,
            "target_ms": target,
            "margin_pct": margin * 100.0,
            "within_band": target is not None and band_failure(mode, measured, target, margin) is None,
            "gated": target is not None,
        }
        if mode_metrics is not None:
            record.update(mode_metrics(mode, measured))
        emit_perf_metrics(f"{run_name}_{mode}", f"{label} ({mode})", record)
    return results
