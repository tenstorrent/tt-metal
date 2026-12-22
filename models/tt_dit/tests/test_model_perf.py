# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every perf spec under models/tt_dit/perf_specs/, run through the perf harness.

One test per config folder (`<model>/<case>/<machine>/test_config.json`) and one per reference
subfolder (`.../vs_<name>/reference_config.json` + `reference_perf_spec.json`). Select with -k on the
id, which is `<model>/<case>/<machine>[/vs_<name>]`:

    pytest models/tt_dit/tests/test_model_perf.py -k "wan2_2 and wh-galaxy-4x8"

The harness opens the config's `machine_spec.mesh_shape` with the runner's device parameters and
closes it before the metrics, as the command line does; the `mesh_device` fixture is not used, because
the device VBench scorer needs the chips for a mesh of its own. On a multi-host run the scored metrics
are left pending and the test passes on everything else; score them afterwards with
`python -m models.tt_dit.tools.model_perf --score_run <dir>`. References are read from the cache; CI never
reruns them, so they must be there (see TT_DIT_TEST_GOLDEN_CACHE_DIR). result.json goes to $TT_DIT_PERF_OUT
(default `runs/`).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from loguru import logger

from models.tt_dit.perf import harness, machine
from models.tt_dit.perf.spec import (
    REFERENCE_CONFIG,
    REFERENCE_PERF_SPEC,
    SPECS_ROOT,
    ReferenceBasedModelPerfSpec,
    ReferenceFreeModelPerfSpec,
    is_tt_machine,
)


def _discover() -> list:
    params = []
    for test_config in sorted(SPECS_ROOT.glob("*/*/*/test_config.json")):
        model, case, machine_name = test_config.parts[-4:-1]
        base_id = f"{model}/{case}/{machine_name}"
        spec = ReferenceFreeModelPerfSpec.from_json(test_config)
        if not is_tt_machine(spec.machine_spec):
            continue
        params.append(pytest.param(test_config, None, id=base_id))
        for reference_dir in sorted(test_config.parent.glob("vs_*")):
            params.append(pytest.param(test_config, reference_dir, id=f"{base_id}/{reference_dir.name}"))
    return params


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("test_config", "reference_dir"), _discover())
def test_model_perf(test_config: Path, reference_dir: Path | None, request) -> None:
    test = ReferenceFreeModelPerfSpec.from_json(test_config)
    reference = None
    if reference_dir is not None:
        reference = ReferenceBasedModelPerfSpec.from_json(
            reference_dir / REFERENCE_CONFIG, test, reference_dir / REFERENCE_PERF_SPEC
        )
    output_dir = Path(os.environ.get("TT_DIT_PERF_OUT", "runs")) / request.node.callspec.id.replace("/", "__")
    result = harness.run(test, reference, output_dir=output_dir)
    if os.environ.get("CI") == "true" and machine.is_rank_zero() and result.verdict != "error":
        _report_benchmark(test, result)
    if result.verdict == "pending":
        logger.warning(f"{result.summary()}\nresult: {output_dir / 'result.json'}")
        return
    assert result.verdict == "pass", f"{result.summary()}\nresult: {output_dir / 'result.json'}"


def _report_benchmark(test: ReferenceFreeModelPerfSpec, result: harness.RunResult) -> None:
    """Time metrics to the CI performance report, with the upper bound as the target."""
    from models.perf.benchmarking_utils import BenchmarkData, BenchmarkProfiler

    try:
        profiler, data = BenchmarkProfiler(), BenchmarkData()
        for metric in result.metrics:
            if metric.side != "test" or not metric.name.startswith("time.") or metric.value is None:
                continue
            profiler.start(metric.name)
            profiler.end(metric.name)
            data.add_measurement(profiler, 0, metric.name, metric.name, metric.value, target=metric.high)
        data.save_partial_run_json(
            profiler,
            run_type=test.machine_spec.get("ci_run_type") or test.machine_spec["name"],
            ml_model_name=test.model_name,
            batch_size=1,
            config_params={
                "spec_id": test.id,
                **{k: v for k, v in test.input_spec.items() if isinstance(v, (int, str))},
            },
        )
    except Exception as e:  # noqa: BLE001 -- reporting must not hide the verdict
        logger.warning(f"benchmark report failed: {e}")
