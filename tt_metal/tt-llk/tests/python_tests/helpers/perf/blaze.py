# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Shared measurement axes for Blaze-promoted experimental perf twins."""

from helpers.llk_params import PerfRunType
from helpers.perf.core import ALL_PERF_RUN_TYPES, create_test_or_perf_config
from helpers.test_variant_parameters import (
    LOOP_FACTOR,
    PERF_RUN_TYPE,
    TemplateParameter,
)

PERF_LOOP_FACTOR = 32

PERF_MEASUREMENT_AXES = dict(
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[PERF_LOOP_FACTOR],
    is_perf=[True],
)

PERF_MEASUREMENT_AXES_WITHOUT_MATH_ISOLATE = {
    **PERF_MEASUREMENT_AXES,
    "run_types": [
        [
            run_type
            for run_type in ALL_PERF_RUN_TYPES
            if run_type != PerfRunType.MATH_ISOLATE
        ]
    ],
}


def compile_only(param: TemplateParameter) -> TemplateParameter:
    """Keep a template in generated C++ without adding its constant field to perf reports."""
    param.perf_report_compile_only = True
    return param


def with_functional_defaults(test_config_kwargs):
    """Append functional perf symbols when direct TestConfig construction omits them."""
    templates = list(test_config_kwargs.get("templates") or [])
    if not any(isinstance(param, PERF_RUN_TYPE) for param in templates):
        templates.append(PERF_RUN_TYPE(PerfRunType.L1_TO_L1))
    if not any(isinstance(param, LOOP_FACTOR) for param in templates):
        templates.append(LOOP_FACTOR(1))
    runtimes = list(test_config_kwargs.get("runtimes") or [])
    runtimes = [param for param in runtimes if not isinstance(param, LOOP_FACTOR)]
    return {**test_config_kwargs, "templates": templates, "runtimes": runtimes}


def execute_llk(
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    boot_mode=None,
    test_config_kwargs,
):
    """Build TestConfig or PerfConfig, inject LOOP_FACTOR, and run.

    Returns the functional ``run()`` outcome, or ``None`` after a perf run.
    """
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    templates = [
        param
        for param in list(test_config_kwargs.get("templates") or [])
        if not isinstance(param, LOOP_FACTOR)
    ]
    runtimes = [
        param
        for param in list(test_config_kwargs.get("runtimes") or [])
        if not isinstance(param, LOOP_FACTOR)
    ]
    templates.append(LOOP_FACTOR(loop_factor))
    kwargs = {**test_config_kwargs, "templates": templates, "runtimes": runtimes}
    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types or [PerfRunType.L1_TO_L1],
        test_config_kwargs=kwargs,
        boot_mode=boot_mode,
    )
    if is_perf:
        configuration.run(perf_report)
        return None
    return configuration.run()
