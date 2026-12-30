# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
from conftest import skip_for_blackhole, skip_for_coverage, skip_for_wormhole
from fuser.config_parser import FUSER_CONFIG_DIR
from fuser.sweep import collect_fuser_cases
from helpers.llk_params import MathOperation
from helpers.test_variant_parameters import SFPU_OP_TYPES

yaml_files = sorted(FUSER_CONFIG_DIR.glob("*.yaml"))
yaml_files += sorted((FUSER_CONFIG_DIR / "quasar").glob("*.yaml"))
case_configs = collect_fuser_cases(yaml_files)

# The ops with no op type. A build with SFPU_OP_TYPES does not run a named kernel in place of an op type
# (sfpu_operations_quasar.h), so a case with one of these ops does not build.
OPS_WITHOUT_OP_TYPE = {
    MathOperation.AddRsqrt,
    MathOperation.AddRsqrtScaled,
    MathOperation.AltComplexRotate90,
    MathOperation.CsaIndexRemap,
    MathOperation.CsaIndexRemapOffset,
    MathOperation.Cumprod,
    MathOperation.Ema,
    MathOperation.FillRows,
    MathOperation.FillRowsCt,
    MathOperation.GeluDerivative,
    MathOperation.GeluTanh,
    MathOperation.QuickGelu,
    MathOperation.Rand,
    MathOperation.RemainderUint32,
    MathOperation.SfpuCopyDestRow,
    MathOperation.SfpuCopyDestRows,
    MathOperation.SfpuGegluTanh,
    MathOperation.SfpuIntSumAdd,
    MathOperation.SfpuMoeGateSqrtSoftplusAddBias,
    MathOperation.SfpuNextafter,
    MathOperation.SfpuNextafterBf16,
    MathOperation.SfpuRemainderUint32,
    MathOperation.SfpuReshuffleRows,
    MathOperation.SfpuXlogy,
    MathOperation.SumIntCol,
    MathOperation.SumIntRow,
    MathOperation.TiledProd,
    MathOperation.UnaryPowerIterative,
    # The fused backward kernels (<op>_bw_tile).
    *(
        op
        for op in MathOperation
        if op.name.startswith("Sfpu") and op.name.endswith("Bw")
    ),
}


def _has_op_types(config) -> bool:
    # Identity has a float op type only: on an integer Dest the build stops at an LLK_ASSERT.
    return not any(
        node.sfpu.operation in OPS_WITHOUT_OP_TYPE
        or (
            node.sfpu.operation == MathOperation.Identity
            and node.dest_format.is_integer()
        )
        for operation in config.pipeline
        for _, node in operation._get_sfpu_nodes()
    )


# The Quasar SFPU cases that test_fuser_op_types runs a second time: those whose ops all have an op type.
sfpu_case_names = [
    name
    for name, config in case_configs.items()
    if name.startswith("quasar/sfpu_") and _has_op_types(config)
]


@skip_for_blackhole
@skip_for_wormhole
@skip_for_coverage
@pytest.mark.quasar
@pytest.mark.parametrize("case_name", case_configs)
def test_fuser(
    case_name,
    regenerate_cpp,
):
    config = case_configs[case_name]
    config.global_config.regenerate_cpp = regenerate_cpp
    config.run_regular_test()


# test_fuser runs the SFPU ops through the named kernels (calculate_*). This is the same test on the Quasar SFPU
# cases, built with SFPU_OP_TYPES: every op runs through its op type (sfpu_operations_quasar.h).
@skip_for_blackhole
@skip_for_wormhole
@skip_for_coverage
@pytest.mark.quasar
@pytest.mark.parametrize("case_name", sfpu_case_names)
def test_fuser_op_types(
    case_name,
    regenerate_cpp,
    monkeypatch,
):
    config = case_configs[case_name]
    config.global_config.regenerate_cpp = regenerate_cpp
    # A fused kernel has no build.h, so the define goes on the compile line. The template only keys the variant, so
    # these ELFs are not the ones test_fuser builds.
    extra_defines = os.environ.get("LLK_EXTRA_DEFINES", "")
    monkeypatch.setenv("LLK_EXTRA_DEFINES", f"{extra_defines},SFPU_OP_TYPES")
    monkeypatch.setattr(config, "templates", [SFPU_OP_TYPES(True)])
    config.run_regular_test()
