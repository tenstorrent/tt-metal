# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Keep intentionally unused WH/BH template parameters unnamed.

The parameters remain in the template signatures for API compatibility. Naming
parameters that their function bodies do not consume only obscures that contract.
"""

import re
from pathlib import Path

import pytest

# tests/hardware_free -> tests -> tt-llk -> tt_metal -> repository root
TT_LLK = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[4]
ARCHITECTURES = ("blackhole", "wormhole_b0")

SFPU_TARGETS = {
    "ckernel_sfpu_abs.h": {
        "calculate_abs": ("APPROXIMATION_MODE",),
        "calculate_abs_int32": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_activations.h": {"hardsigmoid_init": ("APPROXIMATION_MODE",)},
    "ckernel_sfpu_add_int.h": {"_add_int_": ("APPROXIMATION_MODE",)},
    "ckernel_sfpu_binary.h": {
        "calculate_sfpu_binary": ("APPROXIMATION_MODE",),
        "calculate_sfpu_binary_mul": ("APPROXIMATION_MODE",),
        "calculate_sfpu_binary_div": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_binary_bitwise.h": {
        "calculate_sfpu_binary_bitwise": ("APPROXIMATION_MODE",)
    },
    "ckernel_sfpu_cast_fp32_to_fp16a.h": {
        "cast_fp32_to_fp16a": ("APPROXIMATION_MODE",)
    },
    "ckernel_sfpu_clamp.h": {
        "calculate_clamp": ("APPROXIMATION_MODE",),
        "calculate_clamp_int32": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_comp.h": {
        "_calculate_comp_unary_": ("APPROXIMATION_MODE",),
        "_calculate_comp_unary_int_": ("APPROXIMATION_MODE",),
        "calculate_comp": ("APPROXIMATION_MODE",),
        "calculate_comp_int": ("APPROXIMATION_MODE",),
        "calculate_comp_uint16": ("APPROXIMATION_MODE",),
        "calculate_comp_unary_int": ("APPROXIMATION_MODE",),
        "calculate_comp_unary_uint32": ("APPROXIMATION_MODE",),
        "calculate_eqz_uint32": ("APPROXIMATION_MODE",),
        "calculate_nez_uint32": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_cumsum.h": {
        "calculate_cumsum": ("APPROXIMATION_MODE", "ITERATIONS"),
        "calculate_cumsum_compensated": ("APPROXIMATION_MODE",),
        "cumsum_compensated_init": ("APPROXIMATION_MODE",),
        "cumsum_init": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_dropout.h": {
        "calculate_dropout": ("APPROXIMATION_MODE",),
        "dropout_init": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_fill.h": {
        "_calculate_fill_": ("APPROXIMATION_MODE",),
        "_calculate_fill_bitcast_": ("APPROXIMATION_MODE",),
        "_calculate_fill_int_": ("APPROXIMATION_MODE",),
        "_calculate_fill_rows_": ("APPROXIMATION_MODE",),
        "_calculate_fill_rows_ct_": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_hardtanh.h": {"calculate_hardtanh": ("APPROXIMATION_MODE",)},
    "ckernel_sfpu_log.h": {
        "_calculate_log_": ("APPROXIMATION_MODE", "ITERATIONS"),
        "_init_log_": ("APPROXIMATION_MODE",),
        "calculate_log": ("APPROXIMATION_MODE",),
        "log_init": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_max_pool_indices.h": {
        "_calculate_max_pool_with_indices_": ("APPROXIMATION_MODE", "ITERATIONS"),
        "_calculate_max_pool_with_indices_generic_": (
            "APPROXIMATION_MODE",
            "ITERATIONS",
        ),
    },
    "ckernel_sfpu_mul_int.h": {
        "_init_mul_int_": ("APPROXIMATION_MODE",),
        "_mul_int_": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_negative.h": {
        "_calculate_negative_": ("APPROXIMATION_MODE",),
        "_calculate_negative_int_": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_quant.h": {
        "quant_init": ("APPROXIMATION_MODE",),
        "requant_init": ("APPROXIMATION_MODE",),
        "dequant_init": ("APPROXIMATION_MODE",),
        "calculate_quant_int32": ("APPROXIMATION_MODE",),
        "calculate_requant_int32": ("APPROXIMATION_MODE",),
        "calculate_quant_int32_int8_pack": ("APPROXIMATION_MODE",),
        "calculate_requant_int32_int8_pack": ("APPROXIMATION_MODE",),
        "calculate_dequant_int32": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_relu.h": {
        "_relu_max_impl_": ("APPROXIMATION_MODE", "ITERATIONS"),
        "_relu_min_impl_": ("APPROXIMATION_MODE", "ITERATIONS"),
    },
    "ckernel_sfpu_rounding_ops.h": {
        "_calculate_ceil_": ("APPROXIMATION_MODE",),
        "_calculate_floor_": ("APPROXIMATION_MODE",),
        "_calculate_frac_": ("APPROXIMATION_MODE",),
        "_calculate_round_": ("APPROXIMATE",),
        "_calculate_stochastic_round_": ("APPROXIMATION_MODE",),
        "_calculate_trunc_": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_shift.h": {
        "calculate_binary_left_shift": ("APPROXIMATION_MODE",),
        "calculate_binary_right_shift": ("APPROXIMATION_MODE",),
        "calculate_clamped_logical_right_shift": ("APPROXIMATION_MODE",),
        "calculate_logical_right_shift": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_sign.h": {"calculate_sign": ("APPROXIMATION_MODE",)},
    "ckernel_sfpu_square.h": {"calculate_square": ("APPROXIMATION_MODE",)},
    "ckernel_sfpu_sub_int.h": {"_sub_int_": ("APPROXIMATION_MODE",)},
    "ckernel_sfpu_tanh_derivative.h": {
        "_calculate_tanh_derivative_": ("APPROXIMATION_MODE", "ITERATIONS"),
        "calculate_tanh_derivative_sech2": ("APPROXIMATION_MODE",),
        "tanh_derivative_init": ("APPROXIMATION_MODE",),
        "tanh_derivative_sech2_init": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_threshold.h": {"_calculate_threshold_": ("APPROXIMATION_MODE",)},
    "ckernel_sfpu_topk.h": {
        "_bitonic_topk_merge": ("APPROXIMATION_MODE",),
        "_bitonic_topk_rebuild": ("APPROXIMATION_MODE",),
        "calculate_topk_fuse": ("APPROXIMATION_MODE",),
        "calculate_topk_defuse": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_trigonometry.h": {
        "_calculate_cosine_": ("ITERATIONS",),
        "_calculate_sine_": ("ITERATIONS",),
    },
    "ckernel_sfpu_typecast.h": {
        "calculate_typecast_fp32_to_fp16b": ("APPROXIMATION_MODE",),
        "calculate_typecast_fp32_to_int32": ("APPROXIMATION_MODE",),
        "calculate_typecast_fp32_to_uint16": ("APPROXIMATION_MODE",),
        "calculate_typecast_fp32_to_uint32": ("APPROXIMATION_MODE",),
        "calculate_typecast_fp32_to_uint8": ("APPROXIMATION_MODE",),
        "calculate_typecast_int32_to_fp16b": ("APPROXIMATION_MODE",),
        "calculate_typecast_int32_to_fp32": ("APPROXIMATION_MODE",),
        "calculate_typecast_int32_to_uint16": ("APPROXIMATION_MODE",),
        "calculate_typecast_int8_to_fp32": ("APPROXIMATION_MODE",),
        "calculate_typecast_int8_to_int32": ("APPROXIMATION_MODE",),
        "calculate_typecast_uint16_to_fp16b": ("APPROXIMATION_MODE",),
        "calculate_typecast_uint16_to_fp32": ("APPROXIMATION_MODE",),
        "calculate_typecast_uint16_to_uint32": ("APPROXIMATION_MODE",),
        "calculate_typecast_uint32_to_fp16b": ("APPROXIMATION_MODE",),
        "calculate_typecast_uint32_to_fp32": ("APPROXIMATION_MODE",),
        "calculate_typecast_uint32_to_uint16": ("APPROXIMATION_MODE",),
        "calculate_typecast_uint_to_uint8": ("APPROXIMATION_MODE",),
        "init_typecast_fp32_to_fp16b": ("APPROXIMATION_MODE",),
        "init_typecast_fp32_to_uint16": ("APPROXIMATION_MODE",),
        "init_typecast_fp32_to_uint8": ("APPROXIMATION_MODE",),
        "init_typecast_int32_to_fp16b": ("APPROXIMATION_MODE",),
        "init_typecast_int32_to_fp32": ("APPROXIMATION_MODE",),
        "init_typecast_int32_to_uint16": ("APPROXIMATION_MODE",),
        "init_typecast_int8_input": ("APPROXIMATION_MODE",),
        "init_typecast_int8_to_fp32": ("APPROXIMATION_MODE",),
        "init_typecast_uint16_to_fp16b": ("APPROXIMATION_MODE",),
        "init_typecast_uint16_to_fp32": ("APPROXIMATION_MODE",),
        "init_typecast_uint16_to_uint32": ("APPROXIMATION_MODE",),
        "init_typecast_uint32_to_fp16b": ("APPROXIMATION_MODE",),
        "init_typecast_uint32_to_fp32": ("APPROXIMATION_MODE",),
        "init_typecast_uint32_to_uint16": ("APPROXIMATION_MODE",),
        "init_typecast_uint_to_uint8": ("APPROXIMATION_MODE",),
    },
    "ckernel_sfpu_where.h": {
        "_calculate_where_": ("APPROXIMATION_MODE",),
        "_init_where_": ("APPROXIMATION_MODE",),
    },
}

LLK_TARGETS = {
    "common/inc/cpack_common.h": {
        "program_packer_untilized_destination": ("block_ct_dim",)
    },
    "llk_lib/experimental/llk_math_reduce_custom.h": {
        "_llk_math_reduce_block_max_row_": ("block_ct_dim",)
    },
    "llk_lib/llk_math_common.h": {
        "_llk_math_dest_section_done_": ("is_fp32_dest_acc_en",),
        "_llk_math_pack_sync_init_": ("is_fp32_dest_acc_en",),
        "_llk_math_wait_for_dest_available_": ("Dst",),
    },
    "llk_lib/llk_math_eltwise_unary_datacopy.h": {
        "_llk_math_eltwise_unary_datacopy_": ("Dst",)
    },
    "llk_lib/llk_math_welfords_sfpu.h": {"_llk_math_welfords_sfpu_start_": ("Dst",)},
    "llk_lib/llk_pack.h": {"_llk_pack_": ("Dst", "is_fp32_dest_acc_en")},
    "llk_lib/llk_pack_common.h": {"_llk_pack_dest_init_": ("is_fp32_dest_acc_en",)},
}


def _template_parameters(source, function):
    match = re.search(
        rf"\btemplate\s*<(?P<parameters>[^;{{}}]*?)>\s*"
        rf"(?:[\w:<>,&*]+\s+)*\b{re.escape(function)}\s*\(",
        source,
        re.DOTALL,
    )
    assert match, f"Could not locate the template declaration for {function}"
    return match.group("parameters")


def _check_targets(root, targets):
    failures = []
    for relative_path, functions in targets.items():
        path = root / relative_path
        source = path.read_text()
        for function, parameters in functions.items():
            declaration = _template_parameters(source, function)
            named_declaration = re.sub(r"/\*.*?\*/", "", declaration, flags=re.DOTALL)
            for parameter in parameters:
                if re.search(rf"\b{re.escape(parameter)}\b", named_declaration):
                    failures.append(
                        f"{path.relative_to(REPO_ROOT)}: {function}: {parameter}"
                    )
    return failures


def _assert_no_failures(failures):
    assert (
        not failures
    ), f"{len(failures)} unused template parameters are still named:\n" + "\n".join(
        failures
    )


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_unused_llk_template_parameters_are_unnamed(architecture):
    targets = {name: dict(functions) for name, functions in LLK_TARGETS.items()}
    if architecture == "blackhole":
        # The Blackhole body is entirely commented out, so no parameter is used.
        targets["common/inc/cpack_common.h"] = {
            "program_packer_untilized_destination": (
                "block_ct_dim",
                "full_ct_dim",
                "diagonal",
            )
        }
        # The Blackhole _llk_pack_ branches on Dst.
        targets["llk_lib/llk_pack.h"] = {"_llk_pack_": ("is_fp32_dest_acc_en",)}
    _assert_no_failures(_check_targets(TT_LLK / f"tt_llk_{architecture}", targets))


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_unused_sfpu_template_parameters_are_unnamed(architecture):
    sfpu_root = (
        REPO_ROOT / "tt_metal/hw/ckernels" / architecture / "metal/llk_api/llk_sfpu"
    )
    if not sfpu_root.is_dir():
        pytest.skip("standalone tt-llk checkout: no tt-metal llk_sfpu headers to check")
    targets = {name: dict(functions) for name, functions in SFPU_TARGETS.items()}
    if architecture == "blackhole":
        targets["ckernel_sfpu_topk.h"] = {
            **targets["ckernel_sfpu_topk.h"],
            "_bitonic_topk_phases_steps": ("APPROXIMATION_MODE",),
        }
    else:
        targets["ckernel_sfpu_recip.h"] = {
            "_calculate_reciprocal_internal_": ("ITERATIONS",)
        }
        # None of the Wormhole quant init bodies use SIGN_MAGNITUDE_FORMAT.
        targets["ckernel_sfpu_quant.h"] = {
            **targets["ckernel_sfpu_quant.h"],
            "quant_init": ("APPROXIMATION_MODE", "SIGN_MAGNITUDE_FORMAT"),
            "requant_init": ("APPROXIMATION_MODE", "SIGN_MAGNITUDE_FORMAT"),
            "dequant_init": ("APPROXIMATION_MODE", "SIGN_MAGNITUDE_FORMAT"),
        }
    _assert_no_failures(_check_targets(sfpu_root, targets))
