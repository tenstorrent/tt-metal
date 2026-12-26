# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the generated-descriptor audit without building device kernels."""

import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.scripts.precision import (
    BF16,
    BFP4,
    BFP8,
    KERNELS,
    audit,
    check_coverage,
    check_kernel,
)


def _header():
    return """
constexpr ckernel::MathFidelity MATH_FIDELITY = static_cast<ckernel::MathFidelity>(0);
constexpr bool APPROX = false;
constexpr bool DST_ACCUM_MODE = true;
#define DST_SYNC_MODE DstSync::SyncHalf
constexpr uint8_t unpack_src_format[4] = {
 6,7,255,6
};
constexpr unsigned char pack_dst_format[4] = {
 6,7,255,6
};
"""


def _expert():
    return dict(
        down_ksplit=8,
        pin_chunk_sub_blocks=1,
        down_weights_per_load=1,
        expert_activation=4,
        expert_activation_limit_bits=0x41800000,
    )


@pytest.mark.parametrize("width", [1, 4])
def test_expert_descriptor(width):
    record = check_kernel("gate_up_compute", _header(), _expert(), width)
    assert record["fidelity"] == "LoFi"
    assert record["unpack_src"] == {0: "BFP8_B", 1: "BFP4_B", 3: "BFP8_B"}
    assert record["pack_dst"][3] == "BFP8_B"


@pytest.mark.parametrize(
    "before,after,reason",
    [
        ("(0);", "(2);", "fidelity"),
        ("APPROX = false", "APPROX = true", "approximation"),
        ("MODE = true", "MODE = false", "FP32 DEST"),
        ("SyncHalf", "SyncFull", "sync"),
        (f"6,{BFP4},", f"6,{BFP8},", "unpack_src CB1"),
        ("255,6", f"255,{BF16}", "pack_dst CB3"),
        ("[4]", "[3]", "Invalid or inconsistent"),
        ("pack_dst_format", "pack_src_format", "Missing pack_dst"),
    ],
)
def test_rejects_compiler_precision_drift(before, after, reason, expect_error):
    with expect_error(ValueError, reason):
        check_kernel("gate_up_compute", _header().replace(before, after), _expert(), 1)


@pytest.mark.parametrize(
    "key",
    [
        "down_ksplit",
        "pin_chunk_sub_blocks",
        "down_weights_per_load",
        "expert_activation",
        "expert_activation_limit_bits",
    ],
)
def test_rejects_wrong_expert_plan(key, expect_error):
    args = _expert()
    args[key] += 1
    with expect_error(ValueError, key):
        check_kernel("gate_up_compute", _header(), args, 4)


def _coverage(width):
    for name in KERNELS:
        variants = {
            "matmul_reduce_scatter_prefill_compute": [2] * 3 + [3] + [4] * 3,
            "all_gather_minimal_matmul_async": [2, 4],
            "router_compute": [3] * max(2, width),
            "shared_expert_compute": [2] * width,
            "engine_norm_projection_compute": [2] * width,
        }
        for i, f in enumerate(variants.get(name, [4])):
            padded = int(width == 4 or i == 1)
            args = dict(
                active_blocks=min(width, i + 1), row_blocks=i + 1, padded_chunk=padded, padded_forward_metadata=padded
            )
            yield dict(kernel=name, fidelity=f"HiFi{f}", args=args)


@pytest.mark.parametrize("width", [1, 4])
def test_width_variants(width):
    check_coverage(list(_coverage(width)), width)


@pytest.mark.parametrize(
    "kernel,reason",
    [
        ("relay_core", "Missing compiled kernels"),
        ("engine_norm_projection_compute", "row_blocks"),
        ("router_compute", "active_blocks"),
        ("shared_expert_compute", "active_blocks"),
        ("matmul_reduce_scatter_prefill_compute", "projection variants"),
        ("all_gather_minimal_matmul_async", "projection variants"),
    ],
)
def test_rejects_partial_compile(kernel, reason, expect_error):
    records = list(_coverage(4))
    records.remove(next(r for r in records if r["kernel"] == kernel))
    with expect_error(ValueError, reason):
        check_coverage(records, 4)


@pytest.mark.parametrize("width", [1, 4])
def test_requires_masked_router(width, expect_error):
    records = list(_coverage(width))
    for row in records:
        if row["kernel"] == "router_compute":
            row["args"]["padded_forward_metadata"] = 0
    with expect_error(ValueError, "live bounds"):
        check_coverage(records, width)


def test_rejects_malformed_jit_cache(tmp_path, expect_error):
    with expect_error(ValueError, "Missing compiled kernels"):
        audit(tmp_path, 1)
    path = tmp_path / "build" / "kernels" / "gate_up_compute" / "program"
    path.mkdir(parents=True)
    (path / "chlkc_math.cpp").touch()
    (path / "chlkc_descriptors.h").write_text(_header())
    params = _expert()
    del params["pin_chunk_sub_blocks"]
    (path / "named_ct_arg_map_generated.h").write_text(",".join(f'{{"{k}",{v}}}' for k, v in params.items()))
    with expect_error(ValueError, "pin_chunk_sub_blocks"):
        audit(tmp_path, 1)
