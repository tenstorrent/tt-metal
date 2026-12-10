# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The statistic in row form.

Combine regimes (`combine_stat_rows`): no reduce scaler tile where no core reads one, every core's partial two face
rows of 16 sums written with one NoC write into ONE gather tile of the group, the combiner's one pool down the columns,
the tail on the four SFPU vectors that hold the row's 32 sums; the combine kernel's first send ahead of everything it
does not need (one argument word, the destination's state ahead of the wait). Rows path and every other site of the
tail (`rows_tail_rows`): the tail in row form where a vector is the rsqrt body, over the even columns where it is the
LUT.

Structure of the programs (host only), then values against float64 on every regime that takes the form: the models'
decode calls, groups of 1 to 32 cores (a partly written face of the gather tile: the zero pass), several rows in
flight, block sharding, the width split with column and with full-tile partials, both DEST widths, every fidelity,
float32, MX, a residual, a bias, in place, no weight, the calls that keep the helper path (two formats, W % 32 != 0),
and several groups one after another in one device session.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts
from ttnn.operations.generated.rms_norm.rms_norm import default_compute_kernel_config

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    as_stored,
    memory_config_for,
    mx_pcc,
    pcc as pcc_of,
    program_config_for,
    reference,
    relative_rms,
)


def _config(cfg):
    if cfg == "default":
        return None  # the op's default: HiFi4, approximation on, the 16-bit DEST
    fidelity = {
        "d32": ttnn.MathFidelity.HiFi2,
        "hifi4": ttnn.MathFidelity.HiFi4,
        "hifi3": ttnn.MathFidelity.HiFi3,
        "lofi": ttnn.MathFidelity.LoFi,
        "d16": ttnn.MathFidelity.HiFi4,
    }[cfg]
    return ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=cfg != "d16", math_approx_mode=False)


def _run(
    device,
    name,
    shape,
    placement,
    *,
    cfg="d32",
    gamma=True,
    bias=False,
    residual=False,
    inplace=False,
    stated=False,
    dtype=ttnn.bfloat16,
    wdtype=ttnn.bfloat16,
    seed=0,
    eps=1e-5,
):
    torch.manual_seed(seed)
    W = shape[-1]
    config = memory_config_for(device, shape, placement)
    tx = as_stored(torch.randn(*shape), dtype, ttnn.TILE_LAYOUT).float()
    x = ttnn.from_torch(tx, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    kwargs, tr = {}, None
    tg = torch.randn(1, 1, -(-W // 32), 32, dtype=torch.bfloat16)
    tb = torch.randn(1, 1, -(-W // 32), 32, dtype=torch.bfloat16)
    if gamma:
        kwargs["weight"] = ttnn.from_torch(
            tg.float(), dtype=wdtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    if bias:
        kwargs["bias"] = ttnn.from_torch(
            tb.float(), dtype=wdtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    if residual:
        tr = as_stored(torch.randn(*shape), dtype, ttnn.TILE_LAYOUT).float()
        kwargs["residual_input_tensor"] = ttnn.from_torch(
            tr, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
        )
    if inplace or stated:
        kwargs["program_config"] = program_config_for(x, inplace=inplace)
    sharded = placement in ("width", "block")
    out = rms_norm(
        x, epsilon=eps, compute_kernel_config=_config(cfg), memory_config=config if sharded else None, **kwargs
    )
    exact = reference(tx, eps, weight=tg if gamma else None, bias=tb if bias else None, residual=tr)
    got = ttnn.to_torch(out)
    if dtype in ttnn.MX_DTYPES:  # against the reference rounded to the format, at the PCC asked of the format
        expected = as_stored(exact.float(), dtype, ttnn.TILE_LAYOUT).double()
        assert pcc_of(got, expected) >= mx_pcc(dtype), name
        return
    pcc, rel_rms = pcc_of(got, exact), relative_rms(got, exact)
    assert pcc > 0.9995 and rel_rms < 0.02, (name, pcc, rel_rms)


# The models' decode calls at the models' compute config (HiFi2, the 32-bit accumulator): a sharded one states its
# memory config and the program config that describes its shards.
MODEL_CALLS = {
    "llama_32x2048_width": dict(shape=(1, 1, 32, 2048), placement="width", stated=True, eps=1e-5),
    "qwen_32x2560_width": dict(shape=(1, 1, 32, 2560), placement="width", stated=True, eps=1e-6),
    "qwen_32x128_l1": dict(shape=(1, 1, 32, 128), placement="L1", eps=1e-6),
}


@pytest.mark.parametrize("name", list(MODEL_CALLS))
def test_model_call_values(device, name):
    _run(device, name, **MODEL_CALLS[name])


# ---------------------------------------------------------------------------
# Structure (host only)
# ---------------------------------------------------------------------------


def _program(device, shape, placement, cfg="d32", weight=True):
    config = memory_config_for(device, shape, placement)
    x = ttnn.from_torch(
        torch.zeros(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
    )
    w = (
        ttnn.from_torch(
            torch.zeros(1, 1, shape[-1] // 32, 32),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if weight
        else None
    )
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    descriptor = _config(cfg) or default_compute_kernel_config()
    spec, _, _ = artifacts.create_program_artifacts(
        x, w, out, epsilon=1e-5, config=artifacts.resolve_compute_config(descriptor)
    )
    return spec


def _defines(spec, kernel):
    return dict(next(k for k in spec.kernels if k.unique_id == kernel).compiler_options.defines)


@pytest.mark.parametrize("shape,rows_in_flight", [((1, 1, 32, 2048), 1), ((1, 1, 128, 2048), 2)])
def test_program_width_sharded(device, shape, rows_in_flight):
    """A width-sharded call of one format and whole tiles: no scaler ring and no scaler entry, the three defines, the
    send word. On the self-rings program the gamma slice, the row slots (a row in flight: its partial, the group's one
    gather tile, rinv) and the x * gamma run are tiles of the compute's one scratch ring."""
    spec = _program(device, shape, "width")
    rings = {d.unique_id: d for d in spec.dataflow_buffers}
    assert artifacts.REDUCE_SCALER not in rings
    Wt = shape[-1] // 32 // 32  # the core's slice
    assert set(rings) == {artifacts.X_TILES, artifacts.OUT_TILES, artifacts.SCRATCH}
    assert rings[artifacts.SCRATCH].num_entries == 2 * Wt + 3 * rows_in_flight
    defines = _defines(spec, "compute")
    for name in (
        "RMS_NORM_NO_SCALER",
        "RMS_NORM_STAT_ROWS",
        "RMS_NORM_SQ_IN_DEST",
        "RMS_NORM_TAIL_ROWS",
        "RMS_NORM_SELF_RINGS",
    ):
        assert name in defines, name
    assert "RMS_NORM_SCALER_IN_GAMMA" not in defines
    combine = next(k for k in spec.kernels if k.unique_id == "combine")
    assert "send_word" in combine.runtime_arg_schema.runtime_arg_names


def test_program_helper_path_keeps_scaler(device):
    """W % 32 != 0 keeps the reduce helper, its scaler (and mask) and the gather slot of G partials."""
    spec = _program(device, (1, 1, 64, 519), "width")
    defines = _defines(spec, "compute")
    assert "RMS_NORM_NO_SCALER" not in defines and "RMS_NORM_STAT_ROWS" not in defines
    assert "RMS_NORM_SCALER_IN_GAMMA" in defines


@pytest.mark.parametrize("cfg,rows_form", [("d32", True), ("default", False), ("d16", False)])
def test_program_tail_form(device, cfg, rows_form):
    """The tail's form on the rows path: row form where a vector is the rsqrt body (the 32-bit DEST without
    approximation), the even columns' vectors where it is the LUT."""
    spec = _program(device, (1, 1, 32, 128), "L1", cfg)
    assert ("RMS_NORM_TAIL_ROWS" in _defines(spec, "compute")) == rows_form


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

CASES = {
    # width sharding, 32 cores, 4 tile-rows a core: the lookahead
    "width_128x2048_d32": dict(shape=(1, 1, 128, 2048), placement="width"),
    "width_128x2048_d16": dict(shape=(1, 1, 128, 2048), placement="width", cfg="d16"),
    # a width that is not a power of two (the scaler is 1.0, 1/W in the tail), wide slices
    "width_32x3072_d32": dict(shape=(1, 1, 32, 3072), placement="width"),
    # block sharding: several groups side by side
    "block_64x2048_d32": dict(shape=(1, 1, 64, 2048), placement="block"),
    "block_64x2048_default": dict(shape=(1, 1, 64, 2048), placement="block", cfg="default"),
    # W % 32 != 0, sharded: the last slice's core masks its column partial
    "width_masked_64x519_d32": dict(shape=(1, 1, 64, 519), placement="width"),
    "width_masked_32x50_d16": dict(shape=(1, 1, 32, 50), placement="width", cfg="d16"),
    "block_masked_64x519_default": dict(shape=(1, 1, 64, 519), placement="block", cfg="default"),
    # the 16-bit DEST: a call without a config (HiFi4, approximation on)
    "width_32x2048_default": dict(shape=(1, 1, 32, 2048), placement="width", cfg="default"),
    # every fidelity on the 32-bit DEST
    "width_32x2048_lofi": dict(shape=(1, 1, 32, 2048), placement="width", cfg="lofi"),
    "width_32x2048_hifi3": dict(shape=(1, 1, 32, 2048), placement="width", cfg="hifi3"),
    "width_32x2048_hifi4": dict(shape=(1, 1, 32, 2048), placement="width", cfg="hifi4"),
    # a float32 input (always the 32-bit DEST), with a bfloat16 and a float32 weight
    "width_f32_32x2048_d32": dict(shape=(1, 1, 32, 2048), placement="width", dtype=ttnn.float32),
    "width_f32_32x2048_hifi4": dict(
        shape=(1, 1, 32, 2048), placement="width", cfg="hifi4", dtype=ttnn.float32, wdtype=ttnn.float32
    ),
    "width_f32_32x2048_default": dict(shape=(1, 1, 32, 2048), placement="width", cfg="default", dtype=ttnn.float32),
    "width_f32_32x2048_wf32_d32": dict(
        shape=(1, 1, 32, 2048), placement="width", dtype=ttnn.float32, wdtype=ttnn.float32
    ),
    "width_f32_128x2048_wf32_hifi3": dict(
        shape=(1, 1, 128, 2048), placement="width", cfg="hifi3", dtype=ttnn.float32, wdtype=ttnn.float32
    ),
    "block_f32_nogamma_hifi4": dict(
        shape=(1, 1, 64, 2048), placement="block", cfg="hifi4", dtype=ttnn.float32, gamma=False
    ),
    # a float32 weight beside a bfloat16 input (two formats: the helper path)
    "width_32x2048_wf32_d32": dict(shape=(1, 1, 32, 2048), placement="width", wdtype=ttnn.float32),
    # a residual, a bias, in place, no weight
    "width_residual_d32": dict(shape=(1, 1, 32, 2048), placement="width", residual=True),
    "width_bias_d32": dict(shape=(1, 1, 32, 2048), placement="width", bias=True),
    "width_bias_default": dict(shape=(1, 1, 32, 2048), placement="width", cfg="default", bias=True),
    "width_inplace_d32": dict(shape=(1, 1, 32, 2048), placement="width", inplace=True),
    "width_nogamma_d32": dict(shape=(1, 1, 32, 2048), placement="width", gamma=False),
    "block_nogamma_residual_default": dict(
        shape=(1, 1, 64, 256), placement="block", cfg="default", gamma=False, residual=True
    ),
    # the width-split combine: (1,1,32,2048) DRAM (full-tile partials), a wide slice (column partials)
    "split_32x2048_d32": dict(shape=(1, 1, 32, 2048), placement="DRAM"),
    "split_32x2048_default": dict(shape=(1, 1, 32, 2048), placement="DRAM", cfg="default"),
    "split_32x8192_d32": dict(shape=(1, 1, 32, 8192), placement="DRAM"),
    # rows calls
    "rows_64x128_default": dict(shape=(1, 1, 64, 128), placement="DRAM", cfg="default"),
    "rows_64x128_d32": dict(shape=(1, 1, 64, 128), placement="L1"),
    "rows_masked_64x100_d32": dict(shape=(1, 1, 64, 100), placement="DRAM"),
    "rows_f32_64x128_hifi4": dict(
        shape=(1, 1, 64, 128), placement="DRAM", cfg="hifi4", dtype=ttnn.float32, wdtype=ttnn.float32
    ),
    # group sizes of the one-tile gather (8 cores a face): 24 (three full faces), 13 (a partly written face: the zero
    # pass), 3 (one face), 16 (two full faces, the 16-bit DEST), 13 with float32 (both halves of DEST moved, two phases)
    "width_32x768_d32": dict(shape=(1, 1, 32, 768), placement="width"),
    "width_32x416_d32": dict(shape=(1, 1, 32, 416), placement="width"),
    "width_32x96_d32": dict(shape=(1, 1, 32, 96), placement="width"),
    "width_32x512_default": dict(shape=(1, 1, 32, 512), placement="width", cfg="default"),
    "width_f32_32x416_wf32_d32": dict(
        shape=(1, 1, 32, 416), placement="width", dtype=ttnn.float32, wdtype=ttnn.float32
    ),
    "width_f32_128x2560_wf32_hifi4": dict(
        shape=(1, 1, 128, 2560), placement="width", cfg="hifi4", dtype=ttnn.float32, wdtype=ttnn.float32
    ),
    # a group of one core and of two
    "width_32x32_d32": dict(shape=(1, 1, 32, 32), placement="width"),
    "width_64x64_default": dict(shape=(1, 1, 64, 64), placement="width", cfg="default"),
    "block_64x64_d32": dict(shape=(1, 1, 64, 64), placement="block"),
    # an MX input sharded
    "width_mxfp6_d16": dict(shape=(1, 1, 32, 1024), placement="width", cfg="d16", dtype=ttnn.mxfp6_e2m3),
    "width_mxint8_d32": dict(shape=(1, 1, 32, 1024), placement="width", dtype=ttnn.mxint8),
}


@pytest.mark.parametrize("name", list(CASES))
def test_values(device, name):
    _run(device, name, **CASES[name])


def test_twice_and_session(device):
    """Twice in a row, and a tt-metal program after it, in one device session."""
    _run(device, "twice_a", (1, 1, 32, 2048), "width", seed=3)
    _run(device, "twice_b", (1, 1, 32, 2048), "width", seed=4)
    torch.manual_seed(9)
    ti = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    xi = ttnn.from_torch(ti, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.to_layout(ttnn.to_layout(xi, ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    assert torch.equal(ttnn.to_torch(b), ti)


def test_groups_one_session(device):
    """Groups of 32, 20, 13 and 3 cores one after another in one device session: a later call's gather tile lies where
    an earlier call left other data, so the face-rows no core writes are zero only if the op zeroes them."""
    _run(device, "session_g32", (1, 1, 32, 2048), "width", seed=5)
    _run(device, "session_g20", (1, 1, 32, 2560), "width", seed=6)
    _run(device, "session_g13", (1, 1, 32, 416), "width", seed=7)
    _run(device, "session_g3", (1, 1, 32, 96), "width", seed=8)
    _run(device, "session_g20_rows", (1, 1, 128, 2560), "width", seed=9)
    _run(device, "session_g13_default", (1, 1, 64, 416), "width", cfg="default", seed=10)
