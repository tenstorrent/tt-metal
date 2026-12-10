# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Gamma read once (rms_norm_weight_reader.cpp, rms_norm_program_artifacts.py).

  * one read per stick: a row-major weight's 32-gamma stick is read once and its other landings are local L1 -> L1
    copies (GAMMA_STICK_COPIES; DRAM-bound calls, cores holding >= GAMMA_STICK_COPIES_MIN_TILES gamma tiles);
  * the gamma multicast (GAMMA_MULTICAST, off by default): one cluster fetches gamma and
    multicasts the finished tiles to the other engaged clusters of the rows path.

The structural test counts the weight's page reads per call in each form; the value tests run every form, the
multicast on 2, 4, 20 (two rectangles) and 32 clusters, each called twice so that a semaphore left set by the first
call would show in the second, and once with a tt-metal program after it in the same session.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import assert_close, reference

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def _config(fp32):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32,
        math_approx_mode=not fp32,
    )


def _inputs(device, shape, *, seed=0, memory=DRAM, layout=ttnn.ROW_MAJOR_LAYOUT, gamma_dtype=ttnn.bfloat16):
    torch.manual_seed(seed)
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    width = shape[-1]
    tg = torch.randn(1, 1, width // 32, 32, dtype=torch.bfloat16)
    x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory)
    held = tg if layout == ttnn.ROW_MAJOR_LAYOUT else tg.reshape(1, 1, 1, width)
    g = ttnn.from_torch(held, dtype=gamma_dtype, layout=layout, device=device, memory_config=DRAM)
    return tx, tg, x, g


def _check(got, tx, tg, eps):
    assert_close(got, reference(tx, eps, weight=tg))


def _twice(device, shape, *, fp32=False, **kwargs):
    """Call on input A, then on input B, whose result is checked in full."""
    for seed in (1, 2):
        tx, tg, x, g = _inputs(device, shape, seed=seed, **kwargs)
        out = rms_norm(x, epsilon=1e-5, weight=g, compute_kernel_config=_config(fp32))
        result = ttnn.to_torch(out)
        ttnn.deallocate(out)
    _check(result, tx, tg, 1e-5)


@pytest.fixture
def multicast(monkeypatch):
    monkeypatch.setattr(artifacts, "GAMMA_MULTICAST", True)


# ---------------------------------------------------------------------------
# Structure: the weight's page reads per call
# ---------------------------------------------------------------------------


def _weight_reader(device, shape, memory=DRAM, layout=ttnn.ROW_MAJOR_LAYOUT):
    _, _, x, g = _inputs(device, shape, memory=memory, layout=layout)
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    blocking = artifacts.select_blocking(x, g, out)
    spec, _, _ = artifacts.create_program_artifacts(
        x, g, out, epsilon=1e-5, config=artifacts.resolve_compute_config(_config(False)), blocking=blocking
    )
    kernel = next(k for k in spec.kernels if k.unique_id == "weight_reader")
    return blocking, artifacts.gamma_page_reads(blocking, x, g, out), kernel, spec


def test_page_reads(device, monkeypatch):
    """(1,1,1024,2048) in DRAM, the models' weight: 32 clusters on the rows path, Wt 64. Gamma page reads per call:
    a read per landing 32 x 64 x 4; one read per stick 32 x 64; the multicast 64."""
    shape = (1, 1, 1024, 2048)
    monkeypatch.setattr(artifacts, "GAMMA_STICK_COPIES", False)
    monkeypatch.setattr(artifacts, "ROWS_GAMMA_STICK_LANDINGS", 4)  # the rows path's knob (2 by default)
    blocking, reads, kernel, _ = _weight_reader(device, shape)
    assert blocking.regime == "resident" and len(blocking.counts) == 32 and blocking.Wt == 64
    assert reads == 32 * 64 * 4
    assert kernel.compile_time_args["stick_copies"] == 0 and kernel.compile_time_args["stick_landings"] == 4

    monkeypatch.setattr(artifacts, "GAMMA_STICK_COPIES", True)
    _, reads, kernel, _ = _weight_reader(device, shape)
    assert reads == 32 * 64
    assert kernel.compile_time_args["stick_copies"] == 1
    assert kernel.compile_time_args["stick_landings"] == artifacts.GAMMA_STICK_COPY_LANDINGS
    assert "RMS_NORM_GAMMA_MCAST" not in kernel.compiler_options.defines

    monkeypatch.setattr(artifacts, "GAMMA_MULTICAST", True)
    _, reads, kernel, spec = _weight_reader(device, shape)
    assert reads == 64
    assert "RMS_NORM_GAMMA_MCAST" in kernel.compiler_options.defines
    assert len(spec.semaphores) > 0  # the channel's semaphores, attached to the weight reader


def test_copy_form_gates(device):
    """The copy form runs on DRAM-bound calls whose cores hold >= GAMMA_STICK_COPIES_MIN_TILES gamma tiles; an L1
    call, a narrow split slice and a tile weight keep their reads."""
    _, _, kernel, _ = _weight_reader(device, (1, 1, 1024, 2048), memory=L1)
    assert kernel.compile_time_args["stick_copies"] == 0
    blocking, _, kernel, _ = _weight_reader(device, (1, 1, 32, 2048))  # split, 4 tiles a core
    assert blocking.regime == "split" and blocking.Wt < artifacts.GAMMA_STICK_COPIES_MIN_TILES
    assert kernel.compile_time_args["stick_copies"] == 0
    blocking, reads, kernel, _ = _weight_reader(device, (1, 1, 128, 4096))  # split, 16 tiles a core
    assert blocking.regime == "split" and kernel.compile_time_args["stick_copies"] == 1
    assert reads == len(blocking.counts) * blocking.Wt  # gamma once in total
    _, _, kernel, _ = _weight_reader(device, (1, 1, 1024, 2048), layout=ttnn.TILE_LAYOUT)
    assert kernel.compile_time_args["gamma_tiled"] == 1


# ---------------------------------------------------------------------------
# Values: one read per stick
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("landings", [2, 4])
@pytest.mark.parametrize("gamma_dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("shape", [(1, 1, 64, 256), (1, 1, 128, 4096)], ids=["rows", "split"])
def test_stick_copies(device, monkeypatch, shape, gamma_dtype, landings):
    """The copy form, landing the stick in faces 0 and 1 or in every face, bfloat16 and float32 sticks (a float32
    stick's half is 64 B), on the rows path and on a split slice."""
    monkeypatch.setattr(artifacts, "GAMMA_STICK_COPY_LANDINGS", landings)
    _twice(device, shape, gamma_dtype=gamma_dtype)


# ---------------------------------------------------------------------------
# Values: the gamma multicast (GAMMA_MULTICAST on)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape,memory",
    [
        ((1, 1, 64, 128), DRAM),  # 2 clusters
        ((1, 1, 128, 256), DRAM),  # 4 clusters, copy form on the sender
        ((1, 1, 640, 256), DRAM),  # 20 clusters: two rectangles
        ((1, 1, 1024, 256), DRAM),  # 32 clusters, the whole grid
        ((1, 1, 640, 256), L1),  # 20 clusters, the compute-bound plan (read form on the sender)
        ((1, 1, 4096, 64), L1),  # 32 clusters of 4 NEOs (C 4)
    ],
    ids=["c2", "c4", "c20", "c32", "c20_l1", "c32_l1_neo4"],
)
def test_multicast(device, multicast, shape, memory):
    _twice(device, shape, memory=memory)


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "layout,gamma_dtype",
    [(ttnn.TILE_LAYOUT, ttnn.bfloat16), (ttnn.ROW_MAJOR_LAYOUT, ttnn.float32), (ttnn.TILE_LAYOUT, ttnn.float32)],
    ids=["tile", "rm_f32", "tile_f32"],
)
def test_multicast_weights(device, multicast, layout, gamma_dtype, fp32):
    """A tile weight and float32 weights (a float32 ring's tiles are twice the bytes) go by the same multicast."""
    _twice(device, (1, 1, 256, 512), layout=layout, gamma_dtype=gamma_dtype, fp32=fp32)


def test_multicast_session(device, multicast):
    """The multicast after another program, and a tt-metal program (to_layout: untagged transfers) after it, in one
    session."""
    tx, tg, x, g = _inputs(device, (1, 1, 640, 256), seed=3)
    out = rms_norm(x, epsilon=1e-5, weight=g)
    got = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)))
    _check(got, tx, tg, 1e-5)
    _twice(device, (1, 1, 128, 256))
