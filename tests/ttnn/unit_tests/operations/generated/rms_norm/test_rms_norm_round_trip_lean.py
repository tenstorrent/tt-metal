# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""On the self-rings program rinv's count rides its tile. The combiner's combine kernel
stores the row's count in the last word of the rinv tile and sends the tile with ONE multicast a rectangle; a
receiver's compute clears that word of every slot before it publishes the ring's address and waits for it to read
exactly row + 1. The program has no `rinv_arrived` and no `rinv_count` word, and a rectangle is one runtime argument.

Structure (host only), and values against float64 in one device session where a stale count would show: the same
call twice on inputs of another scale (the second run finds the first run's count, and its rinv, at the same
address), several tile-rows a core (a slot's word is reused by the rows that share it), several groups, no weight,
and a program of tt-metal's own behind them.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts
from ttnn.operations.generated.rms_norm.rms_norm import default_compute_kernel_config

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    as_stored,
    pcc as pcc_of,
    reference,
    sharded_memory_config,
)

D32 = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False)


def _sharded(device, shape, placement):
    return sharded_memory_config(placement, tuple(shape), ttnn.TILE_LAYOUT, device)


def test_rect_word(expect_error):
    assert artifacts.rect_word((1, 2, 8, 5, 31)) == 1 | 2 << 6 | 8 << 12 | 5 << 18 | 31 << 24
    assert artifacts.rect_word((0, 0, 0, 0, 0)) == 0  # a group's padding entry: no destinations
    with expect_error(NotImplementedError, "do not fit rect_word"):
        artifacts.rect_word((0, 0, 64, 0, 1))
    with expect_error(NotImplementedError, "do not fit rect_word"):
        artifacts.rect_word((0, 0, 1, 1, 256))


@pytest.mark.parametrize(
    "shape, placement", [((1, 1, 32, 2048), "width"), ((1, 1, 128, 2048), "width"), ((1, 1, 64, 2048), "block")]
)
def test_program_words_and_rectangles(device, shape, placement):
    config = _sharded(device, shape, placement)
    x = ttnn.from_torch(
        torch.zeros(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
    )
    w = ttnn.from_torch(
        torch.zeros(1, 1, shape[-1] // 32, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    spec, run_args, _ = artifacts.create_program_artifacts(
        x, w, out, epsilon=1e-5, config=artifacts.resolve_compute_config(default_compute_kernel_config())
    )
    assert artifacts.SCRATCH in {d.unique_id for d in spec.dataflow_buffers}  # the self-rings program
    words = {s.unique_id for s in spec.semaphores}
    assert artifacts.SEM_RINV not in words and artifacts.SEM_RINV_COUNT not in words
    assert {artifacts.SEM_PARTIAL_READY, artifacts.SEM_RINV_READY, artifacts.SEM_RING_BASE} <= words
    kernels = {k.unique_id: k for k in spec.kernels}
    assert "sr_sem_rinv" not in kernels["compute"].compile_time_args
    assert {"sr_slots_at", "sr_tile_bytes"} <= set(kernels["compute"].compile_time_args)
    arrays = [a.name for a in kernels["combine"].runtime_arg_schema.common_runtime_array_args]
    assert arrays == ["rect_word"]
    combine_args = next(a for a in run_args.kernel_run_args if a.kernel == "combine")
    rect_words = list(combine_args.common_runtime_array_arg_values["rect_word"])
    # every core of a group but its combiner is in exactly one of the group's rectangles
    group_of = combine_args.runtime_arg_values["group_id"]
    assert sum(word >> 24 for word in rect_words) == len(group_of) - len(set(group_of.values()))


def _check(device, name, shape, placement, *, scale=1.0, seed=0, weight=True):
    torch.manual_seed(seed)
    W = shape[-1]
    config = _sharded(device, shape, placement)
    tx = as_stored(scale * torch.randn(*shape), ttnn.bfloat16, ttnn.TILE_LAYOUT).float()
    tg = torch.randn(1, 1, W // 32, 32, dtype=torch.bfloat16)
    g = (
        ttnn.from_torch(
            tg.float(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if weight
        else None
    )
    x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    got = ttnn.to_torch(rms_norm(x, epsilon=1e-5, weight=g, compute_kernel_config=D32, memory_config=config)).double()
    exact = reference(tx, 1e-5, weight=tg if weight else None)
    pcc = pcc_of(got, exact)
    # each row's scale against the reference's: a row normalised with another run's or another row's rinv is off by
    # the ratio of the two (the inputs of consecutive calls here differ in scale by a factor of 3 and more)
    row_scale = (got * exact).sum(-1) / (exact * exact).sum(-1)
    assert pcc > 0.999 and float((row_scale - 1).abs().max()) < 0.02, (name, pcc, row_scale.min(), row_scale.max())


def test_stale_count_and_slots(device):
    _check(device, "first", (1, 1, 32, 2048), "width", scale=1.0, seed=3)
    _check(device, "second_other_scale", (1, 1, 32, 2048), "width", scale=3.0, seed=4)  # finds the first's count
    _check(device, "third_other_scale", (1, 1, 32, 2048), "width", scale=0.25, seed=5)
    _check(device, "rows", (1, 1, 128, 2048), "width", scale=1.0, seed=6)  # a slot's word reused
    _check(device, "rows_other_scale", (1, 1, 128, 2048), "width", scale=5.0, seed=7)
    _check(device, "groups", (1, 1, 64, 2048), "block", scale=2.0, seed=8)  # several combiners
    _check(device, "g13_zero_pass", (1, 1, 32, 416), "width", scale=0.5, seed=9)
    _check(device, "no_weight", (1, 1, 128, 2048), "width", scale=3.0, seed=10, weight=False)
    _check(device, "one_core", (1, 1, 32, 32), "width", scale=1.0, seed=11)  # no receiver at all
    torch.manual_seed(12)
    ti = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    xi = ttnn.from_torch(ti, layout=ttnn.TILE_LAYOUT, device=device)
    assert torch.equal(ttnn.to_torch(ttnn.to_layout(ttnn.to_layout(xi, ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)), ti)
