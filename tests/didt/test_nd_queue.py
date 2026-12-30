# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""DIDT_ND_QUEUE on hardware: one flipped output bit on one device must fail exactly that device and core."""

import pytest
import torch
import ttnn

from tests.didt import test_ff1_matmul as ff1
from tt_py_test_utils_common.op_test_base import OpTestBase
from tt_py_test_utils_common.utility_functions import is_ttsim, run_for_blackhole

pytestmark = [
    run_for_blackhole("tile_hash is Blackhole only"),
    pytest.mark.skipif(is_ttsim(), reason="tile_hash is a hardware debug op; not run on the simulator"),
]

REFERENCE_RUNS = 10  # one per activation tensor
BAD_ITERATION = 2
BAD_OUTPUT = 5
ROW, COL = 4 * 32 + 7, 72 * 32 + 40  # ff1 gives each core 4 x 72 output tiles: this element is core (1, 1)'s


def _corrupting(monkeypatch, bad_call, bit=0):
    """Make ff1 flip one bit of BAD_OUTPUT's output at op call bad_call; returns the list the test object lands in."""
    made = []

    class Corrupting(ff1.FF1Test):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0
            made.append(self)

        def run_device_operation(self):
            out = super().run_device_operation()
            self.calls += 1
            if self.calls != bad_call:
                return out
            shards = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out.cpu())]
            raw = shards[BAD_OUTPUT].contiguous().view(torch.int16)
            raw[0, 0, ROW, COL] ^= -(2**15) if bit == 15 else 1 << bit
            host = ttnn.from_host_shards(
                [ttnn.from_torch(s, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) for s in shards],
                self.mesh_device.shape,
            )
            memory_config = out.memory_config()
            out.deallocate(True)
            return ttnn.to_device(host, self.mesh_device, memory_config=memory_config)

    monkeypatch.setenv("DIDT_ND_QUEUE", "3")
    monkeypatch.setattr(ff1, "FF1Test", Corrupting)
    return made


@pytest.mark.parametrize("mesh_device", [pytest.param((8, 4), id="galaxy")], indirect=True)
@pytest.mark.parametrize("bit", [0, 15], ids=["lsb", "sign"])
@pytest.mark.parametrize("interval", [1, 2])
def test_one_flipped_bit_is_found(mesh_device, monkeypatch, expect_error, bit, interval):
    made = _corrupting(monkeypatch, REFERENCE_RUNS + BAD_ITERATION + 1, bit)
    with expect_error(AssertionError, ""):  # the ND verdict is a bare assert
        ff1.test_ff1_matmul(mesh_device, False, ttnn.MathFidelity.LoFi, 5, interval)
    (test,) = made
    assert test.nd_core_hits == {test.device_ids[BAD_OUTPUT]: {(1, 1): 1}}


@pytest.mark.parametrize("mesh_device", [pytest.param((8, 4), id="galaxy")], indirect=True)
def test_a_bad_reference_counts_once(mesh_device, monkeypatch, expect_error):
    made = _corrupting(monkeypatch, 1)  # activation 0's reference run
    with expect_error(AssertionError, ""):
        ff1.test_ff1_matmul(mesh_device, False, ttnn.MathFidelity.LoFi, 40, 1)
    (test,) = made
    assert test.nd_core_hits == {test.device_ids[BAD_OUTPUT]: {(1, 1): 1}}


def _sweep(monkeypatch, mesh_device):
    """Two clocks, 5 iterations each: not a multiple of the queue, so a batch must stop at the end of a point."""
    defaults = {"freqs": [800, 1000], "sweep_iterations": 5, "vdd_offsets": [0], "devices": [BAD_OUTPUT]}
    monkeypatch.setattr(OpTestBase, "vf_sweep_defaults", defaults)
    ff1.test_ff1_matmul(mesh_device, False, ttnn.MathFidelity.LoFi, 5, 1)


@pytest.mark.parametrize("mesh_device", [pytest.param((8, 4), id="galaxy")], indirect=True)
def test_sweep_blames_only_the_point_with_the_flipped_bit(mesh_device, monkeypatch, expect_error):
    made = _corrupting(monkeypatch, REFERENCE_RUNS + 5 + 1)  # the first iteration of the second point
    with expect_error(AssertionError, ""):
        _sweep(monkeypatch, mesh_device)
    (test,) = made
    first, second = test._sweep_steps
    assert (first["mhz"], first["checks"], sum(first["nd"])) == (800, 5, 0)
    assert (second["mhz"], second["checks"], sum(second["nd"])) == (1000, 5, 1)
    assert second["nd"][BAD_OUTPUT] == 1 and second["cores"][BAD_OUTPUT] == {(1, 1): 1}


@pytest.mark.parametrize("mesh_device", [pytest.param((8, 4), id="galaxy")], indirect=True)
def test_sweep_outvotes_a_bad_reference(mesh_device, monkeypatch):
    made = _corrupting(monkeypatch, 1)  # activation 0's reference run
    _sweep(monkeypatch, mesh_device)
    (test,) = made
    assert [(s["checks"], sum(s["nd"])) for s in test._sweep_steps] == [(5, 0), (5, 0)]
