# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""DIDT_ND_QUEUE on hardware: one flipped output bit on one device must fail exactly that device and core."""

import pytest
import torch
import ttnn

from tests.didt import test_ff1_matmul as ff1

REFERENCE_RUNS = 10  # one per activation tensor
BAD_ITERATION = 2
BAD_OUTPUT = 5
ROW, COL = 4 * 32 + 7, 72 * 32 + 40  # ff1 gives each core 4 x 72 output tiles: this element is core (1, 1)'s


@pytest.mark.parametrize("mesh_device", [pytest.param((8, 4), id="galaxy")], indirect=True)
@pytest.mark.parametrize("bit", [0, 15], ids=["lsb", "sign"])
@pytest.mark.parametrize("interval", [1, 2])
def test_one_flipped_bit_is_found(mesh_device, monkeypatch, expect_error, bit, interval):
    made = []

    class Corrupting(ff1.FF1Test):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0
            made.append(self)

        def run_device_operation(self):
            out = super().run_device_operation()
            self.calls += 1
            if self.calls != REFERENCE_RUNS + BAD_ITERATION + 1:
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
    with expect_error(AssertionError, ""):  # the ND verdict is a bare assert
        ff1.test_ff1_matmul(mesh_device, False, ttnn.MathFidelity.LoFi, 5, interval)
    (test,) = made
    assert test.nd_core_hits == {test.device_ids[BAD_OUTPUT]: {(1, 1): 1}}
