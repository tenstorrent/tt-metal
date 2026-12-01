# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Recurrent chunk scan derives its SP reset from actual_start on real mesh coordinates.

Every physical rank and TP replica is checked. Keep mesh tests separate from the ordinary tests' module-scoped
device fixture.
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import make_actual_start
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate
from tests.ttnn.nightly.unit_tests.operations.experimental.kda.recurrent_chunk_scan_test_utils import (
    device_protocol,
    host_protocol,
    initial_state,
    recurrent_oracle,
    to_device,
)
from tests.ttnn.nightly.unit_tests.operations.experimental.kda.sequence_parallel_test_utils import (
    device_shards,
    sp_rank,
)

pytestmark = run_for_blackhole()


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
def test_reset_replaces_large_carry_exactly(mesh_device):
    """A unit seed must survive replacement of a 2**26 carry without cancellation."""
    host = list(host_protocol(1, 2, 32, 32))
    for tensor in host:
        tensor.zero_()
    host[2][:] = torch.eye(32)
    host[5].fill_(0)  # complement form: final_decay = expm1(0) means no decay
    host[6][:] = torch.eye(32)
    inputs = device_protocol(host, mesh_device)
    seed = to_device(torch.full((1, 32, 32), float(2**26)), mesh_device)
    tail = to_device(torch.ones(1, 32, 32), mesh_device)
    output, final_state = ttnn.experimental.kda.recurrent_chunk_scan(
        *inputs, seed, tail_entry_states=tail, actual_start=make_actual_start(mesh_device, 32), sequence_parallel_axis=0
    )
    for index, (y, state) in enumerate(zip(device_shards(output), device_shards(final_state), strict=True)):
        expected = 1.0 if sp_rank(index, mesh_device, 0) == 0 else float(2**26)
        assert torch.equal(state, torch.full_like(state, expected))
        assert torch.equal(y[:, 32:], torch.full_like(y[:, 32:], expected))


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("key_dim,value_dim", [(32, 128), (128, 32)])
def test_sp_rectangular_recurrent_reset(mesh_device, axis, key_dim, value_dim):
    """A distant tail seed detects both missing and unintended resets."""
    host = host_protocol(2, 5, key_dim, value_dim)
    head_seed = initial_state(2, key_dim, value_dim)
    tail_seed = 20 * initial_state(2, key_dim, value_dim, seed=789)
    inputs = device_protocol(host, mesh_device)
    head_tt, tail_tt = to_device(head_seed, mesh_device), to_device(tail_seed, mesh_device)
    for first_rank in range(tuple(mesh_device.shape)[axis]):
        for split in (1, 2, 4):
            actual_start = make_actual_start(mesh_device, first_rank * 160 + 160 - split * 32)
            output, state = ttnn.experimental.kda.recurrent_chunk_scan(
                *inputs, head_tt, tail_entry_states=tail_tt, actual_start=actual_start, sequence_parallel_axis=axis
            )
            head_output, _ = recurrent_oracle(tuple(t[:, :split] for t in host), head_seed)
            tail_output, tail_final = recurrent_oracle(tuple(t[:, split:] for t in host), tail_seed)
            ordinary = recurrent_oracle(host, head_seed)
            for shard, (got_output, got_state) in enumerate(
                zip(device_shards(output), device_shards(state), strict=True)
            ):
                expected = (
                    (torch.cat((head_output, tail_output), dim=1), tail_final)
                    if sp_rank(shard, mesh_device, axis) == first_rank
                    else ordinary
                )
                for golden, got in zip(expected, (got_output, got_state), strict=True):
                    assert_accurate(
                        golden,
                        got,
                        name=f"rectangular reset rank={first_rank} split={split}",
                        nrmse_threshold=0.007,
                        pcc_threshold=0.999,
                    )
            for tensor in (actual_start, output, state):
                ttnn.deallocate(tensor)
