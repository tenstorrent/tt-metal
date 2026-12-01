# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""chain_affine_transforms follows the chronological SP rank order from actual_start on real mesh coordinates.

Keep mesh tests separate from the ordinary tests' module-scoped device fixture.
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import make_actual_start
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate
from tests.ttnn.nightly.unit_tests.operations.experimental.kda.recurrent_chunk_scan_test_utils import initial_state
from tests.ttnn.nightly.unit_tests.operations.experimental.kda.sequence_parallel_test_utils import (
    assert_immutable,
    device_shards,
    sp_rank,
)

pytestmark = run_for_blackhole()


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("axis", [0, 1])
def test_sp_chain_affine_transforms_order(mesh_device, axis):
    """Every rank's entry state and the final carry follow the chronological rank order from actual_start."""
    heads, key_dim, value_dim, local_rows = 2, 64, 96, 64
    sp_size = tuple(mesh_device.shape)[axis]
    generator = torch.Generator().manual_seed(4127)
    eye = torch.eye(key_dim).expand(sp_size, heads, -1, -1)
    # Non-commuting, BF16-representable transitions: a reordered chain fails loudly.
    # Complement form: the op takes E = A - I.
    e = (-0.1 * eye + 0.05 * torch.randn(sp_size, heads, key_dim, key_dim, generator=generator)).bfloat16().float()
    b = (0.05 * torch.randn(sp_size, heads, key_dim, value_dim, generator=generator)).bfloat16().float()
    seed = initial_state(heads, key_dim, value_dim)
    transforms = ttnn.from_torch(
        torch.cat([e, b], dim=-1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    initial = ttnn.from_torch(
        seed,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    before = [device_shards(transforms), device_shards(initial)]
    # Aligned and split starts on every first rank, plus one past the mesh span that wraps.
    starts = [first_rank * local_rows + offset for first_rank in range(sp_size) for offset in (0, 32)]
    starts.append((sp_size + 1) * local_rows + 32)
    for start in starts:
        first_rank = (start // local_rows) % sp_size
        carry = seed
        entries = {}
        for step in range(sp_size):
            rank = (first_rank + step) % sp_size
            entries[rank] = carry
            carry = carry + (e[rank] @ carry + b[rank])
        entry, final = ttnn.experimental.kda.chain_affine_transforms(
            transforms,
            initial,
            actual_start=make_actual_start(mesh_device, start),
            local_rows=local_rows,
            sequence_parallel_axis=axis,
        )
        for index, (local_entry, local_final) in enumerate(
            zip(device_shards(entry), device_shards(final), strict=True)
        ):
            rank = sp_rank(index, mesh_device, axis)
            label = f"axis={axis} start={start} rank={rank} device={index}"
            assert_accurate(
                entries[rank], local_entry, name=f"entry {label}", pcc_threshold=0.999, nrmse_threshold=0.009
            )
            assert_accurate(carry, local_final, name=f"final {label}", pcc_threshold=0.999, nrmse_threshold=0.01)
    assert_immutable([transforms, initial], before)
