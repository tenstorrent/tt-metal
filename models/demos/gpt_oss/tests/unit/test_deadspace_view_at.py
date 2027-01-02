# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tt/dflash/deadspace.py view_at: a non-owning lockstep L1 view built with ttnn.experimental_create_sram_tensor_view.

An owner tensor is allocated L1-sharded on a 1x4 mesh; a second tensor gives the view's spec. view_at(other, owner
address) must allocate nothing, read back what a host copy wrote, per device, and work as an op input. On the owner's
cores (two_user.py's shared boundary slots) the view aliases the owner's bytes; on other cores (DeadSpace: the owner's
range is dead there) the owner keeps its bytes. Where the build still has the earlier Tensor.experimental_view_at_address
binding, both must give the same result.
"""

import pytest
import torch

import ttnn


def _sharded(mesh, x, grid, shard):
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=mc,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )


def _per_device(t):
    return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("ncores", [1, 6, 8], ids=["1core", "partial", "full"])
@pytest.mark.parametrize("same_cores", [True, False], ids=["alias", "dead"])
def test_view_at(mesh_device, ncores, same_cores):
    from models.demos.gpt_oss.tt.dflash.deadspace import view_at

    devs, rows, w = 4, 32 * ncores, 256
    a_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))])
    b_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(7, 1))])
    g = torch.Generator().manual_seed(ncores)
    zero = torch.zeros(devs, rows, w)
    owner = _sharded(mesh_device, zero, a_grid, [32, w])
    other = _sharded(mesh_device, zero, a_grid if same_cores else b_grid, [32, w])

    n_buffers = len(ttnn._ttnn.reports.get_buffers(mesh_device))
    v = view_at(other, owner.buffer_address())
    v_addr = v.buffer_address()
    assert v_addr == owner.buffer_address()
    assert len(ttnn._ttnn.reports.get_buffers(mesh_device)) == n_buffers, "the view allocated a buffer"

    x = torch.randn(devs, rows, w, generator=g).bfloat16().float()
    host = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0)
    )
    ttnn.copy_host_to_device_tensor(host, v)
    want_owner = x if same_cores else zero
    for d, y in enumerate(_per_device(owner)):
        assert torch.equal(y.float().reshape(rows, w), want_owner[d]), f"device {d}: owner bytes wrong"
    if hasattr(other, "experimental_view_at_address"):  # the earlier binding (not in ttnn main)
        old = other.experimental_view_at_address(owner.buffer_address())
        for d, (y, z) in enumerate(zip(_per_device(old), _per_device(v))):
            assert torch.equal(y, z), f"device {d}: differs from Tensor.experimental_view_at_address"
        ttnn.deallocate(old)
    for d, y in enumerate(_per_device(v)):
        assert torch.equal(y.float().reshape(rows, w), x[d]), f"device {d}: view read differs"

    # as an op input: moved to DRAM; then the view is dropped (frees nothing: the owner stays, bytes unchanged)
    dram = ttnn.to_memory_config(v, ttnn.DRAM_MEMORY_CONFIG)
    for d, y in enumerate(_per_device(dram)):
        assert torch.equal(y.float().reshape(rows, w), x[d]), f"device {d}: op on the view differs"
    ttnn.deallocate(v)
    assert owner.is_allocated() and owner.buffer_address() == v_addr
    for d, y in enumerate(_per_device(owner)):
        assert torch.equal(
            y.float().reshape(rows, w), want_owner[d]
        ), f"device {d}: owner changed after freeing the view"
    for t in (dram, owner, other):
        ttnn.deallocate(t)
