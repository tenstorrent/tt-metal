# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Program-cache hits of the ternary ops on two submeshes of one mesh.

A hit re-applies the per-core runtime args only when they differ from the rows the cached program holds. The record of
those rows is keyed by mesh device, program hash and dispatch coordinate. Each submesh has its own program cache, so the
same call on the other submesh must never find this submesh's record. The calls change the scalar, or the shape at the
same volume, on one submesh, then make the same change on the other submesh. Each device's output is compared with torch.
"""

import pytest
import torch

import ttnn

OPS = ["where_tts", "addcmul", "lerp"]
SCALARS = {"where_tts": (2.5, -7.0), "addcmul": (0.5, -2.0), "lerp": (0.25, 0.75)}  # exact in bfloat16
SHAPES = ((1, 1, 256, 128), (2, 1, 128, 128))  # one volume: one program, different per-core args

# (submesh, scalar index, shape index). Calls 1 and 2 build one program per submesh. Call 4 makes the change that
# call 3 made on submesh 0, and a shared record would skip it. Calls 5 to 8 do the same for a new shape.
CALLS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0)]


def _inputs(op, shape, seed):
    torch.manual_seed(seed)
    if op == "where_tts":
        return [torch.randint(0, 2, shape).to(torch.bfloat16), torch.randn(shape, dtype=torch.bfloat16)]
    return [torch.randn(shape, dtype=torch.bfloat16) for _ in range(3 if op == "addcmul" else 2)]


def _run(op, tt_inputs, scalar):
    if op == "where_tts":
        return ttnn.where(*tt_inputs, scalar)
    if op == "addcmul":
        return ttnn.addcmul(*tt_inputs, value=scalar)
    return ttnn.lerp(*tt_inputs, scalar)


def _golden(op, inputs, scalar):
    x = [t.float() for t in inputs]
    if op == "where_tts":
        return torch.where(x[0] != 0, x[1], scalar)
    if op == "addcmul":
        return x[0] + scalar * x[1] * x[2]
    return torch.lerp(x[0], x[1], scalar)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("op", OPS)
def test_ternary_cache_hit_on_two_submeshes(mesh_device, op):
    submeshes = mesh_device.create_submeshes(ttnn.MeshShape(4, 4))
    assert len(submeshes) == 2
    for submesh in submeshes:
        submesh.disable_and_clear_program_cache()
        submesh.enable_program_cache()
    for seed, (index, scalar_index, shape_index) in enumerate(CALLS):
        submesh = submeshes[index]
        scalar = SCALARS[op][scalar_index]
        inputs = _inputs(op, SHAPES[shape_index], seed)
        tt_inputs = [
            ttnn.from_torch(
                t,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=submesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(submesh),
            )
            for t in inputs
        ]
        entries = submesh.num_program_cache_entries()
        out = _run(op, tt_inputs, scalar)
        built = submesh.num_program_cache_entries() - entries
        assert built == (1 if seed < 2 else 0), f"call {seed} on submesh {index} built {built} programs"
        golden = _golden(op, inputs, scalar)
        exact = op == "where_tts"
        for device, device_out in enumerate(ttnn.get_device_tensors(out)):
            torch.testing.assert_close(
                ttnn.to_torch(device_out).float(),
                golden,
                rtol=0 if exact else 1.6e-2,
                atol=0 if exact else 1e-1,
                msg=lambda m: f"call {seed} submesh {index} device {device}: {m}",
            )
