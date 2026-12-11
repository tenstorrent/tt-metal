# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import threading

import pytest
import torch

import ttnn


def skip_unless_loads_stage(device):
    # Without pinnable host memory a large load takes the mapped path, so a staging test would pass without staging.
    if not ttnn._ttnn.tensor._can_stage_loads(device):
        pytest.skip("this device cannot pin host memory, so large loads are not staged")


@pytest.mark.parametrize("mesh_device", [pytest.param((1, 2), id="1x2")], indirect=True)
def test_concurrent_large_loads_onto_two_submeshes(tmp_path, mesh_device):
    # Large loads onto different devices each have their own staging buffers but share the reader threads.
    # Loading onto two submeshes from two threads at once must still give each load its own file's bytes.
    skip_unless_loads_stage(mesh_device)
    submeshes = mesh_device.create_submeshes(ttnn.MeshShape(1, 1))[:2]
    shape = (1, 1, 1024, 9216)  # 36 MiB of float32, so every load is staged
    expected = []
    files = []
    for i in range(2):
        tensor = (torch.arange(shape[-1] * shape[-2], dtype=torch.float32) * (i + 1)).reshape(shape)
        file_name = tmp_path / f"large_{i}.tensorbin"
        ttnn.dump_tensor(str(file_name), ttnn.from_torch(tensor, dtype=ttnn.float32))
        expected.append(tensor)
        files.append(str(file_name))

    mismatches = []
    errors = []

    def load_repeatedly(i):
        try:
            for _ in range(6):
                result = ttnn.to_torch(ttnn.load_tensor(files[i], device=submeshes[i]))
                if not torch.equal(result, expected[i]):
                    mismatches.append(i)
        except Exception as e:  # surfaced below, since a thread's exception would otherwise be lost
            errors.append(e)

    threads = [threading.Thread(target=load_repeatedly, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, errors
    assert not mismatches, f"loads onto submeshes {mismatches} returned another file's bytes"


@pytest.mark.parametrize("mesh_device", [pytest.param((1, 2), id="1x2")], indirect=True)
def test_consecutive_sharded_loads_of_same_layout(tmp_path, mesh_device):
    # Files with the same shape and data type fit the staging buffers of the previous load exactly, so each load
    # reuses them as they are. Loading different files of one layout back to back, each split across the mesh,
    # catches a load that returns the previous file's bytes.
    skip_unless_loads_stage(mesh_device)
    shape = (1, 1, 2048, 9216)  # 72 MiB of float32, 36 MiB per device, so every load is staged
    files = []
    for i in range(2):
        tensor = (torch.arange(shape[-1] * shape[-2], dtype=torch.float32) * (i + 1)).reshape(shape)
        file_name = tmp_path / f"sharded_{i}.tensorbin"
        sharded = ttnn.from_torch(
            tensor, dtype=ttnn.float32, mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1)
        )
        ttnn.dump_tensor(str(file_name), sharded)
        files.append((str(file_name), tensor))
    files.append(files[0])

    for file_name, expected in files:
        loaded = ttnn.load_tensor(file_name, device=mesh_device)
        result = ttnn.to_torch(loaded, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=-1))
        assert torch.equal(result, expected)
