"""Lab: the QB ring's achieved link rate - ttnn.all_gather of 16 MB a chip over the 1 x 4 ring (2 links)."""
import pytest
import torch
import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [torus_x_device_params()], indirect=True)
@pytest.mark.parametrize("rows", [1024, 2048])
def test_linkrate(mesh_device, rows):
    x = torch.randn(1, 1, rows * 4, 8192).to(torch.bfloat16)
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=2), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for _ in range(4):
        y = ttnn.all_gather(t, dim=2, num_links=2, topology=ttnn.Topology.Ring)
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(y)
