import torch, ttnn
from eval.golden_tests._ccl.mesh_fixtures import FabricMeshCache
from eval.golden_tests._ccl.topology import per_axis_fabric_config as fabric_config_for
from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter_program_descriptor as pd

cache = FabricMeshCache()
mesh = cache.get(fabric_config_for(ttnn.Topology.Linear, 1))
pd._PLAN_OVERRIDES["kb"] = 2
R, C = tuple(mesh.shape)
a = torch.randn((R, C, 1, 1, 640, 2048)).to(torch.bfloat16)
w = (torch.randn((R, C, 2048, 7168)) * 2048**-0.5).to(torch.bfloat16)
ta = create_ttnn_input_tensor(a, mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
tw = create_ttnn_input_tensor(w, mesh, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
ttnn.synchronize_device(mesh)
print("PROBE inputs ready", flush=True)
out = matmul_reduce_scatter(ta, tw, cluster_axis=1, scatter_dim=-1, topology=ttnn.Topology.Linear, num_links=2)
ttnn.synchronize_device(mesh)
print("PROBE op done", flush=True)
cache.close()
