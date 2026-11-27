import torch, ttnn
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul

device = ttnn.open_device(device_id=0)
torch.manual_seed(0)
a, b = torch.randn(512, 512), torch.randn(512, 512)
PD.SINGLE_WALK_K_BLOCKS = 1
PD.DEST16_BLOCK_K_MAX = 16
ta = ttnn.from_torch(a, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
tb = ttnn.from_torch(b, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False)
out = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=ttnn.float32)).double()
ref = ttnn.to_torch(ta).double() @ ttnn.to_torch(tb).double()
print("REL", ((out - ref).pow(2).mean().sqrt() / ref.std()).item())
ttnn.close_device(device)
