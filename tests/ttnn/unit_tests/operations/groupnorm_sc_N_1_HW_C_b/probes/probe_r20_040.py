import torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import create_ttnn_input_tensor

device = ttnn.open_device(device_id=0)
x = (torch.arange(32).float().view(1, 1, 32, 1).expand(1, 1, 32, 32).contiguous() / 8).to(torch.bfloat16)
tt = create_ttnn_input_tensor(x, device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
y = ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(tt, 1)).float()
print("y[:4,0]", y[0, 0, :4, 0].tolist())
ttnn.close_device(device)
