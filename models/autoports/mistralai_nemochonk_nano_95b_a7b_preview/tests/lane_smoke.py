import os, torch, ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.common import open_mesh, close_mesh, replicate, to_torch_chip
print("visible", os.environ.get("TT_VISIBLE_DEVICES"), "mesh", os.environ.get("NEMOCHONK_MESH"), "ndev", ttnn.get_num_devices())
m = open_mesh()
x = replicate(m, torch.ones(1, 1, 32, 32))
print("ok", to_torch_chip(ttnn.add(x, x)).sum().item(), m.shape)
close_mesh(m)
