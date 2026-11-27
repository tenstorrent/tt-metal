import torch, ttnn
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

device = ttnn.open_device(device_id=0)
a = ttnn.from_torch(torch.randn(512, 512), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
b = ttnn.from_torch(torch.randn(512, 512), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
out = ttnn.from_torch(torch.randn(512, 512), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
orig = PD.choose_subblock
for stc in (True, False):
    PD.SPLIT_TRAILING_OUTPUT = stc
    PD.choose_subblock = lambda bm, bn, dl, geom=None: (2, 2)
    PD.NONE_RAW_WALK = False
    PD.DEST16_NO_RELOAD = False
    PD.SINGLE_WALK_K_BLOCKS = 2
    PD.DEST16_BLOCK_K_MAX = 8
    g, gr, bl, _ = PD.plan(a, b, out, False, device, math_fidelity=ttnn.MathFidelity.HiFi2)
    print("STC", stc, "reload:", gr, bl)
    PD.SINGLE_WALK_K_BLOCKS = 1
    PD.DEST16_BLOCK_K_MAX = 16
    g, gr, bl, _ = PD.plan(a, b, out, False, device, math_fidelity=ttnn.MathFidelity.HiFi2)
    print("STC", stc, "onechain:", gr, bl)
ttnn.close_device(device)
