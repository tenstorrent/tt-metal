import torch, ttnn
from ttnn.operations.g6_untilize import g6_untilize

dev = ttnn.open_device(device_id=0)
x = torch.arange(64 * 64, dtype=torch.int32).reshape(1, 1, 64, 64) % 251
x = x.to(torch.uint8)
t = ttnn.from_torch(x, dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=dev)
print("U8 tile_size", t.tile.get_tile_size(ttnn.uint8), t.element_size())
got = ttnn.to_torch(g6_untilize(t))
print("U8 dtype", got.dtype, got.shape)
print("U8 row0 got", got[0, 0, 0, :40].tolist())
print("U8 row0 exp", x[0, 0, 0, :40].tolist())
print("U8 row1 got", got[0, 0, 1, :40].tolist())
print("U8 row1 exp", x[0, 0, 1, :40].tolist())
print("U8 neq", (got != x).sum().item(), "of", x.numel())
ttnn.close_device(dev)
