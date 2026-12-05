import torch, ttnn
from ttnn.operations.g6_ones.g6_ones_program_descriptor import get_program_descriptor

dev = ttnn.open_device(device_id=0)
ONE = {ttnn.bfloat16: (0x3F80, torch.int16), ttnn.float32: (0x3F800000, torch.int32), ttnn.uint32: (1, torch.int32)}
for shape, dt, lay in [
    ((1, 1, 32, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 512, 3072), ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 1, 5120), ttnn.float32, ttnn.TILE_LAYOUT),
    ((1, 1, 1024), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
]:
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dt, lay, dev, ttnn.DRAM_MEMORY_CONFIG)
    out = ttnn.generic_op([out], get_program_descriptor(dev, out))
    h = ttnn.to_torch(out).contiguous().view(ONE[dt][1])
    print("CASE", shape, dt, "wrong=", int((h != ONE[dt][0]).sum()))
ttnn.close_device(dev)
