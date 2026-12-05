import torch, ttnn
from ttnn.operations.g6_ones.g6_ones_program_descriptor import get_program_descriptor

dev = ttnn.open_device(device_id=0)
ONE = {ttnn.float32: 0x3F800000, ttnn.uint32: 1}
for shape, dt, lay in [
    ((1, 1, 1, 5120), ttnn.float32, ttnn.TILE_LAYOUT),
    ((1, 1, 1024), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
]:
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dt, lay, dev, ttnn.DRAM_MEMORY_CONFIG)
    out = ttnn.generic_op([out], get_program_descriptor(dev, out))
    h = ttnn.to_torch(out).contiguous().view(torch.int32)
    print("RESULT", shape, dt, "wrong=", int((h != ONE[dt]).sum()), h.shape)
ttnn.close_device(dev)
