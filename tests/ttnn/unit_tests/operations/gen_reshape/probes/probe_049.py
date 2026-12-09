import ttnn

dev = ttnn.open_device(device_id=0)
base = ttnn._ttnn.device.GetAllocatorBaseAddress(dev, ttnn.BufferType.L1)
v = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
print(
    "R12 base",
    base,
    "total",
    v.total_bytes_per_bank,
    "free",
    v.largest_contiguous_bytes_free_per_bank,
    "blocks",
    v.block_table[:4],
)
p = (v.largest_contiguous_bytes_free_per_bank - 5120) // 16
h = ttnn.allocate_tensor_on_device(
    ttnn.Shape((p * v.num_banks, 8)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
)
v = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
print("R12 hog addr", h.buffer_address(), "free", v.largest_contiguous_bytes_free_per_bank, "blocks", v.block_table)
h2 = ttnn.allocate_tensor_on_device(
    ttnn.Shape((110 * 4, 8)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
)
ttnn.deallocate(h)
v = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
print("R12 h2 addr", h2.buffer_address(), "free", v.largest_contiguous_bytes_free_per_bank, "blocks", v.block_table)
ttnn.close_device(dev)
