import torch, ttnn

device = ttnn.open_device(device_id=0)
base = ttnn.device.get_allocator_base_address(device, ttnn.BufferType.L1)
mv = ttnn.device.get_memory_view(device, ttnn.BufferType.L1)
print(
    "CASE base",
    base,
    "bank",
    mv.total_bytes_per_bank,
    "free",
    mv.total_bytes_free_per_bank,
    [dict(b) for b in mv.block_table][:3],
)
t = ttnn.from_torch(
    torch.zeros(1024, 1024, dtype=torch.bfloat16),
    layout=ttnn.TILE_LAYOUT,
    device=device,
    memory_config=ttnn.L1_MEMORY_CONFIG,
)
print("CASE tensor addr", t.buffer_address())
mv = ttnn.device.get_memory_view(device, ttnn.BufferType.L1)
print("CASE", [dict(b) for b in mv.block_table][:4])
ttnn.close_device(device)
