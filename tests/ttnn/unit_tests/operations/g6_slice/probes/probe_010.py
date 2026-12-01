import torch, ttnn

dev = ttnn.open_device(device_id=0)
mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
print("L1 banks", mv.num_banks, "grid", dev.compute_with_storage_grid_size())
nb = mv.num_banks
t = ttnn.from_torch(
    torch.zeros(1, 1, 32 * nb, 32, dtype=torch.bfloat16),
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.L1_MEMORY_CONFIG,
)
print("addr", t.buffer_address())
pages = [p for p in ttnn._ttnn.reports.get_buffer_pages(dev) if p.address == t.buffer_address()]
pages.sort(key=lambda p: p.page_index)
for p in pages[:12]:
    print(p.page_index, p.bank_id, p.core_x, p.core_y, p.page_address)
print(len(pages))
w = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
print("phys of logical 0,0", w)
ttnn.close_device(dev)
