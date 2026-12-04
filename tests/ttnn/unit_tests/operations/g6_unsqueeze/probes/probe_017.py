import torch, ttnn

dev = ttnn.open_device(device_id=0)
for shape, dim in [((57, 83), 1), ((40, 70), 1)]:
    x = torch.rand(shape, dtype=torch.bfloat16) + 1
    t = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=dev)
    t = ttnn.fill_implicit_tile_padding(t, 7.0)
    o = ttnn.unsqueeze(t, dim)
    p = o.cpu().to_torch_with_padded_shape()
    print("CASE", shape, p.shape, "row0 pad cols", p[:, 0, shape[1] :].unique()[:5], "rows1+", p[:, 1:, :].unique()[:5])
print("CASE align", dev.allocator().get_alignment(ttnn.BufferType.DRAM) if hasattr(dev, "allocator") else None)
ttnn.close_device(dev)
