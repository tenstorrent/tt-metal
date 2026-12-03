import torch, ttnn

dev = ttnn.open_device(device_id=0)
src = torch.arange(1 * 2 * 32 * 6, dtype=torch.float32).reshape(1, 2, 32, 6).to(torch.bfloat16)
x = ttnn.from_torch(src, layout=ttnn.TILE_LAYOUT)
y = ttnn.reshape(x, (1, 2, 8, 24))
n = ttnn.to_torch(y)
print("R native host tile:", list(y.shape), list(y.padded_shape), torch.equal(n, src.reshape(1, 2, 8, 24)))
print("R native row0:", n[0, 0, 0, :].tolist())
print("R torch  row0:", src.reshape(1, 2, 8, 24)[0, 0, 0, :].tolist())
p = y.to_torch_with_padded_shape() if hasattr(y, "to_torch_with_padded_shape") else None
print("R padded native [0,0,0,:32]:", p[0, 0, 0, :32].tolist() if p is not None else None)
xd = ttnn.from_torch(src, layout=ttnn.TILE_LAYOUT, device=dev)
yd = ttnn.reshape(xd, (1, 2, 8, 24))
print("R device:", torch.equal(ttnn.to_torch(yd), src.reshape(1, 2, 8, 24)))
# zero topology
z = ttnn.from_torch(torch.rand(0, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
zr = ttnn.reshape(z, (0, 1))
za = ttnn.allocate_tensor_on_device(
    ttnn.Shape([0, 1]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
)
print("R topo in   ", z.tensor_topology())
print("R topo native", zr.tensor_topology())
print("R topo alloc ", za.tensor_topology())
za.update_tensor_topology(z.tensor_topology()) if hasattr(za, "update_tensor_topology") else None
print("R topo upd  ", za.tensor_topology())
a2 = ttnn.allocate_tensor_on_device(
    ttnn.Shape([4, 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
)
print("R topo alloc nonzero", a2.tensor_topology())
r1 = ttnn.from_torch(torch.rand(32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
r1o = ttnn.reshape(r1, [1024])
print("R rank1 padded", list(r1o.padded_shape), r1o.cpu().to_torch_with_padded_shape().shape)
ttnn.close_device(dev)
