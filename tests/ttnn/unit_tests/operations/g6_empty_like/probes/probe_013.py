import torch, ttnn

device = ttnn.open_device(device_id=0)


def show(tag, fn):
    try:
        y = fn()
        print(tag, "OK", y.storage_type(), y.shape, y.padded_shape, y.dtype, y.layout, y.tensor_topology())
        return y
    except Exception as e:
        print(tag, "ERR", type(e).__name__, str(e).split("\n")[0][:300])


h = ttnn.from_torch(torch.ones(2, 1, 4, 4, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT)
y = show("host+dev", lambda: ttnn.empty_like(h, device=device))
if y is not None:
    print(
        "  mem",
        y.memory_config(),
        "spec eq ref",
        y.spec == ttnn.TensorSpec(h.shape, h.dtype, h.layout, ttnn.DRAM_MEMORY_CONFIG),
    )
y = show("host+dev+L1", lambda: ttnn.empty_like(h, device=device, memory_config=ttnn.L1_MEMORY_CONFIG))
print("host memcfg", h.memory_config() if hasattr(h, "memory_config") else None)
for r in [1, 2, 3, 5, 6, 8]:
    s = [3] * r
    xr = ttnn.from_torch(torch.ones(*s, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    show(f"rank{r}", lambda: ttnn.empty_like(xr))
show(
    "rank0",
    lambda: ttnn.empty_like(
        ttnn.from_torch(torch.tensor(1.0, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    ),
)
show(
    "zero vol RM",
    lambda: ttnn.empty_like(
        ttnn.from_torch(torch.ones(0, 4, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ),
)
show(
    "zero vol TILE",
    lambda: ttnn.empty_like(
        ttnn.from_torch(torch.ones(2, 0, 4, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    ),
)
for dt in [ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int32]:
    show(
        f"dt {dt}",
        lambda: ttnn.empty_like(
            h.to(device)
            if False
            else ttnn.from_torch(torch.ones(2, 4, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device),
            dtype=dt,
        ),
    )
xsh = ttnn.from_torch(
    torch.ones(1, 1, 32, 32, dtype=torch.bfloat16),
    layout=ttnn.TILE_LAYOUT,
    device=device,
    mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
)
print("xsh topo", xsh.tensor_topology())
y = show("shardmesh", lambda: ttnn.empty_like(xsh, layout=ttnn.TILE_LAYOUT))
a = ttnn.allocate_tensor_on_device(xsh.spec, device)
print("alloc topo", a.tensor_topology(), a.tensor_topology() == xsh.tensor_topology())
a.update_tensor_topology(xsh.tensor_topology())
print("after update", a.tensor_topology() == xsh.tensor_topology())
print("tt type", type(xsh.tensor_topology()))
x = ttnn.from_torch(torch.ones(2, 4, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
show(
    "dtype int5",
    lambda: ttnn.TensorSpec(x.shape, 5, x.layout, x.memory_config())
    and ttnn.allocate_tensor_on_device(ttnn.TensorSpec(x.shape, 5, x.layout, x.memory_config()), device),
)
ttnn.close_device(device)
