import torch, ttnn, numpy as np

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))


def tryit(name, *a, **k):
    try:
        t = ttnn.arange(*a, **k)
        print(name, "OK", list(t.shape), list(t.padded_shape), t.dtype, ttnn.is_tensor_storage_on_device(t))
    except Exception as e:
        print(name, "ERR", type(e).__name__, str(e).split("\n")[0][:150])


for kw in [
    "queue_id",
    "cq_id",
    "mesh_device",
    "foo",
    "sub_core_grids",
    "output_tensor",
    "optional_output_tensor",
    "mesh_mapper",
]:
    tryit("kw_" + kw, 0, 10, device=dev, **{kw: 0})
tryit("end_pos_dtype", 10, dtype=ttnn.float32)
tryit("kw_start_end", start=0, end=10)
tryit("np_int", np.int64(3), np.int32(10))
tryit("torch_int", torch.tensor(3), 10)
tryit("str", "3", 10)
tryit("dev_pos", 0, 10, 1, dev)
tryit("step0_bad_dtype", 0, 10, 0, dtype=ttnn.bfloat8_b, device=dev)
tryit("wrongdir_bad_dtype", 10, 0, 1, dtype=ttnn.bfloat8_b, device=dev)
tryit("empty_bad_dtype", 0, 0, 1, dtype=ttnn.bfloat8_b, device=dev)
tryit("nodev_bad_dtype", 0, 10, dtype=ttnn.bfloat8_b)
tryit("nodev_step0", 0, 10, 0)
tryit("nodev_empty", 0, 0)
tryit("nodev_empty_tile", 0, 0, layout=ttnn.TILE_LAYOUT)
tryit("dev_kw_none", 0, 10, device=None)
tryit("huge_n", 0, 2**40, 1, device=dev, dtype=ttnn.uint32)
tryit("start_kw_only_end_kw", end=5, step=2)
for lay in [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT]:
    for n in [0, 1, 38]:
        try:
            spec = ttnn.TensorSpec(ttnn.Shape([n]), ttnn.bfloat16, lay, ttnn.DRAM_MEMORY_CONFIG)
            t = ttnn.allocate_tensor_on_device(spec, dev)
            print("alloc", n, lay, list(t.shape), list(t.padded_shape), t.buffer_num_pages() if n else "-")
        except Exception as e:
            print("alloc ERR", n, lay, type(e).__name__, str(e)[:150])
for lay in [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT]:
    for n in [0, 10]:
        try:
            h = ttnn.from_torch(torch.arange(n).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=lay)
            print("host", n, lay, list(h.shape), list(h.padded_shape))
        except Exception as e:
            print("host ERR", n, lay, type(e).__name__, str(e)[:150])
ttnn.close_mesh_device(dev)
