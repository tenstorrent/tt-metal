import json, torch, ttnn
import ttnn.operations.gen_repeat.gen_repeat_program_descriptor as gd
import importlib

ns = importlib.import_module("ttnn.operations.gen_repeat.perf_experiments.sharded_out_ingress_split.noc_split")
dev = ttnn.open_device(device_id=0)


def hs(shape, x):
    return ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=ttnn.CoreGrid(x=x, y=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=False,
    )


x = ttnn.from_torch(
    torch.rand([1, 2, 128, 64]),
    dtype=ttnn.float32,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=hs((1, 2, 128, 64), 4),
)
out = ttnn.from_torch(
    torch.zeros([1, 2, 128, 128]),
    dtype=ttnn.float32,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=hs((1, 2, 128, 128), 4),
)
plan = gd._make_page_plan(x, out, [1, 2, 128, 64], [1, 1, 1, 2])
tr = ns._traffic(plan, x, out)
grid = dev.compute_with_storage_grid_size()
phys = {f"{cx},{cy}": ns._phys(dev, ttnn.CoreCoord(cx, cy)) for cx in range(grid.x) for cy in range(grid.y)}
json.dump(
    {"traffic": {f"{k[0]},{k[1]}": v for k, v in tr.items()}, "phys": phys},
    open(
        "/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0/ttnn/ttnn/operations/gen_repeat/perf_experiments/sharded_out_ingress_split/r0_traffic.json",
        "w",
    ),
)
print("cols", sorted(set(p[0] for p in phys.values())), "rows", sorted(set(p[1] for p in phys.values())))
ttnn.close_device(dev)
