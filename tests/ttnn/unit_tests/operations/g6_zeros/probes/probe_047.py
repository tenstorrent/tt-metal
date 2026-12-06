import ttnn
from ttnn.operations.g6_zeros import g6_zeros

device = ttnn.open_device(device_id=0)
grid = device.compute_with_storage_grid_size()
first = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, 0))})
rest = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
m = device.create_sub_device_manager([ttnn.SubDevice([first]), ttnn.SubDevice([rest])], 0)
print("MID", repr(m), str(m), hash(m), [a for a in dir(m) if not a.startswith("__")])
device.load_sub_device_manager(m)
try:
    g6_zeros([1, 1, 32, 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    print("NO ERROR")
except Exception as e:
    print("ERR", str(e)[:300])
device.clear_loaded_sub_device_manager()
device.remove_sub_device_manager(m)
ttnn.close_device(device)
