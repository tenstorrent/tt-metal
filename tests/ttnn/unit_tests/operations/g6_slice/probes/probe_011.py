import ttnn

d = ttnn.open_device(device_id=0)
print("X", [(x, str(d.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)))) for x in range(11)])
print("Y", [(y, str(d.worker_core_from_logical_core(ttnn.CoreCoord(0, y)))) for y in range(10)])
for n in dir(d):
    if "dram" in n.lower():
        print("attr", n)
try:
    print("dram grid", d.dram_grid_size())
    g = d.dram_grid_size()
    for x in range(g.x):
        for y in range(g.y):
            print(
                "dram",
                x,
                y,
                d.dram_core_from_logical_core(ttnn.CoreCoord(x, y))
                if hasattr(d, "dram_core_from_logical_core")
                else None,
            )
except Exception as e:
    print("err", e)
ttnn.close_device(d)
