import ttnn

dev = ttnn.open_device(device_id=0)
nx, ny = 17, 12
virt = lambda c: (lambda v: (v.x, v.y))(dev.worker_core_from_logical_core(c))
w0 = [virt(c) for c in ttnn.get_optimal_dram_bank_to_logical_worker_assignment(dev, ttnn.NOC.NOC_0)]
w1 = [virt(c) for c in ttnn.get_optimal_dram_bank_to_logical_worker_assignment(dev, ttnn.NOC.NOC_1)]
print("H w0", w0)
print("H w1", w1)


def hops1(c, wk):
    return (c[1] - wk[1]) % ny + (c[0] - wk[0]) % nx + 0.5


def hops0(c, wk):
    return ((wk[0] - c[0]) % nx - 0.5) % nx + (wk[1] - c[1]) % ny


g = dev.compute_with_storage_grid_size()
for y in range(g.y):
    r0 = []
    r1 = []
    for x in range(g.x):
        c = virt(ttnn.CoreCoord(x, y))
        r0.append(sum(hops0(c, w) for w in w0) / 8)
        r1.append(sum(hops1(c, w) for w in w1) / 8)
    print(
        "H row",
        y,
        virt(ttnn.CoreCoord(0, y))[1],
        "h0 avg %.1f" % (sum(r0) / len(r0)),
        "h1 avg %.1f" % (sum(r1) / len(r1)),
    )
ttnn.close_device(dev)
