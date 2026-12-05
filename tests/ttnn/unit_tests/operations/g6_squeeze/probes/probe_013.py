"""Perf 1 host-path probe (run through scripts/tt-probe.sh g6_squeeze < this file)."""


def main():
    import gc, torch, ttnn
    from ttnn.operations.g6_squeeze import g6_squeeze

    dev = ttnn.open_device(device_id=0)

    def mk(seed):
        torch.manual_seed(seed)
        t = torch.randn(1, 1, 64, 64).bfloat16()
        return t, ttnn.from_torch(
            t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    t, x = mk(1)
    print("LIFE x addr", x.buffer_address(), "alloc", x.is_allocated())
    v = g6_squeeze(x, 0)
    print("LIFE v addr", v.buffer_address())
    del v
    gc.collect()
    print("LIFE after del view: x allocated", x.is_allocated())
    t2, y = mk(2)
    print("LIFE y addr", y.buffer_address(), "x intact", torch.equal(ttnn.to_torch(x), t))
    # case 2: input dies first, view kept
    t3, z = mk(3)
    w = g6_squeeze(z, 0)
    za = z.buffer_address()
    del z
    gc.collect()
    t4, q = mk(4)
    print("LIFE z addr", za, "q addr", q.buffer_address(), "w intact", torch.equal(ttnn.to_torch(w), t3.squeeze(0)))
    # case 3: deallocate input explicitly
    t5, r = mk(5)
    s = g6_squeeze(r, 0)
    ttnn.deallocate(r)
    print("LIFE after deallocate(input): view allocated", s.is_allocated())
    ttnn.close_device(dev)


main()
