import time, statistics, importlib, torch, ttnn

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
from eval.golden_tests.gen_move import helpers as H

dev = ttnn.open_device(device_id=0)
try:
    print([m for m in dir(ttnn.Tensor) if not m.startswith("__")])
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    x, keep = H.build_setup("none", tin, dev, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    pc = time.perf_counter_ns
    spec = x.spec
    mc = x.memory_config()

    def T(name, f, n=2000):
        ts = []
        for _ in range(n):
            t0 = pc()
            f()
            ts.append(pc() - t0)
        print(f"COST {name:28s} {statistics.median(ts)/1e3:.3f} us")

    T("noop", lambda: None)
    T("isinstance", lambda: isinstance(x, ttnn.Tensor))
    T("storage_type", lambda: x.storage_type())
    T("storage_type==", lambda: x.storage_type() == G._DEVICE_STORAGE)
    T("is_allocated", lambda: x.is_allocated())
    T("spec", lambda: x.spec)
    T("memory_config()", lambda: x.memory_config())
    T("buffer_num_pages", lambda: x.buffer_num_pages())
    T("buffer_address", lambda: x.buffer_address())
    T("device()", lambda: x.device())
    T("dtype", lambda: x.dtype)
    T("layout", lambda: x.layout)
    T("shape", lambda: x.shape)
    T("knobs", lambda: G._knobs(G._pd))
    s2 = x.spec
    T("spec==spec", lambda: spec == s2)
    T("hash(mc)", lambda: hash(mc))
    T("dtype in SUPPORTED", lambda: x.dtype in G.SUPPORTED["dtype"])
    dt = x.dtype
    T("dt in SUPPORTED (stored)", lambda: dt in G.SUPPORTED["dtype"])
    T("tensor_topology", lambda: x.tensor_topology())
    T("_entry", lambda: G._entry(x, None))
    T("id(x)", lambda: id(x))
    print("dtype identical:", x.dtype is x.dtype, x.dtype is ttnn.bfloat8_b)
    # behaviours
    host = ttnn.from_torch(torch.randn(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    for nm, f in [
        ("host.is_allocated", lambda: host.is_allocated()),
        ("host.buffer_address", lambda: host.buffer_address()),
        ("host.device", lambda: host.device()),
        ("host.buffer_num_pages", lambda: host.buffer_num_pages()),
        ("host.spec", lambda: host.spec),
    ]:
        try:
            print("BEH", nm, "->", repr(f()))
        except Exception as e:
            print("BEH", nm, "RAISES", type(e).__name__, str(e)[:150])
    r = ttnn.from_torch(torch.randn(1, 1, 32, 32), dtype=ttnn.bfloat16, device=dev)
    ttnn.deallocate(r)
    for nm, f in [
        ("rel.storage_type", lambda: r.storage_type()),
        ("rel.is_allocated", lambda: r.is_allocated()),
        ("rel.buffer_address", lambda: r.buffer_address()),
        ("rel.device", lambda: r.device()),
        ("rel.buffer_num_pages", lambda: r.buffer_num_pages()),
        ("rel.spec", lambda: r.spec),
        ("rel.mc", lambda: r.memory_config()),
    ]:
        try:
            print("BEH", nm, "->", repr(f()))
        except Exception as e:
            print("BEH", nm, "RAISES", type(e).__name__, str(e)[:150])
    try:
        G._raw_deallocate(host, True)
        print("BEH dealloc(host) ok; host.is_allocated", host.is_allocated())
    except Exception as e:
        print("BEH dealloc(host) RAISES", type(e).__name__, str(e)[:150])
    ttnn.deallocate(x)
finally:
    ttnn.close_device(dev)
