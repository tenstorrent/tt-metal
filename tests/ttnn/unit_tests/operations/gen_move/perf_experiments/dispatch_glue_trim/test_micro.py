"""dispatch_glue_trim: micro-costs of the glue primitives (host only, loops of N)."""
import importlib, time
import torch, ttnn
from eval.golden_tests.gen_move import helpers as H

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
pc = time.perf_counter_ns
N = 5000


def per(f):
    best = []
    for _ in range(5):
        t0 = pc()
        for _ in range(N):
            f()
        best.append((pc() - t0) / N / 1e3)
    return min(best)


def test_micro(device):
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    x, keep = H.build_setup("above_half", tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    e = G._entry(x, None)
    prog = e.main
    desc = prog.descriptor(1000, 2000)
    handles = [k.common_runtime_args for k in desc.kernels]
    print("\nhandle type", type(handles[0]), [m for m in dir(handles[0]) if not m.startswith("__")])
    topo = x.tensor_topology()
    y = ttnn.allocate_tensor_on_device(x.spec, device)
    ytopo = y.tensor_topology()
    print("topo x", topo, "fresh", ytopo, "eq", topo == ytopo)
    r = {}
    r["stage_wins_call"] = per(lambda: G._pd.l1_stage_wins(e.region, 4352))
    thr = e.region // 4
    r["int_cmp"] = per(lambda: -thr <= 4352 <= thr)
    r["topology_read"] = per(lambda: x.tensor_topology())
    r["topology_update"] = per(lambda: y.update_tensor_topology(topo))
    r["topology_eq"] = per(lambda: topo == ytopo)
    r["topology_ne"] = per(lambda: topo != ytopo)
    r["descriptor_now"] = per(lambda: prog.descriptor(1000, 2000))
    h0, h1 = handles

    def p2():
        h0[0] = 1000
        h0[1] = 2000
        h1[0] = 1000
        h1[1] = 2000

    r["setitem4"] = per(p2)
    try:

        def ps():
            h0[:] = (1000, 2000)
            h1[:] = (1000, 2000)

        ps()
        r["slice2"] = per(ps)
    except Exception as ex:
        print("slice fail", ex)
    k0, k1 = desc.kernels
    try:

        def pa():
            k0.common_runtime_args = [1000, 2000]
            k1.common_runtime_args = [1000, 2000]

        pa()
        r["attr_assign2"] = per(pa)
        print("attr assign keeps handle valid:", list(h0), list(desc.kernels[0].common_runtime_args))
    except Exception as ex:
        print("attr fail", ex)
    last = [(1000, 2000)]

    def pskip():
        if (1000, 2000) != last[0]:
            pass

    r["skip_cmp"] = per(pskip)
    r["dict_plan"] = per(lambda: {"plan": "one_program", "kind": "l1_self", "d": 4352, "regime": "ordered_up"})
    r["tuple_plan"] = per(lambda: ("l1_self", 4352, "ordered_up"))
    r["buffer_address"] = per(lambda: y.buffer_address())
    r["device"] = per(lambda: x.device())
    print("MICRO " + " ".join(f"{k}={v:.3f}" for k, v in r.items()))
    ttnn.deallocate(y)
    ttnn.deallocate(x)
    for k in keep:
        ttnn.deallocate(k)
