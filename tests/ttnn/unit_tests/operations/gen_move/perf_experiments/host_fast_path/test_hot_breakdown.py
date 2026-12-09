"""Stage breakdown of the fast path's hot call (fast_desc_raw) at d = 0 and d != 0."""
import importlib, os, statistics, sys, time
import pytest, torch, ttnn
from eval.golden_tests.gen_move import helpers as H

sys.path.insert(0, os.path.dirname(__file__))
import gen_move_fast as F  # noqa: E402

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
pc = time.perf_counter


@pytest.mark.parametrize("hole", ["none", "above_half"])
def test_hot_breakdown(hole, device):
    F.PREBUILT_DESC, F.RAW_BINDINGS = True, True
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    st = {
        k: []
        for k in (
            "checks",
            "mc",
            "spec",
            "pages",
            "knobs",
            "tuple",
            "dict_get",
            "spec_eq",
            "supported",
            "pre_misc",
            "dealloc",
            "alloc",
            "post",
        )
    }
    for i in range(43):
        x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        ttnn.synchronize_device(device)
        if i == 0:
            ttnn.deallocate(F.gen_move(x))
            [ttnn.deallocate(k) for k in keep]
            continue
        t0 = pc()
        ok = isinstance(x, ttnn.Tensor) and x.storage_type() == ttnn.StorageType.DEVICE and x.is_allocated()
        t1 = pc()
        in_mc = x.memory_config()
        ta = pc()
        spec = x.spec
        tb = pc()
        npg = x.buffer_num_pages()
        psz = x.buffer_page_size()
        tc = pc()
        kn = F._knobs()
        td = pc()
        key = (None, in_mc, npg, psz, kn)
        t2 = pc()
        b = F._FAST.get(key)
        te = pc()
        e = b[0]
        eq = e.spec == spec
        tf = pc()
        _ = (
            G.INPUT_TAGGERS
            or G.EXCLUSIONS
            or e.dtype not in G.SUPPORTED["dtype"]
            or e.layout not in G.SUPPORTED["layout"]
        )
        t3 = pc()
        dev = x.device()
        src = x.buffer_address()
        t4 = pc()
        F._raw_dealloc(x, True)
        x.is_allocated()
        t5 = pc()
        out = F._raw_alloc(e.out_spec, dev)
        t6 = pc()
        d = out.buffer_address() - src
        if d:
            G._LAST_PLAN = {"plan": "one_program", "kind": "l1_self", "d": d, "regime": "x"}
            out.update_tensor_topology(x.tensor_topology())
            out = F._raw_generic([out], e.main.descriptor(src, src + d))
        else:
            G._LAST_PLAN = {"plan": "no_program", "d": 0, "regime": None}
        t7 = pc()
        ttnn.synchronize_device(device)
        if i >= 3:
            for k, a, b in (
                ("checks", t0, t1),
                ("mc", t1, ta),
                ("spec", ta, tb),
                ("pages", tb, tc),
                ("knobs", tc, td),
                ("tuple", td, t2),
                ("dict_get", t2, te),
                ("spec_eq", te, tf),
                ("supported", tf, t3),
                ("pre_misc", t3, t4),
                ("dealloc", t4, t5),
                ("alloc", t5, t6),
                ("post", t6, t7),
            ):
                st[k].append((b - a) * 1e6)
        ttnn.deallocate(out)
        [ttnn.deallocate(k) for k in keep]
    tot = 0
    for k, v in st.items():
        m = statistics.median(v)
        tot += m
        print(f"\nHOT hole={hole} {k} {m:.2f} us", flush=True)
    print(f"\nHOT hole={hole} sum_of_medians {tot:.1f} us", flush=True)
