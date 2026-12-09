"""Per-step host cost of the graduated fast path at d = 0 (perf tournament 1, post-integration)."""
import importlib, time, statistics
import torch, ttnn
from eval.golden_tests.gen_move import helpers as H

G = importlib.import_module("ttnn.operations.gen_move.gen_move")


def test_fast_entry_steps(device):
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)

    def run(f, n=40):
        ts = []
        for i in range(n + 3):
            x, keep = H.build_setup("none", tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            ttnn.synchronize_device(device)
            t0 = time.perf_counter()
            r = f(x)
            t1 = time.perf_counter()
            for t in [x] + keep + ([r] if isinstance(r, ttnn.Tensor) else []):
                if t.is_allocated():
                    ttnn.deallocate(t)
            if i >= 3:
                ts.append((t1 - t0) * 1e6)
        return statistics.median(ts)

    G.gen_move(H.build_setup("none", tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)[0])
    steps = {
        "entry": lambda x: G._entry(x, None),
        "knobs": lambda x: G._knobs(G._pd),
        "spec": lambda x: x.spec,
        "num_pages+page_size": lambda x: (x.buffer_num_pages(), x.buffer_page_size()),
        "storage+allocated": lambda x: (x.storage_type(), x.is_allocated()),
        "device+addr": lambda x: (x.device(), x.buffer_address()),
        "dealloc_raw": lambda x: G._raw_deallocate(x, True),
        "full_gen": lambda x: G.gen_move(x),
        "full_stock": lambda x: ttnn.move(x),
    }
    for k, f in steps.items():
        print(f"\nFSTEP {k} {run(f):.2f} us", flush=True)
