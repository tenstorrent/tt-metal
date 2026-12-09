"""Perf 2 step 1: per-step host time of one gen_move call (the real fast path, timestamped inline),
next to stock ttnn.move's whole call. c1 (1,1,2048,256) bfloat8_b, L1 block-sharded 8x8.
Run: scripts/run_safe_pytest.sh tests/ttnn/unit_tests/operations/gen_move/perf_experiments/host_breakdown_r2/test_steps_r2.py"""
import importlib, time, statistics
import pytest, torch, ttnn
from eval.golden_tests.gen_move import helpers as H

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
N = 60
pc = time.perf_counter_ns


def stepped(x):
    T = [pc()]
    e = G._entry(x, None)
    T.append(pc())
    device = x.device()
    T.append(pc())
    src = x.buffer_address()
    T.append(pc())
    G._raw_deallocate(x, True)
    T.append(pc())
    x.is_allocated()
    T.append(pc())
    out = G._raw_allocate(e.out_spec, device)
    T.append(pc())
    if e.no_program:
        return out, T
    dst = out.buffer_address()
    T.append(pc())
    d = dst - src
    if d == 0:
        return out, T
    G._pd.l1_stage_wins(e.region, d)
    T.append(pc())
    topo = x.tensor_topology()
    T.append(pc())
    desc = e.main.descriptor(src, dst)
    T.append(pc())
    out.update_tensor_topology(topo)
    T.append(pc())
    G._raw_generic_op([out], desc)
    T.append(pc())
    return out, T


NAMES = [
    "entry",
    "device",
    "src_addr",
    "dealloc",
    "is_alloc",
    "allocate",
    "dst_addr",
    "stage_wins",
    "topology",
    "descriptor",
    "upd_topology",
    "generic_op",
]


@pytest.mark.parametrize("hole", ["none", "above_half", "above_full"])
def test_steps(hole, device):
    torch.manual_seed(0)
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    for impl in ("stock", "gen", "stepped"):
        tot, steps = [], []
        for i in range(N + 3):
            x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            ttnn.synchronize_device(device)
            t0 = pc()
            if impl == "stock":
                out = ttnn.move(x)
            elif impl == "gen":
                out = G.gen_move(x)
            else:
                out, T = stepped(x)
            t1 = pc()
            ttnn.synchronize_device(device)
            if i >= 3:
                tot.append((t1 - t0) / 1e3)
                if impl == "stepped":
                    steps.append([(b - a) / 1e3 for a, b in zip(T, T[1:])])
            ttnn.deallocate(out)
            for k in keep:
                ttnn.deallocate(k)
        line = f"STEPS hole={hole} impl={impl} total_us={statistics.median(tot):.1f}"
        if steps:
            n = len(steps[0])
            line += " | " + " ".join(f"{NAMES[j]}={statistics.median(s[j] for s in steps):.1f}" for j in range(n))
        print("\n" + line, flush=True)
