"""Perf 3 / topology_callsite: the tail of gen_move's d != 0 path, isolated.

test_semantics: what the topology carry does (input vs fresh-allocation topology, a non-default
input topology, whether generic_op's returned Tensor shares `out`'s attributes, stock's output).
test_tail: per-call host time of tail variants (topology read + update + generic_op), each in the
real call context (fresh build_setup, HEAD gen_move steps up to the tail, then the variant timed
alone), variants round-robin per iteration; every variant's output checked exactly against the
input bytes, programs per call counted.

Run: scripts/run_safe_pytest.sh tests/ttnn/unit_tests/operations/gen_move/perf_experiments/topology_callsite/test_tail_micro.py
"""
import importlib, time, statistics
import pytest, torch, ttnn
from eval.golden_tests.gen_move import helpers as H

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
P = importlib.import_module("ttnn.operations.gen_move.gen_move_program_descriptor")
pc = time.perf_counter_ns
N = 60
GOP = G._raw_generic_op
GOP_CALL = type(GOP).__call__  # the nb_func behind generic_op_t.__call__


def _setup(hole, tin, device):
    return H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)


def _op_id():
    return int(ttnn._ttnn.get_device_operation_id())


def test_semantics(device):
    torch.manual_seed(0)
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    x, keep = _setup("above_half", tin, device)
    tx = x.tensor_topology()
    fresh = G._raw_allocate(x.spec, device)
    tf = fresh.tensor_topology()
    print(f"\nSEM input_topo={tx!r}\nSEM fresh_topo={tf!r}\nSEM equal={tx == tf}", flush=True)
    ttnn.deallocate(fresh)
    out = G.gen_move(x)
    print(f"SEM gen_out_topo={out.tensor_topology()!r} eq_input={out.tensor_topology() == tx}", flush=True)
    ttnn.deallocate(out)
    for k in keep:
        ttnn.deallocate(k)
    # stock
    x, keep = _setup("above_half", tin, device)
    tx = x.tensor_topology()
    out = ttnn.move(x)
    print(f"SEM stock_out_topo={out.tensor_topology()!r} eq_input={out.tensor_topology() == tx}", flush=True)
    ttnn.deallocate(out)
    for k in keep:
        ttnn.deallocate(k)
    # a non-default input topology on the same device (a TensorTopology label, 1x1 mesh): does the
    # carry matter? (if fresh != input here, a skip without a compare would be wrong)
    x, keep = _setup("above_half", tin, device)
    odd = ttnn.TensorTopology(ttnn.MeshShape([1]), [ttnn.PlacementShard(0)], tx.mesh_coords())
    x.update_tensor_topology(odd)
    print(f"SEM odd_topo={x.tensor_topology()!r} eq_fresh={x.tensor_topology() == tf}", flush=True)
    out = G.gen_move(x)
    print(f"SEM gen_out_from_odd={out.tensor_topology()!r} eq_odd={out.tensor_topology() == odd}", flush=True)
    ttnn.deallocate(out)
    for k in keep:
        ttnn.deallocate(k)
    x, keep = _setup("above_half", tin, device)
    x.update_tensor_topology(odd)
    out = ttnn.move(x)
    print(f"SEM stock_out_from_odd={out.tensor_topology()!r} eq_odd={out.tensor_topology() == odd}", flush=True)
    ttnn.deallocate(out)
    for k in keep:
        ttnn.deallocate(k)
    # generic_op's returned Tensor vs out: shared attributes?
    x, keep = _setup("above_half", tin, device)
    x.update_tensor_topology(odd)
    src = x.buffer_address()
    e = G._entry(x, None, x.spec)
    G._raw_deallocate(x, True)
    out = G._raw_allocate(e.out_spec, device)
    dst = out.buffer_address()
    r = GOP([out], e.main.mesh_descriptor(src, dst, device))  # NO update: what does generic_op set?
    print(
        f"SEM no_update: ret_topo={r.tensor_topology()!r} out_topo={out.tensor_topology()!r} "
        f"same_addr={r.buffer_address() == out.buffer_address()} ret_is_out={r is out}",
        flush=True,
    )
    out.update_tensor_topology(odd)
    print(f"SEM after out.update: ret_topo_eq_odd={r.tensor_topology() == odd} (shared attributes)", flush=True)
    ttnn.synchronize_device(device)
    ttnn.deallocate(out)
    for k in keep:
        ttnn.deallocate(k)


def _lean_program(x):
    """l1_self with the shortest kernel_source the JIT resolves (relative to TT_METAL_HOME) and no
    runtime_args / defines objects passed (defaults)."""
    B = P.region_bytes(x.spec, x.device())
    grid = P.l1_bank_grid(x)
    ct = [B, P.effective_max_chunk_bytes(B), P.effective_num_movers()]
    cfgs = [ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()]
    ks = [
        ttnn.KernelDescriptor(
            kernel_source="ttnn/ttnn/operations/gen_move/kernels/gen_move_reader.cpp",
            core_ranges=grid,
            compile_time_args=ct + [m],
            common_runtime_args=[0, 0],
            config=cfgs[m],
        )
        for m in range(P.effective_num_movers())
    ]
    return P.CachedProgram(ks, B, grid)


def _prefix(x, device):
    """HEAD gen_move up to the tail (identical to G.gen_move's d != 0 same-spec path)."""
    src = x.buffer_address()
    spec = x.spec
    bucket = G._FAST.get(None)
    e = bucket[0] if bucket else None
    if e is None or not e.spec == spec:
        e = G._entry(x, None, spec)
    G._raw_deallocate(x, True)
    out = G._raw_allocate(e.out_spec, device)
    dst = out.buffer_address()
    assert dst != src
    program = e.main
    assert not G._pd.l1_stage_wins(e.region, dst - src)
    return e, out, src, dst, program


def v_head(x, out, desc_fn, ctx):
    return G._dispatch(out, x.tensor_topology(), desc_fn())


def v_inline(x, out, desc_fn, ctx):
    topo = x.tensor_topology()
    d = desc_fn()
    out.update_tensor_topology(topo)
    return GOP([out], d)


def v_tuple(x, out, desc_fn, ctx):
    out.update_tensor_topology(x.tensor_topology())
    return GOP((out,), desc_fn())


def v_call(x, out, desc_fn, ctx):
    out.update_tensor_topology(x.tensor_topology())
    return GOP_CALL(GOP, [out], desc_fn())


def v_cmp(x, out, desc_fn, ctx):
    topo = x.tensor_topology()
    if topo != ctx["fresh"]:
        out.update_tensor_topology(topo)
    return GOP([out], desc_fn())


def v_notopo(x, out, desc_fn, ctx):  # ceiling only: NOT stock semantics in general
    return GOP([out], desc_fn())


def v_ret_out(x, out, desc_fn, ctx):
    out.update_tensor_topology(x.tensor_topology())
    GOP([out], desc_fn())
    return out


def v_lean(x, out, desc_fn, ctx):  # desc_fn is the lean program's here
    out.update_tensor_topology(x.tensor_topology())
    return GOP([out], desc_fn())


VARIANTS = {
    "head": v_head,
    "inline": v_inline,
    "tuple": v_tuple,
    "call": v_call,
    "cmp": v_cmp,
    "notopo": v_notopo,
    "ret_out": v_ret_out,
    "lean": v_lean,
}


@pytest.mark.parametrize("hole", ["above_half", "above_full"])
def test_tail(hole, device):
    torch.manual_seed(0)
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    x0, keep0 = _setup(hole, tin, device)
    ref = ttnn.to_torch(x0)  # the bytes every variant must reproduce (bfp8-rounded input)
    lean = _lean_program(x0)
    ctx = {"fresh": None}
    ttnn.deallocate(G.gen_move(x0))  # warm: entry, programs
    for k in keep0:
        ttnn.deallocate(k)
    times = {k: [] for k in VARIANTS}
    progs = {k: set() for k in VARIANTS}
    ok = {}
    names = list(VARIANTS)
    for it in range(N + 2):
        for j in range(len(names)):
            name = names[(j + it) % len(names)]  # rotate the order every iteration
            x, keep = _setup(hole, tin, device)
            ttnn.synchronize_device(device)
            e, out, src, dst, program = _prefix(x, device)
            prog = lean if name == "lean" else program
            if ctx["fresh"] is None:
                ctx["fresh"] = G._raw_allocate(e.out_spec, device).tensor_topology()  # same spec+device
                # (that throwaway tensor is released at once by refcount)
            desc_fn = lambda: prog.mesh_descriptor(src, dst, device)
            o0 = _op_id()
            t0 = pc()
            r = VARIANTS[name](x, out, desc_fn, ctx)
            t1 = pc()
            ttnn.synchronize_device(device)
            progs[name].add(_op_id() - o0)
            if it >= 2:
                times[name].append((t1 - t0) / 1e3)
            if name not in ok:
                got = ttnn.to_torch(r)
                ok[name] = bool(torch.equal(got, ref))
            ttnn.deallocate(out)
            for k in keep:
                ttnn.deallocate(k)
    base = statistics.median(times["inline"])
    for name in names:
        m = statistics.median(times[name])
        print(
            f"\nTAIL hole={hole} variant={name} median_us={m:.2f} delta_vs_inline={m - base:+.2f} "
            f"p25={statistics.quantiles(times[name], n=4)[0]:.2f} programs={sorted(progs[name])} exact={ok[name]}",
            flush=True,
        )
    assert all(ok.values()), ok
    assert all(p == {1} for p in progs.values()), progs
