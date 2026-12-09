"""Perf 3 spec_check: the hit check's crossings in the COLD context of a real call (each call is
preceded by build_setup + synchronize, as in the bench), split finer than host_breakdown_r3, plus the
whole call of: stock, gen (HEAD), gen_noreg (HEAD minus the registry re-check: the upper bound of any
registry-stamp candidate), gen_nocheck (HEAD minus spec read + compare + registry: the upper bound of
ANY cheaper verification). The two upper-bound variants are NOT correct ops; they only bound the win.
Run: scripts/run_safe_pytest.sh tests/ttnn/unit_tests/operations/gen_move/perf_experiments/spec_check/test_cold.py -s"""
import importlib, time, statistics, os
import pytest, torch, ttnn
from eval.golden_tests.gen_move import helpers as H

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
N = int(os.environ.get("SPEC_N", "60"))
pc = time.perf_counter_ns


def split(x):
    T = [pc()]
    src = x.buffer_address()
    T.append(pc())
    spec = x.spec
    T.append(pc())
    bucket = G._FAST.get(None)
    e = bucket[0] if bucket else None
    T.append(pc())
    ok = e is not None and e.spec == spec
    T.append(pc())
    reg = (
        G.INPUT_TAGGERS or G.EXCLUSIONS or e.dtype not in G.SUPPORTED["dtype"] or e.layout not in G.SUPPORTED["layout"]
    )
    T.append(pc())
    assert ok and not reg
    return None, T


SPLIT_NAMES = ["src_addr", "spec_get", "bucket", "spec_eq", "registry"]


_REG_PRISTINE = True  # what a registry-stamp candidate reads instead of the four registry tests


def make_variant(skip_spec, skip_reg, stamp=False):
    """HEAD's gen_move hit path (copied verbatim from gen_move.gen_move, d != 0 / d == 0 L1 branch),
    with the verification optionally dropped."""

    def run(input_tensor, memory_config=None):
        if isinstance(input_tensor, G._Tensor) and (
            memory_config is None or isinstance(memory_config, G._MemoryConfig)
        ):
            src_addr = input_tensor.buffer_address()
        bucket = G._FAST.get(memory_config)
        e = bucket[0]
        if not skip_spec:
            spec = input_tensor.spec
            if not e.spec == spec:
                raise AssertionError
        if stamp:
            if not _REG_PRISTINE and (G.INPUT_TAGGERS or G.EXCLUSIONS):
                raise AssertionError
        elif not skip_reg and not skip_spec:
            if (
                G.INPUT_TAGGERS
                or G.EXCLUSIONS
                or e.dtype not in G.SUPPORTED["dtype"]
                or e.layout not in G.SUPPORTED["layout"]
            ):
                raise AssertionError
        device = input_tensor.device()
        G._raw_deallocate(input_tensor, True)
        out = G._raw_allocate(e.out_spec, device)
        if e.no_program:
            return out
        dst_addr = out.buffer_address()
        d = dst_addr - src_addr
        if d == 0:
            return out
        program, region = e.main, e.region
        if e.is_l1 and G._pd.l1_stage_wins(region, d):
            if e.cb_base is None:
                e.cb_base = G._pd.l1_cb_base(device)
            if e.cb_base + e.stage.cb_bytes <= min(src_addr, dst_addr):
                program = e.stage
        regime = "disjoint" if abs(d) >= region else ("ordered_up" if d > 0 else "ordered_down")
        G._LAST_PLAN = {"plan": "one_program", "kind": "l1_self", "d": d, "regime": regime}
        return G._dispatch(out, input_tensor.tensor_topology(), program.mesh_descriptor(src_addr, dst_addr, device))

    return run


@pytest.mark.parametrize("hole", ["above_half", "none", "above_full"])
def test_cold(hole, device):
    torch.manual_seed(0)
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    impls = {
        "stock": ttnn.move,
        "gen": G.gen_move,
        "v_full": make_variant(False, False),
        "v_stamp": make_variant(False, True, stamp=True),
        "gen_noreg": make_variant(False, True),
        "gen_nocheck": make_variant(True, True),
        "split": None,
    }
    # warm the entry
    x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = G.gen_move(x)
    ttnn.synchronize_device(device)
    ttnn.deallocate(out)
    for k in keep:
        ttnn.deallocate(k)
    order = list(impls)
    res = {k: [] for k in order}
    steps = []
    # interleave the impls round-robin so drift hits all equally
    for i in range(N + 3):
        for name in order if i % 2 == 0 else order[::-1]:
            x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            ttnn.synchronize_device(device)
            if name == "split":
                _, T = split(x)
                out = G.gen_move(x)
                if i >= 3:
                    steps.append([(b - a) / 1e3 for a, b in zip(T, T[1:])])
            else:
                t0 = pc()
                out = impls[name](x)
                t1 = pc()
                if i >= 3:
                    res[name].append((t1 - t0) / 1e3)
            ttnn.synchronize_device(device)
            ttnn.deallocate(out)
            for k in keep:
                ttnn.deallocate(k)
    line = f"COLD hole={hole} " + " ".join(f"{k}={statistics.median(v):.2f}" for k, v in res.items() if v)
    line += " | " + " ".join(
        f"{SPLIT_NAMES[j]}={statistics.median(s[j] for s in steps):.3f}" for j in range(len(SPLIT_NAMES))
    )
    print("\n" + line, flush=True)
