"""lean_tile_dataflow bench: the real gen_typecast op (TILE regime R1) with its kernel directory swapped per variant
(in-process monkeypatch of gen_typecast_program_descriptor.KERNEL_DIR; the op's files are untouched), all variants of
one case in ONE process / profiler session, each between tracy signposts B<case>_<variant> / E<case>_<variant>
(read with generated/meta/gen_typecast/bench/bench_report.py: median of launches 2..N).

Env: LTD_CASES   comma list of case ids from CASES below
     LTD_VARIANTS comma list of kernels_<v> dirs (base = the op's kernels), plus 'stock' (ttnn.typecast black box)
     LTD_LAUNCHES launches per variant (default 12)
Correctness: every variant's output must be bit-identical to the FIRST non-stock variant's output (the op's
current kernels when base is listed first), and match torch (exact for fp32, PCC for bfloat8_b)."""
import os
from pathlib import Path

import pytest
import importlib as _importlib

torch = _importlib.import_module("torch")  # bench only: the ttnn tree forbids a global torch import
import ttnn

import importlib

_gt_mod = importlib.import_module("ttnn.operations.gen_typecast.gen_typecast")
from ttnn.operations.gen_typecast import gen_typecast_program_descriptor as _pd

try:
    from tracy import signpost
except Exception:  # noqa: BLE001

    def signpost(*_a, **_k):
        return None


_HERE = Path(__file__).resolve().parent
_OP_DIR = _pd.KERNEL_DIR
BF16, F32, BF8B = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
CASES = {
    "Q2198": ((1, 31, 12), BF16, F32, "dram"),
    "Q2207": ((1, 77, 12), BF16, F32, "dram"),
    "Q2197": ((1, 1, 31, 256), BF16, BF8B, "dram"),
    "Q2194": ((1, 1, 64, 256), BF16, BF8B, "dram"),
    "Q2200": ((1, 1, 33, 256), BF16, BF8B, "dram"),
    "Q2206": ((1, 1, 77, 256), BF16, BF8B, "dram"),
    "Q2221": ((1, 1, 100, 256), BF16, BF8B, "dram"),
    "Q2232": ((1, 1, 128, 256), BF16, BF8B, "dram"),
    "Q2212": ((1, 1, 129, 256), BF16, BF8B, "dram"),
    "Q2218": ((1, 1, 4096, 256), BF16, BF8B, "dram"),
    "Q2227": ((1, 1, 12), BF16, F32, "l1"),
    "Q2185": ((16, 4096, 12), BF16, F32, "dram"),
    "Q2210": ((1, 1000, 12), BF16, F32, "dram"),
    "Q2209": ((1, 1, 1000, 256), BF16, BF8B, "dram"),
    "P39": ((1, 128, 256, 256), BF16, BF8B, "l1"),
}
LAUNCHES = int(os.environ.get("LTD_LAUNCHES", "12"))
VARIANTS = [v.strip() for v in os.environ.get("LTD_VARIANTS", "base").split(",") if v.strip()]
DIAG = {"nowrite"}  # diagnostic variants: output intentionally wrong, not gated
SEL = [c.strip() for c in os.environ.get("LTD_CASES", "Q2198").split(",") if c.strip()]


def _set_variant(v):
    _pd.KERNEL_DIR = _OP_DIR if v == "op" else _HERE / f"kernels_{v}"
    assert _pd.KERNEL_DIR.is_dir(), _pd.KERNEL_DIR
    _gt_mod._PROGRAM_CACHE.clear()


def _pcc(a, b):
    a = a.flatten().double()
    b = b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


@pytest.mark.parametrize("case", SEL)
def test_bench(case, device):
    shape, din, dout, mem = CASES[case]
    mc = ttnn.DRAM_MEMORY_CONFIG if mem == "dram" else ttnn.L1_MEMORY_CONFIG
    torch.manual_seed(1234)
    xt = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x = ttnn.from_torch(xt, dtype=din, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    ref = xt.to(torch.float32)
    golden = None
    for v in VARIANTS:
        if v == "stock":
            fn = lambda: ttnn.typecast(x, dout)  # noqa: E731
        else:
            _set_variant(v)
            fn = lambda: _gt_mod.gen_typecast(x, dtype=dout)  # noqa: E731
        signpost(f"B{case}_{v}")
        out = None
        for _ in range(LAUNCHES):
            if out is not None:
                ttnn.deallocate(out)
            out = fn()
            ttnn.synchronize_device(device)
        signpost(f"E{case}_{v}")
        res = ttnn.to_torch(out).to(torch.float32)
        ttnn.deallocate(out)
        if dout == F32:
            ok_ref = torch.equal(res, ref)
            q = "exact" if ok_ref else "MISMATCH"
        else:
            p = _pcc(res, ref)
            ok_ref = p > 0.999
            q = f"pcc={p:.6f}"
        if v in DIAG:
            bit = "diag"
        elif v != "stock":
            if golden is None:
                golden = res
                bit = "golden"
            else:
                bit = "bit-exact" if torch.equal(res, golden) else "DIFFERS"
        else:
            bit = "-"
        print(f"\nLTD_RESULT case={case} variant={v} vs_torch={q} vs_first={bit} plan={_gt_mod.last_plan}", flush=True)
        if v != "stock" and v not in DIAG:
            assert ok_ref, (case, v, q)
            assert bit != "DIFFERS", (case, v)
    _set_variant("op")
    try:
        ttnn.ReadDeviceProfiler(device)
    except Exception:  # noqa: BLE001
        pass
