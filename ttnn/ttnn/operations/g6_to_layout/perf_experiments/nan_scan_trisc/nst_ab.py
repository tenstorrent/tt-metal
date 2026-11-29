# nan_scan_trisc: same-process A/B of the op as it is (host + kernels of the working tree), this folder's
# candidate (nst_program_descriptor.py + NST_KERNELS + NST_DEFINES) and stock ttnn.to_layout, through the case
# bench of the campaign (generated/meta/g6_to_layout/bench/bench_cases.py, BENCH_FORM=ab: softmax markers around
# every launch, launch 1 dropped). NST_ORDER (default stock,op,nst) is the order of the three groups.
#   BENCH_FORM=ab BENCH_LAUNCHES=6 BENCH_CASES=c29s PYTHONPATH=$PWD:<this dir> \
#       scripts/run_safe_pytest.sh --profile --no-py-zones <this dir>/nst_ab.py -p nst_plugin
import importlib.util
import os
import random
import sys
import zlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[6]
_spec = importlib.util.spec_from_file_location(
    "nst_bench_cases", ROOT / "generated" / "meta" / "g6_to_layout" / "bench" / "bench_cases.py"
)
bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bc)

import nst_plugin  # noqa: E402

ORDER = [v for v in os.environ.get("NST_ORDER", "stock,op,nst").split(",") if v]
DEFAULT_DEFINES = os.environ.get("NST_DEFINES", "")

pytestmark = [pytest.mark.use_module_device, pytest.mark.timeout(bc.TIMEOUT_S)]


@pytest.mark.parametrize("case_id,loose_index,inputs,axes,extras,notes", bc._selected_cases())
def test_nst_ab(case_id, loose_index, inputs, axes, extras, notes, device, monkeypatch):
    seed = zlib.crc32(case_id.encode()) & 0x7FFFFFFF
    print(f"\nNST_AB case={case_id} order={','.join(ORDER)} form={bc.FORM} launches={bc.LAUNCHES}", flush=True)
    op_itself = getattr(bc.HELPERS, bc.OP_CALLABLE)
    for variant in ORDER:
        torch.manual_seed(seed)
        random.seed(seed)
        if variant == "stock":
            bc._bench_one("stock", bc._stock_to_layout, case_id, inputs, axes, extras, device, monkeypatch)
        else:
            # "nst@A=1;B" runs this folder's candidate with NST_DEFINES=A=1,B (default: the environment's).
            name, _, defs = variant.partition("@")
            if name in ("nst", "nst4"):
                os.environ["NST_DEFINES"] = defs.replace(";", ",") if defs else DEFAULT_DEFINES
            nst_plugin.use_host(name)
            bc._bench_one(f"new-{variant}", op_itself, case_id, inputs, axes, extras, device, monkeypatch)
        print(f"NST_GROUP case={case_id} variant={variant} done", flush=True)
