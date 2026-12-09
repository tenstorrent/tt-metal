# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""perf_experiments/rm_write_two_noc — A/B bench of R2 (`rm_pseudo_tile_stream`) DRAM bank-run traffic over two NoCs.

Runs the campaign case bench (generated/meta/gen_typecast/bench/bench_cases.py: the suite's own runner and gate,
12 launches, profiler median of launches 2..12) with the op's program descriptor redirected to THIS dir's kernel
copies and the variant selected by RMNOC_VARIANT:

  base     the op's current kernels verbatim (reader NCRISC/NoC0, writer BRISC/NoC1, DM_DEDICATED_NOC)
  base_dyn same kernels, both dataflow kernels built DM_DYNAMIC_NOC (control: cost of dynamic-mode counters)
  wr2      DM_DYNAMIC_NOC; writer alternates bank runs NoC0/NoC1 (reader unchanged on NoC0)
  rd2      DM_DYNAMIC_NOC; reader alternates bank runs NoC0/NoC1 (writer unchanged on NoC1)
  rdwr2    DM_DYNAMIC_NOC; both
  rdwr2x   DM_DYNAMIC_NOC; both, writer uses opposite parity to the reader (run n: read NoC n&1, write NoC !(n&1))

The real op is untouched: only module attributes are monkeypatched inside this process.

  RMNOC_VARIANT=wr2 BENCH_CASES=F322 scripts/run_safe_pytest.sh --profile --no-py-zones \
      ttnn/ttnn/operations/gen_typecast/perf_experiments/rm_write_two_noc/test_rm_two_noc.py
"""

import importlib.util
import os
from pathlib import Path

import pytest
import ttnn

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[5]
_spec = importlib.util.spec_from_file_location(
    "gen_bench_cases", _ROOT / "generated/meta/gen_typecast/bench/bench_cases.py"
)
_bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bench)

from ttnn.operations.gen_typecast import gen_typecast_program_descriptor as _pd  # noqa: E402

VARIANT = os.environ.get("RMNOC_VARIANT", "base")
_VARIANTS = {
    "base": (False, []),
    "base_dyn": (True, []),
    "wr2": (True, [("G6_NOC2_WR", "1")]),
    "rd2": (True, [("G6_NOC2_RD", "1")]),
    "rdwr2": (True, [("G6_NOC2_WR", "1"), ("G6_NOC2_RD", "1")]),
    "rdwr2x": (True, [("G6_NOC2_WR", "1"), ("G6_NOC2_RD", "1"), ("G6_NOC2_WR_SWAP", "1")]),
}
assert VARIANT in _VARIANTS, VARIANT
_DYNAMIC, _EXTRA_DEFINES = _VARIANTS[VARIANT]

_orig_defines = _pd._defines
_pd.KERNEL_DIR = _HERE / "kernels"
_pd._defines = lambda: _orig_defines() + _EXTRA_DEFINES
if _DYNAMIC:
    _mode = ttnn.NOC_MODE.DM_DYNAMIC_NOC
    ttnn.ReaderConfigDescriptor = lambda: ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0, noc_mode=_mode
    )
    ttnn.WriterConfigDescriptor = lambda: ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1, noc_mode=_mode
    )
print(f"\nRMNOC_VARIANT={VARIANT} dynamic={_DYNAMIC} defines={_EXTRA_DEFINES}", flush=True)

pytestmark = _bench.pytestmark
test_bench = _bench.test_bench
