# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The host side of check_matmul_grid_rule.py and check_matmul_ttsync_rule.py: the headers of the matmul forms, compiled on the host against a stub of llk_defs.h."""
from pathlib import Path

HEADER = (
    Path(__file__).resolve().parents[2] / "tt_llk_blackhole/llk_lib/llk_matmul_forms.h"
)
HARNESS_HEADER = (
    Path(__file__).resolve().parents[1] / "helpers/include/matmul_harness_forms.h"
)
# a host stub of llk_defs.h: the enums of the headers with the values of tensix_types.h (the packed cells of llk_matmul_forms.h hold them)
STUB = """#pragma once
#include <cstdint>
namespace ckernel {
enum class DataFormat : std::uint8_t { Float32 = 0, Float16 = 1, Bfp8 = 2, Bfp4 = 3, Tf32 = 4, Float16_b = 5, Bfp8_b = 6, Bfp4_b = 7, Int32 = 8, Bfp2 = 11, Int8 = 14, Bfp2_b = 15, UInt8 = 30, Invalid = 0xff };  // the values of tensix_types.h: the packed cells of llk_matmul_forms.h hold them
enum class MathFidelity { LoFi = 0, HiFi2 = 2, HiFi3 = 3, HiFi4 = 4 };
enum class DstSync { SyncHalf, SyncFull };
}
"""


def write_headers(d) -> None:
    """The stub of llk_defs.h, the header of the kernels and the harness one (it includes the first) in directory d."""
    (Path(d) / "llk_defs.h").write_text(STUB)
    (Path(d) / "llk_matmul_forms.h").write_text(HEADER.read_text())
    (Path(d) / "matmul_harness_forms.h").write_text(HARNESS_HEADER.read_text())
