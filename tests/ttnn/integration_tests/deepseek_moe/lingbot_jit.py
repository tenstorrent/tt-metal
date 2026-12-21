# SPDX-License-Identifier: Apache-2.0
"""Run a command in a private tt-metal worktree with the LingBot router enabled."""

import os
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
kernel = (
    Path(os.environ["TT_METAL_HOME"])
    / "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/compute/router_compute.cpp"
)
src = kernel.read_text()
hook = "            cb_wait_front(cb_scores, expert_tiles);"
marker = "void process_row_block("
assert src.count(hook) == src.count(marker) == 1
overlay = src.replace(marker, (here / "lingbot_groups.hpp").read_text().replace("#pragma once", "") + "\n" + marker)
overlay = overlay.replace(
    hook,
    hook
    + """
#ifdef TRISC_UNPACK
            if constexpr (expert_tiles == 4 && top_k == 8) {
                if (live) {
                    lingbot::select(reinterpret_cast<volatile uint32_t*>(
                        get_tile_l1_byte_address(get_operand_id(cb_scores), 0)));
                }
            }
#endif""",
)
try:
    if os.getenv("LB_GROUPED", "1") == "1":
        kernel.write_text(overlay)
    sys.exit(subprocess.call(sys.argv[1:], env=dict(os.environ, LB_JIT="1")))
finally:
    if kernel.read_text() == overlay:
        kernel.write_text(src)
