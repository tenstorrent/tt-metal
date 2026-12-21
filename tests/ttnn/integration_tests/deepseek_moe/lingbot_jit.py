# SPDX-License-Identifier: Apache-2.0
"""Run a command in a private tt-metal worktree with the LingBot router enabled."""

import os
from pathlib import Path
import subprocess
import sys


def run():
    if len(sys.argv) < 2:
        raise SystemExit("Expected a test command")
    env = dict(os.environ, LB_JIT="1")
    if env.get("LB_GROUPED", "1") == "0":
        return subprocess.call(sys.argv[1:], env=env)
    here = Path(__file__).resolve().parent
    kernel = (
        Path(os.environ["TT_METAL_HOME"])
        / "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/compute/router_compute.cpp"
    )
    src = kernel.read_text()
    hook = "            cb_wait_front(cb_scores, expert_tiles);"
    marker = "void process_row_block("
    if src.count(hook) != 1 or src.count(marker) != 1 or "lingbot_top8" in src:
        raise RuntimeError("Unexpected router source or another overlay is active")
    # Inline the header so the JIT cache key changes whenever the experiment changes.
    header = (here / "lingbot_groups.hpp").read_text().replace("#pragma once", "")
    overlay = src.replace(marker, header + "\n" + marker)
    start = overlay.index(hook) + len(hook)
    end = overlay.index("            }  // (live)", start)
    overlay = overlay[:start] + "\n            if (live) {\n                lingbot_top8();\n" + overlay[end:]
    try:
        kernel.write_text(overlay)
        return subprocess.call(sys.argv[1:], env=env)
    finally:
        if kernel.read_text() == overlay:
            kernel.write_text(src)


if __name__ == "__main__":
    sys.exit(run())
