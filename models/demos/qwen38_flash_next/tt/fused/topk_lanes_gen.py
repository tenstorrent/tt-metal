# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The router tail's top-k local sort with a pass mask (kernels/router_tail/topk_lanes.h), generated from this
tree's LLK.

The Blackhole LLK's _bitonic_topk_phases_steps (ckernel_sfpu_topk.h) sorts the two DST value tiles in four passes
(face, col), each the complete bitonic network for eight of the tile's 32 token columns. The lanes copy is that
function verbatim, renamed, with one extra argument pass_mask and the guard `if (pass_mask & (1u << (face * 2 + col)))`
around each pass's phase loop (the DST address advance after it stays unguarded). Skipping a pass leaves its columns
unsorted and every other column bit for bit as the four-pass sort leaves it.

Upstream (models/demos/blackhole/qwen38_flash_next/ttnn/fused/router_tail/kernels/topk_lanes.h) copies its own,
newer LLK; this fork's LLK has no fused / rank-stamped / tie-order modes, so the copy is regenerated here and
tests/test_router_tail.py pins it against the LLK source.

    python models/demos/qwen38_flash_next/tt/fused/topk_lanes_gen.py   # rewrites the generated block of the header
"""

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
LLK = REPO_ROOT / "tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/ckernel_sfpu_topk.h"
HEADER = REPO_ROOT / "models/demos/qwen38_flash_next/tt/fused/kernels/router_tail/topk_lanes.h"
BEGIN = "// ---- generated from ckernel_sfpu_topk.h: _bitonic_topk_phases_steps with the pass guard ----"
END = "// ---- end of the generated copy ----"
SIGNATURE = "inline void _bitonic_topk_phases_steps("


def llk_function(llk_text):
    """The template line and body of _bitonic_topk_phases_steps in the LLK source."""
    start = llk_text.index(SIGNATURE)
    start = llk_text.rindex("template", 0, start)
    end = re.compile(r"^}\s*$", re.M).search(llk_text, start).end()
    return llk_text[start:end]


def lanes_copy(llk_text):
    """The LLK function renamed to _bitonic_topk_phases_steps_lanes, with pass_mask and the per-pass guard."""
    fn = llk_function(llk_text)
    fn = fn.replace("_bitonic_topk_phases_steps(", "_bitonic_topk_phases_steps_lanes(", 1)
    head, rest = fn.split("{", 1)
    params_end = head.rindex(")")
    head = head[:params_end] + ", const std::uint32_t pass_mask" + head[params_end:]
    fn = head + "{" + rest
    begin = "bool dir = idir;"
    advance = "dst_addr_offset += 2;"
    if fn.count(begin) != 1 or fn.count(advance) != 1:
        raise RuntimeError("the LLK's _bitonic_topk_phases_steps changed shape: update topk_lanes_gen.py")
    fn = fn.replace(begin, "if (pass_mask & (1u << (face * 2 + col)))\n{\n" + begin, 1)
    fn = fn.replace(advance, "}\n" + advance, 1)
    return fn


def normalized(text):
    """Whitespace-free text: clang-format may reflow the generated copy."""
    return re.sub(r"\s+", "", text)


def generated_block(header_text):
    start = header_text.index(BEGIN) + len(BEGIN)
    return header_text[start : header_text.index(END)]


def main():
    header = HEADER.read_text()
    copy = lanes_copy(LLK.read_text())
    start = header.index(BEGIN) + len(BEGIN)
    HEADER.write_text(header[:start] + "\n" + copy + "\n" + header[header.index(END) :])
    return 0


if __name__ == "__main__":
    sys.exit(main())
