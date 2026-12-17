# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Every Blackhole LLK writer of the packer output address drops the W offset state.

A W offset block continues from the base the previous block programmed, so any write of THCON_SEC0_REG1_L1_Dest_addr
that does not drop the state (LLK_PACK_W_INVALIDATE, directly or through program_packer_destination) leaves the next W block
packing relative to a base that no longer exists, silently. This test lists the writers in tt_llk_blackhole (WRCFG, RMWCIB and
CFGSHIFTMASK on L1_Dest_addr, and the HAL's cfg::write / cfg::rmw / cfg::add_scratch of the L1_Dest_addr field) and requires each function that
holds one to invalidate, or to be one of the functions that store the state themselves.
Host only: reads the sources, needs no compiler and no device.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[3] / "tt_llk_blackhole"
WRITE = re.compile(
    r"\b(TT_WRCFG|TTI_WRCFG|TT_RMWCIB[012]|TTI_RMWCIB[012]|TT_OP_RMWCIB[012]|TTI_CFGSHIFTMASK|TT_CFGSHIFTMASK)\b[^;]*THCON_SEC0_REG1_L1_Dest_addr"
    # the HAL form, e.g. cfg::write<..., cfg::Thcon[cfg::Reg1].L1_Dest_addr, ...>
    r"|\bcfg::\s*(write|rmw|add_scratch)\w*\s*<[^;]*\.\s*L1_Dest_addr\b"
)
# the writer that _llk_pack_ calls: the scan must see it
HAL_WRITER = "llk_lib/hal_lib/pack_common.h: program_packer_destination"
# functions that write the address without calling the invalidation themselves, with the reason
SELF_MARKING = {
    "_llk_pack_block_w_init_": "marks the state itself",
    "_llk_pack_untilize_mop_config_": "its caller _llk_pack_untilize_init_ drops the state before it",
}


def _strip_comments(text: str) -> str:
    text = re.sub(
        r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S
    )
    return re.sub(r"//[^\n]*", "", text)


NAMESPACE = re.compile(r"namespace\s*\w*(?:\s*::\s*\w+)*\s*$")


def _blocks(text: str):
    """(header, start, end) of every brace block at function level: namespaces are transparent, the header is the text since the previous ';', '}' or preprocessor line."""
    out, stack, last = [], [], 0
    for i, ch in enumerate(text):
        if ch == "{":
            head = text[last:i]
            transparent = bool(NAMESPACE.search(head.strip()))
            stack.append((transparent, i, head))
            if transparent:
                last = i + 1
        elif ch == "}":
            transparent, start, head = stack.pop()
            if not transparent and not any(not t for t, _, _ in stack):
                out.append((head, start, i + 1))
            if not any(not t for t, _, _ in stack):
                last = i + 1
        elif ch == ";" and not any(not t for t, _, _ in stack):
            last = i + 1
    return out


def _name(head: str) -> str:
    names = re.findall(r"(\w+)\s*\(", head)
    return names[-1] if names else "?"


def test_every_l1_dest_addr_writer_invalidates_the_w_state():
    bad, writers = [], []
    for path in sorted(ROOT.rglob("*.h")):
        text = _strip_comments(path.read_text())
        if "L1_Dest_addr" not in text:
            continue
        for head, start, end in _blocks(text):
            body = text[start:end]
            if not WRITE.search(body):
                continue
            name = _name(head)
            writers.append(f"{path.relative_to(ROOT)}: {name}")
            if name in SELF_MARKING:
                continue
            ok = "LLK_PACK_W_INVALIDATE" in body or "program_packer_destination" in body
            if not ok:
                bad.append(f"{path.relative_to(ROOT)}: {name}")
    assert (
        len(writers) >= 5
    ), f"found only {len(writers)} L1_Dest_addr writers: the scan is stale"
    assert HAL_WRITER in writers, f"the scan does not see {HAL_WRITER}: {writers}"
    assert not bad, (
        "functions that write L1_Dest_addr without dropping the W offset state:\n"
        + "\n".join(bad)
    )
