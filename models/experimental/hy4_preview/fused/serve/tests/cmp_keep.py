# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Two jobs of serve/tests/test_board_engine.py compared (a switch off against on): the golden stage's kept ids and
logits (HY4_BE_KEEP_GOLDEN) bit for bit, the blocks stage's committed tokens and counters (HY4_BE_KEEP_BLOCKS).

    python cmp_keep.py golden <file a> <file b>
    python cmp_keep.py blocks <file a> <file b>
"""
import sys

import torch


def golden(a, b):
    a, b = torch.load(a), torch.load(b)
    ok = True
    for name in ("row0", "row1"):
        n = min(len(a[name]), len(b[name]))
        ids = sum(x[0] == y[0] for x, y in zip(a[name], b[name]))
        bits = sum(bool(torch.equal(x[1], y[1])) for x, y in zip(a[name], b[name]))
        ok &= len(a[name]) == len(b[name]) and ids == n and bits == n
        print(
            f"{name}: {len(a[name])} / {len(b[name])} passes; ids equal {ids} of {n}; logits equal in every bit {bits} of {n}"
        )
    keys = sorted(set(a["multi"]) & set(b["multi"]))
    ids = sum(a["multi"][k][0] == b["multi"][k][0] for k in keys)
    bits = sum(bool(torch.equal(a["multi"][k][1], b["multi"][k][1])) for k in keys)
    ok &= set(a["multi"]) == set(b["multi"]) and ids == len(keys) and bits == len(keys)
    print(
        f"fresh prompts {keys}: first token equal {ids} of {len(keys)}; logits equal in every bit {bits} of {len(keys)}"
    )
    print("EQUAL IN EVERY BIT" if ok else "DIFFERENT")
    return ok


def blocks(a, b):
    a, b = torch.load(a), torch.load(b)
    ok = True
    for name in ("plain", "blocks"):
        x, y = a[name], b[name]
        same = sum(p == q for p, q in zip(x["out"], y["out"]))
        ok &= len(x["out"]) == len(y["out"]) and same == len(x["out"])
        tok = lambda r: sum(len(o) for o in r["out"])
        print(
            f"{name}: committed tokens equal on {same} of {len(x['out'])} requests ({tok(x)} / {tok(y)} tokens); decode passes "
            f"{x['decode_passes']} / {y['decode_passes']}; request-passes {sum(x['passes'])} / {sum(y['passes'])}; blocks by rows "
            f"{x['blocks_by_rows']} / {y['blocks_by_rows']}; by drafts:accepted {x['blocks_drafts_accepted']} / {y['blocks_drafts_accepted']}"
        )
    print("COMMITTED TOKENS EQUAL" if ok else "COMMITTED TOKENS DIFFER")
    return ok


if __name__ == "__main__":
    sys.exit(0 if {"golden": golden, "blocks": blocks}[sys.argv[1]](sys.argv[2], sys.argv[3]) else 1)
