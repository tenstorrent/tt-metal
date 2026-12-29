#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Phase 5: generate the per-op pytest files from ``_inventory/merged.json``.

    python3 _inventory/tools/merge.py       # refresh merged.json first
    python3 _inventory/tools/gen_tests.py   # writes single_device/test_*.py and multi_device/test_*.py

Only cases with ``status == "ready"`` are emitted. Each generated file holds data only (a ``CASES`` list);
all interpretation lives in ``tier1_ops/_lib/graph_case.py``. Files are rewritten from scratch, and stale
``test_*.py`` files that this generator owns (they carry the GENERATED banner) are removed.
"""
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
INV = os.path.dirname(HERE)
ROOT = os.path.dirname(INV)  # tier1_ops/
DATA = os.path.expanduser(os.environ.get("TIER1_OPS_DATA", "~/tier1_ops_json/_inventory"))  # merged.json
OUT_DIRS = {False: os.path.join(ROOT, "single_device"), True: os.path.join(ROOT, "multi_device")}
BANNER = "# GENERATED FILE - do not edit by hand."
MAX_SOURCES = 5

HEADER = '''# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

{banner}
# Regenerate with:
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/merge.py
#   python3 models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/gen_tests.py
"""
Per-op test: ``{op}`` ({where}).

{n} case(s), one per distinct program-factory / code-path key (see ``_inventory/kernel_keys/{family}.md``),
merged from {merged} statically extracted call(s) made by the tier-1 model tests of:
{models}.
Each case keeps the original model call's structure, shrunk to small shapes and grids that keep the same
kernel key. ``covers`` in each case lists the models and call sites it stands for.
"""

import pytest

from models.experimental.ops.quasar.tests.tier1_ops._lib import graph_case as G

_OP = "{op}"

CASES = {cases}


@pytest.mark.parametrize("case,ttnn_mesh_device", G.case_params(CASES), indirect=["ttnn_mesh_device"])
def test_{fname}(ttnn_mesh_device, reset_seeds, case):
    G.run_case(_OP, case, ttnn_mesh_device)
'''


def base_name(op):
    name = op
    for prefix in ("ttnn.transformer.", "ttnn."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    if name == "Tensor.__getitem__":
        return "tensor_getitem"
    if name.endswith("_") and not name.endswith("__"):
        name = name[:-1] + "_inplace"  # ttnn.add_ must not collide with ttnn.add
    return name.replace(".", "_").strip("_")


def file_names(ops):
    """op -> python identifier; drop a leading 'experimental_' unless that collides."""
    full = {op: base_name(op) for op in ops}
    short = {op: re.sub(r"^experimental_", "", n) for op, n in full.items()}
    counts = collections.Counter(short.values())
    out = {op: (short[op] if counts[short[op]] == 1 else full[op]) for op in ops}
    dup = [n for n, k in collections.Counter(out.values()).items() if k > 1]
    assert not dup, f"test file name collision: {dup}"
    return out


def _first_tensor(case):
    for v in list(case.get("args", [])) + list((case.get("kwargs") or {}).values()):
        if isinstance(v, dict) and v.get("k") == "t":
            return v
        if isinstance(v, dict) and v.get("k") == "tlist" and v.get("v"):
            return v["v"][0]
    return None


_MEM_SHORT = {
    "INTERLEAVED": "i",
    "HEIGHT_SHARDED": "hs",
    "WIDTH_SHARDED": "ws",
    "BLOCK_SHARDED": "bs",
    "ND_SHARDED": "nd",
}
_DT_SHORT = {
    "BFLOAT16": "bf16",
    "FLOAT32": "f32",
    "MXFP8_E4M3": "mxfp8",
    "UINT32": "u32",
    "INT32": "i32",
    "UINT16": "u16",
    "UINT8": "u8",
}


def case_id(i, case, key):
    t = _first_tensor(case)
    parts = [f"{i:02d}"]
    if t:
        parts.append("x".join(str(x) for x in t.get("shape", [])))
        parts.append(_DT_SHORT.get(t.get("dtype"), str(t.get("dtype")).lower()))
        mem = t.get("mem") or {}
        parts.append(f"{_MEM_SHORT.get(mem.get('layout'), 'x')}-{(mem.get('buffer') or '?').lower()}")
    if case.get("multi_device"):
        parts.append("mesh" + "x".join(str(x) for x in (case.get("mesh") or {}).get("shape", [])))
    parts.append(hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:6])
    return re.sub(r"[^A-Za-z0-9_.x-]", "", "_".join(parts))


def lean_case(c, i):
    case = json.loads(json.dumps(c["case"], default=str))
    for drop in ("reached_from", "source", "cluster", "count_hint", "confidence"):
        case.pop(drop, None)
    if not case.get("multi_device"):
        # Single-device ops run on one chip; the model's mesh is kept only as provenance.
        case["mesh"] = {"shape": [1, 1], "model_mesh": (case.get("mesh") or {}).get("shape")}
    case["id"] = case_id(i, case, c["kernel_key"])
    case["kernel_key"] = c["kernel_key"]
    case["covers"] = {
        "models": c["models"],
        "merged_calls": c["merged_count"],
        "sources": c["sources"][:MAX_SOURCES]
        + ([f"... +{len(c['sources']) - MAX_SOURCES} more"] if len(c["sources"]) > MAX_SOURCES else []),
    }
    return case


def py_literal(obj):
    """JSON -> python literal (True/False/None) without touching string contents."""
    if isinstance(obj, dict):
        return "{" + ", ".join(f"{json.dumps(str(k))}: {py_literal(v)}" for k, v in obj.items()) + "}"
    if isinstance(obj, list):
        return "[" + ", ".join(py_literal(v) for v in obj) + "]"
    if obj is True:
        return "True"
    if obj is False:
        return "False"
    if obj is None:
        return "None"
    if isinstance(obj, str) and len(obj) > 80:
        # Long strings (notes, call sites) as implicit concatenation so lines stay within 120 columns.
        chunks = [obj[i : i + 80] for i in range(0, len(obj), 80)]
        return "(" + " ".join(json.dumps(c) for c in chunks) + ")"
    return json.dumps(obj)


def main():
    merged = json.load(open(os.path.join(DATA, "merged.json")))
    ready = [c for c in merged["cases"] if c.get("status") == "ready"]
    groups = collections.defaultdict(list)
    for c in ready:
        groups[(c["op"], bool(c["multi_device"]))].append(c)
    names = file_names(sorted({op for op, _ in groups}))

    written = set()
    for (op, multi), cs in sorted(groups.items()):
        cs.sort(key=lambda c: json.dumps(c["kernel_key"], sort_keys=True, default=str))
        cases = [lean_case(c, i) for i, c in enumerate(cs)]
        fam = next((c["family"] for c in cs if c["family"]), "unkeyed")
        text = HEADER.format(
            banner=BANNER,
            op=op,
            where="multi-device" if multi else "single device",
            n=len(cases),
            family=fam,
            merged=sum(c["merged_count"] for c in cs),
            models=textwrap.fill(", ".join(sorted({m for c in cs for m in c["models"]})), 116),
            cases=py_literal(cases),
            fname=names[op],
        )
        path = os.path.join(OUT_DIRS[multi], f"test_{names[op]}.py")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        written.add(path)

    removed = 0
    for d in OUT_DIRS.values():
        for fn in os.listdir(d) if os.path.isdir(d) else []:
            p = os.path.join(d, fn)
            if fn.startswith("test_") and fn.endswith(".py") and p not in written:
                if BANNER in open(p).read(2000):
                    os.remove(p)
                    removed += 1
    subprocess.run(["black", "-q", "-l", "120", "-t", "py310", *sorted(written)], check=False)
    n_single = sum(1 for p in written if "/single_device/" in p)
    print(
        f"wrote {len(written)} files ({n_single} single_device, {len(written) - n_single} multi_device), "
        f"{len(ready)} cases; removed {removed} stale files"
    )


if __name__ == "__main__":
    sys.exit(main())
