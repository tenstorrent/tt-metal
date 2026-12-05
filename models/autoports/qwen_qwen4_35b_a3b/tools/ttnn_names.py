# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Static ttnn-name check (no ttnn import, no device): every ttnn.<a>.<b>... chain and every mesh.<method>( call in the
given files, and in every model-folder module they import (transitively), must name something the bindings define.
Run it before queueing a device job, so a misspelled attribute fails here instead of costing a board slot.

  python models/autoports/qwen_qwen4_35b_a3b/tools/ttnn_names.py tests/test_gdn_long.py tt/prefill.py ...
  python models/autoports/qwen_qwen4_35b_a3b/tools/ttnn_names.py --selftest

Checks (exit 1 on any problem):
- each component of a ttnn chain is a quoted name in the nanobind / pybind sources (ttnn/cpp, ttnn/core) or a
  definition / import in ttnn/ttnn/*.py;
- enum members against that enum's own values (nb::enum_ .value("..") or the exported C++ enum's enumerators);
- mesh.<method>( / mesh_device.<method>( against the bound names.
It cannot see names built at run time (getattr) or check argument names / types.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
MF = ROOT / "models/autoports/qwen_qwen4_35b_a3b"
PKG = "models.autoports.qwen_qwen4_35b_a3b"


def closure(files):
    """the files + every model-folder module they import, transitively"""
    todo, seen = [pathlib.Path(f).resolve() for f in files], set()
    while todo:
        f = todo.pop()
        if f in seen or not f.exists():
            continue
        seen.add(f)
        for m in re.findall(re.escape(PKG) + r"\.([\w.]+)", f.read_text(errors="ignore")):
            p = MF / (m.replace(".", "/") + ".py")
            if p.exists():
                todo.append(p)
    return seen


def bindings():
    """(names, enums): quoted names of the binding sources + ttnn python definitions; enum name -> its values"""
    bind = [p for d in ("ttnn/cpp", "ttnn/core") for p in (ROOT / d).rglob("*.[ch]pp")
            if "nanobind" in p.name or "pybind" in p.name or "nanobind" in str(p.parent)]  # fmt: skip
    names = set()
    for p in bind:
        names |= set(re.findall(r'"([A-Za-z_]\w*)"', p.read_text(errors="ignore")))
    for p in (ROOT / "ttnn/ttnn").rglob("*.py"):
        t = p.read_text(errors="ignore")
        names |= set(re.findall(r"^\s*(?:def|class)\s+(\w+)", t, re.M))
        names |= set(re.findall(r"^\s*(\w+)\s*[:=]", t, re.M))
        names |= {w.strip() for s in re.findall(r"import\s+([\w, ]+)", t) for w in s.split(",")}
        names |= {w for s in re.findall(r"import\s+\(([^)]*)\)", t, re.S) for w in re.split(r"[,\s]+", s) if w}
        names |= set(re.findall(r"\bas\s+(\w+)", t))
        names.add(p.stem)
    names |= {
        d.name for d in (ROOT / "ttnn/ttnn").rglob("*") if d.is_dir() and (d / "__init__.py").exists()
    }  # subpackages
    cpp = {}
    for p in [*(ROOT / "tt_metal").rglob("*.hpp"), *(ROOT / "tt_metal").rglob("*.h"), *(ROOT / "ttnn").rglob("*.hpp")]:
        t = p.read_text(errors="ignore")
        for name, body in re.findall(r"enum\s+(?:class\s+|struct\s+)?(\w+)\s*(?::\s*[\w:]+)?\s*\{([^}]*)\}", t):
            body = re.sub(r"//[^\n]*|/\*.*?\*/", "", body, flags=re.S).replace(",", ",\n")
            cpp.setdefault(name, set()).update(re.findall(r"^\s*([A-Za-z_]\w*)\s*(?:=[^,]*)?,?\s*$", body, re.M))
    names |= set().union(*cpp.values())  # exported enums' members (export_enum: magic_enum names); strict check below
    enums = {}
    for p in bind:
        t = p.read_text(errors="ignore")
        for m in re.finditer(r'nb::enum_<([\w:]+)>\s*\(\s*\w+\s*,\s*"(\w+)"', t):
            vals = set(re.findall(r'\.value\(\s*"(\w+)"', t[m.end() : t.find(";", m.end())]))
            enums.setdefault(m.group(2), set()).update(vals or cpp.get(m.group(1).split("::")[-1], set()))
        for m in re.finditer(r'export_enum<([\w:]+)>\s*\([^,;)]+,\s*"(\w+)"', t):
            enums.setdefault(m.group(2), set()).update(cpp.get(m.group(1).split("::")[-1], set()))
        for m in re.finditer(r"export_enum<([\w:]+)>\s*\(\s*\w+\s*\)", t):
            k = m.group(1).split("::")[-1]
            enums.setdefault(k, set()).update(cpp.get(k, set()))
    return names, enums


def check_text(text, names, enums, label):
    out = []
    for ch in sorted(set(re.findall(r"\bttnn((?:\.[A-Za-z_]\w*)+)", text))):
        c = ch.strip(".").split(".")
        bad = next((x for x in c if x not in names), None)
        if bad:
            out.append(f"{label}: ttnn{ch}: '{bad}' is not defined by the bindings")
            continue
        for a, b in zip(c, c[1:]):
            if enums.get(a) and b not in enums[a]:
                out.append(f"{label}: ttnn{ch}: '{b}' is not a value of {a} ({', '.join(sorted(enums[a])[:16])})")
    for meth in sorted(set(re.findall(r"\bmesh(?:_device)?\.(\w+)\(", text))):
        if meth not in names:
            out.append(f"{label}: mesh.{meth}(: not a bound method")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="python files of the job (tests, scripts); model-folder imports followed")
    ap.add_argument("--selftest", action="store_true", help="the check flags known-bad names, passes known-good ones")
    a = ap.parse_args()
    names, enums = bindings()
    if a.selftest:
        bad = ["ttnn.CoreType.Worker", "ttnn.SemaphoreDescriptr", "ttnn.MathFidelity.HiFi5", "mesh.no_such_method("]
        good = ["ttnn.CoreType.WORKER", "ttnn.SemaphoreDescriptor", "ttnn.MathFidelity.HiFi4", "ttnn.bfloat8_b",
                "mesh.worker_core_from_logical_core(", "from ttnn.tools.trace_allocation_tracker import x"]  # fmt: skip
        ok = all(check_text(t, names, enums, "self") for t in bad) and not any(
            check_text(t, names, enums, "self") for t in good
        )
        print("selftest", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    files = closure(a.files)
    probs = [p for f in sorted(files) for p in check_text(f.read_text(errors="ignore"), names, enums, f.name)]
    for p in probs:
        print(p)
    print(f"ttnn_names: {len(files)} files, {len(probs)} problems")
    sys.exit(1 if probs else 0)


if __name__ == "__main__":
    main()
