# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained kernel sources: inline every model-folder include recursively from THIS module's folder (so a
SNAPSHOT=1 run, whose tt-metal include root is the live tree, never mixes versions).

inline_source(path) -> text: the file with each `#include "models/autoports/qwen_qwen4_35b_a3b/<rel>"` (and each
quoted relative include that names a file inside the model folder) replaced by that file's text, recursively. Each
inlined file is wrapped in a generated include guard (its `#pragma once` dropped), so the result preprocesses exactly
as the original: a header included under two different `#if` branches is still seen by both."""

from __future__ import annotations

import os
import re

MODEL_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG = "models/autoports/qwen_qwen4_35b_a3b/"
_INC = re.compile(r'^(\s*)#\s*include\s*"([^"]+)"(.*)$')
_PRAGMA = re.compile(r"^\s*#\s*pragma\s+once\s*$", re.M)


def _resolve(name: str, cur_dir: str) -> str | None:
    if name.startswith(PKG):
        p = os.path.join(MODEL_DIR, name[len(PKG) :])
    else:
        p = os.path.normpath(os.path.join(cur_dir, name))
        if not p.startswith(MODEL_DIR + os.sep):
            return None
    return p if os.path.isfile(p) else None


def _guard(path: str) -> str:
    rel = os.path.relpath(path, MODEL_DIR)
    return "QMK_INL_" + re.sub(r"[^A-Za-z0-9]", "_", rel).upper()


def _expand(path: str, stack: tuple) -> str:
    with open(path) as f:
        text = _PRAGMA.sub("", f.read())
    cur = os.path.dirname(path)
    out = []
    for line in text.split("\n"):
        m = _INC.match(line)
        p = _resolve(m.group(2), cur) if m else None
        if p is None:
            out.append(line)
        elif p in stack:  # a cycle: its guard is already defined at this point
            out.append(f"// (cyclic include of {os.path.relpath(p, MODEL_DIR)} skipped)")
        else:
            out.append(_wrap(p, stack + (p,)))
    return "\n".join(out)


def _wrap(path: str, stack: tuple) -> str:
    g = _guard(path)
    rel = os.path.relpath(path, MODEL_DIR)
    return f"// ---- inlined {rel} ----\n#ifndef {g}\n#define {g}\n{_expand(path, stack)}\n#endif  // {g}\n"


def inline_source(path: str) -> str:
    """the file's text with every model-folder include inlined (recursively, include-guarded); the file itself is
    not wrapped (a kernel .cpp) unless it is included again from below"""
    path = os.path.abspath(path)
    return _expand(path, (path,))


def inline_header(path: str) -> str:
    """a header's text, include-guarded and with its model-folder includes inlined (for concatenated sources)"""
    path = os.path.abspath(path)
    return _wrap(path, (path,))
