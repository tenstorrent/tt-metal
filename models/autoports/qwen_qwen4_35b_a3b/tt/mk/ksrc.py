# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained kernel sources: inline every model-folder include recursively from THIS module's folder (so a
SNAPSHOT=1 run, whose tt-metal include root is the live tree, never mixes versions).

inline_source(path) -> text: the file with each `#include "models/autoports/qwen_qwen4_35b_a3b/<rel>"` (and each
quoted relative include that names a file inside the model folder) replaced by that file's text, recursively. Each
inlined file is wrapped in a generated include guard (its `#pragma once` dropped), so the result preprocesses exactly
as the original: a header included under two different `#if` branches is still seen by both.

Both are cached per process: the result is a pure function of the files read, so it is kept with the (path,
mtime_ns, size) of each of them and reused while none changed (a few stat calls instead of re-reading and
regex-expanding the sources; descriptor rebuilds call inline_source on every QSA descriptor-cache miss, i.e. on
every served turn at a new prefix position: ~30 ms of a ~310 ms small-turn prefill step at 130K, X's profile)."""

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


def _expand(path: str, stack: tuple, deps: list) -> str:
    deps.append(_stamp(path))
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
            out.append(_wrap(p, stack + (p,), deps))
    return "\n".join(out)


def _wrap(path: str, stack: tuple, deps: list) -> str:
    g = _guard(path)
    rel = os.path.relpath(path, MODEL_DIR)
    return f"// ---- inlined {rel} ----\n#ifndef {g}\n#define {g}\n{_expand(path, stack, deps)}\n#endif  // {g}\n"


def _stamp(path: str) -> tuple:
    st = os.stat(path)
    return (path, st.st_mtime_ns, st.st_size)


# (kind, abspath) -> (deps, text); deps: the (path, mtime_ns, size) of every file the text was made from
_CACHE: dict = {}


def _cached(kind: str, path: str, make) -> str:
    key = (kind, os.path.abspath(path))
    hit = _CACHE.get(key)
    if hit is not None:
        try:
            if all(_stamp(d[0]) == d for d in hit[0]):
                return hit[1]
        except OSError:
            pass
    deps: list = []
    text = make(key[1], deps)
    _CACHE[key] = (tuple(deps), text)
    return text


def inline_source(path: str) -> str:
    """the file's text with every model-folder include inlined (recursively, include-guarded); the file itself is
    not wrapped (a kernel .cpp) unless it is included again from below"""
    return _cached("src", path, lambda p, deps: _expand(p, (p,), deps))


def inline_header(path: str) -> str:
    """a header's text, include-guarded and with its model-folder includes inlined (for concatenated sources)"""
    return _cached("hdr", path, lambda p, deps: _wrap(p, (p,), deps))
