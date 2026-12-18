"""Packed-weight cache directory keyed by the packing code.

pack_dir(fn) = <PACK_CACHE>/<12-hex hash> of: the source of `fn`, the source of every function or class of the same
module that `fn` references (transitively, through nested code objects too), and the whole of tt/fused/pack.py.
A change to the layout code therefore makes old packs unused instead of loading them in the wrong layout
(e.g. a frozen snapshot of an older commit, or a stale pack after a layout change kept under the same key name).
Not covered: module-level constants (core lists, env switches) read by the packer; keep those in the key name or the
function, as before (gdn_attn2/3, .near1).
"""

import hashlib
import inspect
import os
import types

from tt.fused import pack as _pack_mod

_PACK_SRC = inspect.getsource(_pack_mod)
_MEMO = {}


def _names(code):
    out = set(code.co_names)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            out |= _names(c)
    return out


def code_sig(fn):
    """Hash of fn's source and of the same-module functions/classes it references (transitively)."""
    mod = inspect.getmodule(fn)
    seen, todo, parts = set(), [fn], []
    while todo:
        f = todo.pop()
        if id(f) in seen:
            continue
        seen.add(id(f))
        try:
            parts.append(inspect.getsource(f))
        except (OSError, TypeError):
            continue
        code = getattr(f, "__code__", None)
        if code is None:
            continue
        for n in sorted(_names(code)):
            g = getattr(mod, n, None)
            if (inspect.isfunction(g) or inspect.isclass(g)) and inspect.getmodule(g) is mod:
                todo.append(g)
    h = hashlib.sha256()
    for p in sorted(parts) + [_PACK_SRC]:
        h.update(p.encode())
    return h.hexdigest()[:12]


def pack_dir(fn):
    from tt.fused.gdn_layer import PACK_CACHE

    if fn not in _MEMO:
        _MEMO[fn] = os.path.join(PACK_CACHE, f"{fn.__module__.rsplit('.', 1)[-1]}.{fn.__name__}.{code_sig(fn)}")
    return _MEMO[fn]
