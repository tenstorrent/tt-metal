"""pone perf-trace: a digest of the HOST bookkeeping reachable from an object (P's slot state, its caches, rings, memos): every
primitive leaf (int / float / bool / str / None, tuples of them) by attribute path; device tensors and torch tensors only by
shape (their addresses / values are not bookkeeping). A replayed chunk runs no Python, so whatever host state the eager chunk
updates must be updated by the replay path too: digest(after the eager pass) vs digest(after the replay pass) lists what is
missing. CPU only (no ttnn import: tensors are recognised by duck typing)."""

from __future__ import annotations

_PRIM = (int, float, bool, str, type(None))


def _is_tensor(x) -> bool:
    t = type(x)
    return t.__name__ == "Tensor" and t.__module__.split(".")[0] in ("ttnn", "torch") or hasattr(x, "buffer_address")


def digest(
    root, name: str = "root", max_depth: int = 7, max_items: int = 512, skip=("weights", "w", "ck", "mesh", "md")
):
    out, seen = {}, set()

    def walk(x, path, depth):
        if isinstance(x, _PRIM):
            out[path] = x
            return
        if _is_tensor(x):
            try:
                out[path] = ("T", tuple(int(v) for v in x.shape))
            except Exception:  # noqa: BLE001
                out[path] = ("T",)
            return
        if depth >= max_depth or id(x) in seen:
            return
        seen.add(id(x))
        if isinstance(x, (list, tuple)):
            if all(isinstance(v, _PRIM) for v in x):
                out[path] = tuple(x)
                return
            for i, v in enumerate(x[:max_items]):
                walk(v, f"{path}[{i}]", depth + 1)
            return
        if isinstance(x, dict):
            for k in list(x)[:max_items]:
                walk(x[k], f"{path}[{k!r}]", depth + 1)
            return
        if isinstance(x, (set, frozenset)):
            if all(isinstance(v, _PRIM) for v in x):
                out[path] = tuple(sorted(x, key=repr))
            return
        d = getattr(x, "__dict__", None)
        if d is None or callable(x) and not hasattr(x, "__dict__"):
            return
        mod = type(x).__module__ or ""
        if mod.startswith(("ttnn", "torch", "numpy", "concurrent", "threading", "logging")):
            return
        for k, v in list(d.items()):
            if k in skip or callable(v) and not hasattr(v, "__dict__"):
                continue
            walk(v, f"{path}.{k}", depth + 1)

    walk(root, name, 0)
    return out


def diff(a: dict, b: dict, limit: int = 40) -> dict:
    """keys whose values differ (or exist on one side only): {path: (a, b)}"""
    keys = sorted(set(a) | set(b))
    bad = {
        k: (a.get(k, "<absent>"), b.get(k, "<absent>")) for k in keys if a.get(k, "<absent>") != b.get(k, "<absent>")
    }
    return dict(n_a=len(a), n_b=len(b), n_diff=len(bad), first={k: repr(v)[:200] for k, v in list(bad.items())[:limit]})
