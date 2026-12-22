# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Put live objects back the way they were after a scratch run that may have cached state on them.

``ScratchSnapshot(roots)`` records each root's attributes, the contents of its plain dict and list
attributes, and the live tracers. ``restore()`` puts every attribute back, drops the entries the run
added to those dicts and lists, frees the device tensors only the run's additions held, and releases
the tracers it created. The LTX pipeline's ``warm_kernels`` uses it: it compiles another shape's
programs while the warm shape's modules, buffers and traces stay live, so anything a lazy cache
built during it (built with dispatch off, its contents undefined) must not outlive it.
"""

from __future__ import annotations

from typing import Any, Iterable

import ttnn

from .tracing import _TRACED_WRAPPERS, Tracer


def _is_device_tensor(value: Any) -> bool:
    return (
        isinstance(value, ttnn.Tensor) and value.storage_type() == ttnn.StorageType.DEVICE and value.is_allocated()
    )


def _device_tensors(value: Any, out: list, depth: int = 0) -> list:
    """The device tensors in ``value`` and in its lists, tuples and dict values, a few levels deep."""
    if _is_device_tensor(value):
        out.append(value)
    elif depth < 3 and isinstance(value, (list, tuple)):
        for v in value:
            _device_tensors(v, out, depth + 1)
    elif depth < 3 and isinstance(value, dict):
        for v in value.values():
            _device_tensors(v, out, depth + 1)
    return out


def _buffer_key(tensor: Any) -> Any:
    """One buffer, whichever Python wrapper holds it."""
    try:
        return ("addr", tensor.buffer_address())
    except Exception:  # noqa: BLE001 - a tensor without one address is keyed by identity
        return ("id", id(tensor))


class ScratchSnapshot:
    def __init__(self, roots: Iterable[Any]) -> None:
        unique = {id(r): r for r in roots if r is not None}
        self._vars = [(r, dict(vars(r))) for r in unique.values()]
        self._contents = {}
        for _, attrs in self._vars:
            for v in attrs.values():
                if isinstance(v, dict):
                    self._contents[id(v)] = (v, dict(v))
                elif isinstance(v, list):
                    self._contents[id(v)] = (v, list(v))
        kept: list = []
        for _, attrs in self._vars:
            for v in attrs.values():
                _device_tensors(v, kept)
        self._kept = {_buffer_key(t) for t in kept}
        self._tracers = set(Tracer._instances)

    def restore(self) -> dict:
        """Undo the scratch run; returns ``{"tracers_released", "tensors_freed"}``."""
        dropped: list = []
        for root, before in self._vars:
            now = vars(root)
            for name in list(now):
                if name not in before:
                    dropped.append(now.pop(name))
                elif now[name] is not before[name]:
                    dropped.append(now[name])
                    now[name] = before[name]
            for name, value in before.items():
                now.setdefault(name, value)
        for obj, contents in self._contents.values():
            if isinstance(obj, dict):
                added = [v for k, v in obj.items() if k not in contents or contents[k] is not v]
                if added or len(obj) != len(contents):
                    dropped += added
                    obj.clear()
                    obj.update(contents)
            elif len(obj) != len(contents) or any(a is not b for a, b in zip(obj, contents)):
                dropped += [v for v in obj if all(v is not c for c in contents)]
                obj[:] = contents

        new_tracers = [t for t in list(Tracer._instances) if t not in self._tracers]
        if new_tracers:
            fresh = set(new_tracers)
            for wrapper in list(_TRACED_WRAPPERS):
                for ctx, tracer in list(wrapper._tracers.items()):
                    if tracer in fresh:
                        wrapper._tracers.pop(ctx, None)
                for keyed in list(wrapper._tracers_keyed.values()):
                    for key in [k for k, t in keyed.items() if t in fresh]:
                        del keyed[key]
            for tracer in new_tracers:
                tracer.release_trace()

        freed: dict = {}
        for tensor in _device_tensors(dropped, []):
            key = _buffer_key(tensor)
            if key not in self._kept and key not in freed:
                freed[key] = tensor
        for tensor in freed.values():
            ttnn.deallocate(tensor)
        return {"tracers_released": len(new_tracers), "tensors_freed": len(freed)}
