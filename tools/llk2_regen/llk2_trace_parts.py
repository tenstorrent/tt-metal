# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Usage: TT_LLK2_TRACE_DIR=<dir> TT_LLK2_TRACE_PARTS='<part>=<glob>[,<glob>];...' \\
          PYTHONPATH=tools/llk2_regen:$PYTHONPATH pytest -p llk2_trace_parts <test> ...

pytest plugin for the LLK 2.0 trace hook: tells the C++ hook which model part (from the model config's `parts`)
each op launch belongs to. It wraps the methods (__init__, __call__, forward and every public method) of classes and
the public module-level functions defined in modules whose file matches a part's globs (paths relative to the
tt-metal root), and keeps TT_LLK2_PART in the process environment set to the innermost part on the Python call stack;
the C++ hooks read it when a kernel is prepared and when an op launches. Ops outside every part get no part.

It changes no op, tensor or result: the wrappers only push and pop a part name. Off unless both TT_LLK2_TRACE_DIR
and TT_LLK2_TRACE_PARTS are set. `trace_to_kernels.py --parts-env <model.yaml>` prints the TT_LLK2_TRACE_PARTS value.
"""
from __future__ import annotations

import fnmatch
import functools
import importlib.abc
import inspect
import os
import sys
from pathlib import Path

_PART_ENV = "TT_LLK2_PART"
_stack: list[str] = []
_parts: list[tuple[str, list[str]]] = []
_root: Path | None = None
_wrapped_modules: set[str] = set()


def parse_parts(spec: str) -> list[tuple[str, list[str]]]:
    out = []
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, _, globs = chunk.partition("=")
        out.append((name.strip(), [g.strip() for g in globs.split(",") if g.strip()]))
    return out


def part_of_file(path: str | None) -> str | None:
    if not path or _root is None:
        return None
    try:
        rel = Path(path).resolve().relative_to(_root).as_posix()
    except ValueError:
        return None
    for name, globs in _parts:
        for g in globs:
            # "dir/**" matches everything under dir; fnmatch's "*" already crosses "/".
            if fnmatch.fnmatch(rel, g) or (g.endswith("/**") and rel.startswith(g[:-2])):
                return name
    return None


def _set_env(part: str | None) -> None:
    if part is None:
        os.environ.pop(_PART_ENV, None)
    else:
        os.environ[_PART_ENV] = part


def _wrap(fn, part: str):
    if getattr(fn, "__llk2_part__", None) is not None:
        return fn

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        prev = _stack[-1] if _stack else None
        _stack.append(part)
        if prev != part:
            _set_env(part)
        try:
            return fn(*args, **kwargs)
        finally:
            _stack.pop()
            if prev != part:
                _set_env(prev)

    wrapper.__llk2_part__ = part
    return wrapper


def _plain_function(obj) -> bool:
    return (
        inspect.isfunction(obj)
        and not inspect.isgeneratorfunction(obj)
        and not inspect.iscoroutinefunction(obj)
        and not inspect.isasyncgenfunction(obj)
    )


def wrap_module(module) -> int:
    name = getattr(module, "__name__", None)
    if name is None or name in _wrapped_modules:
        return 0
    part = part_of_file(getattr(module, "__file__", None))
    if part is None:
        return 0
    _wrapped_modules.add(name)
    n = 0
    for attr, obj in list(vars(module).items()):
        if _plain_function(obj) and obj.__module__ == name and not attr.startswith("_"):
            setattr(module, attr, _wrap(obj, part))
            n += 1
        elif inspect.isclass(obj) and obj.__module__ == name:
            for meth, fn in list(vars(obj).items()):
                if not _plain_function(fn):
                    continue
                if meth in ("__init__", "__call__", "forward") or not meth.startswith("_"):
                    setattr(obj, meth, _wrap(fn, part))
                    n += 1
    return n


class _Finder(importlib.abc.MetaPathFinder):
    """Wraps part modules imported after the plugin starts."""

    def find_spec(self, fullname, path, target=None):
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is None:
                continue
            if spec.loader is None or part_of_file(spec.origin) is None or not hasattr(spec.loader, "exec_module"):
                return None
            loader = spec.loader
            original = loader.exec_module

            def exec_module(module, _original=original):
                _original(module)
                wrap_module(module)

            try:
                loader.exec_module = exec_module
            except (AttributeError, TypeError):
                return None
            return spec
        return None


def install(root: str | os.PathLike, spec: str) -> None:
    global _root, _parts
    _root = Path(root).resolve()
    _parts = parse_parts(spec)
    for module in list(sys.modules.values()):
        wrap_module(module)
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


def pytest_configure(config):
    spec = os.environ.get("TT_LLK2_TRACE_PARTS")
    if not os.environ.get("TT_LLK2_TRACE_DIR") or not spec:
        return
    root = os.environ.get("TT_METAL_HOME") or str(config.rootpath)
    install(root, spec)


def pytest_collection_finish(session):
    # Test modules (and the model modules they import) are loaded by now; wrap any the finder did not see.
    if _root is not None:
        for module in list(sys.modules.values()):
            wrap_module(module)
