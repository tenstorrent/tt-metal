# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Imports MAGI-2's VAE reference modules (SandAI-org/MAGI-2-preview @ f68a0f9, Apache-2.0) from $MAGI2_CODE on a
CPU host. The reference files are used unmodified except for these stubs:

- `magi_compiler.api.magi_compile` (turbo_vaed.py, decorates `TurboVAED.decode`): SandAI's CUDA compiler, not
  installed; replaced by an identity decorator. The tests use `TurboVAEDDecoder3d`, which it does not touch.
- `torch.compile` (vae2_2.py, decorates every forward): identity while vae2_2.py is imported, so the reference runs
  eagerly on CPU instead of invoking inductor.
- sa_audio_vae.py's factory helpers nest double quotes in f-strings (Python >= 3.12 syntax). Under an older Python
  the source is loaded with those quotes changed to single quotes; nothing else is changed. The tests use
  `OobleckDecoder`, which does not contain them.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.machinery
import importlib.util
import os
import sys
import types

import pytest
import torch


def _code_dir() -> str:
    path = os.environ.get("MAGI2_CODE")
    if not path or not os.path.isdir(os.path.join(path, "inference", "model")):
        pytest.fail(f"MAGI2_CODE must point at the MAGI-2 code checkout (got {path!r})")
    return path


def _install_magi_compiler_stub() -> None:
    try:
        importlib.import_module("magi_compiler.api")
        return
    except ImportError:
        pass

    def magi_compile(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

    package = types.ModuleType("magi_compiler")
    api = types.ModuleType("magi_compiler.api")
    api.magi_compile = magi_compile
    package.api = api
    sys.modules["magi_compiler"] = package
    sys.modules["magi_compiler.api"] = api


@contextlib.contextmanager
def _torch_compile_disabled():
    original = torch.compile

    def identity(fn=None, **kwargs):
        return fn if fn is not None else (lambda f: f)

    torch.compile = identity
    try:
        yield
    finally:
        torch.compile = original


class _Py311FstringLoader(importlib.machinery.SourceFileLoader):
    def get_data(self, path):
        data = super().get_data(path)
        return data.replace(b'{cfg.get("type")}', b"{cfg.get('type')}") if path == self.path else data


def _load_with_py311_fstrings(name: str, path: str) -> types.ModuleType:
    loader = _Py311FstringLoader(name, path)
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    sys.modules[name] = module
    loader.exec_module(module)
    return module


def import_reference(name: str) -> types.ModuleType:
    """`inference.model.<name>` from $MAGI2_CODE, e.g. "turbo_vaed", "sa_audio_vae", "vae2_2"."""
    if not name.isidentifier():
        raise ValueError(f"not a module name: {name!r}")
    code = _code_dir()
    if code not in sys.path:
        sys.path.insert(0, code)
    _install_magi_compiler_stub()

    full_name = f"inference.model.{name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    with _torch_compile_disabled():
        try:
            return importlib.import_module(full_name)
        except SyntaxError:
            if sys.version_info >= (3, 12):
                raise
            sys.modules.pop(full_name, None)
            return _load_with_py311_fstrings(full_name, os.path.join(code, "inference", "model", f"{name}.py"))
