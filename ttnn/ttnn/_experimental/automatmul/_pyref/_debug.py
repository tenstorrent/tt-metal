# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The Python reference shares the package's hook table: this module is automatmul._debug (one table for the C++ op
and the reference). Loaded as a package root (test_automatmul_kargs), the file next to this directory."""
import importlib
import importlib.util
import os
import sys

_pkg = __name__.rpartition(".")[0]  # ...automatmul._pyref
_parent = _pkg.rpartition(".")[0]  # ...automatmul
_m = None
if _parent:
    try:
        _m = importlib.import_module(_parent + "._debug")
    except ImportError:
        _m = None
if _m is None:
    _spec = importlib.util.spec_from_file_location(
        _pkg + "._debug_shared", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_debug.py"))
    _m = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_m)
sys.modules[__name__] = _m
