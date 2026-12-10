"""Pytest plugin (-p g6v_redirect, with this folder on PYTHONPATH): ttnn.operations.gen_to_memory_config resolves to
the experiment copy g6v/ (valid_face_rows variant), so the golden suite and the op's unit tests run it unchanged.
G6V_VALID_FACE_ROWS=0 runs the copy with the knob off (the baseline)."""

import importlib.util
import os
import sys
from pathlib import Path

import ttnn  # noqa: F401  (ttnn.operations must exist first)
import ttnn.operations

_HERE = Path(__file__).resolve().parent / "g6v"
_NAME = "ttnn.operations.gen_to_memory_config"

if getattr(sys.modules.get(_NAME), "__file__", "") != str(_HERE / "__init__.py"):
    for key in [k for k in sys.modules if k == _NAME or k.startswith(_NAME + ".")]:
        del sys.modules[key]
    _spec = importlib.util.spec_from_file_location(
        _NAME, _HERE / "__init__.py", submodule_search_locations=[str(_HERE)]
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_NAME] = _mod
    _spec.loader.exec_module(_mod)
    ttnn.operations.gen_to_memory_config = _mod
    _desc = sys.modules[_NAME + ".gen_to_memory_config_program_descriptor"]
    _desc.VALID_FACE_ROWS = os.environ.get("G6V_VALID_FACE_ROWS", "1") != "0"
    print(f"G6V_REDIRECT {_NAME} -> {_HERE} VALID_FACE_ROWS={_desc.VALID_FACE_ROWS}", flush=True)
