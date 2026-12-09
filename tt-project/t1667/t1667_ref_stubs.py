"""t1667, for a run on a box without the minimax-h3 diffusers branch only (pytest -p t1667_ref_stubs).

test_references_minimax_h3.py importorskips four modules of that branch at module level, so without the branch
the whole file skips. This puts EMPTY stand-in modules in their place so the file collects. A test that calls the
reference then fails with AttributeError: only the tests that never touch the reference mean anything here.
"""
import sys
import types

for _name in ("", ".before_encoder", ".packing_ref2va", ".encoders", ".packing"):
    _full = "diffusers.modular_pipelines.minimax_h3" + _name
    sys.modules.setdefault(_full, types.ModuleType(_full))
