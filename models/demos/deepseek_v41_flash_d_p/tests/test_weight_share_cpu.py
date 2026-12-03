# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no ttnn): pone M1's weight registry (tt/weight_share.py): record under the main build, reuse under a sibling's,
refuse an unknown key, site keys by occurrence, the default path untouched."""

import importlib.util
import os
import sys
import types

_D = os.path.join(os.path.dirname(__file__), "..", "tt")


def _load():
    pkg = types.ModuleType("wspkg")
    pkg.__path__ = [_D]
    sys.modules["wspkg"] = pkg
    common = types.ModuleType("wspkg.common")
    common._LOADING = {"layer": None}
    sys.modules["wspkg.common"] = common
    spec = importlib.util.spec_from_file_location("wspkg.weight_share", os.path.join(_D, "weight_share.py"))
    ws = importlib.util.module_from_spec(spec)
    sys.modules["wspkg.weight_share"] = ws
    spec.loader.exec_module(ws)
    return ws, common


def test_record_reuse_and_refuse(expect_error):
    ws, common = _load()
    mesh = object()
    made = []

    def mk(v):
        return lambda: (made.append(v), v)[1]

    assert ws.shared(mesh, ws.key(0, "a"), mk("A0")) == "A0" and made == ["A0"]  # (no context: the upload, unrecorded)
    with ws.recording(mesh):
        common._LOADING["layer"] = 3
        a = ws.shared(mesh, ws.key(3, "attn.wq_b", (4, 8), "bfp8"), mk("W"))
        n1 = ws.site(mesh, "Norm.weight", (16,), None, mk("N1"))
        n2 = ws.site(mesh, "Norm.weight", (16,), None, mk("N2"))  # (a second norm of the layer: occurrence #1)
    assert (a, n1, n2) == ("W", "N1", "N2") and made == ["A0", "W", "N1", "N2"]
    with ws.reusing(mesh):
        common._LOADING["layer"] = 3
        assert ws.shared(mesh, ws.key(3, "attn.wq_b", (4, 8), "bfp8"), mk("X")) == "W"
        assert ws.site(mesh, "Norm.weight", (16,), None, mk("Y")) == "N1"
        assert ws.site(mesh, "Norm.weight", (16,), None, mk("Y")) == "N2"
        with expect_error(KeyError, "not recorded"):
            ws.shared(mesh, ws.key(3, "attn.wq_b", (4, 16), "bfp8"), mk("Z"))  # (another shape: refused, not guessed)
    assert made == ["A0", "W", "N1", "N2"]  # (reuse uploads nothing)
    assert ws.stats()["reused"] == 3
    with expect_error(RuntimeError, "before the main model recorded"):
        with ws.reusing(object()):
            pass
