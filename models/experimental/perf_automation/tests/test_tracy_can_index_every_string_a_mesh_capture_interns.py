# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The tracy tools this tool profiles with can index more strings than a large mesh capture interns.

Every op dispatched to every chip interns two unique strings in tracy's server (its "id:" zone text and
its op message). Stock tracy indexes them in 3 bytes, so a capture past 2^24 strings wraps and tags
zones with other ops' text: GLM-5.3-Flash at batch 32 on a 32-chip BH Galaxy (2026-12-09) recorded 33M
op zones, and the ops report died on the first malformed row after a 10-hour capture. tt-metal carries
the widening as a configure-time patch on the submodule; these pin that it stays listed and applies.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[4]
_THIRD_PARTY = _REPO / "tt_metal" / "third_party"
_CMAKE = _THIRD_PARTY / "CMakeLists.txt"
_TRACY = _THIRD_PARTY / "tracy"


def _listed_patches():
    """Patch names in the CMake code (comments excluded), in order, however the formatter lays them out."""
    code = [ln for ln in _CMAKE.read_text().splitlines() if not ln.lstrip().startswith("#")]
    return list(dict.fromkeys(re.findall(r"\btracy_[\w.]+\.patch\b", "\n".join(code))))


def _string_index_patch():
    for name in _listed_patches():
        if "StringIdx" in (_THIRD_PARTY / name).read_text():
            return _THIRD_PARTY / name
    return None


def test_the_string_index_patch_is_applied_at_configure():
    p = _string_index_patch()
    assert p is not None, "no patch listed in %s widens tracy's StringIdx" % _CMAKE
    added = "".join(ln for ln in p.read_text().splitlines() if ln.startswith("+"))
    assert "m_idx[3]" not in added and "3 )" not in added, "the patch still copies 3 bytes somewhere"


def test_every_listed_patch_exists():
    names = _listed_patches()
    assert names, "the configure-time patch list is empty or no longer parseable"
    for name in names:
        assert (_THIRD_PARTY / name).is_file(), name


@pytest.mark.skipif(not (_TRACY / "server").is_dir() or not shutil.which("git"), reason="tracy submodule absent")
@pytest.mark.parametrize("name", _listed_patches())
def test_each_patch_applies_or_is_already_applied(name):
    """Configure FATAL_ERRORs on a patch that neither applies nor reverse-applies; catch that here."""
    patch = str(_THIRD_PARTY / name)
    fwd = subprocess.run(["git", "apply", "--check", patch], cwd=_TRACY, capture_output=True)
    rev = subprocess.run(["git", "apply", "--check", "--reverse", patch], cwd=_TRACY, capture_output=True)
    assert fwd.returncode == 0 or rev.returncode == 0, (fwd.stderr, rev.stderr)
