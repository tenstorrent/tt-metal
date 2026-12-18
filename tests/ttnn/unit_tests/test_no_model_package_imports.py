# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Fail when a ttnn unit test imports a demo or transformer model package."""

import re
from pathlib import Path

_IMPORT = re.compile(r"^\s*(from|import) models\.(demos|tt_transformers)\b", re.MULTILINE)


def test_unit_tests_do_not_import_model_packages():
    root = Path(__file__).resolve().parent
    offenders = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*.py")
        if _IMPORT.search(path.read_text(encoding="utf-8"))
    )
    assert not offenders, "unit tests import a demo or transformer model package:\n" + "\n".join(offenders)
