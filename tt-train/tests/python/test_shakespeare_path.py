# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only test: load_shakespeare_text() finds the file the build downloads (no device or network required)."""

import importlib.util
from pathlib import Path

import pytest

DATA_PY = Path(__file__).resolve().parents[2] / "sources" / "ttml" / "ttml" / "common" / "data.py"


@pytest.mark.parametrize("subdir", ["data", "tt-train/data"])
def test_load_shakespeare_text(tmp_path, monkeypatch, subdir):
    spec = importlib.util.spec_from_file_location("ttml_common_data", DATA_PY)
    data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data)
    path = tmp_path / subdir / "shakespeare.txt"
    path.parent.mkdir(parents=True)
    path.write_text("First Citizen:\nSpeak.\n", encoding="utf-8")
    monkeypatch.setenv("TT_METAL_HOME", str(tmp_path))

    assert data.load_shakespeare_text() == "First Citizen:\nSpeak."
