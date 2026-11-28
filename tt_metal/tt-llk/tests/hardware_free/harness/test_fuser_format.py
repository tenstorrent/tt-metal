# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Fused sources must not depend on the host's clang-format when LLK_FUSER_FORMAT=0."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python_tests"))

from fuser import kernel_generator  # noqa: E402

SOURCES = (
    '#include "a.h"\nvoid f(){int x=1;\n}\n',
    "#define FUSED_TEST\nstruct   S{int a;};\n",
    "void run(){for(int i=0;i<4;++i){__builtin_trap();}}\n",
)


@pytest.fixture
def fake_host(tmp_path, monkeypatch):
    """A PATH with a clang-format that visibly rewrites its input, or one with none."""
    monkeypatch.delenv("LLK_FUSER_FORMAT", raising=False)
    tool_dir = tmp_path / "bin"
    tool_dir.mkdir()
    tool = tool_dir / "clang-format"
    tool.write_text(
        '#!/bin/sh\nif [ "$1" = "--version" ]; then echo "clang-format version 0"; exit 0; fi\n'
        "echo '// formatted'; cat\n"
    )
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    bare = tmp_path / "bare"
    bare.mkdir()
    for name in ("sh", "cat", "echo"):
        for d in ("/usr/bin", "/bin"):
            if (Path(d) / name).exists():
                (bare / name).symlink_to(Path(d) / name)
                break

    def render(with_tool: bool, tag: str):
        monkeypatch.setenv("PATH", f"{tool_dir}:{bare}" if with_tool else str(bare))
        out = tmp_path / tag
        return [kernel_generator.format_cpp(s, tmp_path, out) for s in SOURCES]

    return render


def test_pinned_off_is_host_independent(fake_host, monkeypatch):
    monkeypatch.setenv("LLK_FUSER_FORMAT", "0")
    with_tool = fake_host(True, "a")
    without_tool = fake_host(False, "b")
    assert with_tool == without_tool == list(SOURCES)
    assert kernel_generator.format_state() == "off"


def test_default_formats_when_tool_present(fake_host):
    assert fake_host(True, "a") != list(SOURCES)
    assert fake_host(False, "b") == list(SOURCES)
    assert kernel_generator.format_state() == "none"


def test_format_state_in_fused_key():
    import inspect

    from fuser import fuser_config

    assert "format_state" in inspect.getsource(fuser_config)
