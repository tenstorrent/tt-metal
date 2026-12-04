# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Fused sources must not depend on the host's clang-format when LLK_FUSER_FORMAT=0."""

from __future__ import annotations

import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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


def test_formatter_version_is_in_the_cache_key(tmp_path, monkeypatch):
    # Two clang-format versions, one source, one cache directory: the second must not reuse the first's output.
    monkeypatch.delenv("LLK_FUSER_FORMAT", raising=False)
    outputs = []
    for version in ("1", "2"):
        tool_dir = tmp_path / f"v{version}"
        tool_dir.mkdir()
        tool = tool_dir / "clang-format"
        tool.write_text(
            f'#!/bin/sh\nif [ "$1" = "--version" ]; then echo "clang-format version {version}"; exit 0; fi\n'
            f"echo '// v{version}'; cat\n"
        )
        tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("PATH", f"{tool_dir}:/usr/bin:/bin")
        kernel_generator._format_cpp.cache_clear()
        outputs.append(
            kernel_generator.format_cpp(SOURCES[0], tmp_path, tmp_path / "cache")
        )
    assert [out.splitlines()[0] for out in outputs] == ["// v1", "// v2"]


def _cached_build(tmp_path, monkeypatch, artefacts, kernel, debug=False):
    """Run FuserConfig's cached compile with the host g++ preprocessing in place of the device compile."""
    from fuser.fuser_config import FuserConfig
    from helpers.chip_architecture import ChipArchitecture
    from helpers.test_config import CoverageBuild, TestConfig

    def preprocess(self, name, command, source):
        if debug:
            subprocess.run(
                command[:-2] + ["-g", "-c", "-o", command[-1]],
                input=source,
                text=True,
                check=True,
            )
            return
        out = subprocess.run(
            command[:-2] + ["-E"],
            input=source,
            text=True,
            capture_output=True,
            check=True,
        )
        Path(command[-1]).write_text(out.stdout)

    monkeypatch.setattr(TestConfig, "_compile_kernel_part", preprocess)
    config = FuserConfig.__new__(FuserConfig)
    config.global_config = SimpleNamespace(architecture=ChipArchitecture.QUASAR)
    config._kernel_sources = {"math": kernel}
    config.skip_build_header = True
    config.coverage_build = CoverageBuild.No
    config.OPTIONS_ALL = ""
    config.ARTEFACTS_DIR = artefacts
    config.test_name = Path("fused/case.cpp")
    config.variant_id = "v"
    config._kernel_source_include = lambda: '#include "driver.cpp"\n'
    out = tmp_path / f"{artefacts.name}.i"
    command = ["g++", f"-I{artefacts}", "-x", "c++", "-", "-o", str(out)]
    config._compile_kernel_part("math", command, '#include "driver.cpp"\n')
    keys = [p.name for p in (artefacts / "fused-kernels").iterdir()]
    return keys, out.read_bytes() if debug else out.read_text()


def _code(preprocessed):
    """Preprocessed text without line markers, which name the real paths."""
    return [line for line in preprocessed.splitlines() if not line.startswith("#")]


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host g++")
def test_cached_kernel_file_name_is_host_free(tmp_path, monkeypatch):
    kernel = "const char* zone = __FILE__;\n"
    monkeypatch.setenv("LLK_FUSER_FORMAT", "0")
    _, out_a = _cached_build(tmp_path, monkeypatch, tmp_path / "build_a", kernel)
    monkeypatch.delenv("LLK_FUSER_FORMAT")
    _, out_b = _cached_build(tmp_path, monkeypatch, tmp_path / "build_b", kernel)
    # __FILE__ carries neither the build root nor the cache key.
    assert '"fused-kernels/kernel.cpp"' in out_a
    assert _code(out_a) == _code(out_b)


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host g++")
def test_cached_kernel_debug_info_is_host_free(tmp_path, monkeypatch):
    kernel = "int f(int a) { return a + 1; }\n"
    monkeypatch.setenv("LLK_FUSER_FORMAT", "0")
    _, obj_a = _cached_build(
        tmp_path, monkeypatch, tmp_path / "build_a", kernel, debug=True
    )
    _, obj_b = _cached_build(
        tmp_path, monkeypatch, tmp_path / "build_b", kernel, debug=True
    )
    # Full objects with -g, DWARF included, carry neither build root.
    assert obj_a == obj_b
    for root in ("build_a", "build_b"):
        assert str(tmp_path / root).encode() not in obj_a + obj_b


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host g++")
def test_cache_key_follows_the_kernel_text(tmp_path, monkeypatch):
    build = tmp_path / "build"
    monkeypatch.setenv("LLK_FUSER_FORMAT", "0")
    first, _ = _cached_build(tmp_path, monkeypatch, build, "int a;\n")
    monkeypatch.delenv("LLK_FUSER_FORMAT")
    again, _ = _cached_build(tmp_path, monkeypatch, build, "int a;\n")
    other, _ = _cached_build(tmp_path, monkeypatch, build, "int b;\n")
    assert sorted(first) == sorted(again)
    assert len(other) == 2
