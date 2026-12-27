# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Fused sources are unformatted, so they do not depend on the host's clang-format, unless LLK_FUSER_FORMAT=1."""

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


def test_default_is_unformatted_and_host_independent(fake_host):
    with_tool = fake_host(True, "a")
    state_with_tool = kernel_generator.format_state()
    without_tool = fake_host(False, "b")
    assert with_tool == without_tool == list(SOURCES)
    assert state_with_tool == kernel_generator.format_state() == "off"


def test_pinned_off_matches_the_default(fake_host, monkeypatch):
    monkeypatch.setenv("LLK_FUSER_FORMAT", "0")
    assert fake_host(True, "a") == fake_host(False, "b") == list(SOURCES)
    assert kernel_generator.format_state() == "off"


def test_format_on_request_formats_and_keys_on_the_version(fake_host, monkeypatch):
    monkeypatch.setenv("LLK_FUSER_FORMAT", "1")
    formatted = fake_host(True, "a")
    assert formatted != list(SOURCES)
    assert all(out.startswith("// formatted") for out in formatted)
    assert kernel_generator.format_state() == "on:clang-format version 0"


def test_format_on_request_without_clang_format_is_an_error(fake_host, monkeypatch):
    monkeypatch.setenv("LLK_FUSER_FORMAT", "1")
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        RuntimeError, match="needs clang-format"
    ):
        fake_host(False, "a")


def test_formatter_version_is_in_the_cache_key(tmp_path, monkeypatch):
    # Two clang-format versions, one source, one cache directory: the second must not reuse the first's output.
    monkeypatch.setenv("LLK_FUSER_FORMAT", "1")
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


def _variant_id(monkeypatch, tmp_path, state):
    from fuser.fuser_config import FuserConfig

    if state is None:
        monkeypatch.delenv("LLK_FUSER_FORMAT", raising=False)
    else:
        monkeypatch.setenv("LLK_FUSER_FORMAT", state)
    monkeypatch.setenv("PATH", str(tmp_path))
    config = _hash_config(FuserConfig)
    config.generate_variant_hash()
    return config.variant_id


def _hash_config(FuserConfig):
    """An empty fused case, built the way the fuser builds one."""
    from fuser.fuser_config import GlobalConfig
    from fuser.operand import OperandRegistry
    from helpers.chip_architecture import ChipArchitecture

    return FuserConfig(
        [], GlobalConfig(architecture=ChipArchitecture.QUASAR), OperandRegistry(), []
    )


def test_variant_id_follows_the_format_state(tmp_path, monkeypatch):
    # One artifacts dir, one case, LLK_FUSER_FORMAT flipped: the second run must not reuse the first's variant.
    default = _variant_id(monkeypatch, tmp_path, None)
    assert default == _variant_id(monkeypatch, tmp_path, "0")
    tool_dir = _fake_formatter(tmp_path, "host", "0")
    monkeypatch.setenv("PATH", f"{tool_dir}:/usr/bin:/bin")
    # The default does not depend on the host's clang-format; a request for formatting does.
    assert default == _variant_id_on_path(monkeypatch, None)
    assert default != _variant_id_on_path(monkeypatch, "1")


def _fake_formatter(tmp_path, name, version):
    tool_dir = tmp_path / name
    tool_dir.mkdir()
    tool = tool_dir / "clang-format"
    tool.write_text(
        f'#!/bin/sh\nif [ "$1" = "--version" ]; then echo "clang-format version {version}"; exit 0; fi\n'
        "echo '// formatted'; cat\n"
    )
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    return tool_dir


def _fused_build(tmp_path, monkeypatch, artefacts):
    """One generate_and_build_test of a stub pipeline, device compile replaced by a file write."""
    from fuser.fuser_config import FuserConfig, GlobalConfig
    from fuser.operand import OperandRegistry
    from helpers.chip_architecture import ChipArchitecture
    from helpers.test_config import CoverageBuild, ProfilerBuild, TestConfig

    sources = []

    def compile_part(self, name, command, source):
        sources.append(self._kernel_sources[name])
        Path(command[-1]).write_text(self._kernel_sources[name])

    monkeypatch.setattr(TestConfig, "_compile_kernel_part", compile_part)
    monkeypatch.setattr(
        TestConfig, "_extra_src_include_flag_lists", lambda self: ([], [])
    )
    monkeypatch.setattr(
        TestConfig,
        "_argv",
        staticmethod(lambda *parts: ["g++", "-x", "c++", "-", "-o", parts[-1][0]]),
    )
    for attr in (
        "GXX",
        "ARCH_COMPUTE",
        "OPTIONS_ALL",
        "OPTIONS_LINK",
        "RISCV_SOURCES",
        "LINKER_SCRIPTS",
        "CODE_SHIFT",
        "ENABLE_PERF_COUNTERS",
        "DEVICE_PRINT_ENABLED",
    ):
        monkeypatch.setattr(TestConfig, attr, "", raising=False)
    monkeypatch.setattr(TestConfig, "LINKER_SCRIPTS", tmp_path, raising=False)
    monkeypatch.setattr(FuserConfig, "_kernel_source_include", lambda self: "")
    monkeypatch.setattr(
        FuserConfig, "_barrier_reservation_include", lambda self: "", raising=False
    )
    monkeypatch.setattr(TestConfig, "build_shared_artefacts", lambda self: None)
    # The compile is replaced above, so no SFPI compiler is needed.
    monkeypatch.setattr(TestConfig, "require_toolchain", staticmethod(lambda: None))
    monkeypatch.setattr(
        TestConfig, "resolve_compile_options", lambda self: ("", tmp_path / "l.ld", "")
    )
    monkeypatch.setattr(
        kernel_generator, "generate_kernels", lambda config: {"math": "int f();\n"}
    )
    monkeypatch.setattr(TestConfig, "INFRA_TESTING", False)
    monkeypatch.setattr(TestConfig, "ARTEFACTS_DIR", artefacts, raising=False)
    monkeypatch.setattr(TestConfig, "SYNC_DIR", tmp_path / "sync", raising=False)
    monkeypatch.setattr(TestConfig, "KERNEL_COMPONENTS", ["math"])
    for attr in ("SHARED_OBJ_DIR", "PROFILER_SHARED_OBJ_DIR", "TESTS_WORKING_DIR"):
        monkeypatch.setattr(TestConfig, attr, tmp_path, raising=False)
    monkeypatch.setenv("LLK_HOME", str(tmp_path / "llk"))
    (tmp_path / "sync").mkdir(exist_ok=True)

    config = FuserConfig(
        [],
        GlobalConfig(architecture=ChipArchitecture.QUASAR, regenerate_cpp=True),
        OperandRegistry(),
        [],
    )
    config.coverage_build = CoverageBuild.No
    config.profiler_build = ProfilerBuild.No
    config.OPTIONS_ALL = ""
    config.ARTEFACTS_DIR = artefacts
    config.test_name = "fused/case.cpp"
    config.generate_variant_hash()
    done = artefacts / config.test_name / config.variant_id / ".build_complete"
    existed = done.exists()
    config.generate_and_build_test()
    return config.variant_id, existed, done.exists(), sources


def test_second_build_after_a_format_change_regenerates(tmp_path, monkeypatch):
    # One artifacts dir: pinned off, then formatting requested with a clang-format on PATH, then a newer clang-format.
    artefacts = tmp_path / "artefacts"
    monkeypatch.setenv("LLK_FUSER_FORMAT", "0")
    first_id, first_existed, first_done, first_src = _fused_build(
        tmp_path, monkeypatch, artefacts
    )
    monkeypatch.setenv("LLK_FUSER_FORMAT", "1")
    tool_dir = _fake_formatter(tmp_path, "host", "0")
    monkeypatch.setenv("PATH", f"{tool_dir}:/usr/bin:/bin")
    second_id, second_existed, second_done, second_src = _fused_build(
        tmp_path, monkeypatch, artefacts
    )
    tool_dir = _fake_formatter(tmp_path, "upgraded", "1")
    monkeypatch.setenv("PATH", f"{tool_dir}:/usr/bin:/bin")
    third_id, third_existed, third_done, _ = _fused_build(
        tmp_path, monkeypatch, artefacts
    )
    assert len({first_id, second_id, third_id}) == 3
    assert (not third_existed) and third_done
    assert (not first_existed) and first_done
    assert (not second_existed) and second_done
    assert not any("// formatted" in s for s in first_src)
    assert all("// formatted" in s for s in second_src)


def test_variant_id_follows_the_formatter_version(tmp_path, monkeypatch):
    ids = []
    for version in ("1", "2"):
        tool_dir = _fake_formatter(tmp_path, f"v{version}", version)
        monkeypatch.setenv("PATH", f"{tool_dir}:/usr/bin:/bin")
        ids.append(_variant_id_on_path(monkeypatch, "1"))
    assert ids[0] != ids[1]


def _variant_id_on_path(monkeypatch, state):
    from fuser.fuser_config import FuserConfig

    if state is None:
        monkeypatch.delenv("LLK_FUSER_FORMAT", raising=False)
    else:
        monkeypatch.setenv("LLK_FUSER_FORMAT", state)
    config = _hash_config(FuserConfig)
    config.generate_variant_hash()
    return config.variant_id
