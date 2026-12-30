# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
The fused-kernel cache key and the profiler ``__FILE__`` values do not depend on where the checkout and the
build tree live, nor on whether either is reached through a symlink. Marker ids hash ``__FILE__`` and the key
names the cached ELF, so a leaked root splits the cache and shifts the ids between machines. The compiler is
the host one: only the preprocessor runs, and ``-fmacro-prefix-map`` is the same GCC feature the device compiler uses.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fuser.fuser_config import FuserConfig, GlobalConfig
from fuser.operand import OperandRegistry
from helpers.chip_architecture import ChipArchitecture
from helpers.test_config import CoverageBuild, ProfilerBuild, TestConfig

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host g++")

KERNEL = "const char *kernel_file = __FILE__;\n#include <marker.h>\n"
MARKER_HEADER = "const char *header_file = __FILE__;\n"
CLASS_STATE = (
    "ARTEFACTS_DIR",
    "LLK_ROOT",
    "TESTS_WORKING_DIR",
    "LINKER_SCRIPTS",
    "OPTIONS_COMPILE",
    "MEMORY_LAYOUT_LD_SCRIPT",
    "NON_COVERAGE_OPTIONS_COMPILE",
)


def lay_out(tmp_path, name, *, linked):
    """A checkout and a build root under ``name``; with ``linked`` both are reached through symlinks."""
    base = tmp_path / name
    checkout, build = base / "checkout" / "llk", base / "scratch" / "build"
    (checkout / "tests" / "helpers").mkdir(parents=True)
    (checkout / "tests" / "helpers" / "marker.h").write_text(MARKER_HEADER)
    build.mkdir(parents=True)
    if not linked:
        return checkout, build
    links = base / "links"
    links.mkdir()
    (links / "llk").symlink_to(checkout)
    (links / "build").symlink_to(build)
    return links / "llk", links / "build"


def build_one(monkeypatch, checkout, build, *, resolved_includes=False):
    """Compile one fused kernel part under these roots; returns the cache key and the preprocessed text.
    With ``resolved_includes`` the headers are reached through the resolved checkout path, as a tool that resolves symlinks would.
    """
    for state in CLASS_STATE:
        monkeypatch.setattr(TestConfig, state, getattr(TestConfig, state, None))
    monkeypatch.setattr(TestConfig, "ARTEFACTS_DIR", build)
    monkeypatch.setattr(TestConfig, "LLK_ROOT", checkout)
    monkeypatch.setattr(TestConfig, "TESTS_WORKING_DIR", checkout / "tests")
    monkeypatch.setattr(TestConfig, "LINKER_SCRIPTS", checkout / "tests/helpers/ld")
    monkeypatch.setattr(TestConfig, "OPTIONS_COMPILE", None)
    monkeypatch.setattr(TestConfig, "WITH_COVERAGE", False)

    config = FuserConfig(
        [], GlobalConfig(architecture=ChipArchitecture.QUASAR), OperandRegistry(), []
    )
    config.profiler_build = ProfilerBuild.Yes
    config.coverage_build = CoverageBuild.No
    config.skip_build_header = True
    config.generate_variant_hash()
    config.test_name = "sources/fused"
    config.test_source_path = "sources/fused.cpp"
    config._kernel_sources = {"unpack": KERNEL}

    include_root = checkout.resolve() if resolved_includes else checkout
    options, _, _ = config._compose_compile_options(
        [f"-I{include_root / 'tests'}", f"-I{include_root / 'tests/helpers'}"]
    )
    compiles = []

    def fake_compiler(command, cwd, source=None):
        compiles.append((command, source))
        Path(command[command.index("-o") + 1]).write_bytes(b"elf")

    monkeypatch.setattr("helpers.test_config.run_shell_command", fake_compiler)
    command = ["g++", *options.split(), "-x", "c++", "-", "-o", str(build / "out.elf")]
    config._compile_kernel_part("unpack", command, config._kernel_source_include())

    argv, cached_source = compiles[0]
    (cache_dir,) = (build / "fused-kernels").iterdir()
    maps = [token for token in argv if token.startswith("-fmacro-prefix-map=")]
    assert maps, "the profiler build carries no prefix maps"
    text = subprocess.run(
        [
            "g++",
            "-E",
            "-P",
            "-x",
            "c++",
            "-",
            f"-I{include_root / 'tests/helpers'}",
            *maps,
        ],
        input=cached_source,
        capture_output=True,
        text=True,
        check=True,
        cwd=checkout,
    ).stdout
    return cache_dir.name, text


LAYOUTS = [
    ("a", False),
    ("b-longer-root", False),
    ("a", True),
    ("b-longer-root", True),
]


def test_cache_key_and_file_macros_ignore_build_and_checkout_roots(
    monkeypatch, tmp_path
):
    results = {}
    for name, linked in LAYOUTS:
        checkout, build = lay_out(tmp_path / f"{linked}", name, linked=linked)
        results[(name, linked)] = build_one(monkeypatch, checkout, build)
        shutil.rmtree(build / "fused-kernels")

    keys = {key for key, _ in results.values()}
    files = {
        tuple(re.findall(r'(?:kernel|header)_file = "([^"]*)"', text))
        for _, text in results.values()
    }
    assert len(keys) == 1, results
    (spelled,) = files
    assert len(spelled) == 2, results
    for path in spelled:
        assert not path.startswith("/"), f"a root leaked into __FILE__: {path}"


def test_resolved_include_paths_match_the_given_spelling(monkeypatch, tmp_path):
    """Headers reached through the resolved -I path in the symlinked layouts give the same key and a root-free __FILE__."""
    checkout, build = lay_out(tmp_path / "real", "a", linked=False)
    base_key, _ = build_one(monkeypatch, checkout, build)
    shutil.rmtree(build / "fused-kernels")
    for name in ("a", "b-longer-root"):
        checkout, build = lay_out(tmp_path / f"linked-{name}", name, linked=True)
        assert checkout.resolve() != checkout
        key, text = build_one(monkeypatch, checkout, build, resolved_includes=True)
        assert key == base_key, (name, text)
        for path in re.findall(r'(?:kernel|header)_file = "([^"]*)"', text):
            assert not path.startswith("/"), f"a root leaked into __FILE__: {path}"
