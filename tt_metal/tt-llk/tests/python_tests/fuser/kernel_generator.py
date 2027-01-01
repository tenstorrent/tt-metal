# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import os
import re
import shutil
import subprocess
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Dict

from filelock import FileLock
from helpers.chip_architecture import ChipArchitecture
from helpers.profiler import Profiler

from .arch_common import sfpu_common
from .base_sfpu import Sfpu
from .fuser_config import FuserConfig
from .sfpu_node import SfpuNode

FUSED_TESTS_DIR = Path("sources/fused_tests")

# A profiler marker id is a 16-bit hash of "LLK_PROFILER:<__FILE__>:<__LINE__>:<name>" (profiler.h), and the host
# rejects two different markers sharing one. Across the ~2700 generated perf sources about one such pair is expected,
# so render() moves a colliding marker down a line, deterministically, until the ids are distinct.
_MARKER = re.compile(r'\b(?:ZONE_SCOPED|TIMESTAMP|TIMESTAMP_DATA)\(\s*"([^"]+)"')
_MARKER_PADDING = (
    "// Line padding: keeps the next profiler marker's 16-bit id distinct."
)
# Compiled into every TRISC with the fused kernel, so its markers share the id space.
_SHARED_MARKER_SOURCES = ("helpers/src/trisc.cpp",)


def _markers(text: str):
    for line, code in enumerate(text.split("\n"), start=1):
        for marker in _MARKER.findall(code):
            yield line, marker


def _marker_id(file: str, line: int, marker: str) -> int:
    return Profiler._hash_meta(f"LLK_PROFILER:{file}:{line}:{marker}")


@lru_cache(maxsize=1)
def _shared_marker_ids() -> Dict[int, tuple]:
    tests_dir = Path(os.environ.get("LLK_HOME")) / "tests"
    ids = {}
    for source in _SHARED_MARKER_SOURCES:
        file = f"tests/{source}"
        for line, marker in _markers((tests_dir / source).read_text()):
            ids[_marker_id(file, line, marker)] = (file, marker)
    return ids


def separate_marker_ids(
    common: str, kernels: Dict[str, str], file: str, shared_ids: Dict[int, tuple]
) -> Dict[str, str]:
    """kernels, with padding lines before any marker whose id another marker of a different name or file holds.

    The source is common + the kernels in order, compiled as file; same-name markers of one file may share an id.
    """
    kernels = dict(kernels)
    for _ in range(64):
        owners = dict(shared_ids)
        offset = common.count("\n")
        collision = None
        for name, kernel in kernels.items():
            for line, marker in _markers(kernel):
                owner = owners.setdefault(
                    _marker_id(file, offset + line, marker), (file, marker)
                )
                if owner != (file, marker):
                    collision = name, line
                    break
            if collision:
                break
            offset += kernel.count("\n")
        if collision is None:
            return kernels
        name, line = collision
        lines = kernels[name].split("\n")
        code = lines[line - 1]
        lines.insert(line - 1, code[: len(code) - len(code.lstrip())] + _MARKER_PADDING)
        kernels[name] = "\n".join(lines)
    raise RuntimeError(f"{file}: could not separate the profiler marker ids")


@lru_cache(maxsize=4)
def _clang_format_version(binary: str) -> str:
    return subprocess.check_output([binary, "--version"], text=True).strip()


def format_state() -> str:
    # Generated sources must not depend on the host's tools, so they stay unformatted unless LLK_FUSER_FORMAT=1
    # asks for clang-format (for a human reading the source). The formatted state carries the clang-format version.
    if os.environ.get("LLK_FUSER_FORMAT") != "1":
        return "off"
    binary = shutil.which("clang-format")
    if not binary:
        raise RuntimeError("LLK_FUSER_FORMAT=1 needs clang-format on PATH")
    return f"on:{_clang_format_version(binary)}"


def format_cpp(source: str, source_dir: Path, cache_dir: Path) -> str:
    state = format_state()
    if state == "off":
        return source
    return _format_cpp(source, source_dir, cache_dir, state)


@lru_cache(maxsize=512)
def _format_cpp(source: str, source_dir: Path, cache_dir: Path, state: str) -> str:

    key = sha256(f"{state}\0{source_dir}\0{source}".encode()).hexdigest()
    cached = cache_dir / f"{key}.cpp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(cached.with_suffix(".lock")):
        if not cached.exists():
            formatted = subprocess.check_output(
                ["clang-format", "--assume-filename=kernel.cpp"],
                cwd=source_dir,
                input=source,
                text=True,
            )
            temporary = cached.with_suffix(".tmp")
            temporary.write_text(formatted)
            temporary.replace(cached)
        return cached.read_text()


def render_kernel(thread: str, headers, body: str) -> str:
    includes = "\n".join(f'#include "{header}"' for header in sorted(headers))
    return (
        f"\n"
        f"#ifdef LLK_TRISC_{thread}\n"
        f"\n"
        f"{includes}\n"
        f"\n"
        f"void run_kernel([[maybe_unused]] const volatile struct RuntimeParams& params)\n"
        f"{{\n"
        f"{body}"
        f"}}\n"
        f"\n"
        f"#endif\n"
    )


def _unpack_kernel(config: FuserConfig) -> str:
    headers = {
        header
        for op in config.pipeline
        for node in op.math_nodes
        if getattr(node, "unpacker", None) is not None
        for header in node.unpacker.get_headers()
    }
    calls = ""
    previous = None
    for op, blocks in zip(config.pipeline, config.pipeline_plans):
        calls += op.unpack(config.global_config, blocks, previous)
        previous = op.first_unpack or previous
    return render_kernel("UNPACK", headers, calls)


def _math_kernel(config: FuserConfig) -> str:
    sfpu_on_trisc3 = config.global_config.sfpu_on_trisc3
    headers = {
        header
        for op in config.pipeline
        for unit in op.get_math_units()
        if not (sfpu_on_trisc3 and isinstance(unit, Sfpu))
        for header in unit.get_headers()
    }
    if sfpu_on_trisc3:
        headers.add("llk_math_common.h")
    if config.global_config.skip_math_init:
        headers.discard("sfpu_operations_quasar.h")
    calls = ""
    previous = None
    for op, blocks in zip(config.pipeline, config.pipeline_plans):
        calls += op.do_math(config.global_config, blocks, previous)
        previous = op.first_math.alu_formats(config.global_config, previous)
    return render_kernel("MATH", headers, calls)


def _pack_kernel(config: FuserConfig) -> str:
    headers = {
        header
        for op in config.pipeline
        for node in op.pack_nodes
        if not (config.global_config.sfpu_on_trisc3 and isinstance(node, SfpuNode))
        for header in node.get_headers()
    }
    if config.global_config.skip_math_init:
        headers.discard("sfpu_operations_quasar.h")
    calls = ""
    previous = None
    for op, blocks in zip(config.pipeline, config.pipeline_plans):
        calls += op.pack(config.global_config, blocks, previous)
        previous = op._get_pack_nodes()[0]
    return render_kernel("PACK", headers, calls)


def _sfpu_kernel(config: FuserConfig) -> str:
    if config.global_config.architecture != ChipArchitecture.QUASAR:
        return ""
    headers = {"llk_sfpu_common.h"}
    for op in config.pipeline:
        for _, node in op._get_sfpu_nodes():
            headers.update(node.get_headers())
    if config.global_config.skip_sfpu:
        headers.discard("sfpu_operations_quasar.h")
    calls = sfpu_common.hw_configure_sfpu(config.global_config)
    calls += "".join(
        op.sfpu(config.global_config, blocks)
        for op, blocks in zip(config.pipeline, config.pipeline_plans)
    )
    return render_kernel("ISOLATE_SFPU", headers, calls)


def generate_kernels(config: FuserConfig) -> Dict[str, str]:
    return {
        "unpack": _unpack_kernel(config),
        "math": _math_kernel(config),
        "pack": _pack_kernel(config),
        "sfpu": _sfpu_kernel(config),
    }


class FusedKernelGenerator:
    def __init__(self, config: FuserConfig):
        self.config = config

    def write_kernel(self, test_name: str):
        if not self.config.global_config.regenerate_cpp:
            return

        source, kernel_sources = self.render(test_name)
        cpp_path = Path(os.environ.get("LLK_HOME")) / "tests" / f"{test_name}"
        cpp_path.parent.mkdir(parents=True, exist_ok=True)
        cpp_path.write_text(source)
        return kernel_sources

    def render(self, test_name: str):
        """The fused source written at tests/<test_name>, and each thread's standalone source (common + kernel)."""
        kernels = generate_kernels(self.config)

        profiler_include = ""
        if self.config.global_config.profiler_enabled:
            profiler_include += '#include "profiler.h"\n'
            profiler_include += '#include "perf.h"\n'

        if self.config.global_config.architecture == ChipArchitecture.QUASAR:
            operands = ""
        else:
            operands = self.config.operand_registry.generate_cpp(
                self.config.global_config.dest_acc.value
            )

        quasar_include = (
            '#include "ckernel_buf_desc.h"\n#include "llk_sync.h"\n#include "llk_dest_borrow.h"\n#include "quasar_test_common.h"\n'
            if self.config.global_config.architecture == ChipArchitecture.QUASAR
            else '#include "operand.h"\n'
        )

        # Pack-to-unpack L1 token between stages. PACK_DONE, the usual name for it, and UNPACK_OPERAND_SYNC belong to
        # the profiler barrier (barrier.h), so the fused kernels borrow UNPACK_MATH_DONE, which none of their ops use.
        stage_semaphore = (
            ""
            if self.config.global_config.architecture == ChipArchitecture.QUASAR
            else "constexpr std::uint32_t FUSER_PACK_DONE = ckernel::semaphore::UNPACK_MATH_DONE;\n"
        )

        common = (
            f"#define FUSED_TEST\n"
            f'#include "ckernel.h"\n'
            f'#include "llk_defs.h"\n'
            f'#include "ckernel_defs.h"\n'
            f'#include "ckernel_sfpu.h"\n'
            f'#include "tensix_types.h"\n'
            f"{quasar_include}"
            f"{profiler_include}"
            f"\n"
            f"std::uint32_t unp_cfg_context          = 0;\n"
            f"std::uint32_t pack_sync_tile_dst_ptr   = 0;\n"
            f"std::uint32_t math_sync_tile_dst_index = 0;\n"
            f"\n"
            f"{stage_semaphore}"
            f"#define UNUSED __attribute__((unused))\n"
            f"struct RuntimeParams {{}};\n"
            f"\n"
            f"{operands}"
            f"\n"
        )
        source_dir = (Path(os.environ.get("LLK_HOME")) / "tests" / test_name).parent
        format_cache = self.config.ARTEFACTS_DIR / "fused-format"
        common = format_cpp(common, source_dir, format_cache)
        kernels = {
            name: format_cpp(kernel, source_dir, format_cache)
            for name, kernel in kernels.items()
        }
        if self.config.global_config.profiler_enabled:
            kernels = separate_marker_ids(
                common, kernels, f"tests/{test_name}", _shared_marker_ids()
            )
        return common + "".join(kernels.values()), {
            name: common + kernel for name, kernel in kernels.items()
        }
