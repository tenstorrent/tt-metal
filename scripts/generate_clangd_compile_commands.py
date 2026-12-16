#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Generate a unified clangd compile_commands.json combining CMake's host C++
database with deterministic RISC-V/SFPI entries for device kernels, tt-llk
headers, and hw/ckernels headers.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

DATAFLOW_INC_RE = re.compile(r'^\s*#\s*include\s+["<](?:api/dataflow/)?dataflow_api\.h[">]', re.MULTILINE)
COMPUTE_INC_RE = re.compile(r'^\s*#\s*include\s+["<](?:api/compute/|compute_kernel_api)', re.MULTILINE)
DATAFLOW_PATH_RE = re.compile(r"/(dataflow|dm|dispatch/kernels|fabric/impl/kernels)/")
DATAFLOW_NAME_RE = re.compile(r"(reader|writer|datamovement)[^/]*\.(cpp|cc)$")

LEGACY_TEST_KERNELS = (
    "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_binary.cpp",
    "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp",
    "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
    "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary_diff_lengths.cpp",
    "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary.cpp",
    "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp",
    "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_1.cpp",
)

ARCH_CONFIGS = {
    "wormhole": {
        "mcpu": "tt-wh",
        "dir": "wormhole_b0",
        "defines": [
            "ARCH_WORMHOLE",
            "NUM_DRAM_BANKS=12",
            "LOG_BASE_2_OF_NUM_DRAM_BANKS=4",
            "NUM_L1_BANKS=64",
            "LOG_BASE_2_OF_NUM_L1_BANKS=6",
        ],
        "llk_defines": ["ARCH_WORMHOLE", "LLK_BOOT_MODE_BRISC"],
        "hw_base": "tt_metal/hw/inc/internal/tt-1xx",
        "hw_includes": [
            "tt_metal/hw/inc/internal/tt-1xx/wormhole",
            "tt_metal/hw/inc/internal/tt-1xx/wormhole/noc",
            "tt_metal/hw/inc/internal/tt-1xx/wormhole/wormhole_b0_defines",
        ],
        "llk_includes": [
            "tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc",
            "tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/sfpu",
            "tt_metal/tt-llk/tt_llk_wormhole_b0/llk_lib",
        ],
        "sfpu_types_hdr": "tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu_types.h",
    },
    "blackhole": {
        "mcpu": "tt-bh",
        "dir": "blackhole",
        "defines": [
            "ARCH_BLACKHOLE",
            "NUM_DRAM_BANKS=8",
            "LOG_BASE_2_OF_NUM_DRAM_BANKS=3",
            "NUM_L1_BANKS=140",
            "LOG_BASE_2_OF_NUM_L1_BANKS=7",
        ],
        "llk_defines": ["ARCH_BLACKHOLE", "LLK_BOOT_MODE_BRISC"],
        "hw_base": "tt_metal/hw/inc/internal/tt-1xx",
        "hw_includes": [
            "tt_metal/hw/inc/internal/tt-1xx/blackhole",
            "tt_metal/hw/inc/internal/tt-1xx/blackhole/noc",
        ],
        "llk_includes": [
            "tt_metal/tt-llk/tt_llk_blackhole/common/inc",
            "tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu",
            "tt_metal/tt-llk/tt_llk_blackhole/llk_lib",
            "tt_metal/tt-llk/tt_llk_blackhole/llk_lib/hal",
        ],
        "sfpu_types_hdr": "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu_types.h",
    },
    "quasar": {
        "mcpu": "tt-qsr32",
        "dir": "quasar",
        "defines": ["ARCH_QUASAR"],
        "llk_defines": ["ARCH_QUASAR", "LLK_BOOT_MODE_TRISC", "LLK_TRISC_ISOLATE_SFPU"],
        "hw_base": "tt_metal/hw/inc/internal/tt-2xx",
        "hw_includes": [
            "tt_metal/hw/inc/internal/tt-2xx/quasar",
            "tt_metal/hw/inc/internal/tt-2xx/quasar/noc",
            "tt_metal/hw/inc/internal/tt-2xx/tt-2.0.3/meta",
        ],
        "llk_includes": [
            "tt_metal/tt-llk/tt_llk_quasar/common/inc",
            "tt_metal/tt-llk/tt_llk_quasar/llk_lib",
        ],
        "sfpu_types_hdr": None,
    },
}

KERNEL_COMMON_DEFINES = [
    "PCIE_NOC_X=0",
    "PCIE_NOC_Y=3",
    "TENSIX_FIRMWARE",
    "LOCAL_MEM_EN=0",
    "ROUTING_FW_ENABLED",
    "KERNEL_BUILD",
    "NOC_INDEX=0",
    "NOC_MODE=0",
    "PROCESSOR_INDEX=0",
    "PROGRAMMABLE_CORE_TYPE=0",
    "DISPATCH_MESSAGE_ADDR=0",
    "DATA_FORMATS_DEFINED=1",
    "KERNEL_COMPILE_TIME_ARGS=1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1",
]

LLK_COMMON_DEFINES = [
    "ENV_LLK_INFRA",
    "TENSIX_FIRMWARE",
    "COMPILE_FOR_TRISC=1",
    "LLK_TRISC_UNPACK",
    "LLK_TRISC_MATH",
    "LLK_TRISC_PACK",
    "ENABLE_LLK_ASSERT",
    "RUNTIME_FORMATS",
]

CKERNELS_COMMON_DEFINES = [
    "TENSIX_FIRMWARE",
    "KERNEL_BUILD",
    "COMPILE_FOR_TRISC=1",
    "TRISC_MATH=1",
    "UCK_CHLKC_MATH=1",
    "NAMESPACE=chlkc_math",
    "LOCAL_MEM_EN=0",
    "DATA_FORMATS_DEFINED=1",
    "NOC_INDEX=0",
    "NOC_MODE=0",
    "PROCESSOR_INDEX=0",
    "PROGRAMMABLE_CORE_TYPE=0",
]


def require_dirs(context, paths):
    for p in paths:
        if not p.is_dir():
            raise SystemExit(f"ERROR: clangd index ({context}): directory does not exist: {p}")


def ckernels_includes(repo_root, arch_dir):
    base = repo_root / "tt_metal" / "hw" / "ckernels" / arch_dir / "metal"
    return [base / "common", base / "llk_api", base / "llk_api" / "llk_sfpu", base / "llk_io"]


def riscv_base_flags(compiler, cfg, sfpi_dir, sfpi_gcc_version, mcpu):
    info = cfg["mcpu_map"][mcpu]
    sfpi_compiler = sfpi_dir / "compiler"
    cxx_root = sfpi_compiler / "riscv-tt-elf" / "include" / "c++" / sfpi_gcc_version
    sysroot_dirs = [
        cxx_root,
        cxx_root / "riscv-tt-elf" / info["multilib"],
        cxx_root / "backward",
        sfpi_compiler / "lib" / "gcc" / "riscv-tt-elf" / sfpi_gcc_version / "include",
        sfpi_compiler / "riscv-tt-elf" / "include",
        sfpi_dir / "include",
    ]
    require_dirs(f"SFPI sysroot ({mcpu})", sysroot_dirs)

    flags = [
        compiler,
        f"--target={info['target']}",
        f"-march={info['march']}",
        f"-mabi={info['mabi']}",
        *cfg["clangd_extra_flags"],
        *cfg["common_noise_suppressions"],
        "-nostdinc++",
        "-nostdlibinc",
    ]
    if info["mabi"] == "ilp32":
        flags.extend(cfg["ilp32_type_overrides"])
    for d in sysroot_dirs:
        flags.extend(["-isystem", str(d)])
    return flags


def discover_kernels(repo_root):
    files = {repo_root / rel for rel in LEGACY_TEST_KERNELS}
    for rel_dir in (
        "tt_metal/impl/dispatch/kernels",
        "tt_metal/fabric/impl/kernels",
        "tests/tt_metal/tt_metal/test_kernels/sfpi",
    ):
        for ext in ("*.cpp", "*.cc"):
            files.update((repo_root / rel_dir).rglob(ext))

    for ext in ("*.cpp", "*.cc"):
        for p in (repo_root / "tt_metal/programming_examples").rglob(ext):
            if "/kernels/" in p.as_posix():
                files.add(p)
        for p in (repo_root / "ttnn/cpp/ttnn/operations").rglob(ext):
            s = p.as_posix()
            if "/kernels/" in s or "/kernels_ng/" in s or "/kernels_dfb/" in s:
                files.add(p)

    compute, dataflow = [], []
    for p in sorted(files):
        text = p.read_text(errors="ignore")
        if DATAFLOW_INC_RE.search(text):
            dataflow.append(p)
        elif COMPUTE_INC_RE.search(text):
            compute.append(p)
        else:
            s = p.as_posix()
            if DATAFLOW_PATH_RE.search(s) or ("/compute/" not in s and DATAFLOW_NAME_RE.search(s)):
                dataflow.append(p)
            else:
                compute.append(p)
    return compute, dataflow


def make_entries(repo_root, files, base_flags, includes, defines, extra_flags=(), per_file_flags=None):
    require_dirs("include dirs", includes)
    common = list(base_flags)
    common.extend(f"-D{d}" for d in defines)
    for inc in includes:
        common.extend(["-I", str(inc)])
    common.extend(extra_flags)
    directory = str(repo_root)

    out = []
    for p in files:
        args = list(common)
        if per_file_flags:
            args.extend(per_file_flags(p))
        args.extend(["-c", str(p)])
        out.append({"directory": directory, "file": str(p), "arguments": args})
    return out


def main():
    parser = argparse.ArgumentParser(description="Generate unified clangd compile_commands.json")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--host-cdb", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--compiler", required=True)
    parser.add_argument("--sfpi-dir", required=True)
    parser.add_argument("--sfpi-gcc-version", required=True)
    parser.add_argument("--arch", default="wormhole_b0")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    host_cdb_path = Path(args.host_cdb)
    output_path = Path(args.output)
    sfpi_dir = Path(args.sfpi_dir).resolve()

    if not host_cdb_path.is_file():
        raise SystemExit(f"ERROR: host compile_commands.json not found: {host_cdb_path}")

    cfg_path = repo_root / "tt_metal" / "jit_build" / "sfpi_clang_config.json"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)

    with open(host_cdb_path, encoding="utf-8") as f:
        entries = json.load(f)

    preludes_dir = repo_root / "tt_metal" / "jit_build" / "fake_kernels_target"
    llk_root = repo_root / "tt_metal" / "tt-llk"

    # 1. Device kernels (compute + dataflow)
    kernel_arch = "blackhole" if "blackhole" in args.arch.lower() else "wormhole"
    kcfg = ARCH_CONFIGS[kernel_arch]
    k_base = riscv_base_flags(args.compiler, cfg, sfpi_dir, args.sfpi_gcc_version, kcfg["mcpu"])
    k_includes = [
        repo_root,
        repo_root / "ttnn",
        repo_root / "ttnn/cpp",
        repo_root / "tt_metal/hw/inc",
        repo_root / kcfg["hw_base"],
        repo_root / "tt_metal/hostdevcommon/api",
        repo_root / "tt_metal/api",
        repo_root / "tt_metal/api/tt-metalium",
        repo_root / "tt_metal/hw/firmware/src",
        *(repo_root / d for d in kcfg["hw_includes"]),
        *ckernels_includes(repo_root, kcfg["dir"]),
        llk_root / "common",
        llk_root / "tools/include",
        *(repo_root / d for d in kcfg["llk_includes"]),
    ]
    k_prelude = ["-include", str(preludes_dir / "fake_jit_prelude.h")]
    compute_files, dataflow_files = discover_kernels(repo_root)

    entries.extend(
        make_entries(
            repo_root,
            compute_files,
            k_base,
            k_includes,
            [
                *KERNEL_COMMON_DEFINES,
                *kcfg["defines"],
                "COMPILE_FOR_TRISC=1",
                "TRISC_MATH=1",
                "UCK_CHLKC_MATH=1",
                "NAMESPACE=chlkc_math",
            ],
            extra_flags=k_prelude,
        )
    )
    entries.extend(
        make_entries(
            repo_root,
            dataflow_files,
            k_base,
            k_includes,
            [*KERNEL_COMMON_DEFINES, *kcfg["defines"], "COMPILE_FOR_BRISC=1", "ENABLE_FP32_DEST_ACC=0"],
            extra_flags=k_prelude,
        )
    )

    # 2. tt-llk headers (per architecture; common/*.h indexed under wormhole)
    llk_common_files = sorted((llk_root / "common").rglob("*.h"))
    for arch, acfg in ARCH_CONFIGS.items():
        llk_files = sorted((llk_root / f"tt_llk_{acfg['dir']}").rglob("*.h"))
        if arch == "wormhole":
            llk_files.extend(llk_common_files)
        if not llk_files:
            raise SystemExit(f"ERROR: no tt-llk headers found for arch '{arch}'")
        a_base = riscv_base_flags(args.compiler, cfg, sfpi_dir, args.sfpi_gcc_version, acfg["mcpu"])
        llk_inc = [
            llk_root / "common",
            repo_root / "tt_metal/hw/inc",
            *(repo_root / d for d in acfg["llk_includes"]),
            *(repo_root / d for d in acfg["hw_includes"]),
            repo_root / "tt_metal/hw/ckernels" / acfg["dir"] / "metal/llk_api",
            repo_root / "tt_metal/hw/ckernels" / acfg["dir"] / "metal/llk_api/llk_sfpu",
        ]
        entries.extend(
            make_entries(
                repo_root,
                llk_files,
                a_base,
                llk_inc,
                [*LLK_COMMON_DEFINES, *acfg["llk_defines"]],
                extra_flags=["-xc++"],
            )
        )

        # 3. hw/ckernels headers (per architecture)
        ck_files = sorted((repo_root / "tt_metal/hw/ckernels" / acfg["dir"]).rglob("*.h"))
        if not ck_files:
            raise SystemExit(f"ERROR: no hw/ckernels headers found for arch '{arch}'")
        sfpu_hdr = repo_root / acfg["sfpu_types_hdr"] if acfg["sfpu_types_hdr"] else None
        if sfpu_hdr and not sfpu_hdr.is_file():
            raise SystemExit(f"ERROR: SFPU types header does not exist: {sfpu_hdr}")
        ck_inc = [
            repo_root / "tt_metal/api",
            repo_root / "tt_metal/api/tt-metalium",
            repo_root / "tt_metal/hostdevcommon/api",
            repo_root / "tt_metal/hw/inc",
            llk_root / "common",
            llk_root / "tools/include",
            repo_root / acfg["hw_base"],
            *(repo_root / d for d in acfg["hw_includes"]),
            *ckernels_includes(repo_root, acfg["dir"]),
            *(repo_root / d for d in acfg["llk_includes"]),
        ]
        per_file = (
            (lambda p, h=str(sfpu_hdr): ["-include", h] if "/llk_sfpu/" in p.as_posix() else []) if sfpu_hdr else None
        )
        entries.extend(
            make_entries(
                repo_root,
                ck_files,
                a_base,
                ck_inc,
                [*CKERNELS_COMMON_DEFINES, *acfg["defines"]],
                extra_flags=["-xc++", "-include", str(preludes_dir / "fake_ckernels_prelude.h")],
                per_file_flags=per_file,
            )
        )

    tmp_path = output_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)
    os.replace(tmp_path, output_path)
    print(
        f"[clangd_setup] Wrote {len(entries)} compile commands "
        f"({len(compute_files)} compute, {len(dataflow_files)} dataflow kernels) -> {output_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
