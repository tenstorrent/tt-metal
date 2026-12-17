# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import contextlib
import glob
import json
import os
import re
import secrets
import shlex
import shutil
import stat
import struct
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Any, ClassVar, List
from uuid import uuid4

import numpy as np
import pytest
from filelock import FileLock
from ttexalens.tt_exalens_lib import (
    TTException,
    load_elf,
    parse_elf,
    read_from_device,
    read_word_from_device,
    write_to_device,
    write_words_to_device,
)

from . import device as device_module
from . import golden_generators as golden_generators_module
from . import toolchain
from .chip_architecture import (
    ChipArchitecture,
    get_chip_architecture,
    quasar_variant,
)
from .data_format_inference import data_formats, effective_dest_acc
from .device import (
    CHIP_DEFAULT_BOOT_MODES,
    KERNEL_COMPLETE,
    TRISC_CORES,
    BootMode,
    LLKAssertException,
    RiscCore,
    commit_tensix_soft_reset,
    exalens_device_setup,
    get_soft_reset_mask,
    handle_if_assert_hit,
    reset_mailboxes,
    set_tensix_soft_reset,
    soft_reset_bits,
)
from .device_layout import device_constant
from .device_print import aux_size_for
from .format_config import (
    BLACKHOLE_DATA_FORMAT_ENUM_VALUES,
    FORMATS_CONFIG_STRUCT_COMPILETIME,
    FORMATS_CONFIG_STRUCT_RUNTIME,
    QUASAR_DATA_FORMAT_ENUM_VALUES,
    WORMHOLE_DATA_FORMAT_ENUM_VALUES,
    DataFormat,
    InputOutputFormat,
)
from .golden_generators import (
    GeneratorProxy,
    ProxyMode,
    dummy_golden_generator,
    get_golden_proxied,
)
from .harness_files import (
    BUNDLED_HELPERS_INCLUDE,
    BUNDLED_TOOLS_INCLUDE,
    build_helpers_tree,
    bundled_include_ids,
    harness_files_root,
    harness_is_installed,
    helpers_tree_digest,
)
from .llk_params import (
    DestAccumulation,
    L1Accumulation,
    Mailboxes,
    MailboxesCoverage,
    MailboxesCoverageQuasar,
    MailboxesQuasar,
)
from .logger import logger
from .stimuli_config import StimuliConfig
from .target_config import TestTargetConfig
from .test_variant_parameters import (
    IN_TILE_DIMS,
    MATMUL_PRODUCTION,
    NUM_FACES,
    PACK_API_GEOMETRY,
    RuntimeParameter,
    TemplateParameter,
)
from .tile_constants import MAX_FACE_R_DIM
from .utils import create_directories, run_shell_command

TEMP_DIR = Path(tempfile.gettempdir())

# Mode of the per-user build root: readable by its owner only.
PRIVATE_DIR_MODE = 0o700


class ProfilerBuild(Enum):
    Yes = "true"
    No = "false"


class CoverageBuild(Enum):
    Yes = "true"
    No = "false"


class BuildMode(Enum):
    DEFAULT = 0  # compile + execute
    PRODUCE = 1  # compile only
    CONSUME = 2  # execute only


class StimuliMode(Enum):
    INLINE = 0  # compute during test (default)
    GENERATE_ONLY = 1  # compute + save to disk, skip execution
    LOAD_CACHED = 2  # load from disk, skip computation


def skip_if_direct_golden_unsupported(subject: str = "this golden") -> None:
    """Skip the cached-stimuli modes, which a directly built golden cannot serve.

    ``--stimuli-only`` and ``--use-stimuli`` reach ``GeneratorProxy`` through the
    ``get_golden_generator`` hook, which a directly built golden never passes
    through, so there is nothing to record or replay. Wrapping one would lift
    this, at the cost of a ``helpers.golden_generators`` import in the
    heavyweight path.
    """
    if TestConfig.STIMULI_MODE != StimuliMode.INLINE:
        pytest.skip(
            f"{subject} is constructed directly rather than through "
            f"get_golden_generator, so it bypasses GeneratorProxy, which "
            f"--stimuli-only and --use-stimuli both depend on"
        )


def should_compute_direct_golden() -> bool:
    """Whether a golden the test constructs itself will be read on this run.

    ``False`` under ``--compile-producer``, where the compile skip lands before
    anything reads a golden.
    """
    return TestConfig.BUILD_MODE != BuildMode.PRODUCE


@dataclass
class TestOutcome:
    result: Any = None
    # Lines emitted by DEVICE_PRINT() during this run.
    # Empty if it's disabled.
    device_print_lines: list = field(default_factory=list)


LLK_CODE_SHIFT = int(os.environ.get("LLK_CODE_SHIFT", "0"))
# The link flag that applies it; the object cache key leaves it out, so every position reuses the objects.
CODE_SHIFT_FLAG = "-Wl,--defsym=__llk_code_shift="


class TestConfig:

    CODE_SHIFT: ClassVar[int] = LLK_CODE_SHIFT

    # === STATIC VARIABLES ===

    # The test sources whose packer input follows the output format family as production's data_format.cpp does when a template carries PACK_SRC_FROM_OUTPUT:
    # the matmul test (its pack thread runs production's pack_block through pack_api_shim.h) and the untilize tests (production_pack_src)
    PACK_SRC_FROM_OUTPUT_TESTS: ClassVar[tuple] = (
        "matmul_test.cpp",
        "pack_untilize_test.cpp",
        "fast_untilize_test.cpp",
    )

    # Architecture Selection
    ARCH_NON_COMPUTE: ClassVar[str]
    ARCH_COMPUTE: ClassVar[str]
    ARCH_DEFINE: ClassVar[str]
    ARCH_LLK_ROOT: ClassVar[str]
    ARCH: ClassVar[str]
    QUASAR_VECTOR_MCPU: ClassVar[str] = "-mcpu=tt-qsr32-vector-tensix"
    CHIP_ARCH: ClassVar[ChipArchitecture]
    DATA_FORMAT_ENUM: ClassVar[dict]

    # Artefact directories. Prefer GHA RUNNER_TEMP (disk) over the system temp
    # directory (often tmpfs) so compile artefacts do not accumulate in RAM and
    # OOM the runner (exit 137). Outside CI the temp directory is shared by every
    # user, so the default root is per user.
    DEFAULT_ARTEFACTS_PATH: ClassVar[Path] = TEMP_DIR / f"tt-llk-build-{os.getuid()}"
    ARTEFACTS_DIR: ClassVar[Path]
    SHARED_DIR: ClassVar[str]
    SHARED_OBJ_DIR: ClassVar[str]
    SHARED_ELF_DIR: ClassVar[str]
    COVERAGE_INFO_DIR: ClassVar[str]
    SYNC_DIR: ClassVar[Path]
    PERF_DATA_DIR: ClassVar[Path]
    DEFAULT_STIMULI_CACHE_FOLDER: ClassVar[Path]

    # Sources directories
    LLK_ROOT: ClassVar[Path]
    TESTS_WORKING_DIR: ClassVar[Path]
    # Root of the SFPI toolchain (compiler/, include/); see helpers/toolchain.py for where it is looked for.
    SFPI_ROOT: ClassVar[Path]
    TOOL_PATH: ClassVar[Path]

    HELPERS: ClassVar[Path]
    RISCV_SOURCES: ClassVar[Path]
    LINKER_SCRIPTS: ClassVar[Path]

    # Toolchain paths
    GXX: ClassVar[str]
    OBJDUMP: ClassVar[str]
    OBJCOPY: ClassVar[str]
    ELF_SIZE: ClassVar[str]
    GCOV: ClassVar[str]
    GCOV_TOOL: ClassVar[str]

    # Compilation options
    OPTIONS_ALL: ClassVar[str] = None
    OPTIONS_LINK: ClassVar[str] = None
    INITIAL_OPTIONS_COMPILE: ClassVar[str] = None
    INCLUDES: ClassVar[List[str]] = []
    # Out-of-tree -I header dirs from add_include_dirs(). Prepend shadows
    # in-tree copies; append sits after them.
    EXTRA_INCLUDE_PREPEND: ClassVar[List[str]] = []
    EXTRA_INCLUDE_APPEND: ClassVar[List[str]] = []
    # Extra -I dirs for #include <foo.cpp> (tests/helpers/src style).
    EXTRA_SRC_INCLUDE_PREPEND: ClassVar[List[str]] = []
    EXTRA_SRC_INCLUDE_APPEND: ClassVar[List[str]] = []
    # ``<tree>/ld`` of the trees from add_helpers_tree(), first wins; see linker_script().
    EXTRA_LINKER_SCRIPT_DIRS: ClassVar[List[Path]] = []
    # Truncated sha256 in _safe_artefact_key — on-disk name only, not a variant id.
    ARTEFACT_KEY_HASH_CHARS: ClassVar[int] = 12
    WITH_COVERAGE: ClassVar[bool] = False

    OPTIONS_COMPILE: ClassVar[str] = None
    MEMORY_LAYOUT_LD_SCRIPT: ClassVar[str] = None
    NON_COVERAGE_OPTIONS_COMPILE: ClassVar[str] = None

    SHARED_ARTEFACTS_AVAILABLE: ClassVar[bool] = False
    PROFILER_SHARED_ARTEFACTS_AVAILABLE: ClassVar[bool] = False
    KERNEL_COMPONENTS: ClassVar[list[str]] = ["unpack", "math", "pack"]

    # === Runtime static variables, for keeping context of multiple test runs
    CURRENT_LOADED_CONFIG: ClassVar[str] = "uninitialised"
    BUILD_MODE: ClassVar[BuildMode] = BuildMode.DEFAULT
    STIMULI_MODE: ClassVar[StimuliMode] = StimuliMode.INLINE
    SKIP_JUST_FOR_COMPILE_MARKER: ClassVar[str] = "SKIPPED_JUST_FOR_COMPILE"
    SKIP_JUST_FOR_STIMULI_MARKER: ClassVar[str] = "SKIPPED_JUST_FOR_STIMULI"
    SKIP_JUST_FOR_HASH_MARKER: ClassVar[str] = "SKIPPED_JUST_FOR_HASH"
    # --check-variant-collapse: hash every variant, build nothing, and keep the ids the
    # current test produced so the plugin can compare them across its compile group.
    HASH_ONLY: ClassVar[bool] = False
    # The SFPI header flag as every variant id spells it (sfpi_include_flag()).
    SFPI_INCLUDE_ID: ClassVar[str] = "-Isfpi/include"
    HASHED_VARIANT_IDS: ClassVar[list[str]] = []
    # The current test's runtime() axes, set per test by the plugin; empty when it has none.
    CURRENT_RUNTIME_AXES: ClassVar[tuple[str, ...]] = ()
    _BUILD_DIRS_CREATED: ClassVar[bool] = False
    SPEED_OF_LIGHT: ClassVar[bool] = (
        False  # Should everything be converted to compile-time arguments?
    )

    TEST_TARGET: ClassVar[TestTargetConfig] = TestTargetConfig()

    WORKER_ID: ClassVar[str] = "master"
    TENSIX_LOCATION: ClassVar[str] = "0,0"
    # xdist worker index waiting for Exalens. setup_mode cannot ask the card yet:
    # silicon init_ttexalens and the RTL remote connect both happen after it.
    _PENDING_WORKER_INDEX: ClassVar[int | None] = None
    STIMULI_ADDRESS_MAP: ClassVar[dict[str, int]] = {}
    SIMULATOR_TIMEOUT: ClassVar[int] = 600

    # When the infrastructure itself needs to be tested, some functionality like compiling the artefacts and writing them
    # to tmpfs can be skipped (eg. object, elf and coverage data files etc.). This flag is used to skip such code to enable fast execution of infra tests.
    INFRA_TESTING: ClassVar[bool] = False

    # Determinism check: number of times each variant is executed on device.
    # When > 1, run() re-runs the kernel and asserts every run produces a
    # bit-identical result buffer (see --bit-exact-runs).
    BIT_EXACT_RUNS: ClassVar[int] = 1

    # CLI perf counter flags
    ENABLE_PERF_COUNTERS: ClassVar[bool] = False
    # The readout token of the last counting launch (counters.h launch_word), 1..0xFFFF. It starts at a random value in each
    # process, so a readout an earlier session left in L1 does not carry the token a rerun expects.
    _LAUNCH_TOKEN: ClassVar[int] = secrets.randbelow(0xFFFF)
    # One run observes one group of 8 L1 interfaces; sweep this to cover all of them.
    PERF_L1_MUX_GROUP: ClassVar[int] = int(os.environ.get("LLK_PERF_L1_MUX_GROUP", "0"))
    # Quasar has no L1 counter bank; one l1_client event (subport*8 + event, -1 = none) rides in its slot.
    PERF_L1_CLIENT_SEL: ClassVar[int] = int(
        os.environ.get("LLK_PERF_L1_CLIENT_SEL", "-1")
    )
    DUMP_PERF_COUNTERS: ClassVar[bool] = False
    # Optional counter families (None = not compiled in): the TRISC mhpmevent selects, and the NoC group mask and router
    # option mask BRISC reads around a launch.
    PERF_RISCV_EVENTS: ClassVar[tuple[int, int] | None] = None
    PERF_NOC_GROUPS: ClassVar[int | None] = None
    PERF_ROUTER_OPTION: ClassVar[int | None] = None

    # === Addresses ===
    RUNTIME_ADDRESS_NON_COVERAGE: ClassVar[int] = 0x20000
    RUNTIME_ADDRESS_COVERAGE: ClassVar[int] = 0x6E000
    TRISC_START_ADDRS: ClassVar[list[int]] = [0x16DFF0, 0x16DFF4, 0x16DFF8]
    THREAD_PERFORMANCE_DATA_BUFFER_LENGTH = 0x400
    THREAD_PERFORMANCE_DATA_BUFFER = [
        0x16B000,  # Unpack
        0x16C000,  # Math
        0x16D000,  # Pack
    ]

    # Performance counter L1 layout, every value read from perf.h and counters.h (device_layout.py).
    PERF_COUNTERS_BASE_ADDR: ClassVar[int] = device_constant("PERF_COUNTERS_BASE_ADDR")
    PERF_COUNTERS_MAX_ZONES: ClassVar[int] = device_constant("PERF_COUNTERS_MAX_ZONES")
    _PERF_COUNTERS_CONFIG_WORDS: ClassVar[int] = device_constant(
        "PERF_COUNTERS_CONFIG_WORDS"
    )
    _PERF_COUNTERS_BANK_CYCLES_WORDS: ClassVar[int] = device_constant(
        "PERF_COUNTERS_BANK_CYCLES_WORDS"
    )
    _PERF_COUNTERS_RISCV_THREAD_WORDS: ClassVar[int] = device_constant(
        "PERF_COUNTERS_RISCV_THREAD_WORDS"
    )
    _PERF_COUNTERS_TILE_VALUE_WORDS: ClassVar[int] = device_constant(
        "PERF_COUNTERS_TILE_VALUE_WORDS"
    )

    # Shared config region, then the per-zone blocks: bank cycles, counter counts, sync, RISC-V monitor blocks.
    PERF_COUNTERS_CONFIG_ADDR: ClassVar[int] = PERF_COUNTERS_BASE_ADDR
    PERF_COUNTERS_ZONES_BASE: ClassVar[int] = device_constant(
        "PERF_COUNTERS_ZONES_BASE"
    )
    _PERF_COUNTERS_ZONE_DATA_BYTES: ClassVar[int] = device_constant(
        "PERF_COUNTERS_ZONE_DATA_BYTES"
    )
    _PERF_COUNTERS_RISCV_ZONE_OFFSET: ClassVar[int] = device_constant(
        "PERF_COUNTERS_RISCV_ZONE_OFFSET"
    )
    PERF_COUNTERS_ZONE_SIZE: ClassVar[int] = device_constant("PERF_COUNTERS_ZONE_SIZE")

    # Quasar's launch word follows the zone blocks, and the tile counters' launch block follows the launch word.
    _PERF_COUNTERS_QUASAR_COUNTED_ZONES: ClassVar[int] = device_constant(
        "PERF_COUNTERS_LAUNCH_WORD_ADDR"
    )
    PERF_COUNTERS_LAUNCH_BLOCK_ADDR: ClassVar[int] = device_constant(
        "PERF_COUNTERS_LAUNCH_BLOCK_ADDR"
    )
    # counters.h LAUNCH_TOKEN_SHIFT: the launch word's token sits above the zone bits (the sync word's above its flag).
    _LAUNCH_TOKEN_SHIFT: ClassVar[int] = 8
    # counters.h LAUNCH_WORD_*: the Wormhole/Blackhole launch word is STREAM_SCRATCH_1 of overlay stream 0.
    _LAUNCH_WORD_OVERLAY_BASE: ClassVar[int] = 0xFFB40000
    _LAUNCH_WORD_SCRATCH_INDEX_WORMHOLE: ClassVar[int] = 249
    _LAUNCH_WORD_SCRATCH_INDEX_BLACKHOLE: ClassVar[int] = 37
    _STREAM_REG_BYTES: ClassVar[int] = 4

    # Device print buffer. It sits above loaders, and under RUNTIME_ARGS_START.
    # Coverage builds extend TRISC sections past this address; device print
    # is disabled under coverage so the conflict doesn't matter.
    DEVICE_PRINT_BUFFER_BASE: ClassVar[int] = 0x15000
    # Matches RUNTIME_ARGS_START in the non-coverage linker scripts
    # (memory.{wormhole,blackhole,quasar}.ld). Passed to the build as
    # -DLLK_RUNTIME_ARGS_START so dprint.h can static_assert that the
    # device print buffer doesn't overlap RUNTIME_ARGS.
    DEVICE_PRINT_RUNTIME_ARGS_START: ClassVar[int] = 0x20000
    PROCESSOR_COUNT: ClassVar[int] = 0
    DEVICE_PRINT_BUFFER_SIZE: ClassVar[int] = 0x4000  # WH/BH/Quasar TRISC
    DEVICE_PRINT_BUFFER_SIZE2: ClassVar[int] = 0x2000  # Quasar DM
    DEVICE_PRINT_ENABLED: ClassVar[bool] = False

    # Single source of truth that maps component, risc_id and display name.
    # Passed to dprint.h through -DPROCESSOR_INDEX at build time, and
    # _risc_names_tensix and make_device_print_parser in device_print.py.
    # The kernel needs it to tell the host who it is when it prints, and
    # the host needs it to map it into a string and find the ELF on disk.
    # Quasar overrides this in setup_arch.
    RISC_INFO: ClassVar[dict[str, tuple[int, str]]] = {
        "unpack": (2, "UNPACK"),
        "math": (3, "MATH"),
        "pack": (4, "PACK"),
    }

    @staticmethod
    def device_print_buffers() -> list[tuple[int, int, int]]:
        """Per-buffer (base_address, size, processor_count) the host parser reads.

        Mirrors DevicePrintMemoryLayout (see dprint_buffer.h) and the dprint server's
        get_core_buffers(): WH/BH have a single buffer; Quasar has a TRISC/compute
        buffer (16 processors) immediately followed by a DM buffer (8 processors).
        processor_count drives the Aux header size, so it must match the device-side
        DevicePrintBuffer template arguments.
        """
        base = TestConfig.DEVICE_PRINT_BUFFER_BASE
        if TestConfig.ARCH == ChipArchitecture.QUASAR:
            return [
                (
                    base,
                    TestConfig.DEVICE_PRINT_BUFFER_SIZE,
                    16,
                ),  # TRISC, processor_offset 8
                (
                    base + TestConfig.DEVICE_PRINT_BUFFER_SIZE,
                    TestConfig.DEVICE_PRINT_BUFFER_SIZE2,
                    8,
                ),  # DM, processor_offset 0
            ]
        return [(base, TestConfig.DEVICE_PRINT_BUFFER_SIZE, TestConfig.PROCESSOR_COUNT)]

    @staticmethod
    def setup_arch():
        TestConfig.CHIP_ARCH = get_chip_architecture()
        match TestConfig.CHIP_ARCH:
            case ChipArchitecture.WORMHOLE:
                TestConfig.ARCH_NON_COMPUTE = "-mcpu=tt-wh"
                TestConfig.ARCH_COMPUTE = "-mcpu=tt-wh-tensix"
                TestConfig.ARCH_DEFINE = "-DARCH_WORMHOLE"
                TestConfig.ARCH_LLK_ROOT = "tt_llk_wormhole_b0"
                TestConfig.ARCH = ChipArchitecture.WORMHOLE
                TestConfig.DATA_FORMAT_ENUM = WORMHOLE_DATA_FORMAT_ENUM_VALUES
                TestConfig.PROCESSOR_COUNT = 5
            case ChipArchitecture.BLACKHOLE:
                TestConfig.ARCH_NON_COMPUTE = "-mcpu=tt-bh"
                TestConfig.ARCH_COMPUTE = "-mcpu=tt-bh-tensix"
                TestConfig.ARCH_DEFINE = "-DARCH_BLACKHOLE"
                TestConfig.ARCH_LLK_ROOT = "tt_llk_blackhole"
                TestConfig.ARCH = ChipArchitecture.BLACKHOLE
                TestConfig.DATA_FORMAT_ENUM = BLACKHOLE_DATA_FORMAT_ENUM_VALUES
                TestConfig.PROCESSOR_COUNT = 5
            case ChipArchitecture.QUASAR:
                TestConfig.ARCH_NON_COMPUTE = "-mcpu=tt-qsr32"
                TestConfig.ARCH_COMPUTE = "-mcpu=tt-qsr32-tensix"
                TestConfig.ARCH_DEFINE = "-DARCH_QUASAR"
                TestConfig.ARCH_LLK_ROOT = "tt_llk_quasar"
                TestConfig.ARCH = ChipArchitecture.QUASAR
                TestConfig.DATA_FORMAT_ENUM = QUASAR_DATA_FORMAT_ENUM_VALUES
                TestConfig.KERNEL_COMPONENTS = ["unpack", "math", "pack", "sfpu"]
                TestConfig.RISC_INFO = {
                    "unpack": (8, "UNPACK"),
                    "math": (9, "MATH"),
                    "pack": (10, "PACK"),
                    "sfpu": (11, "SFPU"),
                }
                TestConfig.PROCESSOR_COUNT = 24
                TestConfig.TRISC_START_ADDRS = [
                    0x16DFF0,
                    0x16DFF4,
                    0x16DFF8,
                    0x16DFFC,
                ]
                TestConfig.THREAD_PERFORMANCE_DATA_BUFFER = [
                    0x16B000,  # Unpack
                    0x16C000,  # Math
                    0x16D000,  # Pack
                    0x16E000,  # SFPU
                ]
            case _:
                raise ValueError(
                    "Must provide CHIP_ARCH environment variable (wormhole / blackhole / quasar)"
                )

    @staticmethod
    def _quasar_variant_suffix() -> str:
        variant = quasar_variant()
        return f"-{variant}" if variant else ""

    @staticmethod
    def _perf_counters_suffix() -> str:
        """Counters on compiles BRISC and the kernels differently (counters.h), so its artefacts never mix with counters off."""
        if not TestConfig.ENABLE_PERF_COUNTERS:
            return ""
        suffix = f"-counters-l1mux{TestConfig.PERF_L1_MUX_GROUP}-l1client{TestConfig.PERF_L1_CLIENT_SEL}"
        if TestConfig.PERF_RISCV_EVENTS is not None:
            suffix += "-riscv{:x}-{:x}".format(*TestConfig.PERF_RISCV_EVENTS)
        if TestConfig.PERF_NOC_GROUPS is not None:
            suffix += f"-noc{TestConfig.PERF_NOC_GROUPS:x}"
        if TestConfig.PERF_ROUTER_OPTION is not None:
            suffix += f"-router{TestConfig.PERF_ROUTER_OPTION:x}"
        return suffix

    @staticmethod
    def perf_riscv_flags() -> str:
        """The TRISC defines of the RISC-V monitor family (counters.h), empty when it is off."""
        if TestConfig.PERF_RISCV_EVENTS is None:
            return ""
        event3, event4 = TestConfig.PERF_RISCV_EVENTS
        return f" -DLLK_PERF_RISCV_PMC -DLLK_PERF_RISCV_EV3={event3:#x} -DLLK_PERF_RISCV_EV4={event4:#x}"

    @staticmethod
    def perf_tile_counter_flags() -> str:
        """The BRISC defines of the NoC interface and router captures (counters.h), empty when both are off."""
        flags = ""
        if TestConfig.PERF_NOC_GROUPS is not None:
            flags += f"-DLLK_PERF_NOC_GROUPS={TestConfig.PERF_NOC_GROUPS:#x} "
        if TestConfig.PERF_ROUTER_OPTION is not None:
            flags += f"-DLLK_PERF_ROUTER_OPTION={TestConfig.PERF_ROUTER_OPTION:#x} "
        return flags

    @staticmethod
    def runs_on_ttsim() -> bool:
        return TestConfig.TEST_TARGET.runs_on_ttsim()

    @staticmethod
    def counted_zones_address() -> int | None:
        """counters.h COUNTED_ZONES_REG, or None on ttsim (no overlay registers, so no counters)."""
        if TestConfig.runs_on_ttsim():
            return None
        match TestConfig.CHIP_ARCH:
            case ChipArchitecture.WORMHOLE:
                index = TestConfig._LAUNCH_WORD_SCRATCH_INDEX_WORMHOLE
            case ChipArchitecture.BLACKHOLE:
                index = TestConfig._LAUNCH_WORD_SCRATCH_INDEX_BLACKHOLE
            case _:
                return TestConfig._PERF_COUNTERS_QUASAR_COUNTED_ZONES
        return (
            TestConfig._LAUNCH_WORD_OVERLAY_BASE + index * TestConfig._STREAM_REG_BYTES
        )

    @staticmethod
    def resolve_artefacts_path() -> Path:
        """Resolve the build root, isolating hardware-free sessions from device builds."""
        runner_temp = os.environ.get("RUNNER_TEMP")
        if os.environ.get("LLK_HARDWARE_FREE") == "1":
            # Inherit one private tree across xdist workers, outside the normal build tree.
            run_id = os.environ.get("LLK_HARDWARE_FREE_RUN_ID")
            if not run_id:
                run_id = uuid4().hex
                os.environ["LLK_HARDWARE_FREE_RUN_ID"] = run_id
            base = (
                Path(runner_temp)
                if runner_temp
                else TestConfig.DEFAULT_ARTEFACTS_PATH.parent
            )
            root = base / f"tt-llk-hardware-free-{run_id}"
        elif runner_temp:
            root = Path(runner_temp) / "tt-llk-build"
        else:
            root = TestConfig.private_build_root(TestConfig.DEFAULT_ARTEFACTS_PATH)
        # A gathering build compiles every kernel and the shared firmware differently, and the
        # artefact cache is keyed by variant, not by compile options: keep it in its own tree.
        if TestConfig.gathering_build():
            root = root / "gathering"
        return root

    @staticmethod
    def private_build_root(root: Path) -> Path:
        """Create *root* readable by this user only, and refuse one someone else owns.

        Its name is fixed, so in a shared temp directory another user, or a symlink, could hold it first,
        and a done marker in it would then make this session load objects it did not build.
        """
        refused = RuntimeError(
            f"{root} is not a directory owned by this user; set TMPDIR or RUNNER_TEMP to a private directory."
        )
        try:
            root.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
        except FileExistsError as error:  # a file, or a dangling symlink
            raise refused from error
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            raise refused
        if stat.S_IMODE(info.st_mode) != PRIVATE_DIR_MODE:
            root.chmod(PRIVATE_DIR_MODE)
        return root

    @staticmethod
    def gathering_build() -> bool:
        """tt-metal's JIT switch: the LLK tests build in the gathering configuration tt-metal
        ships. "1" only, like TT_METAL_DISABLE_SFPLOADMACRO."""
        return os.environ.get("TT_METAL_ENABLE_GATHERING") == "1"

    def path_roots(self) -> dict:
        """The build and checkout roots, as given and resolved, by the placeholder that stands for them."""
        # Both spellings even when equal, so a symlinked root gives the same options as a real one.
        return {
            tag: (str(root), str(root.resolve()))
            for tag, root in (
                ("<artefacts>", self.ARTEFACTS_DIR),
                ("<llk>", self.LLK_ROOT),
            )
        }

    @staticmethod
    def setup_paths(sources_path: Path):
        TestConfig.ARTEFACTS_DIR = TestConfig.resolve_artefacts_path()

        TestConfig.LLK_ROOT = sources_path
        TestConfig.TESTS_WORKING_DIR = TestConfig.LLK_ROOT / "tests"
        # None found is not an error here: a session that never compiles needs no toolchain (require_toolchain()).
        TestConfig.SFPI_ROOT = toolchain.session_sfpi_root(TestConfig.LLK_ROOT)
        TestConfig.TOOL_PATH = TestConfig.SFPI_ROOT / "compiler/bin"

        # LLK_HOME's from a checkout, the wheel's own when installed (build_helpers_tree).
        TestConfig.HELPERS = build_helpers_tree(TestConfig.LLK_ROOT)
        TestConfig.RISCV_SOURCES = TestConfig.HELPERS / "src"
        TestConfig.LINKER_SCRIPTS = TestConfig.HELPERS / "ld"

        # Toolchain paths
        TestConfig.GXX = str((TestConfig.TOOL_PATH / "riscv-tt-elf-g++").absolute())
        TestConfig.OBJDUMP = str(
            (TestConfig.TOOL_PATH / "riscv-tt-elf-objdump").absolute()
        )
        TestConfig.OBJCOPY = str(
            (TestConfig.TOOL_PATH / "riscv-tt-elf-objcopy").absolute()
        )
        TestConfig.ELF_SIZE = str(
            (TestConfig.TOOL_PATH / "riscv-tt-elf-size").absolute()
        )
        TestConfig.GCOV = str((TestConfig.TOOL_PATH / "riscv-tt-elf-gcov").absolute())
        TestConfig.GCOV_TOOL = str(
            (TestConfig.TOOL_PATH / "riscv-tt-elf-gcov-tool").absolute()
        )

        # Each architecture, and a Quasar IP variant, compiles the shared objects differently, so each
        # gets its own directory: two sessions on different architectures share one build root.
        variant_suffix = f"-{TestConfig.CHIP_ARCH}{TestConfig._quasar_variant_suffix()}"
        TestConfig.SHARED_DIR = (
            TestConfig.ARTEFACTS_DIR
            / f"shared{variant_suffix}{TestConfig._perf_counters_suffix()}"
        )
        TestConfig.SHARED_OBJ_DIR = TestConfig.SHARED_DIR / "obj"
        TestConfig.SHARED_ELF_DIR = TestConfig.SHARED_DIR / "elf"
        # Profiler builds need separate shared artefacts (trisc.cpp compiles differently with -DLLK_PROFILER)
        TestConfig.PROFILER_SHARED_DIR = (
            TestConfig.ARTEFACTS_DIR / f"shared-profiler{variant_suffix}"
        )
        TestConfig.PROFILER_SHARED_OBJ_DIR = TestConfig.PROFILER_SHARED_DIR / "obj"
        TestConfig.PROFILER_SHARED_ELF_DIR = TestConfig.PROFILER_SHARED_DIR / "elf"
        TestConfig.COVERAGE_INFO_DIR = TestConfig.ARTEFACTS_DIR / "coverage_info"
        TestConfig.PROFILER_META = TestConfig.ARTEFACTS_DIR / "profiler_meta"
        TestConfig.SYNC_DIR = TestConfig.ARTEFACTS_DIR / "sync_primitives"
        TestConfig.PERF_DATA_DIR = TestConfig.ARTEFACTS_DIR / "temp_perf_data"
        TestConfig.DEFAULT_STIMULI_CACHE_FOLDER = (
            TestConfig.ARTEFACTS_DIR / "temp_stimuli"
        )

    @staticmethod
    def perf_run_tag() -> str:
        """Name for this run's reports: the directory, the Parquet, and its run_id.

        Unique per invocation, which is the one property all three need.

        Seeded into the environment on first use so xdist workers and the
        controller agree; the pytest plugin sets it before workers spawn.

        CI sets ``PERF_RUN_TAG`` itself, because only the workflow can see the
        shard index: ``GITHUB_RUN_ID`` and ``CHIP_ARCH`` are shared by every shard
        of one architecture, so a tag built from them here would collide. The
        fallback below therefore only has to keep successive invocations apart,
        which a UTC timestamp does on its own.
        """
        tag = os.environ.get("PERF_RUN_TAG", "").strip()
        if not tag:
            run = os.environ.get("GITHUB_RUN_ID", "").strip()
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            tag = f"{run}-{stamp}" if run else f"local-{stamp}"
            os.environ["PERF_RUN_TAG"] = tag
        return tag

    @staticmethod
    def perf_run_dir() -> Path:
        """This run's report directory, ``perf_data/runs/<tag>``.

        One directory per invocation is what makes a report trustworthy: a shared
        mutable directory lets a narrower second run leave the first run's test
        directories in place, so the tree reads as complete while holding a blend
        of two runs. Nothing here is ever written by a second invocation.
        """
        return TestConfig.LLK_ROOT / "perf_data" / "runs" / TestConfig.perf_run_tag()

    @staticmethod
    def create_build_directories():
        """Create build directories. Uses class flag to skip redundant filesystem checks."""
        if TestConfig._BUILD_DIRS_CREATED:
            return

        # setup_mode may have deleted the default root: recreate it 0700 and owner-checked here,
        # since the plain makedirs in create_directories would use umask permissions.
        if TestConfig.ARTEFACTS_DIR.is_relative_to(TestConfig.DEFAULT_ARTEFACTS_PATH):
            TestConfig.private_build_root(TestConfig.DEFAULT_ARTEFACTS_PATH)
        create_directories(
            [
                TestConfig.ARTEFACTS_DIR,  # Parent first
                TestConfig.SYNC_DIR,
                TestConfig.SHARED_DIR,
                TestConfig.SHARED_OBJ_DIR,
                TestConfig.SHARED_ELF_DIR,
                TestConfig.PROFILER_SHARED_DIR,
                TestConfig.PROFILER_SHARED_OBJ_DIR,
                TestConfig.PROFILER_SHARED_ELF_DIR,
                TestConfig.COVERAGE_INFO_DIR,
            ]
        )
        TestConfig._BUILD_DIRS_CREATED = True

    @staticmethod
    def setup_compilation_options(
        with_coverage: bool = False,
        detailed_artefacts: bool = False,
        no_debug_symbols: bool = False,
        speed_of_light: bool = False,
    ):
        debug_flag = "" if no_debug_symbols else "-g "
        TestConfig.OPTIONS_ALL = (
            f"{debug_flag}-O3 "
            "-std=c++17 -ftt-nttp -ftt-constinit -ftt-consteval -ftt-no-dyninit "
            "-ffast-math "
            "-fno-finite-math-only -fsigned-zeros -fno-associative-math "
            "-fno-exceptions -fno-rtti -fno-use-cxa-atexit "
        )
        TestConfig.WITH_COVERAGE = with_coverage
        StimuliConfig.WITH_COVERAGE = with_coverage
        TestConfig.SPEED_OF_LIGHT = speed_of_light

        hw_specific_includes = []
        if TestConfig.ARCH == ChipArchitecture.WORMHOLE:
            hw_specific_includes = [
                "-I../../hw/inc/internal/tt-1xx/wormhole",
                "-I../../hw/inc/internal/tt-1xx/wormhole/wormhole_b0_defines",
                "-I../../hw/ckernels/wormhole_b0/metal/llk_api",
                "-I../../hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu",
            ]
        if TestConfig.ARCH == ChipArchitecture.BLACKHOLE:
            hw_specific_includes = [
                "-I../../hw/inc/internal/tt-1xx/blackhole",
                "-I../../hw/ckernels/blackhole/metal/llk_api",
                # Some SFPU kernels include their neighbours unqualified
                # ("ckernel_sfpu_exp.h") rather than as "llk_sfpu/<name>.h", which only
                # resolves with this on the path. Its order against tt-llk's common/inc/sfpu
                # does not matter: tests/hardware_free/kernels/test_sfpu_header_location.py
                # keeps each SFPU header in only one of the two.
                "-I../../hw/ckernels/blackhole/metal/llk_api/llk_sfpu",
                # Keep this list to include roots every Blackhole test needs: INCLUDES is a session-wide
                # ClassVar, so anything added here lands in the compile command for every Blackhole test. A
                # root only some tests need belongs in a per-test fixture instead.
            ]
        if TestConfig.ARCH == ChipArchitecture.QUASAR:
            hw_specific_includes = [
                "-I../../hw/inc/internal/tt-2xx/quasar",
                "-I../../hw/ckernels/quasar/metal/llk_api",
                "-I../../hw/ckernels/quasar/metal/llk_api/llk_sfpu",
            ]
            # The variant's register headers, as the JIT build picks them (qa_hal.cpp).
            register_header_version = {
                "": "2.0.0",
                "horizon": "2.0.1",
                "trinity": "2.0.2",
                "saturn": "2.0.3",
            }.get(quasar_variant())
            if register_header_version:
                hw_specific_includes.append(
                    f"-I../../hw/inc/internal/tt-2xx/tt-{register_header_version}/meta"
                )

        if detailed_artefacts:
            TestConfig.OPTIONS_ALL += (
                # disable address error as -save-temps macro expansion makes it trigger
                "-save-temps=obj -fdump-tree-all -fdump-rtl-all -v -Wno-error=address"
            )

        TestConfig.OPTIONS_LINK = (
            "-nostdlib -nostartfiles "
            "-Wl,-z,max-page-size=16 -Wl,-z,common-page-size=16 -Wl,--trace "
        )
        # LLK_ASSERT uses ebreak under ENV_LLK_INFRA (see common/llk_assert.h). Match Hal tensix cflags
        # (wh_hal.cpp / bh_hal.cpp): -mno-tt-fix-ebreak avoids 8 NOPs after ebreak.
        no_wh_ebreak_fixup = (
            "-mno-tt-fix-ebreak "
            if TestConfig.CHIP_ARCH
            in (ChipArchitecture.WORMHOLE, ChipArchitecture.BLACKHOLE)
            else ""
        )
        # Allow disabling LLK_ASSERT via env var for shape-coverage discovery runs
        # and for perf jobs (set TT_LLK_DISABLE_ASSERTS=1 in the runner).
        # With asserts off and DEVICE_PRINT_ENABLED on, LLK_VALIDATE_TENSOR_SHAPE_*
        # emits newly-seen TensorShapes via DPRINT instead of ebreaking the kernel.
        llk_assert_define = (
            ""
            if os.environ.get("TT_LLK_DISABLE_ASSERTS") == "1"
            else "-DENABLE_LLK_ASSERT "
        )
        TestConfig.INITIAL_OPTIONS_COMPILE = (
            "-Wall -Werror -Wno-error=deprecated-declarations "
            "-Wunused-parameter "
            "-Wfloat-equal -Wpointer-arith -Wnull-dereference -Wredundant-decls "
            "-Wuninitialized -Wmaybe-uninitialized "
            f"{no_wh_ebreak_fixup}"
            f"-DTENSIX_FIRMWARE -DENV_LLK_INFRA -DKERNEL_BUILD {llk_assert_define}{TestConfig.ARCH_DEFINE} "
            f"{'-DSPEED_OF_LIGHT' if TestConfig.SPEED_OF_LIGHT else ''}"
        )
        # An installed harness compiles its own helper headers, not LLK_HOME's copy, and falls back to its perf
        # counter headers when LLK_HOME has none.
        harness = harness_files_root()
        installed = harness_is_installed()
        TestConfig.INCLUDES = (
            [f"-I{harness / BUNDLED_HELPERS_INCLUDE}"] * installed
            + [
                TestConfig.sfpi_include_flag(),
                # Relative to tests/ (compile cwd), not pytest's cwd.
                *[
                    f"-I{p}"
                    for p in TestConfig.llk_tree_include_roots(
                        Path("..") / TestConfig.ARCH_LLK_ROOT
                    )
                ],
                "-I../common",
                "-I../tools/include",
                "-I../../hw/inc",
                "-Ifirmware/riscv/common",
                "-Ihelpers/include",
                "-I../../hostdevcommon/api",
            ]
            + hw_specific_includes
            + [
                # TODO: remove this after kernels get moved into Metal experimental (#52837)
                "-I../../../ttnn/cpp/ttnn/operations/experimental",
            ]
            + [f"-I{harness / BUNDLED_TOOLS_INCLUDE}"] * installed
        )
        TestConfig._apply_extra_includes()

    @staticmethod
    def _as_include_flags(roots) -> List[str]:
        """Turn roots into unquoted ``-I`` flags (one list entry per dir)."""
        flags: List[str] = []
        for root in roots:
            text = str(root)
            flags.append(
                text
                if text.startswith("-I")
                else f"-I{Path(text).expanduser().resolve()}"
            )
        return flags

    @staticmethod
    def _argv(*parts) -> list:
        """Flatten compile-flag strings and raw path tokens into one argv.

        Strings are ``shlex.split`` (so already-quoted ``-I`` flags stay one
        token). Lists/tuples are appended as-is — use those for paths that
        may contain whitespace.
        """
        argv: list = []
        for part in parts:
            if part is None or part == "":
                continue
            if isinstance(part, (list, tuple)):
                argv.extend(
                    str(item) for item in part if item is not None and item != ""
                )
            else:
                argv.extend(shlex.split(str(part)))
        return argv

    @staticmethod
    def _safe_artefact_key(source_path: str) -> str:
        """Artefact dir under ``ARTEFACTS_DIR`` for an absolute driver path.

        The basename is used when it is a single safe token; otherwise it is
        sanitized and disambiguated so ``VARIANT_DIR`` never carries spaces
        or shell metacharacters.
        """
        name = Path(source_path).name
        if re.fullmatch(r"[A-Za-z0-9._+-]+", name):
            return f"sources/{name}"
        digest = sha256(os.path.abspath(source_path).encode()).hexdigest()[
            : TestConfig.ARTEFACT_KEY_HASH_CHARS
        ]
        safe = re.sub(r"[^A-Za-z0-9._+-]+", "_", name) or "driver.cpp"
        return f"sources/{safe}.{digest}"

    @staticmethod
    def _reject_unsafe_cpp_include_path(path: str) -> None:
        """``#include "..."`` is a q-char-sequence — no C-string escapes."""
        if any(char in path for char in '"\\\n'):
            raise ValueError(
                'C++ driver path cannot contain ", backslash, or newline '
                f'(not valid in #include "..."): {path!r}'
            )

    @staticmethod
    def _resolve_flag_roots(roots) -> list:
        resolved = []
        for root in roots:
            if str(root).startswith("-I"):
                resolved.append(str(root))
            else:
                resolved.append(Path(root).expanduser().resolve())
        return resolved

    @staticmethod
    def _extra_header_include_flag_lists(already: list) -> tuple[list, list]:
        """Registered header extras that ``already`` does not contain.

        The header-side counterpart of ``_extra_src_include_flag_lists``, kept
        in one place so the two filters cannot drift. Only
        ``generate_variant_hash`` needs it: after ``setup_build`` these extras
        are folded into ``INCLUDES``, but a variant hashed before that would
        otherwise not see them at all.
        """
        return (
            [flag for flag in TestConfig.EXTRA_INCLUDE_PREPEND if flag not in already],
            [flag for flag in TestConfig.EXTRA_INCLUDE_APPEND if flag not in already],
        )

    def _extra_src_include_flag_lists(self) -> tuple[list, list]:
        """Instance + process extras split for before/after in-tree ``helpers/src``."""
        instance = TestConfig._as_include_flags(self.src_include_dirs)
        prepend = instance + [
            flag
            for flag in TestConfig.EXTRA_SRC_INCLUDE_PREPEND
            if flag not in instance
        ]
        seen = set(prepend)
        append = [
            flag for flag in TestConfig.EXTRA_SRC_INCLUDE_APPEND if flag not in seen
        ]
        return prepend, append

    @staticmethod
    def _merge_flag_list(existing: list, flags: list, prepend: bool) -> list:
        rest = [flag for flag in existing if flag not in flags]
        return flags + rest if prepend else rest + flags

    @staticmethod
    def _register_search_dirs(
        prepend_list: list, append_list: list, flags: list, prepend: bool
    ) -> tuple[list, list]:
        """Move ``flags`` onto the prepend or append side; never both."""
        if prepend:
            append_list = [flag for flag in append_list if flag not in flags]
            prepend_list = TestConfig._merge_flag_list(
                prepend_list, flags, prepend=True
            )
        else:
            prepend_list = [flag for flag in prepend_list if flag not in flags]
            append_list = TestConfig._merge_flag_list(append_list, flags, prepend=False)
        return prepend_list, append_list

    @staticmethod
    def _apply_extra_includes() -> None:
        prepend = list(TestConfig.EXTRA_INCLUDE_PREPEND)
        append = list(TestConfig.EXTRA_INCLUDE_APPEND)
        extras = set(prepend + append)
        rest = [flag for flag in TestConfig.INCLUDES if flag not in extras]
        TestConfig.INCLUDES = prepend + rest + append

    @staticmethod
    def llk_tree_include_roots(arch_root) -> List[Path]:
        """``-I`` dirs for one ``tt_llk_<arch>`` tree. ``-I`` is not recursive.

        Headers are spelled ``"ckernel.h"``, ``"experimental/foo.h"``,
        ``"cfg.h"``, ``"sfpu/..."`` — the same four roots ``setup_compilation_options``
        already adds for the in-tree copy.

        For a ``tt_llk_quasar`` tree, prepend the selected variant's header root
        and expose the tree root for qualified includes of the base headers.
        The in-tree Quasar tree has no ``common/inc/sfpu``: its eltwise SFPU kernels are in
        ``llk_sfpu`` and its experimental ones under ``common/inc/experimental``. A Quasar tree
        that still ships the directory keeps it as a root.
        """
        root = Path(arch_root)
        roots = [
            root / "llk_lib",
            root / "llk_lib" / "hal",
            root / "common" / "inc",
        ]
        sfpu = root / "common" / "inc" / "sfpu"
        if root.name != "tt_llk_quasar" or sfpu.is_dir():
            roots.append(sfpu)
        if root.name == "tt_llk_quasar":
            roots.append(root)
            variant = quasar_variant()
            if variant:
                # First, so the variant's headers shadow the base Quasar ones.
                roots.insert(0, root / "arch" / variant)
        return roots

    @staticmethod
    def add_include_dirs(*dirs, prepend: bool = True) -> None:
        """Add header search dirs (``-I``) for this process.

        Use for ``#include "foo.h"`` / ``"experimental/foo.h"``. Safe before or
        after ``setup_build``. ``prepend=True`` (default) places dirs before
        in-tree ``INCLUDES`` so they can shadow ``experimental/`` copies.
        ``prepend=False`` places them after in-tree dirs (no shadowing).
        Call from the external ``conftest`` after ``helpers`` is on ``sys.path``.

        For one variant only, pass ``include_dirs=[...]`` to the constructor.
        """
        flags = TestConfig._as_include_flags(dirs)
        (
            TestConfig.EXTRA_INCLUDE_PREPEND,
            TestConfig.EXTRA_INCLUDE_APPEND,
        ) = TestConfig._register_search_dirs(
            TestConfig.EXTRA_INCLUDE_PREPEND,
            TestConfig.EXTRA_INCLUDE_APPEND,
            flags,
            prepend,
        )
        if TestConfig.INCLUDES:
            TestConfig._apply_extra_includes()

    @staticmethod
    def add_src_include_dirs(*dirs, prepend: bool = True) -> None:
        """Add search dirs for ``#include <foo.cpp>`` on the kernel compile.

        This is the ``tests/helpers/src`` role — not where the test driver
        lives (that is ``test_name`` / an absolute path). ``prepend=True``
        (default) places dirs ahead of in-tree ``helpers/src`` so an
        out-of-tree ``trisc.cpp`` can shadow it. ``prepend=False`` places
        them after. Safe before or after ``setup_build``.

        For one variant only, pass ``src_include_dirs=[...]`` to the constructor.
        """
        flags = TestConfig._as_include_flags(dirs)
        (
            TestConfig.EXTRA_SRC_INCLUDE_PREPEND,
            TestConfig.EXTRA_SRC_INCLUDE_APPEND,
        ) = TestConfig._register_search_dirs(
            TestConfig.EXTRA_SRC_INCLUDE_PREPEND,
            TestConfig.EXTRA_SRC_INCLUDE_APPEND,
            flags,
            prepend,
        )

    @staticmethod
    def add_helpers_tree(*trees, prepend: bool = True) -> None:
        """Add a ``tests/helpers``-layout tree: ``<tree>/include`` + ``<tree>/src`` + ``<tree>/ld``.

        Shorthand for ``add_include_dirs(<tree>/include)`` plus
        ``add_src_include_dirs(<tree>/src)``; with ``prepend`` (the default) a
        linker script the tree has under ``ld/`` also replaces the harness's of
        that name. For one variant only, pass ``helpers_trees=[...]`` to the
        constructor (headers and sources only).
        """
        includes = []
        sources = []
        linker_scripts = []
        for tree in trees:
            tree = Path(tree)
            includes.append(tree / "include")
            sources.append(tree / "src")
            # Absolute, as _as_include_flags makes the other two: the link runs in $LLK_HOME/tests.
            linker_scripts.append((tree / "ld").expanduser().resolve())
        TestConfig.add_include_dirs(*includes, prepend=prepend)
        TestConfig.add_src_include_dirs(*sources, prepend=prepend)
        if prepend:
            TestConfig.EXTRA_LINKER_SCRIPT_DIRS = linker_scripts + [
                directory
                for directory in TestConfig.EXTRA_LINKER_SCRIPT_DIRS
                if directory not in linker_scripts
            ]

    @staticmethod
    def linker_script(name: str) -> Path:
        """``name`` from the first add_helpers_tree() tree that has it under ``ld/``, else the harness's own."""
        for directory in TestConfig.EXTRA_LINKER_SCRIPT_DIRS:
            if (directory / name).is_file():
                return directory / name
        return TestConfig.LINKER_SCRIPTS / name

    @staticmethod
    def setup_build(
        sources_path: Path,
        with_coverage: bool = False,
        detailed_artefacts: bool = False,
        no_debug_symbols: bool = False,
        speed_of_light: bool = False,
    ):
        TestConfig.setup_arch()
        TestConfig.setup_paths(sources_path)
        TestConfig.setup_compilation_options(
            with_coverage, detailed_artefacts, no_debug_symbols, speed_of_light
        )
        device_module.Mailboxes = (
            (MailboxesCoverageQuasar if with_coverage else MailboxesQuasar)
            if TestConfig.CHIP_ARCH == ChipArchitecture.QUASAR
            else (MailboxesCoverage if with_coverage else Mailboxes)
        )

    @staticmethod
    def sfpi_include_flag() -> str:
        """``-I`` of the SFPI headers, relative to the compile directory for the in-tree toolchain.

        A variant id is hashed with ``SFPI_INCLUDE_ID`` in its place wherever the
        toolchain is, so a consumer finds a producer's ELFs with another
        toolchain root, or with none.
        """
        if TestConfig.SFPI_ROOT == toolchain.in_tree_sfpi_root(TestConfig.LLK_ROOT):
            return TestConfig.SFPI_INCLUDE_ID
        return f"-I{TestConfig.SFPI_ROOT}/include"

    @staticmethod
    def require_toolchain() -> None:
        """Fail when there is no SFPI compiler the harness builds with; called where compiling starts."""
        if not Path(TestConfig.GXX).is_file():
            raise RuntimeError(toolchain.missing_sfpi_message(TestConfig.LLK_ROOT))
        toolchain.usable_sfpi_version(TestConfig.SFPI_ROOT)

    @staticmethod
    def check_toolchain() -> None:
        """Once per session, on the controller: check the SFPI release, and report one that
        differs from the ``LLK_HOME`` pin or from the release the consumed ELFs were built with.
        """
        # A hash-only session compiles nothing and keeps the tree it inspects, sfpi.version included.
        if TestConfig.HASH_ONLY or not Path(TestConfig.GXX).is_file():
            return
        try:
            toolchain.usable_sfpi_version(TestConfig.SFPI_ROOT)
        except RuntimeError as error:
            if TestConfig.BUILD_MODE == BuildMode.PRODUCE:
                raise
            toolchain.report_unusable_sfpi(error)
            return
        version = toolchain.check_sfpi(TestConfig.SFPI_ROOT, TestConfig.LLK_ROOT)
        logger.info("SFPI {} at {}", version, TestConfig.SFPI_ROOT)
        built_with = TestConfig.ARTEFACTS_DIR / "sfpi.version"
        if TestConfig.BUILD_MODE != BuildMode.CONSUME:
            built_with.write_text(f"{version}\n")
        elif built_with.is_file():
            built_version = built_with.read_text().strip()
            if built_version != str(version):
                toolchain.report_sfpi_drift(
                    f"The ELFs in {TestConfig.ARTEFACTS_DIR} were built with SFPI {built_version}, "
                    f"not with the installed {version}; run the compile producer again to rebuild them."
                )

    @staticmethod
    def check_harness_build() -> None:
        """Once per session, on the controller: a producer records the helper tree it builds with, and a
        consumer reports ELFs built with another one.

        Variant ids do not cover the firmware sources or the linker scripts, and ``brisc.elf`` has
        no id, so a consumer with another harness build would otherwise run the producer's ELFs unnoticed.
        """
        if TestConfig.HASH_ONLY:
            return
        built_with = TestConfig.ARTEFACTS_DIR / "harness-helpers.sha256"
        digest = helpers_tree_digest(TestConfig.HELPERS)
        if TestConfig.BUILD_MODE != BuildMode.CONSUME:
            built_with.write_text(f"{digest}\n")
        elif built_with.is_file() and built_with.read_text().strip() != digest:
            logger.warning(
                "The ELFs in {} were built with another harness: its helper tree (firmware sources, linker "
                "scripts, headers) differs from {}; run the compile producer again to rebuild them.",
                TestConfig.ARTEFACTS_DIR,
                TestConfig.HELPERS,
            )

    @staticmethod
    def setup_mode(
        worker_id: str,
        compile_consumer: bool,
        compile_producer: bool,
        stimuli_only: str = None,
        use_stimuli: str = None,
        collect_only: bool = False,
    ):
        TestConfig.WORKER_ID = worker_id

        TestConfig._PENDING_WORKER_INDEX = None
        if worker_id == "master":
            TestConfig.TENSIX_LOCATION = "0,0"
        elif compile_producer:
            # Builds ELFs on the CPU and never reads the device, so it is not worth
            # opening a context per worker to answer a question it does not ask.
            row, col = divmod(int(worker_id[2:]), 8)
            TestConfig.TENSIX_LOCATION = f"{row},{col}"
        else:
            # Silicon and RTL do not have an Exalens context until later in
            # pytest_configure / pytest_runtest_setup. Asking now would miss,
            # and a cached miss used to pin the session to the 8-wide fallback.
            TestConfig._PENDING_WORKER_INDEX = int(worker_id[2:])

        if compile_consumer and compile_producer:
            raise RuntimeError(
                "Pytest can be configured to be either compilation producer, compilation consumer, or both by not setting any arguments. Both arguments at the same time are invalid."
            )

        if stimuli_only and use_stimuli:
            raise RuntimeError(
                "Pytest can be configured to compute stimuli only (and store it to a file), consume pre-computed stimuli (from a file), or to lazily calculate stimuli during execution (without any files in between). Both arguments at the same time are invalid."
            )

        if compile_producer:
            TestConfig.BUILD_MODE = BuildMode.PRODUCE
            golden_generators_module.get_golden_generator = dummy_golden_generator

        if compile_consumer:
            TestConfig.BUILD_MODE = BuildMode.CONSUME

        if stimuli_only:
            TestConfig.STIMULI_MODE = StimuliMode.GENERATE_ONLY
            GeneratorProxy.MODE = ProxyMode.CACHE_GOLDEN
            StimuliConfig.initialize_cache(
                (
                    stimuli_only
                    if stimuli_only != "_USE_DEFAULT_PATH"
                    else TestConfig.DEFAULT_STIMULI_CACHE_FOLDER
                )
            )
            golden_generators_module.get_golden_generator = get_golden_proxied

        if use_stimuli:
            TestConfig.STIMULI_MODE = StimuliMode.LOAD_CACHED
            GeneratorProxy.MODE = ProxyMode.LOAD_GOLDEN
            StimuliConfig.initialize_cache(
                (
                    use_stimuli
                    if use_stimuli != "_USE_DEFAULT_PATH"
                    else TestConfig.DEFAULT_STIMULI_CACHE_FOLDER
                )
            )
            golden_generators_module.get_golden_generator = get_golden_proxied

        # Start compilation from a clean artifact directory. With xdist, only
        # the controller can safely remove shared artifacts because workers may
        # already be writing to them. Skip cleanup during test collection so a
        # subsequent consumer run can reuse the existing build.
        if (
            TestConfig.BUILD_MODE in [BuildMode.PRODUCE, BuildMode.DEFAULT]
            and worker_id == "master"
            and not collect_only
        ):
            shutil.rmtree(TestConfig.ARTEFACTS_DIR.absolute(), ignore_errors=True)

    @staticmethod
    def resolve_worker_tensix_location():
        """Bind TENSIX_LOCATION from the card once Exalens has a context.

        ttsim hosts a private chip in each xdist process, and a test only
        touches one core, so every worker uses the first functional core. The
        xdist index is not a core index there: ``-n`` can exceed the
        descriptor, and a restarted worker (``gw32``, ``gw33``, ...) still has
        a core. Silicon and the RTL server share one device, so the index
        still selects a distinct core and a worker past the card is still an
        error.
        """
        index = TestConfig._PENDING_WORKER_INDEX
        if index is None:
            return
        if TestConfig.runs_on_ttsim():
            index = 0
        TestConfig.TENSIX_LOCATION = device_module.tensix_location_for_worker(index)
        TestConfig._PENDING_WORKER_INDEX = None

    # === Instance fields and methods ===
    @staticmethod
    def _matmul_test_params(templates, runtimes):
        """tests/sources/matmul_test.cpp reads LOOP_FACTOR, NUM_FACES, the transpose,
        the dest index, the block count, the partial-face flags and the tile shapes as
        compile-time parameters (constexpr in the kernel). A test that lists them as
        runtimes, or leaves one out, gets them here as templates, with the defaults of
        the plain matmul tests; the ones the perf report has no column for stay
        compile-only (blaze.compile_only).
        """
        from . import test_variant_parameters as tvp
        from .llk_params import Transpose

        names = (
            "LOOP_FACTOR",
            "UNPACK_TRANS_FACES",
            "NUM_FACES",
            "DEST_INDEX",
            "PARTIAL_FACE",
            "IN_TILE_DIMS",
            "NUM_BLOCKS",
        )
        have = {type(t).__name__ for t in templates}
        moved = [
            p
            for p in runtimes
            if type(p).__name__ in names and type(p).__name__ not in have
        ]
        runtimes = [p for p in runtimes if type(p).__name__ not in names]
        templates = templates + moved
        have = {type(t).__name__ for t in templates}

        def compile_only(p):
            p.perf_report_compile_only = True
            return p

        defaults = (
            ("LOOP_FACTOR", lambda: tvp.LOOP_FACTOR(1), False),
            ("UNPACK_TRANS_FACES", lambda: tvp.UNPACK_TRANS_FACES(Transpose.No), False),
            ("NUM_FACES", lambda: tvp.NUM_FACES(), False),
            ("DEST_INDEX", lambda: tvp.DEST_INDEX(), True),
            ("PARTIAL_FACE", lambda: tvp.PARTIAL_FACE(), True),
            ("IN_TILE_DIMS", lambda: tvp.IN_TILE_DIMS(), True),
            ("NUM_BLOCKS", lambda: tvp.NUM_BLOCKS(), True),
        )
        for name, make, only in defaults:
            if name not in have:
                templates.append(compile_only(make()) if only else make())
        rnames = {type(r).__name__ for r in runtimes}
        crk = next((r for r in runtimes if type(r).__name__ == "CRK_TILE_DIMM"), None)
        if "NUM_TILES_IN_BLOCK" not in rnames and crk is not None:
            runtimes.append(
                compile_only(tvp.NUM_TILES_IN_BLOCK(crk.r_dimm * crk.c_dimm))
            )
        if "UNPACK_TRANS_WITHIN_FACE" not in rnames:
            runtimes.append(compile_only(tvp.UNPACK_TRANS_WITHIN_FACE(Transpose.No)))
        return templates, runtimes

    def __init__(
        self,
        test_name: str,
        formats: InputOutputFormat = None,
        templates: list[TemplateParameter] = None,
        runtimes: list[RuntimeParameter] = None,
        variant_stimuli: StimuliConfig = None,
        boot_mode: BootMode = BootMode.DEFAULT,
        profiler_build: ProfilerBuild = ProfilerBuild.No,
        L1_to_L1_iterations: int = 1,
        unpack_to_dest: bool = False,
        unpack_to_srcs: bool = False,
        disable_format_inference: bool = False,
        dest_acc: DestAccumulation = DestAccumulation.No,
        l1_acc: L1Accumulation = L1Accumulation.No,
        skip_build_header: bool = False,
        compile_time_formats: bool = False,
        requires_device_print: bool = False,
        requires_vector_ext: bool = False,
        expected_nondeterministic: bool = False,
        include_dirs: list = None,
        src_include_dirs: list = None,
        helpers_trees: list = None,
        kernel_flags: list = None,
        uses_pack_api_shim: bool = False,
    ):
        self.coverage_build = (
            CoverageBuild.Yes if TestConfig.WITH_COVERAGE else CoverageBuild.No
        )

        if test_name is None:
            raise RuntimeError(
                "test_name argument needs to be passed in order to resolve which C++ file is compiled"
            )

        self._prepared = False

        # This instance owns its parameter lists: copy on the way in, and never
        # mutate a caller's list or a default in place. The speed-of-light
        # branch below rebinds rather than appending, for the same reason.
        # (These used to default to a shared ``[]`` that the fold mutated, so a
        # variant constructed without explicit ``templates`` inherited the
        # previous variant's runtimes -- invisible until it changed what got
        # compiled. Regression coverage: tests/hardware_free/harness/test_config.py.)
        templates = list(templates or [])
        runtimes = list(runtimes or [])
        if os.path.basename(str(test_name)) == "matmul_test.cpp":
            templates, runtimes = TestConfig._matmul_test_params(templates, runtimes)
        elif os.path.basename(str(test_name)) == "matmul_dyn_switch_test.cpp":
            # this kernel reads the same parameters from the run-time struct
            # LOOP_FACTOR is template-only: it stays a template here
            names = (
                "UNPACK_TRANS_FACES",
                "NUM_FACES",
                "DEST_INDEX",
                "PARTIAL_FACE",
                "IN_TILE_DIMS",
                "NUM_BLOCKS",
            )
            have = {type(r).__name__ for r in runtimes}
            runtimes = runtimes + [
                p
                for p in templates
                if type(p).__name__ in names and type(p).__name__ not in have
            ]
            templates = [p for p in templates if type(p).__name__ not in names]
        # Extra compiler flags of this variant's kernel parts, e.g. production's LTO for a test that times compute API code.
        self.kernel_flags = list(kernel_flags or [])

        if TestConfig.SPEED_OF_LIGHT:
            templates = templates + runtimes
            runtimes = []
            compile_time_formats = True
        # LLK_MATMUL_PACK_CTFMT=1: compile-time formats, as a ttnn kernel reconfigures the packer to constant CB formats
        if os.environ.get("LLK_MATMUL_PACK_CTFMT") == "1":
            compile_time_formats = True
        # A test that packs through pack_api_shim.h (uses_pack_api_shim) on Blackhole has its output geometry as a run-time parameter: the shim's
        # descriptor values as a template, so variants split per geometry as production's descriptors do
        if (
            uses_pack_api_shim
            and compile_time_formats
            and TestConfig.CHIP_ARCH == ChipArchitecture.BLACKHOLE
        ):
            geo = {type(p).__name__: p for p in templates + runtimes}
            faces, dims, partial = (
                geo.get("NUM_FACES"),
                geo.get("IN_TILE_DIMS"),
                geo.get("PARTIAL_FACE"),
            )
            geometry = PACK_API_GEOMETRY(
                faces.num_faces if faces else 4,
                min(dims.in0_r_dim, MAX_FACE_R_DIM) if dims else MAX_FACE_R_DIM,
                bool(partial and partial.partial_face_pack),
            )
            templates.append(geometry)
            # production's LTO, the way the compute API code this test times is compiled
            self.kernel_flags += [
                f
                for f in ("-flto=1", "-flto-partition=one")
                if f not in self.kernel_flags
            ]
            # a PerfConfig builds each run type from its run_configs
            for run_templates, _, _ in getattr(self, "run_configs", []):
                run_templates.append(geometry)
        # LLK_MATMUL_PRODUCTION=1: matmul_test as a ttnn kernel's plain matmul_block compiles today, none of the harness's unpack and math opt-ins
        if (
            os.environ.get("LLK_MATMUL_PRODUCTION") == "1"
            and os.path.basename(str(test_name)) == "matmul_test.cpp"
            and not any(type(t).__name__ == "MATMUL_MATH_HARNESS" for t in templates)
        ):
            templates = MATMUL_PRODUCTION.apply_acc(
                templates, runtimes, formats, dest_acc
            )
            for run_templates, run_runtimes, _ in getattr(self, "run_configs", []):
                run_templates[:] = MATMUL_PRODUCTION.apply_acc(
                    run_templates, run_runtimes, formats, dest_acc
                )

        # Artefact directory is always relative to ARTEFACTS_DIR. An absolute
        # test_name is the C++ driver path; keep a sources/<basename> artefact
        # key so we don't mkdir through a .cpp file.
        if os.path.isabs(test_name):
            TestConfig._reject_unsafe_cpp_include_path(test_name)
            self.test_source_path = test_name
            self.test_name = TestConfig._safe_artefact_key(test_name)
        else:
            self.test_source_path = test_name
            self.test_name = test_name
        self.templates = templates
        self.runtimes = runtimes
        self.variant_stimuli = variant_stimuli
        self.boot_mode = boot_mode
        self.profiler_build = profiler_build
        self.L1_to_L1_iterations = L1_to_L1_iterations
        self.unpack_to_dest = unpack_to_dest
        self.unpack_to_srcs = unpack_to_srcs
        self.disable_format_inference = disable_format_inference
        self.l1_acc = l1_acc
        self.skip_build_header = skip_build_header
        self.compile_time_formats = compile_time_formats
        self.dest_acc = dest_acc
        self.requires_device_print = requires_device_print
        self.requires_vector_ext = requires_vector_ext
        self.expected_nondeterministic = expected_nondeterministic
        # Per-variant header ``-I`` dirs land in ``local_options_compile`` (last
        # ``-I`` group), so they win over ``add_include_dirs`` and in-tree
        # headers but not over ``add_src_include_dirs``. Per-variant
        # ``src_include_dirs`` are emitted first and do win over
        # ``add_src_include_dirs``. Class methods are for suite-wide dirs.
        include_list = list(include_dirs or [])
        src_include_list = list(src_include_dirs or [])
        for helpers_tree in helpers_trees or []:
            helpers_tree = Path(helpers_tree)
            include_list.append(helpers_tree / "include")
            src_include_list.append(helpers_tree / "src")
        self.include_dirs = TestConfig._resolve_flag_roots(include_list)
        self.src_include_dirs = TestConfig._resolve_flag_roots(src_include_list)

        TILE_SIZES = {
            DataFormat.Bfp8_b: 68,
            DataFormat.Bfp4_b: 36,
            DataFormat.Float32: 256,
        }

        if formats:
            # An outlier format combination needs a 32-bit Dest; promote dest_acc for it.
            # The rule lives in effective_dest_acc so its other readers cannot drift.
            self.dest_acc = effective_dest_acc(
                formats.input_format,
                formats.output_format,
                dest_acc,
                TestConfig.CHIP_ARCH,
            )

            self.formats_config = data_formats(
                input_format=formats.input_format,
                input_format_B=formats.input_format_B,
                output_format=formats.output_format,
                is_fp32_dest_acc_en=dest_acc,
                num_iterations=self.L1_to_L1_iterations,
                unpacking_to_dest=self.unpack_to_dest,
                chip_arch=TestConfig.CHIP_ARCH,
                disable_format_inference=self.disable_format_inference,
                unpacking_to_srcs=self.unpack_to_srcs,
                # `formats` may be an InputOutputFormat (carries the hint) or a
                # FormatConfig (doesn't); fall back to None for the latter.
                register_format_hint=getattr(formats, "register_format_hint", None),
                # only the sources above turn the packer input family on: the other tests that carry the template keep their inference
                pack_src_from_output=os.path.basename(str(self.test_name))
                in TestConfig.PACK_SRC_FROM_OUTPUT_TESTS
                and any(
                    getattr(t, "pack_src_from_output", False) for t in self.templates
                ),
            )
            self.pack_size = TILE_SIZES.get(self.formats_config[0].output_format, 128)
            self.unpack_size_a = TILE_SIZES.get(
                self.formats_config[0].input_format, 128
            )
            self.unpack_size_b = TILE_SIZES.get(
                self.formats_config[0].input_format_B, 128
            )
        else:
            self.formats_config = None
            self.pack_size, self.unpack_size_a, self.unpack_size_b = 128, 128, 128

        # SrcS MX slice geometry follows unpack_S_dst width (same as _is_srcs_32bit_mode_), not dest_acc.
        if self.variant_stimuli:
            self.variant_stimuli.set_use_srcs(self.unpack_to_srcs)
            srcs_32bit_mode = (
                self.unpack_to_srcs
                and self.formats_config is not None
                and self.formats_config[0].unpack_S_dst.is_32_bit()
            )
            self.variant_stimuli.set_srcs_32bit_mode(srcs_32bit_mode)

        if (len(self.runtimes) > 0 or len(self.templates) > 0) and self.variant_stimuli:
            itd_param = next(
                (
                    param
                    for param in self.runtimes + self.templates
                    if isinstance(param, IN_TILE_DIMS)
                ),
                None,
            )
            faces_param = next(
                (
                    param
                    for param in self.runtimes + self.templates
                    if isinstance(param, NUM_FACES)
                ),
                None,
            )
            if itd_param and faces_param:
                temp_num_faces_A = (
                    faces_param.num_faces_A
                    if faces_param.num_faces_A
                    else faces_param.num_faces
                )
                if itd_param.in0_r_dim <= 16:
                    self.pack_size = (self.pack_size // faces_param.num_faces) * (
                        itd_param.in0_r_dim // self.variant_stimuli.face_r_dim
                    )
                    self.unpack_size_a = (self.unpack_size_a // temp_num_faces_A) * (
                        itd_param.in0_r_dim // self.variant_stimuli.face_r_dim
                    )

        # A matmul with per-operand tile geometry strides each unpacker by the L1 tile size of its own operand
        if (
            self.variant_stimuli
            and self.variant_stimuli.operand_unpack_words is not None
        ):
            self.unpack_size_a, self.unpack_size_b = (
                self.variant_stimuli.operand_unpack_words
            )

        # We need to call this here because this function generates serialisation format need for writing RTs to L1,
        # Which is needed by execution part of test infra
        if not TestConfig.SPEED_OF_LIGHT:
            self.generate_runtime_args_struct()

        if (
            self.coverage_build == CoverageBuild.Yes
            and self.profiler_build == ProfilerBuild.Yes
        ):
            raise RuntimeError(
                "You can't build profiler and coverage build at the same time, profiling tests will fail."
            )

        if self.requires_vector_ext and TestConfig.CHIP_ARCH != ChipArchitecture.QUASAR:
            raise RuntimeError(
                "requires_vector_ext=True is currently supported for Quasar-only"
            )

    def generate_runtime_args_struct(self):
        # Generate runtime parameter struct
        lines = [
            "// Struct containing runtime parameter layout",
            "struct RuntimeParams {",
            "std::uint32_t TILE_SIZE_PACK;",
            "std::uint32_t TILE_SIZE_UNPACK_A;",
            "std::uint32_t TILE_SIZE_UNPACK_B;",
        ]

        self.runtime_format = "@III"  # tile size types for formatter

        if not self.compile_time_formats:
            # Append struct.pack format for each FormatConfig to L1. Each "I" encodes one
            # uint32_t DataFormat enum. Thirteen I's = thirteen fields appended in
            # write_runtimes_to_L1 (same order as argument_data). struct.pack encodes
            # those values using runtime_format into bytes for RuntimeParams on device.
            if self.L1_to_L1_iterations == 1:
                lines.append("FormatConfig formats;")
                self.runtime_format += "IIIIIIIIIIIII"
            else:
                lines.append(f"FormatConfig formats[{self.L1_to_L1_iterations}];")
                self.runtime_format += self.L1_to_L1_iterations * "IIIIIIIIIIIII"

        if self.variant_stimuli:
            stimuli_fields, stimuli_pack_format = (
                self.variant_stimuli.generate_runtime_struct_fields()
            )
            lines.extend(stimuli_fields)
            self.runtime_format += stimuli_pack_format

        for parameter in self.runtimes:
            field_str, param_field_types = parameter.convert_to_struct_fields()
            lines.append(field_str)
            self.runtime_format += param_field_types

        lines.append("};")

        self.runtime_arguments_struct = lines

    def write_runtimes_to_L1(self):
        if TestConfig.SPEED_OF_LIGHT:
            return

        argument_data = [
            self.pack_size,  # uint32_t TILE_SIZE_PACK;
            self.unpack_size_a,  # uint32_t TILE_SIZE_UNPACK_A;
            self.unpack_size_b,  # uint32_t TILE_SIZE_UNPACK_B;
        ]

        if not self.compile_time_formats:
            for format_tuple in self.formats_config:
                argument_data.extend(
                    [
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.unpack_A_src],
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.unpack_B_src],
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.unpack_S_src],
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.unpack_A_dst],
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.unpack_B_dst],
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.unpack_S_dst],
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.math],
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.sfpu_src],
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.sfpu_dst],
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.pack_src],
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.pack_dst],
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.pack_S_src],
                        TestConfig.DATA_FORMAT_ENUM[format_tuple.pack_S_dst],
                    ]
                )

        if self.variant_stimuli:
            argument_data.extend(
                self.variant_stimuli.generate_runtime_operands_values()
            )

        for param in self.runtimes:
            argument_data.extend(
                [
                    (
                        getattr(param, f.name).value
                        if issubclass(f.type, Enum)
                        else getattr(param, f.name)
                    )
                    for f in fields(param)
                ]
            )

        serialised_data = struct.pack(self.runtime_format, *argument_data)

        if len(serialised_data) != 0:
            if TestConfig.WITH_COVERAGE:
                write_to_device(
                    TestConfig.TENSIX_LOCATION,
                    TestConfig.RUNTIME_ADDRESS_COVERAGE,
                    serialised_data,
                )
            else:
                write_to_device(
                    TestConfig.TENSIX_LOCATION,
                    TestConfig.RUNTIME_ADDRESS_NON_COVERAGE,
                    serialised_data,
                )

    def _barrier_reservation_include(self) -> str:
        """First in the unit, so barrier.h's reservation covers the driver whatever it includes first."""
        if self.profiler_build != ProfilerBuild.Yes:
            return ""
        return '#include "barrier.h"\n'

    def _kernel_source_include(self) -> str:
        """C++ snippet that pulls in this variant's driver.

        Relative names keep the historical ``#include <sources/foo.cpp>`` form
        (resolved from ``tests/``). Absolute paths are quote-included so an
        out-of-tree driver does not have to live under ``tests/sources/``.

        ``test_source_path`` is set in ``__init__``. Some in-tree callers
        (the fuser) assign ``test_name`` later and leave ``test_source_path``
        empty — fall back to ``test_name`` so ``#include <>`` is never emitted.
        """
        source = str(self.test_source_path or self.test_name)
        if os.path.isabs(source):
            TestConfig._reject_unsafe_cpp_include_path(source)
            return f'#include "{source}"\n'
        return f"#include  <{source}>\n"

    # Instance fields a subclass keys through _variant_hash_inputs instead of their repr.
    VARIANT_HASH_SKIP: ClassVar[tuple] = ()

    def _variant_hash_inputs(self) -> List[str]:
        return []

    def _matmul_pack_const(self) -> bool:
        """Whether the matmul test packs with a compile-time constant tile count (MATMUL_PACK_CONST, MATMUL_CONST_*), as ttnn's kernels call pack_block.

        The default of a build with compile-time formats (ttnn's constant CB formats); a build with run-time formats keeps the run-time count.
        LLK_MATMUL_PACK_CONST=0 keeps the run-time count of a compile-time-format build, 1 asks for the constant count with run-time formats too.
        """
        if (
            TestConfig.SPEED_OF_LIGHT
            or TestConfig.CHIP_ARCH != ChipArchitecture.BLACKHOLE
            or os.path.basename(str(self.test_name)) != "matmul_test.cpp"
        ):
            return False
        env = os.environ.get("LLK_MATMUL_PACK_CONST")
        if env == "0":
            return False
        names = {type(p).__name__ for p in self.runtimes}
        return (env == "1" or self.compile_time_formats) and {
            "CRK_TILE_DIMM",
            "NUM_TILES_IN_BLOCK",
        } <= names

    def generate_variant_hash(self):
        NON_COMPILATION_ARGUMENTS = [
            "run_configs",
            "variant_id",
            "unshifted_variant_id",
            # runtime_arguments_struct stays in: build.h compiles the RuntimeParams layout in, so two
            # variants that order their runtimes differently need different ELFs.
            "runtime_format",
            "passed_templates",
            "passed_runtimes",
            "current_run_type",
            "temp_elfs",
            # Host-side determinism-check opt-out; does not affect the compiled kernel.
            "expected_nondeterministic",
            # Which zones a launch counts and its readout token, written before it (counters.h launch_word).
            "counted_zones",
            "launch_token",
        ]

        if not TestConfig.SPEED_OF_LIGHT:
            NON_COMPILATION_ARGUMENTS += [
                "variant_stimuli",
                "pack_size",
                "unpack_size_a",
                "unpack_size_b",
                "runtimes",
                "formats_config" if not self.compile_time_formats else "",
            ]

        temp_str = [
            str(
                [t for t in value if getattr(t, "in_variant_hash", True)]
                if field_name == "templates"
                else value
            )
            for field_name, value in self.__dict__.items()
            if field_name not in NON_COMPILATION_ARGUMENTS
            and field_name not in self.VARIANT_HASH_SKIP
        ] + self._variant_hash_inputs()
        # a constant pack count compiles the tile dims and the block count in as constants (MATMUL_CONST_*): two shapes are two ELFs
        if self._matmul_pack_const():
            for parameter in self.runtimes:
                if type(parameter).__name__ == "CRK_TILE_DIMM":
                    temp_str.append(
                        str(("MATMUL_CONST_DIMS", parameter.r_dimm, parameter.c_dimm))
                    )
                if type(parameter).__name__ == "NUM_TILES_IN_BLOCK":
                    temp_str.append(
                        str(("MATMUL_CONST_NTB", parameter.num_tiles_in_block))
                    )

        # Header and source search dirs decide which copy of a given relative
        # include a driver compiles against, so they are compilation inputs.
        # Most of them live in class state (``add_include_dirs`` /
        # ``add_src_include_dirs`` / ``add_helpers_tree``, and the in-tree
        # ``INCLUDES`` built by ``setup_compilation_options``), which
        # ``self.__dict__`` cannot see — so hashing instance fields alone gave
        # two variants the same id while they compiled against different
        # headers. That matters because ``prepare`` does not rebuild in CONSUME
        # mode: it trusts this id to locate the ELF the producer pass built.
        # Order is part of the value: these lists are precedence-ordered, and
        # reordering them changes which header wins.
        # ``INCLUDES`` is the merged view, and only exists once ``setup_build``
        # has run; before that the registered extras live solely in
        # ``EXTRA_INCLUDE_*``. Hash both, so a variant built before the merge
        # and one built after cannot collide.
        #
        # Each group is fenced by a label rather than concatenated, because the
        # *role* of a dir is as much a compilation input as the dir itself. A
        # flat list loses that: the same dir registered with ``prepend=True``
        # and ``prepend=False`` yields the same token sequence while deciding
        # opposite precedence against the in-tree ``helpers/src``. Labels cannot
        # be confused with flags, which all start with ``-I``.
        #
        # The two sides are not symmetric, and it is worth being precise about
        # which mechanism carries which. Header extras are folded into
        # ``INCLUDES`` by ``_apply_extra_includes`` as ``prepend + rest +
        # append``, so once ``setup_build`` has run header role is carried by
        # the *order* of ``INCLUDES`` — and the two header fences below are
        # empty. They are non-empty only before that fold, which is the window
        # where the extras are the sole record of what was registered. Src
        # extras are never folded into a merged list, so for those the fences
        # are the only thing that distinguishes prepend from append.
        header_tokens = self._header_include_tokens()
        header_prepend, header_append = TestConfig._extra_header_include_flag_lists(
            header_tokens
        )
        # Where the toolchain is installed differs between hosts and is not what it is (sfpi.version records
        # that), so the id takes one spelling for its headers: the in-tree one, which keeps those ids.
        # The same goes for where the harness is installed: its own headers are named by their contents.
        stable_ids = {
            TestConfig.sfpi_include_flag(): TestConfig.SFPI_INCLUDE_ID,
            **bundled_include_ids(),
        }
        header_tokens = [stable_ids.get(token, token) for token in header_tokens]
        src_include_prepend, src_include_append = self._extra_src_include_flag_lists()
        search_dirs = [
            "<<headers>>",
            *header_tokens,
            "<<headers-prepend>>",
            *header_prepend,
            "<<headers-append>>",
            *header_append,
            "<<src-prepend>>",
            *src_include_prepend,
            "<<src-append>>",
            *src_include_append,
        ]
        # Which linker scripts a variant links with. Fenced only when a tree is registered, so the ids of
        # every variant that has none stay as they were.
        if TestConfig.EXTRA_LINKER_SCRIPT_DIRS:
            search_dirs += [
                "<<linker-scripts>>",
                *map(str, TestConfig.EXTRA_LINKER_SCRIPT_DIRS),
            ]

        # Process-wide build switches live outside ``self.__dict__``, and CONSUME
        # mode never rebuilds an ELF, so ``variant_id`` must key them explicitly.
        build_modes = [
            (
                "llk-asserts-off"
                if os.environ.get("TT_LLK_DISABLE_ASSERTS") == "1"
                else "llk-asserts-on"
            )
        ]
        # Counters compile every variant differently through counters.h.
        build_modes += (
            [TestConfig._perf_counters_suffix()]
            if TestConfig.ENABLE_PERF_COUNTERS
            else []
        )
        parts = (
            temp_str
            + ["<<search-dirs>>"]
            + search_dirs
            + build_modes
            + ["<<kernel-flags>>"]
            + self.kernel_flags
        )
        self.unshifted_variant_id = sha256(str(" | ".join(parts)).encode()).hexdigest()
        self.variant_id = (
            sha256(
                str(
                    " | ".join(parts + [f"<<code-shift>>{TestConfig.CODE_SHIFT}"])
                ).encode()
            ).hexdigest()
            if TestConfig.CODE_SHIFT
            else self.unshifted_variant_id
        )
        if TestConfig.HASH_ONLY:
            TestConfig.HASHED_VARIANT_IDS.append(self.variant_id)

    def resolve_shared_compile_options(self) -> tuple[str, str, str]:
        """Flags for brisc/coverage. Process-wide ``INCLUDES`` only.

        Shared artefacts are keyed by ``SHARED_DIR`` / ``.shared_complete``,
        not ``variant_id``. Per-variant ``include_dirs`` must not leak in.
        """
        return self._compose_compile_options(list(TestConfig.INCLUDES))

    def _header_include_tokens(self) -> List[str]:
        """Header ``-I`` tokens this variant compiles with, in search order.

        Per-variant dirs first, then the process-wide ``INCLUDES``.

        ``generate_variant_hash`` reads the same helper on purpose. The variant
        id has to describe what actually reaches the compiler, so if these two
        ever disagree the cache key stops matching the binary — which is silent,
        because ``prepare`` does not rebuild in CONSUME mode. Keep them sharing
        one definition rather than two copies of the expression.
        """
        return TestConfig._as_include_flags(self.include_dirs) + list(
            TestConfig.INCLUDES
        )

    def resolve_compile_options(self) -> tuple[str, str, str]:
        return self._compose_compile_options(self._header_include_tokens())

    def _compose_compile_options(self, include_tokens: list) -> tuple[str, str, str]:
        if (
            TestConfig.OPTIONS_COMPILE is not None
            and TestConfig.MEMORY_LAYOUT_LD_SCRIPT is not None
            and TestConfig.NON_COVERAGE_OPTIONS_COMPILE is not None
        ):
            return (
                TestConfig.OPTIONS_COMPILE,
                MEMORY_LAYOUT_LD_SCRIPT,
                NON_COVERAGE_OPTIONS_COMPILE,
            )

        MEMORY_LAYOUT_LD_SCRIPT = str(
            TestConfig.linker_script(f"memory.{TestConfig.ARCH.value}.ld")
        )
        include_flags = " ".join(shlex.quote(flag) for flag in include_tokens)
        OPTIONS_COMPILE = f"{include_flags} {TestConfig.INITIAL_OPTIONS_COMPILE} "

        OPTIONS_COMPILE += (
            "-DLLK_BOOT_MODE_TRISC "
            if TestConfig.CHIP_ARCH == ChipArchitecture.QUASAR
            else "-DLLK_BOOT_MODE_BRISC "
        )
        # The Blackhole tests track the contents of the replay buffer (ckernel.h LLK_PACK_REPLAY_WRITTEN, read by pack_harness_blocks.h).
        if TestConfig.CHIP_ARCH == ChipArchitecture.BLACKHOLE:
            OPTIONS_COMPILE += "-DLLK_PACK_REPLAY_TRACK "
        # ttsim doesn't model every register the harness uses (tests/TTSIM.md); the RTL emulator does.
        if TestConfig.runs_on_ttsim():
            OPTIONS_COMPILE += "-DTT_METAL_TTSIM "

        NON_COVERAGE_OPTIONS_COMPILE = OPTIONS_COMPILE

        if self.coverage_build == CoverageBuild.Yes:
            NON_COVERAGE_OPTIONS_COMPILE = OPTIONS_COMPILE
            OPTIONS_COMPILE += (
                "-fprofile-arcs -ftest-coverage -fprofile-info-section -DCOVERAGE "
            )
            MEMORY_LAYOUT_LD_SCRIPT = str(
                TestConfig.linker_script(f"memory.{TestConfig.ARCH.value}.debug.ld")
            )

        if self.profiler_build == ProfilerBuild.Yes:
            OPTIONS_COMPILE += "-DLLK_PROFILER "
            # Marker ids hash __FILE__; strip the checkout and build locations so they do not depend on them.
            # The build root last: it can sit inside the checkout and the last matching map wins.
            for tag in ("<llk>", "<artefacts>"):
                for root in self.path_roots()[tag]:
                    OPTIONS_COMPILE += f"{shlex.quote(f'-fmacro-prefix-map={root}/=')} "

        if os.environ.get("TT_METAL_DISABLE_SFPLOADMACRO") == "1":
            OPTIONS_COMPILE += "-DDISABLE_SFPLOADMACRO "

        # Extra -D flags for every kernel part, e.g. LLK_EXTRA_DEFINES="INP_FLOAT32" to build
        # the ttnn float32-input arm of kernels that branch on it.
        for define in os.environ.get("LLK_EXTRA_DEFINES", "").split(","):
            if define.strip():
                OPTIONS_COMPILE += f"-D{define.strip()} "

        if TestConfig.gathering_build():
            # Every RISC, the shared firmware included, so boot.h leaves gathering on everywhere.
            gathering_options = "-DENABLE_GATHERING "
            if TestConfig.CHIP_ARCH == ChipArchitecture.BLACKHOLE:
                # As tt-metal's JIT build does on Blackhole only: the compiler's own replay
                # optimisation turns unrolled SFPU loops into records it never brackets.
                gathering_options += "-mno-tt-tensix-optimize-replay "
            OPTIONS_COMPILE += gathering_options
            NON_COVERAGE_OPTIONS_COMPILE += gathering_options

        return (OPTIONS_COMPILE, MEMORY_LAYOUT_LD_SCRIPT, NON_COVERAGE_OPTIONS_COMPILE)

    def build_shared_artefacts(self):
        if TestConfig.SHARED_ARTEFACTS_AVAILABLE:
            return

        shared_obj_dir = TestConfig.SHARED_OBJ_DIR
        shared_elf_dir = TestConfig.SHARED_ELF_DIR
        lock_file = shared_obj_dir.parent / "build.lock"

        done_marker = shared_obj_dir / ".shared_complete"

        # Fast path: if shared artefacts are already built
        if done_marker.exists():
            TestConfig.SHARED_ARTEFACTS_AVAILABLE = True
            return

        # Acquire lock for building shared artefacts
        lock = FileLock(lock_file)

        with lock:
            # Check again inside lock
            if done_marker.exists():
                TestConfig.SHARED_ARTEFACTS_AVAILABLE = True
                return

            _, local_memory_layout_ld, local_non_coverage = (
                self.resolve_shared_compile_options()
            )

            if TestConfig.WITH_COVERAGE:
                compile_command = TestConfig._argv(  # coverage.o : coverage.cpp
                    [TestConfig.GXX],
                    TestConfig.ARCH_NON_COMPUTE,
                    TestConfig.OPTIONS_ALL,
                    local_non_coverage,
                    "-fno-strict-aliasing -c",
                    [
                        "-o",
                        shared_obj_dir / "coverage.o",
                        TestConfig.RISCV_SOURCES / "coverage.cpp",
                    ],
                )
                logger.trace(compile_command)
                run_shell_command(compile_command, TestConfig.TESTS_WORKING_DIR)

            if TestConfig.CHIP_ARCH != ChipArchitecture.QUASAR:
                # Only counters on compiles counter code into BRISC (counters.h).
                perf_cnt_flag = ""
                if TestConfig.ENABLE_PERF_COUNTERS:
                    perf_cnt_flag = f"-DPERF_COUNTERS_COMPILED -DLLK_PERF_L1_MUX_GROUP={TestConfig.PERF_L1_MUX_GROUP} "
                    perf_cnt_flag += TestConfig.perf_tile_counter_flags()
                compile_command = TestConfig._argv(  # brisc.elf : brisc.cpp
                    [TestConfig.GXX],
                    TestConfig.ARCH_NON_COMPUTE,
                    TestConfig.OPTIONS_ALL,
                    TestConfig.OPTIONS_LINK,
                    local_non_coverage,
                    "-DCOVERAGE" if TestConfig.WITH_COVERAGE else "",
                    perf_cnt_flag,
                    [
                        f"-T{local_memory_layout_ld}",
                        f'-T{TestConfig.linker_script("brisc.ld")}',
                        f'-T{TestConfig.linker_script("sections.ld")}',
                        "-o",
                        shared_elf_dir / "brisc.elf",
                        TestConfig.RISCV_SOURCES / "brisc.cpp",
                    ],
                )
                logger.trace(compile_command)
                run_shell_command(compile_command, TestConfig.TESTS_WORKING_DIR)

            # Mark shared artefacts as complete
            done_marker.touch()
            TestConfig.SHARED_ARTEFACTS_AVAILABLE = True

    def generate_compile_time_data_formats(self) -> list[str]:
        header_content: list[str] = [
            "// Data formats inferred by Python inference model"
        ]

        # Fused Test L1 to L1 : Input of first run is used as input for the second run ...
        # Not fusing: single L1-to-L1 iteration, so we retrieve one format configuration
        # L1_to_L1_iterations is the number of times we perform llk operations from L1 input tensor to L1 output tensor
        # If L1_to_L1_ITERATIONS is 1, we take input tensor from L1 -> unpack -> math -> pack -> L1
        # If L1_to_L1_ITERATIONS is greater than 1, we perform multiple iterations of unpack -> math -> pack, by taking results tensor in L1 to be input tensor of next iteration
        if self.L1_to_L1_iterations > 1:
            # Generate format data as arrays that params.h can use to construct FormatConfig objects
            header_content.extend(
                [
                    "// Format data for multiple L1-to-L1 iterations",
                    f"constexpr std::uint32_t L1_to_L1_ITERATIONS = {self.L1_to_L1_iterations};",
                    "#define FUSED_MULTIPLE_RUNS true",
                ]
            )

            # Create array of format configurations for multiple L1-to-L1 iterations
            unpack_a_in_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.unpack_A_src.name})"
                for fmt in self.formats_config
            ]
            unpack_b_in_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.unpack_B_src.name})"
                for fmt in self.formats_config
            ]
            unpack_a_out_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.unpack_A_dst.name})"
                for fmt in self.formats_config
            ]
            unpack_b_out_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.unpack_B_dst.name})"
                for fmt in self.formats_config
            ]
            unpack_s_in_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.unpack_S_src.name})"
                for fmt in self.formats_config
            ]
            unpack_s_out_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.unpack_S_dst.name})"
                for fmt in self.formats_config
            ]
            math_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.math.name})"
                for fmt in self.formats_config
            ]
            sfpu_src_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.sfpu_src.name})"
                for fmt in self.formats_config
            ]
            sfpu_dst_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.sfpu_dst.name})"
                for fmt in self.formats_config
            ]
            pack_in_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.pack_src.name})"
                for fmt in self.formats_config
            ]
            pack_out_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.pack_dst.name})"
                for fmt in self.formats_config
            ]
            pack_s_in_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.pack_S_src.name})"
                for fmt in self.formats_config
            ]
            pack_s_out_values = [
                f"ckernel::to_underlying(DataFormat::{fmt.pack_S_dst.name})"
                for fmt in self.formats_config
            ]

            header_content.extend(
                [
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> UNPACK_A_IN_LIST = {{{', '.join(unpack_a_in_values)}}};",
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> UNPACK_B_IN_LIST = {{{', '.join(unpack_b_in_values)}}};",
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> UNPACK_S_IN_LIST = {{{', '.join(unpack_s_in_values)}}};",
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> UNPACK_A_OUT_LIST = {{{', '.join(unpack_a_out_values)}}};",
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> UNPACK_B_OUT_LIST = {{{', '.join(unpack_b_out_values)}}};",
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> UNPACK_S_OUT_LIST = {{{', '.join(unpack_s_out_values)}}};",
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> MATH_FORMAT_LIST = {{{', '.join(math_values)}}};",
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> SFPU_IN_LIST = {{{', '.join(sfpu_src_values)}}};",
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> SFPU_OUT_LIST = {{{', '.join(sfpu_dst_values)}}};",
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> PACK_IN_LIST = {{{', '.join(pack_in_values)}}};",
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> PACK_OUT_LIST = {{{', '.join(pack_out_values)}}};",
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> PACK_S_IN_LIST = {{{', '.join(pack_s_in_values)}}};",
                    f"constexpr std::array<std::underlying_type_t<DataFormat>, L1_to_L1_ITERATIONS> PACK_S_OUT_LIST = {{{', '.join(pack_s_out_values)}}};",
                    "constexpr std::array<FormatConfig, L1_to_L1_ITERATIONS> formats_array = {",
                    "{FormatConfig(UNPACK_A_IN_LIST[0], UNPACK_B_IN_LIST[0], UNPACK_S_IN_LIST[0], UNPACK_A_OUT_LIST[0], UNPACK_B_OUT_LIST[0], UNPACK_S_OUT_LIST[0], MATH_FORMAT_LIST[0], SFPU_IN_LIST[0], SFPU_OUT_LIST[0], PACK_IN_LIST[0], PACK_OUT_LIST[0], PACK_S_IN_LIST[0], PACK_S_OUT_LIST[0]),",
                    "FormatConfig(",
                    "UNPACK_A_IN_LIST[1], UNPACK_B_IN_LIST[1], UNPACK_S_IN_LIST[1], UNPACK_A_OUT_LIST[1], UNPACK_B_OUT_LIST[1], UNPACK_S_OUT_LIST[1], MATH_FORMAT_LIST[1], SFPU_IN_LIST[1], SFPU_OUT_LIST[1], PACK_IN_LIST[1], PACK_OUT_LIST[1], PACK_S_IN_LIST[1], PACK_S_OUT_LIST[1])}};",
                ]
            )

        else:
            # Single iteration - use simple format inference
            # Generate format data as individual constants for single iteration
            formats_config = self.formats_config[0]
            header_content.extend(
                [
                    "// Format data for single L1-to-L1 iteration",
                    f"constexpr auto UNPACK_A_IN = ckernel::to_underlying(DataFormat::{formats_config.unpack_A_src.name});",
                    f"constexpr auto UNPACK_B_IN = ckernel::to_underlying(DataFormat::{formats_config.unpack_B_src.name});",
                    f"constexpr auto UNPACK_S_IN = ckernel::to_underlying(DataFormat::{formats_config.unpack_S_src.name});",
                    f"constexpr auto UNPACK_A_OUT = ckernel::to_underlying(DataFormat::{formats_config.unpack_A_dst.name});",
                    f"constexpr auto UNPACK_B_OUT = ckernel::to_underlying(DataFormat::{formats_config.unpack_B_dst.name});",
                    f"constexpr auto UNPACK_S_OUT = ckernel::to_underlying(DataFormat::{formats_config.unpack_S_dst.name});",
                    f"constexpr auto MATH_FORMAT = ckernel::to_underlying(DataFormat::{formats_config.math.name});",
                    f"constexpr auto SFPU_IN = ckernel::to_underlying(DataFormat::{formats_config.sfpu_src.name});",
                    f"constexpr auto SFPU_OUT = ckernel::to_underlying(DataFormat::{formats_config.sfpu_dst.name});",
                    f"constexpr auto PACK_IN = ckernel::to_underlying(DataFormat::{formats_config.pack_src.name});",
                    f"constexpr auto PACK_OUT = ckernel::to_underlying(DataFormat::{formats_config.pack_dst.name});",
                    f"constexpr auto PACK_S_IN = ckernel::to_underlying(DataFormat::{formats_config.pack_S_src.name});",
                    f"constexpr auto PACK_S_OUT = ckernel::to_underlying(DataFormat::{formats_config.pack_S_dst.name});",
                    "constexpr FormatConfig formats = FormatConfig(UNPACK_A_IN, UNPACK_B_IN, UNPACK_S_IN, UNPACK_A_OUT, UNPACK_B_OUT, UNPACK_S_OUT, MATH_FORMAT, SFPU_IN, SFPU_OUT, PACK_IN, PACK_OUT, PACK_S_IN, PACK_S_OUT);",
                ]
            )

        return header_content

    def generate_build_header(self) -> str:
        if TestConfig.ARCH == ChipArchitecture.QUASAR:
            sfpu_types_include = ""
        else:
            sfpu_types_include = '#include "llk_sfpu_types.h"'

        header_content: list[str] = [
            "// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC",
            "//",
            "// SPDX-License-Identifier: Apache-2.0",
            "// AUTO-GENERATED CONFIGURATION HEADER. DO NOT EDIT MANUALLY!",
            "",
            "#pragma once",
            "",
            "#include <array>",
            "#include <type_traits>",
            "",
            '#include "operand.h"',
            '#include "llk_defs.h"',
            f"{sfpu_types_include}",
            (
                # perf.h provides PerfRunType (needed for the PERF_RUN_TYPE declaration below).
                # Test sources that use MEASURE_PERF_COUNTERS get counters.h via params.h.
                '#include "perf.h"'
                if TestConfig.CHIP_ARCH != ChipArchitecture.QUASAR
                else ""
            ),
            '#include "tensix_types.h"',
            "#define RUNTIME_PARAMETERS  [[maybe_unused]] const struct RuntimeParams&",
            f"constexpr bool l1_acc_en = {self.l1_acc.value};",
            f"constexpr bool unpack_to_dest = {str(self.unpack_to_dest).lower()};",
        ] + (
            FORMATS_CONFIG_STRUCT_COMPILETIME
            if self.compile_time_formats
            else FORMATS_CONFIG_STRUCT_RUNTIME
        )

        if self.formats_config is None:
            header_content.append(
                f"constexpr bool is_fp32_dest_acc_en = {self.dest_acc.cpp_enum_value};"
            )
        else:
            header_content.append(
                f"constexpr bool is_fp32_dest_acc_en = {self.dest_acc.cpp_enum_value};"
            )

        if TestConfig.SPEED_OF_LIGHT:
            header_content.extend(
                [
                    f"constexpr std::uint32_t TILE_SIZE_PACK = {self.pack_size};",
                    f"constexpr std::uint32_t TILE_SIZE_UNPACK_A = {self.unpack_size_a};",
                    f"constexpr std::uint32_t TILE_SIZE_UNPACK_B = {self.unpack_size_b};",
                ]
            )

            if self.variant_stimuli:
                header_content.extend(
                    self.variant_stimuli.generate_stimuli_header_addresses()
                )

        for parameter in self.templates:
            header_content.append(parameter.convert_to_cpp())
        # the matmul tile dims also as compile-time constants, for the pack thread (ttnn passes pack_block a constant count)
        if self._matmul_pack_const():
            header_content.append("#define MATMUL_PACK_CONST 1")
            for parameter in self.runtimes:
                if type(parameter).__name__ == "CRK_TILE_DIMM":
                    header_content.append(
                        f"#define MATMUL_CONST_DIMS\nconstexpr std::uint32_t MATMUL_CONST_RT = {parameter.r_dimm}, MATMUL_CONST_CT = {parameter.c_dimm};"
                    )
                if type(parameter).__name__ == "NUM_TILES_IN_BLOCK":
                    header_content.append(
                        f"constexpr std::uint32_t MATMUL_CONST_NTB = {parameter.num_tiles_in_block};"
                    )

        if self.compile_time_formats:
            header_content.extend(self.generate_compile_time_data_formats())

        if TestConfig.SPEED_OF_LIGHT:
            header_content.append("struct RuntimeParams {};")
        else:
            header_content.extend(self.runtime_arguments_struct)

        return "\n".join(header_content)

    @staticmethod
    def get_elf_text_size(elf_path: Path) -> int:
        """Returns the text section size (code+rodata) of an ELF in bytes."""
        result = subprocess.run(
            [TestConfig.ELF_SIZE, str(elf_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"riscv-tt-elf-size failed on {elf_path}:\n{result.stderr}"
            )
        # BSD format: header line + data line
        #    text    data     bss     dec     hex filename
        #    4096      32       0    4128    1020 unpack.elf
        lines = result.stdout.strip().splitlines()
        if len(lines) < 2:
            raise RuntimeError(
                f"Unexpected riscv-tt-elf-size output for {elf_path}:\n{result.stdout}"
            )
        try:
            return int(lines[1].split()[0])
        except (IndexError, ValueError) as e:
            raise RuntimeError(
                f"Failed to parse text size from riscv-tt-elf-size output for {elf_path}:\n{result.stdout}"
            ) from e

    def _compile_kernel_part(self, name, compile_command, source):
        cache = os.environ.get("LLK_OBJ_CACHE")
        if not cache:
            if os.environ.get("LLK_TRISC_REUSE", "1") not in ("0", "1", "check"):
                raise ValueError("LLK_TRISC_REUSE must be 0, 1 or check")
            if (
                TestConfig.BUILD_MODE in (BuildMode.PRODUCE, BuildMode.DEFAULT)
                and self.coverage_build == CoverageBuild.No
                and "-save-temps=obj" not in TestConfig.OPTIONS_ALL
                and os.environ.get("LLK_TRISC_REUSE") != "0"
            ):
                self._compile_kernel_part_once(compile_command, source)
            else:
                run_shell_command(compile_command, TestConfig.TESTS_WORKING_DIR, source)
            return
        head = compile_command[: compile_command.index("-x")]
        root = str(TestConfig.ARTEFACTS_DIR)
        key = [
            token.replace(root, "<artefacts>").replace(
                self.variant_id, self.unshifted_variant_id
            )
            for token in head
            if not token.startswith(CODE_SHIFT_FLAG)
        ]
        digest = sha256((json.dumps(key) + source).encode()).hexdigest()[:32]
        obj = Path(cache) / f"{digest}.o"
        if not obj.exists():
            obj.parent.mkdir(parents=True, exist_ok=True)
            partial = obj.with_suffix(f".{os.getpid()}.tmp")
            run_shell_command(
                head + ["-c", "-x", "c++", "-", "-o", str(partial)],
                TestConfig.TESTS_WORKING_DIR,
                source,
            )
            os.replace(partial, obj)
        run_shell_command(
            head + [str(obj), "-lc", "-lgcc", "-o", compile_command[-1]],
            TestConfig.TESTS_WORKING_DIR,
        )

    @staticmethod
    def _declared_name(statement):
        match = re.fullmatch(
            r"\s*(?:(?:static|inline)\s+)*constexpr\s+[\w:]+(?:\s*<[\w:\s,<>]*>)?"
            r"[\s*&]+(\w+)\s*(=.*|\{.*\})\s*;\s*",
            statement,
            re.S,
        )
        if not match or re.search(
            r"\b(?:struct|class|union|enum|operator)\b|//|/\*|\*/|%:|[\"'\\#]",
            statement,
        ):
            return None
        depth, value = 0, match[2]
        for i, char in enumerate(value):
            depth += (char in "([{") - (char in ")]}")
            if depth < 0 or depth == 0 and char in ",;":
                return None
            if depth == 0 and value[0] == "{" and i < len(value) - 1:
                return None
        return match[1] if depth == 0 else None

    def _compile_kernel_part_once(self, compile_command, source):
        """Compile a TRISC, or copy an identical ELF another variant already built.

        A build.h statement that is exactly one constexpr declaration cannot change the
        preprocessed unit, so it changes the ELF only if the TRISC reaches its name. The key
        is the command, the source, the files the compile reads, every other build.h
        statement in order, and the constexpr statements whose names the TRISC reaches.
        Reached names come from the `-E -dD` unit outside build.h, followed through macros.
        Anything the split cannot attribute to one name stays in the key. A failed `-E`
        falls back to a plain compile.

        Headers reached through `-I` are not in the key. This is safe only because the
        artefacts directory is cleared at session start. A copied ELF keeps the debug info
        of the variant that built it, so with `-g` its bytes depend on build order. A
        build.h error in a constant no TRISC reaches is not reported. Set
        LLK_TRISC_REUSE=0 to compile every variant, or LLK_TRISC_REUSE=check to compile
        every variant and fail when its stripped ELF differs from the one reuse gives.
        """
        variant_dir = TestConfig.ARTEFACTS_DIR / self.test_name / self.variant_id
        command = [
            compile_command[0],
            f"-ffile-prefix-map={variant_dir}=build",
            *compile_command[1:],
        ]
        cwd = TestConfig.TESTS_WORKING_DIR
        build_h = variant_dir / "build.h"
        if not build_h.exists():
            run_shell_command(command, cwd, source)
            return
        header = build_h.read_text()
        constants, statement, depth = [], "", 0
        for line in header.replace("\\\n", " ").splitlines():
            if not re.search("[\"']", line):
                line = line.split("//")[0]
            if line.lstrip().startswith(("#", "%:")) and not statement.strip():
                constants.append((None, line + "\n"))
                continue
            statement += line + "\n"
            depth += sum(map(line.count, "([{")) - sum(map(line.count, ")]}"))
            if depth == 0 and line.rstrip().endswith(";"):
                constants.append((self._declared_name(statement), statement))
                statement = ""
        constants.append((None, statement))
        fixed = json.dumps(
            [token.replace(str(variant_dir), "") for token in command[:-1]]
        )
        fixed += source + "".join(text for name, text in constants if name is None)
        for path in sorted(variant_dir.rglob("*")):
            if path.is_file() and path != build_h:
                if Path(command[-1]).parent not in path.parents:
                    fixed += f"{path.relative_to(variant_dir)} {sha256(path.read_bytes()).hexdigest()}"
        includes = re.findall(r'#include\s*[<"](.+?)[>"]', source)
        for token in [*command[1:-1], *includes]:
            for path in (Path(cwd, token), Path(cwd, token[2:])):
                with contextlib.suppress(OSError):
                    fixed += f"{path} {sha256(path.read_bytes()).hexdigest()}"
        trisc_dir = TestConfig.ARTEFACTS_DIR / "trisc"
        trisc_dir.mkdir(exist_ok=True)
        names_file = trisc_dir / f"{sha256(fixed.encode()).hexdigest()}.names"
        with FileLock(f"{names_file}.lock"):
            if not names_file.exists():
                unit = subprocess.run(
                    command[: command.index("-x")] + ["-E", "-dD", "-x", "c++", "-"],
                    cwd=cwd,
                    input=source,
                    capture_output=True,
                    text=True,
                )
                if unit.returncode:
                    run_shell_command(command, cwd, source)
                    return
                rest, macros, in_build_h, visible = [], {}, False, 0
                for line in unit.stdout.splitlines():
                    if line.startswith("# "):
                        in_build_h = f'"{build_h}"' in line
                    elif line.startswith("#define "):
                        name, body = re.match(r"#define (\w+)(.*)", line).groups()
                        words = re.findall(r"\w+|##", body)
                        if sum(map(body.count, "([{")) != sum(map(body.count, ")]}")):
                            words.append("##")
                        macros[name] = " ".join([macros.get(name, ""), *words])
                    elif in_build_h:
                        visible = len(macros)
                    else:
                        rest.append(line)
                names = sorted(set(re.findall(r"\w+", "\n".join(rest))))
                macros = dict(list(macros.items())[:visible])
                partial = Path(f"{names_file}.tmp")
                partial.write_text(json.dumps([names, macros]))
                os.replace(partial, names_file)
        names, macros = json.loads(names_file.read_text())
        names = set(names)
        words = [set(re.findall(r"\w+", text)) for _, text in constants]
        todo = [words[i] for i, (name, _) in enumerate(constants) if name is None]
        kept, seen = set(), set()
        while todo:
            for word in todo.pop() - seen:
                seen.add(word)
                names.add(word)
                body = macros.get(word, "").split()
                if "##" in body:
                    names.update(name for name, _ in constants if name)
                todo.append(set(body))
            for i, (name, _) in enumerate(constants):
                if name and i not in kept:
                    if name in names or words[i] & macros.keys():
                        kept.add(i)
                        todo.append(words[i])
        literal = any(
            re.search(r"""["']|/\*|\*/""", text)
            for _, text in constants
            if not text.lstrip().startswith(("#", "%:"))
        )
        lines = {"__LINE__", "__COUNTER__", "__builtin_LINE"} & seen.union(*words)
        if 'R"' in header or "\\\n" in header or literal or lines:
            fixed += header
        fixed += "".join(
            t if not n or i in kept else "\n" * t.count("\n")
            for i, (n, t) in enumerate(constants)
        )
        built = trisc_dir / f"{sha256(fixed.encode()).hexdigest()}.elf"
        check = os.environ.get("LLK_TRISC_REUSE") == "check"
        if check:
            run_shell_command(command, cwd, source)
        with FileLock(f"{built}.lock"):
            if built.exists() and check:
                stripped = []
                for elf, suffix in ((built, ".reused"), (command[-1], ".built")):
                    out = built.with_suffix(suffix)
                    run_shell_command(
                        [TestConfig.OBJCOPY, "--strip-debug", str(elf), str(out)], cwd
                    )
                    stripped.append(out.read_bytes())
                if stripped[0] != stripped[1]:
                    raise RuntimeError(
                        f"LLK_TRISC_REUSE=check: {command[-1]} differs from the ELF reuse gives"
                    )
                return
            if built.exists():
                shutil.copyfile(built, command[-1])
                return
            if not check:
                run_shell_command(command, cwd, source)
            partial = Path(f"{built}.tmp")
            shutil.copyfile(command[-1], partial)
            os.replace(partial, built)

    # Precompiled helpers/include/trisc_pch.h per TRISC flag set (key: flags + umbrella text), shared across variants.
    _TRISC_PCH: ClassVar[dict] = {}

    @staticmethod
    def _trisc_pch_enabled() -> bool:
        """Blackhole only (the other arches have no HAL to precompile); LLK_TRISC_PCH=0 turns it off."""
        return (
            TestConfig.CHIP_ARCH == ChipArchitecture.BLACKHOLE
            and os.environ.get("LLK_TRISC_PCH") != "0"
        )

    @staticmethod
    def _trisc_pch(flags: list) -> tuple[str, frozenset] | None:
        """Precompile helpers/include/trisc_pch.h with ``flags``: (header to -include, macros its headers tested while
        undefined), or None when there is no PCH.

        Built once per flag set under a file lock, so variants and xdist workers share it. GCC checks a PCH's flags
        when it loads it, not the headers it was built from, so the PCH is reused only while every header it read is
        unchanged. A failed build logs a warning and the TRISCs parse the headers as before.
        """
        if not TestConfig._trisc_pch_enabled():
            return None
        umbrella = TestConfig.HELPERS / "include" / "trisc_pch.h"
        key = sha256(
            (json.dumps([str(flag) for flag in flags]) + umbrella.read_text()).encode()
        ).hexdigest()[:32]
        if key in TestConfig._TRISC_PCH:
            return TestConfig._TRISC_PCH[key]
        pch_dir = TestConfig.ARTEFACTS_DIR / "trisc_pch" / key
        pch_dir.mkdir(parents=True, exist_ok=True)
        header = pch_dir / umbrella.name
        gch = Path(f"{header}.gch")
        hashes = Path(f"{gch}.hashes.json")
        macros = Path(f"{gch}.macros")
        result = None
        with FileLock(f"{pch_dir}.lock"):
            try:
                if not TestConfig._trisc_pch_current(gch, hashes, macros):
                    TestConfig._build_trisc_pch(
                        flags, umbrella, header, gch, hashes, macros
                    )
                result = (str(header), frozenset(macros.read_text().split()))
            except (OSError, RuntimeError) as error:
                logger.warning(
                    "TRISCs compile without the precompiled header: {}", error
                )
        TestConfig._TRISC_PCH[key] = result
        return result

    @staticmethod
    def _trisc_pch_current(gch: Path, hashes: Path, macros: Path) -> bool:
        if not (gch.exists() and hashes.exists() and macros.exists()):
            return False
        recorded = json.loads(hashes.read_text())
        return bool(recorded) and all(
            Path(path).is_file()
            and sha256(Path(path).read_bytes()).hexdigest() == digest
            for path, digest in recorded.items()
        )

    @staticmethod
    def _build_trisc_pch(
        flags: list, umbrella: Path, header: Path, gch: Path, hashes: Path, macros: Path
    ):
        cwd = TestConfig.TESTS_WORKING_DIR
        shutil.copyfile(umbrella, header)
        compile_header = [TestConfig.GXX, *flags, "-x", "c++-header", str(header)]
        # A source that defines one of these macros after the PCH is loaded would not see the headers it expects.
        preprocessed = Path(f"{gch}.{os.getpid()}.ii")
        # -w: as the main file of a preprocess-only run, the header's #pragma once is a warning, which -Werror would fail.
        run_shell_command(
            [*compile_header, "-E", "-dU", "-w", "-o", str(preprocessed)], cwd
        )
        tested = sorted(
            {
                name
                for name in re.findall(r"^#undef (\w+)", preprocessed.read_text(), re.M)
                if not name.startswith("_")
            }
        )
        preprocessed.unlink()
        depfile = Path(f"{gch}.{os.getpid()}.d")
        partial = Path(f"{gch}.{os.getpid()}.tmp")
        run_shell_command(
            [
                *compile_header,
                "-MD",
                "-MF",
                str(depfile),
                "-MT",
                "pch",
                "-o",
                str(partial),
            ],
            cwd,
        )
        read = depfile.read_text().replace("\\\n", " ").split(":", 1)[1].split()
        depfile.unlink()
        recorded = {
            str((cwd / path).resolve()): sha256((cwd / path).read_bytes()).hexdigest()
            for path in read
        }
        Path(f"{macros}.tmp").write_text("\n".join(tested) + "\n")
        Path(f"{hashes}.tmp").write_text(json.dumps(recorded))
        os.replace(f"{macros}.tmp", macros)
        os.replace(partial, gch)
        os.replace(f"{hashes}.tmp", hashes)

    def _trisc_pch_args(self, flags: list, build_h: Path) -> list:
        """``-include`` arguments for the TRISC PCH, or none if there is no PCH or this variant's source or build.h
        defines a macro its headers test."""
        pch = TestConfig._trisc_pch(flags)
        if pch is None:
            return []
        header, tested = pch
        source = Path(str(self.test_source_path or self.test_name))
        if not source.is_absolute():
            source = TestConfig.TESTS_WORKING_DIR / source
        texts = [path.read_text() for path in (source, build_h) if path.is_file()]
        defined = set(re.findall(r"^\s*#\s*define\s+(\w+)", "\n".join(texts), re.M))
        if defined & tested:
            logger.debug(
                "{} compiles without the TRISC PCH: it defines {}",
                source.name,
                sorted(defined & tested),
            )
            return []
        return ["-include", header]

    def build_elfs(self):
        # Return rather than skip: PerfConfig builds each run config in a loop and must hash them all.
        if TestConfig.HASH_ONLY:
            return

        VARIANT_DIR = TestConfig.ARTEFACTS_DIR / self.test_name / self.variant_id
        if not self.skip_build_header:
            header_content = self.generate_build_header()
        done_marker = VARIANT_DIR / ".build_complete"

        if TestConfig.INFRA_TESTING:
            return

        TestConfig.require_toolchain()
        self.build_shared_artefacts()

        # Fast path: if build is already complete, skip entirely
        if done_marker.exists():
            logger.debug("Build already complete for {}", self.variant_id[:12])
            return

        # Acquire lock for this variant to prevent concurrent builds
        lock_file = TestConfig.SYNC_DIR / f"{self.variant_id}.lock"
        lock = FileLock(lock_file)

        with lock:
            # Check again inside lock in case another process just finished
            if done_marker.exists():
                return

            VARIANT_OBJ_DIR = VARIANT_DIR / "obj"
            VARIANT_ELF_DIR = VARIANT_DIR / "elf"

            create_directories([VARIANT_OBJ_DIR, VARIANT_ELF_DIR])

            local_options_compile, local_memory_layout_ld, _ = (
                self.resolve_compile_options()
            )

            if not self.skip_build_header:
                with open(VARIANT_DIR / "build.h", "w") as f:
                    f.write(header_content)

            # Use correct shared artefact directory based on profiler build
            shared_obj_dir = (
                TestConfig.PROFILER_SHARED_OBJ_DIR
                if self.profiler_build == ProfilerBuild.Yes
                else TestConfig.SHARED_OBJ_DIR
            )

            src_include_prepend, src_include_append = (
                self._extra_src_include_flag_lists()
            )

            def build_kernel_part(name: str):
                # COMPILE_FOR_TRISC is the single source of truth for the compute thread id on every
                # arch (unpack=0/math=1/pack=2/sfpu=3). Quasar also gets -DLLK_TRISC_<NAME> below, but the
                # LLK headers now require COMPILE_FOR_TRISC (see ckernel_addrmod.h), so pass it for Quasar too.
                optional_kernel_flags = "-DCOMPILE_FOR_TRISC=" + str(
                    TestConfig.KERNEL_COMPONENTS.index(name)
                )

                if not self.compile_time_formats:
                    optional_kernel_flags += " -DRUNTIME_FORMATS"

                # As the JIT's descriptors, the pack thread knows whether an operand unpacks to DEST.
                if name == "pack":
                    optional_kernel_flags += (
                        f" -DLLK_UNPACK_TO_DEST_ANY={int(bool(self.unpack_to_dest))}"
                    )

                # Only TRISC0 has the vector unit on Quasar. The flag is after
                # ARCH_COMPUTE so it overrides the march implied by -mcpu.
                if self.requires_vector_ext and name == "unpack":
                    optional_kernel_flags += f" {TestConfig.QUASAR_VECTOR_MCPU}"

                # Only counters on compiles counter code, with its L1 selection (mux group on tt-1xx, l1_client
                # event on Quasar); counters off keeps each zone's rendezvous alone (counters.h).
                if TestConfig.ENABLE_PERF_COUNTERS:
                    optional_kernel_flags += " -DPERF_COUNTERS_COMPILED"
                    optional_kernel_flags += TestConfig.perf_riscv_flags()
                    if TestConfig.CHIP_ARCH == ChipArchitecture.QUASAR:
                        optional_kernel_flags += (
                            f" -DLLK_PERF_L1_CLIENT_SEL={TestConfig.PERF_L1_CLIENT_SEL}"
                        )
                    else:
                        optional_kernel_flags += (
                            f" -DLLK_PERF_L1_MUX_GROUP={TestConfig.PERF_L1_MUX_GROUP}"
                        )

                coverage_args = (
                    [
                        "-Wl,--start-group",
                        str(shared_obj_dir / "coverage.o"),
                        "-lgcov",
                        "-Wl,--end-group",
                    ]
                    if self.coverage_build == CoverageBuild.Yes
                    else []
                )
                trisc_define = "ISOLATE_SFPU" if name == "sfpu" else name.upper()
                device_print_flags = ""
                if TestConfig.DEVICE_PRINT_ENABLED or self.requires_device_print:
                    risc_id, _ = TestConfig.RISC_INFO[name]
                    # Quasar: kernel addresses the buffer through the uncached alias
                    # (see device_print.h:get_lock_atomic).
                    kernel_buffer_base = TestConfig.DEVICE_PRINT_BUFFER_BASE + (
                        0x400000 if TestConfig.ARCH == ChipArchitecture.QUASAR else 0
                    )
                    device_print_flags = (
                        "-DDEBUG_PRINT_ENABLED "
                        f"-DLLK_DEVICE_PRINT_BUFFER_BASE={kernel_buffer_base:#x} "
                        f"-DLLK_RUNTIME_ARGS_START={TestConfig.DEVICE_PRINT_RUNTIME_ARGS_START:#x} "
                        f"-DDEVICE_PRINT_BUFFER_SIZE={TestConfig.DEVICE_PRINT_BUFFER_SIZE} "
                        f"-DDEVICE_PRINT_BUFFER_SIZE2={TestConfig.DEVICE_PRINT_BUFFER_SIZE2} "
                        f"-DPROCESSOR_INDEX={risc_id} "
                    )
                # The PCH is built with the compile flags of this TRISC minus the variant's own directory, so that
                # every variant with the same flags shares it.
                pch_args = (
                    self._trisc_pch_args(
                        TestConfig._argv(
                            TestConfig.ARCH_COMPUTE,
                            TestConfig.OPTIONS_ALL,
                            [f"-I{TestConfig.TESTS_WORKING_DIR}"],
                            src_include_prepend,
                            [f"-I{TestConfig.RISCV_SOURCES}"],
                            src_include_append,
                            local_options_compile,
                            optional_kernel_flags,
                            f"-DLLK_TRISC_{trisc_define}",
                            device_print_flags,
                        ),
                        VARIANT_DIR / "build.h",
                    )
                    if TestConfig._trisc_pch_enabled()
                    else []
                )
                compile_command = TestConfig._argv(
                    [TestConfig.GXX],
                    pch_args,
                    TestConfig.ARCH_COMPUTE,
                    TestConfig.OPTIONS_ALL,
                    [f"-I{TestConfig.TESTS_WORKING_DIR}"],
                    src_include_prepend,
                    [f"-I{TestConfig.RISCV_SOURCES}"],
                    src_include_append,
                    [f"-I{VARIANT_DIR}"],
                    local_options_compile,
                    optional_kernel_flags,
                    self.kernel_flags,
                    f"-DLLK_TRISC_{trisc_define}",
                    device_print_flags,
                    # A rejected PCH is a warning, not an error: the header is then parsed as text.
                    ["-Winvalid-pch", "-Wno-error=invalid-pch"] if pch_args else [],
                    TestConfig.OPTIONS_LINK,
                    coverage_args,
                    [
                        f"-T{local_memory_layout_ld}",
                        f"-T{TestConfig.linker_script(f'{name}.ld')}",
                        f"-T{TestConfig.linker_script('sections.ld')}",
                    ],
                    (
                        [f"{CODE_SHIFT_FLAG}{TestConfig.CODE_SHIFT}"]
                        if TestConfig.CODE_SHIFT
                        else []
                    ),
                    # -lgcc pulls in libgcc soft-float/integer helpers (e.g. __mulsf3)
                    # that -nostdlib drops; only referenced helpers are linked.
                    ["-x", "c++", "-", "-lc", "-lgcc", "-o"],
                    [str(VARIANT_ELF_DIR / f"{name}.elf")],
                )

                logger.trace(" ".join(shlex.quote(part) for part in compile_command))

                self._compile_kernel_part(
                    name,
                    compile_command,
                    (
                        f"{self._barrier_reservation_include()}"
                        f"{self._kernel_source_include()}#include  <trisc.cpp>\n"
                    ),
                )

            with ThreadPoolExecutor(
                max_workers=len(TestConfig.KERNEL_COMPONENTS)
            ) as executor:
                futures = [
                    executor.submit(build_kernel_part, name)
                    for name in TestConfig.KERNEL_COMPONENTS
                ]
                for fut in futures:
                    fut.result()

            if self.profiler_build == ProfilerBuild.Yes:
                # Extract profiler metadata
                PROFILER_VARIANT_META_DIR = Path(
                    TestConfig.PROFILER_META / self.test_name / self.variant_id
                )

                PROFILER_VARIANT_META_DIR.mkdir(exist_ok=True, parents=True)

                for component in TestConfig.KERNEL_COMPONENTS:
                    elf_path = VARIANT_ELF_DIR / f"{component}.elf"
                    meta_bin_path = PROFILER_VARIANT_META_DIR / f"{component}.meta.bin"
                    run_shell_command(
                        [
                            TestConfig.OBJCOPY,
                            "-O",
                            "binary",
                            "-j",
                            ".profiler_meta",
                            str(elf_path),
                            str(meta_bin_path),
                        ],
                        TestConfig.TESTS_WORKING_DIR,
                    )

            # Mark build as complete so other processes know they can use the artefacts
            done_marker.touch()

    def read_coverage_data_from_device(self):
        VARIANT_DIR = TestConfig.ARTEFACTS_DIR / self.test_name / self.variant_id
        # Extracting coverage stream from device, for all kernel parts, for all their compilation units
        coverage_stream = b""
        for trisc_name in TestConfig.KERNEL_COMPONENTS:
            # ttexalens.parse_elf takes `elf_path: str`; its native ElfFile binding
            # rejects a PosixPath outright, so stringify rather than relying on
            # pathlib duck-typing.
            temp_elf = parse_elf(str(VARIANT_DIR / f"elf/{trisc_name}.elf"))
            coverage_symbol = temp_elf.find_symbol_by_name("__coverage_start")
            coverage_start = coverage_symbol.value if coverage_symbol else None
            if not coverage_start:
                raise TTException(
                    f"__coverage_start not found in variant's {trisc_name}.elf"
                )
            length = read_word_from_device(
                TestConfig.TENSIX_LOCATION, addr=coverage_start
            )
            coverage_stream += read_from_device(
                TestConfig.TENSIX_LOCATION, coverage_start + 4, num_bytes=length - 4
            )

        if len(self.runtimes) == 0:
            stream_name = "deafult_stream_name.stream"
        else:
            stream_name = f"{sha256(str(' | '.join([str(run_arg) for run_arg in self.runtimes])).encode()).hexdigest()}.stream"

        logger.trace(stream_name)

        with open(
            VARIANT_DIR / stream_name,
            "wb",
        ) as fd:
            fd.write(coverage_stream)

    BRISC_ELF_LOADED: ClassVar[bool] = False
    LAST_LOADED_ELFS: ClassVar[Path] = Path()
    # Wormhole: the _start addresses of the loaded TRISC ELFs, written again before every launch (device_setup copies them
    # into the TRISC reset PCs and the TRISCs clear them).
    TRISC_START_VALUES: ClassVar[list[int]] = []

    def _write_launch_word(self, counted_zones: int):
        """Counters on only: the launch word counters.h reads (launch_word), and on Quasar the bank registers."""
        if counted_zones:
            TestConfig._LAUNCH_TOKEN = TestConfig._LAUNCH_TOKEN % 0xFFFF + 1
            self.launch_token = TestConfig._LAUNCH_TOKEN
        counted_zones_addr = TestConfig.counted_zones_address()
        if counted_zones_addr is not None:
            write_words_to_device(
                TestConfig.TENSIX_LOCATION,
                counted_zones_addr,
                [counted_zones | self.launch_token << TestConfig._LAUNCH_TOKEN_SHIFT],
                safe_mode=False,  # a register on Wormhole and Blackhole
            )
        if (
            counted_zones_addr is not None
            and TestConfig.CHIP_ARCH == ChipArchitecture.QUASAR
            and counted_zones
        ):
            # imported here: counters.py imports this module
            from .counters import configure_quasar_counters

            configure_quasar_counters(TestConfig.TENSIX_LOCATION)

    def resolved_boot_mode(self) -> BootMode:
        return (
            CHIP_DEFAULT_BOOT_MODES[TestConfig.CHIP_ARCH]
            if self.boot_mode == BootMode.DEFAULT
            else self.boot_mode
        )

    @staticmethod
    def _collapsed_variant_hint() -> str:
        """Why a consumer may miss an ELF the producer did build, for a test with runtime() axes."""
        if (
            TestConfig.BUILD_MODE != BuildMode.CONSUME
            or not TestConfig.CURRENT_RUNTIME_AXES
        ):
            return ""
        return (
            ". The producer builds one id per compile group of ids that differ only in the "
            f"runtime axes ({', '.join(TestConfig.CURRENT_RUNTIME_AXES)}); if it built this "
            "test's group, the representative hashed to another variant id, so a hashed input "
            "follows one of those axes. Find it with --compile-producer --check-variant-collapse"
        )

    def run_elf_files(self) -> list:
        boot_mode = self.resolved_boot_mode()

        VARIANT_ELF_DIR = (
            TestConfig.ARTEFACTS_DIR / self.test_name / self.variant_id / "elf"
        )

        self.temp_elfs = [
            str((VARIANT_ELF_DIR / f"{trisc_name}.elf").absolute())
            for trisc_name in TestConfig.KERNEL_COMPONENTS
        ]

        missing = [Path(elf).name for elf in self.temp_elfs if not Path(elf).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{VARIANT_ELF_DIR} has no {', '.join(missing)}: the variant did not compile, so it is not run"
                + TestConfig._collapsed_variant_hint()
            )

        # Zero the device print buffer header before each kernel run so the
        # first DEVICE_PRINT() observes wpos=rpos=0 and a free lock.
        if TestConfig.DEVICE_PRINT_ENABLED or self.requires_device_print:
            write_words_to_device(
                TestConfig.TENSIX_LOCATION,
                TestConfig.DEVICE_PRINT_BUFFER_BASE,
                [0] * (aux_size_for(TestConfig.PROCESSOR_COUNT) // 4),
            )

        if (
            TestConfig.CHIP_ARCH == ChipArchitecture.QUASAR
            and boot_mode != BootMode.TRISC
        ):
            raise ValueError("Quasar only supports TRISC boot mode")

        # BRISC boot: BRISC already put all four cores back in reset when the last launch ended (brisc.cpp), unless it hung.
        commit_tensix_soft_reset(1, location=TestConfig.TENSIX_LOCATION)
        if boot_mode == BootMode.BRISC and not TestConfig.BRISC_ELF_LOADED:
            load_elf(
                elf_file=str((TestConfig.SHARED_ELF_DIR / "brisc.elf").absolute()),
                location=TestConfig.TENSIX_LOCATION,
                risc_name="brisc",
                verify_write=True,
            )
            TestConfig.BRISC_ELF_LOADED = True

        # Counters on: every launch names the zones it counts (counters.h launch_word), 0 unless a perf run counts
        # them, then with a new token that the readouts store, so a result is never one an earlier launch left.
        self.launch_token = 0
        if TestConfig.ENABLE_PERF_COUNTERS:
            self._write_launch_word(getattr(self, "counted_zones", 0))

        if TestConfig.LAST_LOADED_ELFS != VARIANT_ELF_DIR:
            # A failed load leaves the TRISCs on two variants
            TestConfig.LAST_LOADED_ELFS = Path()

            TestConfig.TRISC_START_VALUES = []
            for i, elf_file_path in enumerate(self.temp_elfs):
                if TestConfig.CHIP_ARCH == ChipArchitecture.WORMHOLE:
                    TestConfig.TRISC_START_VALUES.append(
                        load_elf(
                            elf_file=elf_file_path,
                            location=TestConfig.TENSIX_LOCATION,
                            risc_name=f"trisc{i}",
                            return_start_address=True,
                            verify_write=False,
                        )
                    )
                else:
                    load_elf(
                        elf_file=elf_file_path,
                        location=TestConfig.TENSIX_LOCATION,
                        risc_name=f"trisc{i}",
                        neo_id=(
                            0
                            if TestConfig.CHIP_ARCH == ChipArchitecture.QUASAR
                            else None
                        ),
                        verify_write=False,
                    )

            TestConfig.LAST_LOADED_ELFS = VARIANT_ELF_DIR

        if TestConfig.CHIP_ARCH == ChipArchitecture.WORMHOLE:
            # The TRISCs clear their start addresses after reading them, so every launch writes them again.
            write_words_to_device(
                TestConfig.TENSIX_LOCATION,
                TestConfig.TRISC_START_ADDRS[0],
                TestConfig.TRISC_START_VALUES,
            )

        match boot_mode:
            case BootMode.BRISC:
                launch_done = device_module.launch_done_address()
                if launch_done is not None:
                    write_words_to_device(
                        TestConfig.TENSIX_LOCATION, launch_done, [0], safe_mode=False
                    )
                # Not a committed write: a short kernel can be done and back in reset before a readback.
                set_tensix_soft_reset(0, [RiscCore.BRISC], TestConfig.TENSIX_LOCATION)
            case BootMode.TRISC:
                reset_mailboxes(TestConfig.TENSIX_LOCATION)
                set_tensix_soft_reset(0, [RiscCore.TRISC0], TestConfig.TENSIX_LOCATION)
            case BootMode.EXALENS:
                exalens_device_setup(TestConfig.CHIP_ARCH, TestConfig.TENSIX_LOCATION)
                set_tensix_soft_reset(0, TRISC_CORES, TestConfig.TENSIX_LOCATION)

        return

    def _recover_hung_core(self):
        # SimpleNamespace variants in the hw-free tests call this on self and don't model the device.
        if TestConfig.runs_on_ttsim() or not hasattr(
            device_module, "recover_tensix_core"
        ):
            return
        device_module.recover_tensix_core(TestConfig.TENSIX_LOCATION)

    def wait_for_tensix_operations_finished(self, timeout=2, poll_callback=None):
        """
        Args:
            elfs: List of ELF file paths (used for assert diagnostics).
            location: The location of the core to poll.
            timeout: Maximum time to wait (in seconds) before timing out.
            poll_callback: Optional callable invoked each iteration (used for device print drain).
        """

        mailboxes = {core for core in device_module.Mailboxes}
        timeout = (
            TestConfig.SIMULATOR_TIMEOUT
            if TestConfig.TEST_TARGET.run_simulator
            else timeout
        )

        # Poll every mailbox in a single NoC transaction. They occupy one
        # contiguous block (Unpacker, +4, +8, plus +12 on Quasar), so reading the
        # whole span costs one round trip per iteration instead of one per TRISC.
        # Taking min/max rather than assuming adjacency keeps this correct even
        # if the layout gains a gap; it would just read a slightly wider span.
        base = min(mailbox.value for mailbox in mailboxes)
        span = max(mailbox.value for mailbox in mailboxes) + 4 - base
        word_index = {mailbox: (mailbox.value - base) // 4 for mailbox in mailboxes}

        def completed_mailboxes():
            words = np.frombuffer(
                read_from_device(TestConfig.TENSIX_LOCATION, base, num_bytes=span),
                dtype=np.uint32,
            )
            return {
                mailbox
                for mailbox in mailboxes
                if words[word_index[mailbox]] == KERNEL_COMPLETE
            }

        # Quasar kernels also signal completion in registers outside L1 (host_signal in boot.h), so the wait never
        # reads their L1. The TRISC at mailbox word n signals in slot n (trisc.cpp: mailbox_offset / 4).
        signal_addrs = {
            mailbox: device_module.host_signal_address(word_index[mailbox])
            for mailbox in mailboxes
        }
        if not all(addr is not None for addr in signal_addrs.values()):
            signal_addrs = None

        # BRISC boot: BRISC marks the launch done and puts itself and the TRISCs back in soft reset once every TRISC is
        # done (brisc.cpp). Silicon polls the launch done register, simulators the soft reset register; neither reads L1.
        brisc_launch = self.resolved_boot_mode() == BootMode.BRISC
        if brisc_launch:
            brisc_done_mask = get_soft_reset_mask([RiscCore.BRISC, *TRISC_CORES])
            # Silicon: the overlay register BRISC marks the launch done in, off L1 and the Tensix register bus.
            launch_done = device_module.launch_done_address()

        end_time = time.time() + timeout
        while time.time() < end_time:
            if brisc_launch and launch_done is not None:
                # BRISC puts the cores in reset right after marking the launch done: read that only once it is marked.
                done = (
                    read_word_from_device(TestConfig.TENSIX_LOCATION, launch_done)
                    & device_module.HOST_SIGNAL_MASK
                    == KERNEL_COMPLETE
                    and soft_reset_bits(TestConfig.TENSIX_LOCATION) & brisc_done_mask
                    == brisc_done_mask
                )
            elif brisc_launch:
                done = (
                    soft_reset_bits(TestConfig.TENSIX_LOCATION) & brisc_done_mask
                    == brisc_done_mask
                )
            elif signal_addrs is not None:
                done = all(
                    read_word_from_device(TestConfig.TENSIX_LOCATION, addr)
                    == KERNEL_COMPLETE
                    for addr in signal_addrs.values()
                )
            else:
                done = completed_mailboxes() == mailboxes

            if poll_callback is not None:
                poll_callback()

            if done:
                if brisc_launch and completed_mailboxes() != mailboxes:
                    raise RuntimeError(
                        f"BRISC put the TRISCs in reset before {', '.join(m.name for m in mailboxes - completed_mailboxes())} finished"
                    )
                return

        # A Tensix stall outlives the TRISC soft reset on Blackhole: unwedge the core, or the next launch hangs too.
        # ttsim reports an EBREAK itself and does not model the RISC debug registers the check reads.
        try:
            if not TestConfig.runs_on_ttsim():
                handle_if_assert_hit(
                    self.temp_elfs,
                    core_loc=TestConfig.TENSIX_LOCATION,
                )
        except LLKAssertException:
            getattr(self, "_recover_hung_core", lambda: None)()
            raise

        trisc_hangs = [mailbox.name for mailbox in (mailboxes - completed_mailboxes())]
        if brisc_launch:
            trisc_hangs.append(
                f"BRISC (soft reset 0x{soft_reset_bits(TestConfig.TENSIX_LOCATION):x})"
            )
        getattr(self, "_recover_hung_core", lambda: None)()
        raise TimeoutError(
            f"Timeout reached: waited {timeout} seconds for {', '.join(trisc_hangs)}"
        )

    def prepare(self):
        """Hash + build_elfs once. Safe to call from run() or earlier."""
        if self._prepared:
            return
        self.generate_variant_hash()
        if TestConfig.HASH_ONLY:
            pytest.skip(TestConfig.SKIP_JUST_FOR_HASH_MARKER)
        if TestConfig.BUILD_MODE in [BuildMode.PRODUCE, BuildMode.DEFAULT]:
            self.build_elfs()
        self._prepared = True

    def run(self, poll_callback=None):
        self.prepare()

        logger.debug(
            "Running variant={} | location={}",
            self.variant_id[:12],
            TestConfig.TENSIX_LOCATION,
        )

        elf_dir = TestConfig.ARTEFACTS_DIR / self.test_name / self.variant_id / "elf"
        logger.debug("ELF directory: {}", elf_dir)

        if TestConfig.BUILD_MODE == BuildMode.CONSUME and not elf_dir.is_dir():
            pytest.skip(
                "no ELFs: the compile session did not reach this test"
                + TestConfig._collapsed_variant_hint()
            )

        if TestConfig.BUILD_MODE == BuildMode.PRODUCE:
            pytest.skip(TestConfig.SKIP_JUST_FOR_COMPILE_MARKER)

        self.write_runtimes_to_L1()

        if self.variant_stimuli:
            if TestConfig.STIMULI_MODE == StimuliMode.GENERATE_ONLY:
                self.variant_stimuli.save_to_cache()
                pytest.skip(TestConfig.SKIP_JUST_FOR_STIMULI_MARKER)
            elif TestConfig.STIMULI_MODE == StimuliMode.LOAD_CACHED:
                self.variant_stimuli.load_from_cache()

            self.variant_stimuli.write(TestConfig.TENSIX_LOCATION)

            # Run 0's share of the per-run clobber the bit-exactness check does
            # (_assert_bit_exact_repeats clears before each re-run). Without it
            # a kernel that writes fewer tiles than tile_count_res declares
            # leaves run 0 reading whatever the previous test left in L1 while
            # every re-run reads the sentinel there, and all of them get
            # reported as diverging.
            if self._bit_exact_check_applies():
                self.variant_stimuli.clear_result_buffer(TestConfig.TENSIX_LOCATION)

        # When device print is enabled, build a parser,
        # collect into dprint_lines, and return in TestOutcome.
        dprint_parser = None
        dprint_lines: list[str] = []
        wrapped_poll_callback = poll_callback
        if TestConfig.DEVICE_PRINT_ENABLED or self.requires_device_print:
            from .device_print import make_device_print_parser

            dprint_parser = make_device_print_parser(self)

            def _drain():
                batch = dprint_parser.poll(TestConfig.TENSIX_LOCATION)
                dprint_lines.extend(batch)
                for line in batch:
                    logger.debug(line)
                if poll_callback is not None:
                    poll_callback()

            wrapped_poll_callback = _drain

        self.run_elf_files()
        self.wait_for_tensix_operations_finished(poll_callback=wrapped_poll_callback)

        if dprint_parser is not None:
            final = dprint_parser.final_drain(TestConfig.TENSIX_LOCATION)
            dprint_lines.extend(final)
            for line in final:
                logger.debug(line)

        if self.coverage_build == CoverageBuild.Yes:
            self.read_coverage_data_from_device()

        # Repeat the on-device execution and assert every run is bit-identical.
        # Done before collect_results so the returned result is still the value
        # produced by the last (verified) run. Re-runs drain the device print
        # buffer without recording it, so repeats can't stall on a full buffer
        # nor duplicate run 0's output in the returned TestOutcome.
        self._assert_bit_exact_repeats(
            poll_callback=(
                None
                if dprint_parser is None
                else lambda: dprint_parser.poll(TestConfig.TENSIX_LOCATION)
            )
        )

        return TestOutcome(
            result=(
                self.variant_stimuli.collect_results(TestConfig.TENSIX_LOCATION)
                if self.variant_stimuli
                else None
            ),
            device_print_lines=dprint_lines,
        )

    def _bit_exact_unsupported_reason(self) -> str | None:
        """Why this variant cannot be checked for bit-exactness, or None if it can."""
        if self.coverage_build == CoverageBuild.Yes:
            return "not supported with coverage builds"
        if self.l1_acc == L1Accumulation.Yes:
            # The packer adds into the existing L1 destination, so each run
            # accumulates onto the previous one. Re-runs are legitimately
            # expected to differ and comparing them would be meaningless.
            return "L1 accumulation makes every run add onto the previous result"
        if self.expected_nondeterministic:
            # Negative controls that deliberately run with a corrupt HW config
            # (e.g. a zeroed addrmod) leave DEST addressing undefined, so the
            # result is not bit-reproducible by contract. The functional check
            # (expect_mismatch) still validates the single run; only the
            # bit-exact re-run comparison is meaningless here.
            return "variant intentionally exercises undefined hardware state"
        return None

    def _bit_exact_check_applies(self) -> bool:
        """Whether run() will compare repeats of this variant.

        Consulted before the first execution as well, so the result buffer can
        be cleared up front; it must therefore agree exactly with the guards in
        _assert_bit_exact_repeats.
        """
        return (
            TestConfig.BIT_EXACT_RUNS > 1
            and self.variant_stimuli is not None
            and self._bit_exact_unsupported_reason() is None
        )

    def _assert_bit_exact_repeats(self, poll_callback=None):
        """Re-run this variant and assert the result buffer is bit-identical.

        Only active when ``--bit-exact-runs`` (TestConfig.BIT_EXACT_RUNS) is
        greater than 1. Assumes the kernel has already been executed once (run()
        does the first execution), then re-runs it another ``BIT_EXACT_RUNS - 1``
        times, comparing the raw packed result bytes in L1 each time.

        The stimuli and runtime args run() wrote are untouched by the kernel, so
        they stay in L1 and are reused as-is. That keeps every run driven by
        byte-for-byte identical input and avoids re-packing the tensors on each
        iteration. The result region is clobbered with the same sentinel before
        every run, run 0 included (that one happens in run()). Uniform clobbering
        matters in both directions: it stops a run that writes fewer bytes than
        the last one from inheriting bytes that compare equal, and it keeps every
        run's untouched padding identical, so a kernel that writes less than its
        declared tile_count_res is not reported as non-deterministic.

        Every re-run is executed even if an earlier one already diverged, so the
        failure reports the full picture (how many runs differed and where)
        rather than stopping at the first mismatch.

        ``poll_callback`` is invoked while waiting for each re-run to finish; run()
        passes a device-print drain so a chatty kernel cannot fill the print
        buffer and stall.

        Skipped for coverage builds (re-runs would corrupt the coverage stream)
        and for tests without a stimuli/result buffer to read back.
        """
        runs = TestConfig.BIT_EXACT_RUNS
        if runs <= 1 or self.variant_stimuli is None:
            return
        unsupported = self._bit_exact_unsupported_reason()
        if unsupported is not None:
            logger.warning(
                "Bit-exactness check skipped for {}: {}.",
                self.variant_id[:12],
                unsupported,
            )
            return

        reference = self._read_output_regions()

        # Per differing run: (run_idx, region, first_offset, ref_byte, run_byte, num_diff).
        mismatches = []
        # Byte offsets that differed in any run, to tell a single flaky byte
        # apart from output that scatters differently every time.
        unstable_offsets = {region: set() for region in reference}

        for run_idx in range(1, runs):
            # Every run starts from the sentinel, so a run that writes fewer
            # bytes than the last one shows the sentinel in the tail instead of
            # inheriting the previous run's bytes and comparing equal. A varying
            # write extent is itself non-determinism, and this is the only thing
            # that catches it: the mailbox handshake proves the kernel finished,
            # not how much of the buffer it touched.
            self.variant_stimuli.clear_result_buffer(TestConfig.TENSIX_LOCATION)
            self.run_elf_files()
            self.wait_for_tensix_operations_finished(poll_callback=poll_callback)

            for region, current in self._read_output_regions().items():
                diff_offsets = np.flatnonzero(reference[region] != current)
                if diff_offsets.size == 0:
                    continue

                unstable_offsets[region].update(diff_offsets.tolist())
                first = int(diff_offsets[0])
                mismatches.append(
                    (
                        run_idx,
                        region,
                        first,
                        int(reference[region][first]),
                        int(current[first]),
                        int(diff_offsets.size),
                    )
                )

        if not mismatches:
            logger.debug(
                "Bit-exactness check passed for {}: {} runs bit-identical across {}.",
                self.variant_id[:12],
                runs,
                ", ".join(reference),
            )
            return

        affected = sorted({region for _, region, *_ in mismatches})
        diverging_runs = len({run_idx for run_idx, *_ in mismatches})
        lines = [
            f"Non-deterministic hardware output for variant {self.variant_id[:12]}: "
            f"{diverging_runs} of {runs - 1} re-runs differed from run 0 "
            f"in {', '.join(affected)}."
        ]
        lines.extend(
            f"  {region}: {len(unstable_offsets[region])} of {reference[region].size} "
            "byte(s) ever differed."
            for region in affected
        )
        lines.extend(
            f"  run {run_idx} [{region}]: {num_diff} byte(s) differ; "
            f"first at offset {first}: "
            f"run 0 = 0x{ref_byte:02X} vs run {run_idx} = 0x{run_byte:02X}"
            for run_idx, region, first, ref_byte, run_byte, num_diff in mismatches
        )
        lines.append(self._describe_input_integrity())
        raise AssertionError("\n".join(lines))

    def _read_output_regions(self) -> dict:
        """Raw bytes of every L1 region the kernel writes, keyed by region name.

        buffer_C is included because some tests use it as a second output (see
        test_sfpu_exp_parallel_matmul_quasar). When it is only an input it never
        changes between runs, so comparing it is harmless. It is deliberately not
        cleared between runs, unlike the result buffer, precisely because it may
        be an input.
        """
        stimuli = self.variant_stimuli
        location = TestConfig.TENSIX_LOCATION
        regions = {
            "result buffer": np.frombuffer(
                stimuli.collect_raw_result_bytes(location), dtype=np.uint8
            )
        }
        if stimuli.buffer_C is not None:
            regions["buffer_C"] = np.frombuffer(
                stimuli.collect_raw_buffer_c_bytes(location), dtype=np.uint8
            )
        return regions

    def _describe_input_integrity(self) -> str:
        """Report whether the input operands in L1 still match the stimuli.

        Re-runs reuse the input already in L1, so a kernel that writes to its own
        input would make later runs compute on different data and look like
        non-deterministic hardware. This distinguishes the two. Expected bytes
        come from re-writing the stimuli and reading them back, which reuses the
        real pack/write path instead of duplicating it.

        Only call this on a failure path: it costs two L1 reads plus a re-pack,
        and it restores the stimuli as a side effect.
        """
        stimuli = self.variant_stimuli
        actual = np.frombuffer(
            stimuli.read_input_region(TestConfig.TENSIX_LOCATION), dtype=np.uint8
        )
        stimuli.write(TestConfig.TENSIX_LOCATION)
        expected = np.frombuffer(
            stimuli.read_input_region(TestConfig.TENSIX_LOCATION), dtype=np.uint8
        )

        modified = int(np.count_nonzero(actual != expected))
        if not modified:
            return (
                "  Input operands in L1 were unchanged, so every run saw identical "
                "input: the divergence is in the hardware/kernel output itself."
            )
        return (
            f"  WARNING: {modified} of {actual.size} input byte(s) in L1 no longer "
            "match the stimuli, so the kernel writes to its own input and later runs "
            "did not see the same input. Fix that before suspecting the hardware."
        )


def process_coverage_run_artefacts() -> bool:
    start = time.time()
    sources = Path(TestConfig.ARTEFACTS_DIR) / "sources"

    compiled_variants = []
    for test_names in sources.iterdir():
        compiled_variants.extend(variant for variant in test_names.iterdir())

    def process_variants(compiled_variants: Path):
        for variant in compiled_variants:
            stream_runs = glob.glob(os.path.join(variant, "*.stream"))

            if not stream_runs:
                continue

            stream_parts = []
            for stream in stream_runs:
                with open(stream, "rb") as fd:
                    stream_parts.append(fd.read())
            merged_stream = b"".join(stream_parts)

            if merged_stream:
                run_shell_command(
                    [TestConfig.GCOV_TOOL, "merge-stream"],
                    TestConfig.TESTS_WORKING_DIR,
                    merged_stream,
                    text=False,
                )

                # Generate single .info file per variant
                info_hash = sha256(str(variant).encode()).hexdigest()
                command = [
                    "lcov",
                    "--gcov-tool",
                    TestConfig.GCOV,
                    "--capture",
                    "--directory",
                    f"{variant}/elf/",
                    "--output-file",
                    f"{TestConfig.COVERAGE_INFO_DIR}/{info_hash}.info",
                    "--rc",
                    "lcov_branch_coverage=1",
                ]
                run_shell_command(command, TestConfig.TESTS_WORKING_DIR)

    worker_num = 20

    logger.info("Processing code coverage data")
    with ThreadPoolExecutor(max_workers=worker_num) as executor:
        futures = [
            executor.submit(process_variants, work)
            for work in np.array_split(compiled_variants, worker_num)
        ]
        for fut in futures:
            fut.result()

    end = time.time()

    if not Path(TestConfig.COVERAGE_INFO_DIR).is_dir():
        logger.warning("{} does not exist. Early exit.", TestConfig.COVERAGE_INFO_DIR)
        return

    info_files = glob.glob(os.path.join(TestConfig.COVERAGE_INFO_DIR, "*.info"))
    logger.info(
        "Generated {} coverage .info files from streams in {:.2f}s, unifying",
        len(info_files),
        end - start,
    )

    # Reduce worker count to avoid workers having no files to process
    if len(info_files) < 2 * worker_num:
        worker_num = 1

    start = time.time()

    for i in range(worker_num):
        merged_path = TestConfig.ARTEFACTS_DIR / f"merged_coverage_{i}.info"
        try:
            shutil.copyfile(str(info_files[0]), merged_path)
        except IndexError:
            logger.warning("No worker files to be merged, exiting")
            return
        info_files.pop(0)

    def combine_files(index, info_files):
        merged_path = TestConfig.ARTEFACTS_DIR / f"merged_coverage_{index}.info"
        for info_file in info_files:
            cmd = [
                "lcov",
                "-a",
                str(merged_path),
                "-a",
                str(info_file),
                "-o",
                str(merged_path),
            ]
            result = run_shell_command(cmd, TestConfig.ARTEFACTS_DIR)

            if result.returncode:
                logger.warning(
                    "Failed to merge {}, skipping: {}", info_file, result.stderr
                )

    with ThreadPoolExecutor(max_workers=worker_num) as executor:
        futures = [
            executor.submit(combine_files, i, work)
            for i, work in enumerate(np.array_split(info_files, worker_num))
        ]
        for fut in futures:
            fut.result()

    merged_path = TestConfig.ARTEFACTS_DIR / f"merged_coverage.info"
    shutil.copyfile(TestConfig.ARTEFACTS_DIR / f"merged_coverage_0.info", merged_path)

    for i in range(1, worker_num):
        info_file = TestConfig.ARTEFACTS_DIR / f"merged_coverage_{i}.info"
        cmd = [
            "lcov",
            "-a",
            str(merged_path),
            "-a",
            str(info_file),
            "-o",
            str(merged_path),
        ]
        result = run_shell_command(cmd, TestConfig.ARTEFACTS_DIR)

        if result.returncode:
            logger.warning(
                "Failed to merge {}, skipping. Error: {}", info_file, result.stderr
            )

    end = time.time()
    logger.info("Combined {} coverage files in {:.2f}s", len(info_files), end - start)
