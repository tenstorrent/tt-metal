# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The LLK tests written in Rust: which they are, and their build.

A test written in Rust is a crate (``sources/rust/<test>.rs``) on the kernels of
``tt_llk_blackhole/rust``, and a C++ driver beside it (``sources/rust/<test>.cpp``) that hands
the variant's configuration to the functions the crate exports. It stands in for a C++ test
(``sources/<test>.cpp``), which stays as it is: where a variant has a Rust build, the harness
compiles the Rust test's driver instead of the C++ test, compiles the crate once per TRISC
with rustc, to an object in a static library of its own, and gives that library to the link
of the TRISC's ELF. A library is named by a digest of everything it is built from, so a
changed ``.rs`` file is a new library and a new ELF, and the linker takes the library only
when the driver calls into it.

``RUST_TESTS`` lists the tests. The toolchain is the one ``tests/rust-version`` pins,
installed by ``tests/install_rust.sh``; ``LLK_RUST_ROOT`` names another place.
``LLK_RUST_SOURCES`` names another tree to take the Rust from: a copy of the kernels and the
crates under their paths in this one, so that work on a copy runs under the harness as it is.

This file imports nothing of the harness, so it also runs by itself
(``tt_llk_blackhole/rust/build.sh``): every library of every test or the ones named, or
``--check`` for the formatting.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

RUST_ROOT_ENV = "LLK_RUST_ROOT"
TT_LAB_ENV = "TT_LAB_PATH"
SOURCES_ENV = "LLK_RUST_SOURCES"

# The define, among LLK_EXTRA_DEFINES, that builds the C++ tests alone.
NO_RUST_DEFINE = "LLK_NO_RUST"
TRISCS = ("unpack", "math", "pack")

# Where the crates are, under tests/, and the kernels they are written on, under the LLK root.
CRATES_DIR = Path("sources") / "rust"
KERNELS_DIR = Path("tt_llk_blackhole") / "rust"
TARGET = "riscv32im-tt-bh-trisc-none-elf.json"


class RustBuildError(RuntimeError):
    """The Rust toolchain is missing or is not the pinned one, or a crate does not build."""


@dataclass(frozen=True)
class Selected:
    """A thread whose build takes one file out of a directory of them.

    The file is named by the value of a constant in the variant's build.h, an enumerator
    without its scope, and reaches the crate as an environment variable (``env!``). The thread
    is built once per file, and a variant whose value has no file has no Rust build at all:
    it is the C++ test.
    """

    constant: str  # in build.h, e.g. SFPU_UNARY_OPERATION
    env: str  # what the crate reads the value from
    directory: str  # under tests/sources/rust, holding <value>.rs


@dataclass(frozen=True)
class RustTest:
    """A test written in Rust: its crate root under tests/sources/rust, and its driver beside it."""

    crate: str
    selected: Dict[str, Selected] = field(default_factory=dict)  # by TRISC

    @property
    def name(self) -> str:
        return Path(self.crate).stem

    @property
    def driver(self) -> str:
        """What the harness compiles in place of the C++ test, as the unit includes it (from tests/)."""
        return (CRATES_DIR / f"{self.name}.cpp").as_posix()


# By the C++ test each stands in for, as a test names it to TestConfig.
RUST_TESTS: Dict[str, RustTest] = {
    "sources/eltwise_unary_datacopy_test.cpp": RustTest(
        "eltwise_unary_datacopy_test.rs"
    ),
    # One build with every operation's kernel in it would not fit a TRISC's 16 KB of code.
    "sources/eltwise_unary_sfpu_test.cpp": RustTest(
        "eltwise_unary_sfpu_test.rs",
        {"math": Selected("SFPU_UNARY_OPERATION", "LLK_RS_SFPU_OP", "sfpu_ops")},
    ),
}


def sources_root(llk_root: Path) -> Path:
    """The tree the kernels and the crates are read from: the LLK root, or the copy ``LLK_RUST_SOURCES`` names.

    Everything else (the pins, the hardware's header, the C++ drivers) is the LLK root's.
    """
    named = os.environ.get(SOURCES_ENV)
    return Path(named).resolve() if named else llk_root


def disabled() -> bool:
    """Whether this session builds the C++ tests alone (``LLK_EXTRA_DEFINES=LLK_NO_RUST``)."""
    defines = os.environ.get("LLK_EXTRA_DEFINES", "").split(",")
    return NO_RUST_DEFINE in (define.strip() for define in defines)


def variant_builds(
    llk_root: Path, driver: str, build_h: str
) -> Optional[tuple[RustTest, Dict[str, Dict[str, str]]]]:
    """The Rust test of a variant and, by TRISC, the environment its build of the crate takes.

    None when the C++ test has no Rust one, or the variant selects a file the Rust test does not have.
    """
    test = RUST_TESTS.get(driver)
    if test is None:
        return None
    envs = {}
    for trisc in TRISCS:
        selected = test.selected.get(trisc)
        if selected is None:
            envs[trisc] = {}
            continue
        value = re.search(
            rf"\b{selected.constant}\s*=\s*(?:\w+\s*::\s*)*(\w+)\s*;", build_h
        )
        directory = sources_root(llk_root) / "tests" / CRATES_DIR / selected.directory
        if not value or not (directory / f"{value[1]}.rs").is_file():
            return None
        envs[trisc] = {selected.env: value[1]}
    return test, envs


@contextmanager
def _locked(path: Path):
    """Between processes and between threads: each caller opens the file for itself."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{path}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _run(command, cwd: Path, env: Optional[dict] = None) -> str:
    result = subprocess.run(
        [str(part) for part in command],
        cwd=cwd,
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        settings = " ".join(
            f"{name}={shlex.quote(value)}" for name, value in (env or {}).items()
        )
        pretty = " ".join(shlex.quote(str(part)) for part in command)
        raise RustBuildError(
            f"Command:\n{settings} {pretty}\n\nCommand's output:\n{result.stdout}{result.stderr}"
        )
    return result.stdout


def _write_if_changed(path: Path, content: bytes) -> None:
    if path.is_file() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    partial.write_bytes(content)
    os.replace(partial, path)


@lru_cache(maxsize=None)
def pins(llk_root: Path) -> Dict[str, str]:
    """tests/rust-version: NAME='value' lines."""
    text = (llk_root / "tests" / "rust-version").read_text()
    return dict(re.findall(r"^(\w+)='([^']*)'$", text, re.M))


@lru_cache(maxsize=None)
def rust_root(llk_root: Path) -> Path:
    """The Rust toolchain: ``LLK_RUST_ROOT``, else the tree's own install, else tt-lab's place for it."""
    version = pins(llk_root)["rust_version"]
    named = os.environ.get(RUST_ROOT_ENV)
    roots = (
        [Path(named)]
        if named
        else [
            llk_root / "tests" / "rust-toolchain",
            Path.home() / f"rust-{version}",
        ]
    )
    for root in roots:
        sources = root / "lib" / "rustlib" / "src" / "rust" / "library" / "core"
        if not (os.access(root / "bin" / "rustc", os.X_OK) and sources.is_dir()):
            continue
        banner = _run([root / "bin" / "rustc", "--version"], llk_root).split()
        if len(banner) < 2 or banner[1] != version:
            raise RustBuildError(
                f"{root} holds {' '.join(banner[:2])}, and tests/rust-version pins Rust {version}: "
                "run tests/install_rust.sh"
            )
        return root.resolve()
    raise RustBuildError(
        f"No Rust toolchain (rustc and rust-src {version}) at "
        f"{' or '.join(str(root) for root in roots)}: run tests/install_rust.sh, or set "
        f"{RUST_ROOT_ENV}. LLK_EXTRA_DEFINES={NO_RUST_DEFINE} builds the C++ tests alone."
    )


def _isa_source(llk_root: Path) -> Path:
    """tt-lab's src/fw/isa.rs: ``TT_LAB_PATH``, else the install's copy, else a checkout in tt-lab's usual places."""
    commit = pins(llk_root)["tt_lab_commit"]
    named = os.environ.get(TT_LAB_ENV)
    roots = (
        [Path(named)]
        if named
        else [
            rust_root(llk_root) / "tt-lab",
            Path.home() / "tt-lab",
            llk_root.resolve().parents[2] / "tt-lab",  # beside the tt-metal checkout
        ]
    )
    for root in roots:
        isa = root / "src" / "fw" / "isa.rs"
        if not isa.is_file():
            continue
        if (
            hashlib.sha256(isa.read_bytes()).hexdigest()
            != pins(llk_root)["tt_lab_isa_sha256"]
        ):
            raise RustBuildError(
                f"{isa} is not the isa.rs of tt-lab commit {commit} (tests/rust-version)"
            )
        return isa
    raise RustBuildError(
        f"No tt-lab src/fw/isa.rs at {' or '.join(str(root) for root in roots)}: run "
        f"tests/install_rust.sh, or set {TT_LAB_ENV} to a checkout of commit {commit}."
    )


def _cfg_defines(header: Path) -> str:
    """cfg_defines.h to Rust: one ``Field`` per ADDR32/SHAMT/MASK triple, under the header's name.

    A field wider than a word keeps the mask of its first word.
    """
    lines = [
        f"// Generated from hw/inc/internal/tt-1xx/blackhole/{header.name} "
        "(tests/python_tests/helpers/rust_kernels.py); do not edit.",
        "use super::Field;",
    ]
    addr, shamt = {}, {}
    for line in header.read_text().splitlines():
        words = line.split()
        if len(words) < 3 or words[0] != "#define":
            continue
        name, value = words[1], words[2]
        if name.endswith("_ADDR32") and value.isdigit():
            addr[name[: -len("_ADDR32")]] = value
        elif name.endswith("_SHAMT"):
            shamt[name[: -len("_SHAMT")]] = value
        elif name.endswith("_MASK"):
            name = name[: -len("_MASK")]
            if name in addr and name in shamt:
                mask = value if len(value) <= 10 else f"0x{value[-8:]}"
                lines.append(
                    f"pub const {name}: Field = Field {{ addr: {addr[name]}, "
                    f"shamt: {shamt[name]}, mask: {mask} }};"
                )
    return "\n".join(lines) + "\n"


@lru_cache(maxsize=None)
def source_digest(llk_root: Path) -> str:
    """Puts in place the two source files the kernels take from elsewhere, and digests every source of every crate.

    The two are mounted by path from ``tt_llk_blackhole/rust/_out`` (ignored): tt-lab's isa.rs, as
    the module ``helpers::isa``, and the config register fields, written from the hardware's own
    header. Once per session: the digest names what the session builds.
    """
    sources = sources_root(llk_root)
    kernels = sources / KERNELS_DIR
    crates = sources / "tests" / CRATES_DIR
    isa = kernels / "_out" / "tt_lab" / "isa.rs"
    cfg_defines = kernels / "_out" / "gen" / "cfg_defines.rs"
    header = (
        llk_root.resolve().parent / "hw/inc/internal/tt-1xx/blackhole/cfg_defines.h"
    )
    with _locked(kernels / "_out" / "sources"):
        _write_if_changed(isa, _isa_source(llk_root).read_bytes())
        _write_if_changed(cfg_defines, _cfg_defines(header).encode())
    digest = hashlib.sha256()
    files = [
        kernels / TARGET,
        isa,
        cfg_defines,
        *sorted((kernels / "src").rglob("*.rs")),
        *sorted(crates.rglob("*.rs")),
    ]
    for source in files:
        digest.update(f"{source.relative_to(sources)}\n".encode())
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()


class RustBuilder:
    """Builds the crates' libraries into one directory, each once."""

    def __init__(self, llk_root: Path, build_dir: Path, tool_path: Path):
        self.llk_root = Path(llk_root)
        self.sources = sources_root(self.llk_root)
        self.kernels = self.sources / KERNELS_DIR
        self.build_dir = Path(build_dir).absolute()
        self.nm = Path(tool_path) / "riscv-tt-elf-nm"
        self.ar = Path(tool_path) / "riscv-tt-elf-ar"
        self._built: Dict[str, Path] = {}

    @property
    def rustc(self) -> Path:
        return rust_root(self.llk_root) / "bin" / "rustc"

    @lru_cache(maxsize=None)
    def _toolchain_id(self) -> str:
        return _run([self.rustc, "-vV"], self.kernels)

    def _options(self, core_dir: Path) -> list:
        # For size: a TRISC has 16 KB of code. With the inliner's threshold of -O2, though: isa.rs's encoders are
        # written to be inlined, and at -Os's threshold the ones called from several places stay out of line, where
        # a field check cannot be dropped for a value its caller keeps in range. Inlined, they fold to a word or a
        # few instructions, and the code is smaller for it. No location detail: a panic's file and line would be
        # strings in the image.
        return [
            "--edition=2024",
            "--target",
            TARGET,
            "-Zunstable-options",
            "-C",
            "opt-level=s",
            "-C",
            "llvm-args=-inline-threshold=225",
            "-C",
            "panic=abort",
            "-C",
            "codegen-units=1",
            "-C",
            "debuginfo=0",
            "-C",
            "embed-bitcode=no",
            "-Zlocation-detail=none",
            "-L",
            f"dependency={core_dir}",
        ]

    def _rustc(self, arguments: list, env: Optional[dict] = None) -> None:
        # The TRISC target (a JSON file) and its core, compiled from rust-src, need -Z options a stable rustc keeps
        # for Rust's own builds; RUSTC_BOOTSTRAP=1 lets it take them. The sources use no unstable feature.
        # From the kernels' directory, where the target file is: its path is part of what rustc names a crate by.
        _run(
            [self.rustc, *arguments],
            self.kernels,
            {"RUSTC_BOOTSTRAP": "1", **(env or {})},
        )

    def core(self) -> Path:
        """Rust's core and compiler_builtins for the TRISC target, from rust-src: what a crate is compiled against."""
        target = (self.kernels / TARGET).read_bytes()
        key = hashlib.sha256(
            self._toolchain_id().encode()
            + target
            + json.dumps(self._options(Path())).encode()
        ).hexdigest()[:16]
        core_dir = self.build_dir / f"core-{key}"
        done = core_dir / ".complete"
        if done.exists():
            return core_dir
        with _locked(core_dir):
            if done.exists():
                return core_dir
            core_dir.mkdir(parents=True, exist_ok=True)
            library = rust_root(self.llk_root) / "lib/rustlib/src/rust/library"
            base = [
                *self._options(core_dir),
                "--crate-type",
                "lib",
                "-Zforce-unstable-if-unmarked",
                "--cap-lints",
                "allow",
            ]
            core = core_dir / "libcore.rlib"
            self._rustc(
                [
                    "--crate-name",
                    "core",
                    *base,
                    f"--emit=link={core}",
                    library / "core/src/lib.rs",
                ]
            )
            features = [
                'feature="compiler-builtins"',
                'feature="mem"',
                'feature="unmangled-names"',
                "intrinsics_enabled",
                "optimizations_enabled",
                "f16_enabled",
                "f128_enabled",
            ]
            self._rustc(
                [
                    "--crate-name",
                    "compiler_builtins",
                    *base,
                    *[
                        argument
                        for feature in features
                        for argument in ("--cfg", feature)
                    ],
                    "--extern",
                    f"core={core}",
                    f"--emit=link={core_dir / 'libcompiler_builtins.rlib'}",
                    library / "compiler-builtins/compiler-builtins/src/lib.rs",
                ]
            )
            done.touch()
        return core_dir

    def library(self, test: RustTest, trisc: str, env: Dict[str, str]) -> Path:
        """The static library of one TRISC's build of a test's crate; ``env`` is what a selected thread's build reads."""
        build = "_".join([test.name, trisc, *env.values()])
        memo = self._built.get(build)
        if memo is not None:
            return memo
        core_dir = self.core()
        key = hashlib.sha256(
            json.dumps(
                [
                    self._toolchain_id(),
                    self._options(Path()),
                    build,
                    sorted(env.items()),
                    source_digest(self.llk_root),
                ]
            ).encode()
        ).hexdigest()[:16]
        library = self.build_dir / f"{build}-{key}.a"
        with _locked(library):
            if not library.exists():
                self._build_library(test, trisc, env, build, core_dir, library)
        self._built[build] = library
        return library

    def _build_library(self, test, trisc, env, build, core_dir, library) -> None:
        crate = self.sources / "tests" / CRATES_DIR / test.crate
        obj = library.with_suffix(".o")
        # As a static library only the functions the driver names are roots, so only what the thread reaches is
        # emitted. The object alone is taken: core is not linked, and the kernels are written not to need it.
        self._rustc(
            [
                *self._options(core_dir),
                "--crate-name",
                build,
                "--crate-type",
                "staticlib",
                "--cfg",
                f'trisc="{trisc}"',
                "-D",
                "warnings",
                "--extern",
                f"noprelude:core={core_dir / 'libcore.rlib'}",
                "--extern",
                f"noprelude,nounused:compiler_builtins={core_dir / 'libcompiler_builtins.rlib'}",
                f"--emit=obj={obj}",
                os.path.relpath(crate, self.kernels),
            ],
            env,
        )
        # The kernels have no panic path: a check that can fail at run time is an llk_assert, and a field tt-lab's
        # isa.rs checks is given a value the compiler can bound, so that it drops the check. A reachable panic is
        # refused here: it is a call into Rust's core library, and its message is a string in the image.
        undefined = _run([self.nm, "--undefined-only", obj], self.kernels)
        panics = [
            line.split()[-1]
            for line in undefined.splitlines()
            if re.search(r"core.*panicking|panic_fmt|panic_bounds", line)
        ]
        if panics:
            raise RustBuildError(
                f"{test.crate} ({', '.join([trisc, *env.values()])}) reaches a panic path:\n"
                + "\n".join(panics[:5])
            )
        partial = library.with_name(f"{library.name}.{os.getpid()}.tmp")
        partial.unlink(missing_ok=True)
        # D: no timestamps, so the same sources give the same bytes.
        _run([self.ar, "rcsD", partial, obj], self.kernels)
        os.replace(partial, library)


@lru_cache(maxsize=None)
def builder(llk_root: Path, build_dir: Path, tool_path: Path) -> RustBuilder:
    return RustBuilder(llk_root, build_dir, tool_path)


def _all_builds(llk_root: Path):
    """Every library of every test: (test, trisc, env)."""
    for test in RUST_TESTS.values():
        for trisc in TRISCS:
            selected = test.selected.get(trisc)
            if selected is None:
                yield test, trisc, {}
                continue
            directory = (
                sources_root(llk_root) / "tests" / CRATES_DIR / selected.directory
            )
            for file in sorted(directory.glob("*.rs")):
                yield test, trisc, {selected.env: file.stem}


def _check_format(llk_root: Path) -> None:
    """rustfmt, from the crate roots (it follows their modules) and the files a selected thread includes."""
    source_digest(llk_root)  # isa.rs is one of the modules
    crates = sources_root(llk_root) / "tests" / CRATES_DIR
    roots = [crates / test.crate for test in RUST_TESTS.values()]
    for test in RUST_TESTS.values():
        for selected in test.selected.values():
            roots += sorted((crates / selected.directory).glob("*.rs"))
    _run(
        [
            rust_root(llk_root) / "bin" / "rustfmt",
            "--check",
            "--config-path",
            llk_root / KERNELS_DIR / "rustfmt.toml",
            *roots,
        ],
        llk_root,
    )


def _build_name(build) -> str:
    test, trisc, env = build
    return "_".join([test.name, trisc, *env.values()])


def main(argv: list) -> int:
    llk_root = Path(__file__).resolve().parents[3]
    if any(argument.startswith("-") for argument in argv) and argv != ["--check"]:
        print(
            "usage: rust_kernels.py [--check | LIBRARY...]\n"
            "  (nothing)   build every library of every test written in Rust\n"
            "  LIBRARY...  build these alone: <test>_<trisc>, or <test>_<trisc>_<file> for a thread\n"
            "              built once per file (eltwise_unary_sfpu_test_math_abs)\n"
            "  --check     the Rust's formatting",
            file=sys.stderr,
        )
        return 2
    try:
        if argv == ["--check"]:
            _check_format(llk_root)
            print("rust_kernels: formatting is clean")
            return 0
        builds = list(_all_builds(llk_root))
        unknown = set(argv) - {_build_name(build) for build in builds}
        if unknown:
            raise RustBuildError(f"No such library: {', '.join(sorted(unknown))}")
        if argv:
            builds = [build for build in builds if _build_name(build) in argv]
        sfpi = Path(os.environ.get("LLK_SFPI_ROOT") or llk_root / "tests" / "sfpi")
        rust = builder(
            llk_root,
            sources_root(llk_root) / KERNELS_DIR / "_out" / "build",
            sfpi / "compiler" / "bin",
        )
        start = time.monotonic()
        rust.core()
        with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
            libraries = list(executor.map(lambda build: rust.library(*build), builds))
        # The directory is this script's own, and a library's name changes with the sources: drop the builds of
        # earlier sources, of the libraries just built.
        for library in libraries:
            for stale in rust.build_dir.glob(f"{library.name.rpartition('-')[0]}-*"):
                if stale.name.partition(".")[0] != library.name.partition(".")[0]:
                    stale.unlink(missing_ok=True)
        for library in libraries if argv else []:
            print(library)
        print(
            f"rust_kernels: {len(libraries)} libraries in {rust.build_dir} "
            f"({time.monotonic() - start:.0f} s)"
        )
        return 0
    except RustBuildError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
