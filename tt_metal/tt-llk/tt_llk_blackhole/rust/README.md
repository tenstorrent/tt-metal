# Blackhole LLK kernels in Rust

This directory holds Blackhole low-level kernels written in Rust, and `tests/sources/rust/` holds two LLK tests
written in Rust on top of them. They run under the existing Python test harness, which compiles them with rustc
and links them into the tests' ELFs, and they are built with public tooling only: Rust 1.100.1 and the instruction
encodings of the [tt-lab](https://github.com/tenstorrent/tt-lab) repository.

State on 2026-12-31, on tt-metal main at `54d2f9e17c4`:

- The harness builds the Rust itself: there is no step between editing a `.rs` file and running pytest, and
  nothing generated in the source tree to keep up to date. The toolchain is one script away
  (`tests/install_rust.sh`).
- The C++ tests are untouched: `tests/sources/eltwise_unary_datacopy_test.cpp` and
  `tests/sources/eltwise_unary_sfpu_test.cpp` are main's files. On Blackhole the harness compiles the Rust test of
  the same name in their place.
- The datacopy test (`test_eltwise_unary_datacopy.py`) runs entirely on Rust kernels on Blackhole.
- The unary SFPU test (`test_eltwise_unary_sfpu.py`) runs entirely on Rust kernels on Blackhole: all 111
  operations it sweeps are ported, and all 2468 of its launches take the Rust path, integer data and the
  per-face vector modes included.
- Both files pass on a Blackhole card, and each thread of each launch issues the same Tensix instructions and
  register accesses as the C++ build of the same test (see [Verification](#verification)).
- A first route from the kernels to Lean theorems is here, as a probe beside the kernels
  ([From the kernels to Lean](#from-the-kernels-to-lean)): [Aeneas](https://github.com/AeneasVerif/aeneas)
  translates two of the SFPU kernels, abs and fmod, and Lean checks three statements about them that hold for
  every input. The kernels as they are in `src/` are not what is translated: the probe passes them the thread as
  a value, which Aeneas needs.

An operation is ported in the forms the test runs. Forms that no launch reaches are listed under
[Forms that are not ported](#forms-that-are-not-ported). The other SFPU tests (binary, ternary, the BF16 sweeps) use
other test sources and still run the C++ kernels.

Nothing here is tuned for speed, and nothing is wired into CI. This file says what is here, how to build it, what
was found on the way, [what the compilers refused](#what-the-compilers-refused), how it was checked, and
[what still needs to be done](#what-still-needs-to-be-done).

## Contents

| Path | What it is |
|---|---|
| `src/helpers/` | Hardware access (`hw.rs`, the only file with `unsafe`), `llk_assert!`, config register fields and writes, semaphores and mailboxes, MOP templates, GPRs, address modifiers, definitions |
| `src/helpers/isa_llk.rs` | The 35 instructions the LLK issues that tt-lab's `isa.rs` has no struct for, and names for instruction modes |
| `src/kernels/` | Unpack (`unpack_a`, `unpack_tilize`), math (`math_eltwise_unary_datacopy`, `math_eltwise_unary_sfpu`), pack (`pack`), and the three `*_common` modules |
| `src/sfpu/` | The SFPU operations, one file per C++ header (`ckernel_sfpu_<name>.h` is `<name>.rs`), and in `mod.rs` what they share: Dst loads and stores, and sfpi's ways of loading a constant |
| `tests/python_tests/helpers/rust_kernels.py` | The build, as the harness runs it: which tests are written in Rust, and how a crate becomes a library a TRISC's ELF links |
| `tests/rust-version`, `tests/install_rust.sh` | The Rust release and the tt-lab commit the build is pinned to, and the script that installs them |
| `build.sh` | The same build without pytest: every crate, or `--check` for the formatting |
| `riscv32im-tt-bh-trisc-none-elf.json` | The rustc target for a Blackhole TRISC |
| `tests/sources/rust/*.rs` | The two test crates, and `helpers/mod.rs` with the harness's conventions |
| `tests/sources/rust/sfpu_ops/<SfpuType>.rs` | One file per SFPU operation: how the SFPU test calls its kernel (the Rust form of its branches in `sfpu_operations.h`), with the test's constants named |
| `aeneas/` | The probe of the route to Lean: two kernels through Aeneas, and Lean statements about them, with a README of its own |
| `tests/aeneas-version`, `tests/install_aeneas.sh` | The Aeneas release the probe is pinned to, and the script that installs it with the Rust and the Lean it runs on |
| `tests/sources/rust/eltwise_unary_{datacopy,sfpu}_test.cpp` | The Rust tests' C++ drivers: the harness compiles one in place of the C++ test of the same name, and it hands the variant's configuration to Rust. The C++ tests themselves (`tests/sources/*.cpp`) are as they are on main |

About 17,800 lines of Rust kernels and helpers (14,900 of them the SFPU operations, 730 the LLK's
instruction structs and mode names) and 2,700 lines of tests (2,000 of them the dispatch files).

### The SFPU operations

| Kernel file in `src/sfpu/` | Operations of the test (`SfpuType`) |
|---|---|
| `abs` | abs |
| `activations` | hardsigmoid |
| `add1` | add1 |
| `cast_fp32_to_fp16a` | cast_fp32_to_fp16a |
| `cbrt` | cbrt |
| `celu` | celu |
| `clamp` | clamp |
| `comp` | equal_zero, greater_than_equal_zero, greater_than_zero, less_than_equal_zero, less_than_zero, not_equal_zero |
| `cumprod` | cumprod |
| `cumsum` | cumsum |
| `digamma` | digamma |
| `elu` | elu |
| `erf` | erf |
| `erfc` | erfc |
| `erfinv` | erfinv |
| `exp` | exp_with_base, exponential |
| `exp2` | exp2 |
| `expm1` | expm1 |
| `expm1_cw` | expm1_cw |
| `fill` | fill |
| `fmod` | fmod |
| `gelu` | gelu, gelu_appx, gelu_derivative |
| `gelu_tanh` | gelu_tanh |
| `hardmish` | hardmish |
| `hardshrink` | hardshrink |
| `hardtanh` | hardtanh |
| `heaviside` | heaviside |
| `hyperbolic` | cosh, sinh |
| `i0` | i0 |
| `i1` | i1 |
| `identity` | identity |
| `inverse_hyperbolic` | acosh, asinh, atanh |
| `inverse_trigonometry` | acos, asin, atan |
| `isinf_isnan` | isfinite, isinf, isnan, isneginf, isposinf |
| `lgamma` | lgamma |
| `log` | log, log_with_base |
| `log1p` | log1p |
| `logical_not` | logical_not_unary |
| `mish` | mish |
| `negative` | negative |
| `polygamma` | polygamma |
| `prelu` | prelu |
| `quick_gelu` | quick_gelu |
| `rand` | rand |
| `rdiv` | rdiv |
| `recip` | reciprocal |
| `relu` | lrelu, relu_max, relu_min |
| `remainder` | remainder |
| `rounding_ops` | ceil, floor, frac, round, trunc |
| `rpow` | rpow |
| `rsqrt` | rsqrt |
| `selu` | selu |
| `sigmoid` | sigmoid |
| `sigmoid_appx` | sigmoid_appx |
| `sign` | sign |
| `signbit` | signbit |
| `silu` | silu |
| `softplus` | softplus |
| `softshrink` | softshrink |
| `softsign` | softsign |
| `sqrt` | sqrt |
| `sqrt_custom` | sqrt_custom |
| `square` | square |
| `tanh` | tanh |
| `tanh_derivative` | tanh_derivative, tanh_derivative_lut |
| `tanhshrink` | tanhshrink |
| `threshold` | threshold |
| `trigonometry` | cosine, sine, tan |
| `unary_comp` | unary_eq, unary_ge, unary_gt, unary_le, unary_lt, unary_ne |
| `unary_max_min` | unary_max, unary_max_int32, unary_max_uint32, unary_min, unary_min_int32, unary_min_uint32 |
| `unary_power` | power |
| `unary_shift` | left_shift, right_shift |
| `xielu` | xielu |

## Building and running

```sh
tests/install_rust.sh                     # once: the toolchain, into tests/rust-toolchain/
```

Then run the two test files the usual way. The harness compiles the crates a run needs and links them into the
tests' ELFs, so an edited `.rs` file is picked up by the next run with nothing to do in between.
`LLK_EXTRA_DEFINES=LLK_NO_RUST` in pytest's environment builds the C++ kernels alone on Blackhole, which is the
reference for every comparison below.

`install_rust.sh` unpacks three of Rust's own tarballs (`rustc`, `rust-src`, `rustfmt`; no installer, nothing
written outside the directory) and fetches tt-lab's `src/fw/isa.rs`, each checked against the SHA-256 that
`tests/rust-version` pins: a 93 MB download, 490 MB on disk. The harness looks for Rust at `LLK_RUST_ROOT`, then
`tests/rust-toolchain/`, then `~/rust-1.100.1` (where tt-lab's README puts it), and for `isa.rs` in a tt-lab
checkout at `TT_LAB_PATH`, then in the install, then in `~/tt-lab` or beside the tt-metal checkout. With no
toolchain, a Blackhole build of the two tests stops with a message that names the script.

To compile without running anything:

```sh
tt_llk_blackhole/rust/build.sh            # every crate, for every TRISC and every SFPU operation
tt_llk_blackhole/rust/build.sh --check    # formatting
```

That is the harness's own build, run by itself: 116 libraries in 19 seconds on eight cores, 6.5 of them Rust's
`core` library for the TRISC target. A pytest session starts from an empty build directory, so each one that
builds a Rust test compiles `core` once, and then only the crates its variants use. `build.sh` also takes
library names, to build those alone: `build.sh eltwise_unary_sfpu_test_math_abs`.

To work on a copy of the Rust without touching the tree, set `LLK_RUST_SOURCES` to a directory that holds the
kernels and the crates under their paths here (`tt_llk_blackhole/rust/` with `src/`, the target file and `_out/`,
and `tests/sources/rust/`). Both pytest and `build.sh` then take the Rust from it, and everything else from the
tree.

Adding a test written in Rust is three things: its crate and its C++ driver in `tests/sources/rust/`, under the
name of the C++ test it stands in for, and its line in `RUST_TESTS` (`tests/python_tests/helpers/rust_kernels.py`).

## What comes from tt-lab

The work depends on tt-lab at commit `a253259` (2026-12-24) and takes these pieces from it:

| tt-lab piece | Use here |
|---|---|
| README's Rust recipe | The toolchain: `rustc`, `rust-src` and `rustfmt` 1.100.1 from Rust's own tarballs, no cargo, no installer (`tests/install_rust.sh`) |
| `src/fw/isa.rs` | The instruction encodings, used as the file is. The build copies it to `_out/tt_lab/isa.rs` after checking its SHA-256, and `helpers/mod.rs` mounts it as the module `isa` |
| `rustfmt.toml` | The formatting `build.sh --check` enforces: the file here has tt-lab's three settings |
| `src/fw/hw.rs` | The model for `helpers/hw.rs`: the `Instruction` trait, `push`, `swizzle` and the `tti!` macro are the same |
| `rules.py` | The model for the rustc command lines: `core` and `compiler_builtins` built from `rust-src` for a JSON target, `RUSTC_BOOTSTRAP=1` on a stable compiler |

Each of these is in the public repository at that commit. `isa.rs` is read at build time, from the install or
from a checkout, and is not in this tree. Three files here are written after their tt-lab counterparts and keep
parts of them: `helpers/hw.rs` (the `Instruction` trait, `push`, `swizzle` and `tti!`), the target file (tt-lab's
BRISC target with a TRISC's features and ABI) and `rustfmt.toml` (the same three settings). tt-lab is Apache-2.0,
as this tree is.

These pieces are not used, each for a stated reason:

| tt-lab piece | Why not |
|---|---|
| `src/fw/hw.rs` as a file | It is a BRISC's unsafe layer: float instructions (`fmadd.s`, `fcvt.w.s`) a TRISC does not have, L1 records, NoC waits, and a reference to the firmware's `constants.rs`. rustc refuses it for a TRISC |
| `src/fw/riscv32imf-tt-none-elf.json` | BRISC's target: F extension and the `ilp32f` ABI. A TRISC is RV32IM with Zba, Zbb and Zaamo, `ilp32` |
| `src/fw/tensix.rs` | The firmware's own Tensix layer, tied to its layout and its one-BRISC-drives-everything model |
| `tools/sfpu.py` | It refuses what the LLK's SFPU kernels need: see [tt-lab's SFPU kernel compiler](#tt-labs-sfpu-kernel-compiler) |
| `tools/fwcheck` | Its model is of tt-lab's firmware: see [finding 7](#the-public-tooling-as-a-base-for-llk-kernels) |
| `make.py` | It ran the first build of these crates (finding 6). The harness now runs rustc itself, where it knows the variant being built |

## Notices carried over from the C++ headers

A Rust kernel carries the notices of the C++ header it is ported from, and of every header it holds a copy of a
function from:

- 33 kernel files carry a `SPDX-FileCopyrightText` line besides Tenstorrent's, word for word as their C++ headers
  have it.
- 11 kernel files carry the BSD 2-clause notice of code derived from Norbert Juffa's, which four C++ headers have
  in a block comment: `ckernel_sfpu_log.h`, `ckernel_sfpu_log1p.h`, `ckernel_sfpu_expm1.h` and, for
  `_sfpu_exp_fp32_accurate_`, `ckernel_sfpu_exp.h`. The files are the ports of those four and the kernels that
  hold a copy of the logarithm or of that exponential.

## How the harness builds the Rust

The harness compiles each test with one `riscv-tt-elf-g++` command per TRISC, which compiles
`#include <sources/X.cpp>` and `trisc.cpp` from stdin and links the TRISC's ELF. For a test written in Rust
(`RUST_TESTS` in `tests/python_tests/helpers/rust_kernels.py` lists them, by the C++ test each stands in for) it
first compiles the test's crate for that TRISC:

1. rustc compiles the crate (`--cfg trisc="unpack" | "math" | "pack"`) to one object, against Rust's `core`
   library, which the harness builds from `rust-src` for the TRISC target once a session.
2. The object is refused if it can reach a panic (finding 9), and is put in a static library of its own.
3. The unit is the Rust test's own driver, `sources/rust/X.cpp`, in place of `sources/X.cpp`, and the library
   follows it on the TRISC's link line.

The driver is the bridge: it fills a `#[repr(C)]` configuration struct from the harness's generated headers and
run-time arguments and calls two or three `extern "C"` Rust functions inside the harness's own zones. The C++
tests carry nothing of this: `sources/eltwise_unary_datacopy_test.cpp` and `sources/eltwise_unary_sfpu_test.cpp`
are the files main has, and they are what every other architecture, and Blackhole under
`LLK_EXTRA_DEFINES=LLK_NO_RUST`, compiles. The SFPU driver includes the C++ test for its fall-back kernels (next
list). A library's name carries a digest of everything it is built from (every `.rs` file, `isa.rs`, the
config register header's fields, the target, the compiler and its options), so the ELF caches of the harness,
which key on the link line, see a changed kernel as a new input.

Consequences:

- **Template arguments are run-time arguments, by choice.** The C++ kernels take Dst sync mode, FP32 Dst,
  unpack-to-Dst and the like as template arguments, known when a variant is compiled. The Rust kernels branch on
  these at run time, so one build of a thread serves every variant of a test. The build is now made where the
  variant is known, so a constant of the variant's `build.h` can be handed to the crate at compile time: that is
  how the SFPU operation is chosen (next item), and the same way is open for any other.
- **One math build per SFPU operation.** A build with every operation's kernel in it would not fit a TRISC's 16 KB
  of code. So the SFPU test's math thread is compiled once per file of `tests/sources/rust/sfpu_ops/`: the harness
  reads the variant's `SFPU_UNARY_OPERATION` from its `build.h` and names the operation's file to the crate
  (`LLK_RS_SFPU_OP`, which the crate reads with `env!`). Adding an operation adds files and changes none. A
  variant whose operation has no file is the C++ test, compiled as it always was.
- **A library that is not called is not linked.** The linker takes a static library's object only for a symbol
  something refers to. The SFPU driver includes the C++ test and calls its kernels in a build the Rust test does
  not cover (next item); such a build calls nothing of the library, so its ELF holds the C++ test alone, with no
  switch in the harness.
- **A launch is all Rust or all C++.** The three threads decide from the same compile-time constants and run-time
  arguments. In the SFPU test the Rust path is taken when the operation has a port and the build is a plain
  functional one (no profiler, no speed-of-light, no `MM_THROTTLE`, no transpose of faces). A ported operation
  takes every launch of its `SfpuType`, whatever the data format. The frame runs an operation over the whole tile
  or per face (`VectorMode` R, C and RC).
- **The dispatch file holds the test's constants.** Where the C++ dispatcher passes a literal (a slope, a clamp
  bound, a divisor), the operation's file in `sfpu_ops/` names it as a constant, and the kernel takes it as an
  argument. Because the kernel is inlined into one build per operation, the constant folds as it does in C++.

## From the kernels to Lean

Rust was chosen for these kernels so that statements about them can be proved from their source.
[Aeneas](https://github.com/AeneasVerif/aeneas) turns Rust into Lean definitions: a function becomes a pure
function, and a theorem about it is a theorem about what the Rust does, for every input. `aeneas/` takes two
kernels through that route, and [its README](aeneas/README.md) has the details.

```sh
tests/install_aeneas.sh                  # once: Aeneas, Charon, the Rust and Lean they run on, Mathlib (14 GB)
tt_llk_blackhole/rust/build.sh           # once: puts tt-lab's isa.rs in _out/
tt_llk_blackhole/rust/aeneas/run.sh      # the whole route: 30 seconds the first time, 8 after
```

What it shows:

- **The route works.** Charon writes the crate as rustc compiles it, Aeneas writes that as Lean definitions, and
  Lean checks statements about them. For abs and for fmod it is proved, for every thread state and every number
  of vectors, that the kernel does not fail (every instruction field fits, no encoder's sum overflows) and issues
  exactly the stated instruction words. For fmod it is also proved that its stream never pops the lane-flag stack
  while it is empty and leaves it empty. The three theorems rest on Lean's own three axioms only.
- **The kernels need one change first.** Aeneas reads safe Rust with no global state. The kernels in `src/` reach
  the hardware as a global (`tti!` is inline assembly, `push` stores through a raw pointer, the thread's state is
  in static variables), and on them Aeneas drops the body of every function that issues an instruction: 241 of
  about 800 in a math thread. The probe's copy of the two kernels takes the thread as a value
  (`thread: &mut Thread`), written from the real files by a script, the text otherwise unchanged. The hardware
  layer stays one opaque function, and 28 lines of Lean written by hand say what it means: a thread is the list
  of words it was issued.
- **Statements and proofs can be generated.** fmod's Lean file is written by a script from Aeneas's output and
  the words the translation issues when Lean evaluates it. One recipe covers it: a step per issued instruction,
  one lemma for a counted loop, and a rule on words decided on one vector's words and carried over the loop.

The theorems are about the Rust source as rustc sees it, and about which words a thread is issued: not about the
compiled ELF, and not about what the instructions compute. One thread is modelled, with no semaphores and no reads
from the hardware.

## What we found

### The public tooling as a base for LLK kernels

1. **`isa.rs` works for a TRISC unchanged.** Its only dependency is `crate::hw::Instruction`, so a crate that uses
   it must name its unsafe layer `hw` at the crate root. The test crates do that with one line
   (`use llk::helpers::hw;`).

2. **`isa.rs` covers 34 of the 69 instructions these kernels issue.** It has 41 structs, for what tt-lab's
   firmware issues, and the kernels use 34 of them. The 35 the LLK needs beyond it are in `isa_llk.rs`: `NOP`,
   `DMANOP`, `MOP`, `ATGETM`, `ATRELM`, `SEMINIT`, `SEMPOST`, `SEMGET`, `SEMWAIT`, `RMWCIB`, `ELWADD`, `INCRWC`,
   `UNPACR_NOP`, and of the SFPU `SFPSHFT`, `SFPABS`, `SFPAND`, `SFPOR`, `SFPXOR`, `SFPNOT`, `SFPLE`, `SFPGT`,
   `SFPLZ`, `SFPDIVP2`, `SFPEXEXP`, `SFPEXMAN`, `SFPSETMAN`, `SFPPUSHC`, `SFPPOPC`, `SFPCOMPC`, `SFPCAST`,
   `SFPMULI`, `SFPMUL24`, `SFPLUT`, `SFPLUTFP32` and `SFPLOADMACRO`. The full `STALLWAIT` condition set, the LReg
   constant names, the mode names of several instructions and the fields of a load macro's configuration are
   there too.

3. **The encoders must be inlined, and at `-Os` three were not.** `isa.rs` checks some fields (`SETADCXX`, `SETADC`,
   `SETC16`, `SETDMAREG`, `WRCFG`): a constant word that overflows fails the build, and a run-time one panics. A
   TRISC has 16 KB of code, so these crates build at `opt-level=s`, where LLVM left `SetAdcXx::word`, `WrCfg::word`
   and `PacrFields::word` out of line. Out of line, a check cannot be dropped even when every caller passes a
   constant. The build is therefore at `opt-level=s` with the inliner threshold of `-O2`
   (`-C llvm-args=-inline-threshold=225`). All encoders then fold into their callers, and the code is smaller for
   it: 3,242 instructions over the six thread builds of the first port, against 3,419 with the default threshold.
   The cost is stack: see finding 8.

4. **The field checks became a build-time guarantee.** The build refuses an object that can reach a panic. With
   the encoders inlined, a checked field compiles only if the compiler can prove the value fits. Three run-time
   values needed an explicit mask for that: the X end of the whole-tile `SETADCXX` in the tilize unpack, the tile
   index of the pack's `SETADC`, and the Dst offset of the math `SETC16`. Without any one of them the build stops.
   The C++ macros do not mask these, so an out-of-range value there spills into the neighbouring field.

5. **One comment in `isa.rs` is the wrong way round.** `SfpSwap`'s doc comment says `a` gets the minimum. The word
   puts `a` in the hardware's VC field and `b` in VD, and with `SWAP_MIN_MAX` the ISA documentation gives VD the
   minimum. The card agrees: `relu_max` and `hardsigmoid` here pass with `b` taking the minimum, and `relu_max`
   fails with the two exchanged. The encoding itself is right, and tt-lab's own `sfpu.py` uses it the right way.

6. **`make.py` fits, and is no longer used.** It is a generic build tool that reads a `rules.py`; nothing in it is
   specific to tt-lab's firmware, and the first build of these crates ran on it (on Python 3.10, though tt-lab's
   README asks for 3.12 or later). It builds ahead of pytest, though, and knows nothing of a test's variants. The
   harness now runs the same rustc commands itself.

7. **tt-lab's firmware checker reads these crates, but has no model for them.** `tools/fwcheck` replays tt-lab's
   firmware from its LLBC (rustc's MIR as JSON, written by [Charon](https://github.com/AeneasVerif/charon)) and
   checks its cross-tile protocols. Charon 0.1.343 translates `eltwise_unary_sfpu_test.rs` for each of the three
   threads with no error or warning, about 1,600 function declarations each (tried on the first port). The replay
   engine's hardware model and `host_model.py` describe tt-lab's firmware (tiles, the NoC, the host), not three
   TRISCs meeting on semaphores, so checking LLK kernels this way needs a model of its own. Not attempted.

### Writing LLK kernels in Rust

8. **TRISC limits: code and data have room, the stack less.** A TRISC has 16 KB of code, 3,584 bytes of private
   data and bss, and 512 bytes of stack.

   | | Unpack | Math | Pack |
   |---|---|---|---|
   | SFPU test, largest image, the Rust beside the C++ kernels | 5.9 KB | 12.5 KB | 5.4 KB |
   | Peak stack, SFPU test | 200 bytes | 424 bytes in polygamma, 296 in the others | 184 bytes |
   | Peak stack, datacopy test, Rust (C++) | 424 bytes (312) | 360 bytes (328) | 296 bytes (296) |

   A variant's image holds the C++ kernel of its operation and the Rust one, so the first row is an upper bound on
   what a Rust-only image would need. Two threads are the ones to watch, both at 424 of 512 bytes: the datacopy
   unpack thread, because the inlining of finding 3 grew the tile loop's frame, and the math thread in polygamma.
   That kernel takes its LRegs from a table at run time, and inlined into the loop over the vectors it peaked at
   760 bytes: LLVM kept every loop-invariant instruction word in a saved register or a spill slot. It still
   passed the instruction comparison, because the emulator does not check the stack. Its functions are now kept
   out of one another. Nothing checks the stack at run time; these peaks are from emulating every recorded
   launch.

9. **No panic may be reachable.** A panic is a call into Rust's core library, which the harness does not link, and
   its message is a string in the image. The kernels have none: checks that can fail at run time are `llk_assert!`,
   which stops on an `ebreak` as `LLK_ASSERT` does. The build enforces it.

10. **`--crate-type staticlib` keeps the image small.** Only the `#[no_mangle]` functions the C++ names are roots, so
   only what a thread reaches is emitted. As `lib`, every `pub fn` is emitted.

11. **`LLK_ASSERT` has side effects to mirror.** The C++ semaphore helpers read the semaphore inside an assert.
    Those reads are memory-mapped accesses, so the Rust `llk_assert!` makes them too when asserts are on, and the
    test passes the build's `ENABLE_LLK_ASSERT` down at run time.

12. **Config register fields come from the hardware header.** `cfg_defines.awk` turns `cfg_defines.h` into one
    `Field` constant per register field at build time, under the header's names.

13. **Thread-private state is kept in `static` variables.** Each TRISC links its own image, so a `static AtomicU32`
    holds what the C++ keeps in a global (the Dst bank in use, the unpacker's config context).

14. **A kernel's entry wants `#[inline(never)]`.** The frame calls an operation once per face in the per-face
    vector modes and once per tile otherwise. Inlined, the kernel is emitted at each call site; several
    operations were twice their size until their entry was kept out of line. The dispatch file's constants still
    fold into it.

15. **A TRISC has no float instructions, so float arithmetic at run time is libgcc's soft float.** A float
    multiply on values known only at run time compiles to `call __mulsf3`, which the harness's `-lgcc` resolves.
    The kernels handle floats as bit patterns and avoid it but for one: where a C++ kernel multiplies two float
    parameters before loading the product (selu's scale times alpha), the Rust entry is `#[inline(always)]` so
    that the product folds on the dispatch file's constants, as it does in C++. polygamma computes five
    coefficients from its order and scale at run time, and carries 1.7 KB of soft-float routines for it; the C++
    kernel has them folded. The test's C++ build is `-ffast-math`, under which a division by a literal is a
    multiply by the rounded reciprocal: two of polygamma's coefficients differ by one unit in the last place
    unless the Rust does the same.

### Matching the sfpi-compiled SFPU kernels

The C++ SFPU kernels are sfpi code, so the instructions a call issues are the compiler's choice. The Rust
operations issue what the compiled C++ executes, in the same order, with the same LRegs. What had to be learned for
that (sfpi 8.7.0):

16. **Constants.** 0.0, 1.0, -1.0 and 0.8373 are read from LReg 9, 10, 11 and 8 in place, or copied with
    `SFPMOV` (mode 2, all lanes) when a general LReg is needed, as before an `SFPCONFIG`. A value exact as BF16 is
    one `SFPLOADI` (mode 0), one exact as FP16 is one `SFPLOADI` (mode 1), and anything else is two: the low half
    (`USHORT`), then the high half (`UPPER`). An integer constant goes by its bit pattern in the same way, with two
    more forms: a 16-bit integer is one `SFPLOADI`, and a pattern within `SFPIADD`'s 12-bit immediate of the
    pattern in LReg 8, 10 or 11 is an `SFPIADD` from that LReg. A float the kernel gets at run time is always the
    two-instruction form, and a hand-written kernel's `TT_SFPLOADI` pair uses the low-half mode 0xa where sfpi
    uses `USHORT`. `sfpu::load_int` follows all the forms; `sfpu::load_float` follows them except the FP16 one,
    and kernels that need that form write the instruction out.

17. **Arithmetic with a constant folds.** A multiply by 1.0 disappears; by -1.0 it is an `SFPMOV` in negate mode,
    or a negate bit on the `SFPMAD` before it; by a value exact as BF16 it is `SFPMULI`, and an add of one is
    `SFPADDI`. `1.0f - y` is an `SFPADD` from LReg 10 with the product negated. A product used once in a
    subtraction is one `SFPMAD` with a negate bit. A Horner coefficient of exactly 1.0 is read from LReg 10 with
    no load. A folded constant can also renumber every LReg of a kernel (xielu with both alphas 1.0).

18. **The LRegs are the compiler's allocation, and it changes more often than the source suggests.** The same
    function has other LRegs in each template instance (a 16-bit Dst adds one rounding instruction and three
    LRegs move), in each kernel it is inlined into (the reciprocal, the exponentials and the logarithm, each in up
    to a dozen callers), and by the number of vectors: under `#pragma GCC unroll 8` a call over a face (eight
    vectors) is straight-line code on other LRegs than the loop over a tile, and its last vector differs again,
    because the LRegs of constants loaded before the first vector are free by then. The ports write a vector's
    instructions once, over a table of LRegs (a `const` struct, a trait's associated constants, or const
    generics, all of which `tti!` accepts), and the tables are the compiler's allocations, one per recorded form.

19. **Conditions.** A `v_if` at top level is a compare, the body and `SFPENCC`. Nested, it is `SFPPUSHC`, compare,
    body, `SFPPOPC`, unless it is the last statement of the enclosing block: then it only narrows the lanes and one
    `SFPENCC` ends both. A `v_else` is `SFPCOMPC`. An inlined helper's `v_if` takes either shape by where its
    caller stands. `a == c` on floats is two `SFPLE`; `a < b` is `SFPGT` with the operands exchanged; an integer
    `v > 0` is `SFPIADD` in subtract mode on a copy. A value assigned before a `v_if` (`result = 0.0f`) can show
    up inside it, as an all-lanes `SFPMOV` just before the first conditional write.

20. **`SFPNOP` is not added by rule on Blackhole.** Most of the compiled kernels have none: an `SFPMAD` result is
    read by the next instruction in nearly every one. The compiler's one recurring `SFPNOP` is between an
    `SFPMUL` or `SFPMAD` and an `SFPSWAP` that reads its result. The hand-written C++ kernels keep theirs, and the
    Rust issues each kernel's as the C++ has them.

21. **Replay.** GCC's replay pass, and the hand-scheduled kernels, record a repeated stretch in the replay buffer
    and play it back. No Rust operation writes the replay buffer; each issues the stretch again (the stretch
    cumsum replays is a function, called where the C++ replays it). The reason is instruction gathering: the
    host-only test `kernels/test_gathering_config.py` builds with gathering on and fails any replay record not
    bracketed by `disable_gathering()` / `enable_gathering()`, scanning the whole math ELF, Rust code included.
    So raw instruction streams differ between the builds, and the comparison is made on executed instructions,
    with every replay resolved.

22. **Load macros.** The C++ kernels of four headers (reciprocal, the approximate exponentials, max and min,
    signbit) are `SFPLOADMACRO` schedules: the init writes instruction templates and sequences, and each load then
    runs up to four instructions on the SFPU's sub-units behind the instructions that follow it. They are ported
    as they are, with the configuration's fields named in `isa_llk.rs` (`macro_step`, `macro_sequence`,
    `macro_ctrl`).

23. **Init layering.** The test's dispatcher issues the once-a-kernel SFPU init, then the operation's init. The
    no-callback form of the metal init is init-once plus the op's own init; the callback form is SFPCONFIG plus a
    counter reset plus the callback. The two overlap: square writes the SFPU control register twice, and
    hardsigmoid writes it twice and resets the row counters twice. The Rust does the same.

24. **Load and store format 0** follows the thread's configuration: FP32 with a 32-bit Dst, else BF16 or FP16 by
    the SrcB format. So one kernel serves every Dst format. A whole-tile BF16 kernel applies when the SrcB format
    is `Float16_b`, `Bfp8_b`, `Bfp4_b` or `Bfp2_b`. Integer kernels name their format (`SfpFormat::Int32`).

25. **Not everything is an SFPU instruction.** rand seeds the hardware generator with a plain store to a config
    register and waits 600 `SFPNOP`s. The emulator's trace shows register accesses beside the instructions, which
    is how that was seen.

### The test harness

26. **The SFPU test's frame differs from the datacopy test's.** Its math init order is datacopy init, pack sync,
    hardware configure, op init. Its datacopy call always passes a four-face shape, and its pack configure leaves
    the face count at four whatever the variant's.

27. **Profiler zone ids hash file and line.** While the Rust tests shared a source file with the C++ ones, the
    C++ tests' zones had other ids than on main for that reason alone. The Rust tests now have their own driver
    files, and the C++ tests are main's files again.

28. **`test_eltwise_unary_sfpu_bf16_<op>.py` use another source** (`eltwise_unary_sfpu_bf16_sweep_test.cpp`), so
    they say nothing about the Rust kernels. `accuracy/test_sfpu_accuracy.py` does use the unary test's source,
    and so the Rust test.

29. **`tests/run_hardware_free.sh` calls plain `pytest`.** Put `tests/.venv/bin` first on `PATH`. It leaves three
    `pytest-report-hardware-free-*.xml` files in `tests/python_tests`.

30. **A launch on the card takes 30 to 100 ms.** The whole SFPU file, 2468 launches, runs in one to four
    minutes once compiled, by how busy the host is.

## Forms that are not ported

An operation is ported in the forms the test's launches run, and each of those is checked against the C++ build.
The forms below have no launch in `test_eltwise_unary_sfpu.py`. Where the table says "stops", the kernel has an
`llk_assert!` there; with asserts off it would run another form's code.

| Kernel | Not ported, or ported without a recorded stream to check it against |
|---|---|
| `comp`, `unary_shift`, `logical_not`, `unary_comp` | The data formats no launch runs: `comp` has the header's float and `Int32` kernels, `unary_shift` its `Int32` form, `logical_not` and `unary_comp` their float forms |
| `rounding_ops` | round with decimals other than 0, and an odd vector count (stops) |
| `log` | The natural logarithm on a vector count that is not a multiple of four, and base scaling other than base two (stops) |
| `exp` | The approximate forms of exp_with_base; a vector count other than 8 or 32 in one form (stops) |
| `rdiv` | The Trunc and Floor rounding modes |
| `unary_max_min` | The header's `DISABLE_SFPLOADMACRO` build |
| `celu` | A negative alpha (stops) |
| `elu`, `celu` | A slope or alpha other than 1.0, and elu's per-vector loop on a 16-bit Dst: written after the C++ source, no stream |
| `mish`, `erf` | The approximation mode (stops) |
| `softsign`, `gelu` (derivative) | The approximation mode: written after the C++ source, no stream |
| `i1` | The approximation mode: no launch, but equal word for word to a standalone compile of the C++ kernel |
| `tanh` | An odd vector count in the polynomial form (stops) |
| `tanhshrink`, `inverse_hyperbolic` (asinh, acosh) | A 16-bit Dst outside the whole-tile BF16 case (stops) |
| `tanh_derivative` | The table form with a precomputed tanh |
| `lgamma` | calculate_lgamma_adjusted and calculate_lgamma_stirling_fp32 |
| `remainder` | calculate_remainder_uint32_scalar |
| `unary_power`, `rpow` | calculate_unary_power_iterative; a call over eight vectors or fewer; in rpow on a 16-bit Dst, a base that is 0, 1, -1 or 0.8373, or exact as FP16 only |
| `softplus` | The FP32 kernel (the test builds the two-vector BF16 one); beta or threshold values other than the five recorded instances are written after the C++ source |
| `prelu`, `xielu` | A slope exact as FP16 only; xielu with one alpha 1.0, or a literal alpha the compiler folds another way |
| `erf`, `digamma`, `i1`, `expm1_cw` | The `INP_FLOAT32` builds of the C++ headers, which the test does not define |
| `rand` | A 16-bit Dst (stops, as the C++ `static_assert`); the per-row normalisation path and a seed of all ones are read off the assembly only |
| `polygamma` | Any instance but the twelve the test compiles (orders 1 to 11 with a 32-bit Dst, order 1 with a 16-bit Dst, over a whole tile, with the scale of its order): stops. The compiler's LRegs for an instance follow no rule, so each has a row of a table, read from its compiled kernel |

A constant of the test that the kernel takes as an argument (a slope, a divisor, a threshold) is loaded by
`sfpu::load_float` or `sfpu::load_int`, so another value takes sfpi's form of that value's load. Whether the rest of
the compiled kernel stays the same for another value was checked only where the table or a kernel's comments say so.

## What the compilers refused

Four tools translate something on the way from a kernel's source to the card: tt-lab's SFPU kernel compiler, rustc
with LLVM, the build around them, and the harness's `riscv-tt-elf-g++`. This is what each refused, with its message,
and what was done about it. Every entry was reproduced on 2026-12-24, and the build's own three on 2026-12-31,
after the build moved into the harness.

### tt-lab's SFPU kernel compiler

tt-lab writes its SFPU kernels in a small language and compiles them to Rust with `tools/sfpu.py`. The LLK's SFPU
kernels cannot be written in it as they are:

| Asked for | Why the LLK needs it | The compiler's answer |
|---|---|---|
| `sfpload(row, fmt='srcb')` | Format 0, which follows the thread's configuration, so that one kernel serves every Dst format | `fmt must be 'fp32' or 'bf16'` |
| `sfpload(row, fmt='fp16')` | A Float16 Dst | `fmt must be 'fp32' or 'bf16'` |
| `sfpload(row, addrmod=7)` | The LLK keeps address modifiers 6 and 7 for the SFPU; 0 to 3 belong to the Matrix Unit kernels | `addrmod must be an integer in 0..3` |
| `sfpabs(x)` | abs | `SFPABS has no struct in isa.rs`: the language has it, tt-lab's `isa.rs` does not |
| `sfple(x, t)`, `sfpgt(x, t)` | threshold, relu_min: the sign-magnitude compares sfpi's `v_if (a <= b)` compiles to | `unsupported SFPU instruction` |
| `sfpconfig(x, 12)` | square, relu_max, hardsigmoid: loading the programmable constants LReg 12 to 14 | `unsupported SFPU instruction` |
| `sfpshft(x, -16)`, `sfpand(x, y)` | square's rounding to BF16 | `unsupported SFPU instruction` |
| `incrwc(dst=2)` | Stepping the Dst row counter from one vector to the next (sfpi's `dst_reg++`) | `unsupported SFPU instruction` |
| `for i in range(32):` | A whole tile in one kernel | `unsupported SFPU instruction`: a kernel is straight-line, and the caller loops |
| `sfpnop()` | Placing a gap by hand, as the hand-scheduled C++ kernels do | `unsupported SFPU instruction`: the compiler places the gaps itself |

What it accepts comes close. A hardsigmoid on one vector, with the constants in LReg 12 and 13 as the C++ kernel
has them:

| C++ kernel, as compiled by sfpi (and the Rust port) | `tools/sfpu.py` |
|---|---|
| `SFPLOAD L0`, format 0, address modifier 7, offset 0 | `SFPLOAD L0`, format FP32, address modifier 3 (asked for), offset `row` |
| `SFPMAD L0 = L0 * L12 + L13` | the same |
| `SFPNOP` | the same, added by the compiler |
| `SFPSWAP VC=L10, VD=L0`, mode 1 | the same |
| `SFPSWAP VC=L0, VD=L9`, mode 1 | `SFPSWAP VC=L9, VD=L0`, mode 9 |
| `SFPSTORE L0`, format 0, address modifier 7, offset 0 | `SFPSTORE L0`, format FP32, address modifier 3 (asked for), offset `row` |
| `INCRWC`, Dst + 2 | none: the caller passes the next `row` |

The arithmetic is the same, and the compiler inserts on its own the `SFPNOP` the C++ kernel has by hand. A kernel
compiled this way should still run in the SFPU test's frame for the variants whose Dst format it names (address
modifier 3 holds no step there); that has not been tried. Its instruction stream would not equal the C++ kernel's,
though, and that equality is what the verification below rests on.

What was done: every operation is written by hand in `src/sfpu/`, instruction for instruction after the compiled
C++. The table above was made for the first eight operations; the rest need more that the language lacks (the lane
flag stack, the lookup instructions, load macros, integer formats).

### rustc and LLVM

| Asked for | The compiler's answer | What was done |
|---|---|---|
| tt-lab's `src/fw/hw.rs` for a TRISC | Nine times `error: register class 'freg' requires at least one of the following target features: d, f` | `helpers/hw.rs`, a TRISC's unsafe layer written after tt-lab's |
| A JSON target on the stable compiler | `error loading target specification: custom targets are unstable and require '-Zunstable-options'` | `RUSTC_BOOTSTRAP=1` and `-Zunstable-options`, as tt-lab's own build passes them. The sources use no unstable feature |
| `tti!` with a field known only at run time | `error[E0435]: attempt to use a non-constant value in a constant` | `push(..)`, which builds the word at run time and stores it to the instruction buffer |
| `tti!` with a constant that overflows a field `isa.rs` checks | `error[E0080]: evaluation panicked: an instruction field's value overflows the field` | Nothing: this is the check working. No such instruction is left |
| Inlining `SetAdcXx::word`, `WrCfg::word` and `PacrFields::word` at `opt-level=s` | No message: LLVM leaves them out of line, where the first two keep their run-time field checks and a call to `core::panicking::panic_fmt` | The inliner threshold of `-O2` (finding 3) |
| Dropping the field check for three values it cannot bound | No message: the check stays, and with it the panic path | An explicit mask at each of the three (finding 4) |
| A const generic argument computed from another, `f::<PASS, { (PASS % 2) * 4 }>()`, for a C++ template that does the same | `error: generic parameters may not be used in const operations` | The call sites name each pair of arguments with literals (cumsum) |
| A `macro_rules!` of `sfpu/mod.rs` used in a kernel file declared above it | `error: cannot find macro ... in this scope` | `pub(crate) use <macro>;` after the macro, which `use super::*` then brings in |
| A float multiply on run-time values | No message: `call __mulsf3`, libgcc's soft float, which the harness's link resolves | Kept out of the kernels but for polygamma's coefficients (finding 15) |

### The build and the repository's hooks

| Refused | The message | Why |
|---|---|---|
| An object that can reach a panic | `eltwise_unary_datacopy_test.rs (pack) reaches a panic path:` and the symbol it calls (`..4core9panicking9panic_fmt`) | `rust_kernels.py`: the panic is a call into Rust's core library, which is not linked (finding 9). Tried with the mask of finding 4 taken off the pack's tile index |
| An `isa.rs` other than the pinned commit's | `.../src/fw/isa.rs is not the isa.rs of tt-lab commit a253259... (tests/rust-version)` | `rust_kernels.py`: the kernels were checked against that file |
| A build with no Rust toolchain | `No Rust toolchain (rustc and rust-src 1.100.1) at ...: run tests/install_rust.sh, or set LLK_RUST_ROOT. LLK_EXTRA_DEFINES=LLK_NO_RUST builds the C++ tests alone.` | `rust_kernels.py`: a Blackhole build of a test written in Rust does not fall back to the C++ test by itself |
| The identifier `NUMER` <!-- codespell:ignore numer,inout --> | `FIXED:` and the commit fails | The repository's codespell hook runs with `-w` and rewrote it to `NUMBER` in the source. It also flags Rust's `inout`. Identifiers are named around it |

### Accepted without complaint

- GNU ld links LLVM's RISC-V objects with GCC's as they are, the Tensix instruction words included (they are
  `.4byte` data to both compilers), with no warning. The two compilers' attribute sections merge: an ELF with a
  Rust library in it reports version 2.1 of the base instruction set where a C++ one reports 2.0, and the same
  extensions.
- `riscv-tt-elf-g++` and GNU as also take LLVM's RISC-V assembly inside a C++ top-level asm block, which is how the
  first build brought the Rust in. With LLVM's own stack-note directive left in, GNU as warns twice and goes on.
- Charon reads the test crates (finding 7).

## Verification

The table below was run on 2026-12-24, on the kernels as they are here and the first build, which compiled the
crates ahead of pytest and brought them into the C++ sources as assembly.
[The build in the harness](#the-build-in-the-harness) is what was run again when the build moved.

| Check | Result |
|---|---|
| `test_eltwise_unary_sfpu.py` on a Blackhole card | 2465 passed, 3 expected failures (the test file's own marks on Reciprocal's 1/NaN edge cases), 688 skipped, 0 failed |
| `test_eltwise_unary_datacopy.py` on the card | 1205 passed |
| Launches that run the Rust code on all three threads | SFPU test: 2468 of 2468. Datacopy test: 1207 of 1207 |
| Tensix instructions and register accesses against the C++ build, SFPU test | 0 of 2468 launches differ on the unpack, math and pack threads, all 111 operations (math as executed instructions, every replay resolved: finding 21) |
| The same, datacopy test | 0 of 1207 launches differ, on all three threads |
| Each operation by itself, before its commit | Its launches on the card and the same comparison; the commit message has the counts |
| Planted bugs | The first port: `relu_max`'s `SFPSWAP` operands exchanged failed every ReluMax test that ran on the card. In the ports that followed, a wrong LReg or mode planted in a kernel showed up in the instruction comparison each time it was tried (a dozen kernels and more), in the launches that run that code |
| Host-only suite (`tests/run_hardware_free.sh`) | Passes but for `test_out_of_tree_contract_fixture_passes_on_the_installed_wheel`, which stops at `python -m pip`: the tests' venv has no pip. The gathering test passes. Not run on a clean tree for comparison |
| `build.sh --check` | Clean |

The instruction comparison is made on the host. An emulator of one TRISC runs each thread's ELF with the launch's
recorded run-time arguments and records every Tensix instruction and every memory-mapped access; the reference is
the `LLK_NO_RUST` build of the same sources. It shows that the two builds drive the Tensix identically, launch by
launch. It does not show timing: the threads are emulated one at a time. Where the two builds issue the same
instructions through different paths (a word placed in the code stream in C++, written to the instruction buffer
at run time in Rust), the comparison sees no difference and the timing on the card can differ.

Two more checks were made on the first port, when the Rust and the C++ test shared one source file (the C++ tests
are now main's files, unchanged):

- An `LLK_NO_RUST` build loads the same bytes as the original C++ test: all 1629 ELFs of the SFPU test, and 180
  of 183 of the datacopy test, the other three being the one profiler variant (finding 27).
- Wormhole compile-only builds of both test sources pass, with no Rust code in the ELFs.

Not repeated for this state: the accuracy test (`accuracy/test_sfpu_accuracy.py`), which passed for Hardsigmoid on
the first port.

### The build in the harness

Run on 2026-12-31, after the build moved into the harness and the Rust tests got their own drivers, against the
ELFs of the build before it (same kernels, same card):

| Check | Result |
|---|---|
| `test_eltwise_unary_datacopy.py` on a Blackhole card | 1205 passed |
| `test_eltwise_unary_sfpu.py` on the card | 2465 passed, 3 expected failures, 688 skipped, 0 failed |
| Launches that run the Rust code on all three threads | Datacopy test: 1207 of 1207. SFPU test: 2468 of 2468 |
| Tensix instructions and register accesses against the earlier build, raw | 0 of 1207 and 0 of 2468 launches differ, on all three threads |
| Section sizes of the ELFs against the earlier build | Datacopy test: equal in all 183, but for 9 bytes of profiler metadata in the three of the profiler variant (the driver's longer file name). SFPU test: 4 bytes less code in each of the 1629 (the function that held the assembly), all else equal |
| The C++ tests | `sources/eltwise_unary_datacopy_test.cpp` and `sources/eltwise_unary_sfpu_test.cpp` are the files of main at `54d2f9e17c4`, byte for byte |
| A planted bug with no step between the edit and pytest | `relu_max`'s `SFPSWAP` operands exchanged: all 70 ReluMax tests fail on the card and the 53 Hardsigmoid ones pass; restored, all 123 pass |
| A change to comments only | Every one of the 116 objects is byte-identical, under a new library name |
| Another install of the pinned toolchain (`tests/install_rust.sh` into an empty directory) | All 116 libraries byte-identical |
| `LLK_EXTRA_DEFINES=LLK_NO_RUST`, datacopy test | Compiles, no Rust symbol in the ELFs, and Rust is not looked for |
| Wormhole compile-only builds of both tests | Compile, no Rust symbol in their 99 and 1692 ELFs |
| The harness's object cache (`LLK_OBJ_CACHE`) | A datacopy variant built through it links the Rust library on all three threads |
| Host-only suite (`tests/run_hardware_free.sh`) | As before: passes but for the wheel test that needs pip |
| `build.sh --check` | Clean |

Not run in this state: perf, profiler and coverage builds, a gathering build, and the accuracy test.

### The Lean probe

Run on 2026-12-31, on the probe in `aeneas/` (its kernels are written from `src/sfpu/abs.rs` and `fmod.rs`):

| Check | Result |
|---|---|
| `aeneas/run.sh` from a clean checkout | Charon, Aeneas and Lean finish with no error: 30 seconds |
| What the three theorems rest on (`#print axioms`) | `propext`, `Classical.choice`, `Quot.sound`: Lean's own, no `sorry` |
| The Lean translation, evaluated, against the instructions the C++ build executes | Its words for 32 vectors are found whole in every recorded launch: fmod 8 of 8, abs 51 of 51 (26 with a 32-bit Dst, 25 in the BF16 form) |
| Planted bugs in the probe's Rust | fmod's `SFPPOPC` removed, or issued twice: the stack rule fails, the rest is proved. The 12-bit mask taken off `SFPIADD`'s immediate: the translation fails on an overflow when evaluated, and the statements about the encoders are not proved |
| The two written files after another run | `probe/src/sfpu.rs` and `lean/Probe/Properties/Fmod.lean` are the same bytes |
| Aeneas on the test crates as they are | Charon and Aeneas finish; bodies dropped for inline assembly: 18 in the datacopy test's pack thread, 16 in its unpack thread, 241 in a math thread |
| `tests/install_aeneas.sh` run again | Nothing is fetched |

Not checked: whether passing the thread to the real kernels changes the code of the card's build.

## What still needs to be done

Not covered yet:

- **The forms no launch reaches.** See [Forms that are not ported](#forms-that-are-not-ported). A kernel that is
  to replace its C++ header needs them, and a stream to check each against, which means a test that runs it or a
  standalone compile of the C++ kernel (several ports were checked that way for values the test does not use).
- **One port of each shared function.** The compiler gives an inlined function other LRegs in every caller
  (finding 18), and stream equality with the C++ build was the acceptance test. So the reciprocal is written out
  in about fifteen kernel files, an exponential in six and a logarithm in five, each on its caller's LRegs, and small
  helpers (`load_fp32!`, a rounding to BF16) are repeated in many files. A Rust kernel library that stands on its
  own would have one of each and give up equality of LRegs with sfpi's output; the check would then have to be on
  results, or on streams up to a renaming of LRegs.
- **Names.** Two names for one `SFPSHFT` mode (`SFPSHFT_NONE`, `SFPSHFT_BY_LREG`) and two ways to program a load
  macro's sequence (`sfpu::set_macro_sequence`, recip's `set_sequence!`) came from ports made side by side.
- **The other kernels.** Of the unpack, math and pack kernels, only the forms the two tests use are ported; each
  module's header comment says which. The binary and ternary SFPU kernels, and the SFPU operations the unary test
  does not sweep, are not ported.
- **The other build kinds of the SFPU test.** Perf and profiler builds, speed-of-light builds, `MM_THROTTLE` and
  transpose of faces take the C++ kernels.
- **Instruction gathering.** The Rust path has not run on a card with gathering on
  (`TT_METAL_ENABLE_GATHERING=1`). Only the host-only compile-and-scan test covers it.
- **Speed.** One early measurement of the datacopy test with the perf harness, on an earlier build of these
  kernels, gave the Rust `TILE_LOOP` 1.75 times the C++ cycle count at the median (one run each). It has not been
  repeated or looked into. For the SFPU kernels nothing was measured; an instruction a C++ kernel has in its code
  stream and the Rust writes at run time (`push`) costs RISC-V cycles the comparison does not show.
- **Stack headroom.** The datacopy unpack thread and polygamma's math thread peak at 424 of 512 bytes (finding 8),
  and nothing checks it at run time.
- **Wormhole and Quasar.** The C++ sources include the Rust only on Blackhole.
- **SFPU kernels from a compiler.** Writing them by hand after sfpi's output does not scale, and it ties the Rust
  to one compiler version's register allocation. Either tt-lab's `sfpu.py` learns what it refused above, or the
  LLK accepts kernels whose streams differ from the C++ ones and checks them by results alone.
- **A protocol check.** tt-lab's `fwcheck` can read the crates, but has no model of three TRISCs and their
  semaphores (finding 7).
- **Proofs about the kernels themselves.** The Lean probe proves its statements about a copy of two kernels with
  the thread passed along ([From the kernels to Lean](#from-the-kernels-to-lean)). For the real ones, `src/` has
  to pass the thread the same way (every function that issues an instruction takes it, and the thread's static
  variables move into it), and what that costs in the card's build has to be measured first. After that: the
  proof generator for kernels other than fmod, the rules to prove stated on the instruction stream, the errors
  Aeneas gives on a math thread as it is (ten, not looked into), and a model of more than one thread.

Before this can merge:

- **CI.** A Blackhole build of the two tests needs the Rust toolchain: `tests/install_rust.sh` in the job or in
  its image (three tarballs and one file, 93 MB). As it is, the two tests stop on Blackhole in CI with the message
  that names the script.
- **The harness outside a checkout.** `rust_kernels.py` reads the kernels, the config register header and
  `tests/rust-version` by their places in the tt-metal tree, and writes two source files the kernels mount by
  path into `tt_llk_blackhole/rust/_out/` (`isa.rs` and the config register fields). The harness installed as a
  wheel, or a read-only tree, is not covered.
- **Where the instruction structs live.** `isa.rs` belongs to tt-lab, which takes no pull requests (its
  `CONTRIBUTING.md`). The 35 LLK structs are here, in a second file. Either tt-lab's file grows them, or the LLK
  keeps its own complete file and stops depending on tt-lab's.
- **Fetch or copy.** The build reads `isa.rs` as tt-lab has it at a pinned commit: `install_rust.sh` fetches
  that one file. Copying it into tt-metal removes the second repository from the build (both are Apache-2.0).
- **The drivers.** A Rust test still has a C++ file: it reads the variant's constants from `build.h`, which is
  C++, and holds the harness's perf zones, which are C++ macros. The SFPU one also includes the C++ test for the
  builds the Rust test does not cover. A test with no C++ at all needs the harness to give the crate the variant's
  constants directly.
