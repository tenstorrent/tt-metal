# Blackhole LLK kernels in Rust

This directory holds Blackhole low-level kernels written in Rust, and `tests/sources/rust/` holds two LLK tests
written in Rust on top of them. They run under the existing Python test harness, which is unchanged, and they are
built with public tooling only: Rust 1.100.1 and the [tt-lab](https://github.com/tenstorrent/tt-lab) repository.

State on 2026-12-24, on tt-metal main at `54d2f9e17c4`:

- The datacopy test (`test_eltwise_unary_datacopy.py`) runs entirely on Rust kernels on Blackhole.
- Eight float SFPU operations of the unary SFPU test (`test_eltwise_unary_sfpu.py`) run on Rust kernels: abs,
  negative, fill, square, threshold, relu_max, relu_min and hardsigmoid. That is 438 of the file's 2468 launches;
  the rest run the C++ kernels, from the same test source.
- Both files pass on a Blackhole card, and each thread of each Rust launch issues the same Tensix instructions and
  register accesses as the C++ build of the same test (see [Verification](#verification)).

Nothing here is tuned for speed, and nothing is wired into CI. This file says what is here, how to build it, what
was found on the way, [what the compilers refused](#what-the-compilers-refused), how it was checked, and
[what still needs to be done](#what-still-needs-to-be-done).

## Contents

| Path | What it is |
|---|---|
| `src/helpers/` | Hardware access (`hw.rs`, the only file with `unsafe`), `llk_assert!`, config register fields and writes, semaphores and mailboxes, MOP templates, GPRs, address modifiers, definitions |
| `src/helpers/isa_llk.rs` | The 18 instructions the LLK issues that tt-lab's `isa.rs` has no struct for |
| `src/kernels/` | Unpack (`unpack_a`, `unpack_tilize`), math (`math_eltwise_unary_datacopy`, `math_eltwise_unary_sfpu`), pack (`pack`), and the three `*_common` modules |
| `src/sfpu/` | The SFPU operations: `abs`, `negative`, `fill`, `square`, `threshold`, `relu`, `activations` |
| `rules.py`, `build.sh`, `asm_to_inc.sh`, `cfg_defines.awk`, `sfpu_ops.awk` | The build |
| `riscv32im-tt-bh-trisc-none-elf.json` | The rustc target for a Blackhole TRISC |
| `tests/sources/rust/*.rs` | The two test crates, and `helpers/mod.rs` with the harness's conventions |
| `tests/sources/rust/sfpu_ops/<SfpuType>.rs` | One file per ported SFPU operation: how the SFPU test calls its kernel (the Rust form of its branches in `sfpu_operations.h`) |
| `tests/sources/eltwise_unary_{datacopy,sfpu}_test.cpp` | The harness's entry points: they hand the variant's configuration to Rust |

About 2,800 lines of Rust kernels and helpers, 430 of them the LLK's instruction structs, and 700 lines of tests.

## Building and running

```sh
git clone https://github.com/tenstorrent/tt-lab ~/tt-lab     # or anywhere, with TT_LAB_PATH set
git -C ~/tt-lab checkout a253259647201d11520d7a7bc26c9d6787940ae4
# Rust 1.100.1 into ~/rust-1.100.1: the tarball commands in tt-lab's README, section "Build"

tt_llk_blackhole/rust/build.sh            # after every change to a .rs file, before pytest
tt_llk_blackhole/rust/build.sh --check    # formatting
```

`build.sh` looks for tt-lab at `TT_LAB_PATH`, then `~/tt-lab`, then beside the tt-metal checkout. A clean build
takes 9 seconds on eight cores, most of it Rust's `core` library, and a rebuild with nothing changed is immediate.

Then run the two test files the usual way. `LLK_EXTRA_DEFINES=LLK_NO_RUST` in pytest's environment builds the C++
kernels alone on Blackhole, which is the reference for every comparison below.

`build.sh` does not run from pytest, and the files it generates (`tests/sources/rust/gen/*.inc`) are not in the
repository. Until it has run, the two tests stop on Blackhole at an `#error` that names the command. The harness's
cache key for a variant does not include source content, so a stale `gen/*.inc` is used silently: rebuild after
every `.rs` edit.

## What comes from tt-lab

The work depends on tt-lab at commit `a253259` (2026-12-24) and takes these pieces from it:

| tt-lab piece | Use here |
|---|---|
| README's Rust recipe | The toolchain: `rustc`, `rust-src` and `rustfmt` 1.100.1 from Rust's own tarballs, no cargo, no installer |
| `make.py` | Runs the build. `rules.py` here is written for it, in the form of tt-lab's own `rules.py` |
| `src/fw/isa.rs` | The instruction encodings, used as the file is. The build copies it to `_out/tt_lab/isa.rs` after checking its SHA-256, and `helpers/mod.rs` mounts it as the module `isa` |
| `rustfmt.toml` | The formatting `build.sh --check` enforces |
| `src/fw/hw.rs` | The model for `helpers/hw.rs`: the `Instruction` trait, `push`, `swizzle` and the `tti!` macro are the same |
| `rules.py` | The model for the rustc command lines: `core` and `compiler_builtins` built from `rust-src` for a JSON target, `RUSTC_BOOTSTRAP=1` on a stable compiler |

Each of these is in the public repository at that commit. `isa.rs` is read from the checkout at build time and is
not in this tree. Three files here are written after their tt-lab counterparts and keep parts of them:
`helpers/hw.rs` (the `Instruction` trait, `push`, `swizzle` and `tti!`), the target file (tt-lab's BRISC target
with a TRISC's features and ABI) and `rustfmt.toml` (the same three settings). tt-lab is Apache-2.0, as this tree
is.

These pieces are not used, each for a stated reason:

| tt-lab piece | Why not |
|---|---|
| `src/fw/hw.rs` as a file | It is a BRISC's unsafe layer: float instructions (`fmadd.s`, `fcvt.w.s`) a TRISC does not have, L1 records, NoC waits, and a reference to the firmware's `constants.rs`. rustc refuses it for a TRISC |
| `src/fw/riscv32imf-tt-none-elf.json` | BRISC's target: F extension and the `ilp32f` ABI. A TRISC is RV32IM with Zba, Zbb and Zaamo, `ilp32` |
| `src/fw/tensix.rs` | The firmware's own Tensix layer, tied to its layout and its one-BRISC-drives-everything model |
| `tools/sfpu.py` | It refuses what the LLK's SFPU kernels need: see [tt-lab's SFPU kernel compiler](#tt-labs-sfpu-kernel-compiler) |
| `tools/fwcheck` | Its model is of tt-lab's firmware: see [finding 7](#the-public-tooling-as-a-base-for-llk-kernels) |

## How Rust gets through the unchanged harness

The harness hard-codes `riscv-tt-elf-g++` and compiles each test with one command per TRISC, feeding
`#include <sources/X.cpp>` and `trisc.cpp` on stdin. It has no hook for another compiler.

`build.sh` compiles each test crate once per TRISC (`--cfg trisc="unpack" | "math" | "pack"`), as a static library
to RISC-V assembly; the SFPU test's math thread is compiled once per ported operation instead (see below). `asm_to_inc.sh` wraps the assembly as a C++ top-level `__asm__(R"(...)")` block
in `tests/sources/rust/gen/<test>_<trisc>.inc`, less the directives that describe LLVM's own translation unit
(GNU as takes LLVM's assembly as it is, with a warning about a second stack note). The test's `.cpp` includes
that file, fills a `#[repr(C)]` configuration struct from the harness's generated headers and run-time arguments,
and calls two or three `extern "C"` Rust functions inside the harness's own zones.

Consequences:

- **Template arguments become run-time arguments.** The C++ kernels take Dst sync mode, FP32 Dst, unpack-to-Dst and
  the like as template arguments, known when a variant is compiled. The Rust is compiled before variants exist, so
  one build serves every variant of a test and the kernels branch on these at run time.
- **One math build per SFPU operation.** The exception is the operation itself. A build with every operation's
  kernel in it would not fit a TRISC's 16 KB of code, and the harness links without `--gc-sections`. So the SFPU
  test's math thread is compiled once per file of `tests/sources/rust/sfpu_ops/`, and the test's `.cpp` includes
  each build's assembly inside a branch on the variant's `SFPU_UNARY_OPERATION`, in a function that is never
  called: the C++ compiler keeps the assembly of the branch the variant's constants select and drops the rest.
  Which operations have a build is found with `__has_include`, so adding an operation adds files and changes none.
  A variant whose operation has no port carries no Rust at all.
- **A launch is all Rust or all C++.** The three threads decide from the same compile-time constants and run-time
  arguments. In the SFPU test the Rust path is taken when the operation has a port, the math format is a float
  format, and the build is a plain functional one (no profiler, no speed-of-light, no `MM_THROTTLE`, no transpose
  of faces). The frame runs an operation over the whole tile or per face (`VectorMode` R, C and RC).

## What we found

### The public tooling as a base for LLK kernels

1. **`isa.rs` works for a TRISC unchanged.** Its only dependency is `crate::hw::Instruction`, so a crate that uses
   it must name its unsafe layer `hw` at the crate root. The test crates do that with one line
   (`use llk::helpers::hw;`).

2. **`isa.rs` covers 25 of the 43 instructions these kernels issue.** It has 41 structs, for what tt-lab's
   firmware issues. The 18 the LLK needs beyond it are in `isa_llk.rs`: `NOP`, `DMANOP`, `MOP`, `ATGETM`,
   `ATRELM`, `SEMINIT`, `SEMPOST`, `SEMGET`, `SEMWAIT`, `RMWCIB`, `ELWADD`, `INCRWC`, `UNPACR_NOP`, `SFPSHFT`,
   `SFPABS`, `SFPAND`, `SFPLE`, `SFPGT`. The full `STALLWAIT` condition set, the LReg constant names and several
   mode names are there too. More kernels will add more.

3. **The encoders must be inlined, and at `-Os` three were not.** `isa.rs` checks some fields (`SETADCXX`, `SETADC`,
   `SETC16`, `SETDMAREG`, `WRCFG`): a constant word that overflows fails the build, and a run-time one panics. A
   TRISC has 16 KB of code, so these crates build at `opt-level=s`, where LLVM left `SetAdcXx::word`, `WrCfg::word`
   and `PacrFields::word` out of line. Out of line, a check cannot be dropped even when every caller passes a
   constant. `rules.py` therefore builds at `opt-level=s` with the inliner threshold of `-O2`
   (`-C llvm-args=-inline-threshold=225`). All encoders then fold into their callers, and the code is smaller for
   it: 3,242 instructions over the six thread builds, against 3,419 with the default threshold. Before the move to
   `isa.rs`, with unchecked encoders of the LLK's own, it was 3,226. The cost is stack: see finding 8.

4. **The field checks became a build-time guarantee.** `asm_to_inc.sh` refuses assembly that can reach a panic. With
   the encoders inlined, a checked field compiles only if the compiler can prove the value fits. Three run-time
   values needed an explicit mask for that: the X end of the whole-tile `SETADCXX` in the tilize unpack, the tile
   index of the pack's `SETADC`, and the Dst offset of the math `SETC16`. Without any one of them the build stops.
   The C++ macros do not mask these, so an out-of-range value there spills into the neighbouring field.

5. **One comment in `isa.rs` is the wrong way round.** `SfpSwap`'s doc comment says `a` gets the minimum. The word
   puts `a` in the hardware's VC field and `b` in VD, and with `SWAP_MIN_MAX` the ISA documentation gives VD the
   minimum. The card agrees: `relu_max` and `hardsigmoid` here pass with `b` taking the minimum, and `relu_max`
   fails with the two exchanged. The encoding itself is right, and tt-lab's own `sfpu.py` uses it the right way.

6. **`make.py` fits.** It is a generic build tool that reads a `rules.py`; nothing in it is specific to tt-lab's
   firmware. It ran here on Python 3.10, though tt-lab's README asks for 3.12 or later. It requires outputs under
   `_out/` beside `rules.py`, so the build tree is inside the source tree (43 MB, ignored by a local `.gitignore`),
   and `build.sh` copies the six `.inc` files to where the C++ sources include them.

7. **tt-lab's firmware checker reads these crates, but has no model for them.** `tools/fwcheck` replays tt-lab's
   firmware from its LLBC (rustc's MIR as JSON, written by [Charon](https://github.com/AeneasVerif/charon)) and
   checks its cross-tile protocols. Charon 0.1.343 translates `eltwise_unary_sfpu_test.rs` for each of the three
   threads with no error or warning, about 1,600 function declarations each. The replay engine's hardware model and
   `host_model.py` describe tt-lab's firmware (tiles, the NoC, the host), not three TRISCs meeting on semaphores, so
   checking LLK kernels this way needs a model of its own. Not attempted.

### Writing LLK kernels in Rust

8. **TRISC limits: code and data have room, the stack less.** A TRISC has 16 KB of code, 3,584 bytes of private
   data and bss, and 512 bytes of stack.

   | | Unpack | Math | Pack |
   |---|---|---|---|
   | SFPU test, code the Rust adds beside the C++ kernels | 1.8 to 2.0 KB | 2.6 to 2.9 KB | 1.6 to 1.9 KB |
   | SFPU test, largest image (C++ kernels alone) | 5.9 KB (3.8) | 10.6 KB (8.0) | 5.3 KB (3.4) |
   | Datacopy test, Rust in place of the C++ kernels | +1.1 to +2.8 KB | -1.1 to -0.3 KB | +1.0 to +1.4 KB |
   | Data and bss the Rust adds | up to 116 bytes | up to 144 bytes | up to 112 bytes |
   | Peak stack, SFPU test, Rust launches (C++) | 200 bytes (248) | 296 bytes (216) | 184 bytes (216) |
   | Peak stack, datacopy test, Rust (C++) | 424 bytes (312) | 360 bytes (328) | 296 bytes (296) |

   The datacopy unpack thread is the one to watch: 424 of 512 bytes, 48 more than before finding 3's change,
   because the tile loop's frame grew from 128 to 176 bytes. Nothing checks the stack at run time; these peaks are
   from emulating every recorded launch.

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

### Matching the sfpi-compiled SFPU kernels

The C++ SFPU kernels are sfpi code, so the instructions a call issues are the compiler's choice. The Rust
operations issue what the compiled C++ executes, in the same order. What had to be learned for that (sfpi 8.7.0):

14. **Constants.** 0.0, 1.0, -1.0 and 0.8373 are read from LReg 9, 10, 11 and 8 in place, or copied with
    `SFPMOV` (mode 2, all lanes) when a general LReg is needed, as before an `SFPCONFIG`. A value exact as BF16 is
    one `SFPLOADI` (mode 0), one exact as FP16 is one `SFPLOADI` (mode 1), and anything else is two: the low half
    (`USHORT`), then the high half (`UPPER`). A float known only at run time is always the two-instruction form.
    `sfpu::load_float` follows these except the FP16 form.

15. **Replay.** GCC's replay pass, and the hand-scheduled BF16 abs kernel, record a repeated stretch in the replay
    buffer and play it back. No Rust operation writes the replay buffer; each issues the stretch again. The reason
    is instruction gathering: the host-only test `kernels/test_gathering_config.py` builds with gathering on and
    fails any replay record not bracketed by `disable_gathering()` / `enable_gathering()`, scanning the whole math
    ELF, Rust code included. So raw instruction streams differ between the builds in 233 launches, and the
    comparison is made on executed instructions, with every replay resolved.

16. **Init layering.** The test's dispatcher issues the once-a-kernel SFPU init, then the operation's init. The
    no-callback form of the metal init is init-once plus the op's own init; the callback form is SFPCONFIG plus a
    counter reset plus the callback. The two overlap: square writes the SFPU control register twice, and
    hardsigmoid writes it twice and resets the row counters twice. The Rust does the same.

17. **Load and store format 0** follows the thread's configuration: FP32 with a 32-bit Dst, else BF16 or FP16 by
    the SrcB format. So one kernel serves every Dst format. The BF16 abs form applies when the SrcB format is
    `Float16_b`, `Bfp8_b`, `Bfp4_b` or `Bfp2_b`.

### The test harness

18. **The SFPU test's frame differs from the datacopy test's.** Its math init order is datacopy init, pack sync,
    hardware configure, op init. Its datacopy call always passes a four-face shape, and its pack configure leaves
    the face count at four whatever the variant's.

19. **Profiler zone ids hash file and line.** The C++ half of a hybrid source therefore gets different zone ids
    than the original file. This is the only difference between an `LLK_NO_RUST` build and the original C++ test.

20. **`test_eltwise_unary_sfpu_bf16_<op>.py` use another source** (`eltwise_unary_sfpu_bf16_sweep_test.cpp`), so
    they say nothing about the Rust kernels. `accuracy/test_sfpu_accuracy.py` does use the hybrid source.

21. **`tests/run_hardware_free.sh` calls plain `pytest`.** Put `tests/.venv/bin` first on `PATH`. It leaves three
    `pytest-report-hardware-free-*.xml` files in `tests/python_tests`.

## What the compilers refused

Four tools translate something on the way from a kernel's source to the card: tt-lab's SFPU kernel compiler, rustc
with LLVM, the build around them, and the harness's `riscv-tt-elf-g++`. This is what each refused, with its message,
and what was done about it. Every entry was reproduced on 2026-12-24.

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

What was done: the eight operations are written by hand in `src/sfpu/`, instruction for instruction after the
compiled C++.

### rustc and LLVM

| Asked for | The compiler's answer | What was done |
|---|---|---|
| tt-lab's `src/fw/hw.rs` for a TRISC | Nine times `error: register class 'freg' requires at least one of the following target features: d, f` | `helpers/hw.rs`, a TRISC's unsafe layer written after tt-lab's |
| A JSON target on the stable compiler | `error loading target specification: custom targets are unstable and require '-Zunstable-options'` | `RUSTC_BOOTSTRAP=1` and `-Zunstable-options`, as tt-lab's own build passes them. The sources use no unstable feature |
| `tti!` with a field known only at run time | `error[E0435]: attempt to use a non-constant value in a constant` | `push(..)`, which builds the word at run time and stores it to the instruction buffer |
| `tti!` with a constant that overflows a field `isa.rs` checks | `error[E0080]: evaluation panicked: an instruction field's value overflows the field` | Nothing: this is the check working. No such instruction is left |
| Inlining `SetAdcXx::word`, `WrCfg::word` and `PacrFields::word` at `opt-level=s` | No message: LLVM leaves them out of line, where the first two keep their run-time field checks and a call to `core::panicking::panic_fmt` | The inliner threshold of `-O2` (finding 3) |
| Dropping the field check for three values it cannot bound | No message: the check stays, and with it the panic path | An explicit mask at each of the three (finding 4) |

### The build

| Refused | The message | Why |
|---|---|---|
| Assembly that can reach a panic | `eltwise_unary_sfpu_test.rs (unpack) reaches a panic path:` and the calls | `asm_to_inc.sh`: the panic is a call into Rust's core library, which the harness does not link (finding 9) |
| An `isa.rs` other than the pinned commit's | `.../src/fw/isa.rs is not the isa.rs of tt-lab commit a253259... (rules.py)` | `rules.py`: the kernels were checked against that file |
| A build step that prints anything | The step's output, and the build fails | `make.py`: with `-D warnings` on rustc, a warning is an error either way |

### Accepted without complaint

- `riscv-tt-elf-g++` and GNU as take LLVM's RISC-V assembly inside a top-level asm block as it is, the Tensix
  instruction words included (they are `.4byte` data to both compilers). With LLVM's own stack-note directive left
  in, GNU as warns twice and goes on.
- Charon reads the test crates (finding 7).

## Verification

Everything below was run on 2026-12-24 with the sources as they are here; the generated `.inc` files of a clean
build are byte-identical to the ones that ran.

| Check | Result |
|---|---|
| `test_eltwise_unary_sfpu.py` on a Blackhole card | 2465 passed, 3 expected failures (Reciprocal, C++ path), 688 skipped, 0 failed |
| `test_eltwise_unary_datacopy.py` on the card | 1205 passed |
| `accuracy/test_sfpu_accuracy.py --op=Hardsigmoid` on the card | 14 passed, 4 skipped; all 14 on the Rust path |
| Launches that run the Rust code on all three threads | SFPU test: 438 of 2468. Datacopy test: 1207 of 1207 |
| Tensix instructions and register accesses against the C++ build, SFPU test | Unpack and pack: 0 of 2468 launches differ. Math: 0 differ as executed instructions; 233 differ in the raw stream, in replay use only (finding 15) |
| The same, datacopy test | 0 of 1207 launches differ, on all three threads |
| Planted bug: `relu_max`'s `SFPSWAP` operands exchanged | Every ReluMax test that ran failed on the card (10; the run stops at 10 failures) and the 10 Hardsigmoid tests that ran passed. Restored afterwards |
| Host-only suite (`tests/run_hardware_free.sh`) | Passes but for `test_out_of_tree_contract_fixture_passes_on_the_installed_wheel`, which stops at `python -m pip`: the tests' venv has no pip. Not run on a clean tree for comparison |
| `build.sh --check` | Clean |

The instruction comparison is made on the host. An emulator of one TRISC runs each thread's ELF with the launch's
recorded run-time arguments and records every Tensix instruction and every memory-mapped access; the reference is
the `LLK_NO_RUST` build of the same sources. It shows that the two builds drive the Tensix identically, launch by
launch. It does not show timing: the threads are emulated one at a time.

Two more checks were made before the move to tt-lab's tooling, and the files they depend on (the two `.cpp` test
sources) have not changed since:

- An `LLK_NO_RUST` build loads the same bytes as the original C++ test: all 1629 ELFs of the SFPU test, and 180
  of 183 of the datacopy test, the other three being the one profiler variant (finding 19).
- Wormhole compile-only builds of both test sources pass, with no Rust code in the ELFs.

## What still needs to be done

Not covered yet:

- **The other kernels.** Of the unpack, math and pack kernels, only the forms the two tests use are ported; each
  module's header comment says which. Eight of the 111 operations `test_eltwise_unary_sfpu.py` sweeps are ported,
  on float data only.
- **The other build kinds of the SFPU test.** Perf and profiler builds, speed-of-light builds, `MM_THROTTLE`,
  integer data and transpose of faces take the C++ kernels. The per-face vector modes are in the Rust frame, but no
  ported operation has a launch in one yet.
- **Instruction gathering.** The Rust path has not run on a card with gathering on
  (`TT_METAL_ENABLE_GATHERING=1`). Only the host-only compile-and-scan test covers it.
- **Speed.** One early measurement of the datacopy test with the perf harness, on an earlier build of these
  kernels, gave the Rust `TILE_LOOP` 1.75 times the C++ cycle count at the median (one run each). It has not been
  repeated or looked into.
- **Stack headroom.** The datacopy unpack thread peaks at 424 of 512 bytes (finding 8), and nothing checks it at
  run time.
- **Wormhole and Quasar.** The C++ sources include the Rust only on Blackhole.
- **SFPU kernels from a compiler.** Writing them by hand after sfpi's output does not scale. Either tt-lab's
  `sfpu.py` learns what it refused above (format 0, address modifiers up to 7, the compares, `SFPCONFIG`, the row
  counter), or the LLK accepts kernels whose streams differ from the C++ ones and checks them by results alone.
- **A protocol check.** tt-lab's `fwcheck` can read the crates, but has no model of three TRISCs and their
  semaphores (finding 7).

Before this can merge:

- **CI.** The harness's build needs no Rust, but producing the `.inc` files does. Either CI gains the toolchain
  (three tarballs and a tt-lab checkout; the build takes seconds), or the generated `.inc` files are committed. As
  it is, the two tests do not compile on Blackhole in CI.
- **Harness integration.** `build.sh` runs by hand. A harness that compiled the Rust itself, and keyed its cache on
  the result, would remove the stale-`.inc` trap.
- **Where the instruction structs live.** `isa.rs` belongs to tt-lab, which takes no pull requests (its
  `CONTRIBUTING.md`). The 18 LLK structs are here, in a second file. Either tt-lab's file grows them, or the LLK
  keeps its own complete file and stops depending on tt-lab's.
- **Checkout or copy.** The build reads `isa.rs`, `make.py` and `rustfmt.toml` from a tt-lab checkout at a pinned
  commit. Copying them into tt-metal removes the second repository from the build (both are Apache-2.0; `make.py`
  is MIT).
- **The hybrid test sources.** The two `.cpp` files carry both tests so that the C++ reference stays one define
  away. A merged version may want separate Rust tests instead.
