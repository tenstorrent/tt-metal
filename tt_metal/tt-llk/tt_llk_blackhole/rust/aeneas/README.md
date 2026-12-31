# From the Rust kernels to Lean: a probe

A first look at what [Aeneas](https://github.com/AeneasVerif/aeneas) gives the Rust LLK. Aeneas turns Rust into
Lean definitions: a function becomes a pure function, and a theorem about that function is a theorem about what the
Rust does, for every input. This directory takes two real SFPU kernels through that route and proves three
statements about them. It is a probe: nothing in `../src` depends on it.

```sh
tests/install_aeneas.sh                  # once: Aeneas, Charon, the Rust and Lean they run on, Mathlib
tt_llk_blackhole/rust/build.sh           # once: puts tt-lab's isa.rs in ../_out
tt_llk_blackhole/rust/aeneas/run.sh      # the whole route: 30 seconds the first time, 8 after
```

State on 2026-12-31: the route runs from a clean checkout, and the three statements below are proved. The probe is
run by hand: neither the test harness nor CI knows of it.

## Installing

`tests/install_aeneas.sh` puts everything in `tests/aeneas-toolchain/` (ignored by git), as `tests/aeneas-version`
pins it, each download checked against its SHA-256:

| Piece | From | Size |
|---|---|---|
| Aeneas, the Charon it was built with, and Aeneas's Lean library, compiled | Aeneas's nightly release `nightly-2026.12.31-f06cd91` | 0.5 GB |
| Aeneas's sources at that commit (documentation, tutorial, tests) | a shallow clone | 13 MB |
| The nightly Rust Charon runs on (the release names it: `nightly-2026-11-25`) | rustup 1.29.4 | 1.5 GB |
| Lean 4.38.0-rc2, which the Lean library names | elan 4.5.0 | 3.5 GB |
| Mathlib, which the Lean library is written on | Mathlib's own build cache | 8 GB |

Nothing is built from source, so no OCaml is needed: three minutes on a fast connection, about 14 GB. Lean goes to
`$ELAN_HOME` when that is set, else to an elan already at `~/.elan`, else into the same directory. The script
skips what is already done, and writes `env.sh` for a shell that runs `charon`, `aeneas` or `lake` by hand.
`run.sh` sources it, and takes another install from `AENEAS_HOME`. This Rust is a second one, beside the Rust
1.100.1 the harness builds the kernels with (`tests/install_rust.sh`): Charon is linked against one nightly's
compiler.

## Files

| Path | What it is |
|---|---|
| `run.sh` | The whole route |
| `make_probe.py`, `make_fmod_proof.py` | The two generators (next section) |
| `probe/src/hw.rs`, `lib.rs` | The probe crate's hardware layer and root, written by hand |
| `probe/src/sfpu.rs` | The two kernels with the thread passed along. Written by `make_probe.py` |
| `lean/Probe/Code/TypesExternal.lean`, `FunsExternal.lean` | What the opaque hardware layer means, written by hand |
| `lean/Probe/Properties/Stream.lean` | What every statement is written with: the words a thread was issued, `push`, the counted loop |
| `lean/Probe/Properties/Abs.lean` | abs's statement and proof, written by hand |
| `lean/Probe/Properties/Fmod.lean` | fmod's statements and proofs. Written by `make_fmod_proof.py` |
| `lean/Words.lean`, `Axioms.lean` | Two files `run.sh` has Lean evaluate: fmod's words for one vector, and what the theorems rest on |

The two written files are in the tree so that the kernels' text and the statements can be read without an install.
`run.sh` writes both again, to the same bytes while `../src/sfpu` and the pins stand. Aeneas's own output
(`lean/Probe/Code/Types.lean` and `Funs.lean`) is not in the tree.

## The route

| Step | Reads | Writes |
|---|---|---|
| `make_probe.py` | `../src/sfpu/abs.rs`, `fmod.rs`, `mod.rs` | `probe/src/sfpu.rs`: the kernels' own text, with the thread passed along |
| Charon | the probe crate, as rustc compiles it | `_out/probe.llbc`: its MIR |
| Aeneas | that file | `lean/Probe/Code/Types.lean`, `Funs.lean`: Lean definitions, 6,700 lines |
| Lean, evaluating `lean/Words.lean` | the definitions | the words fmod issues for one vector |
| `make_fmod_proof.py` | `Funs.lean` and those words | `lean/Probe/Properties/Fmod.lean`: statements and proofs |
| `lake build` | all of `lean/` | nothing: it checks every definition and every proof |

## What Aeneas needs changed

It reads safe Rust with no global state. The kernels in `../src` reach the hardware as a global: `tti!` is inline
assembly, `push` a store through a raw pointer, the thread's own state is in static variables. Run on them as they are
(Charon and Aeneas both finish), Aeneas drops the body of every function that issues an instruction through `tti!`:
18 in the datacopy test's pack thread, 16 in its unpack thread, 241 of about 800 in a math thread.

The probe's kernels are handed the thread as a value, `thread: &mut Thread` (`probe/src/hw.rs`). Aeneas then
writes a kernel as a function from the thread before to the thread after. The hardware itself stays one opaque type
with one opaque function, `Tensix::insn(word)`, and Lean is told by hand what they mean
(`lean/Probe/Code/TypesExternal.lean`, `FunsExternal.lean`, 28 lines): a thread is the list of words it was issued,
and issuing a word adds it at the end. Those two files and `hw.rs` are what a theorem takes on trust about the
hardware layer. The instruction structs are used as they are: `isa.rs` and `isa_llk.rs` are mounted unchanged.

## What is proved

For **every** thread state, **every** number of vectors and, for abs, either Dst width:

- `sfpu.abs.calculate.spec`: abs does not fail, and issues exactly the stated words (four per vector, or the
  whole-tile BF16 form's seven per pair, sixteen times).
- `sfpu.fmod.calculate.spec`: fmod does not fail, and issues exactly two opening words and 66 per vector.
- `sfpu.fmod.calculate.lane_stack`: fmod's stream keeps a rule on the lane-flag stack: started with an empty
  stack, no SFPPOPC is issued while it is empty, and it is empty at the end.

"Does not fail" covers what the Rust can panic on: every instruction's fields fit and no encoder's sum overflows.
Each theorem rests on Lean's own three axioms only (`run.sh` prints this); there is no `sorry`.

Two checks outside Lean:

- **The model against the real build.** Lean can run the translation. The words it issues for 32 vectors are found
  whole in the instructions the C++ build executes, as recorded from its ELFs, in every recorded launch: fmod 8 of
  8, abs 51 of 51 (26 with a 32-bit Dst, 25 in the BF16 form).
- **Planted bugs**, in the probe's Rust. With fmod's SFPPOPC removed, and with a second one added, everything else
  is proved again and the stack rule fails. With the 12-bit mask taken off SFPIADD's immediate the translation
  itself fails on an overflow when evaluated, and the statements about the encoders do not go through.

## How the proofs are made

`make_fmod_proof.py` writes fmod's whole file from two machine-made inputs, so no statement or proof of it is
written by hand. The proofs are one recipe: a push is one step whose word is shown by stepping through its encoder
and closing with arithmetic; a counted loop is one general lemma (`range_loop_issues`); a rule on words is decided
on the vector's words and carried over the repetition by induction. abs is the same recipe written out by hand.

## What was found on the way

- A `for` loop over a signed range (`0..16` is over `i32`) has no statements in Aeneas's Lean library; over `u32`
  it has. `make_probe.py` writes `0..16u32`.
- A static with interior mutability (`AtomicU32`) is translated as a constant with opaque accessors, which a proof
  could use to show that two reads agree across a write. Thread state has to be in the value passed along.
- Aeneas's arithmetic is checked: a sum that overflows fails. The card's build wraps. A proof that the kernel does
  not fail is a proof that nothing wraps, so the two agree where it matters.
- A lemma named inside an enum's namespace (`isa.SfpFormat.SrcB.disc`) sends Lean's simplifier into unbounded
  recursion when it is used. The lemmas about discriminants are named outside (`disc_SfpFormat_SrcB`).
- Unfolding all of a 37-instruction body at once exceeds the step tactic's limits; one step per push does not.
- On the kernels as they are, a math thread also gives errors this probe did not look into: seven "improperly
  typed constant value", three "invalid inputs for binop", and name clashes from cumsum's closures.

## What this is not

- Not a statement about the compiled code. The theorems are about rustc's MIR of the source. rustc and LLVM,
  Charon and Aeneas are trusted. The comparison with the recorded streams is a test of that, not a proof.
- Not a statement about what the instructions compute. The model knows a thread as the words it was issued.
- Not about threads meeting: one thread, no semaphores, no reads from the hardware.
- Not the kernels of `../src`: a copy with the thread passed along. For the real ones the same change is needed
  there, and whether it costs anything in the card's build has not been measured.
