<!-- SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# `operations` — goldens as pipelines of data-transfer blocks

An operation here does not compute its result. It declares the sequence of
transfers the hardware performs — L1 to src register, src to Dest, Dest to L1 —
and the result is whatever falls out of the end. Precision is lost at each
boundary because that is where silicon loses it.

Writing a test never touches the data-transfer blocks. Pick the golden for your
architecture and hand it tensors:

```python
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    DataCopySpec,
    get_golden,
)

result = get_golden(DataCopySpec(), QUASAR).run(stimuli, in_format, out_format)
```

## Contents

The machinery sits at the top level; the operations themselves are in
`pipelines/`, because they are the content and everything else is the engine
that runs them.

| File | What is in it |
|---|---|
| `chain.py` | `Chain`, `Step`, `Registers`, `StageRecord` — the execution engine. No hardware. |
| `golden.py` | `Golden`, `OpConfig` — turns blocks into chainable steps, and runs them. |
| `arch.py` | `ArchProfile`, the three architectures, and the per-architecture factories |
| `specs.py` | `Op`, and one frozen spec per operation naming its arguments |
| `pipelines/datacopy.py` | `DataCopyGolden` |
| `pipelines/matmul.py` | `MatmulGolden` |
| `pipelines/eltwise.py` | `EltwiseBinaryGolden` |
| `pipelines/reuse_dest.py` | `EltwiseBinaryReuseDestGolden` |

Layering, each knowing strictly less about the hardware than the one below:

```
chain.py      Chain · Step · Registers     no hardware at all
                     ↓
golden.py     Golden · OpConfig            blocks → steps   ──self.blocks──▶  DataTransferBlocks
                     ↓                                                               ↓
pipelines/    DataCopyGolden · MatmulGolden · …             QuasarArch · WormholeArch · BlackholeArch
                     ↓
arch.py       QUASAR · WORMHOLE · BLACKHOLE  profiles, and one factory per op
```

---

# `chain.py`

## `Registers`

The named slots a chain passes between steps. Holds whatever a step puts there —
L1 byte buffers, src tensors, Dest, counters. **No slot is special.**

Steps address slots **by name**, not by passing values along. That is deliberate:
a math op reads two src registers plus a Dest slot, and a feedback op reads the
slot it is about to write, neither of which a value-passing pipeline expresses.

Slots are typed, not strings. `Reg` is the fixed set of src registers
(`Reg.SRC_A`, `Reg.SRC_B`, `Reg.SRC_S`), and three indexed slots name the rest:
`In(operand, tile=0)` is one tile of one operand's L1 buffer, in L1 order,
`Dest(tile=0)` is the Dest tile one output tile accumulates in, and
`Out(tile=0)` is that output tile packed back to L1. A mistyped member fails
where it is written rather than on whichever path happens to run that step.

`str()` gives the name a trace prints: `srcA`, `in0`, `in0_t1`, `dest_t2`,
`out_t3`. Tile 0 keeps the plain `in0`, `dest` and `out`, so a single-tile
op's trace stays uncluttered.

| Member | Notes |
|---|---|
| `Registers(slots=None)` | Construct from a mapping: `Registers({In(0): buf})`. Not keyword arguments, because a slot is a `Reg`, `In`, `Dest` or `Out`, not an identifier. |
| `regs[name]` | Raises `KeyError` naming the available slots if nothing wrote it. |
| `regs[name] = value` | Any type. |
| `name in regs` | |
| `regs.get(name, default=None)` | **Does not raise.** Returns the default. |
| `regs.names()` | Sorted slot names. |

> `get` versus `[]` matters: a step using `get` on an unwritten slot proceeds with
> `None` instead of failing. See the `accumulate` note under `src_to_dest`.

## `Step`

A dataclass. Four fields, one of which does the work.

| Field | Type | Role |
|---|---|---|
| `name` | `str` | Display only — the trace and `Chain.__repr__`. Factories build it as `f"l1_to_srcA({source})"` so a trace says *which* buffer. |
| `run` | `Callable[[Registers], None]` | The work. Takes the whole namespace, returns nothing — a step **writes into** the registers rather than returning a result. |
| `reads` | `Sequence[Slot]` = `()` | Declaration, and it is consumed: `dry_run` checks it, `Chain.unread` inverts it, and `run`/`run_l1` raise on a staged value no step reads. |
| `writes` | `Sequence[Slot]` = `()` | Declaration. Used by `dry_run` and to decide what the trace prints. |

`reads` and `writes` are **not enforced against what `run` actually touches** —
`run` can reach any slot, and one that touches an undeclared slot still works,
but its trace omits the change and `dry_run` stops being sound.

The declarations are read by two checks, in opposite directions:

| Check | Catches |
|---|---|
| `Chain.dry_run(available)` | A step reading a register nothing wrote — a typo or an out-of-order chain, found without running any arithmetic. |
| `Chain.unread(available)` | The quieter mistake: a value *staged* that no step ever reads, so the run completes and answers from less input than it was given. `run` and `run_l1` both raise on it. |

Steps are built by closure, so configuration lives inside `run` rather than in
extra fields:

```python
def l1_to_srcA(self, cfg, source=In(0), into=Reg.SRC_A, index=0, src_format=None):
    l1_format = cfg.in_formats[index]          # resolved at build time

    def run(regs):                              # called later, by the chain
        regs[into] = self.blocks.l1_to_srcA(
            regs[source], l1_format, src_format, geometry=cfg.geometry
        )

    return Step(f"l1_to_srcA({source})", run, reads=(source,), writes=(into,))
```

## `Chain`

An ordered list of steps run over shared registers. Build by construction or
with `then`. A pipeline that wants a loop writes a Python one and calls `then`
per iteration, which is what every pipeline here does, since each iteration
needs its own input slots.

| Member | Notes |
|---|---|
| `Chain(steps=())` | |
| `.then(*steps)` | Appends, returns `self`, so calls read left to right. |
| `len(chain)`, `iter(chain)` | |
| `repr(chain)` | `Chain(l1_to_srcA(in0) -> datacopy -> dest_to_l1(out))` — what a failure prints. |

### `Chain.run(registers=None, *, result=None, trace=None, block=None)`

The whole engine:

```python
regs = registers if registers is not None else Registers()
for index, step in enumerate(self.steps):
    step.run(regs)
    if trace is not None:
        trace.append(StageRecord(index, step.name, tuple(step.writes), …))
return regs[result] if result is not None else regs
```

| Argument | Notes |
|---|---|
| `registers` | Pre-populated namespace. A fresh one if omitted. |
| `result` | Return just this slot instead of the whole namespace. `Golden.run` takes the whole namespace and reads every `Out` tile. |
| `trace` | A list **you** own; the chain appends one `StageRecord` per step, in place. `None` (default) skips the machinery entirely. |
| `block` | Tags each record with a block index. `Golden.run` runs one chain over every output tile, so it leaves this `None`. |

The check is `if trace is not None`, not `if trace` — an empty list is falsy, and
an empty list is the only sensible thing to pass.

### `Chain.dry_run(available=())`

Static check: walks the chain tracking a **set of slots** and reports every
step that reads one nothing has written yet. Calls no `run`, needs no data,
touches no torch. Returns a list of problem strings; empty means sound.

`available` must be seeded with the slots the caller pre-loads, or the inputs
look like problems:

```python
chain.dry_run()                                     # 3 false positives
chain.dry_run([In(0), In(1), In(1, 1)])              # []
```

Limits: it checks **ordering only** — nothing about formats, tile indices,
operand order or arithmetic — and it is only as good as the `reads`/`writes`
declarations.

## `StageRecord` and `summarise`

One record per *executed* step, appended to `trace`. A `Step` is persistent and
reusable; a record is created fresh on each execution, so one step can produce
many records.

| Field | Notes |
|---|---|
| `index` | Position **within one chain run** — it restarts at 0 for each block of a multi-block op. |
| `name` | Copied from the step. |
| `writes` | Copied from the step, as a tuple. |
| `summary` | `summarise()` of each written slot, **as a string computed at that moment**. |
| `block` | Which block of a blocked run the step came from, `None` outside one. The index restarts each block, so without this two blocks read as one repeating chain. |

That `summary` is text, not a tensor reference, is the point: `dest` is
overwritten repeatedly, so a reference would show the final value in every row.

`summarise(value)` formats by type — `(1024,) torch.float16 [0, 0.9922]` for a
tensor (shape, dtype, finite range), `1056 B` for a list or bytes, `repr`
otherwise. `__str__` pads to fixed columns so records line up:

```
 0. l1_to_srcA(seed)         -> srcA       (1024,) torch.float32 [8.637e-05, 0.9995]
 1. datacopy(A2D)            -> dest       (1024,) torch.float16 [8.637e-05, 0.9995]
 2. dest_to_srcA(dest)       -> srcA       (1024,) torch.float32 [8.637e-05, 0.9995]
 3. l1_to_srcB(in1)          -> srcB       (1024,) torch.float16 [0.002256, 1]
 4. reuse_dest:elwmul        -> dest       (1024,) torch.float16 [0, 0.9883]
 ...
 8. dest_to_l1(out)          -> out        1056 B
```

Read it as a story — above, Dest's minimum collapses to 0 at step 3, so you know
which transfer drove values under the flush threshold rather than only that the
final answer differed.

---

# `golden.py`

## `OpConfig`

How one invocation is configured. **Not** a register file: these are the knobs
the chain is *built* from, fixed before it runs. Data flows through `Registers`.

| Field | Default | Notes |
|---|---|---|
| `in_formats` | required | L1 format per operand. |
| `out_format` | required | L1 format to pack to. |
| `dest_format` | required | **Cannot be inferred from `out_format`.** Dest follows the *unpacker's* output, i.e. the input format. Derive it with `blocks.dest_format_for(in_format, dest_acc)`. |
| `geometry` | `Geometry()` | The run's tile shape (`num_faces`, `face_r_dim`) and L1 layout flags, passed as `geometry=` to every block call. An op whose operands differ in shape overrides it per operand with `operand_geometry` and `output_geometry`. |
| `tiles_per_output` | `1` | Input tiles folded into one output tile. *How* they fold is the operation's business. |
| `output_tiles` | `1` | Output tiles the chain produces, one `Out` slot each. |
| `layout` | `FoldLayout()` | An instance of the op's `LAYOUT` as the run passed it, read as attributes (`cfg.layout.ct_dim`), for a chain whose indexing needs more than the two counts above (matmul's `ct_dim`, reuse-dest's `output_tiles_in_block`). |
| `pack` | `PackEffects()` | The packer's effects, below. |

`PackEffects` fields:

| Field | Default | Notes |
|---|---|---|
| `relu_type` | `NoRelu` | Packer ReLU. |
| `relu_threshold` | `0.0` | Narrowed to the packer register's 16 bits before comparison. |
| `edge_mask` | `None` | `PackEdgeMask`. |
| `stoch_rnd` | `No` | Accepted, but only `No` is reproducible — anything else returns round-to-nearest and warns. `Fpu` included: it randomises the Dest write, not the pack. |

## `Golden`

| Member | Notes |
|---|---|
| `arch` | The `ArchProfile` this golden runs on: which blocks to use. Supplied by the factories in `arch.py`. |
| `op_name` | Used as the math step's trace name. |
| `Golden(arch=None, blocks=None)` | `blocks` overrides the profile's blocks, for a test driving one architecture's op through another's. Raises a pointed `TypeError` if neither is given, so using an arch-independent class by accident fails loudly. |
| `build_chain(cfg)` | **Abstract.** Every op declares its own pipeline, **over every output tile**: output tile `t` packs into `Out(t)`, and the chain names the `In(operand, tile)` slots it reads. Which inputs feed which output is the chain's to say, so no op overrides `run`. |
| `LAYOUT` | The frozen dataclass of the op's tile grid: `FoldLayout` (`num_tiles_per_output`) here, `MatmulLayout` (`rt_dim`, `ct_dim`, `kt_dim`, `tile_dims_A`, `tile_dims_B`) for matmul, `ReuseDestLayout` (`inner_dim`, `output_tiles_in_block`) for reuse-dest. An instance is `run`'s `layout` argument. Each has a `tiles_per_output` property, the input tiles folded into one output tile: `num_tiles_per_output`, `kt_dim` and `inner_dim`. |
| `output_tile_count(layout, operand_tiles)` | Checks the operands fit the layout and returns how many output tiles the run produces. The default folds `num_tiles_per_output` consecutive tiles of every operand, so operands must be the same size. |
| `operand_geometry(layout, geometry, operand)` | The tile shape of one operand in L1. The run's `geometry` by default. Matmul takes it from `MatmulLayout.tile_dims_A` and `tile_dims_B`, since A and B tiles can differ. Every unpack step, `run` and `pack_stimuli` ask it. |
| `output_geometry(layout, geometry)` | The same for the output, asked by `dest_to_l1` and `run`. Matmul's is `tile_dims_A[0] x tile_dims_B[1]`. |
| `READS_EVERY_INPUT` | `True`: `run` refuses a staged input tile the chain never reads. Reuse-dest says `False`, because one operand comes from Dest and the device never unpacks most of the other's tiles either. |
| `source(operand, tile=0)` | The `In` slot holding one tile of one operand: `In(0)`, `In(1)`, then `In(0, 1)`, `In(0, 2)`. |

### Step factories

Each returns a `Step`; none does work. Common arguments: `cfg`, `source` (slot
read), `into` (slot written), `index` (which entry of `cfg.in_formats` applies).

| Factory | Default `source` → `into` | Notes |
|---|---|---|
| `l1_to_srcA(cfg, source=In(0), into=Reg.SRC_A, index=0, src_format=None)` | `in0` → `srcA` | `src_format` overrides the storage format the unpacker lands it in. `None` goes through `_default_src_format`: the architecture's mapping, except that a Float32/Tf32 input under a Float16/Float16_b Dest takes the Dest format's family instead. |
| `l1_to_srcB(cfg, source=In(1), into=Reg.SRC_B, index=1, src_format=None)` | `in1` → `srcB` | |
| `l1_to_srcS(cfg, source=In(0), into=Reg.SRC_S, index=0, src_format=None)` | `in0` → `srcS` | Buffer must have been packed with `use_srcs=True`. SrcS's own format rules apply, with `dest_acc` taken from the width of `cfg.dest_format`. |
| `l1_to_dest(cfg, source=In(0), into=Dest(), index=0)` | `in0` → `dest` | Seeds Dest from L1, bypassing the src registers, so it keeps more mantissa. |
| `dest_to_srcA(cfg, source=Dest(), into=Reg.SRC_A, src_format=None)` | `dest` → `srcA` | Re-quantizes to a 19-bit datum. Conversion is driven by the **Dest** format. |
| `dest_to_srcB(cfg, source=Dest(), into=Reg.SRC_B, src_format=None)` | `dest` → `srcB` | |
| `dest_to_l1(cfg, into=Out(), source=Dest())` | `dest` → `out` | Applies Dest precision, ReLU, edge mask, then really packs. |

### `src_to_dest(cfg, fn, *, reads=(Reg.SRC_A,), into=Dest(), accumulate=False, name=None)`

The only factory taking a function. `fn(regs) -> Tensor` supplies the arithmetic
— the operation's business — while the block decides how the result lands in a
Dest slot.

| Argument | Notes |
|---|---|
| `fn` | Reads whatever slots it needs out of `regs`. |
| `reads` | Declared for the trace and `dry_run`; must match what `fn` touches. |
| `into` | Dest slot. |
| `accumulate` | Add to Dest's existing contents instead of replacing, and **round to Dest precision on every pass** — the FPU has an accumulate-enable bit, not a wide accumulator. The step's trace name gains `+=`, and `into` joins `reads`. |
| `name` | Trace label. Defaults to the operation's name, which is right for the step that *is* the operation; pass it where a chain has a second src-to-Dest step that is something else — the datacopy seeding a reuse-dest chain, or matmul's per-phase, per-K-face writes. |

### Running

#### `run(stimuli, in_formats, out_format, *, dest_acc=False, dest_format=None, num_faces=4, face_r_dim=16, dense_layout=False, trace=None, dest_out=None, layout=None, pack=None)`

Takes and returns what a test has: **tensors**. The blocks only handle L1 bytes,
so this is the adapter on either side, and nothing else. It is the same for every
op:

1. pack each operand once and stage every tile as `In(operand, tile)`
2. run the chain once
3. unpack the `Out` tiles in order

The op shapes the run only through `LAYOUT`, `output_tile_count` and its chain.

| Argument | Notes |
|---|---|
| `stimuli` | One tensor or a sequence, one per operand. Already tilized. |
| `in_formats` | One format applied to all operands, or one per operand. |
| `out_format` | Pack format. |
| `dest_acc` | Picks the 32- or 16-bit member of the Dest family. |
| `dest_format` | Explicit override; otherwise derived via `dest_format_for`. |
| `num_faces`, `face_r_dim` | Tile geometry. Matmul refuses anything but a full tile here, since its tile shapes come from `MatmulLayout`. |
| `dense_layout` | Say `True` if tensor stimuli came from `use_dense_tile_dimensions=True`. An L1 image states its own layout. |
| `trace` | List to collect `StageRecord`s. |
| `dest_out` | List to collect each output tile's Dest before the pack, to show beside a packed-output mismatch. |
| `layout` | An instance of the op's `LAYOUT`, for example `MatmulLayout(rt_dim=2, kt_dim=4)`. Defaults to `LAYOUT()`. Another op's layout class is a `TypeError`. |
| `pack` | A `PackEffects`. Defaults to none. |

> Do **not** pre-quantize stimuli to the output lattice. The stimuli and the
> golden go through the same packer, so they land on the same lattice by
> construction; pre-quantizing with a different rounding rule and then packing
> rounds twice.

#### `run_l1(l1_buffers, cfg, *, trace=None)`

Runs on real L1 buffers and returns the `cfg.output_tiles` output tiles' bytes,
skipping both conversions, for chaining operations the way a kernel does. A
sequence fills `In(0)`, `In(1)` and so on. A chain that reads more than tile 0
(`In(0, 1)` and up) needs a mapping or `Registers` keyed by **those slot
objects**, not by their names: `{"in0": buf}` is a different key and reaches no
step. The buffers are checked against the chain's inputs first, so a missing one
is named and an unused one is refused.

All three set `self.last_chain`, which failures print to show the pipeline that
actually ran.

---

# The fidelity decomposition

It is not here. The phase tables, `split_mantissa`, the operand windows and the
pre-carry flush describe the **FPU** — how many phases a fidelity runs, how wide
the multiplier is, when a product is flushed — so they live with the FPU, in
[`data_transfer_blocks/units/fidelity.py`](../data_transfer_blocks/units/fidelity.py).
An operation reaches them through the blocks' `fpu_*` methods; see
[The FPU computes](../data_transfer_blocks/README.md#the-fpu-computes) for the full account, including the
proof that the mantissa split is equivalent to the lightweight golden's
mask-and-reassemble.

What stays here is the *shape* of each pipeline — eltwise runs one accumulate
per phase, matmul nests a K-face loop inside each phase — because that is the
operation's business and the two genuinely differ.

---

# The operations

## `DataCopyGolden` — `pipelines/datacopy.py`

```python
for tile in range(cfg.output_tiles):
    if direct:   # unpacks_to_dest(...)
        chain.then(self.l1_to_dest(cfg, source=In(0, tile), into=Dest(tile)))
    else:
        chain.then(
            self.l1_to_srcA(cfg, source=In(0, tile)),
            self.src_to_dest(cfg, lambda regs: regs[Reg.SRC_A],
                             reads=(Reg.SRC_A,), into=Dest(tile)),
        )
    chain.then(self.dest_to_l1(cfg, into=Out(tile), source=Dest(tile)))
```

One output tile per input tile. A copy folds nothing, so `output_tile_count` refuses
`num_tiles_per_output` other than 1.

The dataflow with nothing in the middle. The first branch is the one case where
there is no src register in it at all: a 32-bit input at `dest_acc=Yes` lands
straight in Dest, where through SrcA a Float32 would lose mantissa and an Int32
be refused. Worth more than it looks: because
`dest_to_l1` really packs, a format-converting copy is **requantized onto the
output lattice**, which a golden that only casts dtypes is not.

## `MatmulGolden` — `pipelines/matmul.py`

```python
MatmulGolden(math_fidelity=MathFidelity.HiFi4, transpose_srcA=Transpose.No, arch=None, blocks=None, register_format_hint=None)
```

A matmul decomposes into fidelity phases exactly as an element-wise multiply
does — the multiplier is narrower than a src datum, so each pass multiplies a
different slice of the operands' mantissas and the partial products accumulate
in Dest. The only difference is that the partial product is a *matrix* product.

| Member | Notes |
|---|---|
| `OPERAND_REGISTERS` | Which src register each stimulus lands in, in argument order. `(Reg.SRC_B, Reg.SRC_A)` on every architecture. |
| `models_fidelity(cfg)` | The FPU's answer for this input format: its split has to be modelled, and the datums have to be floats. All three architectures model it, so `False` means an integer input, where the exact product is what the device gives too. |
| `_product(srcA, srcB, layout)` | The one place operand order lives, so a subclass inverting it overrides neither the exact nor the per-phase path. Takes operand pairs stacked on a leading axis and returns every K face's product of each, `(pair, k_face, datum)`. Arranges the registers into matrices and hands them to `blocks.fpu_sum_of_products`. |
| `k_face_product(regs, *, layout, k_tile, phases, phase_index, k_face)` | What one Dest write adds. The first write that reads a pair of src registers computes the products of every K tile, phase and K face in them in one batched multiply, and the later writes read theirs back from a memo. The writes stay one step each, as each rounds Dest. |
| `operand_geometry`, `output_geometry` | Each operand's tile shape from `MatmulLayout`, see "Tiny tiles". |
| `_default_src_format`, `_resolve_dest_format` | The hint's family for both src registers and a 16-bit Dest, see "2x register formats". Without a hint, the base class's. |

Module functions in `pipelines/matmul.py`, not class members, since no
architecture overrides them:

| Function | Notes |
|---|---|
| `k_faces(tile_dims_A, k_face_dim=16)` | How many MVMULs cover one tile's inner dimension: A's columns over 16, since SrcA's face is 16x16. 2 for a 32-wide K, 1 for a 16x16 tile, 1 with a 2x register format (`k_face_dim=32`). One Dest write each. |
| `face_order_permutation(dims)` | Index maps between a tile's face order and its logical matrix, for any tile shape. |
| `k_face_indices(tile_dims_A, tile_dims_B, k_face, k_face_dim=16)` | The `k_face_dim`-wide window of A's columns and `k_face_dim`-tall window of B's rows one MVMUL reads. |
| `k_face_windows(tile_dims_A, tile_dims_B, k_face_dim=16)` | `k_face_indices` of every K face, stacked, so one gather reads every window. |

### Accumulation: exact within one MVMUL, rounded at every Dest write

Two things the hardware rules out, both of which would be natural to assume:

- **No per-product denormal flush.** Products enter the sum-of-products network
  at the full combined width of both significands and never become FP lane
  results, so the no-denormal rule that governs a lane result does not reach
  them. This is the one place matmul and eltwise genuinely differ: there, each
  product *is* a lane result and the flush applies.
- **No per-MAC rounding.** The network is a wide fixed-point adder tree with
  guard bits, so it rounds once rather than per product.
  `blocks.fpu_sum_of_products` therefore sums in float64, so the model does not
  introduce a float32 accumulation error the hardware does not have.

But a single MVMUL is only `D[8,16] += B[8,16] * A[16,16]`, so a 32-wide inner
dimension takes **two** of them, and the second accumulates onto a Dest the
first has already rounded. `ADDR_MOD_3` advances K and rewinds Dest to the start
of the tile for exactly that, and the MOP nests the K-face replay inside the
fidelity-phase loop — `ckernel_template(1, FIDELITY_PHASES, TT_OP_REPLAY(...))`
in `_llk_math_matmul_mop_config_` — so the order is **phase-outer,
K-face-inner**.

The chain therefore emits one `src_to_dest` per (phase, K face) pair: 8 Dest
writes at HiFi4, not 4. Summing all 32 K terms before one Dest write drops a
rounding per phase. Measured on random bf16 input at `dest_acc=False`, that is
**263 of 1024 datums differing, 209 of them by exactly one bf16 ULP**; at
`dest_acc=True` the wider Dest absorbs it and nothing changes.

Each write goes through `src_to_dest`, which applies Dest precision and the
no-denormal rule as usual.

### Operand order

`run([arg0, arg1])` mirrors `_llk_unpack_matmul_init_(arg0, arg1)` and produces
`arg0 @ arg1`. What the caller passes never changes; the model's job is to get
right which register each operand rides, because that is what the mantissa split
is indexed by.

**Every architecture sends the first operand to SrcB and the second to SrcA**, so
this lives in the base class and no architecture overrides it. Wormhole and
Blackhole are not the mirror image of Quasar — `llk_math_matmul.h` says "D = in0
* in1, where in0 is loaded to SrcB and in1 to SrcA" on both, and
`llk_unpack_AB_matmul.h` agrees with "in0/inA - loaded to SrcB".

```python
OPERAND_REGISTERS = (Reg.SRC_B, Reg.SRC_A)   # init's arg0 → SrcB, arg1 → SrcA
def _product(self, srcA, srcB): return srcB @ srcA     # Dest = SrcB @ SrcA
```

Both halves are load-bearing and must agree. Either one alone transposes the
result into something wrong everywhere but still plausible-looking.

Flipping *both* is a no-op on the numbers, so a wrong routing paired with a
wrong order hides itself: with `(Reg.SRC_A, Reg.SRC_B)` and `srcA @ srcB` the product
is still `arg0 @ arg1`. It stops hiding as soon as the `mantissa_split` is
asymmetric, because the split is indexed by *register*, so the SrcA penalty
lands on the wrong operand. Wormhole and Blackhole are that case: they split
`(4, 6)` and their multiplier reaches only 9 of SrcA's 10 mantissa bits.

### Transposed SrcA

`MatmulSpec(math_fidelity, transpose_srcA=Transpose.Yes)` is the kernel's
`UNPACK_TRANS_FACES`. `_llk_unpack_matmul_` then unpacks every SrcA tile with
the unpacker's within-face transpose on and the faces in the order 0, 2, 1, 3,
which transposes each 32x32 tile. SrcA holds B, so each B tile is transposed
**where it sits** in the grid. That is not `B.T`, and on a non-square grid it
is not even the same shape. The chain passes `transpose=Transpose.Yes` to B's unpack
steps and leaves A's alone, because only SrcA can be transposed.

### Tiny tiles

`MatmulLayout(tile_dims_A=(rows, cols), tile_dims_B=(rows, cols))` gives each
operand its own tile shape, the way `test_matmul_tiny` sweeps them: A tiles of
1 to 32 rows by 32, B tiles of 32 by 16 or 32, and 16x16 by 16x16. The output
tile is `tile_dims_A[0] x tile_dims_B[1]`, a shape neither operand may have.
The layout refuses tiles whose inner dimensions differ. Which pairs the kernel
supports is the kernel's to check (`validate_matmul_tensor_shapes_` on Quasar).

The tile shapes reach the blocks through `operand_geometry` and
`output_geometry`, so each unpack reads its operand's own face count and face
height and the pack writes the output's. `pack_stimuli` takes the same `layout`
so the images it packs are the ones `run` reads.

The math is the full-tile case on smaller matrices. A K face is still 16 wide,
so a 16x16 tile takes one MVMUL per phase and every other shape two. With
fewer than 8 rows the FPU still writes 8 Dest rows per MVMUL, but the packer
reads only the tile's rows, so the extra rows never reach the result and are
not modelled.

A transposed SrcA needs a full B tile. The unpack refuses a partial one, as
the kernel's assert does, and `test_matmul_tiny` only transposes 32x32 B tiles.

### 2x register formats

`MatmulSpec(MathFidelity.LoFi, register_format_hint=DataFormat.MxFp4_2x_A)`
is the harness's `register_format_hint`. `SRC_2X_FAMILY` maps each one
modelled to its src family. With a hint both src registers hold the 2x format,
which changes three things:

| | Plain MxFp4 | `MxFp4_2x_A` | `MxFp4_2x_B` | Plain Int8 | `Int8_2x` |
|---|---|---|---|---|---|
| L1 input | MxFp4 | MxFp4 | MxFp4 | Int8 or Int4 | Int8 or Int4 |
| src family | Float16_b | Float16 | Float16_b | Int8 | Int8 |
| 16-bit Dest | Float16_b | Float16 | Float16_b | Int8 | Int8 |
| Dest writes per K tile | 2 | 1 | 1 | 2 | 1 |

SrcA expands two datums per element, so one MVMUL contracts the whole 32-wide
K and the kernel runs half the MVMULs per tile. Each K tile is then one exact
sum rounded once into Dest. With fp4 operands a Float16 Dest holds both halves'
sums exactly, so only 2x_B shows the single rounding, and only 2x_A shows the
wider Dest. An integer sum is exact in the Int32 Dest `test_matmul_int8_2x`
and `test_matmul_int4` run, so `Int8_2x` gives the plain Int8 result and the
hint only decides which kernel path is checked. Int4 widens to Int8 in the
unpacker, so Int8 activations by Int4 weights are an Int8 matmul too.

`MxFp4_2x_A/B` exist only on the 8-row arch and `Int8_2x` only on the 4-row
one. The golden does not know which arch it models, so the tests choose.

The golden refuses what the 2x path cannot run: a fidelity other than LoFi, a
transposed SrcA, a tile other than 32x32, and a 16-bit `dest_format` outside
the hint's family. Which L1 inputs a hint expands (the table's first row) is
checked by the harness before the golden is built, so the golden does not
repeat it. With `dest_acc`
Dest is 32-bit as usual. The 2x formats stay out of the architecture's L1 and
src tables. The pipeline asks for the family instead.

### Multi-tile operands

`rt_dim`, `ct_dim` and `kt_dim` are the fields of matmul's `MatmulLayout`. A is
`rt_dim x kt_dim` tiles and B is `kt_dim x ct_dim`, each row-major over its tile
grid, and `output_tile_count` refuses operands of any other size. Output tile `(r, c)`
reads A's tile `(r, k)`, which is `In(0, r * kt_dim + k)`, and B's `(k, c)`,
which is `In(1, k * ct_dim + c)`: the indices `_llk_unpack_matmul_` is called
with. The result is `rt_dim * ct_dim` tiles in the same order, so it compares
against `res_from_L1` with no re-tilize.

The kernel calls `_llk_math_matmul_block_` once per K tile and each call runs
the full fidelity MOP, so **K tile is the outermost loop**, outside phase and K
face. Dest keeps accumulating across K tiles: only the very first write replaces
it, and every write rounds to the Dest format, so a 16-bit Dest loses precision
per MVMUL, not per K tile.

Output tiles are independent, so the order the kernel walks them in, and how it
splits rows into Dest sections, does not reach the numbers.

### Cross-validation against the lightweight golden

`helpers.golden_generators.MatmulGolden` (note the trailing **s** — a different
module) also models matmul fidelity and is exercised by four passing suites, so
it is a useful offline reference. Over 3 seeds × 4 fidelities, 32×32, fp16:

| fidelity | agreement |
|---|---|
| LoFi | **bit-exact, 0/1024, every seed** |
| HiFi2 · HiFi3 | 0–3 datums, 1 ULP |
| HiFi4 | ~345/1024 datums, 1 ULP |

bf16 operands make fidelity a **no-op** (0/1024 change LoFi → HiFi4), as a
7-bit mantissa must.

**The HiFi4 gap is a discriminating prediction, not noise.** This model gives
HiFi3 == HiFi4, because phase 4's AL×BL falls below Dest resolution; the
lightweight golden's HiFi4 differs from its HiFi3. Hardware gave HiFi3 == HiFi4
*byte-identical* for eltwise reuse-dest — same phase machinery, same argument —
which favours this one, but it has not been checked for matmul. A matmul run at
HiFi3 and HiFi4 settles it.

## `EltwiseBinaryGolden` — `pipelines/eltwise.py`

```python
EltwiseBinaryGolden(operation=MathOperation.Elwadd,
                    math_fidelity=MathFidelity.HiFi4,
                    arch=None, blocks=None)
```

Add and subtract are exact — the FPU splits only **multiplies** into fidelity
phases, so a multiply runs one accumulate step per phase and the HiFi4 chain has
four of them.

| Member | Notes |
|---|---|
| `models_fidelity(cfg)` | `Elwmul` **and** the FPU says these datums decompose. Add and subtract are the op's own answer; the rest is the FPU's. |

A consequence worth stating: a **bf16 operand carries only 7 explicit bits, so its
low half is always zero** and every phase after AH_BH contributes nothing.
Fidelity is a no-op for bf16 and only changes the result for fp16, Tf32 and
Float32 sources.

### Fidelity details

The phase tables, the mantissa split and the pre-carry flush are the FPU's and
live with it — see
[The FPU computes](../data_transfer_blocks/README.md#the-fpu-computes).
`EltwiseBinaryGolden` carries none of them: `partial_product` hands the whole
phase to `blocks.fpu_partial_product`, so the multiply stays inside the unit
that defines how this device multiplies.

`partial_product(regs, *, phase, dest_format=None)` delegates; all the op
contributes is `dest_format`, which applies the flush.
Every phase reads the **original** `srcA`/`srcB` — feeding a phase the previous
phase's sliced operands zeroes every phase after the first and turns fidelity
into a silent no-op.

Unlike matmul, each product here **is** a lane result written to Dest, which is
why the flush applies at all. `apply` is the other half: where the split is not
modelled, and for add and subtract always, the whole operation is one
`blocks.fpu_elementwise` step.

## `EltwiseBinaryReuseDestGolden` — `pipelines/reuse_dest.py`

```python
EltwiseBinaryReuseDestGolden(operation=MathOperation.Elwadd,
                             math_fidelity=MathFidelity.LoFi,
                             reuse_dest_type=EltwiseBinaryReuseDestType.DEST_TO_SRCA,
                             arch=None, blocks=None)
```

Folds several input tiles into one output tile through Dest. Unlike an
accumulating op **nothing sums**: each pass *replaces* Dest with `srcA op srcB`,
and the feedback happens through the **operand** — one src register is loaded
from Dest rather than from L1.

```
l1_to_srcA(seed), datacopy(A2D)               # the seed reaches Dest through SrcA
repeat: dest_to_srcA, l1_to_srcB, math        # or the srcB mirror
dest_to_l1
```

The seed goes in through SrcA and a datacopy rather than `l1_to_dest`, because
that is the route the kernel takes: it pays the src register's quantization on
the way in, which `l1_to_dest` would skip.

The round trip is lossy on purpose: Dest is wider than a src register, so feeding
it back re-quantizes, and the chain models that where the hardware does it rather
than carrying full precision through the loop.

> **`DEST_TO_SRCB` swaps which stimulus is read.** The Dest feedback occupies
> SrcB, so the L1 operand must arrive through **SrcA** — the second stimulus
> tensor is never read and operand A multiplies against itself. Silent and total
> if you get it wrong.

### Layout: `inner_dim` and `output_tiles_in_block`

The fields of reuse-dest's `ReuseDestLayout`, because the kernel walks a block at a time.

| Argument | Notes |
|---|---|
| `inner_dim` | Input tiles collapsing into each output tile. |
| `output_tiles_in_block` | The inputs a given output tile consumes are **strided by this**, not contiguous: `block * inner_dim * otib + tile * otib + in_block`. |

The seed is operand 0's tile at the output tile's own position, `In(0, out)`,
so it needs no slot of its own. `READS_EVERY_INPUT` is `False`: one operand
comes from Dest, so most of the other operand's tiles are never unpacked, on
the device or here.

Pass a list as `run`'s `dest_out` to collect each output tile's Dest contents
**before the pack**. That separates "the math left a different value in Dest"
from "the packer treated the same value differently", a distinction the packed
output alone cannot make.

---

# Architecture bindings

There is no subclass. An architecture states its facts once in `arch.py`, and
every operation takes one as an argument:

```python
QUASAR = ArchProfile(ChipArchitecture.QUASAR, QuasarDataTransferBlocks)

golden = get_golden(EltwiseBinarySpec(MathOperation.Elwmul, MathFidelity.HiFi4), QUASAR)
```

The key is `ChipArchitecture`, the same handle `get_chip_architecture()` returns
and the same one `L1Support` already carries, so there is one spelling of the
name and `ArchProfile.name` derives from it. `get_golden` and every pipeline
take either that enum or the profile, and `profile_for` turns one into the
other, so a test that reads its own architecture at run time passes it through
unchanged:

```python
golden = get_golden(MatmulSpec(MathFidelity.HiFi4), get_chip_architecture())
```

Before this each fact was restated per operation — `blocks` in five files, the
Quasar mantissa split in three — so the file count grew as `ops x architectures`
for information that is `ops + architectures`.

| Architecture | Has | Lacks |
|---|---|---|
| Quasar | MX — `MxFp8R`, `MxFp8P`, `MxFp4`, `MxInt8`, `MxInt4`, `MxInt2`. Plain sign-magnitude `Int4`. | **No block float.** No `MxFp4_2x_A/B` — those are src-register formats, never L1 formats. |
| Wormhole · Blackhole | Block float — `Bfp8`, `Bfp8_b`, `Bfp4_b`, `Bfp2_b` | **No MX.** |

Available today: `Op.DataCopy`, `Op.EltwiseBinary` and `Op.Matmul` on all
three, and `Op.EltwiseBinaryReuseDest` on Quasar only.

## One factory, three registries

`get_golden(spec, arch)` is the only entry point. Neither the operation nor
the architecture is part of a name, so a test that resolves either at run time
hands it straight over, and a fourth architecture or a fifth operation adds no
functions.

What varies per operation sits in three tables beside it rather than in
branches inside the function. An if-chain there would grow a case per
operation, which is the shape this replaced.

| Registry | Holds | Adding a row means |
|---|---|---|
| `_PIPELINES` | the class each `Op` runs | a new operation |
| `_MODELLED_ON` | the architectures an `Op` has been checked on | claiming one |
| `_ARCH_PIPELINES` | a different class for one `(op, arch)` | an architecture's own chain |

`_MODELLED_ON` is an allowlist. An `Op` missing from it, or an architecture
missing from its row, is refused, so a new operation starts refused everywhere
rather than inheriting a claim nobody earned. Every pipeline will run on any
architecture and hand back numbers, which is exactly why the claim has to be
written down.

Each operation's arguments are a frozen spec dataclass in `specs.py`, such as
`MatmulSpec(math_fidelity)`, and the spec builds its pipeline. Nothing is
forwarded as `*args` or keywords, so a misspelled or missing argument fails at
the spec rather than leaving the pipeline on its default.
`test_every_operation_has_a_spec_matching_its_pipeline` reads each spec's
fields against the real `__init__` signature.

`_ARCH_PIPELINES` is empty today. The day Quasar needs its own datacopy chain it
gains one row, `(Op.DataCopy, QUASAR): QuasarDataCopyGolden`, and no caller
changes.

**`Op` is an enum rather than the pipeline class itself** for one practical
reason: a test that cross-validates imports both goldens into one namespace,
and the lightweight golden already exports `MatmulGolden`, `DataCopyGolden` and
`EltwiseBinaryGolden`. Passing the class would mean aliasing one side. An `Op`
member cannot clash.

## When an architecture differs

The chain is not fixed per operation. `build_chain` runs at call time with the
architecture's blocks in hand, so it already emits different shapes. Eltwise
emits one Dest write per fidelity phase and matmul nests a K-face loop inside
each phase, and both ask the blocks how many phases there are.

There are four ways to express a difference, in the order to reach for them.

1. **It is a question about behaviour.** Ask the blocks. `fpu_models_fidelity`
   and `fpu_phases` exist because fidelity needed them. If no method asks your
   question, add one to the blocks rather than answering it in the operation.
2. **It is which register, format or order.** Make it a class attribute, the way
   `MatmulGolden.OPERAND_REGISTERS` names which src register each operand rides.
   A subclass overrides the attribute and `build_chain` is left alone.
3. **The chain shape genuinely differs.** Subclass the operation, override
   `build_chain`, and add one row to `_ARCH_PIPELINES` keyed `(op, arch)`.
   Prefer naming the subclass for what differs rather than for the
   architecture, so `SrcSDataCopyGolden` rather than `QuasarDataCopyGolden`: a
   second architecture may want the same chain, and a name taken from the first
   then reads as a lie.
4. **The operation has not been checked there.** Add a row to `_MODELLED_ON`,
   the way `Op.EltwiseBinaryReuseDest` names Quasar and nothing else. Every
   pipeline will run anywhere and return numbers, so an unchecked pair has to
   be refused rather than documented.

**Never branch on `arch.name` inside `build_chain`.** That field exists so a
refusal can say which device refused. Branching on it puts hardware knowledge
back into the operations layer, which is the one thing this split is for, and it
hides the difference from anyone reading the registries.

---

# Adding an operation

1. Write the pipeline in `build_chain`, composing the step factories. Check it
   with `chain.dry_run([...pre-loaded slots...])`.
2. If the maths is not one of the existing `apply` implementations, pass your own
   `fn` to `src_to_dest`, and make `reads` match what it touches.
3. Add one `Op` member and its spec in `specs.py`, one `_PIPELINES` row in `arch.py`, plus a `_MODELLED_ON` row naming the architectures you actually checked. If the op multiplies, ask the blocks' `fpu_*` methods for the phases and the operand windows rather than carrying them.
4. Validate against silicon at **full Dest width first** — run with a `Float16`
   output so the packed result *is* Dest, and compare in ULPs. Only then move to
   an MX output, where a lattice step is hundreds of ULPs wide and will hide a
   real modelling error.

## What this package does not model

- **Stochastic rounding** — device-seeded; golden returns round-to-nearest.
  Compare with PCC.
- **The HiFi phase residual** — raising fidelity moves the device 88–93 % as far
  as it moves the golden, on both reuse-dest feedback paths, with the *maximum*
  movement matching exactly (which rules out a wrong phase weight, a wrong split
  and a wrong accumulation rounding mode — all three would move the extremes).
  Currently sub-tolerance. Rejected explanations, on the record:
  truncating Dest accumulation instead of RNE (drops max movement to 66 where
  the device measures 71); a fitted `2^-15` magnitude flush (fit the numbers
  well, no mechanism); per-operand mantissa asymmetry (WH/BH only, Quasar is
  symmetric); and mask-versus-subtract in the split (provably equivalent).
- **Whether the matmul AL×BL phase is observable** — this model says HiFi3 ==
  HiFi4; the lightweight golden says otherwise. Unresolved for matmul, though
  hardware agrees with this model for eltwise.
- **Multi-tile layout for sub-1024-datum tiles** — `Golden.run` lays tiles out
  back to back, which matches `write_matrix_w_tile_dimensions`
  (`use_dense_tile_dimensions=True`). The *default* `StimuliConfig.write_matrix`
  strides the source by `MAX_TILE_ELEMENTS` whatever the tile size, so the two
  only coincide at 1024 datums per tile, or on a single tile. `check_source_layout`
  raises for the rest rather than quietly computing on data the device never saw.
  An L1 image carries its own layout, so stimuli packed through `pack_stimuli`
  are accepted at any tile size.
