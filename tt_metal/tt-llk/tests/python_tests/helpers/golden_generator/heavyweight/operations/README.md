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
| `golden.py` | `Golden`, `OpConfig`, `SfpuModel` — turns blocks into chainable steps, and runs them. |
| `arch.py` | `ArchProfile`, the three architectures, and the per-architecture factories |
| `specs.py` | `Op`, and one frozen spec per operation naming its arguments |
| `pipelines/datacopy.py` | `DataCopyGolden` |
| `pipelines/matmul.py` | `MatmulGolden` |
| `pipelines/eltwise.py` | `EltwiseBinaryGolden` |
| `pipelines/reuse_dest.py` | `EltwiseBinaryReuseDestGolden` |
| `pipelines/reduce.py` | `ReduceGolden` |
| `pipelines/mul_reduce_scalar.py` | `MulReduceScalarGolden`, the reduce tail of mul_reduce_scalar summing every Dest tile into one datum |
| `pipelines/sfpu.py` | `SfpuGolden`, and the SFPU ops it runs, each a transcription of a kernel's SFPU instructions. Today `Typecast`, `Fill`, `Square` and `BinopWithScalar` on one Dest tile, `Swiglu` on two, `Where`, `Lerp`, `Mac`, `Addcmul`, `Addcdiv` and `SnakeBeta` on three, and `Square` and `Add` on SrcS. Its `DestBlockOp` runs an op on a block of Dest tiles at once, as `SfpuReduce` and `SfpuMaxPoolWithIndices` do. `TileOp` and `SrcsTileOp` are the shapes of a one-tile op on Dest and on SrcS, so an op in its own module plugs in without this one importing it |
| `pipelines/sfpu_unary.py` | The unary SFPU ops on one tile, on Dest or SrcS. Today `Exp`, `Negative`, the exact float ops `Abs`, `Signbit`, `ZeroComp`, `Rounding`, `ReluMin`, `ReluMax`, `Lrelu`, `Clamp` and `Dropout`, `MathFunction` for the rest of the main family, and `UnaryMaxMin` |
| `pipelines/sfpu_binary.py` | `BinarySfpu`, the ops `call_binary_sfpu_operation_quasar` runs from two Dest tiles into a third |
| `pipelines/sfpu_reduce.py` | `SfpuReduce`, `calculate_reduce` folding Dest along a column or a row |
| `pipelines/sfpu_max_pool.py` | `SfpuMaxPoolWithIndices`, `calculate_max_pool_with_indices` taking a column-wise arg-max with an indices tile beside the values |
| `pipelines/sfpu_binary_bcast.py` | `SfpuBinaryBcast`, the column broadcast and fused normalisations of `ckernel_sfpu_binary_bcast.h`, and `SfpuMulBcastScalar`, the scalar multiply of `ckernel_sfpu_bcast_scalar.h` |
| `pipelines/sfpu_ema.py` | `Ema`, the column-wise exponential moving average of `ckernel_sfpu_ema.h` down a stream of Dest tiles |
| `pipelines/sfpu_cumsum.py` | `Cumsum`, the column-wise cumulative sum of `ckernel_sfpu_cumsum.h` in one Dest tile, or with `Scan.PRODUCT` the cumulative product |
| `pipelines/sfpu_reshuffle_rows.py` | `ReshuffleRows`, `ckernel_sfpu_reshuffle_rows.h`: each row of an input Dest tile added into the accumulator-tile row a mask names |
| `pipelines/sfpu_welfords.py` | `Welfords`, the running per-column mean and variance of `ckernel_sfpu_welfords.h` over a stream of Dest tiles |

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
(`Reg.SRC_A`, `Reg.SRC_B`), and four indexed slots name the rest:
`In(operand, tile=0)` is one tile of one operand's L1 buffer, in L1 order,
`Dest(tile=0)` is the Dest tile one output tile accumulates in,
`Out(tile=0)` is that output tile packed back to L1, and `SrcS(slot=0)` is a
tile in SrcS, slot 0 and 1 for the SrcS pipeline's inputs and 2 for its
output. A mistyped member fails
where it is written rather than on whichever path happens to run that step.

`str()` gives the name a trace prints: `srcA`, `srcS2`, `in0`, `in0_t1`,
`dest_t2`, `out_t3`. Tile 0 keeps the plain `in0`, `dest` and `out`, so a single-tile
op's trace stays uncluttered.

| Member | Notes |
|---|---|
| `Registers(slots=None)` | Construct from a mapping: `Registers({In(0): buf})`. Not keyword arguments, because a slot is a `Reg`, `In`, `Dest`, `Out` or `SrcS`, not an identifier. |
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

### `Chain.run(registers=None, *, result=None, trace=None)`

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
| `index` | Position **within one chain run**. `Golden.run` runs one chain over every output tile, so it counts every step of the run. |
| `name` | Copied from the step. |
| `writes` | Copied from the step, as a tuple. |
| `summary` | `summarise()` of each written slot, **as a string computed at that moment**. |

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
| `geometry` | `Geometry()` | The run's tile shape (`num_faces`, `face_r_dim`) and L1 layout flags, passed as `geometry=` to every block call. |
| `output_tiles` | `1` | Output tiles the chain produces, one `Out` slot each. |
| `layout` | `FoldLayout()` | An instance of the op's `LAYOUT` as the run passed it, read as attributes (`cfg.layout.ct_dim`). `cfg.tiles_per_output`, the input tiles folded into one output tile, is read off it. `chain_for` refuses another op's layout class. |
| `pack` | `PackEffects()` | The packer's effects, below. |

`PackEffects` fields:

| Field | Default | Notes |
|---|---|---|
| `relu_type` | `NoRelu` | Packer ReLU. |
| `relu_threshold` | `0.0` | Narrowed to the packer register's 16 bits before comparison. |
| `edge_mask` | `None` | `PackEdgeMask`. |
| `stoch_rnd` | `No` | Accepted, but only `No` is reproducible — anything else returns round-to-nearest and warns. `Fpu` included: it randomises the Dest write, not the pack. |
| `l1_acc` | `L1Accumulation.No` | `Yes` adds each packed datum onto what L1 holds, which the run takes as `l1_acc_onto`. The pack step then reads its `Out` slot. |

## `Golden`

| Member | Notes |
|---|---|
| `arch` | The `ArchProfile` this golden runs on: which blocks to use. Supplied by the factories in `arch.py`. |
| `op_name` | Used as the math step's trace name. |
| `Golden(arch=None, blocks=None)` | `blocks` overrides the profile's blocks, for a test driving one architecture's op through another's. Raises a pointed `TypeError` if neither is given, so using an arch-independent class by accident fails loudly. |
| `build_chain(cfg)` | **Abstract.** Every op declares its own pipeline, **over every output tile**: output tile `t` packs into `Out(t)`, and the chain names the `In(operand, tile)` slots it reads. Which inputs feed which output is the chain's to say, so no op overrides `run`. |
| `LAYOUT` | The frozen dataclass of the op's tile grid: `FoldLayout` (`num_tiles_per_output`) here, `MatmulLayout` (`rt_dim`, `ct_dim`, `kt_dim`) for matmul, `ReuseDestLayout` (`inner_dim`, `output_tiles_in_block`) for reuse-dest. An instance is `run`'s `layout` argument. Each has a `tiles_per_output` property, the input tiles folded into one output tile: `num_tiles_per_output`, `kt_dim` and `inner_dim`. |
| `output_tile_count(layout, operand_tiles)` | Checks the operands fit the layout and returns how many output tiles the run produces. The default folds `num_tiles_per_output` consecutive tiles of every operand, so operands must be the same size. |
| `READS_EVERY_INPUT` | `True`: `run` refuses a staged input tile the chain never reads. Reuse-dest says `False`, because one operand comes from Dest and the device never unpacks most of the other's tiles either. |
| `source(operand, tile=0)` | The `In` slot holding one tile of one operand: `In(0)`, `In(1)`, then `In(0, 1)`, `In(0, 2)`. |

### Step factories

Each returns a `Step`; none does work. Common arguments: `cfg`, `source` (slot
read), `into` (slot written), `index` (which entry of `cfg.in_formats` applies).

| Factory | Default `source` → `into` | Notes |
|---|---|---|
| `l1_to_srcA(cfg, source=In(0), into=Reg.SRC_A, index=0, src_format=None)` | `in0` → `srcA` | `src_format` overrides the storage format the unpacker lands it in. `None` goes through `_default_src_format`: the architecture's mapping, except that a Float32/Tf32 input under a Float16/Float16_b Dest takes the Dest format's family instead. |
| `l1_to_srcB(cfg, source=In(1), into=Reg.SRC_B, index=1, src_format=None)` | `in1` → `srcB` | |
| `l1_to_srcS(cfg, source=In(0), into=SrcS(0), index=0, src_format=None)` | `in0` → `srcS0` | Buffer must have been packed with `use_srcs=True`, which `operand_geometry` arranges. SrcS's own format rules apply, with `dest_acc` taken from the width of `cfg.dest_format`. |
| `l1_to_dest(cfg, source=In(0), into=Dest(), index=0)` | `in0` → `dest` | Seeds Dest from L1, bypassing the src registers, so it keeps more mantissa. |
| `dest_to_srcA(cfg, source=Dest(), into=Reg.SRC_A, src_format=None)` | `dest` → `srcA` | Re-quantizes to a 19-bit datum. Conversion is driven by the **Dest** format. |
| `dest_to_srcB(cfg, source=Dest(), into=Reg.SRC_B, src_format=None)` | `dest` → `srcB` | |
| `dest_to_l1(cfg, into=Out(), source=Dest())` | `dest` → `out` | Applies Dest precision, ReLU, edge mask, then really packs. |
| `srcs_to_l1(cfg, srcs_format, into=Out(), source=SrcS(2))` | `srcS2` → `out` | The pack from a SrcS holding `srcs_format`, which converts as from a Dest holding it. |

### `src_to_dest(cfg, fn, *, reads=(Reg.SRC_A,), into=Dest(), accumulate=False, mov=False, name=None)`

The only factory taking a function. `fn(regs) -> Tensor` supplies the arithmetic
— the operation's business — while the block decides how the result lands in a
Dest slot.

| Argument | Notes |
|---|---|
| `fn` | Reads whatever slots it needs out of `regs`. |
| `reads` | Declared for the trace and `dry_run`; must match what `fn` touches. |
| `into` | Dest slot. |
| `accumulate` | Add to Dest's existing contents instead of replacing, and **round to Dest precision on every pass** — the FPU has an accumulate-enable bit, not a wide accumulator. The step's trace name gains `+=`, and `into` joins `reads`. |
| `mov` | The write is a MOVA2D or MOVB2D. Into a 16-bit Dest it then drops the low bits instead of rounding, on an architecture whose FPU sets `mov_truncates` (Quasar). Elsewhere it rounds like any other write. |
| `name` | Trace label. Defaults to the operation's name, which is right for the step that *is* the operation; pass it where a chain has a second src-to-Dest step that is something else — the datacopy seeding a reuse-dest chain, or matmul's per-phase, per-K-face writes. |

### Running

#### `run(stimuli, in_formats, out_format, *, dest_acc=False, dest_format=None, num_faces=4, face_r_dim=16, num_faces_r_dim=None, dense_layout=False, trace=None, dest_out=None, layout=None, pack=None)`

Takes and returns what a test has: **tensors**. The blocks only handle L1 bytes,
so this is the adapter on either side, and nothing else. It is the same for every
op:

1. pack each operand once and stage every tile as `In(operand, tile)`
2. run the chain once
3. unpack the `Out` tiles in order

The op shapes the run only through `LAYOUT`, `output_tile_count`,
`operand_geometry` and its chain. `operand_geometry` is the L1 layout of the
operands, the tile layout unless the op unpacks them where L1 is laid out
otherwise, as SrcS lays an MX buffer out in slices.

| Argument | Notes |
|---|---|
| `stimuli` | One tensor or a sequence, one per operand. Already tilized. |
| `in_formats` | One format applied to all operands, or one per operand. |
| `out_format` | Pack format. |
| `dest_acc` | Picks the 32- or 16-bit member of the Dest family. |
| `dest_format` | Explicit override; otherwise derived via `dest_format_for`. |
| `num_faces`, `face_r_dim` | Tile geometry. |
| `num_faces_r_dim` | Rows of faces in a tile, the kernel's `NUM_FACES_R_DIM`. Only a broadcast reads it. |
| `dense_layout` | Say `True` if tensor stimuli came from `use_dense_tile_dimensions=True`. An L1 image states its own layout. |
| `trace` | List to collect `StageRecord`s. |
| `dest_out` | List to collect each output tile's Dest before the pack, to show beside a packed-output mismatch. |
| `layout` | An instance of the op's `LAYOUT`, for example `MatmulLayout(rt_dim=2, kt_dim=4)`. Defaults to `LAYOUT()`. Another op's layout class is a `TypeError`. |
| `pack` | A `PackEffects`. Defaults to none. |
| `l1_acc_onto` | What the output buffer holds before the run, staged into the `Out` slots for `PackEffects(l1_acc=Yes)`. Given without it, or missing with it, is a `ValueError`. A kernel that packs several blocks onto the same tiles is one run per block, each onto the last one's result. |
| `sfpu_model` | How an SFPU op runs. See `SfpuGolden`. |
| `twos_complement` | Integers sit in L1 as two's complement words, as `StimuliConfig(twos_complement=True)` stages them, rather than as sign-magnitude. An integer that lands in a Dest of its own format is then a raw word, -2³¹ included. |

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
    if direct:   # no data_copy_type, and unpacks_to_dest(...)
        chain.then(self.l1_to_dest(cfg, source=In(0, tile), into=Dest(tile)))
    else:        # SrcB for DataCopyType.B2D, SrcA otherwise
        chain.then(
            unpack(cfg, source=In(0, tile), into=register, index=0),
            self.src_to_dest(cfg, lambda regs: regs[register],
                             reads=(register,), into=Dest(tile), mov=True),
        )
    chain.then(self.dest_to_l1(cfg, into=Out(tile), source=Dest(tile)))
```

One output tile per input tile. A copy folds nothing, so `output_tile_count` refuses
`num_tiles_per_output` other than 1.

The dataflow with nothing in the middle. The first branch is the one case where
there is no src register in it at all: a 32-bit input at `dest_acc=Yes` lands
straight in Dest, where through SrcA a Float32 would lose mantissa and an Int32
be refused. A kernel that always copies through a src register, as the
Quasar datacopy test does, names it with `DataCopySpec(DataCopyType.A2D)` or
`B2D`, which turns that branch off. The copy is a MOV, so `mov=True`: on Quasar,
into a 16-bit Dest, it drops the low bits where an FPU result rounds.
Wormhole and Blackhole round it, since their MOV is unmeasured. Worth more than
it looks: because
`dest_to_l1` really packs, a format-converting copy is **requantized onto the
output lattice**, which a golden that only casts dtypes is not.

**Tilize.** `DataCopySpec(..., tilize_ct_dim=N)` says the input holds whole rows
of `N` tiles, as `test_unpack_tilize_quasar.py` writes it, and the unpacker
reorders them into tiles. A row spans tiles, so the chain unpacks the whole
operand in one step (`l1_to_srcA(in0..in0_tK)` or `l1_to_dest(...)`), then MOVs and
packs a tile at a time. Each datum is decoded from its stored position first,
so an MX datum keeps the block scale of its own row, and the pack then
requantizes the tiles onto the output lattice. That second quantization is why
an MX tilize does not simply return its quantized input.

**Untilize.** `DataCopySpec(..., untilize_ct_dim=N)` is the mirror image: the
copy runs a tile at a time, and the pack takes every Dest tile in one step and
writes them as whole rows of `N` tiles (`dest_to_l1(out..out_tK)`).

**Transpose on unpack.** `DataCopySpec(..., transpose=Transpose.Yes)` is the
kernel's `UNPACK_TRANS_FACES` with `UNPACK_TRANS_WITHIN_FACE`. The unpack step
transposes every 32x32 tile on its way into the src register
(`l1_to_srcA(in0).T`). The unpacker transposes only into a src register, so a
copy that unpacks straight to Dest refuses it.

**Transpose in Dest.** `DataCopySpec(..., transpose_dest_faces=F)` runs the
kernel's `transpose_dest` on each tile after the copy. It always transposes
within each face, and `F` is `MATH_TRANSPOSE_FACES`: `Transpose.Yes` also swaps
faces 1 and 2, which together transpose the tile. A 16-bit Dest goes through
SrcB and back with a MOV (`dest_to_srcB(dest)` then `transpose_dest(dest)`). A 32-bit
Dest is a single step, because the kernel moves each datum as its high and
low halves and it comes back whole, which no single Dest to src conversion
models.

**Broadcast.** `DataCopySpec(..., broadcast=B)` and `EltwiseBinarySpec(...,
broadcast=B)` are the kernel's `BROADCAST_TYPE`. A `bcast_row(srcB)`-style step
replicates the register in place before the math reads it, standing for
MOVB2D or an ELW* with its SrcB broadcast on. A copy that unpacks straight to
Dest broadcasts there instead, as the kernel's MOVD2B and MOVB2D pair does
(`bcast_row(dest)`). Every one of these moves values and never rounds. A row
broadcast depends on how the faces stack, so pass the kernel's
`NUM_FACES_R_DIM` as `run(..., num_faces_r_dim=R)`.

`DataCopySpec(..., unpack_to_dest=U)` takes the harness's flag when the test
sets it itself, as the unary broadcast test does for Float16_b.
`DataCopySpec(..., acc_to_dest=A)` takes two operands: the first is copied into
Dest, then the second overwrites it (`False`) or adds onto it (`True`), as the
kernel's `ACC_TO_DEST` pass does with an ELWADD that accumulates.

## `MatmulGolden` — `pipelines/matmul.py`

```python
MatmulGolden(math_fidelity=MathFidelity.HiFi4, arch=None, blocks=None)
```

A matmul decomposes into fidelity phases exactly as an element-wise multiply
does — the multiplier is narrower than a src datum, so each pass multiplies a
different slice of the operands' mantissas and the partial products accumulate
in Dest. The only difference is that the partial product is a *matrix* product.

| Member | Notes |
|---|---|
| `OPERAND_REGISTERS` | Which src register each stimulus lands in, in argument order. `(Reg.SRC_B, Reg.SRC_A)` on every architecture. |
| `models_fidelity(cfg)` | The FPU's answer for this input format: its split has to be modelled, and the datums have to be floats. All three architectures model it, so `False` means an integer input, where the exact product is what the device gives too. |
| `_product(srcA, srcB, geometry, k_face)` | The one place operand order lives, so a subclass inverting it overrides neither `apply` nor `partial_product`. `k_face` picks the 16-wide slice of the inner dimension. Arranges the two registers into matrices and hands them to `blocks.fpu_sum_of_products`. |
| `K_FACES` | How many MVMULs cover one tile's inner dimension — 2, since SrcA's face is 16×16. One Dest write each. |

`TILE_DIM` (32) is a module constant in `pipelines/matmul.py`, not a class member — it
is the tile edge every op assumes, not something an architecture overrides.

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
                    arch=None, blocks=None, *,
                    broadcast=BroadcastType.None_, sfpu=None)
```

`sfpu` is an SFPU `TileOp`, such as `MathFunction(UnaryFunction.TANH)`, run
on each output tile in Dest after the FPU op and before the pack. The pack
reads the format the op leaves in Dest.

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
| Quasar | MX — `MxFp8R`, `MxFp8P`, `MxFp4`, `MxInt8`, `MxInt4`, `MxInt2`. Plain sign-magnitude `Int4` and unsigned `UInt4`. | **No block float.** No `MxFp4_2x_A/B` — those are src-register formats, never L1 formats. |
| Wormhole · Blackhole | Block float — `Bfp8`, `Bfp8_b`, `Bfp4_b`, `Bfp2_b` | **No MX.** |

Available today: `Op.DataCopy`, `Op.EltwiseBinary` and `Op.Matmul` on all
three, and `Op.EltwiseBinaryReuseDest`, `Op.Reduce`, `Op.MulReduceScalar`
and `Op.Sfpu` on Quasar only.

## `ReduceGolden` — `pipelines/reduce.py`

```python
ReduceGolden(reduce_dim, pool_type, math_fidelity=MathFidelity.LoFi,
             arch=None, blocks=None, *, tilize_ct_dim=None)
```

Operand 0 is the data and operand 1 a single scaler tile, of which the kernel
reads face 0. GAPOOL pools one face into one row,
`Dest[0, c] += sum_k scaler[0, k] * data[k, c]`, and GMPOOL
(`blocks.fpu_column_max`) keeps the largest datum of each column. SUM and AVG
run fidelity phases like any other multiply. MAX compares, so it has none.
There is no MIN: the FPU has no such pool, and the golden refuses it.

| Dimension | What the kernel does |
|---|---|
| Column | Every face pools into row 0 of its face column. |
| Row SUM and AVG | MVMUL with the data in SrcB, `Dest = data @ scaler.T`, into the first face of each face row. The pack keeps column 0. |
| Row MAX | The unpacker transposes the data, GMPOOL pools each face of a face row into one row, and MOVD2B then ELWADDDI write that row down column 0. |
| Scalar | Every face pools into a scratch row, which MOVD2B and MOVB2A move into column 0 of SrcA, and a final pool gives one datum. |

The pack applies the edge mask `_llk_pack_reduce_mask_config_` programs, so a
datum the reduce did not write packs as zero. `run(..., layout=FoldLayout(n))`
folds `n` data tiles into each output, as reduce-to-one does, and
`num_faces_r_dim` gives the face grid of a 32x16 or 16x32 tile.
`tilize_ct_dim=N` says the data holds whole rows of `N` tiles, which the
unpacker tilizes before the pools read them.

## `MulReduceScalarGolden` — `pipelines/mul_reduce_scalar.py`

```python
MulReduceScalarGolden(scaler, math_fidelity=MathFidelity.LoFi, arch=None, blocks=None)
```

The reduce tail of `experimental/llk_math_mul_reduce_scalar.h`, as
`sum_reduce_scalar_quasar_test.cpp` runs it. Operand 0 is the data, and
`run(..., layout=FoldLayout(n))` names its `n` tiles, which all sum into one
output. The scaler is a value, not an operand.

| Step | What the kernel does |
|---|---|
| Copy | The A2D datacopy puts data tile t in Dest(t). |
| Scaler | MOVD2A takes tile 0 into SrcA, the SFPU fills row 0 of Dest(0) with `scaler`, MOVD2B moves the row to SrcB, and a second fill zeroes it. |
| Column pools | Each tile moves into SrcA in turn, and GAPOOL adds every face into row 0 of Dest(0). |
| Final pool | Row 0 moves into column 0 of SrcA, ZEROACC clears the row, and one more pool leaves the sum in datum 0. |

The pools see both src registers as Tf32 under a 32-bit Dest, as the init
programs, and in the data's unpacked format otherwise, which also picks the
fidelity phases. A `scaler` the Dest format does not hold exactly is refused.
`ReduceGolden`'s scalar edge mask packs the result.

## `SfpuGolden` — `pipelines/sfpu.py`

```python
SfpuGolden(op, arch=None, blocks=None, *, unpack_to_dest=True, unpack_to_srcs=False)
```

`SfpuSpec(op, unpack_to_dest=True)` copies each tile into Dest, runs the SFPU
op `op` on it in place, and packs it, as the SFPU test kernels do. With
`unpack_to_srcs=True`, the harness's flag of that name, the op runs on SrcS
instead (below).
`unpack_to_dest` is the harness's flag: True unpacks straight to Dest, and
False unpacks to SrcA and MOVs to Dest, as the kernel's A2D datacopy does. The
op says what Dest holds once it has run (`dest_format_after`), and the pack
reads that. The ops live in the same module, each a transcription of a
kernel's SFPU instructions.

`Typecast(src, dst)` runs `calculate_typecast<src, dst>`. `src` is what the
kernel loads Dest as, and `dst` what it converts to.

`run(..., sfpu_model=...)` picks how the op runs:

| `SfpuModel` | What runs |
|---|---|
| `Granular`, the default | The tile goes into a `Dst`, and the op issues the kernel's instructions to a `VectorUnit`: the harness boot, the init, then the loop body once for all `num_faces * 8` passes, each at its own address. The instructions are those the compiler emits for each pair, read from the disassembled kernel |
| `Simplified` | The same result computed on the Dest tile with torch, without a `Dst` or LRegs. Faster, and it checks nothing about the instructions. Meant for an op too slow to run instruction by instruction |

The loop body by branch, as `_calculate_typecast_arith_sfp_rows_` compiles:

| Branch | Instructions |
|---|---|
| float to float | SFPSTOCHRND to FP16B if that is the destination. The two pairs the kernel copies without an SFPU pass, Float16_b to Float32 and back, add no step, and the packer converts. |
| float to int | SFPNONLINEAR ReLU for an unsigned destination, then one SFPSTOCHRND that rounds and saturates. Int32 is an SFPCAST, and from Float32 the lanes below 32767.5 take the Int16 SFPSTOCHRND instead, under SFPGT. |
| int to float | SFPCAST to fp32, then SFPSTOCHRND to FP16B if that is the destination. |
| int to int | For a signed source and an unsigned destination, negatives become 0 under SFPGT and SFPMOV. Then an SFPSTOCHRND to an 8-bit destination. A 16-bit destination narrows in the store, which wraps. |

An Int32 source goes through SFPCAST to sign-magnitude, which saturates
-2**31, and an Int32 result is turned back before the store. A 32-bit Dest
stores a Float16_b result as fp32 and an 8-bit result as a whole Int32 word,
which the packer narrows. Every other result is stored in its
own format. Run it with `dest_format` set to the format the SFPU loads.

Both models match the Quasar simulator bit for bit on all 132 typecast
variants the simulator runs. The 12 it skips cast to Int8 through a rounding
mode the simulator lacks, so those are checked on silicon only.

`Fill(value)` runs `_calculate_fill_` on each tile, and `Fill(value, int_format)`
runs `_calculate_fill_int_<int_format>`:

| Fill | Instructions |
|---|---|
| float | SFPLOADI of the value as fp32 into LReg[1], and SFPSTORE in mode SRCB, so in the format Dest holds. A Float16_b Dest keeps the top 16 bits of the value. An integer Dest raises |
| `Int32` | SFPLOADI of the value, and SFPSTORE in mode INT32 |
| `Int16`, `Int8`, `UInt8` | SFPLOADI of the low 16 bits of the value alone, into an LReg that starts at 0, and SFPSTORE in that format's mode. A negative value loses its sign, which `Simplified` refuses rather than modelling |

Int32 fills only a 32-bit Dest and the narrower formats only a 16-bit one.
Run it with `dest_format` set to the input format, which is what an unpack to
Dest leaves.

`Square()` runs `calculate_square`: SFPLOAD in mode SRCB, one SFPMUL by itself
plus LReg[9], and SFPSTORE in mode SRCB, so it takes a Float32 or Float16_b
Dest. The product rounds once to fp32, a denormal input and a result below
the normal range are zero, which for a square is any input below 2**-63, and a
Float16_b Dest keeps the top 16 bits. `Simplified` computes the same in torch
straight on the tile.

`BinopWithScalar(mathop, value_bits)` runs `calculate_binop_with_scalar`, or
`calculate_add_int32` and `calculate_sub_int32`, with `mathop` one of
`MathOperation.ScalarAdd`, `ScalarSub`, `ScalarMul`, `ScalarDiv`, `ScalarRsub`,
`AddInt32` and `SubInt32`. `value_bits` is the 32-bit argument the kernel
takes, so DIV is given 1 / divisor and multiplies. The test kernel takes it as
a template argument, and the compiler folds it into an immediate:

| Op | Instructions |
|---|---|
| ADD, SUB | SFPLOAD in mode SRCB, SFPADDI of the BF16 scalar (SUB adds -s), SFPSTORE in mode SRCB |
| MUL, DIV | The same with SFPMULI |
| RSUB | SFPMOV negating, SFPADDI, and into a Float16_b Dest an SFPSTOCHRND to FP16B to nearest even before the store |
| Int32 | SFPLOAD in mode INT32, SFPIADD of a 12-bit immediate (SUB adds -s), SFPSTORE in mode INT32 |

`Granular` refuses a scalar that is not a BF16 or a 12-bit immediate, since the
kernel would then load it into an LReg, and `Simplified` takes any.

`Where(vector_mode, out_tile)` runs `calculate_where`, which reads three Dest
tiles. Per output tile, operand k is copied into Dest tile k (the condition,
the true and the false value), the op writes Dest tile `out_tile`, and that
tile is packed. For each pair of rows of the faces `vector_mode` selects:

| Step | Instruction |
|---|---|
| 1 | SFPLOAD of the false value into LReg[1] |
| 2 | SFPLOAD of the condition into LReg[0] |
| 3 | SFPSETCC, so lanes whose condition is not zero stay enabled |
| 4 | SFPLOAD of the true value into LReg[1], in the enabled lanes only |
| 5 | SFPENCC, which enables every lane again |
| 6 | SFPSTORE of LReg[1] into the out tile |

The loads and stores use mode SRCB, or INT32 for an Int32 Dest. The condition
is a 32-bit word, so a -0.0 takes the true value, and so does -2³¹. Faces
outside `vector_mode` keep what the out tile held: the operand it overwrites,
or, past the operands, the zeros of a cleared Dest. Only 32x32 tiles are
modelled, as the kernel's Dest tile stride is fixed. Run the Int32 test with
`twos_complement=True`, as it stages raw words.

`Lerp()` runs `calculate_lerp` and `Mac()` runs `calculate_mac`, from Dest
tiles 0, 1 and 2 over tile 0, through the same chain as `Where`:

| Op | Result | Instructions per pair of rows |
|---|---|---|
| `Lerp` | in0 + in2 * (in1 - in0) | SFPLOAD of the three tiles, SFPADD of -1.0 * in0 + in1, SFPMAD of in2 * diff + in0 |
| `Mac` | in0 * in1 + in2 | SFPLOAD of the three tiles, SFPMAD |

Each SFPADD and SFPMAD rounds once to fp32. Into a 16-bit Dest the result
then goes through an SFPSTOCHRND to FP16B to nearest even before the store,
which would otherwise truncate. Lerp loads and stores in mode SRCB. Mac uses
FP32 from a 32-bit Dest and SRCB from a 16-bit one.

On a Float32 Dest the simulator does not round the MAD exactly once: where
the result cancels to far below the addend, it differs by a few fp32 ulps of
the result. That is the MAD's internal precision, which this golden does not
model. It leaves 225 of 3072 datums of mac and 301 of lerp off in the test,
which the Float32 tolerance takes.

`Addcmul(value)`, `Addcdiv(value)` and `SnakeBeta()` run `calculate_addcmul`,
`calculate_addcdiv` and `calculate_snake_beta` through the same chain. Their
kernels are SFPI rather than hand-written instructions, so they are modelled
on values: each step rounded once to fp32, and the result rounded to Float16_b
to nearest even before a store into a 16-bit Dest.

| Op | Result | Steps |
|---|---|---|
| `Addcmul` | in0 + value * in1 * in2 | value * in1, then a MAD with in2 and in0 |
| `Addcdiv` | in0 + value * in1 / in2 | in1 * value, the reciprocal of in2, then a MAD with in0 |
| `SnakeBeta` | in0 + sin(in1 * in0)² / in2 | in1 * in0, its sine, the square, the reciprocal of in2, then a MAD with in0 |

The reciprocal is the correctly rounded fp32 one and the sine is torch's,
where the kernels run Newton steps and a range-reduced polynomial. Both land a
few fp32 ulps away, which the test's Float32 ulp budgets take.

`Swiglu()` runs `_calculate_swiglu_`, the GPT-OSS form
(clip(up, -7, 7) + 1) * g * sigmoid(1.702 * g) with g = min(gate, 7), from
gate in Dest tile 0 and up in tile 1 into tile 2. Its 17 instructions per pair
of rows go through the Vector Unit in the kernel's order. The clamps are
SFPNONLINEAR ReLUs between SFPMADs, so the gate comes back as 7 - (7 - gate)
rounded twice to fp32, and one below half an ulp of 7 is lost. The sigmoid is
the SFPNONLINEAR reciprocal of 1 + the SFPNONLINEAR exponential, both taken as
exact. The hardware reads them from tables with 7 and 12 mantissa bits, so on
a Float32 Dest nearly every datum is a few ulps off, which the tolerance
takes. The store has no rounding before it, so a 16-bit Dest truncates.

`Where`, `Lerp`, `Mac`, `Addcmul`, `Addcdiv`, `SnakeBeta`, `Swiglu` and
`BinarySfpu` are each a `MultiDestOp`: `inputs` Dest tiles in, `out_tile` out.
`operand_dest_format(k, dest_format)` is the format operand k lands in, and
`dest_format_after(dest_format)` the format the pack reads once the op has run.

`BinarySfpu(mathop, src0, src1, dst, vector_mode, bcast, rounding,
sign_magnitude, zero_point)` runs `call_binary_sfpu_operation_quasar`. Operand
k sits in Dest tile k for every tile up to the largest index, and the op
writes tile `dst`. The ops a few instructions long are transcribed for
`Granular`:

| Op | Instructions per pair of rows |
|---|---|
| float ADD, SUB, RSUB | SFPLOAD of both tiles in mode SRCB, SFPADD (negating VC for SUB and RSUB), and under `rounding=NearestEven` into a Float16_b Dest an SFPSTOCHRND to FP16B before the store, which would otherwise truncate |
| float MUL | SFPMUL, which adds a +0.0, so x * -0.0 is +0.0 |
| Int32 ADD, RSUB | SFPLOAD in mode INT32, SFPIADD, with SFPCASTs around ADD under `sign_magnitude` |
| AND, OR, XOR | SFPAND, SFPOR or SFPXOR |
| shifts | SFPSHFT behind the kernel's guard that an amount outside [0, 31] gives 0 |
| MASK, MASK_POSINF | 0.0 or +inf where the mask in tile src0 + 1 is a zero of either sign, in place over tile src0 |
| ADD_TOP_ROW | SFPADD of rows 0 to 3 of faces 0 and 1. The rest of the tile keeps its value |
| COPY_DEST | SFPLOAD and SFPSTORE in the format's mode |

The rest are long instruction sequences (div, pow, atan2, logaddexp,
remainder, fmod, the integer divisions, gcd, lcm, the quant entry points) or
select by the order of the raw word (max, min, the Int32 comparisons), so they
run on the Dest values in torch in both models, as `Simplified` runs every op.
The compound float ops round to Float16_b to nearest even before a store into a
16-bit Dest, as their kernels do. Logsigmoid stores without rounding.
The fused BF16 backward ops (`Sfpu<op>Bw`), on a Float16_b Dest only, compute
grad * f'(x) for x in tile src0 and grad in tile src1 by autograd in float64,
and round it to Float16_b to nearest even once.
Nextafter, on a 32-bit Dest only, steps each fp32 word of src0 once toward
src1 and stores a subnormal result as a zero of its sign. A bcast reads tile
src1 with its column 0 or row 0 broadcast, for add, sub and mul.

`sign_magnitude` is the kernel's SIGN_MAGNITUDE_FORMAT: with
`twos_complement=True`, which stages each word as it is, the op reads its
Int32 operands as sign-magnitude words and writes one back. The quant entry
points read their raw words themselves: quant rounds A * B to nearest even and
adds `zero_point` after, requant rounds A * B + `zero_point`, both saturating to
the output range (an Int8 output keeps its two's complement byte), and dequant
is (A + `zero_point`) * B, left as Float32. The int8-input entry points take
operand A as the UInt8 byte the unpacker lands in its own Dest, unbiased with
an XOR, and the scale from a Float32 Dest, so run them with `in_formats`
`[UInt8, Float32]` and a Float32 `dest_format`.

`SfpuReduce(dim, pool, block_ct_dim=1)` runs `calculate_reduce` of
`ckernel_sfpu_reduce.h`. It is a `DestBlockOp`: `block_tiles(tiles,
dest_format)` says how many of the run's tiles sit in Dest together, and
`apply_block` runs on all of them. A column reduce folds each tile's 32 rows
onto row 0, a Dest section at a time (8 tiles of 16 bits or 4 of 32). A row
reduce folds each row of a block `block_ct_dim` tiles wide onto column 0 of
the row's first tile, so the whole block has to fit one section.

The fold order is the kernel's, and both models follow it, as it decides how a
float SUM rounds and which NaN a MAX or MIN keeps:

| Axis | Order |
|---|---|
| Column | Per column and per q in 0 to 3, rows 4k + q of the top half fold as r0 . (r1 . (r2 . r3)), the bottom half the same, then top . bottom. After an SFPTRANSP the four quarters fold the same way, q0 . (q1 . (q2 . q3)) |
| Row | Per row of a tile, lane j folds (c[2j] . c[2j+1]) . (c[16+2j] . c[17+2j]). The tiles fold left to right into the first one's lanes, and then the 8 lanes fold with copies rotated by 4, 2 and 1 (SFPSHFT2), so lane 0 has the row |

`a . b` is an SFPADD rounded to fp32, an SFPIADD that wraps, or an SFPSWAP,
which never moves a NaN and treats -0 as +0, so a NaN reaches the result only
as the fold's first operand. Float AVG multiplies by 1/32 for a column and by
the fp32 of 1/columns for a row. Int32 AVG is column only, the magnitude
shifted right by 5 with the sign put back, so it rounds toward zero. A 16-bit
Dest truncates the stored result.

The kernel stores partial results beside the answer: rows 1 to 3 of the top
faces for a column, the even columns of the left face for a row. Both models
keep them, so they agree on every datum. Everything else keeps its input.

`SfpuMaxPoolWithIndices(values_tile, indices_tile, layout, num_rows,
accumulate, chunk)` runs `calculate_max_pool_with_indices` of
`ckernel_sfpu_max_pool_indices.h`, also a `DestBlockOp`, on every tile of the
run at once, which have to fit one Dest section. Per column, the largest value
of the network's rows goes to row 0 of the values tile and the indices tile's
entry beside it to row 0 of the indices tile. `layout` is a `DataLayout`:
`TILE` for tilized faces, `ROW_MAJOR` for the tile's rows one after another.
`num_rows` up to 9 reduces rows 0 to 8, and more reduces all 32, ROW_MAJOR
only. With `accumulate` (32 rows only), the tiles one above the operands hold
a running result, which chunk 0 overwrites and a later chunk folds into.

The indices ride along with SFPSWAP's ENABLE_DEST_INDEX and move as opaque
bits (UINT16 or INT32 loads and stores), so only the values are compared and
stored by the float rules. On a tie SFPSWAP keeps what it holds, so which
index comes out is the network's:

| Network | Fold (the first of a pair keeps a tie) |
|---|---|
| TILE, 9 rows | ((((r0 . r1) . (r2 . r3)) . ((r4 . r5) . (r6 . r7))) . r8 |
| ROW_MAJOR, 9 rows | (B(0) . r8), where B(b) = ((rb . rb+2) . (rb+4 . rb+6)) . ((rb+1 . rb+3) . (rb+5 . rb+7)) |
| ROW_MAJOR, 32 rows | ((B(24) . B(16)) . (B(8) . B(0))), then (this chunk . running) |

Granular drives the kernel's instructions, which leave scratch in the other
rows of the tiles it writes. Simplified folds row 0 along the same tree and
leaves the other rows as they came in, so the two agree on row 0, which is
all the kernel defines.

`Welfords(tiles_per_block, last_tile_rows, layout, final, save_after_tiles,
state)` runs `calculate_welfords` on every tile of the run and then
`welfords_store_mean_var_to_dst`. It is a `DestBlockOp` that takes all the
tiles at once and works through the Dest sections itself, `tiles_per_block`
at a time, because the kernel keeps the running mean and M2 in LReg[4] and
LReg[5] across them. Each tile row folds in with four SFPMADs, each rounded
once to fp32, with 1/(N + 1) as the fp32 quotient (the kernel's LUT and its
RISC-V division give the same value):

| Step | SFPMAD |
|---|---|
| alpha | x - mean |
| mean | alpha * 1/(N + 1) + mean |
| beta | x - mean |
| M2 | alpha * beta + M2 |

`last_tile_rows` limits the last tile to a window of rows. With
`save_after_tiles`, the state goes to `state` (a `WelfordsSlot`: a Dest tile
of the section and a group slot of 4 rows) before that tile and comes back
from it, so it passes through the Dest format, which a Float16_b Dest
truncates. The result is the mean and M2 / N: tile row 0 of two tiles in the
ROW layout, with rows 1 to 3 zeroed, or the raw lanes of a group slot in the
FACE layout. Both models agree bit for bit. Simplified runs the recurrence on
the 32 lanes in torch, about 2.5 times faster.

`Ema(alpha_bits, beta_bits, transpose_dest, chain)` runs `calculate_ema` on
every tile of the run, `y = alpha * y_prev + beta * x` down each column. It is
a `DestBlockOp` that takes all the tiles at once, because the kernel keeps the
last output row in LReg[4] from one tile to the next. The weights are the fp32
bit patterns the kernel loads, and the carry starts at zero. `EmaChain.RUN`
clears it once, so the chain runs through every tile, and `EmaChain.TILE`
clears it at every tile, as `ema_tile` with `first` set on each call does. Each row costs
two SFPMADs, each rounded once to fp32: `beta * x + 0`, then `alpha * y_prev`
plus that. The kernel writes the output to the Dest tile after the input, and
`apply_block` returns that tile for each input tile, as the pack reads it. A
Float16_b Dest truncates each stored row, while the carry stays fp32. With
`transpose_dest=Transpose.Yes`, each input tile is transposed in Dest first,
as the kernel's `transpose_dest` does, which moves every value exactly. Both
models agree bit for bit. Simplified runs the recurrence on the 32 columns in
torch, about 3 times faster.

`Cumsum()` runs `calculate_cumsum` with `first` set on one Dest tile in place:
each row becomes the sum of itself and every row above it in its column, and
tiles are independent. The kernel walks the tile in quads of four rows on
LReg[0..3] and LReg[4..7] in turn. SFPTRANSP gives each register one tile row,
four SFPADDs (`1.0 * carry + row`, each rounded once to fp32) chain the total
down, and the bank's last register is the next quad's carry, which the other
quad's two SFPTRANSPs leave as they found it. A Float16_b Dest truncates each
stored row, while the carry stays fp32. Both models agree bit for bit.
Simplified runs the chain on the 32 columns in torch, about 4 times faster.

`ReshuffleRows(mask)` runs `calculate_reshuffle_rows` on every (input,
accumulator) pair of Dest tiles, tiles 2k and 2k + 1. Row i of the input is
added into row `mask[i]` of the accumulator, in row order, and an entry of 32
or more skips the row. It is a `DestBlockOp` that takes every tile and returns
them all, the input tiles unchanged. For each row the kernel reloads the
target's quad from Dest, adds `in * 1.0 + out` rounded once to fp32 and stores
it back, so rows that share a target see each other's stored result, and a
Float16_b Dest truncates after every add. Both models agree bit for bit.
Simplified runs the adds on the 32 columns in torch, about 10 times faster.

`SfpuBinaryBcast(kernel, binop, data_band, bcast_band)` runs one entry point
of `ckernel_sfpu_binary_bcast.h`, named by `BcastKernel`, on the Dest tiles of
the run: a binop against column 0 of tile 1 over the whole tile, rows 0 to 15
or one 4-row band, or a fused normalisation `(x - mean) * inv_std` with the
statistics in column 0 (element [0, 0] for the scalar form). It is a
`DestBlockOp` that takes every tile, as the kernel reads up to four, and
returns them all as Dest holds them after. The kernel broadcasts column 0
with a bit mask, rotates and ORs, which copy the value bit for bit and never
read the other columns. Bitwise ops on float words are outside the values
model, so Granular writes the broadcast value straight into the register and
runs the loads, SFPMADs, SFPTRANSP and stores on the Vector Unit. Each add,
subtract and multiply is one SFPMAD, rounded once to fp32, and the store
truncates into a Float16_b Dest. Both models agree bit for bit. Simplified
computes the same SFPMADs on whole tiles, about 7 times faster.

`Exp(approx)` is `op::Exp` of `ckernel_sfpu_exp.h`, on one Dest tile or from
SrcS slot 0 to the output slot (a `TileOp` and a `SrcsTileOp`). With
APPROXIMATION_MODE, or a 16-bit result, the kernel takes SFPNONLINEAR's
exponential, whose table is not modelled: `nonlinear_exp` gives e**x rounded
to fp32. A 32-bit result without it takes `_sfpu_exp_fp32_accurate_`, which
`exp_fp32_accurate` computes on values: j = round(x / ln2) by adding and
taking away 2**23 + 2**22, a two-part Cody-Waite reduction and a degree 6
polynomial, every MAD rounded once to fp32, then the exponent moved by j. Its
integer exponent arithmetic is outside the values model, so Granular loads,
computes that value into the register and stores. Both models agree bit for
bit.

`Negative()` is `_calculate_negative_` on one Dest tile: SFPMOV with the sign
flipped, so +0.0 becomes -0.0. On an Int32 Dest it is
`_calculate_negative_int_`, an SFPIADD of 0 - x that wraps, so -2**31 stays.

The exact float ops each load the tile in mode SRCB, run the kernel's steps
and store, modelled for Float32 and Float16_b. Each is exact on fp32 values,
so the only rounding is a MAD's fp32 and the store's truncation into a
Float16_b Dest. Both models agree bit for bit.

| Op | Kernel |
|---|---|
| `Abs()` | `calculate_abs`: SFPABS, which clears the sign of -0.0 and of a NaN |
| `Signbit()` | `calculate_signbit`: the sign bit as 1.0 or 0.0, so -0.0 and a negative NaN give 1.0. On an integer Dest, the integer 1 for a negative value |
| `ZeroComp(compare)` | `calculate_zero_comp`: 1.0 where the comparison with zero holds. It compares the word as an integer, so -0.0 is zero and a NaN is nonzero on the side of its sign. On an integer Dest (Int32, Int16, Int8, UInt16, UInt8) it is an integer compare, giving the integer 1 or 0 |
| `Rounding(op)` | `ckernel_sfpu_rounding_ops.h`: trunc masks the fraction bits off and keeps the sign, floor and ceil step the trunc by one with an SFPGT and an SFPMAD, frac is x - trunc(x), and round is to nearest even below 2**23 |
| `ReluMin(threshold)` | `_relu_min_`: an SFPGT and SFPMOV raise x to the threshold. A NaN passes |
| `ReluMax(threshold)` | `_relu_max_`: x capped at the threshold, then SFPNONLINEAR's ReLU |
| `Lrelu(slope_bits)` | `_calculate_lrelu_`: x * slope + 0.0 where the sign bit is set, so -0.0 comes out +0.0 |
| `Clamp(low, high)` | `calculate_clamp`: `low` below it, `high` at or above it. A NaN passes |
| `Dropout(scale)` | `calculate_dropout` at probability 0, where the kernel skips the random compare: x * scale + 0.0, so -0.0 comes out +0.0. Any other probability drops datums by the PRNG, which is not modelled |

The sign tests, the trunc and round masks and clamp's else-if work on the bits
of the word or on the flag stack, which the values model leaves out, so
Granular computes those steps on the loaded register as values.

`MathFunction(function)` is every other float kernel of the main unary family
(rsqrt, reciprocal, sqrt, log, log2, log10, erfinv, tanh, sigmoid, silu, hardmish,
mish, tanhshrink, softplus, softsign, i0, erf, erfc, digamma, the trig and
inverse trig ops, and gelu) as the function it approximates: computed on the
loaded value in float64 and rounded once to fp32. The kernels' polynomials and
tables are not modelled, as for SFPNONLINEAR's exponential. For a Float16_b
Dest, the kernels that convert to the nearest bf16 before the store (log,
rsqrt, tanh, erf, the trig ops, hardmish, mish, softplus and tanhshrink) round
here too, and the others leave the store to truncate. Gelu on a Float16_b Dest
is torch's bf16 gelu, which is the kernel's contract there. Hardmish is two
MADs, so it is the kernel's own arithmetic.

`UnaryMaxMin(extremum, scalar)` is `calculate_unary_max_min`, the larger or
smaller of x and the scalar. On a float Dest the compare is SFPSWAP's, in the
total order of the bits as sign and magnitude, so -0.0 is below +0.0 and +NaN
above everything. That order is on the bits, so Granular computes it on the
loaded register. On an Int32 Dest it is an integer compare.

### On SrcS

`SfpuSpec(op, unpack_to_srcs=True)` runs the SrcS pipeline of
`ckernel_sfpu_srcs.h`, with no Dest and no math thread. Per tile, each operand
is unpacked to its SrcS slot (`l1_to_srcS` into `SrcS(0)`, and `SrcS(1)` for a
binary op), the op reads those slots and writes `SrcS(2)`, and `srcs_to_l1`
packs that. SrcS holds the format `srcs_format` gives the input, and every load
and store names that format rather than SRCB. The tile runs as slices of 8
rows, or 4 of a 32-bit format, each in its own `SrcSBank`, two rows a pass.

| Op | Instructions |
|---|---|
| `Square()` | `op::Square`: SFPLOAD from slot 0, SFPMUL by itself plus LReg[9], SFPSTORE to slot 2. The same rules as on Dest |
| `Add()`, float | `op::Add<>`: SFPLOAD of slots 0 and 1, one SFPADD, SFPSTORE to slot 2. The sum rounds once to fp32, and the default rounding leaves the rest to the store, which truncates into a Float16_b SrcS |
| `Add()`, `Int32` | The same loads, an SFPCAST of each from sign-magnitude, an SFPIADD that wraps, and an SFPCAST back, which saturates -2**31 to -(2**31 - 1) |

Only `Square` and `Add` run on SrcS, and `Add` only there: any other pairing
raises. Both models match the Quasar simulator bit for bit on all 22 variants
of the two isolate tests, Float16_b, Float32, Int32 and MxFp8P in.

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
