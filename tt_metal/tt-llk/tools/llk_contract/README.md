# LLK contract (Blackhole)

A machine-checkable contract between the LLK and the layers above it (compute API 1.0 and 2.0), written as a YAML table, with tools that check it against the LLK code and against itself.

It comes in two parts:

| Part | Folder | Names | Use |
| --- | --- | --- | --- |
| **Hardware contract** | `hw/` | no software at all | What each Tensix instruction needs in the core's state, from the ISA documentation. For anyone who drives a Tensix core: the LLK, a regenerated device layer, agents writing instruction streams directly. Self-contained; see `hw/README.md`. |
| **LLK contract** | `contract/` | LLK entry points and their code | What each LLK entry point relies on and leaves in that state. The specification of the LLK API, and what a regenerated LLK would have to meet. |

The LLK contract builds on the hardware contract (`hardware: ../hw`), never the other way round, and
`tools/prove_hw.py` checks one against the other: every hardware requirement of every instruction an LLK execute
issues, for every format.

Code: tt-metal main 59a51d5 (10 December 2026). Covered: configure, tilize, matmul, copy, unary broadcast, eltwise binary (plain, broadcast, DEST reuse), reduce (and sum or average along rows, which swaps operands), transpose (16-bit and 32-bit paths), transpose in DEST, pack, pack untilize (from srcA and from DEST), fast tilize (`llk_lib/experimental/`, what ttnn uses for BF16), the reconfigures (srcA, srcB, both, packer, L1 accumulation, ReLU, FP32 DEST, and the tile-shape reconfigs of srcA and srcB) and the generic SFPU unary, binary and ternary entry points: 29 operations with configure, 55 entry points, each bound to the compute API functions that call it (all but matmul's uninit, which no compute API calls on Blackhole). `docs/tilize_contract.md` is the tilize contract as a document to review entry point by entry point, and `docs/ops/` has one short page per operation (no code lines), for a reader or an agent that needs one operation.

## The model

Each **LLK entry point** (configure, init, execute, uninit of an operation) is described on its own by three lists:

| List | Meaning |
| --- | --- |
| `requires` | the state the call relies on when it starts |
| `ensures` | the state it leaves when it returns |
| `may_change` | fields it may leave with any value |

Everything an entry point does not mention, it leaves unchanged. The contract has no rules on call order: whether a kernel calls entry points in a working order follows from these lists, and checking order on the chip is the Sanitizer's job. The contract covers correctness, not performance. A MOP programmed in init (init ensures it, execute requires it) and one programmed in execute (execute ensures it, requires nothing) are both correct.

The **state** is listed per functional unit (`unpack`, `math`, `pack`) and named by what it does, e.g. `unpack.Tileize_mode`. The hardware state is defined in `hw/tensix_state.yaml`, with the instruction that reads each field and its ISA section. Who relies on it, and who may leave it with any value, is in the entry points' lists.

A field that is a configuration register names it in `regs` (the `cfg_defines.h` name). A field that is not a register (MOP, replay buffer, ADDR_MOD slots) is `kind: program` in `hw/`, and the LLK contract gives, in `code_patterns`, a pattern that finds LLK code setting it. The LLK's own fields (its software copies of hardware state, its convention on `SCRATCH_SEC0_val`) are in `llk_state`. A field the LLK writes from another thread than its unit's is in `writer_thread` (the unpack thread writes the math unit's `Src_unsigned`). Functions the LLK computes values with (`canonical_z_stride`, `default_zero_flag`) are defined in `functions`, as the code computes them; the hardware's are defined in `hw/tensix_rules.yaml`. A function neither defines stays uninterpreted (`matmul(op)`, `datacopy`): those are the LLK's programs. Where a field exists once per unpacker, `regs` gives one register for each (`srcA`, `srcB`). Each operation says which unpacker carries which operand: tilize's `in0` is on srcA, while matmul's `in0` is on srcB, because matmul needs `compute_kernel_hw_startup<SrcOrder::Reverse>`.

Two more sections:

- `invariants`: relations between fields that hold at every entry-point boundary, for state kept in two places. For example, the unpacker's config-context register and the LLK's copy of it in `unp_cfg_context` must agree. An entry point that changes one changes the other.
- `kernel_start`: what is assumed before the first entry point, for state no configure sets.

Kernel settings (`kernel.*`) are what a compute kernel fixes for all its operations: `fp32_dest_acc`, the stochastic
rounding modes, `relu`, and `unpack_to_dest` (the compute API's `UnpackToDestEn`: the kernel's `unpack_to_dest_mode` is
`UnpackToDestFp32` for its 32-bit operands). An operation's `supports` lists its parameter values (`params`),
combinations left to another operation (`except`), and operand combinations it does not support (`unsupported`, an
expression such as `in0.format.l1 == UInt16`); every check leaves those out.

**Where each entry point is in the code** is kept apart from the contract, in `contract/llk_bindings.yaml`: the LLK function that implements it on each thread (`llk`), the compute API functions that call it (`compute_api`), and the template arguments those callers pass (`template`, e.g. tilize's execute calls datacopy with `BroadcastType::NONE`; the code checks then skip the `if constexpr` branches those arguments rule out). The contract says what an entry point requires and ensures; the bindings say where that is in the code, so renaming a function changes the bindings, not the contract.

An `ensures` with the same value as the entry point's own `requires` says the entry point keeps that value (for example, the unpack-to-DEST path writes configure's literals back); `check-code` and `trace` accept it without a write.

Every `requires`/`ensures` item has an **ID** made from its place in the file, e.g. `tilize.execute.requires:unpack.Tileize_mode`. All tools report by ID. An entry point may give the reason for an item in `why`.

Example, shortened from `contract/llk_contract.yaml`:

```yaml
tilize:
  operands:
    in0: {unpacker: srcA, layout: row_major}
  init:
    requires: {}
    ensures:
      unpack.Tileize_mode: 1
      unpack.MOP: "tilize(in0, op.ct_dim, op.narrow_tile) if not is_8bit(in0.format.l1)"
  execute:
    requires:
      unpack.Tileize_mode: 1
      unpack.MOP: "tilize(in0, op.ct_dim, op.narrow_tile) if not is_8bit(in0.format.l1)"
    why:
      unpack.Tileize_mode: "the unpacker rearranges row-major input into faces only in tileize mode"
  uninit:
    ensures:
      unpack.Tileize_mode: 0
```

## Folder

```
llk_contract/
├── README.md
├── run_checks.sh             runs every check against a tt-metal checkout
├── run_alloy.sh              the sequence search with Alloy (needs Java and the Alloy 6 jar)
├── hw/                       the hardware contract: names no software (hw/README.md)
│   ├── tensix_state.yaml           the Tensix state, per unit, with the ISA section for each field
│   ├── tensix_rules.yaml           formats, hardware functions, and what each instruction needs (actions)
│   ├── tensix_ordering.yaml        what must separate two instructions (STALLWAIT, semaphores, Dst hand-off)
│   ├── noc.yaml                    NoC, RISCV memory ordering and Ethernet rules
│   ├── tensix_registers.yaml       the configuration register map (generated from cfg_defines.h)
│   ├── tensix_instructions.yaml    every instruction page of the ISA, extracted (generated)
│   └── tools/                      check_hw.py, hw_guide.py, gen_registers.py, gen_instructions.py
├── contract/                 the LLK contract
│   ├── llk_contract.yaml           LLK state and functions, invariants, kernel-start assumptions, entry points
│   ├── llk_contract.schema.yaml    the format of llk_contract.yaml (JSON Schema, written as YAML)
│   ├── llk_bindings.yaml           where each entry point is in the code: LLK functions, compute API callers,
│   │                               the hardware actions each execute issues
│   ├── llk_bindings.schema.yaml    the format of llk_bindings.yaml
│   └── accepted_findings.yaml      validate findings that were read and accepted, each with why
├── tools/                    the checks
│   ├── contract_tool.py            validate, check-code, check-api, trace, check-sequence
│   ├── contract_z3.py              proofs with Z3 for every format (prove, prove-sequence)
│   ├── prove_hw.py                 the LLK contract against the hardware contract, with Z3 (prove-hw)
│   ├── contract_values.py          evaluates values for concrete operands (used by check-sequence)
│   ├── llk_cfg_map.py              which registers each LLK function writes (used by check-code)
│   ├── compute_api_map.py          which LLK functions each compute API function reaches (for check-api)
│   ├── op_cards.py                 one Markdown page per operation (docs/ops/)
│   ├── contract_alloy.py           searches short call sequences for a broken requirement (Python and Alloy)
│   ├── coverage.py                 which compute API functions no entry point covers (docs/coverage.md)
│   ├── dest_sync_model.py          the DEST hand-off between the math and pack threads, every interleaving
│   ├── generation_diff.py          what of hw/ carries over to Wormhole B0 (fields, requirements, formats)
│   └── llk_source.py               reading the LLK source as text, shared by the tools
├── ci/llk-contract-checks.yaml  GitHub workflow for the checks (copy to .github/workflows/)
├── ci/CODEOWNERS.snippet       proposed CODEOWNERS lines, so the contract and accepted findings need an owner's review
├── examples/sequences/       example call sequences for check-sequence and prove-sequence
├── examples/scenarios/       kernels (formats, settings) for the sequence search
└── docs/                (written by run_checks.sh)
    ├── tilize_contract.md          the tilize contract, entry point by entry point, with code lines (for review)
    ├── requirements_trace.md       every requirement, its reason and the code lines that meet it
    ├── hw_guide_core.md            the hardware contract on one page: requirements, ordering, NoC (for writing Tensix code)
    ├── hw_guide.md                 the same plus every instruction of the ISA
    ├── ops/                        one page per operation: requires, ensures, the instructions it issues
    ├── alloy/                      the sequence search and the two-kernel search per scenario (and, from run_alloy.sh, the Alloy model and run)
    ├── dest_sync.md                the DEST hand-off model: which properties hold, and the interleavings that break them
    ├── generation_wormhole.md      what of hw/ carries over to Wormhole B0 (with TT_ISA_DOC set)
    ├── check_code_wormhole.txt     check-code of this contract against the Wormhole LLK
    ├── coverage.md                 the compute API functions no entry point covers, by LLK function
    ├── validate_findings.txt       every finding of validate
    └── proofs.txt                  every result of contract_z3.py prove, with counterexamples
```

`llk_contract.yaml` is the contract; `llk_bindings.yaml` ties it to the code. The rest checks them.

## Checks and results

| Command | Checks | Result |
| --- | --- | --- |
| `hw/tools/check_hw.py` | The hardware contract on its own: structure, field references, functions evaluate for every format, no software names, every ISA citation resolves (`--isa`). | 0 errors; 70 fields, 13 functions, 15 actions, 79 requirements, 30 ordering rules, 30 NoC/RISCV/Ethernet rules, 151 catalogued instructions; 555 of 555 citations resolve; every register named is in the register map |
| `validate` | The file follows the schema. Every field and index exists. An entry point that changes one field of an invariant changes the others. Plus the properties below. | 0 errors; 305 findings (249 between, 22 restore, 24 interfere, 10 establish that Z3 proves), all read and accepted in `contract/accepted_findings.yaml`; with `--accepted` it lists only new ones and exits 1 |
| `check-code` | The LLK functions named for each entry point set every field it ensures. Anything they set that the entry point does not mention is reported. This is the check for CI (`--strict` exits 1 on any mismatch). | 453 of 453 set; 0 writes not mentioned |
| `check-api` | Each compute API function listed reaches the LLK function named for each thread. | 352 of 352 |
| `coverage.py` | Which state-touching compute API functions reach an LLK function the bindings name; the rest grouped by the LLK functions they reach (`docs/coverage.md`). A function counts as covered when any LLK function it reaches is bound, so this is an upper bound. | 516 of 610 state-touching functions (of 997); 94 not covered, through 61 sets of LLK functions (Welford, SDPA and custom matmul variants, Hadamard, block max, SFPU start/done, ...) |
| `trace` | Every requirement by ID with its reason. For each `ensures`, the file and line where the LLK sets it. With `--op`, one operation as a review document. It also lists, derived from the entry points, the state some entry point relies on (what a runtime checker such as the Sanitizer has to track) and the state none relies on. | 878 requirements; 453 of 453 ensures traced; 61 fields relied on, 31 not |
| `check-sequence` | A sequence of calls, for given operands, without a chip. Before each call, are its requirements met? Each failure is reported by ID, with the call that last set the field. | 4 correct example sequences; 5 with failures (10, 15, 13, 1, 1) |
| `contract_z3.py prove` | The contracts compose for every format, tile shape and parameter (below). | establish: every operation PROVED; after: 17 requirements fail (findings 14, 15 and 38) |
| `contract_alloy.py` | Every call sequence up to 5 calls, every supported parameter value, for one kernel's formats (a scenario): is any entry point called with a requirement broken? In Python (`search`), and as an Alloy model (`alloy`, run by `run_alloy.sh`). | BF16: 28 (entry point, field) pairs on 9 entry points; FP32 DEST with unpack to DEST: 32 on 7; FP32 DEST without it (`unpack_to_dest_mode` Default): 36 on 9; UInt16: 10 on 5 (findings 14, 15, 30, 32, 34, 38, 40; fast tilize counts twice, once per value of `remap`; operand combinations an operation does not support are left out) |
| `contract_alloy.py cross` | Two kernels in a row: the first is every sequence of up to 4 calls; its configuration stays (firmware does not reset it, `tt-1xx/trisc.cc`), the LLK's software copies start afresh (`trisck.cc`: `do_crt1`), and the second kernel, up to 3 calls, starts with configure. Reports what breaks only after an earlier kernel. | 27 fields configure does not set can carry over (26 with UInt16); 1 (entry point, field) pair breaks, in all four scenarios: `pack.execute` with `Dest_remap` 1 after a pack untilize or fast tilize init in the earlier kernel (finding 37). Unbounded: of the 8 `kernel_start` fields, `Dest_remap` is the only one any entry point changes |
| `dest_sync_model.py` | The DEST hand-off between the math and pack threads (semaphores, DEST halves, the packer's or math's ZEROACC), every interleaving for 3 tiles, for SyncHalf with the default release, SyncHalf with the experimental math-side clear, and SyncFull; written by hand from the code (`docs/dest_sync.md`). | mutual exclusion, committed reads and progress hold in all 15 cases; the valid-bit rule of Blackhole `Dst.md` fails in 2: SFPU writes that are the first since the clear, and unpack to DEST without the revert, both in SyncHalf with the default release (finding 44; the LLK's revert covers the unpack case) |
| `prove_hw.py` | Each execute against the hardware: after configure and its init, every requirement of every instruction it issues (`issues` in the bindings) holds, for every format; and each LLK function with a `hw` entry equals the hardware quantity. | 12 executes, 105 requirements: 80 proved, 25 fail (findings 9 to 13, 26 to 29, 35 and 38); 2 of 2 functions equal |

### A second generation: what carries over to Wormhole B0

The claim behind the two layers is that `hw/` is what changes from one generation to the next and the LLK contract is
what stays. Two measurements on Wormhole B0, with no Wormhole `hw/` written yet (`docs/generation_wormhole.md`,
`docs/check_code_wormhole.txt`):

| Measured | Result |
| --- | --- |
| `hw/` state fields against Wormhole's `cfg_defines.h` (`tools/generation_diff.py`) | of 70 fields: 15 identical, 31 at another word address only (the generated register map absorbs it), 5 narrower (the unpacker and packer Y and Z strides and the packer's output strides: 16 bits on Blackhole, 12 on Wormhole), 8 without a Wormhole register (DEST remap and swizzle, the two implied-format switches, the SFPU's DEST format, ZEROACC's absolute mode, the FP8 e4m3 exponent of unpacker and packer, the packer's L1-accumulation drain bit; `Pack_L1_Acc` also sits at another bit), 11 program state |
| `hw/` requirements and legality conditions against the cited ISA sections | of 94: 44 carry over as cited (9 sections never mention Blackhole, 35 mention it away from the field), 21 are job requirements with no citation, 19 have Blackhole-specific text near the field and need reading, 7 are on fields Wormhole lacks, 3 on narrower fields. A heuristic on text (a "Blackhole" within three lines of the field's register names), which finds where to read, not what changes |
| formats | 16 of 17 with the same code; Wormhole has no FP8 e4m3 |
| the LLK contract against the Wormhole LLK (`LLK_ARCH=wormhole_b0 check-code`, same contract and bindings) | 363 of 453 ensured fields are written by the same-named Wormhole functions. Of the other 90: 20 are on fields Wormhole has no register for (or on the LLK's scratch-register conventions, whose names differ), 7 call `_llk_math_reconfig_remap_`, which Wormhole does not have, and 63 are not written as the tool reads the Wormhole code: 20 replay buffers, whose detection patterns follow Blackhole's code, 20 packer strides (narrower on Wormhole and written differently), and fast tilize's packer formats, among others. 141 writes the contract does not mention, 75 of them to packers 1 to 3, which Wormhole configures and Blackhole does not have |

So, measured rather than argued: about two thirds of the hardware fields carry over unchanged except for their address,
and four fifths of the LLK contract's ensured fields are met by Wormhole's code as it stands. The rest is the work
of a Wormhole port: the fields and requirements listed in `docs/generation_wormhole.md`, the packer instances, and
the replay-buffer patterns. `check-code` now also reads REG2FLOP configuration writes, which the Wormhole LLK uses and
the Blackhole LLK does not (the Blackhole results are unchanged). `check-api` was not run on Wormhole.

`validate` reports four properties of the contracts:

- **establish**: every field an execute requires is ensured, with the same value, by its own init, by configure, by the execute itself, or at kernel start.
- **restore**: what an init changes away from configure's value, and whether its uninit puts it back.
- **interfere**: operation A leaves a field changed that B's execute takes from configure.
- **between**: B's execute takes a field from B's init, and entry point A changes it. A called between B's init and B's execute therefore needs B's init again.

None of these is a rule on order. They follow from the lists.

### Proofs for every format: `contract_z3.py`

`validate` compares values as text. `contract_z3.py` translates the contract to Z3 and decides each property for every Blackhole data format of every operand, `face_r_dim` 1, 2, 4, 8 or 16, `num_faces` 1, 2 or 4, and every parameter value the operation supports (its `supports.params`, minus the combinations in `supports.except`, which belong to another operation). For each requirement, Z3 either proves it or gives a counterexample: values for which it fails.

Format predicates, sizes, conditions and arithmetic are translated as the LLK computes them. Every other function in a value (`canonical_z_stride`, `matmul(op)`, `datacopy`) is uninterpreted: Z3 knows only that the same function of equal arguments is equal. A proof therefore holds whatever those hardware functions compute.

| Property | Sequence | Result |
| --- | --- | --- |
| establish | configure, B.init, B.execute | every operation PROVED (tilize 40 requirements, matmul 31, eltwise binary 31, reduce 29, reduce along rows 27, ...) |
| restore | configure, B.init, B.uninit | tilize and unary broadcast PROVED; matmul and both reduces leave `Haloize_mode` set (findings 1 and 25); pack untilize leaves DEST remap on |
| after | configure, A.init, A.execute, A.uninit, B.init, B.execute | 17 requirements fail, all from findings 14, 15 and 38 (pairs of operations whose supported formats exclude each other are not applicable): copy, tilize, fast tilize, transpose and pack untilize after an op that leaves the zero flag at 1; pack after pack untilize or fast tilize (DEST remap) |
| between | configure, B.init, A.entry, B.execute | the requirements that fail, with the values for which they fail |

`prove-sequence` proves a sequence file for all operands. Both correct example sequences are PROVED.

### Searching sequences: `contract_alloy.py` and Alloy

Z3 proves a few shapes of sequence for every format. The sequence search does the other half: for one kernel (a
scenario in `examples/scenarios/`: the formats on each unpacker and the output, and the kernel settings), it tries
every call sequence up to a length, with every supported parameter value of every operation (63 operation variants and 147 entry points
with BF16), and reports the shortest sequence in which an entry point is called with a field it requires not
holding. A sequence counts only if a kernel may write it:

- configure comes first, once;
- an execute or uninit follows its own operation's init, with no other init on the units that init sets in between;
- an operation whose uninit the compute API exposes (`tilize_uninit`, `reduce_uninit`, ...) calls it before another
  operation's init on its units;
- other operations' executes and uninits, and reconfigures, may come anywhere after configure.

`contract_alloy.py alloy` writes the same search as an Alloy 6 model, one `run` per entry point, with a Java runner
that prints each sequence Alloy finds; `run_alloy.sh` runs it for every scenario next to the Python search, so the
two can be compared. Alloy's sequences have exactly the given length (padded with calls that change nothing
relevant); the Python search gives the shortest. Results with up to 5 calls:

| Scenario | Broken (entry point, field) pairs | What |
| --- | --- | --- |
| BF16 | 28, on 9 entry points | a 32-bit transpose leaves the zero flag at 1 for copy, tilize, fast tilize, transpose and pack untilize (findings 14, 38); pack after pack untilize from DEST runs with DEST remap on (15); a packer reconfig between the init and execute of tilize and both untilizes (30); a packer reconfig after reduce's init (32); L1 accumulation left on for tilize and the untilizes (34); for fast tilize, a reconfig of unpacker A, the packer or the tile shape, or L1 accumulation, between its init and execute (40). Fast tilize's 7 pairs count twice, once per value of `remap`; without it, 14 on 7 as on 13 December |
| FP32 DEST, unpack to DEST (`unpack_to_dest: true`) | 32, on 7 | the same, plus for fast tilize the FP32-DEST reconfig and the unpacker's and packer's format between its init and execute (40); copy, tilize and pack untilize no longer need the zero flag, because the tile goes straight to DEST |
| FP32 DEST, Default mode (`unpack_to_dest: false`, unpacked Tf32) | 36, on 9 | the zero flag also for copy, tilize and pack untilize |
| UInt16 | 10, on 5 | the same without the zero flag, whose default is 1 for UInt16; fast tilize does not support UInt16 and is left out (it had 12 pairs) |

The scenarios have no 8-bit input, so finding 36 (8-bit tilize only) is not among them; `examples/sequences/tilize_reconfig_tile_shape_8bit.yaml` shows it.

### Sequences: `check-sequence`

A sequence file lists the calls, the operation parameters for each, the kernel settings, and what the kernel configured on each unpacker and its output (formats, tile shape). Values are computed for those operands (`contract_values.py`). Format predicates are evaluated as the LLK evaluates them (`is_8bit` as `IS_8BIT_FORMAT`). Hardware functions stay terms, and the same function of the same arguments is the same value. A value that cannot be computed is reported as *undecided*, with the reason, never as a failure.

From `examples/sequences/matmul_init_tilize_init_matmul_execute.yaml`:

```
   4. matmul.execute           10 not met
        - not met: matmul.execute.requires:unpack.Tileize_mode = 0: is 1, set by call 3 (tilize.init.ensures:unpack.Tileize_mode)
        - not met: matmul.execute.requires:unpack.Num_faces[in1] = 4: is 1, set by call 3 (tilize.init.ensures:unpack.Num_faces[in0])
        - not met: matmul.execute.requires:unpack.MOP = matmul(op): is tilize(srcA, op.ct_dim, op.narrow_tile), set by call 3 (tilize.init.ensures:unpack.MOP)
        ...
```

## Findings

1. **Haloize_mode after matmul.** Matmul's init sets `Haloize_mode` to the transpose flag, and its uninit (empty) leaves it set. Every other unpack init sets it again, so no operation is affected.
2. **Tilize and matmul share program state.** They share the MOPs, the unpacker x_end, `Haloize_mode` and math ADDR_MOD slots 0, 2 and 3. Matmul's replay buffers and slots 1, 4 and 5 are not touched by tilize. Z3 states the conditions exactly. For example, tilize's init between matmul's init and execute breaks `Num_faces` only for tiles with more than one face, and `Haloize_mode` only when matmul transposes.
3. **Matmul's ADDR_MOD slots.** Matmul's init programs ADDR_MOD slots 0 to 5. With the row MOP or the throttled MOP, its execute also programs slot 6 at entry and restores it before returning.
4. **ADDR_MOD 6 and 7 are now invariants.** Slots 6 and 7 used to be programmed by matmul's init and by some SFPU inits alike, so an SFPU init between a throttled matmul's init and execute changed a slot matmul relied on. Since #63389 and #63390 (merged on 26-27 November) configure sets them to fixed values on the math and pack threads (`llk_math_common.h:29-41`, `llk_pack.h:468-490`), and "any op that reprograms either slot must restore its invariant before returning". The contract states exactly that: configure ensures them, matmul's execute ensures them again. `check-code` caught this change: on the commit before it reported matmul's init no longer setting slot 6 and configure setting slots 6 and 7 that the contract did not mention.
5. **`mm_uninit` on Blackhole.** It calls no LLK function, because it is Quasar-only (`matmul.h:148-152`), so the LLK matmul uninits are not reached from the compute API.
6. **Tilize puts the packer in Tilize mode, and its uninit takes it out.** On Blackhole, `tilize_init` arms the packer in Tilize mode (its own MOP, replay buffer, ADDR_MODs and a Z stride two faces long for full-width tiles), except for 8-bit inputs. `tilize_uninit` re-inits the packer in Default mode (`tilize.h:241-243`). An op that packs after tilize without its own pack init relies on that uninit; Z3 proves tilize's uninit restores every field its init changed.
7. **Datacopy relies on a zero flag it does not set.** Tilize's math execute (datacopy) relies on the zero flag, which neither its init nor its execute sets. It holds configure's default unless an earlier op changed it (marked TO CONFIRM in the contract).
8. **The compute API switches the config context.** `api/compute/experimental/sdpa_weighted_reduce.h:139` switches the unpacker config context itself. It does so through the LLK helper, so the invariant holds.

From the operations added after tilize and matmul:

14. **Some ops leave the zero flag at 1, and the datacopy ops take whatever they find.** `transpose_dest`'s execute sets `Zero_Flag_disabled_src` to 1 and leaves it (`llk_math_transpose_dest.h:186`), and so do the 32-bit and the UInt16-with-FP32-DEST paths of unary broadcast (`llk_math_eltwise_unary_datacopy.h:121, :320`, which mark the LLK's copy unknown). The ops built on datacopy (copy, tilize, transpose, pack untilize) set the flag neither in their LLK init nor in their execute, so their result for denormals, -0.0 and 16-bit integers depends on the op that ran before (Z3: "after" fails for all four, for any format). Eltwise binary, reduce and matmul set it in their init. **Confirmed on silicon** (13 Dec 2026, BF16, 16-bit DEST, DEST read before the pack): tilize alone runs with the flag at 0 and writes −0.0 and denormals into DEST as +0 (all 200 special values); the same tilize after `transpose_dest` in the same kernel runs with the flag at 1 (left by `llk_math_transpose_dest.h:186`; `tilize_init` does not reset it) and DEST keeps them bit-exact; likewise after `copy_init` + `copy_tile`. The packed output is +0 in all three cases because the packer rounds (finding 9).
15. **Pack untilize turns DEST remap on and nothing turns it off.** `pack_untilize_init` calls `_llk_math_reconfig_remap_(true)` (`pack_untilize.h:39`), and neither `pack_untilize_uninit` nor any other function in the LLK or the compute API sets it back (only `llk_math_common.h:89` writes it). Every later op runs with `remap_addrs` and `swizzle_32b` on. On silicon it was harmless in every tested case (finding 37); the hardware contract says only that all clients of the same data must agree. On silicon a BF16 add and an FP32 add (SFPU path) after pack untilize are bit-exact with remap on (finding 37).
16. **Switching FP32 DEST off clears the packer's 32-bit read even for 32-bit DEST formats.** `_llk_set_fp32_dest_acc_` sets `Read_32b_data` to `enable` alone (`llk_fp32_dest_acc.h:67-69`); configure and the packer reconfig set it also when DEST holds Float32, Int32 or UInt32 (`cpack_common.h:479-483, :556`). After `disable_fp32_dest_acc` with such a DEST format, the packer reads DEST as 16-bit until the next packer reconfig. **Confirmed on silicon** (13 Dec 2026): after `set_fp32_dest_acc<false>` a Float32 pack is wrong in 1024 of 1024 elements, with `Read_32b_data` read 0.
17. **32-bit transposes and broadcasts end with FP32 DEST on, whatever the kernel set.** The 32-bit paths of transpose in DEST and unary broadcast turn `Fp32_enabled` off around MOVB2D (a Blackhole bug) and set it to 1 at the end, not back to what it was. That is right because 32-bit tiles need FP32 DEST, but nothing checks that a kernel transposing or broadcasting a 32-bit tile has it. They also leave `SFPU_Fp32_enabled` alone, so the invariant `Fp32_enabled == SFPU_Fp32_enabled` holds only under that condition. **Confirmed on silicon** (13 Dec 2026): in a BF16 kernel with `fp32_dest_acc` off, a 32-bit `transpose_dest` leaves `Fp32_enabled` at 1, and the next BF16 add is wrong in 933 of 1024 elements.
18. **The packer reconfig keeps the exponent section size for most formats.** `reconfig_packer_data_format` sets `Exp_section_size` for BFP outputs and zeroes it for Lf8 and Int8, and leaves it for every other output (`cpack_common.h:560-577`), while configure sets the face count for every format. Harmless if only BFP output reads it. The reconfig also sets Default-mode strides, so between a tilize or untilize init and its execute it breaks the packer's Z stride (`validate`: between).
19. **Reduce's mask clear does not restore everything its config set.** `_llk_pack_reduce_mask_clear_` turns the face-set select off and clears the edge masks and row-set mappings, but leaves `TILE_FACE_SET_MAPPING_0` and the face-set select value as the config wrote them (`llk_pack_common.h:337-360`). The contract assumes these are not read while the select is off (TO CONFIRM).
20. **The compute API map missed every unpack reconfig.** `reconfig_data_format*` calls `llk_unpack_reconfig_data_format_*<..., dim_stride_of(...), ...>`, a template argument with a call in it, which the tools' call pattern did not accept. `check-api` therefore saw only the math half of every data-format reconfig. Fixed in the tools; now all 298 pairs reach the LLK function named.

From moving the contract from 82049e5 (27 November) to 98586b0 (9 December), 174 changed LLK and compute API files:

21. **`check-code` caught the reduce rewrite.** Run unchanged on 98586b0, it reported 4 writes the contract did not mention, all from the fast-reduce rewrite (#60736, 7 December): reduce's math init now programs ADDR_MOD slots 4 and 5 (max along rows), and the zero flag goes back to the default in reduce's uninit, no longer in its execute. Everything else still matched (379 of 379 ensures written; `check-api` 298 of 298).
22. **What the checks could not see.** Read from the diffs of covered files: reduce now swaps its operands for sum and average along rows (the scaler goes to srcA, the data to srcB; the compute API asks the caller for `reconfig_data_format(icb_scaler, icb)` first, `reduce.h:68-69`), which is now its own operation, `reduce_row_sum`; `transpose_init` no longer passes `acc_to_dest` (#68187), so the binding's template arguments were stale; broadcast moves with MOVB2D in more cases and the compute API now sets the zero flag for it (#67618, `bcast.h:77-80`); matmul takes tensor shapes (#61665), which changes no state in the contract. None of these changes the set of fields written, so `check-code` passes over them: operand roles, template arguments and values are not compared with the code.
23. **Max along rows now keeps the zero flag at 1 until reduce's uninit.** Its init and every execute set it to 1; only `reduce_uninit` returns it to the default (`llk_math_reduce.h:480-489, 497-501`). A datacopy op after it with no uninit between runs with the flag at 1 (finding 14).
24. **The tools ran out of memory on 98586b0.** Reading a function with its helpers repeated a helper's text once per call site, which grows exponentially once helpers call shared helpers several times, as the new `llk_lib/hal/` and SFPU code does. Fixed: each function's text is read once.


### The LLK against the hardware: `prove_hw.py`

The two parts meet in `llk_bindings.yaml`: each execute lists the hardware actions its code issues, with their
parameters and the condition under which it issues them (tilize's math issues MOVA2D without FP32 DEST and for
formats other than UInt8, and ELWADD otherwise). For each, `prove_hw.py` takes the state configure and
the init leave, assumes the operands are legal for every action the execute issues, and proves each requirement for
every format or gives a counterexample, with common formats (BF16, FP32, BFP8, BFP4, FP16) where one exists.

Twelve executes list what they issue: tilize, matmul, copy, eltwise binary, broadcast binary, reduce, reduce along rows
(math only for the last five), pack, the three generic SFPU entry points, and fast tilize (its MOVA2D only: `hw/` has no
action yet for its 8-row UNPACR or its strided PACR). The actions are UNPACR into SrcA and SrcB, UNPACR in tileize mode, MOVA2D,
MVMUL, ELWADD/ELWSUB/ELWMUL, GMPOOL, GAPOOL and PACR. Matmul, eltwise binary, broadcast binary and reduce along rows
meet every hardware requirement of what they issue. The LLK's stride functions
(`canonical_unpA_z_stride`, `canonical_unpA_y_stride`, computed from the format's low two bits) equal the ISA's
(the unpacker divides its output address by 4 for 32-bit formats and 2 for 16-bit ones) for every format.

## Findings against the hardware

From `prove_hw.py`. Each names the requirement, its ISA source in `hw/tensix_rules.yaml`, and the counterexample.

9. **Tilize flushes denormals and -0.0**. MOVA2D with `Zero_Flag_disabled_src` at 0 turns a datum
   whose exponent bits are 0 into +0, and an INT16 datum with a zero low byte into 0 (`MOVA2D.md`, `SrcASrcB.md`).
   Tilize takes the flag from configure, whose default is 0 except for UInt16. So a BF16 or FP16 tilize is not
   bit-exact for denormals and negative zero. The LLK's own comment agrees that a data move wants the flag at 1
   (`cmath_common.h:41-46`), and the compute API's `copy_init` sets it; tilize's init does not.
   **On silicon (13 Dec 2026) the loss is confirmed and has a second, larger cause: the packer.** BF16 tilize (fast and
   regular) and copy output −0.0 and denormals as 0x0000. With the zero flag at 1, DEST holds them bit-exact (read
   before the pack), and the packer drops them: the LLK leaves `PCK_DEST_RD_CTRL_Read_int8` at 0 for BF16
   (`cpack_common.h:483, :553`), which makes the early conversion from BF16 `Dst` a rounding conversion that flushes
   denormals and turns −0 into +0 (`Packers/FormatConversion.md`). With it set to 1 the output is bit-exact. So every
   BF16 pack from 16-bit DEST loses them, not only tilize's; setting the flag alone does not help. Setting `Read_int8`
   is not a general fix: from 32-bit DEST it turns rounding into truncation, and with BFP8 output −0 becomes −infinity.
   The hardware contract has no rule yet that a BF16→BF16 pack is exact only with `Read_int8` at 1. The first stage
   is confirmed too: with the flag at 0 (tilize alone) DEST already holds +0 where the input had −0.0 or a denormal;
   with the flag left at 1 by an earlier op in the kernel, DEST keeps them (finding 14).
10. **Packer reads 32-bit DEST that the moves wrote as 16-bit.** Configure sets `Read_32b_data` when DEST's format is
    Float32 or a 32-bit integer, even without `fp32_dest_acc`, while MOVA2D writes 32-bit datums only with
    `Fp32_enabled`. Fails for DEST Float32 without `fp32_dest_acc`. Real only if a kernel can configure that pair;
    the contract does not say it cannot.
    On silicon (13 Dec 2026) not reachable through the compute API: with Float32 in and out and `fp32_dest_acc` off,
    `compute_kernel_hw_startup` does not set `Read_32b_data`, and the copy is exact. LLK-level only.
11. **Int8 tilize without FP32 DEST is undefined.** Configure sets `INT8_math_enabled` for Int8 operands; MOVA2D with
    `INT8_math_enabled` and without `Fp32_enabled` updates the DEST valid bits at the wrong rows (`MOVA2D.md`,
    undefined). Fails for Int8 input (L1 Int8 or UInt8 unpacked as Int8) without `fp32_dest_acc`.
    On silicon (13 Dec 2026), not as a designed test: a UInt8 tilize with 16-bit DEST gave all zeros, even with no
    reconfig, which is consistent with this finding; ttnn avoids it by requiring 32-bit DEST for UInt8 tilize on
    Blackhole (`tilize_multi_core_block_program_factory.cpp:47`), while the LLK itself does not.
12. **Exponent thresholding is used, and the ISA calls its use unsupported** (`ExponentThresholding.md`). Configure
    enables it for BFP-A outputs with FP32 DEST, as a workaround for budabackend#1394 (`cpack_common.h:380-412`).
    Either the ISA documentation lacks a case, or the workaround rests on unsupported behaviour.
13. **Unconfirmed: packer Y stride with FP8 e4m3 output from FP32 DEST.** The packer divides its DEST address by the
    datum size of `In_data_format` (`InputAddressGenerator.md`), which configure sets to Float16 for e4m3 output; the
    Y stride is set from the DEST format (64 for Float32 against 32). This matters only if the pack program steps
    DEST rows with Y.
    On silicon (13 Dec 2026) the Y-stride concern is not reproduced: every datum lands in the right place. The e4m3
    values themselves differ from round-to-nearest-even in 560 of 1024: all 606 normal values fit "round to 10
    mantissa bits, then truncate to 3" (a hypothesis that matches every measurement), subnormals in [2^-7, 2^-6) lose
    the hidden bit, smaller ones become ±0, and values ≥ 480 come out as 0x7f. All of this is the documented conversion
    (`Packers/FormatConversion.md`: rounding to FP16 in the early conversion, then `FP16ToE4M3`, which truncates, keeps
    the top three mantissa bits for [2^-7, 2^-6), returns signed zero below, and saturates to 0x7f, the largest value
    480, since e4m3 as packed has no NaN). One interoperability point: OCP e4m3fn, which torch uses, reads 0x7f as NaN.

Also from the hardware: tilize's row pitch (`Shift_amount`) is now a field (`unpack.Row_stride`). The LLK sets it in
tilize's init and clears it in its uninit, but the contract did not say so, and `check-code` could not notice,
because it shares a config word with `Tileize_mode`. The row pitch is 16-byte units in 12 bits, so tilize's block is
at most 65520 bytes wide (`ct_dim` up to 511 for FP32); nothing checks it.

From the FPU actions added on 10 December (ELWADD/ELWSUB/ELWMUL, GMPOOL, GAPOOL):

25. **Three proofs were vacuous: a tool bug.** `contract_z3.py` encoded a parameter compared with a name (`op.pool == max`, `op.dim == row`, `op.bcast`) as a number, and a `supports` list of names as an empty disjunction, so the domain of reduce, reduce along rows and broadcast binary had no values and every claim about them was PROVED. Found when `prove_hw.py` proved that max along rows runs ELWADD with the zero flag at 0, which its init sets to 1. Such parameters are now named values, and `check` reports an empty domain instead of proving anything. With the fix, establish still holds for all three; restore now shows that both reduces leave `Haloize_mode` at 1 after a row reduce, harmless for the same reason as finding 1.
26. **Max along rows runs ELWADD with the zero flag at 1, which the ISA says should not be used.** The transpose of the partial result goes through MOVD2B and ELWADD onto a zeroed SrcA (`llk_math_reduce.h:89-96`), and the LLK keeps the flag at 1 on purpose, so that datums with a zero low byte survive the move (`llk_math_reduce.h:480-489`). For ELWADD, flag 1 is the "asymmetric keep SrcB denormals" mode, which `ELWADD.md` marks unsupported. **On silicon (13 Dec 2026)** values with a zero low byte (0x4100, 0x4280, 0x3F00, 0x4000, 0xC000, 0x0080) come out exact, in DEST and at the output: the mode does what the LLK uses it for in the tested cases. Rows whose maximum is −0.0 or a denormal give +0 already in DEST, as documented: GMPOOL flushes SrcA datums with a zero exponent to +0, sign included (`GMPOOL.md`, `ReadAndScaleSrc`), and ELWADD's 0 + x turns −0 into +0. What remains is a documentation question: whether this use (SrcA all zeros) is supported.
27. **Integer max with FP32 DEST (wrong on silicon).** GMPOOL ranks integer-8 datums as BF16 when `Fp32_enabled` is set (`GMPOOL.md`), and configure sets it from `fp32_dest_acc` for every format. The LLK forbids integer max only along rows (a `static_assert` in `_llk_math_reduce_`); max along columns or both with Int8 input and FP32 DEST is not ruled out. Real only if a kernel does that. **On silicon** (13 Dec 2026): UInt8 and Int8 max along columns with 32-bit DEST is wrong in 32 of 32 columns; every output equals the max over rows 16–31 with the low 3 bits cleared (& 0xF8), so the upper half's result is lost and the value truncated. With non-negative inputs the test cannot tell "ranked as BF16" from the right order, but the result is wrong either way, and the LLK forbids integer max only along rows.
28. **Copy has tilize's datacopy findings.** Copy issues the same MOVA2D, so findings 9 and 11 hold for it too: with configure's default flag, a BF16 or FP16 copy is not bit-exact for denormals and -0.0, and with an Int8 operand on either unpacker MOVA2D runs with `INT8_math_enabled` and without FP32 DEST. The compute API's `copy_init` sets the flag itself (`tile_move_copy.h:69`), so the first holds only for LLK-level callers.
29. **Findings 10, 12 and 13 hold for every pack, not only tilize's.** Bound to `pack.execute`, PACR fails the same three requirements, from configure and the packer init. On silicon none of the three showed through the compute API (10 not reachable, 12 not runnable, 13's layout correct).
30. **A packer reconfig after the untilize inits undoes them (confirmed on silicon).** `validate` reports that `reconfig_pack` between the init and execute of tilize, pack untilize and pack untilize from DEST sets the packer's Z stride (and for untilize the x end) back to the default program's values, and that pack untilize from DEST has no uninit for the Z stride it changes. Accepted in `accepted_findings.yaml`. **Confirmed on silicon** (13 Dec 2026, BF16, `block_ct_dim` 1): with `pack_reconfig_data_format` between `pack_untilize_init` and `pack_untilize_block`, to the same or another BF16 buffer, 512 elements are wrong: faces 0 and 1 are right, and the lower half is shifted by one face (output row 16+i = input row i, columns 16–31, then input row 16+i, columns 0–15). The only register that differs is `PCK0_ADDR_CTRL_ZW_REG_0_Zstride`, 1024 → 512, the Default value, written by `set_packer_strides<Default>` from `cpack_common.h:589`, as the contract says (the x end is program state and cannot be read). With the reconfig's `<true>` variant, the extra `llk_pack_init<Default>` also replaces the MOP and the output becomes a plain tiled pack (992 wrong). Control without the reconfig: bit-exact. The same for pack untilize from DEST (512 of 1024 wrong, faces 2 and 3 shifted by one face) and for tilize (512 of 1024 wrong, output row 16+i from input row 8+i, half a face because tilize leaves the tile in DEST in row-major order).
31. **Nothing writes `FP16A_FORCE_Enable`.** Every FPU instruction needs it at 0 (`ELWADD.md`, `GMPOOL.md`, `MOVA2D.md`: unsupported otherwise), and no code in tt-metal writes it, so the LLK relies on its reset value. It is now in `kernel_start` (open question 1).

From the sequence search (`contract_alloy.py`, 10 December):

32. **A packer reconfig between reduce's init and its uninit trips an assertion.** `pack_reconfig_data_format` asserts that the packer reads one row per face (`cpack_common.h:539-543`), and reduce's init sets it to the face height until `reduce_uninit`. The assertion's own message says the reduce mask should have been cleared first: the search finds, in three calls, the sequence the authors guard against. Nothing in the API stops a kernel from writing it. On silicon, in a release build (no assertions), a packer reconfig between `reduce_init` and the reduce tile left the output identical to the control: the requirement guards the assertion, not a wrong result.
33. **Reduce's execute required a flag it sets itself.** For max along rows, the execute sets the zero flag to 1 at its start (`llk_math_reduce.h:244-247`), so it does not need it on entry; the contract required it, which made a data-format reconfig between reduce's init and execute look like a break. Fixed in the contract: the execute requires the default flag only for the other reduces.
34. **Tilize and the untilizes need L1 accumulation off, and their inits do not turn it off.** Their executes require `Pack_L1_Acc` at 0, which configure sets and nothing in their inits writes, so a `pack_l1_acc` call before or after their init breaks them. **Confirmed on silicon** (13 Dec 2026): a kernel running the sequence the sequence search found (`tilize_init`, `pack_reconfig_l1_acc(1)`, `tilize_block`) into an output buffer holding C writes C + X, bit-exact, for both tiles; the same when L1 accumulation is turned on before `tilize_init`; the next program is correct, so the risk is within one kernel. The same holds for pack untilize and pack untilize from DEST (output = old + new, all 1024 elements). The sums are exact, so these packers do accumulate correctly.

From the hardware contract extended on 10 December (`hw/tensix_ordering.yaml`, `hw/noc.yaml`, the instruction catalogue):

35. **The LLK lets a kernel turn on stochastic rounding, which the ISA calls unsupported.** Configure sets the FPU, gasket and packer stochastic-rounding bits from its rounding mode (`llk_unpack_common.h:100-106`); the ISA says setting any of them is `UnsupportedFunctionality`, and that in the packer's BFP conversion stochastic rounding is biased and can turn a datum into zero (`MatrixUnitArithmetic.md`, `Packers/FormatConversion.md`). `prove_hw.py` reports it for every FPU instruction and PACR an execute issues (11 of its 23 failures), for kernels that enable it. **On silicon** (13 Dec 2026): stochastic rounding can be turned on without changing the LLK, through the public `_llk_unpack_configure_stoch_rnd_<Pack>()` that production kernels call directly (gasket and packer bits read 1). Packing FP32 DEST to BF16, 32768 values per fraction, 9 seeds: values exactly halfway round up in magnitude 49.2% on average (46.9–50.5%), at 1/4 26.2% (24.0–28.8%), at 3/4 77.1% (75.0–79.3%). The bias toward larger magnitude the ISA describes is not clearly shown: none at the halfway point, a 1–2 point excess at 1/4 and 3/4 within the spread between seeds, which is about five times what independent random numbers would give (successive PRNG values are not independent). Without stochastic rounding the packer rounds ties away from zero, as documented. The finding stands as reliance on a feature the ISA calls unsupported.
36. **A tile-shape reconfig after the tilize init breaks the 8-bit tilize, not the others (confirmed on silicon).** The 8-bit tilize walks the faces with the unpacker's Z counter (UNPACR AddrMode 0b00010001, `llk_unpack_tilize.h:217-296`), and the face width and count enter the address only through Z and Y (`UNPACR_Regular.md`, FirstDatum). `reconfig_tile_shape_srca` writes `Tile_x_dim` and `Num_faces` (`llk_unpack_common.h:145-149`); after the 8-bit init, which sets `Tile_x_dim` to 16, that moves faces 1-3. Its own comment says a num_faces-only change "is fully handled here" (`llk_unpack_common.h:125-126`). The other formats unpack the whole tile at once, with Z reset per tile and the extent from the x end the init sets, so the reconfig does not matter: on silicon (13 Dec 2026) BF16 tilize with a reconfig to a 16x32 operand between init and execute was bit-exact. First found by `validate` with the requirement written for every format; the contract now requires the two fields only on the 8-bit path, and `examples/sequences/tilize_reconfig_tile_shape_8bit.yaml` shows the 8-bit case (`check-sequence`: 1 not met; the BF16 sequence: 0). **Confirmed on silicon** (13 Dec 2026) for UInt8 (with FP32 DEST, which Blackhole needs for UInt8): with the reconfig between init and execute, faces 1-3 of both tiles are wrong and face 0 is exact; each wrong face is read at a Z step of 256 B instead of 16 B, partly past the end of the input block. Control without the reconfig: bit-exact. Int8 and other shapes not run.
37. **DEST remap stays on across kernels and processes; the contract assumes it off.** Firmware does not reset config registers between kernels (`tt_metal/hw/firmware/src/tt-1xx/trisc.cc`: once `reset_cfg_state_id()` and `PRNG_SEED`, then the kernel loop writes no config), and on silicon config survives `close_device` and a new process. Every caller of `_llk_math_reconfig_remap_` passes `true` (pack untilize init, fast tilize init, fast untilize, the experimental `compute_kernel_hw_cleanup`), so after any of them every later kernel runs with `remap_addrs` and `swizzle_32b` on. Read on silicon (13 Dec 2026) with tt-exalens on clean cores: 0 → 1 after an untilize and after a fast tilize, still 1 after a following `ttnn.add`; controls 0. The contract's `kernel_start` assumes `Dest_remap` 0 and `pack.execute` requires 0; the BF16 add, an FP32 add (SFPU path) and an FP32 or BF16 matmul with `fp32_dest_acc_en` (FPU, 32-bit DEST, HiFi4, 128×128; same core before and after, and two cores with remap 1 and 0 in one run) give bit-identical results, so in the tested cases the contract is wrong, not the LLK. Not covered: DEST written through one mapping and read through another.

Since 10 December `hw/` also has actions for unpacking to DEST, the moves (MOVD2A/MOVD2B, MOVB2D, MOVB2A), ZEROACC and the SFPU's loads and stores, and an ordering file (`hw/tensix_ordering.yaml`, 30 rules on STALLWAIT, semaphores, the DEST hand-off and configuration-write hazards). Of these, only the SFPU loads and stores are bound to LLK executes (both generic SFPU entry points meet them); the others are not, because the LLK decides them inside the execute (unpacking to DEST, `llk_unpack_A.h:130`) or toggles the configuration around them (the 32-bit moves), which a contract of state at entry-point boundaries cannot follow. The ordering rules are not checked against the LLK code: they are rules on instruction sequences, for code that issues Tensix instructions, and are written for people and agents writing it (`docs/hw_guide.md`). The one exception is the DEST hand-off between the math and pack threads, which `tools/dest_sync_model.py` models from the LLK's acquire, commit, wait and release functions and checks over every interleaving (finding 44).

## CI

`ci/llk-contract-checks.yaml` is a GitHub workflow (copy it to `.github/workflows/`). It runs on pull requests that touch the Blackhole LLK, the compute API, the Blackhole register definitions or this folder, needs only Python (PyYAML, jsonschema, Z3), and fails when:

- `check-hw` finds an error in the hardware contract;
- `validate --accepted contract/accepted_findings.yaml` finds an error or a finding no entry accepts;
- `check-code --strict` finds a field an entry point ensures that its LLK functions no longer set, or a write the contract does not mention;
- `check-api --strict` finds a compute API function that no longer reaches the LLK function the contract names.

The proofs run and print their summary but do not fail the job: a proof failure is a finding about the LLK, already listed here. Run on 98586b0 with the contract of 82049e5, the job would have failed on the reduce rewrite (finding 21). A failing job is fixed by updating the contract with the code, or, for a `validate` finding that is intended, by accepting it with its reason.

Because accepting a finding silences it, whoever can edit `contract/` can make the job pass. `ci/CODEOWNERS.snippet` proposes CODEOWNERS lines so that a change to the contract, the accepted findings or `hw/` needs a review from the LLK maintainers or the architects.

From adding fast tilize (13 December, after the first silicon checks; 38 and 40 were run later, see Silicon checks at scale below):

38. **Fast tilize has tilize's zero-flag findings.** Fast tilize copies SrcA to DEST with MOVA2D (8 rows at a time, `llk_math_fast_tilize.h:59`) and neither its init nor its execute sets `Zero_Flag_disabled_src`. `prove_hw` reports the exact-copy requirement failing from configure's default (finding 9's first stage), and Z3 "after" fails for fast tilize after unary broadcast, a 32-bit transpose or transpose in DEST, which leave the flag at 1 (finding 14); the sequence search finds the same. Until now this was seen by reading the code only. The packer stage of finding 9 was measured for regular and fast tilize on 13 December. **On silicon:** after `transpose_32b` (FP32) or `transpose_dest` (BF16) fast tilize keeps −0.0 in DEST (and BF16 denormals), the control turns them into +0; the output is the same, as the packer rounds.
39. **Fast tilize's init clears FP32 DEST alone.** With `fp32_dest_acc` the init clears `Fp32_enabled` so that MOVA2D treats DEST as 16-bit, and the uninit sets it back; `SFPU_Fp32_enabled` is not touched, so the invariant `Fp32_dest == SFPU_Fp32` does not hold between them (`llk_math_fast_tilize.h:37-43, 89-98`). Stated in the contract as an exception to `INV-FP32` (validate prints it). Harmless unless something reads the SFPU's view between fast tilize's init and uninit.
40. **A reconfigure between the fast tilize init and execute undoes it (confirmed on silicon)** (as findings 30, 34 and 36). Fast tilize reads 8 SrcA rows per UNPACR with a Z stride of 256 bytes, a tile descriptor of 32 datums by 16 rows, and packs with strided DEST reads. A data-format reconfig of unpacker A (`reconfig_srca`, `reconfig_both`) writes the canonical Z stride and the format back; a packer reconfig writes the default Y and Z strides, the source format and the 32-bit read; a tile-shape reconfig writes `Tile_x_dim` and the face count; `fp32_dest_acc` turns FP32 DEST back on; `pack_l1_acc` turns accumulation on. Found by `validate` (between) and the sequence search; `examples/sequences/fast_tilize_reconfig_srca.yaml` shows one (`check-sequence`: Z stride 256 required, 512 found). `fast_tilize_init_with_dt` reconfigures before the init, which is safe.
41. **Fast tilize converts Float32 input to BF16.** The init sets unpacker A's output format to Float16_b when the input is Float32 or Tf32, because MOVA2D cannot write 32-bit DEST rows in this flow (`llk_unpack_fast_tilize.h:52-71`, which says so). A fast tilize of a Float32 tensor is therefore not exact; the comment says it matches what Metal consumed before.
42. **The source reader skipped every file with a C++14 digit separator.** `llk_source.strip` read the apostrophes in `0b00'01'00'01` (`llk_unpack_fast_tilize.h:25`) as character literals, so it lost the rest of the file and `check-code` reported the fast tilize unpack functions as not found. Fixed; the earlier results do not change (406 of 406 still set for the 52 entry points of 13 December).
43. **Z3 treated the kernel's flags as any integer.** `kernel.fp32_dest_acc`, `fpu_srnd` and `pack_srnd` were unconstrained integers, so a value such as `1 if kernel.fp32_dest_acc` could differ from `kernel.fp32_dest_acc` (counterexample: 2447). They are now 0 or 1. The earlier contract gives the same results with the fix (14 "after" failures, every establish PROVED).

From modelling state across kernels and the DEST hand-off between threads (13 December, not run on silicon):

44. **Unconfirmed: in the default SyncHalf flow, SFPU writes can lose their DEST valid bits to the packer's ZEROACC of the other half.** On Blackhole, "If a `ZEROACC` executes in the same cycle as a Vector Unit or unpacker write to `Dst`, the write's update of `DstRowValid` is lost, even if the `ZEROACC` targets other rows (e.g. the other half of a double-buffered `Dst`) ... Software must not let such writes race with another thread's `ZEROACC`" (BlackholeA0 `Dst.md`), and the packer reads undefined rows as zero (`ZEROACC.md`). The default release (`llk_pack_common_api.h:123`, `clear_dest` true) clears the packed half with a ZEROACC on the pack thread (`llk_pack_common.h:66-96`) while, in SyncHalf, the math thread is already writing the other half. SyncHalf is the default (`dst_full_sync_en = false`, `tt_metal/api/tt-metalium/workload/legacy/kernel_types.hpp:76`, turned into `DST_SYNC_MODE` by `tt_metal/jit_build/genfiles.cpp:1257`). `tools/dest_sync_model.py` finds the interleaving: the packer clears half 0 while an SFPU store writes half 1, and later packs half 1. It matters only for a write that makes rows defined: rows that no FPU instruction has written since their clear, such as `fill_tile` (`ckernel_sfpu_fill.h`, SFPU stores only) or an SFPU op that writes a DEST index it did not read. For unpack to DEST the LLK already guards against the same race (budabackend#2730): datacopy, `top32_rm` and `topk_xl_copy` issue a ZEROACC with Revert after the unpack (`llk_math_eltwise_unary_datacopy.h:94-112`), and the model shows that this closes it. SFPU writes have no such guard. The experimental `reg_api.h` clears on the math side instead (`_llk_math_clear_dest_section_`, whose comment asks for "no independent DST writer") and the model finds no race there; SyncFull has none either. Whether it happens depends on timing: a test would run `fill_tile` into a fresh DEST tile in SyncHalf for many tiles and count tiles with zero rows.

## Silicon checks (13 December 2026)

Run on a Blackhole p100a from a tt-metal build at `59a51d5`, with custom kernels through `ttnn.generic_op`, DEST read before the pack (`dbg_halt` and DPRINT), and config registers read with tt-exalens. The path each test took was confirmed from the kernel cache.

| Finding | Result |
| --- | --- |
| 11 | Consistent (not a designed test): UInt8 tilize with 16-bit DEST gave all zeros; ttnn requires 32-bit DEST for it |
| 14 | Confirmed in DEST: tilize, pack untilize, LLK-level copy and transpose write −0.0 and denormals as +0 when run alone (flag 0) and keep them after `transpose_dest` in the same kernel (flag 1); their inits do not set the flag |
| 35 | Stochastic rounding turns on through a public LLK function; the documented bias is not clearly shown (49.2% at the halfway point, 1–2 points up at 1/4 and 3/4, within seed spread) |
| 9, 28 | Loss of −0.0 and denormals confirmed in two stages: MOVA2D at flag 0 already writes +0 into DEST, and the packer's rounding conversion (`Read_int8` 0) removes them even when DEST keeps them |
| 26 | Values with a zero low byte survive, as the LLK intends; −0.0 and denormals are lost in GMPOOL and ELWADD's 0 + x, as documented |
| 30 | Confirmed: a packer reconfig between the init and execute of pack untilize, pack untilize from DEST or tilize gives wrong output (Z stride back to Default) |
| 16, 17, 27 | Confirmed: wrong output (Float32 pack after `set_fp32_dest_acc<false>`; BF16 add after a 32-bit `transpose_dest`; integer max along columns with 32-bit DEST) |
| 10, 13, 32 | 10 not reachable through the compute API; 13's layout correct (e4m3 values as documented: truncation, saturation to 0x7f); 32 no effect in a release build |
| 34 | The sequence-search counterexample gives old + new (C + X), exact: tilize and the untilizes honour L1 accumulation |
| 36 | Confirmed for UInt8 (faces 1-3 wrong); BF16 unaffected, and the contract now requires the fields only on the 8-bit path |
| 37 | Confirmed: DEST remap carries across kernels and processes; harmless in every tested case, including FPU matmul with 32-bit DEST |
| Register values | Config registers read with tt-exalens while a kernel waited after the entry, BF16 32x32, fp32_dest_acc off. Configure and the tilize init: the 75 register fields behind 55 contract fields hold the contract's values (the three apparent mismatches were the comparison's: `Shift_amount_cntx0..2` are one 12-bit row pitch, and the SEC1 edge mask is not read when every row maps to SEC0; `hw/tensix_state.yaml` now says both). Every init, uninit and reconfigure with a concrete register value: **111 of 111 checks match, 27 entries in 23 operations**, with the state just before each entry read too: 16 fields visibly changed by the entry, 95 already held the value after `compute_kernel_hw_startup` (value confirmed, not who wrote it). `transpose_32b` skipped: its path needs a 32-bit format. One compute API call per entry, first supported parameters |
| `kernel_start` | Fields no code writes (FP16A_FORCE and others) read 0 in every live read; firmware does not reset config between kernels |

### Precision of the findings on silicon

Of the 21 possible problems among findings 1–37 (38 and 40 were run later, see Silicon checks at scale below; with them 11 of 23 are confirmed):

| Outcome on silicon | Findings |
| --- | --- |
| Confirmed: wrong output, or wrong state in DEST | 7, 9, 14, 16, 17, 27, 28, 30, 36 (9) |
| Visible effect | 34 (tilize and untilizes honour L1 accumulation: output = old + new) |
| Harmless, or works as the LLK intends | 15 (remap), 26 (flag 1 keeps zero-low-byte values; −0.0 and denormals lost as documented) |
| Consistent with silicon, not a designed test | 11 (UInt8 tilize with 16-bit DEST gave zeros), 31 (never-written field reads 0) |
| Not reproduced | 13 (layout correct; the e4m3 values follow the documented conversion), 29 |
| Not reachable through the compute API | 10 |
| Documented behaviour not shown | 35 (stochastic-rounding bias) |
| Not testable here | 12 (Bfp8 A output not exposed in ttnn), 18, 19 |

New: 37 (DEST remap carries across kernels; harmless in every tested case).

Of the 14 (entry point, field) pairs the sequence search reports for BF16 kernels, all were run on silicon: 5 give
wrong output (the packer reconfig after the tilize, pack untilize and pack untilize from DEST inits: Z stride and x
end); 3 give old + new (L1 accumulation, as 34); 4 change DEST and are masked by the packer (tilize, pack untilize,
copy and transpose after an op that leaves the zero flag at 1: their inits do not set it, so with the flag at 0 DEST
gets +0 for −0.0 and denormals and with 1 it keeps them; copy only at the LLK level, since the compute API's
`copy_init` sets the flag itself); 1 is harmless (remap); 1 has no effect in a release build (reduce and the packer
reconfig, which guards an assertion). The search's own witness for the four zero-flag pairs, `transpose_32b`, cannot
run with BF16 through the compute API (the format reconfig it needs resets the flag); `transpose_dest` is a witness
that can, and was used.

The existing ttnn unit tests for tilize, untilize and reduce (12 files) pass on the same machine and build: 5,688
passed, 235 skipped, 12 xfail, 10 xpass, 0 failed. None of them runs a path that gave wrong output above.

## Limits

- `check-code` checks that the code writes a field, not the value it writes. Checking values would need each entry point's code translated to Z3 as well, or reading the registers on silicon, which was done for configure and for every init, uninit and reconfigure with a concrete register value, on BF16 with the first supported parameters (Silicon checks).
- The tools read code as text and follow every branch, except `if constexpr` branches ruled out by an entry point's `template` in the bindings. A field set on only some paths counts as set. Thread handoff (`math_wait_for_dest_available`, `dest_section_done`) is not covered.
- Sequences and Z3 take each unpacker to carry one buffer for the whole sequence, so a reconfigure to another buffer is checked on its own, not across calls.
- `trace` and the write check work at register granularity. Fields that share a register (the tile descriptor holds format, x dim and face count) list the same lines. A field in the same config word as a mentioned field is not reported as not mentioned.
- Programs (MOPs, replay buffers, ADDR_MOD slots, x-end) are named by uninterpreted functions of the operation's parameters (`eltwise_binary(op)`, `unpack_A(in0, op)`), so Z3 compares which program is loaded, not what it does.
- Runtime arguments the compute API fixes for an op (unpacker A's `transpose_of_faces`, `within_face_transpose`) are op parameters with the API's value in `supports`.
- The Z3 domain is wider than real kernels: any pair of L1 and unpacked formats, and any parameter value not listed in `supports`. A counterexample can therefore be a combination no kernel uses, while a proof holds for all, real ones included. Filling in `supports` narrows the domain.

## Silicon checks at scale (13 and 14 December 2026)

Run on a Blackhole p100a, as above.

- **Sequence pairs: the remaining pairs of the sequence search on the chip** (all of `fp32_dest` and `uint16`, and fast tilize's
  14 in `bf16`; the other 14 `bf16` pairs were run on 13 December, above), each against a control without the step
  the search blames: 72 pairs (14 + 36 + 22). 46 wrong output, 4 a change in DEST only (masked by the packer), 9 no
  difference, 13 cannot be judged because the control is already wrong: the 12 UInt16 fast tilize pairs (8 tests;
  fast tilize with UInt16 is wrong with no other call, 544 of 4096 elements right) and the UInt16 max-reduction pair
  (no maximum even in the control). The 12 fast tilize pairs are counted as not
  judgeable, not as wrong output.
- **Precision of the search on the chip, all rounds** (14 BF16 pairs on 13 December and these 72): 86 pairs, 13 not
  judgeable, 62 of 73 (85%) with the predicted effect (51 output, 8 DEST only, 3 L1 accumulation). The 11 without an
  effect: zero flag with unpack to DEST (3) and the 16-bit transpose with FP32 (1), both now excluded by the contract;
  DEST remap (3); a requirement that guards an assertion (2); `set_fp32_dest_acc<true>` inside fast tilize (2). The
  search on the corrected contract reports 70 pairs (bf16 28, fp32_dest 32, uint16 10), all among the 86: 62 of the
  69 judgeable (90%).
  - Finding 40 confirmed on the output for every reconfigure between the fast tilize init and execute, except
    `set_fp32_dest_acc<true>`, which leaves the output bit-identical.
  - Finding 38 confirmed in DEST (−0.0 and denormals survive with the flag at 1), not on the output (the packer).
  - FP32 without a difference: the zero flag for copy, tilize and pack untilize with unpack to DEST, the 16-bit
    transpose (not chosen by the compute API for FP32), `set_fp32_dest_acc<true>` in fast tilize (2), remap at the
    pack, and the packer reconfig after the reduce init.
  - L1 accumulation with UInt16 output is not an integer sum; with BF16 and FP32 it is exactly old + new.
- **What the sequence pairs changed in the contract:**
  - the zero flag is required by copy, tilize and pack untilize only when the tile does not go straight to DEST
    (`not (kernel.unpack_to_dest and is_32bit_input(...))`, `llk_math_eltwise_unary_datacopy.h:78`); the FP32 pairs
    with unpack to DEST made no difference;
  - `unpack_to_dest` is a kernel setting; `examples/scenarios/fp32_dest_default.yaml` is the FP32 kernel without it;
  - fast tilize does not support UInt16, and max reduction does not work for UInt16 even in the control: both are in
    `supports.unsupported` and left out of every check;
  - `transpose_init` takes the 32-bit path for Float32, Int32 and UInt32 (`transpose.h:49-57`, and the register reads), so the 16-bit
    transpose excludes those formats and `transpose_32b` all others; Z3 reports a pair of operations whose formats
    exclude each other as not applicable;
  - in `hw/`, L1 accumulation needs an output format the packer adds as datums (FP32, FP16, BF16, INT32, or INT8 on
    Blackhole; `Packers/Accumulation.md`): `pack_tiles` requires `pack.L1_acc: "0 if not l1_acc_sums(out.format.l1)"`.
- **Register values in all three kernels** (166, 178 and 166 fields, `bf16`, `fp32_dest`, `uint16`; each field
  first overwritten with a wrong value, then read after `compute_kernel_hw_startup` and after the entry point; 132, 141
  and 132 written by the startup, 33, 36 and 33 by the entry point): no mismatch. The apparent difference in the edge
  masks is not one: configure writes word 24 whole (`cpack_common.h:674-680`), so `PCK_EDGE_TILE_ROW_SET_SELECT_select` is 0 and
  only `TILE_ROW_SET_MAPPING_0` and `PCK_EDGE_OFFSET_SEC0` are read; `TILE_ROW_SET_MAPPING_1` and `PCK_EDGE_OFFSET_SEC1`
  do not matter. `pack.Edge_masks` in `hw/tensix_state.yaml` now lists the select.
- **Register values, all rounds:** 75 (BF16 tilize, 13 December), 111 (BF16, every init, uninit and reconfigure), and
  166, 178 and 166 (three kernels): 696 field reads. All match the contract as it stands; the mismatches along the
  way (3 in the first round, 1 per kernel in the last round) were in `Row_stride` and `Edge_masks`, whose descriptions were
  corrected. With the poison method, 102 fields (33 + 36 + 33) were shown written by the entry point itself.
- **Register values with `unpack_to_dest_mode` Default** (FP32 kernel): the host sets the unpackers' output format to Tf32, not
  Float32 (9 fields), and `transpose_init` then takes the 16-bit path (Haloize 1): the `fp32_dest` scenario describes
  the UnpackToDestFp32 kernel, and `fp32_dest_default.yaml` now has `unpacked: Tf32`.

## Run

The folder lives in tt-metal at `tt_metal/tt-llk/tools/llk_contract/`. From there:

    pip install pyyaml jsonschema z3-solver
    ./run_checks.sh                 # checks the tt-metal checkout it is in
    ./run_checks.sh ~/tt-metal      # or another checkout

or one check at a time, from this folder (`~/tt-metal` is the checkout):

    python3 tools/contract_tool.py validate       contract/llk_contract.yaml
    python3 tools/contract_tool.py validate       contract/llk_contract.yaml --accepted contract/accepted_findings.yaml
    python3 tools/contract_tool.py check-code     contract/llk_contract.yaml ~/tt-metal
    python3 tools/compute_api_map.py ~/tt-metal --all --json api_map.json
    python3 tools/contract_tool.py check-api      contract/llk_contract.yaml api_map.json
    python3 tools/contract_tool.py trace          contract/llk_contract.yaml ~/tt-metal --md docs/requirements_trace.md
    python3 tools/contract_tool.py trace          contract/llk_contract.yaml ~/tt-metal --op tilize,reconfig_srca --md docs/tilize_contract.md
    python3 tools/contract_tool.py check-sequence contract/llk_contract.yaml examples/sequences/tilize_ok.yaml
    python3 tools/contract_z3.py prove            contract/llk_contract.yaml
    python3 tools/contract_z3.py prove-sequence   contract/llk_contract.yaml examples/sequences/tilize_ok.yaml
    python3 tools/prove_hw.py                     contract/llk_contract.yaml
    python3 tools/op_cards.py                     contract/llk_contract.yaml docs/ops
    python3 tools/contract_alloy.py search        contract/llk_contract.yaml examples/scenarios/bf16.yaml
    python3 tools/contract_alloy.py cross         contract/llk_contract.yaml examples/scenarios/bf16.yaml
    python3 tools/dest_sync_model.py --md docs/dest_sync.md
    python3 tools/generation_diff.py ~/tt-metal ~/tt-isa-documentation --md docs/generation_wormhole.md
    LLK_ARCH=wormhole_b0 python3 tools/contract_tool.py check-code contract/llk_contract.yaml ~/tt-metal
    ALLOY_JAR=~/alloy/org.alloytools.alloy.dist.jar ./run_alloy.sh     # Alloy itself: Java 17+ and the Alloy 6 jar
    python3 hw/tools/check_hw.py --isa ~/tt-isa-documentation
