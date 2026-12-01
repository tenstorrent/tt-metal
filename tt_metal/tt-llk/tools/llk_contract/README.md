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

Code: tt-metal main 82049e5 (27 November 2026). Covered so far: configure; tilize in full (init, execute, uninit on all three threads, and the srcA reconfigure in `tilize_init_short_with_dt`); matmul. `docs/tilize_contract.md` is the tilize contract as a document to review entry point by entry point.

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

**Where each entry point is in the code** is kept apart from the contract, in `contract/llk_bindings.yaml`: the LLK function that implements it on each thread (`llk`), the compute API functions that call it (`compute_api`), and the template arguments those callers pass (`template`, e.g. tilize's execute calls datacopy with `BroadcastType::NONE`; the code checks then skip the `if constexpr` branches those arguments rule out). The contract says what an entry point requires and ensures; the bindings say where that is in the code, so renaming a function changes the bindings, not the contract.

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
├── hw/                       the hardware contract: names no software (hw/README.md)
│   ├── tensix_state.yaml           the Tensix state, per unit, with the ISA section for each field
│   ├── tensix_rules.yaml           formats, hardware functions, and what each instruction needs (actions)
│   └── tools/check_hw.py           checks hw/ on its own, ISA citations included
├── contract/                 the LLK contract
│   ├── llk_contract.yaml           LLK state and functions, invariants, kernel-start assumptions, entry points
│   ├── llk_contract.schema.yaml    the format of llk_contract.yaml (JSON Schema, written as YAML)
│   ├── llk_bindings.yaml           where each entry point is in the code: LLK functions, compute API callers,
│   │                               the hardware actions each execute issues
│   └── llk_bindings.schema.yaml    the format of llk_bindings.yaml
├── tools/                    the checks
│   ├── contract_tool.py            validate, check-code, check-api, trace, check-sequence
│   ├── contract_z3.py              proofs with Z3 for every format (prove, prove-sequence)
│   ├── prove_hw.py                 the LLK contract against the hardware contract, with Z3 (prove-hw)
│   ├── contract_values.py          evaluates values for concrete operands (used by check-sequence)
│   ├── llk_cfg_map.py              which registers each LLK function writes (used by check-code)
│   ├── compute_api_map.py          which LLK functions each compute API function reaches (for check-api)
│   └── llk_source.py               reading the LLK source as text, shared by the tools
├── examples/sequences/       example call sequences for check-sequence and prove-sequence
└── docs/                (written by run_checks.sh)
    ├── tilize_contract.md          the tilize contract, entry point by entry point, with code lines (for review)
    └── requirements_trace.md       every requirement, its reason and the code lines that meet it
```

`llk_contract.yaml` is the contract; `llk_bindings.yaml` ties it to the code. The rest checks them.

## Checks and results

| Command | Checks | Result |
| --- | --- | --- |
| `hw/tools/check_hw.py` | The hardware contract on its own: structure, field references, functions evaluate for every format, no software names, every ISA citation resolves (`--isa`). | 0 errors; 59 fields, 12 functions, 6 actions, 46 requirements; 90 of 90 citations resolve |
| `validate` | The file follows the schema. Every field and index exists. An entry point that changes one field of an invariant changes the others. Plus the properties below. | 0 errors, 4 findings |
| `check-code` | The LLK functions named for each entry point set every field it ensures. Anything they set that the entry point does not mention is reported. This is the check for CI. | 125 of 125 set; 0 writes not mentioned |
| `check-api` | Each compute API function listed reaches the LLK function named for each thread. | 32 of 32 |
| `trace` | Every requirement by ID with its reason. For each `ensures`, the file and line where the LLK sets it. With `--op`, one operation as a review document. It also lists, derived from the entry points, the state some entry point relies on (what a runtime checker such as the Sanitizer has to track) and the state none relies on. | 196 requirements; 125 of 125 ensures traced; 51 fields relied on, 30 not |
| `check-sequence` | A sequence of calls, for given operands, without a chip. Before each call, are its requirements met? Each failure is reported by ID, with the call that last set the field. | 2 correct example sequences; 3 with failures (10, 17, 13) |
| `contract_z3.py prove` | The contracts compose for every format, tile shape and parameter (below). | see below |
| `prove_hw.py` | Each execute against the hardware: after configure and its init, every requirement of every instruction it issues (`issues` in the bindings) holds, for every format; and each LLK function with a `hw` entry equals the hardware quantity. | 41 of 46 proved, 5 fail (findings 9 to 13); 2 of 2 functions equal |

`validate` reports four properties of the contracts:

- **establish**: every field an execute requires is ensured, with the same value, by its own init, by configure, by the execute itself, or at kernel start.
- **restore**: what an init changes away from configure's value, and whether its uninit puts it back.
- **interfere**: operation A leaves a field changed that B's execute takes from configure.
- **between**: B's execute takes a field from B's init, and entry point A changes it. A called between B's init and B's execute therefore needs B's init again.

None of these is a rule on order. They follow from the lists.

### Proofs for every format: `contract_z3.py`

`validate` compares values as text. `contract_z3.py` translates the contract to Z3 and decides each property for every Blackhole data format of every operand, `face_r_dim` 1, 2, 4, 8 or 16, `num_faces` 1, 2 or 4, and every parameter value. For each requirement, Z3 either proves it or gives a counterexample: values for which it fails.

Format predicates, sizes, conditions and arithmetic are translated as the LLK computes them. Every other function in a value (`canonical_z_stride`, `matmul(op)`, `datacopy`) is uninterpreted: Z3 knows only that the same function of equal arguments is equal. A proof therefore holds whatever those hardware functions compute.

| Property | Sequence | Result |
| --- | --- | --- |
| establish | configure, B.init, B.execute | tilize PROVED (39 requirements); matmul PROVED (31) |
| restore | configure, B.init, B.uninit | tilize PROVED; matmul leaves `Haloize_mode` set when `transpose=1` |
| after | configure, A.init, A.execute, A.uninit, B.init, B.execute | tilize then matmul PROVED; matmul then tilize PROVED |
| between | configure, B.init, A.entry, B.execute | the requirements that fail, with the values for which they fail |

`prove-sequence` proves a sequence file for all operands. Both correct example sequences are PROVED.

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

### The LLK against the hardware: `prove_hw.py`

The two parts meet in `llk_bindings.yaml`: each execute lists the hardware actions its code issues, with their
parameters and the condition under which it issues them (tilize's math issues MOVA2D only without FP32 DEST and for
formats other than UInt8; otherwise ELWADD, not covered yet). For each, `prove_hw.py` takes the state configure and
the init leave, assumes the operands are legal for every action the execute issues, and proves each requirement for
every format or gives a counterexample, with common formats (BF16, FP32, BFP8, BFP4, FP16) where one exists.

Matmul meets every hardware requirement of its three instructions. The LLK's stride functions
(`canonical_unpA_z_stride`, `canonical_unpA_y_stride`, computed from the format's low two bits) equal the ISA's
(the unpacker divides its output address by 4 for 32-bit formats and 2 for 16-bit ones) for every format.

## Findings against the hardware

From `prove_hw.py`. Each names the requirement, its ISA source in `hw/tensix_rules.yaml`, and the counterexample.

9. **Tilize flushes denormals and -0.0** (open question 3). MOVA2D with `Zero_Flag_disabled_src` at 0 turns a datum
   whose exponent bits are 0 into +0, and an INT16 datum with a zero low byte into 0 (`MOVA2D.md`, `SrcASrcB.md`).
   Tilize takes the flag from configure, whose default is 0 except for UInt16. So a BF16 or FP16 tilize is not
   bit-exact for denormals and negative zero. The LLK's own comment agrees that a data move wants the flag at 1
   (`cmath_common.h:40-44`), and the compute API's `copy_init` sets it; tilize's init does not.
10. **Packer reads 32-bit DEST that the moves wrote as 16-bit.** Configure sets `Read_32b_data` when DEST's format is
    Float32 or a 32-bit integer, even without `fp32_dest_acc`, while MOVA2D writes 32-bit datums only with
    `Fp32_enabled`. Fails for DEST Float32 without `fp32_dest_acc`. Real only if a kernel can configure that pair;
    the contract does not say it cannot.
11. **Int8 tilize without FP32 DEST is undefined.** Configure sets `INT8_math_enabled` for Int8 operands; MOVA2D with
    `INT8_math_enabled` and without `Fp32_enabled` updates the DEST valid bits at the wrong rows (`MOVA2D.md`,
    undefined). Fails for Int8 input (L1 Int8 or UInt8 unpacked as Int8) without `fp32_dest_acc`.
12. **Exponent thresholding is used, and the ISA calls its use unsupported** (`ExponentThresholding.md`). Configure
    enables it for BFP-A outputs with FP32 DEST, as a workaround for budabackend#1394 (`cpack_common.h:380-412`).
    Either the ISA documentation lacks a case, or the workaround rests on unsupported behaviour.
13. **TO CONFIRM: packer Y stride with FP8 e4m3 output from FP32 DEST.** The packer divides its DEST address by the
    datum size of `In_data_format` (`InputAddressGenerator.md`), which configure sets to Float16 for e4m3 output; the
    Y stride is set from the DEST format (64 for Float32 against 32). This matters only if the pack program steps
    DEST rows with Y.

Also from the hardware: tilize's row pitch (`Shift_amount`) is now a field (`unpack.Row_stride`). The LLK sets it in
tilize's init and clears it in its uninit, but the contract did not say so, and `check-code` could not notice,
because it shares a config word with `Tileize_mode`. The row pitch is 16-byte units in 12 bits, so tilize's block is
at most 65520 bytes wide (`ct_dim` up to 511 for FP32); nothing checks it.

## Limits

- `check-code` checks that the code writes a field, not the value it writes. Checking values would need each entry point's code translated to Z3 as well.
- The tools read code as text and follow every branch, except `if constexpr` branches ruled out by an entry point's `template` in the bindings. A field set on only some paths counts as set. Thread handoff (`math_wait_for_dest_available`, `dest_section_done`) is not covered.
- Sequences and Z3 take each unpacker to carry one buffer for the whole sequence, so a reconfigure to another buffer is checked on its own, not across calls.
- `trace` and the write check work at register granularity. Fields that share a register (the tile descriptor holds format, x dim and face count) list the same lines. A field in the same config word as a mentioned field is not reported as not mentioned.
- The Z3 domain is wider than real kernels: any pair of L1 and unpacked formats, and any parameter value not listed in `supports`. A counterexample can therefore be a combination no kernel uses, while a proof holds for all, real ones included. Filling in `supports` narrows the domain.

## Open questions

1. **Kernel start.** What holds before any configure (`kernel_start`)? For example, `CLR_DVALID_SrcA_Disable` is set by no configure.
2. **`Int8_math` in one-sided reconfigs.** Configure and the two-sided reconfig set `INT8_math_enabled` from SrcA or SrcB (`llk_math_common.h:45,275`). The one-sided reconfigs use only the operand they change (`llk_math_common.h:206,240`). After `reconfig_srca(Float16_b)` with an Int32 SrcB, the flag is 0, while configure would set it to 1. Is this intended?
3. **Tilize's zero flag.** Tilize's math path relies on the zero flag, which datacopy's init does not set. The compute API `copy_init` sets it (`tile_move_copy.h:69`). Which value does datacopy need? The hardware answers: 1 for a bit-exact copy (finding 9).
4. **Supported formats and tile shapes** per operation (`supports`, TO CONFIRM).
5. **Coverage.** The other operations are not in the table yet, and matmul's tile-size GPRs (`TILE_SIZE_A/B`, set by its init and read by its execute) are not yet fields.

## Run

The folder lives in tt-metal at `tt_metal/tt-llk/tools/llk_contract/`. From there:

    pip install pyyaml jsonschema z3-solver
    ./run_checks.sh                 # checks the tt-metal checkout it is in
    ./run_checks.sh ~/tt-metal      # or another checkout

or one check at a time, from this folder (`~/tt-metal` is the checkout):

    python3 tools/contract_tool.py validate       contract/llk_contract.yaml
    python3 tools/contract_tool.py check-code     contract/llk_contract.yaml ~/tt-metal
    python3 tools/compute_api_map.py ~/tt-metal --all --json api_map.json
    python3 tools/contract_tool.py check-api      contract/llk_contract.yaml api_map.json
    python3 tools/contract_tool.py trace          contract/llk_contract.yaml ~/tt-metal --md docs/requirements_trace.md
    python3 tools/contract_tool.py trace          contract/llk_contract.yaml ~/tt-metal --op tilize,reconfig_srca --md docs/tilize_contract.md
    python3 tools/contract_tool.py check-sequence contract/llk_contract.yaml examples/sequences/tilize_ok.yaml
    python3 tools/contract_z3.py prove            contract/llk_contract.yaml
    python3 tools/contract_z3.py prove-sequence   contract/llk_contract.yaml examples/sequences/tilize_ok.yaml
    python3 tools/prove_hw.py                     contract/llk_contract.yaml
    python3 hw/tools/check_hw.py --isa ~/tt-isa-documentation
