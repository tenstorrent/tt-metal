# Tensix hardware contract (Blackhole)

What a Tensix instruction needs in the core's configuration to do its job, for any program that drives a Blackhole
Tensix core: an LLK, a regenerated device layer, hand-written kernels. It names no software layer, no function and
no call order, and prescribes no implementation. A program that makes every requirement hold when the instruction
executes is correct, however it gets there.

The LLK contract one folder up builds on this one (`../contract/llk_contract.yaml`, `hardware: ../hw`), never the
other way round. A layer that builds on it says so on its own side.

## Files

| File | What it is |
| --- | --- |
| `tensix_state.yaml` | The state Tensix instructions read, per unit (unpack, math, pack), named by what it does: `cfg_defines.h` registers, or `kind: program` for MOPs, the replay buffer, counter limits and ADDR_MOD slots. Each field says which instruction reads it and cites the ISA section that defines its effect. |
| `tensix_rules.yaml` | Formats, functions and actions. A **function** is a hardware quantity defined from the ISA (`src_face_bytes(f)`, `unpack_to_src_ok(i, o)`). An **action** is one instruction used for one job (`unpack_rows_tileize`, `matmul_faces`, `pack_tiles`): the operand formats it is `legal` for, and what it `requires` in the state, each with its ISA citation. `provisional` holds behaviour software relies on that the ISA does not establish, as SHOULD, with what would settle it. |
| `tools/check_hw.py` | Checks these two files on their own (PyYAML only): structure, field references, every function evaluates for every format, every name in an expression is known, no software-layer names, and with `--isa` every ISA citation resolves to an existing page and section. |

Citations follow the form `page.md § "Heading"`, the page under `BlackholeA0/` unless it starts with `WormholeB0/`,
at tt-isa-documentation 894a5d6.

## Using it without the LLK

The file is written so that an agent or a person who generates Tensix instruction streams directly can use it as
the specification of the hardware, and nothing else:

- To write an operation: pick the actions it needs, and make each requirement hold before the instruction executes.
  How (which instruction writes it, when, whether a MOP or a replay does it) is the program's choice.
- To check an implementation: describe its phases in the format of `../contract/llk_contract.yaml` (what each phase
  leaves in this state) and say which actions each phase issues; `../tools/prove_hw.py` proves the requirements for
  every format, or gives a counterexample. Nothing in that check is specific to the LLK.

## Coverage

Six actions: whole tiles into SrcA and SrcB, row-major rows in tileize mode, MOVA2D as an exact copy, MVMUL, and
PACR of whole Dst rows. That is what tilize and matmul issue. Not yet: unpacking to Dst, ELWADD and the other FPU
instructions, the SFPU, ordering (STALLWAIT, semaphores, the Dst hand-off), and Wormhole and Quasar.

Ordering and timing rules are deliberately not here: they are rules on instruction sequences, not on state, and they
fit the form of gen/1's `hw/blackhole/contract.md` (D11 to D41) better.

## Taking it to another repository

The folder is self-contained. To bring it into tt-regen-spec (`hw/blackhole/`) or a regen model repository, copy
`tensix_state.yaml`, `tensix_rules.yaml` and `tools/check_hw.py`. tt-regen-spec's `hw/README.md` rules fit it as
written: hardware facts only, dependencies run into it, and every rule cites its source, with unestablished
behaviour as SHOULD (`provisional`).
