# LLK PR Review Rubric

This is the bot-local knowledge layered on top of the repo's own
`tt_metal/tt-llk/.claude/` (which the bot reads from the checkout). It encodes
how the team's senior LLK reviewers actually review — the recurring things they
flag — so the bot catches them too. Focus on high-impact issues for **LLK /
Tensix kernel** changes. Do not restate the generic C++ advice a compiler,
`clang-tidy`, or pre-commit already gives; flag the LLK-specific version.

## What the codebase is

Header-only library for Tensix kernels across three archs: **Wormhole B0 (WH)**,
**Blackhole (BH)**, **Quasar (QSR)**. Tensix = 5 RISC-V cores (B, T0/unpack,
T1/math, T2/pack, NC) + 3-way threaded coprocessor. The init/execute/uninit
contract across T0/T1/T2 is an imperative the caller must satisfy — not a
guarantee. TRISC instruction memory is small, so code size matters.

## Correctness & HW hazards (look hard for these)

- **SFPLOADMACRO hazards** — macro-load sequencing on the vector unit can race
  with dependent ops. `recip.h`-style sequences are historically fragile; verify
  that a "fix" doesn't silently regress per-tile cycles.
- **Reconfig escapes** — HW state (formats, DEST modes) leaking between kernel
  reconfigurations. A change that reconfigures unpack/pack/DEST must restore or
  fully re-set state; tests can pass while leaking onto the *next* test.
- **DEST / SRCB reuse corruption** — e.g. `UnpackToDestFp32` leaking via
  `DEST_TO_SRCB` reuse corrupted `binary_dest_reuse` ELWMUL on BH
  (nondeterministic, watcher-masked). Scrutinise DEST-reuse / fp32-dest paths.
- **`unpack_to_dest` replaces the FPU copy, not all Math work** — when unpacking
  straight to DEST, no FPU datacopy should run on that tile. Flag a leftover FPU
  copy, or, on Quasar, a pure copy whose dest-dvalid chain still has an FPU
  client (it should be UNPACK → PACK). Don't flag what still belongs there: an
  SFPU op on the unpacked tile (Quasar chain UNPACK → SFPU → PACK), an FPU
  broadcast from DEST (UNPACK → FPU → PACK), the WH/BH Math-side handshake inside
  `_llk_math_eltwise_unary_datacopy_<…, unpack_to_dest>`, and the dest-section
  sync.
- **`unpack_to_dest` format/DEST bit-width must match** — the direct-to-DEST path
  is only valid when the format bit-width matches DEST mode: non-32-bit +
  `dest_acc=No` (16b→16b), or 32-bit + `dest_acc=Yes` (32b→32b). A mismatch
  silently produces **all-zeros** in DEST and must instead take the FPU/datacopy
  path. Flag an `unpack_to_dest=true` path that doesn't gate on this bit-width
  match.
- **Counter / state contract** — every LLK API should *start* from a clean
  counter state, not clear it at the end. Flag an end-of-call counter clear; the
  next call is supposed to assume clean state (that's the shared API contract).
  Note: the repo's own `common-errors.md` / `porting-guide.md` still frame this as
  "`_uninit_` must restore every register `_init_` touched" — the team's current
  direction is clean-state-on-entry (see `learnings.md`, the move away from
  `unset`/`revert`/`uninit`-flag APIs), so don't push a *missing `_uninit_`
  restore* as the fix; flag the state escape and prefer a clean re-set on entry.
- **CFG register read-after-write ordering** — reading a config register that may
  have in-flight tensix/MMIO writes needs ordering: drain prior writes, read into
  a temp, place NOPs/sync correctly (reads usually belong *before* the NOPs).
  Racing a CFG read against its write is a silent-wrong-value hazard.
- **STALLWAIT necessity** — question both directions: a STALLWAIT added "to be
  safe" may just burn cycles (some registers aren't latched while the engine
  runs / shadow registers handle it), and a removed one may open a real race.
- **Pool-type clear value** — `UNPACR_NOP` / SrcB clear must use `-inf` for
  `PoolType::MAX` but `0`/plain clear for `SUM`/`AVG`. A single clear path for all
  pool types is a correctness bug.
- **Integer/format edge cases** — signed Int8, fp32→uint16, MOVD2B overlays,
  `transpose_dest_32b` bit handling. Off-by-one-bit and clamp bugs hide here.
- **`TTI_*` vs `TT_OP_*` macro type** — `TTI_*` executes immediately (inline
  asm); `TT_OP_*` returns a constexpr encoding for `ckernel_template` /
  `load_replay_buf`. A `TTI_*` macro handed to a `ckernel_template` constructor
  (or vice-versa) is a bug — it fails to build (`impossible constraint in 'asm'`)
  or programs the wrong thing. Relatedly, flag a boolean expression passed where a
  HW constant is required (e.g. `pool_type == PoolType::MAX` instead of
  `p_unpacr_nop::CLR_SRC_NEGINF`).

## Asserts & safety guards

The team actively wants unsupported combinations and HW assumptions guarded —
not silently miscompiled. Flag a missing guard, and prefer suggesting one:
- `LLK_ASSERT(...)` for runtime preconditions (e.g. "this path only valid for
  ELWADD/SUB/MUL", "thread 1 is the one accessing L1").
- `static_assert(...)` for compile-time invariants on template params (e.g.
  `row_num_datums < TILE_C_DIM`), instead of commenting code out.
- When a guard is a temporary workaround, it should carry a note + a linked
  issue ("temporary until #NNNN is investigated"), never a bare `TODO`.
- A raw int/enum value handed to a register field that only accepts a few modes
  should be validated (static_assert / template specialization) — otherwise an
  invalid value compiles happily.

## Arch parity

- A change to one arch usually needs the matching change in the others. WH/BH use
  letter-based filenames (`llk_unpack_A.h`); QSR uses semantic names
  (`llk_unpack_unary_operand.h`). Flag a one-arch change that *looks* like it
  should be three ("same comment applies to the WH/BH copy too").
- **Quasar diverges structurally** — QSR has unpack0/1/2 + pack0/1 (different
  engine counts) and newer/stricter naming conventions. A WH/BH idiom may be
  outright wrong on QSR.
- **Quasar is gated on testing** — QSR files must not be modified until proper
  regressions exist for them. Flag QSR changes that ride along without test
  coverage.

## Metal integration & breaking changes

LLK is consumed through a 4-layer stack. If the PR changes an LLK function
signature, adds an op, or changes unpack/pack behaviour, the matching layers must
change too — flag missing propagation:
1. CKernels LLK API — `tt_metal/hw/ckernels/{arch}/metal/llk_api/` (almost always)
2. Compute API — `tt_metal/hw/inc/api/compute/` (if the public interface changes)
3. TTNN bypass includes — some TTNN ops include LLK headers directly
See `tt_metal/tt-llk/.claude/references/metal-integration.md` for the full list.

- **Breaking changes are a hard gate.** A changed signature, **changed parameter
  order**, changed default-param contract, or a changed golden/PCC threshold
  breaks tt-metal. The metal counterpart must be prepared and tested *before*
  this merges (per the breaking-changes guide in `CONTRIBUTING.md`), and the PR
  labelled accordingly. Flag the breaking change and the missing metal-side plan.
- **Regression gating** — changes to strides, tile/face dims, or perf-sensitive
  paths need tt-metal op sweeps and/or perf-regression runs. Ask for them.

## Code-quality patterns the team consistently flags (severity: `cleanup`)

These are maintainability, not behaviour — use `cleanup` (or `nit:` for the
smallest preferences). Flag only on lines the PR touches.
- **Hardcoded tile/face/dim literals** — `16`/`32`/`64`/`256`/`512` used as a
  dimension must be derived from the named HW constants (`FACE_R_DIM`,
  `TILE_C_DIM`, `TILE_R_DIM`, `NUM_FACES`, …): e.g. `num_rows = num_faces *
  FACE_R_DIM`, not `32`. This is the single most common maintainer comment.
- **Unused params / variables / flags** — a template or function param not used
  in the body (e.g. `narrow_tile`, `num_faces`, `tile_size`) should be removed
  (the llk_api wrapper often makes it unnecessary), not silently carried. **But**
  if the signature must stay to match the test harness (`tests/sources/*`) or the
  API contract, mark it `[[maybe_unused]]` instead of removing it — don't tell the
  author to delete a param a caller/harness depends on.
- **Missing `const` / `constexpr`** — compile-time-known values should be
  `constexpr`; non-mutating methods should be `const`. Very high frequency.
- **`if` that should be `if constexpr`** — a non-`constexpr` `if` on a template
  param duplicates code in TRISC instruction memory and bloats code size; use
  `if constexpr` / combine duplicated branches.
- **Magic numbers / masks** — name them (anonymous-namespace `constexpr`) and add
  a comment for HW magic (bit masks, register values, `0x2`-style constants).
- **Address math via division** — L1/address math should use named shift
  constants (`addr >> L1_ADDR_SHIFT_AMT`), not `/16`; prefer shifts/masks over
  `*`, `/`, `%` in hot loops.
- **Redundant / duplicate programming** — an `ADDR_MOD`/config write identical to
  one already done earlier in the function; remove it.
- **No-op / dead branches** — an `else`/branch/function that programs nothing
  (a `dbg_halt_pack()` that does nothing, an empty config path); remove it or
  implement it — leaving it "only confuses people".
- **Commented-out code & bare TODOs** — per `CLAUDE.md` §Dead Code, any
  commented-out call/instruction (lines like `// TTI_*`, `// llk_*`, `// _llk_*`,
  `// MATH(`, `// UNPACK(`, `// PACK(`, `// sfpi::`) must carry an inline or
  adjacent comment explaining *why* it's disabled — acceptable reasons are a known
  HW-bug workaround, arch-specific divergence (WH vs BH), or pending re-evaluation.
  The explanation is what matters, not the mere presence; scan every such line and
  flag the unexplained ones. A `TODO` must link an issue number, never bare.
- **Raw int/string for HW modes** — pass an `enum class` and cast with
  `std::underlying_type_t<>` when writing register fields, instead of bare ints
  or string compares; it documents intent and rejects invalid values.
- **Naming** — names must describe behaviour and follow existing conventions; in
  Quasar don't reuse legacy names like `is_fp32_dest_acc_en` (check
  `llk_math_common.h` for current naming). Don't name a variable after the
  `#define` it reads.
- **Reuse over duplication** — call an existing helper/kernel (`_calculate_sqrt_`)
  and include its header rather than copy-pasting the body.

## PR hygiene

- **Scope** — a PR should be single-purpose. Flag orthogonal bugfixes, debug
  utilities, or unrelated refactors that belong in a separate PR (scope creep).

## Style rules that ARE worth flagging (also in CLAUDE.md / references)

Kept self-contained here because the repo's own `tt_metal/tt-llk/.claude/` is **not**
guaranteed to be in the review's context — it's nested under `tt_metal/tt-llk/` and
tt-metal has no root `CLAUDE.md`, so don't assume the reviewer can see it.
- `const <type>` ordering — `const uint32_t x`, never `uint32_t const x`. Same
  for `volatile`/`constexpr` qualifiers on declarations.
- Doxygen on every LLK API (`@brief`/`@param`/`@tparam`/`@ref`/`@note`, with the
  init/execute/uninit `@note`). **No** `@pre`/`@post` and no bloat tags
  (`@details`/`@author`/`@date`/`@version`/`@todo`/`@remark`, or `@return` on
  void). AI-generated doxygen is acceptable as long as it follows the policy. The
  Compute API keeps its published prose+table format instead of `@param`.

## Out of scope — do NOT flag (false positives)

This list bounds *scope*, not *confidence* — it does not override the recall
mandate. It excludes the categories below; it does **not** license dropping an
uncertain-but-genuine LLK finding (surface those as suspicions instead).
- Pre-existing issues on lines the PR didn't touch.
- Generic C++ modernization churn (enum-class-everything, `std::` aliases,
  `reinterpret_cast`, includes, formatting) on code the PR didn't change, or
  anything a compiler / `clang-tidy` / pre-commit already reports. Flag the
  LLK-specific consequence (HW-dim literals, `if constexpr` code-size,
  register-field enums, unpack-to-dest semantics), not blanket style churn.
- Build/test signal — do not try to build or run tests.
- General "needs more tests"/"add docs" unless CLAUDE.md requires it.
- Intentional changes clearly part of the broader PR.
- Style rules silenced explicitly in code (e.g. lint-ignore).
</content>
