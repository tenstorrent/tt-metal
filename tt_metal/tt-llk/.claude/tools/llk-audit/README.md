<!-- SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# llk-audit — deterministic recall engine for the LLK race audits

An AST-based tool that **exhaustively enumerates the KNOWN hazard patterns** for
several LLK race-audit classes and emits a candidate list the `/*-audit` skills
consume. It is an **augmentor, never a gate**: it finds every instance of the
patterns it can encode, but a tool cannot recognize *unknown* patterns, so its
output is advisory input to the LLM/human — which still owns the verdict and the
hunt for novel hazards.

```
┌─ extractor/  (C++ / Clang libTooling) ─ parse once, emit a semantics-free FACT BASE
│     llk_extract.cpp     functions · pointer-writes (+provenance) · pointer-reads · calls · macro expansions · opcode values
│
├─ llkaudit/   (Python) ─ classify the fact base into recall candidates
│     registry.py         ← THE table that maps LLK names/signatures to meaning (edit this)
│     hal.py              ← the same for the Blackhole HAL: what each hal:: call issues
│     factbase.py         load / merge / dedup / query
│     checks/*.py         one checker per hazard class (augmentors)
│     cli.py              run checks, emit one advisory JSON envelope
│
└─ run.sh      orchestrate: extract every header for an arch → run checks
```

## Why this split

The fragile, fidelity-critical work — parsing template/macro-heavy 3-arch
headers, tracing pointer provenance, recovering macro names+args the AST discards
(`TTI_STALLWAIT`, `p_stall::TRISC_CFG`, …) — needs libTooling and only has to be
gotten right **once**. The frequently-edited work — *which* names count as *what*
— is data in `registry.py`. **When an LLK signature changes, you edit one table
in `registry.py`; you rarely touch a checker and never the C++.**

**Blackhole HAL.** The Blackhole LLKs call `hal::…` instead of the `TTI_*` macros, `cfg[]`
stores and `t6_*` wrappers. `hal.py` adds, for each HAL call in LLK code, the raw facts it
stands for (`hal::sync::wait::stall<Math, MathIdle | SrcAValid>()` → a
`TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD)` fact), so the
checks below need no HAL knowledge. The operands come from the extractor, which has clang
evaluate them; one that depends on a template parameter or run-time value is not guessed.
A call that `hal.py` does not know, or whose deciding operand did not resolve, is a
`hal-coverage` finding: no other check saw it fully.

## Checks (this build)

| Check | What it recalls | Hints |
|---|---|---|
| `mmio-race` | RISC MMIO cfg/GPR write vs. consuming Tensix instruction/MOP; is an applicable ordering primitive local? | `LOCALLY_ORDERED` / `NO_LOCAL_ORDERING` / `AUTOTTSYNC_ORDERED` (Quasar) |
| `tensix-risc-order` | a same-thread Tensix config/GPR write to the register a RISC MMIO store writes, not ordered before the store (no `tensix_sync()` between the write and the store, and no release after the write and before the poll the store waits behind; a `wait_for_next_context(2)` poll counts only for a per-context word); literal word and GPR offsets (`FIELD_ADDR32 + 2`, `p_gpr::X + 1`) are resolved; writers held behind a stall are marked; the call sites of the store's and writers' functions are evidence, so `--changed` keeps a finding when only a caller changes; a store whose index names no register (`cfg[upk0_reg]`) is reported unresolved | `TENSIX_WRITE_SAME_FN` / `TENSIX_WRITE_AFTER_RELEASE` / `TENSIX_WRITE_NO_RELEASE` / `UNRESOLVED_TARGET` |
| `cfg-word-overlap` | fields sharing one 32-bit CONFIG word (per register file) written by ≥2 threads; intra-thread full-word clobber | `CROSS_THREAD_SHARED_WORD` / `INTRA_THREAD_CLOBBER` / `UNRESOLVED` |
| `semaphore-handshake` | mutex acquire/release imbalance; semaphore wait with no matching concrete init (emitted as a candidate, `safety: LOW_CONFIDENCE` when a generic init may cover it) | `MUTEX_IMBALANCE` / `WAIT_WITHOUT_INIT` |
| `reconfig-stall` | reconfig/uninit config write missing a unit-draining stall (walks every write; models unit re-arm) | `NO_UNIT_DRAIN` / `THCON_ONLY` / `DRAIN_REARMED` / `PARTIAL_MATH_DRAIN` |
| `srcreg-bank` | SrcA/SrcB data-valid handshake control points; raw `SETDVALID` on Blackhole (ISA-unsupported); both halves of the Dest→Src gate (`MOVD2A`/`MOVD2B` wait mask, and which bank the dummy publication waits on) | `RAW_SETDVALID_BH` / `DVALID_SET` / `DVALID_CLEAR` / `DEST2SRC_NO_MATH_DRAIN` / `DEST2SRC_WRONG_SRC_GATE` / `DEST2SRC_DRAIN_REARMED` / `DEST2SRC_NO_MATH_DRAIN_UNCONFIRMED` / `DEST2SRC_WAIT_UNSEEN` / `DEST2SRC_WAIT_UNRELATED` / `DUMMY_PUBLISH_SERIALIZING` / `DUMMY_PUBLISH_SETDVALID_UNSEQUENCED` / `DUMMY_PUBLISH_BOTH_BANKS_WAITLIKE` / `DUMMY_PUBLISH_PACKED_WAIT_WRONG_ARCH` |
| `mailbox-sync` | in-tree RISC↔RISC mailbox FIFO endpoints + writer↔reader pairing by directed channel | `PAIRED_CHANNEL` / `UNPAIRED_ENDPOINT` / `UNRESOLVED_ENDPOINT` |
| `mop-replay` | an instruction word whose execution point is its MOP/replay SLOT, not its line (slotted words + Src flips, records that capture without issuing, unresolved buffer indices); models neither expander | `MOP_SLOTTED_SRC_FLIP` / `MOP_SLOTTED_WORD` / `MOP_WORD_SLOT_UNATTRIBUTED` / `REPLAY_RECORD_NOEXEC` / `REPLAY_RECORD_EXEC_UNRESOLVED` / `REPLAY_INDEX_UNRESOLVED` |
| `hal-coverage` | (Blackhole) not a hazard: the HAL calls the other checks could not see or fully resolve, to be read by hand | `HAL_CALL_UNMODELED` / `HAL_OPERAND_UNRESOLVED` / `HAL_CALL_UNPARSED` / `MMIO_MEMBER_UNCLASSIFIED` |
| `cb-sync` † | circular-buffer reserve/push & wait/pop credit balance per CB (within a function) | `CB_RESERVE_PUSH_IMBALANCE` / `CB_WAIT_POP_IMBALANCE` |
| `noc-sync` † | NoC credit signal (`noc_semaphore_inc/set_remote/mcast`) with no preceding write flush/barrier | `NOC_SIGNAL_NO_FLUSH` |
| `noc-atomic-exit` † | non-posted NoC atomic (`noc_semaphore_inc` / remote `up`) left in flight at kernel exit (no following `noc_async_atomic_barrier` / `noc_async_full_barrier`) | `NO_ATOMIC_BARRIER_AT_EXIT` |
| `noc-read-barrier` † | inbound `noc_async_read` consumed (`cb_push_back` / `tt_memmove`) before its `noc_async_read_barrier` | `READ_CONSUMED_BEFORE_BARRIER` |
| `noc-l1-invalidate` † | (Blackhole) hand-rolled volatile-L1 poll of a remote flag with no `invalidate_l1_cache` | `MISSING_L1_INVALIDATE` |

† `cb-sync` / `noc-sync` / `noc-atomic-exit` / `noc-read-barrier` / `noc-l1-invalidate`
are committed and deterministic, but their surface is JIT-compiled kernels OUTSIDE
tt-llk — they only emit findings when fed a **kernel fact base** (the on-request JIT
capture; see *kernel tier* below). Over the tt-llk fact base they are trivially empty
(there are no cb/noc kernel sites there). The
kernel tier ALSO runs `mailbox-sync` (so it runs **6** checkers in total); `mailbox-sync`
is omitted from this footnote only because — unlike these five — it is NOT empty over
tt-llk (it has in-tree sites too), so it isn't a "surface-outside-tt-llk" checker.

Every finding is a **recall bucket, not a verdict**, and every check declares its
`blind_spots` in the output. `srcreg-bank` and `mailbox-sync` are deliberately
**narrow recallers**: `srcreg-bank` enumerates the dvalid control points and flags
the two mechanical ISA patterns (raw `SETDVALID` on BH; a `MOVD2A`/`MOVD2B` gated
without the FPU-pipeline drain) but does NOT model the bank-flip lockstep verdict; `mailbox-sync` covers only the tiny IN-TREE
mailbox surface (all mailbox use outside tt-llk — the compute API plus the
hand-written `mailbox_write` in ttnn/models kernels, one-to-one channels and
fan-outs alike — is out-of-tree, audited by the skill's ttnn-widened grep) and
pairs statically — balance/symmetry/overflow/ordering stay with the skill.

**cfg-word `safety` annotation.** A `CROSS_THREAD_SHARED_WORD` finding is *always*
emitted (multi-thread access to a word is worth seeing even when race-safe — it
can be an ownership smell), with a `safety` sub-annotation, never a filter:
`SAFE_BY_MASKING` (all cross-thread writers are byte-atomic masked RMW on disjoint
bits — provably not a data race), `POTENTIAL_CLOBBER` (a full-word write, a
non-atomic software `cfg_rmw`, or overlapping bits — the LLM must check
value-invariance/ordering), `UNKNOWN` (a field mask wasn't in cfg_defines), or
`UNRESOLVED_COWRITER` (fewer than 2 KNOWN threads — a lone known thread OR all-unknown writers — plus an unattributable co-writer — a
low-confidence widen, surfaced rather than dropped). The per-thread bit masks are
in the detail so you can judge ownership.

**Diff-scoped mode.** `./run.sh <arch> --changed [BASE]` (BASE defaults to `main`)
reports only findings that TOUCH a changed LLK header — the anchor file *or* any
evidence line (so a shared word whose partner writer is in a changed file still
surfaces). The whole tree is still parsed for cross-file context; only output is
scoped. Use it for a PR-scoped audit. Files are matched by path; evidence lines name a file
whose basename is not unique by its shortest unique path tail (`hal/pack.h`,
`cfg/pack.h`). A changed HAL header (`llk_lib/hal/`) is reported in `degraded`: its effect
shows at its callers, which the scope leaves out.

### Coverage: 8 of 9 classes have a committed checker (14 checkers — the NoC class has 4, `mmio-race` has 2, plus cross-cutting `mop-replay` and `hal-coverage`)
Only `instruction-latency` has no committed checker (its surface is the SFPU files
that don't parse under clang, and its verdict needs an out-of-tree version-pinned
`sfpi-gcc` table → stays fully LLM-driven). The split of the other 8 by *where
their surface lives*:
- **In tt-llk (findings on a plain run):** `mmio-race`, `tensix-risc-order`, `cfg-word-overlap`,
  `semaphore-handshake`, `reconfig-stall`, `srcreg-bank`, `mailbox-sync`, `mop-replay`,
  `hal-coverage`.
  `mop-replay` is not a tenth hazard class — it is a **cross-cutting** recall
  surface (a word's execution point is its MOP/replay slot, not its line) whose
  findings feed `srcreg-bank`, `semaphore-handshake`, `mailbox-sync` and
  `instruction-latency`.
  `srcreg-bank`/`mailbox-sync` are narrow recallers (control-point/endpoint
  inventory + the mechanical ISA flags); their kernel-layer surface stays with
  the skills' ttnn-widened grep.
- **In JIT-compiled kernels outside tt-llk (`cb-sync` / `noc-sync` / `noc-atomic-exit`
  / `noc-read-barrier` / `noc-l1-invalidate`):** the checkers are committed and
  deterministic, but need a **kernel fact base** to yield findings. (The last three
  are additional NoC-class checkers — read-before-barrier, atomic-left-at-exit, and
  Blackhole L1-poll-coherency — adjudicated by the `noc-sync-audit` skill.) Producing that (the JIT capture) is the only fragile, off-main,
  **on-request** step — the checkers themselves are permanent and cost nothing to
  keep. `run.sh --full-jit` *runs* the capture if built; it never builds it, and
  degrades honestly when absent (each class's skill still LLM-audits the kernel
  surface meanwhile). See the *Full-audit kernel tier* runbook in `race-audit-all`.

## Build & run

```bash
./run.sh wormhole                  # or blackhole | quasar   [--checks a,b] [--changed [BASE]] [--full-jit] [out_dir]
                                   #   --changed scopes output to files changed vs BASE (default main)
                                   #   --full-jit ALSO runs the opt-in kernel tier (cb/noc/read/atomic/l1/mailbox) IF built
                                   #     (it never builds it — that is on-request, off-main); degrades
                                   #     honestly + names the uncovered classes when the module is absent
                                   #   auto-builds the C++ extractor on first run
                                   #   (or if stale); needs Clang/LLVM >= 18 dev libs
                                   #   and the sfpi toolchain in tests/sfpi (tests/install_sfpi.sh),
                                   #   or LLK_SFPI=<dir> for one installed elsewhere.
./run.sh --kernel-tier-status      # probe the kernel-tier capability ("available"/"unavailable")
extractor/build.sh                 # optional: build the extractor manually
python3 tests/test_checks.py       # hermetic unit tests (no clang/repo needed)
python -m pytest tests/            # same suite via pytest (pytest.ini pins the rootdir)
```

The `/*-audit` skills invoke `run.sh` in their "Recall preflight", so simply
invoking the skill triggers the one-time extractor build. If no suitable Clang
is present, the build fails gracefully and the skill proceeds with its manual
method (its preflight says: absence of the tool != "no findings").

`run.sh` writes `out/facts.<arch>.jsonl` (fact base) and `out/audit.<arch>.json`
(advisory findings). Feed `audit.<arch>.json` to the matching `/*-audit` skill as
its pre-enumerated worklist.

## Updating when signatures change

A new, renamed or changed `hal::` function → `hal.py` (`HANDLERS`, `_PAIRS` or
`NO_EFFECT`; read the definition first). A new one shows up as `HAL_CALL_UNMODELED`; a
changed body does not (`KNOWN_GAPS.md` L17).

For everything else open `registry.py` — it is organized by concept with an `EDIT HERE` banner:
- new cfg-pointer accessor → add to `CFG_POINTER_PRODUCERS`
- new MMIO write call → `MMIO_WRITE_CALLS`
- renamed/added instruction macro → the relevant `*_SUBSTR` list
- new drain/sync function → `DRAIN_CALLS`
- new reconfig function name → `RECONFIG_FN_SUBSTR`; new latched register → `LATCHED_FIELDS`
- new semaphore/mutex wrapper → `SEMAPHORE_CALLS`
- new dvalid op / renamed SETDVALID/CLEARDVALID → `SRCREG_DVALID_OPS`
- new mailbox primitive → `MAILBOX_FIFO_CALLS`
- new/renamed CB credit call → `CB_CALLS` (free function) / `CB_METHOD_CALLS` (object/method form, e.g. `cb.reserve_back()`; gated on the `_CB_RECV_TYPES` receiver type)
- new NoC semaphore/flush call → `NOC_SIGNAL_CALLS` / `NOC_WAIT_CALLS` / `NOC_FLUSH_CALLS` (free function) / `NOC_METHOD_FLUSH` (Noc-method flush)
- new NoC posted-flush → `NOC_POSTED_FLUSH_CALLS` / `NOC_METHOD_POSTED_FLUSH` (drains only the posted counter — never clears a non-posted write/atomic credit)
- new non-posted atomic credit or its drain (noc-atomic-exit) → `NOC_ATOMIC_SIGNALS` (+ method `NOC_METHOD_SIGNAL_MCAST` / `NOC_METHOD_SIGNAL_WRITE`) / `NOC_ATOMIC_BARRIERS` / `NOC_METHOD_ATOMIC_BARRIER`; the write-ack barrier is `NOC_WRITE_BARRIERS`
- new NoC read barrier or read-consume form (noc-read-barrier) → `NOC_METHOD_READ_BARRIER` / `READ_FORWARD_CALLS`
- new all-draining full barrier → `NOC_FULL_BARRIERS` / `NOC_METHOD_FULL_BARRIER` (drains read+write+atomic — satisfies the flush/barrier, atomic-barrier, AND read-barrier predicates)
- noc-l1-invalidate has no per-signature table — it keys on the `pointer_read` fact (a volatile L1 poll in a loop) scoped to NoC context (`noc_op_of`) / `get_semaphore` provenance; widen the `pointer_read` capture, not a name list
- new MOP slot setter / replay entry point → `MOP_SLOT_SETTERS` / `REPLAY_RECORD_CALLS` / `REPLAY_EXPAND_CALLS`. **A word's FAMILY is a contract with the extractor:** `TT_OP_*` expansions are filed under `OPCODE_VALUE_FAMILY` (`opcode_value`), never `macro`, so no instruction-consuming check can read an opcode value as an instruction issued at that line — and `mop-replay` reads only that family. Change one side and the hint goes silently dead (it still passes every hermetic test and returns 0 on a real fact base); a test asserts the two agree.

Then `python3 tests/test_checks.py` to confirm nothing regressed.

## Coverage boundaries (explicit — no silent caps)

1. **Augmentor only.** No gate, no "safe" claim: it never fails on FINDINGS — a
   successful run exits 0 whether or not it found any. Green = "no new
   *known-pattern* instance," never "no bug." (A DEGRADED/failed run — empty fact
   base, toolchain/build failure, bad args, kernel-tier failure — deliberately
   exits NON-zero so the calling `/*-audit` skill falls back to its manual method;
   that is a run-health signal, not a gate on findings.)
2. **Interprocedural linkage is the LLM's job.** `mmio-race` consumer/guard
   association is intra-function; a caller-supplied guard shows as
   `NO_LOCAL_ORDERING`.
3. **SFPU stubbed.** `sfpi.h`/`sfpi_classes.h` are stubbed so headers that merely
   include them parse; files that structurally use `sfpi::` types fail to parse
   and are counted in `parse_errors` / logged to `out/parse.log`. So `parse_errors
   > 0` is normal (the expected SFPU files) and marks PARTIAL coverage, not a clean
   full-coverage run — writes in unparsed files are absent. Before trusting a low
   finding count, check `out/parse.log` for a NON-SFPU header that failed
   unexpectedly: that is a silent coverage hole for that class, not "no bug".
   Headers are parsed as C++20 with sfpi-gcc's `(u)int32_t`: the real build is C++17 plus
   the C++20 class-type template parameters the HAL needs, which clang has only in C++20.
   Files that fail today: WH 11 of 73, BH 73 of 185, QSR 17 of 76. Many are not SFPU files:
   an LLK header fails with the SFPU header it includes, and its own facts are still kept.
4. **cfg-word-overlap** partitions `Config` vs `ThreadConfig` by the write
   instruction (`SETC16` → `ThreadConfig`, every other write → `Config`; THCON is
   a sub-range of `Config`, not its own file);
   fields that don't resolve to an ADDR32 are reported `UNRESOLVED`. Whether a
   shared word actually races (bit-disjoint masking, mutex/semaphore ordering,
   value-invariance) is deferred.
5. **Blackhole HAL** calls are lowered to the raw facts the checks read (above). What is
   not covered: the `hal-coverage` findings (an operand that is a template parameter or a
   run-time value, mostly inside `hal_lib` helpers and instruction-word tables), and the
   gaps L16-L18 in `KNOWN_GAPS.md`.
6. **Quasar** is validated. Its config-write idiom is `cfg_rmw(FIELD_RMW, …)`
   (the `_RMW` composite is captured at the preprocessor level so the field
   resolves). Its per-RISC **TTSync/AutoTTSync** HW-orders the RISC-write ->
   consuming-instruction direction (Confluence "Every Conceivable TTSync Detail",
   1340276980), so mmio-race reports those as `AUTOTTSYNC_ORDERED` rather than
   race candidates — it does NOT cover an MMIO *read* awaiting a multi-cycle
   result (`wait_*_idle`).

## Validated against ground truth

Counts below are from a run on the LLK sources of commit `df72b2599d0` (2026-12-30); they
move with the tree, and nothing checks them automatically (`KNOWN_GAPS.md` L3).

- **Blackhole HAL**: the port was checked against the tree before it (`40ff5a35bc2~1`),
  audited by the tool as it was then. Findings before the port → now, without the lowering
  in parentheses: `mmio-race` 123 → 166 (77), `tensix-risc-order` 43 → 66 (10),
  `cfg-word-overlap` 72 → 82 (57), `semaphore-handshake` 9 → 13 (4), `reconfig-stall`
  10 → 12 (4), `srcreg-bank` 28 → 27 (5), `mailbox-sync` 30 → 32 (6), `mop-replay`
  303 → 261 (22), plus `hal-coverage` 62. The 7 cross-thread words and their `safety` are
  the same. The rest differs because `hal_lib` holds second copies of functions still in
  `common/inc`, an address selected at run time (`cfg[upk0_reg]`) is now one finding per
  register, and code moved between functions. Where clang could evaluate an encoder call
  to an instruction word, `hal.py`'s reading matched it in every operand a check reads.
- `mmio-race` (`NO_LOCAL_ORDERING`/`LOCALLY_ORDERED`): WH 90 = 67/23, BH 166 = 117/49,
  incl. WH `_llk_unpack_A_`→`LOCALLY_ORDERED` and the
  `THCON_SEC*_REG3_Base_address` writes in the unguarded WH configure fns
  (`_llk_unpack_configure_addresses_` / `_llk_unpack_configure_single_address_`)→`NO_LOCAL_ORDERING`
  (a STALLWAIT-guarded write to the same field in `unpack_tilize_to_dest_impl` is
  correctly `LOCALLY_ORDERED` — so the field name alone is not the discriminator).
- `cfg-word-overlap` finds the known shared MAIN words (ALU-format words 0/1/2 incl.
  STACC_RELU on WH; 1/2 on BH) and suppresses the THCON/main same-index false alias.
  It surfaces (as `UNRESOLVED`, never a silent drop) two coverage-gap classes: a
  RUNTIME/loop index offset `cfg[FIELD_ADDR32 + i]` (base word recorded, span beyond
  it flagged unknown) and a producer whose name looks like a cfg accessor but is not
  recognized (signature-drift guard). CROSS_THREAD / INTRA_THREAD detection is
  unchanged by these — they only widen the LLM-must-verify (`UNRESOLVED`) list.
- `reconfig-stall` flags `set_packer_strides` etc. and correctly allowlists the
  latched `program_packer_destination` (`L1_Dest_addr`); exercises `THCON_ONLY` on BH.
- `semaphore-handshake` correctly reports no mutex imbalance — after excluding wrapper
  defs + RAII. It emits the in-tree waits (e.g. `FPU_SFPU`, `UNPACK_TO_DEST`) as
  `WAIT_WITHOUT_INIT` candidates tagged `LOW_CONFIDENCE` (the generic
  `t6_sem(index)` init may cover them) rather than globally suppressing them —
  recall-biased, per the augmentor contract.
- `srcreg-bank` (BH) flags the raw `TTI_SETDVALID` sites (today only the two in
  `ckernel_debug.h`; it once caught three real ones in
  `llk_math_eltwise_unary_datacopy.h`, since fixed) and recalls the `CLEARDVALID`
  control points; on WH a `SETDVALID` is a plain `DVALID_SET` candidate (no BH flag). Quasar emits no
  `DVALID_SET` candidate: its LLK lib issues data-valid via the supported forms
  (`set_up_dest_dvalid` / `UNPACR_NOP(..,SET_DVALID,..)`), not a raw `SETDVALID`.
- `mop-replay` recalls a raw `TTI_REPLAY`/`TT_REPLAY` as well as the replay wrappers: WH 180
  findings, 56 of them replay ones (it issues only raw ones); QSR 179.
- `mailbox-sync` (WH/BH) pairs the `MATH→UNPACK` dst_index channel (cmath write ↔
  cunpack read → `PAIRED_CHANNEL`) and marks the thread-agnostic endpoints
  `UNRESOLVED_ENDPOINT` (`ckernel_debug.h` halt/unhalt, WH `llk_fp32_dest_acc.h`; on
  Quasar `ckernel_debug.h` and `llk_dest_borrow.h`, 6 in all).
- `cb-sync` / `noc-sync` / `noc-atomic-exit` / `noc-read-barrier` / `noc-l1-invalidate`
  are **unit-validated only** (synthetic fact bases: reserve/push & wait/pop imbalance,
  signal-without-preceding-flush, atomic-in-flight-at-exit, read-consumed-before-barrier,
  BH L1-poll-without-invalidate) — they report 0 over tt-llk (no cb/noc kernel sites)
  and are end-to-end validated on real kernels only once the JIT capture (kernel fact
  base) is built.
- **Quasar**: the ALU config words are cross-thread-clean (thread-owned, per-engine
  register namespacing) — matching the skill's per-engine-ownership conclusion. The tool
  surfaces **2 `UNRESOLVED_COWRITER`** candidates (word 3, `set_dest_fmt<t>`; word 82,
  `init_prng_seed`), whose thread(s) it cannot statically resolve — adjudicated in
  `cfg-word-overlap-audit` → *Reference findings*, not confirmed
  races; mmio-race's 188 unguarded writes are
  correctly `AUTOTTSYNC_ORDERED` (the instruction-issue `INSTRN_BUF` / sync `PC_BUF`
  FIFO casts — MMIO but not config, per the ISA — are excluded, not mis-flagged as
  config writes); reconfig recall works via `cfg_rmw`.

The HW claims the checkers encode are grounded in the tt-isa-docs
(`BackendConfiguration.md`: the `Config` vs `ThreadConfig` split and that `SETC16`
alone writes `ThreadConfig`; `RMWCIB.md`: byte-atomic masked RMW of `Config`;
`STALLWAIT.md`: the `TRISC_CFG` stall condition, and the drain-unit condition
bits; `MemoryOrdering.md`: the store-then-store race). The checkers match
`TRISC_CFG` by **token name**, not by a numeric value, so they are arch-correct
even though the encoding differs per arch (Wormhole `TRISC_CFG` = condition C13;
Blackhole = C10 (`0x400`); Quasar = index 21). Known modeling limitations
(StateID banks, STALLWAIT block-mask coverage, interprocedural linkage) are
listed per check in `blind_spots`; cross-cutting **deferred** gaps (known
limitations the tool defers rather than fixes) are consolidated in
[`KNOWN_GAPS.md`](KNOWN_GAPS.md).
