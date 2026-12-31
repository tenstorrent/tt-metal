<!--
SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
SPDX-License-Identifier: Apache-2.0
-->
# llk-audit — Known limitations / deferred gaps

The single, canonical list of **known, deliberately-deferred** gaps in the `llk-audit` recall
tool. **Append any new deferred/latent gap HERE** — do not scatter it across commit messages or
duplicate it elsewhere. Per-checker caveats still live in each checker's `blind_spots` field
(`checks/*.py`); this file tracks the cross-cutting *deferred* items and links to the relevant
`blind_spots` where one exists.

A gap listed here is **real but consciously not fixed** — usually because the obvious fix would
*reduce recall* (add false-negatives) or *add false-positives*. It is **not** a refuted / non-issue.
Do not re-file these as new findings; do fix one when the right approach is found, then remove it.

Risk legend — **CAP-REDUCTION**: the tool could miss a real hazard (false-negative). **FALSE-FLAG**:
the tool could over-report (false-positive). For a recall tool, cap-reduction is the more serious
class, so several fixes below are deferred precisely because a naive fix trades one for the other.

## Deferred items

### L1 — compound-assign cfg RMW modeled as a full-word clobber
The extractor records the assignment operator (`f.op`: `=`, `|=`, …) on a `pointer_write`, but
`registry.py` never consults it, so a read-modify-write `cfg[FIELD_ADDR32] |= v` is classified as a
full-word write.
- **Risk:** FALSE-FLAG — a spurious `INTRA_THREAD_CLOBBER` (a `|=` preserves sibling bits).
- **Live today:** none (0 `cfg[]|=` sites in tt-llk).
- **Fix hazard:** gating "full word" on `op == "="` would demote a genuinely *torn* cross-thread
  non-atomic `|=` from `POTENTIAL_CLOBBER` → **CAP-REDUCTION**. A correct fix must split the
  intra-clobber path (op-sensitive) from the cross-thread safety path (op-insensitive).

### L3 — no committed golden baseline / real-tree count assertion
`out/` is gitignored, so there is no committed golden fact base / per-arch count manifest and no
automated real-tree count assertion. A real recall regression (an extractor edit, a `registry.py`
change, or a tt-llk header refactor dropping e.g. mmio 91→60) passes all unit tests and leaves no
artifact to diff.
- **Risk:** CAP-REDUCTION — a silent recall drop.
- **Live today:** no known drop. It has happened: the port of the Blackhole LLKs to the HAL
  (#68266 … #68271) took `srcreg-bank` BH from 28 findings to 5 and no check failed. An unknown `hal::`
  call that is not understood is now reported (`hal-coverage`), but a new wrapper outside the HAL would again be silent.
- **Fix:** commit a `ground_truth.json` (per-arch, per-checker counts + sub-buckets) and add a
  CI/test step asserting `run.sh` output equals it; treat any intended change as a manifest edit.

### L4 — a store whose base pointer is not named by its expression reaches no checker (silent miss)
A write whose base the extractor cannot name (`provenance_kind="unresolved"`: a member of another
object, an element of an array of pointers) stays in `facts.<arch>.jsonl` but `classify_write` returns
`(None, None)` and no check reports it. (A store through a named pointer, a pointer-to-volatile member of
the enclosing object, or with a template-dependent INDEX is classified or surfaced.)
- **Risk:** CAP-REDUCTION (silent — no Finding emitted).
- **Live today:** none that is a config or GPR store. The `unresolved` writes are local staging structs
  (`config.val[i]=`, `tile_descriptor.val[i]=`, QSR `alu_cfg.words.val[i]=`), compile-time tables in the BH
  HAL (`plan.group_of[i]=`), the RISC↔RISC mailbox FIFO (`mailbox_base[thread][i]=`), and QSR
  buffer-descriptor-table / TRISC-sync-enable writes (`bd_table[…].words[i]=` /
  `t6dbg->TENSIX_TRISC_SYNC[i]=`).
- **Fix:** surface an `unresolved` write whose base points to volatile, minus the mailbox FIFO.
- **Fix hazard:** FALSE-FLAG — the QSR buffer-descriptor and TRISC-sync stores are neither.

### L6 — extractor emits no `pointer_write`/`pointer_read` for MEMBER-ACCESS writes (`ptr->field=`)
`extractor/llk_extract.cpp` matches an assignment LHS only as `ArraySubscriptExpr` (`ptr[i]=`) or
`UnaryOperator`/`UO_Deref` (`*ptr=`); a `MemberExpr` LHS (`ptr->field = v`) matches neither, so NO fact
is emitted — systemic across BOTH `VisitBinaryOperator` (writes) AND `VisitImplicitCastExpr` (the
`pointer_read` poll source). A cfg/MMIO write via a typed-struct pointer member access is thus
invisible to mmio-race / cfg-word / reconfig, and a `while(flag->field)` volatile member poll is
invisible to noc-l1-invalidate. Worse than L4: the fact is never emitted, so it is invisible even to a
raw `facts.<arch>.jsonl` inspection (L4's writes ARE emitted, just unrouted).
- **Risk:** CAP-REDUCTION — a silent miss (no fact, no finding).
- **Live today:** QSR-only recall ASYMMETRY, not a live race. QSR `ckernel_template::program` /
  `program_bank0_sw_cntl` / `program_bank1_sw_cntl` program the MOP via
  `reinterpret_cast<mop_config_regs_t*>(MOP_CFG_BASE); mop_cfg->FIELD = …` (30 active member-write sites;
  2 further `mop_cfg->` lines are commented-out dead code) —
  all dropped. (`ckernel_unpack_template::program` uses the array form `mop_cfg[i]=` but is `#if 0`
  on QSR, so it contributes nothing either way.) WH/BH use the `mop_cfg[i]=` array form and ARE
  captured (17 mmio-race writes in WH `ckernel_template.h`, the same in BH plus 18 in `hal/mop.h` and 3 at the HAL calls that replace words of a live program; 0 on QSR). Those QSR writes are ordered by the **MOP-config-bank HW
  backpressure / `mop_sync()`** (Confluence "MOP CFG double buffering" 113017192; LLK `program()`
  comment "in use should block, so no mop_sync() needed"), **not** TTSync (Confluence 1340276980
  EXCEPTS `MOP_CFG` from the RQ) — so a captured candidate would be LLM-adjudicated safe exactly like
  the WH/BH ones. The only other member-access cfg write in tt-llk (QSR `ckernel_riscv_debug.h`
  `RISCV_DEBUG_REGS->…`) is in a header nothing includes.
- **Fix:** add a `MemberExpr` LHS branch to both visitors, capturing the member name (member writes
  carry no numeric `index_text`, which an index-keyed checker path would need). Low-hazard (`mop_cfg`
  provenance resolves to the base cast → `mmio_ptr`; `program` is not a `RECONFIG_FN`, so no
  reconfig-stall false-flag) but nontrivial → deferred. Related: the QSR `AUTOTTSYNC_ORDERED` blanket
  tag (see mmio-race `blind_spots`) over-clears the excepted/non-CFG-GPR subset these MOP writes belong
  to — even if captured they'd need the exception-aware tagging, not a blanket auto-order.

### L7 — QSR `AUTOTTSYNC_ORDERED` blanket tag ignores TTSync's RQ *consumer* exceptions
`mmio_race.py` converts every unguarded QSR write `NO_LOCAL_ORDERING → AUTOTTSYNC_ORDERED` (pre-cleared,
"not a race candidate"). QSR genuinely enables Auto TTSync (on at HW reset; firmware sets
`set_ttsync_enables<TRACK_ALL>` on each TRISC before every kernel and LLK never disables it), so this is CORRECT for a tracked CFG/GPR write with an RQ-tracked consumer. But
per Confluence "Every Conceivable TTSync Detail" 1340276980, the RQ EXCEPTS `RESOURCEDECL`, `MOP_CFG`,
`REPLAY(load=1)`, and post-load-replay instructions — a write CONSUMED by one of those is NOT
auto-ordered, yet the blanket tag pre-clears it anyway.
- **Non-CFG/GPR MMIO arm — RESOLVED.** TTSync tracks only CFG/GPR/TDMA, so a write to another MMIO space
  (the replay unit's `replay_mmap[...]`, the `INSTRN_BUF` instruction-issue / `PC_BUF` sync FIFOs) was
  also wrongly tagged. `registry.classify_write` now classifies a `reinterpret_cast<…>(BASE)` by REGION
  (ISA-grounded): the `INSTRN_BUF`/`PC_BUF` FIFO casts (which `replay_mmap` resolves to —
  `INSTRN_BUF_BASE + (1<<10)`) are EXCLUDED at classify, so they never reach mmio-race and are no longer
  mis-tagged. Only the RQ *consumer*-exception arm below remains.
- **Risk:** CAP-REDUCTION — pre-clears (marks non-candidate) a CFG/GPR write whose RQ-EXCEPTED consumer
  TTSync does not actually order.
- **Live today:** none mechanically identifiable — the former `replay_mmap` example is now excluded (see
  above), and whether one of the 188 QSR `AUTOTTSYNC_ORDERED` CFG/GPR writes is consumed by an
  RQ-excepted instruction (MOP_CFG/REPLAY/RESOURCEDECL) is the skill's interprocedural verdict, not a
  fact the tool decides. Disclosed in mmio-race `blind_spots`.
- **Fix:** tag by consumer — auto-clear only a CFG/GPR write whose consumer is RQ-tracked; SURFACE (not
  pre-clear) a write consumed by MOP_CFG/REPLAY/RESOURCEDECL.
- **Fix hazard:** FALSE-FLAG if narrowed bluntly — QSR MOP/replay writes are generally safe (bank
  backpressure / fence-mutex), so surfacing them all would over-flag; a correct fix needs consumer-type
  discrimination the tool does not have today → deferred.

### L8 — XMOV/Mover TDMA-RISC param & command registers under-recalled (only `_L1_BASE` caught)
`classify_write` recalls a `reinterpret_cast<volatile*>(RISCV_TDMA_REG_XMOV_L1_BASE_ADDR)` write (in
`ckernel_xmov.h::xmov_set_base`) as an `mmio_ptr` config write — matched via the `"base"` hint — because
per ISA `TDMA-RISC.md` the `RISCV_TDMA_REG_*` block is "config/MMIO registers written by RISC-V and
consumed by the Mover." But the **sibling** Mover registers written in the same header lack `"base"` and
are NOT recalled: `RISCV_TDMA_REG_XMOV_SRC_ADDR` / `_DST_ADDR` / `_XMOV_SIZE` / `_XMOV_DIRECTION` (params,
`xmov_l1_to_l1_non_compact`) and `RISCV_TDMA_REG_COMMAND_ADDR` (the enqueue that triggers the Mover,
`xmov_cfg_program` / `xmov_cfg_instr_program` / `xmov_l1_to_l1_non_compact`). WH + BH each (`ckernel_xmov.h`).
- **Risk:** CAP-REDUCTION — recall INCONSISTENCY: the tool surfaces 1 of the 6 XMOV register-write types
  as a config-write candidate and silently drops the other 5 of the same class.
- **Live today:** unclear whether any is a real hazard. The sequence is same-core param-writes-then-
  COMMAND-write to one MMIO block; the Mover is a **TDMA engine**, not a Tensix-FIFO instruction, so it
  sits OUTSIDE mmio-race's Tensix-instruction consumer model — whether the param→command ordering needs
  a fence (vs being HW-ordered by same-core posted-write order) is UNVERIFIED (not yet grounded in the
  ISA memory-ordering pages). The `_L1_BASE` write is already surfaced, so this is about consistency.
- **Fix:** a region hint for the XMOV/Mover command block — but a bare `"tdma"`/`"xmov"` substring
  over-reached in trials (it also pulls in `RISCV_TDMA_REG_STATUS`, which `xmov_wait_till_idle` only
  READS), and expanding recall here changes the WH/BH ground-truth baseline (+writes) — a recall change
  that must be verified against the Mover-ordering semantics first, not folded into a false-flag fix.
- **Fix hazard:** FALSE-FLAG / baseline churn — surfacing 5 more XMOV writes per arch as config-write
  candidates when the Mover-ordering hazard is unconfirmed would over-flag; ground the ordering first → deferred.

### L9 — mmio-race SKILL enumeration grep misses a multi-line `cfg[...] =` write (LLM floor)
The `/mmio-race-audit` skill's `grep` floor requires `cfg[...] =` and the `=` to be followed by a
non-`=` char ON THE SAME LINE (`\]\s*=[^=]`). A write whose RHS wraps to the next line (`cfg[FIELD_ADDR32]
=` then the value on the following line) is missed on the write-LINE. Live: `tt_llk_wormhole_b0/common/
inc/cunpack_common.h:801/805`, `tt_llk_blackhole/common/inc/cunpack_common.h:811/815`,
`tt_llk_quasar/common/inc/ckernel.h:805`.
- **Risk:** CAP-REDUCTION on the LLM enumeration floor (the TOOL still recalls these; this is the skill
  grep only). Marginal — the enclosing functions ARE reached via the grep's `get_cfg_pointer` alternative
  (`cfg = get_cfg_pointer()` on the decl line), so the LLM lands in the function anyway; only the specific
  write-line prints elsewhere.
- **Fix:** add a `\]\s*=\s*$` alternative (or run the grep with `-A1`). Deferred — LOW (indirectly
  covered), and a bare `=\s*$` risks matching non-cfg wrapped assignments; not worth the noise today.

### L10 — `CFG_VAR_NAME_HINTS` classification depends on dict insertion order
`classify_write`'s `var`-provenance branch iterates `CFG_VAR_NAME_HINTS` and returns on the first
substring hit. `mop_cfg` is a superset of `cfg`, so the table MUST list `mop_cfg`→`mmio_ptr` BEFORE
`cfg`→`cfg_ptr` (it does today; Python 3.7+ preserves insertion order). A reorder would silently
misclassify a `mop_cfg`-named pointer as `cfg_ptr`.
- **Risk:** latent FALSE-FLAG/misclass if the table is reordered — none today (order is correct).
- **Fix:** order the checks most-specific-first explicitly (or assert the ordering) instead of relying on
  literal insertion order. Deferred — LOW (works today; a one-line maintenance hardening).

### X1 — object-method `async_read_with_state` not recalled by `noc_is_read`
`noc_is_read` recalls the whole free-function `noc_async_read*` family by prefix, but its
object-method branch matches only the exact name `async_read` — so the object form
`noc.async_read_with_state<...>(...)` is not recalled. `noc-read-barrier` gates on `noc_is_read`, so a
consumed-before-barrier hazard expressed via the object API produces no finding.
- **Risk:** CAP-REDUCTION — a kernel-tier `noc-read-barrier` false-negative over the object-API reader
  surface: **26 files under `ttnn/cpp`**, spanning matmul, concat, transpose, untilize, sdpa, pool, topk.
- **Live today:** none — every live site is batched-safe (`set_state → read → barrier → push`).
- **Fix:** broaden the object branch to `startswith("async_read")` minus barrier/flush forms, gated
  on the `Noc` receiver type (mirrors the free-fn branch). No object `async_read_set_state` exists to
  be wrongly admitted.
- **Fix hazard:** bounded FALSE-FLAG — the same already-accepted over-flag class as the free-fn
  branch. NB this *broadens the object branch*; it is distinct from the deliberate decision **not to
  narrow** the free-fn matcher (see `noc-read-barrier` `blind_spots`). Verify against a captured
  kernel base (batched-safe kernels must stay at 0) before landing.

### X2 — `noc-l1-invalidate` `has_noc` scope misses the object NoC API
`noc-l1-invalidate` scopes a candidate poll to a dataflow kernel via
`has_noc = any(name.startswith("noc_")) or any(noc_op_of(c))`. Object-API call names are bare methods
(`async_read`, …) that don't start with `noc_`, and `noc_op_of` recognizes an object method only if it
is a flush / full-barrier or a Semaphore signal — NOT an object-method READ (`async_read`) — so an
object-API pure-reader Blackhole kernel whose poll pointer is not `get_semaphore` provenance reads
`has_noc == False` and its poll is dropped.
- **Risk:** CAP-REDUCTION — a kernel-tier, Blackhole-only false-negative. Materially the same as the
  checker's own `blind_spots` ("a poll whose function has no NoC call is MISSED").
- **Live today:** none (candidate kernels carry a free `noc_` call or a `get_semaphore` poll).
- **Fix:** count object-form NoC calls (`recv_type == "Noc"`) in `has_noc` — a clean recall gain,
  negligible FP risk.

### X3 — `reconfig-stall` treats a MOP/cast `mmio_ptr` write as a reconfig cfg-write
`reconfig-stall`'s `is_cfg_write` accepts any `pointer_write` whose `classify_write` kind is in
`CFG_WRITE_KINDS`, which includes `mmio_ptr` (a `mop_cfg` variable, or a volatile cast to a
`cfg`/`mop`/`base` target). A MOP-buffer write in a reconfig-named function is not a unit-sampled
config register, so it would draw a spurious `NO_UNIT_DRAIN`.
- **Risk:** FALSE-FLAG.
- **Live today:** none — no `mmio_ptr` (`mop_cfg`/cast) write sits in a reconfig-named function.
  The `mop_cfg` sites are `ckernel_template::program` / `ckernel_unpack_template::program` on WH+BH and
  `program` / `update` in BH `hal/mop.h` and the three callers of `hal::mop::update`; QSR's `program` writes via `mop_cfg->FIELD =`, which the
  extractor does not emit (see **L6**). None of these is a `RECONFIG_FN_SUBSTR` name, so
  `is_reconfig_fn` skips them.
- **Fix:** give reconfig-stall its own kind set excluding `mmio_ptr` (distinguishing mop- from
  cfg-provenance — see Fix hazard).
- **Fix hazard:** **CAP-REDUCTION TRAP** — a genuine `reinterpret_cast<volatile …>`-to-cfg write in a
  reconfig fn is *also* `mmio_ptr`, so blunt removal of `mmio_ptr` creates a false-negative. A correct
  fix must distinguish mop- vs cfg-provenance `mmio_ptr`.

### X4 — `noc_op_of` does not recall `DataflowBuffer::write_barrier(const Noc&)` (Metal 2.0 per-buffer flush)
`noc_op_of` recognizes a NoC write-flush only as a free function (`noc_async_write_barrier`/…) or a
`Noc`-method (gated on `_NOC_RECV_TYPES = ("Noc",)`). The Metal 2.0 `DataflowBuffer` object exposes a
per-buffer flush `write_barrier(const Noc&)` (`tt_metal/hw/inc/api/dataflow/dataflow_buffer.h:418`) whose
callee name (`write_barrier`) is NOT in `NOC_METHOD_FLUSH` and whose `recv_type` (`DataflowBuffer`) is NOT
in `_NOC_RECV_TYPES` — so empirically `noc_op_of(...) == None`. noc-sync / noc-atomic-exit therefore do
not see `dfb.write_barrier(noc)` as a flush. (Sibling of the F3 cb-sync gap on the SAME object, different
gate — the credit quartet is now recalled via `_CB_RECV_TYPES`; this is the NoC-flush twin.)
- **Risk:** FALSE-FLAG — a credit/atomic preceded only by `dfb.write_barrier(noc)` would over-report
  `NOC_SIGNAL_NO_FLUSH` / atomic-in-flight (opposite direction to the cap-reductions).
- **Live today:** none — 0 `dfb.write_barrier(` call sites in ttnn/tt_metal (grep); for
  transaction-ID writes the header itself (dataflow_buffer.h:417) redirects callers to
  `noc.async_write_barrier<…>(…)`, which IS recalled.
  Kernel-tier only; empty over tt-llk.
- **Fix:** recognize `write_barrier` as a flush in `noc_op_of` when `recv_type ∈ {DataflowBuffer,
  DFBInterface}` (mirror the `Noc`-method flush branch, gated on the receiver type); widen the noc-sync
  skill grep in step.
- **Fix hazard:** `write_barrier` is a GENERIC name — it must be gated on the DataflowBuffer/DFBInterface
  recv_type, NOT added to `NOC_METHOD_FLUSH` globally, or it would over-match unrelated `.write_barrier()`.

### L11 — dummy-publication scope is a function-NAME predicate, so MOP-config publishers are missed
`_dummy_publication_guard` only visits functions whose name marks them as dest-reuse publishers
(`*dummy_valid*`, `*dummy_unpack*`, `*switch_to_reduce*`, `*reuse_dest*`, `*dest_reuse*`). A
publisher named otherwise is never visited — for example, a `*_mop_config_` function without
`*dest_reuse*` in its name that builds its publications as `static constexpr` `TT_OP_UNPACR_NOP`
words for a MOP `set_start_op`.
- **Risk:** CAP-REDUCTION — a real serializing publication (and, in principle, a both-banks or
  wrong-arch encoding defect) in such a function is not reported.
- **Live today:** any future `*_mop_config_` publisher whose name lacks a dest-reuse token.
- **Fix hazard:** widening to `*mop_config*` pulls in every MOP-config function in the tree, and
  the overwhelming majority of their publications are ordinary unpack setup with no Dest->Src
  consumer — a large FALSE-FLAG bucket that would bury the real ones. The scope predicate is the
  wrong axis; the right fix is to pair a publication with a `MOVD2A`/`MOVD2B` consumer, which is
  cross-thread and usually cross-file (see the `srcreg-bank` `blind_spots`). Until then the
  `/srcreg-bank-sync-audit` skill tells the auditor to widen manually.

### L12 — UNPACR_NOP control operands are read only as literal `0`/`1`
`publication_bank_controls` compares the wait-bank and both-banks operands against `"0"`/`"1"`
after stripping inline comments. A control passed as a variable, an enum, or an arithmetic
expression reads as neither set nor clear.
- **Risk:** CAP-REDUCTION — such a publication is treated as the default form (reported as
  `DUMMY_PUBLISH_SERIALIZING`) and, more importantly, a both-banks/wait-like pairing built from
  non-literal operands is not flagged.
- **Live today:** none — every in-tree UNPACR_NOP passes these two controls as literals.
- **Fix hazard:** resolving enums/expressions needs constant folding the extractor does not do;
  guessing (e.g. treating any non-`0` token as set) would FALSE-FLAG on `p_unpacr_nop::` selector
  constants that legitimately occupy other operands.

### L13 — a replay record/expand `Count` is not read, so the ISA's buffer-occupancy checks cannot run
`VisitCallExpr` records only `arg0` (`f.arg0 = srcText(CE->getArg(0)...)`), so a
`load_replay_buf(Index, Count, …)` / `lltt::record(Index, Count)` reaches the fact base with its
start INDEX but no COUNT. A raw `TTI_REPLAY(…)` (WH) and a `hal::replay::…` call (BH) do carry it, but
`mop-replay` does not read it. Two buffer-occupancy checks are therefore NOT performed by
`mop-replay`: a `Count` field of **0 issues a full-length replay, not nothing** — 64 on BH, 32 on
WH, which also does not honour a `Count` above 32 (ISA `REPLAY.md`) — and the expander indexes `(Index + i) % 32`, so
an `Index + Count` past `REPLAY_BUF_SIZE` silently wraps over another user's slots. The same one-argument limit hides `set_end_ops(a, b)`'s
SECOND word, so a Src flip installed as `END_OP1` draws no `MOP_SLOTTED_SRC_FLIP`.
- **Risk:** CAP-REDUCTION — a zero/oversized replay length and an END_OP1 flip are invisible.
- **Live today:** unclear whether any is a live defect, but the shape is present and the LLK
  authors already guard it by hand in one place: BH `llk_pack.h` computes `replay_buf_len =
  face_r_dim - 1` and comments that `= 0` "is an invalid replay length", asserting `face_r_dim`
  instead.
  Indices are a CONVENTION, not an enforced allocation — `replay_buf_offset = 16` splits
  FPU/SFPU usage by agreement, and only `ckernel_code_sequence.h` static_asserts the bound.
- **Fix:** capture `arg1` (and ideally all args) for a call, then bound-check literal
  `Index`/`Count` pairs against `registry.REPLAY_BUF_SIZE` and flag a literal `Count == 0`.
- **Fix hazard:** most counts here are runtime expressions, so a bound check can only ever
  cover the literal subset; emitting `REPLAY_INDEX_UNRESOLVED`-style candidates for the rest is
  already what the checker does. Widening the extractor's per-call capture also grows every
  fact base, so it needs a baseline refresh (L3) in the same change.

### L14 — MOP loop ops passed to the CONSTRUCTOR get no slot attribution
`mop-replay` attributes a word to a MOP slot only from the `set_*_op` /
`set_last_*_loop_instr` SETTERS. A loop op passed POSITIONALLY to
`ckernel_template(outer, inner, loop_op0[, loop_op1])` or to `ckernel_unpack_template(...)`
is a `CXXConstructExpr`, which the extractor does not visit (only `VisitFunctionDecl`,
`VisitBinaryOperator`, `VisitCallExpr`, `VisitImplicitCastExpr`), so the construction emits no
call fact and the word carries no slot.
- **Risk:** CAP-REDUCTION — the word surfaces only as `MOP_WORD_SLOT_UNATTRIBUTED`, without a
  slot, and only if it is a Src flip or a sync op; an arithmetic loop op draws nothing here
  (instruction-latency widens its own `TT_OP_*` enumeration instead).
- **Live today:** about 170 `ckernel_(unpack_)template` constructions across WH+BH+QSR versus 4
  `set_loop_op0/1` calls, so nearly every loop op is constructor-passed. Not a wrong answer —
  the checker never claims a slot it did not resolve — but it means the slot inventory is
  deliberately partial, which is why the skills tell the LLM to resolve at the `run()` site.
  The unattributed hint carries some of these: `MOP_WORD_SLOT_UNATTRIBUTED` fires 32 (WH) /
  15 (BH) / 20 (QSR).
- **Blackhole HAL:** not affected. The words are read where `hal::mop::program` stores them into MopCfg, so each
  has its slot. The 15 unattributed BH words are the encoders in the HAL headers themselves.
- **Fix:** add a `VisitCXXConstructExpr` branch emitting a `call`-shaped fact for these types
  (name = the type, args = the ctor args), then map positional args 3/4 to `LOOP_OP0`/`LOOP_OP1`.
- **Fix hazard:** the positional→slot mapping differs between the two template types and
  between the 3- and 4-argument `ckernel_template` overloads, so a blunt mapping would
  MIS-attribute a slot — worse than not attributing one. Needs the overload resolved (`argc`).

### L15 — record↔replay pairing and MOP program-vs-run staleness are not tracked
Neither expander is modeled across functions. A replay of `(i, n)` whose matching record ran
on a different path — or never ran — issues whatever words the 32-entry buffer last held; and
because `ckernel_template::program()` (the `MopCfg` write) and `ckernel_template::run()` are
separated in time, a `run()` executes whichever program was written last. `mmio-race` owns the
adjacent but distinct hazard (a RISC MMIO write to `MopCfg` racing an in-flight expansion,
guarded by `mop_sync()`); nothing owns "which program is live at this `run()`".
- **Risk:** CAP-REDUCTION — a stale-buffer or stale-program execution is not recalled at all.
- **Live today:** none identified. Records and replays are conventionally paired within one
  init/execute LLK pair, and the ISA notes software "should not change `MopCfg` while an
  expansion is in progress" with `mop_sync()`/TTSync as the guard — which `mmio-race` recalls.
- **Fix:** an interprocedural record→replay reachability pass keyed on (thread, buffer range),
  and a program→run pairing keyed on the enclosing init/execute pair.
- **Fix hazard:** both are genuinely interprocedural and template-instantiation sensitive; a
  same-name/one-body approximation would produce exactly the false clears L5 and the
  `noc-l1-invalidate` same-name MERGE already document. Deferred as a design item, not a patch.

### L16 — a HAL operand that is a run-time value or an open template parameter is not resolved
`hal_effects.h` compiles the LLK functions, so an operand is known when the compiler can fold it. A function
argument stays unknown in the function itself (its callers' values are used where they are seen), and a
template parameter is complete only when it is a `bool` or a plain enum, for which every value is
compiled. An integer, a flag enum, a type or an object is tried with the values the parsed code uses plus one
other value for each such parameter, or with `SAMPLES` when nothing uses the template, and an integer also
around each constant that HAL code compares it with. A difference between these, in an operand or in whether
the call does anything, is reported (`HAL_OPERAND_UNRESOLVED`); the checks see the call without the uncertain
part: a wait condition is not credited, a possible bank release counts as one.
- **Risk:** CAP-REDUCTION, visible, except where a value nobody tried changes the result, which is silent: HAL
  code that compares something computed from the parameter (`N * 2 == 10`, `is_last(N)`), or LLK code that
  branches on it with a plain `if` (a call in an `if constexpr` that no used value takes is reported).
- **Live today:** 17 on BH: 10 stores through a `StateBank` that is a function argument (its callers do give the
  address, so the checks have the stores), a MOP start op that is a function argument, 5 operands or config
  words of helpers with integer parameters, and one semaphore that is a template parameter.
- **Fix:** none cheap; the metal `llk_api` callers would add used values, not all of them.

### L18 — LLK code that clang cannot compile has no HAL effects
The effects come from compiled code, so a HAL call in a function with an error is not decoded. Where clang drops
the statement or the function from its syntax tree, `Visitor::listLostUses` finds the HAL names in the text that
are not in the tree. sfpi-gcc accepts
more than clang: the SFPU types (`sfpi.h` is a stub, see run.sh), and a lambda that names a constant of its
function in a template argument, which `allowConstantsInLambdas` in `llk_extract.cpp` works around.
- **Risk:** CAP-REDUCTION, visible: `HAL_CALL_UNMODELED` / `HAL_CALL_UNPARSED`.
- **Live today:** 11 `HAL_CALL_UNMODELED` on BH: 6 in `debug/llk_math_hash_cb.h` and 1 in
  `llk_math_welfords_sfpu.h` are in SFPU functions. The other 4 issue nothing: two default arguments that no
  parsed caller uses and two calls between constant-evaluated `hal_lib` functions.
- **Fix:** none short of an sfpi that clang can parse.

### L19 — a HAL RISC load is only recalled where a check knows the register
`hal.py` makes facts of the loads of the semaphore, mailbox and GPR windows, and reports one from an address it
does not know. A load of a config word or of another fixed address (a debug register) is dropped, as it is for
raw code, where the extractor emits no fact for a load outside a loop. So are the few register instructions in
an asm statement that `readAsm` lists as harmless (`csr*`, `fence`, ...).
- **Risk:** CAP-REDUCTION, silent, for a future check that needs loads.
- **Live today:** none; no check reads one.
- **Fix:** a load fact family for raw and HAL code alike.

## How to add an entry
Append a `### <id> — <one-line title>` block with **Risk** (CAP-REDUCTION / FALSE-FLAG), **Live
today**, **Fix**, and any **Fix hazard**. Link the relevant checker `blind_spots` rather than
restating it. When you fix one, delete its entry in the same change. IDs are **stable and never
reused** — deleting an entry leaves a gap in the numbering on purpose, because checker `blind_spots`
and code comments cite them by id (e.g. `KNOWN_GAPS L7`); reusing a freed id would silently
re-point those references. This file — not a commit message or a memory note — is the single home
for deferred gaps.
