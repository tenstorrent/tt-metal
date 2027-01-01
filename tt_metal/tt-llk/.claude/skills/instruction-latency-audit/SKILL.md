---
name: instruction-latency-audit
description: Audit hand-written Tensix/SFPU instruction sequences for missing pipeline-latency padding — where a dependent instruction consumes a multi-cycle-latency result before it is ready and a NOP (or independent-instruction spacing) is required. Use after touching any raw TTI_SFP*/TTI_* sequence, ckernel_sfpu_* kernels, or hand-assembled instruction streams. NOT a cross-thread race — an intra-thread micro-architectural hazard.
user_invocable: true
---

# /instruction-latency-audit — pipeline result-latency / NOP-padding hazard

> **Ground-truth precedence:** the live sources — the pinned `sfpi-gcc` (latencies, NOP rules) and tt-isa-docs — outrank every rule, table, and example baked into this skill. On a contradiction follow the "ISA-precedence policy" in `race-audit-all`: surface the conflict and ask; default to the live source.
>
> **MANDATORY — before any verdict, read the shared grounding policy.** The per-architecture **source ladder** (which docs to consult), the **ground-or-abstain** rule, and the **Source preflight** (list the sources you'll consult with their reachability + hierarchy, then PAUSE for the user) are defined once in `race-audit-all` → `.claude/skills/race-audit-all/SKILL.md`. **Your FIRST action is to `Read` that file and follow its "Ground-truth source ladder", "Ground-or-abstain", and "Source preflight" sections** — they are load-bearing: a verdict produced without them is ungrounded and MUST NOT be reported. (This audit's own authority is the pinned **`sfpi-gcc` source** — see the **Fetch recipe** in the freshness contract below.) If `race-audit-all` genuinely cannot be read, say so and **abstain** rather than proceed ungrounded. (If you were spawned by a `race-audit-all` sweep — your prompt already lists the confirmed sources — skip the Source preflight and do not pause; the orchestrator ran it once.)
>
> **Coverage, execution, persistence:** also follow that file's "Coverage & execution" section. The grep patterns and site lists in this skill are a **seed, not an exhaustive enumeration** — widen beyond them and state any residual gap; agents only **return** findings, the caller is the sole writer.

## The bug class (precise)
Within a **single** Tensix thread's instruction stream, some instructions take more than one cycle for their result to become available. If a later instruction in the same stream consumes that result before it has landed, the consumer latches a **stale value → silent numerical corruption** (no deadlock, no crash). This is NOT a race between agents — it is an intra-thread, intra-unit pipeline hazard. The fix is a **NOP** (`SFPNOP` / `TTI_NOP`) — or scheduling an independent instruction into the latency shadow — between producer and dependent consumer.

## ⚠️ Ground-truth freshness contract (read before deriving anything)
The decisive facts (per-instruction latencies, which arch's hardware auto-handles the hazard, and which instructions are exempt) live in the **`sfpi-gcc` compiler** (the GCC tree of `tenstorrent/sfpi`), NOT the ISA docs — and they change across compiler versions. Therefore:
- **Consult the live source every run; never trust a list reproduced in this document.** Any instruction names / counts below are *dated illustrations for calibration*, subordinate to fresh derivation.
- Ground latency facts in the **`sfpi` version this build is pinned to** (resolve the pin from tt-metal's build/toolchain config) — that is what compiled the shipped kernels. Optionally also read the tip and **flag divergence**; the pinned version is the verdict authority.
- Source files to read & parse fresh: `gcc/config/riscv/tt/rtl-rvtt-schedule.cc` (the NOP pass), `gcc/config/riscv/tt/rvtt.md` (the `xtt_nop_class` and `xtt_nop_if_after` attributes, defined in its comments), `gcc/config/riscv/tt/sfpu-ops-{wh,bh,qsr}.h` (per-arch op tables). HW latency columns: tt-isa-docs MCP `VectorUnit.md` (they describe WH and BH; Quasar rows carry no latency).
- **Instruction existence/validity** is resolved by that arch's `tt_metal/tt-llk/tt_llk_<arch>/common/inc/ckernel_ops.h` (a `TT_OP_*`/`TTI_*` with an opcode encoding = valid), **never** by ISA-doc page coverage — so never flag an instruction "invalid/absent on BH" from a missing page. The header settles *existence only*; latency / sampled registers / errata still come from the ISA + `sfpi-gcc`. (This is the general "never infer a negative from a missing doc" rule — grounded per `race-audit-all`'s ladder + Ground-or-abstain, which this skill's MANDATORY banner already requires; not re-derived here.)
- **Fetch recipe — the source is NOT in the local install** (`tests/sfpi/` and `runtime/sfpi/` ship only the *compiled* toolchain; do not stop there and fall back to a compile experiment). Resolve it each run:
  1. Read the pin in `tt_metal/sfpi-version` (`sfpi_version='<tag>'`, `sfpi_repo='https://github.com/tenstorrent/sfpi'`).
  2. Since sfpi 8.1.0 the GCC tree is vendored in that repo under `gcc/`, so read the files at the tag directly, without a clone: `gh api "repos/tenstorrent/sfpi/contents/gcc/gcc/config/riscv/tt/<file>?ref=<tag>" -H "Accept: application/vnd.github.raw"`.
  3. For a tag up to 7.96.0, `gcc` is a submodule of `tenstorrent/sfpi-gcc` instead: get its commit with `gh api "repos/tenstorrent/sfpi/contents/gcc?ref=<tag>" -q .sha` and read `gcc/config/riscv/tt/<file>` in that repo at that commit.
- If the pinned `sfpi-gcc` source genuinely can't be fetched (no network / repo unreachable), **emit no latency verdict — abstain and mark coverage bounded**; do not fall back to a stale baked-in list or a compile experiment, and never overturn a prior source-grounded verdict.

## How the compiler handles it (the model to re-derive, not memorize)
The pass `rtl-rvtt-schedule.cc` conditionally inserts `sfpnop` after a Tensix insn, keyed on that insn's `xtt_nop_class` and on the `xtt_nop_if_after` mask of the insn that follows (as of sfpi 8.7.0):
- **`shft2`** → a NOP is inserted unless the next Tensix insn already is one. **No arch exemption — padded on WH, BH, and QSR.**
- **`swap`** → **WH only**: a NOP is inserted if the next Tensix insn carries `swap_wh`.
- **`mad`** → true data-hazard: a NOP is inserted only if the next Tensix insn reads a register this insn writes.
- **Blackhole / Quasar have hardware scoreboarding** that auto-stalls on `mad` data hazards, so the compiler **omits** that NOP there — **except** when the reading insn is flagged `mad_bh` / `mad_qsr` in `xtt_nop_if_after` (scoreboard errata). **Wormhole has no scoreboard** → every reader of a `mad` result is padded.
- **Quasar `sfpstore` → `sfpload` of the same `Dst` address** also gets a NOP between them (`handle_qsr_load_latency`).

Re-derive the exact instruction set of each class and mask from `rvtt.md` each run.

## Provenance lens (decides the verdict — run this FIRST)
- **Code compiled through sfpi** (sfpi intrinsics → RTL → the scheduling pass: `vFloat`, `dst_reg[...]`, `sfpi::` ops) → the compiler schedules and pads it. **Trust it** (on both WH and BH, modulo the pinned version). Do not flag.
- **Hand-written `TTI_SFP*` / `TTI_*` / inline-asm / direct opcode pushes** → bypass the pass entirely → **manual NOPs required**. This is where hazards live.

## Method
1. **Establish the freshness contract** (resolve pinned sfpi; load the live rule files; re-derive the `shft2`/`swap`/`mad` sets, the per-arch scoreboard-errata sets, and the latency table). State what you derived and from which version.
2. **Enumerate hand-written instruction sequences** (the at-risk surface).
   **Scan the KERNEL layer too, not just canonical tt-llk** — hand-written raw
   `TTI_*`/SFPU sequences live in `ttnn/`/`models/` kernels (e.g. deepseek MoE
   `top8_merge_sfpu.h`, `bias_bcast_sfpu.h`) and in ttnn ops that **vendor their
   own `tt_llk` fork** under `.../kernel_includes/tt_llk/`; a canonical-tt-llk-only
   search misses those (the largest raw-sequence surface):
   ```bash
   # from the repo root
   grep -rInE "\bTTI_SFP[A-Z0-9_]+|\bTTI_[A-Z0-9_]+\(|\bTT_OP_[A-Z0-9_]+\(|sfpnop|TTI_NOP" \
        tt_metal/tt-llk/tt_llk_* ttnn/cpp models --include=*.h --include=*.cpp 2>/dev/null | grep -v /tests/
   ```
   Classify each block by provenance (sfpi-generated vs raw). Skip sfpi-generated blocks.
   The `TT_OP_*` alternative matters: those are opcode VALUES destined for a MOP
   slot or a replay buffer, so they are part of the at-risk raw surface **and**
   their spacing cannot be read off the source order — see step 3.
3. **For each raw sequence**, walk producer→consumer in **executed** program order.
   For an inline `TTI_*` run that is the source order. For a word that is slotted
   into a MOP or captured into a replay buffer it is **not**: follow `race-audit-all`
   → *"A word's SLOT, not its line"* (which END slot precedes the next `START_OP`,
   what a `*_LAST` override replaces, template 0's runtime mask). So
   padding that looks sufficient in the text can be absent in the executed stream
   (and vice versa), and it can differ between the first, middle and last
   iterations of the same MOP. Resolve the neighbours at the `run()`/`replay()`
   site before judging spacing; the tool's `mop-replay` check recalls the slotted
   and unattributed words but resolves no counts. Also note that a **whole-pipe
   wait is not discharged by the last issued instruction being cheap** — the
   FPU-pipeline condition (`p_stall::MATH`) is satisfied only when *no*
   instruction is in *any* stage, so a trailing 1-cycle `SETRWC` after a long
   MOP burst leaves the pipe full. For every result a later instruction reads, check the producer's latency (and `xtt_nop_class`) against the spacing present: enough NOPs / independent instructions to cover the latency?
4. **Apply the arch matrix.** WH: every `shft2`, `swap` and `mad` hazard needs manual spacing. BH/QSR: `shft2` hazards and `mad` results read by an errata instruction (`mad_bh` / `mad_qsr`) still need manual NOPs, as does the Quasar store→load case; other `mad` hazards are HW-scoreboarded. Do NOT exempt Blackhole wholesale.
5. **Watch the explicit footguns** the compiler flags: variable-LReg read (`rvtt.md` notes "getting this right is up to the user"), `SFPLOADMACRO` ("Complex" latency), and `SFPCONFIG`. Also the non-SFPU result-latencies the compiler never touches (these are pure LLK-C++, manual on every arch): `MVMUL`/FPU → `SFPLOAD`-from-`Dst` settle (a settle gap is required between an FPU write to `Dst` and an `SFPLOAD` reading that `Dst` region on WH and BH; the exact count — illustratively ~3 unrelated instructions — is a *re-derive-this-run* number per the freshness contract, not a baked authority), config-write (`SETC16`/`WRCFG`) → consumer settle. Related erratum **TEN-2932** (WH/BH, fixed in Quasar): while `LaneConfig.ENABLE_DEST_INDEX` is set, any instruction other than `SFPLOAD`/`SFPLOADI`/`SFPSWAP`/`SFPTRANSP` that writes `LReg[4..7]` is UnsupportedFunctionality. **NOTE: this is an ISA-legality restriction, NOT a latency/settle gap — a NOP does NOT fix it; the fix is avoiding the instruction+mode-bit combo (don't emit the disallowed `LReg[4..7]` write while `ENABLE_DEST_INDEX` is set).** Do not tag a TEN-2932 site LATENCY-HAZARD or recommend inserting NOPs (the Verdict's "errata insn → NOP" remedy applies only to the scoreboard errata, not to this legality erratum).

## Verdict
- **sfpi-compiled, or raw sequence with sufficient spacing for the arch** → SAFE.
- **Raw sequence consuming a multi-cycle result without enough spacing, on an arch that needs it** (any-arch `shft2`; WH `mad`/`swap`; BH/QSR errata insn) → LATENCY-HAZARD (real, silent corruption) — fix = insert the required `SFPNOP`/`TTI_NOP` (or reorder independent work in).
- **Arch-divergent** (e.g. needs a NOP on WH but HW-scoreboarded on BH) → report per-arch; never collapse to one verdict.
- **Spacing that depends on a MOP/replay program you could not resolve** (unknown iteration counts, a runtime template-0 mask, a record whose replay site you did not find) → UNCERTAIN + say which slot/site was unresolved. Do **not** report SAFE off the textual spacing: for a slotted word the text is not the executed order.
- **Can't resolve the pinned compiler** → UNCERTAIN + bounded-coverage note.

## Thoroughness (optional, full sweep)
Deterministic derivation of the latency/errata tables from the pinned `sfpi-gcc` (script the parse), then one agent per file to classify provenance and check spacing, then adversarially re-check each SAFE-by-scoreboard verdict against the freshly-derived errata set. Only run a Workflow if the user opts into multi-agent orchestration. Never exempt BH without confirming the consuming insn is not in the errata set, and never trust a latency number not re-derived this run.

## Output
For each flagged site: `file:line`, the producer instruction + its latency/`xtt_nop_class`, the dependent consumer, provenance (sfpi vs raw), spacing present vs required, per-arch verdict (SAFE / LATENCY-HAZARD / UNCERTAIN), and the one-line fix. Head the report with the compiler version consulted and the derived NOP-class + per-arch errata sets (with a note that they were derived fresh). End with totals per verdict per arch.
