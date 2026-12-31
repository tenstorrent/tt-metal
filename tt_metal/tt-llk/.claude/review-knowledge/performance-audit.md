# LLK Performance Audit — Tensix Compute Kernels

A **performance** audit of Tensix compute kernels: it finds cycles wasted on bubbles, redundant memory/register traffic, work that shouldn't be in the loop, and instruction sequences that a cheaper equivalent computes identically. It is the performance counterpart to the correctness checks in this review knowledge, which today have **no** performance coverage.

It is **NOT** a correctness audit. Every finding must be **numerically equivalent** to the original (see the equivalence gate below). Where a latency fact has a correctness angle (a missing NOP that would cause silent corruption), that is a *correctness* verdict, not a perf one — defer it to correctness review; this audit owns only the *perf* verdict (a bubble that could hold useful work, or a NOP that is provably redundant). Never contradict the correctness call.

## Provenance lens — run this FIRST (it decides which findings are even valid)
- **sfpi-compiled code** (`vFloat` / `dst_reg[...]` / `sfpi::` ops): the compiler **already** schedules instructions and inserts/omits NOPs, does register allocation, and does basic scheduling. So on sfpi code:
  - **Do NOT file "add a NOP" / "manually interleave to hide this stall" findings** — that is the compiler's job and hand-doing it is usually noise or a pessimization. Manual scheduling findings apply to **raw `TTI_*` / inline-asm** sequences only.
  - **DO file algorithmic findings** — fewer instructions, fewer Dst stores, hoisting, branchless rewrites, builtins, FMA, approx-mode gating. These are what the compiler cannot do for you and where the real wins are.
- **Hand-written `TTI_SFP*` / `TTI_*` / inline-asm / raw opcode pushes**: bypass the scheduler entirely → manual instruction interleaving to fill latency shadows (and removing NOPs made redundant by reordering) **is** valid here. This is the only place the "hide the bubble" class lives.

## Method
1. **Establish grounding** (freshness contract): resolve the pinned `sfpi-gcc`; load latency + throughput facts from it and from tt-isa-docs `VectorUnit.md` (WH and BH separately); note what the compiler already schedules. **Provision the toolchain for disassembly** (see *Prove it in the disassembly*) and confirm its version matches the pin (flag any mismatch — an assembly diff from the wrong compiler is not evidence). State versions consulted.
2. **Enumerate candidate kernels / sequences:**
   ```bash
   cd tt_metal/tt-llk
   # sfpi compute kernels (algorithmic findings) + hand-written sequences (scheduling findings)
   grep -rInE "dst_reg\[|v_if|v_elseif|#pragma GCC unroll|APPROXIMATION_MODE|Converter::as_float|PolynomialEvaluator|\bTTI_SFP[A-Z0-9_]+|sfpnop" \
     tt_llk_* --include=*.h | grep -v /tests/
   ```
   Also sweep the metal side, where most SFPU kernels live: `tt_metal/hw/ckernels/{wormhole_b0,blackhole,quasar}/metal/llk_api/llk_sfpu/ckernel_sfpu_*.h`.
3. **Classify each block by provenance** (sfpi vs raw). This gates which checks (A–C/E vs D) apply.
4. **Run the check catalogue** (sections A–E below) against each block; for every candidate finding, **pass the semantic-equivalence gate** and clear the **false-positive guards** (both below) before recording it.
5. **Estimate the win** — instructions/stores removed per element × ITERATIONS × tiles, or bubble cycles reclaimed. Prefer a magnitude class (large / moderate / marginal) over false precision.
6. **Diff WH/BH/QSR variants** — a fix to a byte-identical copy applies to all; a divergence may itself be the finding.

## Semantic-equivalence gate (every finding must pass this)
A perf change is only valid if the result is bit-for-bit (or, in `APPROXIMATION_MODE`, within the op's stated tolerance) identical. For each finding, **state the equivalence argument** and check the edge cases the rewrite could perturb: **NaN / ±Inf / denormals / signed zero**, rounding mode, and the exact boundary values (e.g. `x==0` for a step/shrink op). A `max(x,0)`-for-`v_if` rewrite, for instance, must match the original's NaN and −0.0 behavior. If equivalence can't be established, downgrade to a **suggestion requiring test confirmation**, never a confident win.

## False-positive guards (scalar-CPU intuitions that do NOT apply)
- **Branch reordering by likelihood buys nothing** on SIMD predication — all lanes evaluate every branch; there is no branch prediction and no short-circuit. Do not file "put the common case first".
- **The `v_else` in an if/elseif/else costs no extra compare** (it reuses the complemented predicate) — a predicated 3-region op needs 2 compares, not 3. An arithmetic form can still remove one (check B#1): Blackhole `ckernel_sfpu_heaviside.h` and `sfpu/macro/sign.h` (the `Sign` op class) use `copysgn` and compare only against zero.
- **Do not hand-insert NOPs / manual scheduling into sfpi-compiled code** — the compiler owns it (provenance lens).
- **Do not replace `0.0f`/`1.0f` (or other common constants) with `vConst0`/`vConst1`** — current `sfpi-gcc` already lowers those literals to the const registers, so the rewrite is a no-op (check A#5).
- **Do not remove a drain/stall for perf** unless it is provably redundant *for ordering too* — that is a correctness call; defer it to correctness review, never make it here.

## Verdict
- **PERF-WIN** — a numerically-equivalent change that provably removes instructions/stores/bubbles on an arch where it matters; give the before→after and the magnitude class.
- **SUGGESTION (needs test confirmation)** — plausible win whose equivalence or magnitude isn't proven statically; recommend the perf-counter + `run-test` check.
- **ALREADY-OPTIMAL** — at the instruction floor for its semantics (say why; do not invent a win).
- **NON-ISSUE (guarded)** — matched a pattern but killed by a false-positive guard or the provenance lens; record it so it isn't re-raised.
- **UNCERTAIN** — can't resolve pinned compiler / throughput facts → abstain, mark coverage bounded (never guess a latency/throughput number).
- **Arch-divergent** — report per-arch (WH vs BH vs QSR differ in scheduling, latency/throughput, and available instructions); never collapse to one verdict.

## Check catalogue: traffic, loops & shadows

### A. Redundant Dst / LReg traffic
1. **Multiple `dst_reg[0]` stores per element under predication.** Writing a default to Dst then overwriting active lanes in each `v_if`/`v_elseif` branch issues several SFPSTOREs. Fix: accumulate into a local `vFloat` and store **once**. (Canonical example: Quasar `ckernel_sfpu_softshrink.h` writes `dst_reg[0] = 0.0f` then overwrites in two branches — 3 stores → 1, as the Blackhole copy already does.)
2. **Store-then-immediately-reload** of the same datum into an LReg (write to Dst/LReg and trash it with a reload of the same value before any consumer reads the memory).
3. **Re-reading `dst_reg[0]` / re-indexing `dst_reg[k]`** where a single load + `dst_reg++` walk suffices.
4. **Register pressure / spills** — too many simultaneously-live `vFloat`s force spills to Dst and reloads; keep the live set inside the vector register file.
5. **Constant reloads** — re-materializing a non-trivial immediate (SFPLOADI) every iteration instead of hoisting it once. **NOT** the common hardware constants: on current `sfpi-gcc` the compiler recognizes literals like `0.0f`/`1.0f` and emits the const registers (`vConst0`/`vConst1`) itself, so open-coding them buys nothing — do **not** file "use `vConstX`" against a plain `0.0f`/`1.0f`. Confirm the pinned compiler's behavior against the freshness contract before flagging any constant-materialization finding, and scope it to genuinely reloaded non-const immediates.

### C. Loop & template structure
6. **Loop-invariant work inside the loop** — hoist above the `for (d …)`: negations (`-lambda`), converter calls (`Converter::as_float`), constant/immediate loads, any value not dependent on `d` or `dst_reg`.
7. **`#pragma GCC unroll` misuse — both directions.** Missing unroll leaves per-iteration counter/branch overhead and blocks latency overlap; forced full-unroll blows the SFPU instruction-RAM budget. Check `ITERATIONS` is a compile-time constant and the unroll factor is deliberate, not accidental.
8. **`APPROXIMATION_MODE` ignored** — kernel takes the template flag but runs the identical expensive path on both settings; the "approx" branch must actually be cheaper (fewer iterations / cheaper instructions).

### D. Latency shadows / bubbles — **raw `TTI_*` sequences only** (see the provenance lens)
9. **Unfilled latency shadow** — a multi-cycle-latency producer followed by NOP padding (or a stall) where an independent instruction could be scheduled into the shadow instead. Recommend the reorder, not more NOPs.
10. **Redundant NOP** — a NOP whose latency window is already covered after a legal reorder, or by a naturally-independent following instruction. (Ground the latency/throughput window in `sfpi-gcc` + `VectorUnit.md`; never guess.)
11. **Low-throughput instruction serialization** — back-to-back uses of a low reciprocal-throughput instruction with no independent work between them, where interleaving independent lanes/iterations would overlap issue.

## Check catalogue: instruction selection & fusion

### B. Instruction selection / strength reduction (usually the biggest wins)
1. **Predication that should be branchless.** SIMD predication executes *all* branches on *all* lanes and pushes/pops a predicate stack — reordering `v_if`/`v_elseif` "common case first" saves **nothing** (see the guards). Replace with a single op where the math allows: `v_if(x<0){x=0}` → `sfpi::max(x,0)` (SFPSWAP); clamp → min+max; sign copy/flip → SFPSETSGN; magnitude → SFPABS; two-way select → conditional-move/select. Flag deep or nested `v_if` trees that have an arithmetic equivalent.
2. **Un-fused multiply-add** — separate SFPMUL + SFPADD that collapse to one SFPMAD.
3. **Strength reduction** — `x*x` not `pow(x,2)`; reciprocal-multiply not divide; drop format casts (fp32↔fp16, int↔float via SFPCAST) that aren't semantically required.
4. **Common-subexpression recompute** — recomputing `-lambda`, `v-lambda`, shared partial products, etc. within the loop.
5. **Hand-written polynomial eval beating a generic `PolynomialEvaluator`.** A generic Horner helper emits a *serial* FMA dependency chain (each SFPMAD waits on the previous), so its FMA-latency shadows sit empty — and the opaque helper boundary hides the surrounding independent instructions the scheduler would otherwise interleave. Two wins, different equivalence status:
    - **(a) Same Horner order, inlined/hand-interleaved** — inline so genuinely-independent surrounding work (or another datum/lane) fills the FMA shadows. **Bit-identical** (same ops, same order) → clean PERF-WIN when independent work exists. Valid on **sfpi** code because the compiler won't hoist work *across* an opaque helper call and can't invent it.
    - **(b) Restructured chain (Estrin / split-and-recombine)** — parallel sub-polynomials to expose ILP. **Reassociation changes float rounding** → NOT bit-identical; gate under the op's `APPROXIMATION_MODE` tolerance + the equivalence gate, else downgrade to SUGGESTION.
    Only flag when the polynomial is a hot path, the chain length makes its latency dominate, and there is real independent work / ILP headroom — otherwise the helper's readability wins. Confirm FMA latency/throughput against the freshness contract first.

### E. Above the inner loop (report even though the trigger is one kernel)
6. **Op fusion missed** — separate ops round-tripping Dst↔L1 that could fuse into one SFPU pass.
7. **Init / reconfig overhead** — redundant re-init or reconfig on a hot path; over-broad drains. (The *correctness* of a drain is a separate correctness call; here flag only provably redundant/over-broad drains as perf, never remove one needed for ordering.)

## Prove it in the disassembly (assembly diff — the primary evidence)
Most findings are claims about the **emitted instruction stream** ("this removes N SFPSTOREs", "the FMA shadow is empty", "the compiler already lowered `0.0f` to `vConst0`"). Do **not** assert these from the C++ — compile before/after and diff the actual assembly. This is also how you discharge the provenance lens: if the disassembly of the *unchanged* code already shows the win, the finding is a NON-ISSUE (the compiler did it).

Get the real toolchain (the compiler pinned to this build, plus `objdump`) via the repo's install script — do **not** hand-roll a compiler:
```bash
cd tt_metal/tt-llk/tests
./install_sfpi.sh               # downloads the pinned sfpi release (compiler + objdump) into tests/sfpi/
cat sfpi/sfpi.version           # the installed version — record it in the report
```
The binaries land under `tt_metal/tt-llk/tests/sfpi/compiler/bin/` (`riscv-tt-elf-g++`, `riscv-tt-elf-objdump`, …). Workflow: compile the kernel (matching the build's arch `-mcpu`/flags and `APPROXIMATION_MODE`/`ITERATIONS` template args) to an object, `riscv-tt-elf-objdump -d` it, then diff the before vs after disassembly for the SFPU op stream — count SFPLOAD/SFPSTORE/SFPMAD/SFPNOP, confirm const-reg lowering, confirm the shadow got filled. The instruction delta (per element × ITERATIONS) **is** the win; report it, and note the exact `sfpi.version` used (it must match the pin from the freshness contract — flag any mismatch).

## Measure — don't assert (cycle-level validation)
For claims about *cycles* (bubbles filled, stalls removed) rather than instruction count, point at the perf-counter harness rather than eyeballing it: the `perf_*.py` tests, whose `tests/sources/` kernels mark zones with `START_PERF_MEASURE`, the **`INSTRN_THREAD`** bank (instruction issue + stall-reason counters), the **`FPU`** bank (FPU/SFPU active cycles), and the Python-derived **stall% / backpressure% / utilisation%** metrics (`tools/python/tt_llk_perf/metrics.py`). See `docs/performance_counters/performance_counters.md`. A "win" that doesn't shrink the instruction count *or* move a counter isn't one. For runtime validation of correctness (numerical equivalence) after a rewrite, use the `run-test` skill (never run pytest directly).

## Output
Head the report with the compiler version (+ the `tests/sfpi/sfpi.version` actually used for disassembly) and ISA-doc revision consulted (and that latency/throughput were derived fresh). For each finding: `file:line`, kernel/function, provenance (sfpi vs raw), the check (section letter + #), current vs proposed sequence, the **semantic-equivalence argument** (+ edge cases checked), the **assembly-diff evidence** (before/after instruction counts from `objdump`, or an explicit note that it's un-disassembled and therefore a SUGGESTION), estimated magnitude, per-arch verdict, and the one-line fix — with the recommended perf-counter metric to confirm any cycle-level claim. End with totals per verdict per arch and any explicit coverage bound. Keep correctness untouched: if a change has any ordering/hazard implication, defer that half to correctness review and say so.
