<!--
SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
SPDX-License-Identifier: Apache-2.0
-->

# Quasar binary-op qualification — runbook

How we test and qualify experimental-quasar binary ops on a foundation (LLK + ttsim) that is
itself under active development. The goal is to (a) **localize** any failure to its owner and
(b) **re-baseline** on every foundation bump so regressions and newly-unblocked capability both
surface immediately.

This is the tt-metal-side companion to the foundation's own CI. We do **not** re-qualify the
simulator, and tt-llk gates its own Quasar paths. We consume that and add a thin local layer.

## The two-layer model

Every binary-op capability (a "cell" = `op × dtype × compute-path`) sits on two layers:

| Layer | Probe | Answers |
|---|---|---|
| **Foundation** | LLK binary micro-tests (`test_eltwise_binary_quasar.py` FPU, `test_eltwise_binary_sfpu_quasar.py` SFPU), run **on the sim** so they transitively exercise ttsim | "Is the primitive alive on the sim for this cell?" |
| **Op (ours)** | the binary_ng op tests (Quasar-runnable; the list is in step 1 of the verify-on-bump procedure), each test asserting against a torch golden | "Did we build on it correctly?" |

"Correct" = the op test's PCC-vs-torch assertion. There is no Quasar silicon yet, so the sim is
the Quasar oracle; the sim's own fidelity-vs-hardware is ttsim's concern (out of scope here).

## Triage rule (localize a failure)

When an op cell fails on the sim, run the **mapped LLK probe** for that cell:

```
op FAILS on sim
├── foundation (LLK) PASSES  → OP BUG. Fix in ttnn/.../experimental/quasar/binary_ng/.
├── foundation (LLK) FAILS   → FOUNDATION GAP. Not an op fix. File against tt-llk or ttsim
│                              (see below).
└── no foundation primitive  → KNOWN GAP (e.g. `xlogy` or `isclose`: no Quasar build).
                               Keep the op test skipped with a reason; record in QUASAR_PARITY_GAPS.md.
```

This formalizes the manual bf16-mul investigation (PCC ~0.02): run the LLK SFPU float test for the
same `(op, dtype)`; if it passes, the gap is in the op, not the LLK/sim. Run the LLK probe by hand, and
only for a cell whose op test failed, so a green run never pays the foundation-compile cost.

**Reading foundation-probe failures.** A foundation probe can fail transiently — a *compile-step* failure
on a cold build cache / parallel-compile contention, or a *test-run* failure when the probe races the sim
that the op probe just used (same localhost port). Re-run the same `--test-id` in isolation: a pass on the
clean re-run is transient (no action); a reproduced failure is a real tt-llk gap. Do not retry a hang. A
reproducible foundation failure while the op passes means the failing LLK path is one our op does not
exercise — not a blocker for us, but worth confirming it is not a narrow LLK gap.

## Filing a foundation gap (which repo)

Use the simulator's error taxonomy (the sim is intentionally stricter than silicon):

- `UnimplementedFunctionality` / `Unsupported` / `MissingSpecification` → **ttsim** (ISA/sim gap).
- LLK fails to JIT-compile (`#ifndef ARCH_QUASAR` guard) or computes a wrong result on the sim →
  **tt-llk** (`tt_llk_quasar/`), op unported or numerically wrong.
- `UndefinedBehavior` / `AssertionFailure` → simulated SW illegal / simulator bug respectively.

## The driver (removed)

The driver `qualify_quasar_binary.py` held the op-cell ↔ LLK-test mapping and ran both layers. PR #66910
(merged 2026-11-23) removed it from the repo, and with it every `--show-mapping`, `--validate`, `--run`,
`--coverage` and `--supports` command. Run the two layers by hand: the op tests (step 1 below), then, for a
cell that fails, the LLK test of the same op and dtype (the triage rule above).

Run the op tests under the Quasar sim env (`TT_METAL_SIMULATOR` + slow dispatch; **not**
`TT_METAL_MOCK_CLUSTER_DESC_PATH`, which expects a cluster — not soc — descriptor). Prerequisites:
`libttsim_qsr.so` of the ttsim release that `tt_metal/ttsim-version` pins, and the LLK harness venv
(`cd tt_metal/tt-llk/tests && CHIP_ARCH=quasar ./setup_testing_env.sh`). Bound every run with a
hard `timeout` — a sim hang ignores pytest's `--timeout`; recover a wedged device/sim before re-running.

## Discovering what the foundation supports (the two qualification questions)

The driver's `--coverage` and `--supports OP` derived both answers from the LLK test collection; they went
with the driver (PR #66910, 2026-11-23). Answer "What does LLK support that our op does not cover?" and
"Before I build op X, does LLK already support it?" by hand: search the LLK no-broadcast suites (FPU
`test_eltwise_binary_quasar.py`, SFPU `test_eltwise_binary_sfpu_quasar.py`) for the op and dtype, and read
`QUASAR_LLK_GAPS.md`.

## Verify-on-bump procedure

When bumping the tt-llk pin or `tt_metal/ttsim-version`. **The op tests are the gate; run them first.**

0. **Prep by trigger.**
   - **`tt_metal/ttsim-version` bumped** → fetch that release (otherwise you are testing the old sim).
   - **only tt-llk changed** → no sim fetch needed: the op JIT-compiles kernels from the `tt_metal/tt-llk`
     headers at run time. Just ensure the updated tt-llk is checked out (don't trust a stale kernel cache).
1. **Run the op tests first — this is the gate.** They are the fast, comprehensive, authoritative signal
   for "does our op still work on the new foundation" (real FPU/SFPU paths, every layout, the fused
   activations, PCC-vs-torch), under the Quasar sim env (see "The driver (removed)" above). Run these files
   from `tests/ttnn/nightly/unit_tests/operations/experimental/quasar/`, one process each:
   `test_binary_ng_quasar_native.py` first, then
   `test_binary_ng_{no_bcast,bcast,scalar,resnet_add,descriptor_cache_hit,activation_formats,mx}.py` and
   `test_binary_composite_quasar.py`.
   - **Green** → nothing regressed; the gate passes. Done.
   - **Fails** → localize with step 2.
2. **Localize a failure (only if step 1 failed):** run the LLK test of the failing cell's op and dtype by
   hand → **OP BUG** (foundation passes → fix in the op) vs **FOUNDATION GAP** (LLK fails too → file
   tt-llk / ttsim, not an op fix). See the triage rule above.

The driver-based steps (no-sim discovery with `--coverage` / `--supports`, the driver's localize run, and the
foundation baseline JSON with its REGRESSIONS / PROGRESSIONS diff) were removed with the driver (PR #66910,
2026-11-23).

## Pointers

- **LLK-facing gap inventory** — the binary ops + activations Wormhole has that Quasar lacks, written for
  the LLK team (classes, per-primitive file:line, fix pattern, priorities): `QUASAR_LLK_GAPS.md` (this dir).
  It is kept by hand; keep it in sync on foundation bumps.
- Op parity inventory & known gaps: `QUASAR_PARITY_GAPS.md` (in the op dir,
  `ttnn/cpp/ttnn/operations/experimental/quasar/binary_ng/`).
- LLK test runner: tt-llk's `run-test` skill / `.claude/scripts/run_test.sh`.
- ttsim: the release that `tt_metal/ttsim-version` pins is the only Quasar simulator (craq-sim was retired on
  2026-11-13).
