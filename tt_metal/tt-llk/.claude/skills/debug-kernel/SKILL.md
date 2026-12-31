---
name: debug-kernel
description: Debug compilation or runtime errors in LLK kernels - compile errors, TENSIX TIMED OUT, LLK asserts, wrong results, or a test that fails only after another one. Use when an LLK test fails or a kernel does not compile.
user_invocable: true
---

# /debug-kernel — Debug an LLK Kernel

## Usage

```
/debug-kernel tt_llk_blackhole/llk_lib/llk_pack_untilize.h
/debug-kernel tt_metal/hw/ckernels/quasar/metal/llk_api/llk_sfpu/ckernel_sfpu_gelu.h
/debug-kernel  (no args — will ask for the kernel path or check recent test output)
```

Debug in the main session: it knows what was changed and why.

## Step 1: Find the kernel, architecture and error

Take the kernel from the arguments or the last test output; if neither names it, ask. The
path gives the architecture (`wormhole_b0`, `blackhole`, `quasar`) and the thread
(`llk_unpack*`, `llk_math*`, `llk_pack*`; SFPU kernels are in `llk_api/llk_sfpu/`).

Read the error in the output of the failing `run_test.sh` run and classify it:

| Error Class | Pattern | Device reset (`tt-smi -r`)? |
|-------------|---------|---------------|
| COMPILE_ERROR | `error:`, `undefined reference` | No — device not involved |
| TIMEOUT | `TENSIX TIMED OUT` | Yes |
| ASSERTION | `LLK ASSERT HIT` (runtime) | Yes — if during kernel execution |
| DATA_MISMATCH | `Assert against golden failed` or another `AssertionError` (reported as `⨯ <test>`) | Only if intermittent across reruns without code changes |
| ENV_ERROR | `No module named`, setup issues | No — environment problem |
| RECONFIG_ESCAPE | Test passes alone, fails after another test | **No** — resetting masks the bug |

## Step 2: Check known patterns

Read `.claude/references/common-errors.md`. For instruction or hardware behavior use
`arch-lookup`; it says which source to trust on each architecture.

## Step 3: Investigate

### COMPILE_ERROR
1. Read the full error message — compiler suggestions ("did you mean X?") are usually correct
2. Check function signatures against the test harness (WH/BH only — Quasar has no `ARCH_` guards in test sources):
   ```
   grep -A20 "#ifdef ARCH_{ARCH}" tests/sources/*{kernel}*.cpp
   ```
3. Compare includes and namespaces with a similar working kernel in the same architecture
4. Check `assembly.yaml` if the error involves an instruction macro
5. Look for TTI_ vs TT_OP_ confusion (immediate execution vs encoding)

### TIMEOUT
1. Reset the device: `tt-smi -r`
2. Check MOP configuration (outer/inner loop counts)
3. Compare MOP structure with a similar working kernel
4. Verify tile dimension configuration
5. Check thread synchronization (does math expect data that unpack doesn't deliver?)

### ASSERTION
1. Read the assertion message — it usually describes the constraint that was violated
2. Check if the error is deterministic (same every run → misconfigured kernel; different → not processing stimuli)
3. Verify `TestConfig` parameters and `build.h` generation
4. Check runtime parameter passing

### DATA_MISMATCH
1. Rerun without code changes to check reproducibility
2. If reproducible: algorithm bug — check face ordering, address calculations, format conversion
3. If intermittent: possible device state issue — reset and rerun
4. Compare output against golden model expectations

### RECONFIG_ESCAPE
1. Check `_init_` / `_uninit_` symmetry — every register `_init_` modifies must be restored by `_uninit_` (transient-state exception: `common-errors.md`, Reconfig Escape)
2. Run the failing test in isolation to confirm it passes alone
3. Identify which preceding test leaves bad state
4. Check stride configuration, ADC counter resets, static variables

### ENV_ERROR
1. Check if `.venv` exists in `tests/`
2. If it is missing, run `bash ./setup_external_testing_env.sh` in `tests/` (needs sudo)
3. Verify `CHIP_ARCH` is set correctly

## Step 4: Fix and verify

Make one minimal fix at a time, and rerun the test with `run-test` after each. If a pattern
comes from another architecture, first check that it exists on this one. Show the diff and
explain the cause.
