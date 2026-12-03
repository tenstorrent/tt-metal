# Metal Integration — LLK Change Propagation Guide

When you change code in `tt_metal/tt-llk/`, those changes may need to propagate to other layers in tt-metal. This reference documents the stack, the scenarios, and exactly which files to check.

---

## The Stack

```
Layer 4:  TTNN Operations          ttnn/cpp/ttnn/operations/*/device/kernels/compute/
Layer 3:  Compute API              tt_metal/hw/inc/api/compute/
Layer 2:  CKernels LLK API         tt_metal/hw/ckernels/{arch}/metal/llk_api/
Layer 1:  LLK Library (tt-llk)     tt_metal/tt-llk/tt_llk_{arch}/llk_lib/
```

Changes may propagate upward; Layer 2 is almost always the first place to check. Layer 3 is commonly edited; Layer 4 rarely needs changes.

### Layer 2: CKernels LLK API Wrappers

**Path:** `tt_metal/hw/ckernels/{arch}/metal/llk_api/`

Per-architecture wrappers (top-level files), plus the SFPU kernels in `llk_sfpu/` per arch. The wrappers `#include` LLK headers directly and expose the non-underscored API functions.

Example: `llk_math_binary_api.h` includes `llk_math_eltwise_binary.h` from tt-llk, wraps `_llk_math_eltwise_binary_init_<>()` into `llk_math_eltwise_binary_init<>()`.

### Layer 3: Compute API

**Path:** `tt_metal/hw/inc/api/compute/`

Architecture-agnostic `ckernel::` namespace (headers + unary ops in `eltwise_unary/`). Uses `MATH()`, `UNPACK()`, `PACK()` macros. Has `#ifndef ARCH_*` guards for architecture differences.

### Layer 4: TTNN Direct Consumers

Most TTNN operations use the Compute API cleanly. Some bypass it and include LLK headers directly:

```
# Find all direct LLK includes in TTNN
Grep for "#include.*llk_math_eltwise|#include.*llk_unpack|#include.*llk_pack|#include.*ckernel_sfpu" in ttnn/ (*.h *.cpp files)
```

**Always run the grep above to find current bypass locations**, as these change over time.

---

## Change Scenarios

### Scenario 1: Change an LLK Function Signature

*e.g., add/remove/rename a parameter on `_llk_math_eltwise_binary_init_<>()`*

**Check these files:**

```
# Layer 2 — find the wrapper that calls this function
Grep for "{function_name}" in tt_metal/hw/ckernels/ (*.h files)

# Layer 3 — find the compute API that calls the wrapper
Grep for "{wrapper_function_name}" in tt_metal/hw/inc/api/compute/ (*.h files)

# Layer 4 — find TTNN files that bypass the API
Grep for "#include.*{header_name}" in ttnn/ (*.h *.cpp files)

# Metal integration tests
Grep for "{operation_name}" in tests/tt_metal/tt_metal/llk/ (*.cpp files)

# Metal test kernel sources
Grep for "{function_name}" in tests/tt_metal/tt_metal/test_kernels/compute/ (*.cpp files)
```

**Update order:**
1. tt-llk implementation (Layer 1)
2. CKernels wrapper (Layer 2) — match the new signature
3. Compute API (Layer 3) — only if the API-visible interface changes
4. TTNN bypass files (Layer 4) — only if they include the changed header directly
5. Metal integration tests and test kernels — if test expectations changed

### Scenario 2: Add a New SFPU Operation

*e.g., add `ckernel_sfpu_new_op.h`*

**Create these files (per architecture):**

| Layer | File to Create | Template |
|-------|---------------|----------|
| 2 | `tt_metal/hw/ckernels/{arch}/metal/llk_api/llk_sfpu/ckernel_sfpu_new_op.h` | Existing SFPU op in `llk_sfpu/` (same arch) |
| 3 | `tt_metal/hw/inc/api/compute/eltwise_unary/new_op.h` | Existing op in `eltwise_unary/` |

The SFPU kernel itself goes in `llk_sfpu/`, not in tt-llk. On Wormhole and Blackhole, `tt_llk_{arch}/common/inc/sfpu/` is for shared SFPU helpers such as `ckernel_sfpu_converter.h` and `ckernel_sfpu_load_config.h`, which an `llk_sfpu/` header includes as `"sfpu/<name>.h"`: tt-metal's JIT build does not search `common/inc/sfpu/`, so a bare name fails there. `tests/hardware_free/kernels/test_sfpu_header_location.py` enforces both.

The Compute API in Layer 3 calls the SFPU functor directly via the `SFPU_UNARY_CALL` / `SFPU_UNARY_INIT*` macros (declared in `llk_math_eltwise_unary_sfpu_macros.h`), so no per-op `llk_math_eltwise_unary_sfpu_<op>.h` wrapper is required in Layer 2 for the standard pattern.

**Update these files:**

```
# Include the SFPU macro/op header where the compute API needs it
Read tt_metal/hw/inc/api/compute/eltwise_unary/new_op.h

# Include the new compute API header in the unary aggregator
Read tt_metal/hw/inc/api/compute/eltwise_unary/eltwise_unary.h
```

**Pattern:** Look at how an existing SFPU op (e.g., `mish`, `lgamma`) is wired through all 4 layers and replicate the pattern. Avoid using ops like `sigmoid` as templates: their compute-API entry points live inline in `compute_kernel_api.h` rather than in a dedicated `eltwise_unary/<op>.h` header, so they don't follow the standard pattern.

### Scenario 3: Change Unpack/Pack Behavior

*e.g., modify MOP configuration, address calculation, tile dimension handling*

**Check these files:**

```
# Layer 2 — unpack/pack wrappers
Grep for "{function_name}" in tt_metal/hw/ckernels/{arch}/metal/llk_api/llk_unpack_*.h
Grep for "{function_name}" in tt_metal/hw/ckernels/{arch}/metal/llk_api/llk_pack_*.h

# Layer 3 — compute API
Grep for "{wrapper_function_name}" in tt_metal/hw/inc/api/compute/pack*.h
Grep for "{wrapper_function_name}" in tt_metal/hw/inc/api/compute/tilize.h

# Metal integration tests
Grep for "{operation}" in tests/tt_metal/tt_metal/llk/ (*.cpp files)
```

### Scenario 4: Convert Tile-Size Args to TensorShape

*e.g., replace `face_r_dim` / `num_faces` with `ckernel::TensorShape` on unpack/math/pack*

Follow `.claude/references/tensor-shape.md` (Claude skill `tensor-shape` / Cursor rule `tensor-shape`). Coverage is TRISC-scoped — new APIs call `LLK_VALIDATE_TENSOR_SHAPE_*` with a string literal; they do **not** register in a central API list in `coverage.h`. Then continue with Scenario 1 for metal-layer propagation.

---

## Quick Reference: Key File Paths

| What | Where |
|------|-------|
| CKernels wrappers (WH) | `tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/` |
| CKernels wrappers (BH) | `tt_metal/hw/ckernels/blackhole/metal/llk_api/` |
| CKernels wrappers (QSR) | `tt_metal/hw/ckernels/quasar/metal/llk_api/` |
| SFPU kernels (per arch) | `tt_metal/hw/ckernels/{arch}/metal/llk_api/llk_sfpu/` |
| Compute API | `tt_metal/hw/inc/api/compute/` |
| Unary ops (Compute API) | `tt_metal/hw/inc/api/compute/eltwise_unary/` |
| Metal LLK integration tests | `tests/tt_metal/tt_metal/llk/` |
| Metal test kernel sources | `tests/tt_metal/tt_metal/test_kernels/compute/` |
| Build system (CMake) | `tt_metal/CMakeLists.txt` (glob), `tt_metal/hw/CMakeLists.txt` (includes) |
| HAL include paths | `tt_metal/llrt/hal/tt-1xx/wormhole/wh_hal.cpp`, `bh_hal.cpp`, `tt-2xx/quasar/qa_hal.cpp` |
| JIT build includes | `tt_metal/jit_build/build.cpp` |
| Compute kernel entry point | `tt_metal/hw/inc/api/compute/compute_kernel_api.h` |

---

## Build System Notes

- **New `.h` files in tt-llk are auto-discovered** — `tt_metal/CMakeLists.txt` uses `GLOB_RECURSE` on all tt-llk headers
- **Include paths are set by the HAL layer** — only touch HAL files if you add new directories to tt-llk
- **`assembly.yaml` changes stay within tt-llk** — no metal files reference instruction definitions directly

---

## Verifying a Layer-2/3/4 Change (the metal test suite)

**The tt-llk test suite (`tt_metal/tt-llk/tests/`) cannot verify a Layer-2/3/4 change.**
Its C++ sources (`tests/sources/**`) `#include` and call the Layer-1 library directly
(`llk_unpack_*`, `llk_math_*`, `llk_pack_*`); **none** include the CKernels API
(`metal/llk_api`), the Compute API (`api/compute`), or TTNN kernels. So a change confined
to Layer 2/3/4 compiles byte-identical tt-llk kernels — there is nothing to pass or fail.
This is true on **both** the `ttsim` and `local` (silicon) backends, because both run the
same Layer-1 suite; the backend is the execution target, not the test set.

The change **is** verifiable — by the **metal `unit_tests_llk` gtest suite**, which drives
real compute kernels (`tests/tt_metal/tt_metal/test_kernels/compute/*.cpp`) that call the
Compute API. Two facts make this cheap:

1. `unit_tests_llk` opens the device through metal's own `CreateDevice`/`MeshDevice` path,
   which honors `TT_METAL_SIMULATOR`. So the **same `libttsim_*.so`** used by the tt-llk
   suite also backs a metal `MeshDevice` — a slow-dispatch gtest boots and passes on
   `libttsim_bh.so` (verified). No silicon required for slow-dispatch tests.
2. The Compute-API headers are **JIT-compiled at runtime** from `$TT_METAL_HOME`. A change
   confined to those headers does **not** require rebuilding the host binary — only a fresh
   `TT_METAL_CACHE` so the compute kernel recompiles against the changed header.

**Recipe** (proven for the eltwise-binary Compute API; generalize the filter per op):

```bash
# 0. Have a built binary: cmake --build <build> --target unit_tests_llk  (warm ≈ minutes)
# 1. Ensure the changed Compute-API header is on disk under TT_METAL_HOME (the checkout/worktree).
# 2. Run the mapped gtest with a FRESH cache so the kernel recompiles with the new header:
FRESH=$(mktemp -d)
TT_METAL_HOME="$PWD" \
TT_METAL_CACHE="$FRESH" \
TT_METAL_SLOW_DISPATCH_MODE=1 \                 # for *SlowDispatchOnly fixtures
TT_METAL_SIMULATOR=~/sim/bh/libttsim_bh.so \    # omit to run on local silicon
  ./build/test/tt_metal/unit_tests_llk --gtest_filter='*BinaryComputeSingleCore*'
```

Find the target/filter for a given change:

```bash
grep -rlnE '<changed_symbol>' tests/tt_metal/tt_metal/test_kernels/compute/   # which kernel calls it
grep -rlnE '<kernel>|<operation>' tests/tt_metal/tt_metal/llk/                # which gtest drives it
./build/test/tt_metal/unit_tests_llk --gtest_list_tests | grep -i <operation> # concrete names
```

A **fresh `TT_METAL_CACHE` per run is mandatory** — the kernel cache persists across
processes, so a stale entry silently tests the *old* header and gives a false pass.

## Propagation Checklist

Before completing any LLK change, verify:

- [ ] CKernels wrapper updated for each affected architecture (`tt_metal/hw/ckernels/{arch}/metal/llk_api/`)
- [ ] Compute API updated if the public interface changed (`tt_metal/hw/inc/api/compute/`)
- [ ] TTNN bypass files checked for direct includes of changed headers
- [ ] Metal integration tests still compile and pass (`tests/tt_metal/tt_metal/llk/`) — run the
      `unit_tests_llk` gtest per the recipe above (ttsim or silicon); a tt-llk-suite pass does
      **not** cover a Layer-2/3/4 change
- [ ] tt-llk's own tests pass (`tt_metal/tt-llk/tests/`)
