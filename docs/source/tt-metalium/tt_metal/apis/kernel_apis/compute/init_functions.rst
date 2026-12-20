any_init
========

Most compute API calls have an `*_init` paired API call (for example `exp_tile_init` and `exp_tile`).
Invoking this `*_init` API configures the compute unit for execution of the subsequent paired call.

Compute Kernel API Ordering Rules & State Protocol
--------------------------------------------------

Compute kernels drive the unpacker, math engine (FPU/SFPU) and packer of each Tensix core through the compute kernel API (`tt_metal/hw/inc/api/compute/`), which wraps the LLK API (`tt_metal/hw/ckernels/<arch>/metal/llk_api/`). That API is stateful. 

### Core Rules

1. **Preceding Init:** Most operations only work after a matching initialisation call has configured the hardware (e.g., `add_tiles_init` before `add_tiles`, `mm_init` before `matmul_tiles`, SFPU `*_tile_init` before SFPU operation).
2. **Uninit Requirement:** Curated sets of operations (such as `tilize_block`, `untilize_block`, etc.) require matching uninit calls (`tilize_uninit` / `untilize_uninit`) around blocks.
3. **Reconfig Sequencing:** `reconfig_data_format` / `pack_reconfig_data_format` are required whenever operand formats change.
4. **Intervening Inits:** An init for a different operation between an init and its operation violates sequence rules.
5. **Deprecated APIs:** Deprecated init APIs are tracked against `.github/deprecations.json`.

Static verification ensures these rules are checked at compile-time across all threads (UNPACK, MATH, PACK) without requiring target hardware execution.
