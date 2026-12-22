# Quasar Uplift — Field Notes (extension of the Metal 2.0 op-porting recipe)

**Audience:** engineers driving AI coding agents to get an already-Metal-2.0 op running correctly on the **Quasar** (Gen2) emulator, while keeping it green on **Wormhole (WH)** and **Blackhole (BH)** (Gen1).

> ⚠️ **This recipe makes the agent edit your op's real source files in place.** It is *not* read-only. A GREEN, already-M2 op yields only a `QUASAR_UPLIFT_REPORT.md`; an op that actually needs an uplift gets **in-place edits to its kernels/factories** (plus the report). Protect yourself with **git, not caution about editing** — the workflow (from `READ_ME_FIRST.md`) is: **work on a fresh branch** (never commit directly to `main` or the recipe branch), **one op per workspace**, leave the report **uncommitted for review**, then **review the diff + report and run BH/WH parity + Quasar tests before merging** (delete the report first). If you only want an assessment, ask the agent to run the **audit** and produce the report *without* applying changes.

**This document is an extension, not a standalone recipe.** The authoritative Metal 2.0 API op-porting process lives on branch `akertesz/op-porting-recipe`, under `docs/source/tt-metalium/tt_metal/apis/host_apis/metal_2.0/`:
- Orientation (humans): `human/READ_ME_FIRST.md`, `human/intro_to_metal_2.0.md`
- Metal 2.0 pre-port audit: `ai/audit/metal2_audit.md` → `METAL2_PREPORT_AUDIT.md` (GREEN/RED) + `METAL2_PORT_BRIEF.md`
- Basic Metal 2.0 port: `ai/port/metal2_port.md`
- Post-port style: `ai/post_port/style/sync_free_dfbs.md` (sync-free DFBs → `Scratchpad`/`LocalTensorAccessor`)
- Post-port semantic: `ai/post_port/semantic/{dm_self_loop_dfbs,gen2_hardware_configs}.md`
- **Quasar-uplift gate:** `ai/audit/quasar_audit.md` — a young scaffold that literally says *"more checks land here."* **This document is that extension** — the field-tested Gen2 gotchas the uplift hits, feeding back into that audit.
- Shared: `ai/shared/{migration_guide,port_patterns,ttnn_factory}.md`

**Two hard rules inherited from the canonical recipe — do not violate them:**
1. **Port/uplift the op IN PLACE — in its existing directory and namespace, in the mainline (`main`) code path** (i.e. the production op, reached via a reviewed PR — *not* a direct commit to `main`, and *not* the `experimental/quasar/` fork). Do **not** copy the op into `ttnn/cpp/ttnn/operations/experimental/quasar/`, and do **not** invent a `ttnn::prim::qsr` / `::experimental::quasar::` namespace. Those `experimental/quasar/*` ops are **deliberately hacky, non-production copies** made to unblock early bring-up; `metal2_port.md` forbids citing, forking, or copying anything from that tree. This doc distills their *lessons* — never their structure.
2. **A Metal 2.0 port makes no functional change.** The Quasar uplift adds only Gen2-specific fixes, each `#ifdef ARCH_QUASAR`-guarded (or behaviorally identical) so **WH/BH take the original path unchanged.** Prove it with the control tests in §9.

**Where this fits in the flow:** Gen1 Metal 2.0 audit → in-place Metal 2.0 port → post-port style fixups → **Quasar-uplift audit (`quasar_audit.md`)** → **Quasar uplift (this doc)**. If the op is already Metal 2.0 on Gen1, you start at the Quasar-uplift audit — and the uplift is often a no-op (see §2).

---

## 1. Workflow (per op)

The base Metal 2.0 port is the canonical recipe's job; follow `metal2_port.md`. What this doc adds is the **Quasar-uplift pass** that runs after it, **in place**:

1. **Confirm the Gen1 Metal 2.0 port is done and green on WH/BH.** The uplift assumes an in-place Metal 2.0 op: the factory is `create_program_artifacts` → `ProgramArtifacts` with `dfb::`/`args::`/`tensor::`/`scratch::` bindings, **and the kernels use the device-2.0 kernel APIs** — `#include "api/dataflow/*"` / `"api/compute/*"` (`Noc`, `DataflowBuffer`, the compute API, `TensorAccessor`, `get_entry_size()`), **not** the legacy device APIs (`dataflow_api.h`, `circular_buffer.h`, `cb_*`, `noc_async_*` free functions, `get_local_cb_interface`). A kernel still on the legacy device API — even if the factory looks M2 — is not ported; stop and run the Metal 2.0 port first.
2. **Run the Quasar-uplift audit** (`ai/audit/quasar_audit.md`): device-side CB/DFB redesign debt, non-zero-init semaphores, and the growing list of Gen1-legal-but-Gen2-unsupported constructs — plus everything in §7–§12 here.
3. **Build BH → WH → Quasar.** BH/WH must stay unchanged (parity check). Fix Quasar build skew reactively (§8.1).
4. **Bring up on Quasar**, chasing runtime issues (§8.2–§8.5) with the tooling in §9. Apply fixes **in place**, each `ARCH_QUASAR`-guarded.
5. **Guard, don't fork.** Any Quasar fix that would change WH/BH goes behind `ARCH_QUASAR`; a shared kernel that can't convert with its peers gets a `_metal2` fork *alongside the original* (the only sanctioned out-of-op write — see `metal2_port.md` "Porting a shared kernel"), never a copy into `experimental/quasar/`.
6. **Write `QUASAR_UPLIFT_REPORT.md`** (below) and check the **RED-stop conditions**; then §10 for the done checklist.

### Deliverable: `QUASAR_UPLIFT_REPORT.md`

Write it in the op directory, leave it uncommitted for review, and delete it before merge (matching the canonical `METAL2_*` reports). It must state:
- **Status: GREEN or RED** (see below). A "no changes needed" GREEN is a valid, common result for an already-Metal-2.0 op — say so plainly; **do not manufacture changes**.
- **Every file changed**, each with a one-line reason. (The op's namespace and directory never change — flag it loudly if anything tempted you to move or rename.)
- **Which §7–§8 gotchas applied**, and which you considered but did not need (and why — e.g. "no device run yet, so applied only reactively").
- **Deferred / follow-up items**: missing-feature flags for the runtime/LLK team (with the exact symptom), anything that belongs in a separate PR.
- **Parity claim**: confirmation that WH/BH keep the original path (every Quasar change guarded).

### RED status — STOP the uplift and report (do not force it through)

Any one of these means the op is not ready for an in-place Quasar uplift right now. **A RED result is a *success* of the audit — it stops a bad port.** Record the reason in the report and stop:
- **Not Metal 2.0 on Gen1 yet** — factory still `create_descriptor`/`ProgramDescriptor`. Do the Metal 2.0 port first (`ai/port/metal2_port.md`); this doc starts from an already-M2 op.
- **A required capability is missing from the sanctioned Quasar API** — e.g. the DFB ring-rewind `evil_set_*` is Gen1-only (§7). Flag the missing feature; do **not** hand-roll an op-level interface.
- **A construct needs an owner decision** — a non-zero-init semaphore dependency; a DM self-loop / CB redesign the op leans on; an open HW bug on the op's path (e.g. block-sharded fused conv `0x19`).
- **The only apparent fix changes WH/BH un-guarded**, or would require copying into `experimental/quasar/` or a special namespace — both forbidden. Stop rather than do either.
- **An LLK the op needs is a stub / unported** — hand to the LLK team.

---

## 2. In place, no special namespace (and the "already-M2 → often a no-op" reality)

> **The whole point of this reframe:** the uplift edits the op **where it already lives** — `ttnn/cpp/ttnn/operations/<family>/<op>/` — with the op's **existing namespace**. No `experimental/quasar/` clone, no `::qsr`. This matches the device-2.0 / host-2.0 / Metal-2.0 API ports, which all land in place on `main`.

- **If the op is already Metal 2.0 on Gen1, the Quasar uplift is often a no-op.** Run the Quasar-uplift audit; if it's clean, the op may build and pass on Quasar with zero changes, or need only one or two `ARCH_QUASAR` guards. The §7–§8 fixes are **reactive** — apply one only when its symptom actually fires, never pre-emptively.
- **What the uplift may touch (in place):** an `#ifdef ARCH_QUASAR` guard around a Gen1-only construct; a Gen2 `hw_config` variant (`gen2_hardware_configs.md`); a sync-free/self-loop DFB converted to `Scratchpad`/`LocalTensorAccessor` (`sync_free_dfbs.md` / `dm_self_loop_dfbs.md`); removal of a non-zero-init semaphore dependency (`quasar_audit.md`).
- **Shared kernels** bound by factories that don't all convert together: create/reuse a `_metal2` fork **beside the original** + a pointer comment in the legacy file (per `metal2_port.md`). This is the *only* write outside the op's directory the recipe sanctions.
- **Do not import anything from `experimental/quasar/`** — not a name, not a construct, not as "evidence it's portable." Those copies carry idioms this recipe forbids (stale `circular_buffer.h` includes, `cb_*` naming, pre-settled hw-config shapes). If you land in one, close it and re-derive from the canonical recipe.

---

## 3. Mental model of the Metal 2.0 runtime (recap)

| Legacy concept | Metal 2.0 |
|---|---|
| `create_descriptor` → `ProgramDescriptor` | `create_program_artifacts` → `ProgramArtifacts` |
| CB index `tt::CBIndex::c_0` | named **DFB** `dfb::in0` + `DataflowBuffer` object |
| buffer-address RTA + `TensorAccessorArgs<N>()` | bound **tensor parameter** `tensor::src` + `TensorAccessor(tensor::src)` |
| positional `get_arg_val<uint32_t>(i)` | named `get_arg(args::name)` |
| sync-free / DM self-loop scratch CB | **Scratchpad** / **LocalTensorAccessor** (Gen1 self-loop is legal; **Gen2 rejects a DM self-loop** — an uplift item, see §6) |
| kernel `opt_level` (absent → O2 DM / O3 compute) | `KernelSpec::compiler_options.opt_level` — **carry the resolved legacy value verbatim** (§4) |

Tokens (`dfb::`, `args::`, `tensor::`, `scratch::`) come from the `KernelSpec` bindings via `#include "experimental/kernel_args.h"`. This is all base-recipe material — see `metal2_port.md` / `migration_guide.md`.

---

## 4. Host-factory settings that bite on the uplift

Full factory reference is in `metal2_port.md`; below are the settings most likely to differ or break during a Quasar uplift.

- **`opt_level` is a base-port concern, not an uplift edit.** Its resolution rule (absent → O2 on DM / O3 on compute; explicit values, even `Os`/`O0`, carried verbatim and never "corrected") belongs to the base Metal 2.0 port — see `metal2_port.md` "Compiler options". The uplift does **not** change `opt_level`. If you notice the base port set the wrong level (e.g. a compute kernel left the field absent so it defaulted below the legacy O3), flag it *to the base port* — don't fix it here. Wrong `opt_level` compiles and passes tests but silently shifts perf/precision.
- **Hardware config: carry values, not names.** `hw_config` is `to_compute_hardware_config(arch, compute_kernel_config)` (compute) / `create_*_datamovement_config(arch)` (DM). Fields were renamed for clarity — carry the legacy op's *resolved* values across, diff before/after. Adding the Gen2 variant is the `gen2_hardware_configs.md` post-port pass.
- **`unpack_modes` required for Float32 DFB consumers when `enable_32_bit_dest = true`.** Every Float32-formatted DFB a compute kernel consumes needs an explicit `unpack_modes` entry (legacy `Default` → `UnpackMode::UnpackToSrc`; legacy `UnpackToDestFp32` → `UnpackMode::UnpackToDest`). Symptom: spec-validator fails at build naming the FP32 DFB. (`migration_guide.md` → `unpack_modes`.)
- **Do NOT set `disable_dfb_implicit_sync_for_all` / `disable_implicit_sync_for`.** See §7 — implicit sync is the Gen2 default and disabling it is currently **not an option**.
- **Every DFB needs a valid `data_format_metadata`** — `Invalid` throws in `tile_size()`. Quasar has **Int32, not UInt32** (and no uint16) — see §7.
- **Designated-initializer field order** must match `KernelSpec` declaration order or `-Werror=reorder-init-list` fires.

---

## 5. Kernel-side recap

Base transformations (CB index → `dfb::`, positional arg → `get_arg(args::…)`, address-RTA + `TensorAccessorArgs` → `TensorAccessor(tensor::…)`) are the canonical port's job. The one Quasar-specific kernel rule worth repeating:

> **Use `DataflowBuffer::get_entry_size()`, never `get_local_cb_interface().fifo_page_size`.** On Quasar `fifo_page_size` is **stale**; reading it is a top cause of value-inflation / wrong-output bugs (§8.3).

NoC: `Noc noc; noc.async_write(cb, s, nbytes, {.offset_bytes=..}, {.page_id=.., .offset_bytes=..}); noc.async_write_barrier();` — and see §11 for the Gen2 NoC/multicast constraints.

---

## 6. Scratchpad, self-loop & borrowed DFBs (mostly canonical now)

`Scratchpad` / `LocalTensorAccessor` conversion is a **canonical post-port pass** — follow `sync_free_dfbs.md` (style) and `dm_self_loop_dfbs.md` (semantic). The Quasar-relevant facts:

- **A DM self-loop DFB is legal on Gen1 but rejected on Gen2.** Converting sync-free / DM self-loop CBs to `Scratchpad` (a node-local L1 page, no producer/consumer credits) or `LocalTensorAccessor` is the uplift fix. A *compute* self-loop is fine on both — **but it must still pop everything it pushes**, because the framework's end-of-kernel `finish()` drains it (§7). **To classify:** read every binding kernel's `dfb_bindings` for that DFB — one kernel bound *both* `PRODUCER` and `CONSUMER` is a self-loop (compute → leave it; **DM → the Gen2 fix**); two distinct kernels is a normal FIFO. `sync_free_dfbs.md` is explicit: a self-loop is **not** the same as sync-free, and the pointer getters don't tell you which (conv2d's `ACT_TILIZED` is sync-free height-sharded, a real FIFO otherwise).
- **Borrowed-memory DFBs** (`DataflowBufferSpec::borrowed_from = <TensorParameter>`) overlay a resident shard; the backing L1 resolves at runtime. Real capacity = per-shard bytes / entry_size; over-pushing asserts in `dataflow_buffer.inl`.
- **NoC transfers from a core to itself (src core == dst core).** A plain self-loopback read or write with **non-overlapping** source and destination ranges (`noc.async_read(self_ep, dfb, …)`, the WH/BH idiom) **works on Quasar** — pool, halo gather and binary_ng rely on it on the emulator (#62730). The old `can_post` spin / dropped read was a craq-sim bug; do **not** add a RISC-copy workaround for it. Two self-transfer shapes are genuinely broken on the hardware (tt-sim aborts on both):
  - **Overlapping source and destination ranges** in the same L1 (e.g. relocating data within one buffer) — the result is unpredictable.
  - **A multicast whose rectangle is the sender alone** (e.g. a "mcast to all cores" that degenerates to one core) — never delivered or acknowledged unless the source is included **and** path reserve is disabled; otherwise the request stays outstanding and the sender hangs.

  For those, use `kernel_helper_functions/local_l1_copy.hpp` (Quasar-only, fenced RISC L1→L1 copy), as layernorm (overlapping relocation) and DRAM-sharded matmul (`cores == 1` multicast / write-back to itself, #58912) do.

---

## 7. Quasar programming quirks (must-know)

- **The framework calls `finish()` on EVERY DFB at kernel end (#57646) — every DFB's API calls MUST be balanced.** You do not call it and cannot opt out. `finish()` (`dataflow_buffer.inl` `finish_impl`, waypoint **`AAW`**) blocks until the DFB is drained: on DM it spins until every posted entry has been acked by the consumer (`read_acked == read_posted`); on TRISC unpack/pack it spins until the tile counter is empty (`posted == 0`). So any entry left un-popped at kernel exit is a **hang at end of kernel**, even if all the work completed and the output is correct. WH/BH have no such drain, so imbalances that were harmless there are common in ported kernels (an audit of the resnet50 / llama32_1b / qwen3_vl / yolo op paths found ~16 exercised + ~50 latent). The rules, per DFB:
  - **Within a kernel:** total `reserve_back` == total `push_back`, and total `wait_front` == total `pop_front`, on **every** path — check `#if`/`if constexpr` branches, early `return`/`continue`, idle/no-work cores, and the last iteration of reserve-ahead loops (e.g. `reader_pool_2d` `is_large_kernel` reserves `M+1` for `M` pushes). A dangling `reserve_back` posts nothing so it does not hang the current `finish()`, but it is still an imbalance — fix it.
  - **Across kernels:** entries pushed by the producer(s) == entries popped by the consumer(s), for every core and config the factory creates (tail cores, padding tiles, `round_up(Wt, blk)` vs `Wt`, partial last shard, per-core work counts that differ between reader and compute RTAs).
  - **Typical offenders (all seen in-tree):**
    - **Persistent tiles that are `wait_front`'ed and read for the whole kernel but never popped:** scaler, bias, eps, mask, identity tiles. Pop them once at the end of the kernel.
    - **Self-loop / borrowed output DFBs that are pushed but never popped**, where one kernel is both producer and consumer, typically a borrowed output shard with no writer. This applies to compute self-loops too: legal is not the same as drained. Wait and pop after the push, or bind a credit-only drain (`drain_out_metal2.cpp`).
    - **Writers that do `#ifdef OUT_SHARDED cb_out.wait_front(n)` with no `pop_front`.**
    - **Producers that push one-shot "config" pages that nobody consumes:** `pad_val`, sampling `k`/`p`, CCL packet headers. Use a `Scratchpad` instead.
  - **Compute-side drains still obey TEN-4746:** a bare `wait_front`→`pop_front` added only to balance a DFB needs `dummy_unpack(<dfb_id>)` between them (see the bare-pair bullet below).

- **`disable_dfb_implicit_sync_for_all` / `disable_implicit_sync_for` is NOT an option right now.** Implicit sync (the runtime handling FIFO sync via ISR when you pass a DFB straight to `Noc::async_read`/`async_write`) is the **Gen2 default**. Earlier bring-up disabled it wholesale to dodge a tile-counter **double-count** bug; that was never meant for a general port, and the underlying bug(s) should now be fixed. **Do not disable implicit sync.** If you still see a double-count / credit stall (§8.2), treat it as a regression to **report to the runtime team** — implicit sync is a **runtime-owned** mechanism (the ISR/tile-counter handling), so any implicit-sync bug is a runtime issue, **not an LLK one**. Do not paper over it by disabling, and do not route it to the LLK team.
- **`compute_kernel_hw_startup(...)` exactly ONCE** at `main()` start. A per-block `hw_configure` corrupts engine state. Init state is in flux: not all inits are *short* yet, and you usually can't tell short vs long by name (only names containing `short` are guaranteed); a `hw_startup` left mid-kernel (e.g. by search-and-replace) is worse on Quasar than WH/BH — keep it at `main()` start only.
- **Re-init on every DFB-id change — buffer descriptors (BFDs) live in the init, not `hw_configure`.** Since `0cf2018` (#52762, "Allocate buffer descriptors during operation initialization"), BFD programming was moved **out of `hw_configure` and into the `llk_*_init` functions**, and **BFD ids are decoupled from DFB ids**: each init allocates a BFD id from a per-TRISC bump-and-wrap partition (`llk_bfd_alloc.h` — TRISC0/unpack 0–15, TRISC2/pack 16–23, TRISC3/isolate-SFPU 24–31; TRISC1/math uses none), programs the table entry, and bakes the id into the MOP; execute calls reference it implicitly until the next init on that resource. `hw_configure` now programs **only the src-register data format** (raw formats, no `tdma_descriptor_t`). Practical consequences: (a) if a kernel switches the DFB it operates on, **re-run the relevant `*_init`** (that's what re-programs the BFD); (b) a fixed init count per execute burns a BFD id each time — the standard "re-init before re-execute" wrap contract applies; (c) when you must reprogram a specific operand's BFD, target the **allocated BFD id** (`bfd_current<Resource>()`), *not* the DFB/operand id (they now differ). See DataflowBuffer.md §C for the full model.
- **An `*_init` is required before EVERY execute — including re-using the SAME op on DIFFERENT DFB ids.** This is the most common way a WH/BH kernel silently breaks on Quasar. On WH/BH a `reconfig_data_format` between two uses of the same op is enough; on Quasar it is **not** (reconfig updates formats only, not the BFD/MOP baked into the init). You must re-call the init after switching operands, even though it's the same op:
  ```
  // WH/BH — init once, reconfig between:
  mm_block_init(in0, in1);            matmul_block(...);
  reconfig_data_format(in2, in3);     matmul_block(...);        // OK on WH/BH
  // Quasar — MUST re-init after the reconfig (same op, new DFB ids):
  mm_block_init(in0, in1);            matmul_block(...);
  reconfig_data_format(in2, in3);     mm_block_init(in2, in3);  matmul_block(...);   // required
  ```
  Skipping the re-init makes the execute read the OLD operands' buffer descriptor (wrong data / `0x19`). Same root as the bullet above (BFDs live in the init); spelled out because "same op, so no re-init needed" is a reflex that holds on WH/BH and fails on Quasar. Applies to every op — matmul, tilize, copy, reduce, eltwise — whenever the DFB ids it operates on change.
- **`pack_reconfig_data_format` is gasket-only on Quasar — the pack L1 DEST is baked at `pack_init`, so re-`pack_init` after retargeting the packer to a new output DFB.** This is the **PACK-side** specialization of the re-init rule above, and it's easy to miss because WH/BH don't need it. On WH/BH a `pack_reconfig_data_format(new_out)` is enough to point the packer at a new output DFB. On Quasar `pack_reconfig_data_format` updates **only the format gasket**; the packer's L1 destination (BFD) was baked by the last `pack_init`, so after any `pack_reconfig` that retargets the packer to a **NEW output DFB** you MUST call `pack_init(new_out)` again — otherwise `pack_tile` keeps writing the **OLD** ring → **hang / all-zero / PCC≈0**. Add `#ifdef ARCH_QUASAR pack_init(new_out); #endif` after each such `pack_reconfig_data_format`. (Issue #58488; hit in matmul's final-K-block → `out_cb` retarget and in the sharded LayerNorm compute kernels, which `pack_reconfig` between the input/scratch and the output DFB.)
- **Never alias `matmul_partials` onto the output CB on Quasar (`partials_cb_uses_output` = true is a WH/BH-only pattern — do NOT port it).** On WH/BH the one-block partials scratch is placed at an **offset** into the several-block output (metal1.0 `CBInfo::address_offset` puts it on the *last* block, so it never overlaps a finalized block). The Metal-2.0 borrowed-DFB API (`DataflowBufferSpec::borrowed_from`) has **no offset field** — the borrowed view lands at **offset 0 (the FRONT)** of the output, so the partials scratch **clobbers finalized output block 0** the instant a multi-block output advances to block 1 → corruption / deadlock on multi-block height- and block-sharded convs (and it *looks* like a compute bug). **Give `matmul_partials` its own L1 DFB on Quasar** — gate the flag `... && !arch_is_quasar`; the kernel's existing `!partials_cb_uses_output` path (rewind the dedicated ring) then does the right thing. Costs one output-block of L1/core, which a larger grid absorbs. This is a general rule: **a WH/BH borrow that relies on an address offset cannot be ported as-is to a Metal-2.0 borrowed DFB — the offset is gone, so either give it a private DFB or flag the missing offset mechanism for the runtime team (§7 "don't invent Quasar-only interfaces").**
- **Audit EVERY compute kernel for bare DFB `wait_front`→`pop_front` and `reserve_back`→`push_back` pairs (TEN-4746 / #48552) — this is a mandatory port check, not an occasional bug.** On Quasar the TDMA engines do **not** order a `POP_TILES`/`PUSH_TILES` after the `WAIT_TILES`/`WAIT_FREE` it follows unless a **real `UNPACR`/`PACR`** is issued between them. WH/BH have no such requirement, so this idiom is common in kernels ported from them (a codebase audit found **35 bare compute pairs** across matmul / sdpa / conv).
  - **Insufficient (do NOT rely on):** nothing; `NOP`/`TTI_NOP`/`asm nop`; DPRINT/WAYPOINT; `tile_regs_acquire/commit/wait/release` alone; `reconfig_data_format*` / `copy_init` / any `*_init` (config only); cfg or semaphore ops; `read_tile_value` (a plain L1 load + mailbox broadcast, no `UNPACR`).
  - **Counts as ordering work (real UNPACR/PACR):** `copy_tile`, `copy_block`, `matmul_block`, `tilize_block`/`fast_tilize_block`, `untilize_block`, `pack_tile`, `pack_block`, `reduce_tile`, `add/mul/sub_tiles*`, any `*_tiles_bcast*`, `transpose_wh_tile`, or any compute API that unpacks an operand / packs a result.
  - **Check THREE shapes — control flow, not textual adjacency:** (1) **BARE** (nothing between); (2) **CONFIG-ONLY** (only init/reconfig between — still a bug); (3) **GUARDED-PATH** (the common path is ordered but an `if`/`else`/early `continue`/`return`/`break` bypasses the ordering work — *this is how the conv2d instance hid for months*). Also watch `MATH()`/`PACK()`/`UNPACK()` guards: the wait/pop is usually unguarded (all three threads run it) while the interposed work may sit inside a guard that excludes the thread that matters.
  - **Fix (assuming `rtawfik/quasar-dummy-unpack` / PR #54948 is merged): use `dummy_unpack(<dfb_id>)`** between the wait and the pop — an `UNPACR_NOP` that reads nothing, so **no reconfig, no re-init, no DEST traffic**, and it disarms the TEN-4746 tile-counter guard (`LLK_TDMA_GUARD_NOTE_TDMA`). This **replaces** the older `copy_tile` drain idiom (`reconfig_data_format_srca` + `copy_init` + `tile_regs_*` + `copy_tile` + restore-`reconfig`/`*_init`); once #54948 is in, collapse those blocks to a single `dummy_unpack(<cb>);` and delete the scaffolding. If #54948 is **not** yet merged, use the `copy_tile` idiom and remember its trailing restore (`copy_init` clobbers the next op's MOP).
  - **⚠️ CAVEAT — `reserve_back`→`push_back` (PACK side) likely still needs the `copy_tile`, NOT `dummy_unpack`.** `dummy_unpack` issues an **`UNPACR`**, which orders the **unpack** side (`wait_front`→`pop_front`). The **pack** side needs a **`PACR`** — an `UNPACR_NOP` does not order it. So `reserve_back`→`push_back` pairs still need a **real pack** between them (`pack_tile`/`pack_block`, or the `copy_tile`→pack idiom). **Confirm the pack-side ordering primitive with the LLK team** before relying on `dummy_unpack` for any `reserve_back`/`push_back` pair.
  - **Scope:** this is a **compute (TRISC) kernel** hazard. **DM / dataflow kernels are out of scope** — their CB credits go through the NOC overlay tile counters (a different mechanism), so bare pairs there are standard credit idioms; leave them unless the LLK team says otherwise. **Pure signalling / credit-only buffers** (a DFB carrying no tile data, e.g. a `sync_buf`) are an open question — a zero-data credit exchange may not need a real TDMA at all; settle with the LLK team rather than mechanically applying the idiom.
- **Tilize needs pack config before `tilize_in`** — `tilize_init` omits pack `hw_configure`/init/dest_init → stale BD base → `PACR0_TILE_INC`. Do pack `hw_configure + init + dest_init` first. It also needs `llk_math_pack_sync_init` before it, or it inherits matmul's stale MATH_PACK phase (`0x19`).
- **No wide-tilize chunking / no DEST wrap.** SyncHalf DEST is a 2-bank ping-pong that never wraps; a single continuous loop is correct — manual chunking + re-init *causes* `0x19`.
- **Quasar has Int32, no uint16/uint32** device format. If a kernel has a uint16/uint32-specific code path, `#ifdef ARCH_QUASAR` it out; an op that merely *forwards* a `DataType` (no format branch of its own — e.g. typecast) has nothing to guard, and the limitation then lives at the format/LLK layer — flag it rather than editing the op. **RM shard width must be 16-byte aligned** (bf16 ⇒ multiple of 8 elements); validate it and round output widths up.
  - **There is no real uint32 *store* mode.** An op that must **emit uint32 values** (e.g. `typecast`→UINT32/UINT16) should **`TT_FATAL`-reject on Quasar** with "cast to INT32 instead" — do **not** try to reinterpret the output DFB as `RawUInt32`, which produces **wrong values** (all-zero / bit-garbage). The exception is a DFB whose contents are **indices, not arithmetic** (e.g. `argmax`'s output): there the factory *can* remap the index DFB `UInt32 → RawUInt32` (the tensor dtype stays `UINT32`), because the bits are copied, never computed on.
- **`-inf` produces `NaN` from `exp` on Quasar where WH/BH don't — use a large finite negative for softmax masks.** In flash-attention / online-softmax, a row fully masked across an entire K chunk has running max `m = -inf`, so the kernel computes `exp(m_ij - m) = exp(-inf - (-inf)) = exp(NaN)`, which **Quasar's FPU propagates as `NaN`** (WH/BH's FPU yields a benign value, not NaN). One NaN poisons the whole softmax row. **Fix: on Quasar fill generated attention masks (sliding-window, block-diagonal/windowed, causal) with a large *finite* negative (`~ -1e9`, bf16 `0xCE6E`) instead of true `-inf` (bf16 `0xFF80`)**, `#ifdef ARCH_QUASAR`. The large negative gives `exp(≈0)` garbage for the fully-masked chunk, which the next chunk's online-softmax rescale `exp(scale·(m_old − m_new))` zeroes out — valid as long as the row has at least one allowed key in some processed chunk. (From the `sdpa` attention-sink port: `.../experimental/quasar/transformer/sdpa/.../dataflow/dataflow_common.hpp`, `quasar_mask_neg_bf16`.) **General rule: any kernel that leans on `-inf` / `NaN` arithmetic semantics must be re-verified on Quasar — its FPU/SFPU NaN behavior diverges from WH/BH.**
- **Non-zero-init semaphores don't port to Quasar** — a semaphore created with a non-zero initial value is WH/BH-only (slated for deprecation). Remove the dependency (op-owner change). (`quasar_audit.md` check 2.)
- **DPRINT-on changes timing** and can mask/expose HW races — see §8 and §9.
- **NoC / multicast differs** — no independent NOC0/NOC1, top-left-only mcast, degenerate-grid clamps: see §11.
- **Don't invent Quasar-only device interfaces.** If a sanctioned Metal 2.0 DFB/kernel API is missing on Quasar (e.g. the ring-rewind `evil_set_read_ptr`/`evil_set_write_ptr` is `#ifndef ARCH_QUASAR`, so absent on Gen2), **flag it as a missing-feature for the runtime team** rather than hand-rolling an op-level equivalent (e.g. poking `g_dfb_interface` with bespoke `SNAPSHOT`/`RESTORE` macros). A hand-rolled device interface is exactly the kind of thing reviewers reject; the fix belongs in the DFB API so both archs share one whitelisted mechanism. (This is a `quasar_audit.md`-style "missing Metal 2.0 feature" blocker.)

---

## 8. Known pitfalls & fixes (grep the symptom signatures)

> Signatures are kept verbatim (`0x19`, `0x10000`, `PACR0_TILE_INC`, …) so you can grep the tt-metal / tt-llk source for them. The Fix column is the one-line action.

### 8.1 Build / JIT errors
| Symptom | Root cause | Fix |
|---|---|---|
| DM kernel build fails including `common.hpp` (ckernel symbols) | shared data_movement `common.hpp` pulls compute-only ckernel into DM TU | `#if !ARCH_QUASAR` guard + `uintptr_t` casts (~20 DM kernels) |
| `'REDUCE_OP' was not declared` `-Wtemplate-body` compiling **plain tilize** | `llk_unpack_tilizeA_B_init` uses `REDUCE_OP` (a `-D` macro) as a free non-dependent name; plain tilize TU doesn't define it | `#ifdef REDUCE_OP … #endif` guard (now in `main`) |
| `-Werror=narrowing` in matmul CCL reader header | `hetergeneous_data_structs.hpp:191` | `static_cast<>` |
| `-Werror=int-to-pointer-cast` on `(void*)(uint32_t)` L1 address | Quasar pointers are 64-bit; a bare int→ptr cast is rejected | cast through `uintptr_t`: `(void*)(uintptr_t)addr` |
| matmul factory fails: `blank.cpp` missing | Metal2 tree lacks the trivial noop kernels | create `matmul/device/kernels/{dataflow,compute}/blank.cpp`; repoint `NOOP_*_KERNEL_PATH` |
| `log_debug` many-arg build fail (`TT_LOG_FOR_EACH_AGAIN`) | old tt-logger caps macro args | keep `log_debug` ≤ 12 args |
| `R_RISCV_HI20 has no matching LO12` at load (source uses `%` and `/`) | tt-2xx crt0 emits two `lui %hi` for `__tdata_lma`; relaxation sinks the 2nd, XIPify orphans it | pin once with `asm volatile` |
| halo build: `flush_l2_cache_range` undeclared on WH/BH | it's tt-2xx (Quasar)-only (declared in `internal/tt-2xx/risc_common.h`) | `#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)` guard in `halo_gather.cpp` |
| halo: `MEM_ZEROS_BASE` undefined on Quasar | Quasar memory map lacks the WH/BH zeros region | call `noc.async_write_zeros(...)`, then `noc.write_zeros_l1_barrier()` before any other NoC write |
| reduce JIT fails: `sfpu_reduce` unresolved | `reduce_helpers_compute.inl` WH/BH-only SFPU path unguarded | `#ifndef ARCH_QUASAR` guard (3 sites) |
| `Semaphore::get_l1_addr()` is private | a kernel reads the raw semaphore L1 value | use the public `wait`/`wait_min`/`set`; drop the raw-pointer poll (it's redundant after `wait_min`) |
| arch reports `"invalid"` | `get_string_lowercase` missing QUASAR case | add the case |

### 8.2 Hangs / deadlocks
> **`disable_dfb_implicit_sync_*` is no longer the fix.** The first three rows are the historical implicit-sync **double-count** symptoms that were once worked around by disabling implicit sync. That workaround is retired (§7); the underlying bug should be fixed. If you still hit these, **report the regression** — do not disable implicit sync. Several were first seen on craq-sim, whose implicit-sync model was a stand-in until it was rewritten from the RTL (craq-sim #353, 2026-09); reproduce on the emulator or tt-sim before filing, and don't treat old craq-sim results as evidence.

| Symptom | Root cause | Fix |
|---|---|---|
| `to_layout`/reader/writer hangs, credits stall | implicit-sync tile-counter double-count (historical) | report regression; do **not** re-disable implicit sync |
| explicit CB ops + hang, 16-bit tile counter overflow | explicit push/pop **and** implicit-sync ISR both bump the counter (historical) | report regression; do **not** re-disable implicit sync |
| fold-pad hang, DFB credit stall on `cb_out0` | implicit sync double-count on the out CB (historical) | report regression; do **not** re-disable implicit sync |
| hang at **kernel end** after all work is done (waypoint **`AAW`**; output may already be correct) | framework `finish()` waiting on an **unbalanced DFB** — entries pushed but never popped, or `wait_front` without `pop_front` (persistent scaler/bias/mask tile, undrained self-loop/borrowed output, producer pushes more than consumer pops) | balance the DFB (§7 `finish()` bullet): pop persistent tiles at kernel end, drain self-loops, make producer/consumer counts match on every core/path |
| `"Not done phys cores"` s2i hang | 8-bit DFB capacity truncation | 16-bit capacity fix (in `main`) |
| unpacker traps right after `wait_front`→`pop_front` (waypoint `WFW`/`WFD`) | bare `pop_front` after `wait_front` needs a real `UNPACR` between (TEN-4746) | **`dummy_unpack(<dfb_id>)`** between wait and pop (post-#54948); pre-#54948 the `copy_tile` drain idiom. **Audit every compute kernel** for this (§7 bare-DFB-pair check, §8.5) |
| conv tilize `0x19` | `tilize_init` omits `llk_math_pack_sync_init` (stale MATH_PACK) | add `pack_sync_init` pre-tilize |
| WH/BH conv fast_tilize hang | packer never reconfigured for tilize output when `packer_l1_acc` forced false | ungate `pack_reconfig_data_format` (3 sites) |
| WH conv SFPU-relu hang (LLK_ASSERTS only) | MATH↔PACK deadlock via `are_packers_configured_correctly` | reproduce with `TT_METAL_LLK_ASSERTS` unset — the assert path itself is what deadlocks |
| compute `0x19` with early/varying-t + wait-heavy waypoint (**emulator only** — tt-sim never times out) | it's a read-response / MOP **timeout**, not a fault (slow reader) | TRISC firmware already raises `CSR_TIMEOUT_COUNT` to `0x100000` before every kernel (`tt-2xx/trisck.cc`, #53617); if it still fires, suspect a slow producer or a real hang (a hang persists at any timeout). Don't re-raise it per kernel, and never set it below the `0x10000` reset value (tt-sim rejects that) |
| block-sharded fused conv `0x19`/`0x119`, fault "moves with DPRINT latency", MATH looks stuck at "first DEST bank0 reuse" | **NOT a matmul/DEST handshake** (that was a multi-session RED HERRING). REAL cause = the 2D-mcast rectangle degenerated to `[max..min]` → sender hangs in `noc_async_write_multicast` (waypoint `NMLW`) → **starves compute** → downstream `0x19` | arch-normalize the mcast rectangle to `[min..max]` — see the ⚠️ box in **§11**. (2nd blocker after: TEN-4746 bare `mm_in0` `wait_front`→`pop_front`, waypoint `WFW/WFD` → intervening `copy_tile`, §8.2/§8.5) |
| K-spill matmul `0x10000` (wrong-Neo addr) | HW TDMA→SYNC tile-counter race | HW-team issue; interim = **DPRINT on** |
| maxpool single-core pool-reduce hang | pool-reduce DEST sync on the resnet path | serialize the reduce DEST sync; a 32-core craq-sim repro is a separate halo edge-shard artifact (evenly-sharded pool unaffected) |

### 8.3 Wrong output / PCC
| Symptom | Root cause | Fix |
|---|---|---|
| value inflation (~2×, above input max) / wrong pad | `fifo_page_size` read stale from `get_local_cb_interface` | use `DataflowBuffer::get_entry_size()` (fixed 13 sites) |
| global 7×7 avgpool = golden × **1.1504** (divisor ~42.67) | wrong reduce scalar in `pool_sum` (`generic_pools.cpp:1080`), Quasar-only | fix scalar |
| tilize PCC≈0 (batched UNP_DEST) | DEST-dvalid CTRL masks never armed on tt-metal path | `set_up_dest_dvalid_per_thread` in `tilize_init` UTD branch |
| tilize `0x19`/PCC≈0 (compute-API) | missing per-tile FPU dvalid clear | `llk_math_set_dvalid<FPU>` per tile in `tilize_block` |
| attention/softmax output `NaN` (or wrong) where rows are fully masked | `exp(-inf − -inf) = exp(NaN)` → NaN on Quasar's FPU (WH/BH don't NaN) | fill generated softmax masks with large **finite** neg (`~-1e9`, bf16 `0xCE6E`), not `-inf` `0xFF80`; next-chunk rescale zeroes it (§7) |
| matmul / sharded-LN output all-zero / PCC≈0 after a format reconfig to the out DFB | `pack_reconfig_data_format` is gasket-only on Quasar; pack L1 DEST baked at `pack_init`, so `pack_tile` still writes the old ring | re-`pack_init(out)` after the retargeting `pack_reconfig` (§7, #58488) |
| PACK→DM PCC 0.897, stale single-buffered slot | an older simulator ignored `packer_wr_done_wait_mask` | historically a producer `TTI_STALLWAIT(PACK)` before `push_back` — but **removed on `amokan/resnet_pool`** (`8811d17`, "Remove reduce cap at 4 tiles and stallwait"): the pool tests pass without it (redundant with the `tile_regs_release` stall one line above; tt-sim honors the wr-done wait, updating the counter only after earlier PACRs have written L1). **Don't re-add it.** `TTI_STALLWAIT` is also arch-gated (Quasar takes 4 args, WH takes 2). |
| conv wrong output (in-place matmul partials, aliases output) | each K-block must re-accumulate into the same L1, so the DFB ring position needs rewinding between blocks | WH/BH: sanctioned DFB `get_*_ptr` snapshot + `evil_set_read_ptr`/`evil_set_write_ptr` restore (whitelist). Quasar: `evil_set_*` is Gen1-only (`#ifndef ARCH_QUASAR`) — **do NOT hand-roll a `g_dfb_interface` snapshot/restore in the op**; flag the missing Quasar DFB rewind API for the runtime team (§7). Scratchpad/LocalTensorAccessor do **not** apply here (the packer writes to a DFB and the buffer aliases the output tensor) |
| stale-L2-on-reused-L1-read (Quasar DM 64B cache lines) | DFB `get_read/write_ptr()` used to return **cached** L1 ranges → producer writes not visible to TRISC without a manual flush (and unaligned entries could corrupt across cache-line boundaries) | **`a00dd45` (#52769) makes DFB `get_read/write_ptr()` return UNCACHED addresses on Quasar DM.** **Do NOT simply delete the `invalidate/flush_l2_cache_range()` calls:** the uncached alias removes the need to *invalidate*, but it does **not** provide the ordering/visibility **fence** the flush did, so a bare deletion can leave **stale or reordered** L1 accesses (#52769). **Migrate each call to the `scoped_read_lock()`/`scoped_write_lock()` APIs (or another explicit fence) — this is mandatory, not a preference** (the scoped locks own the cache strategy and the fence, transparent to ops, and can change under the hood). NOC APIs still require cached addresses (private DFB NOC-trait getters cover that). Legacy: the resnet path was clean; the ~7 off-path manual-flush fixes (slice/transpose/tilize) are removable **only once migrated to a scoped lock / fence**, never by deletion alone. **tt-sim does not model DM cache contents**, so stale-cache / missing-fence bugs don't reproduce there — validate cache changes on the emulator. |
| reduce reuses a STALE kernel on a branch behind `main` | buggy default program hash | custom `compute_program_hash` folding scaler/post_mul |

### 8.4 Init / LLK correctness
| Symptom | Root cause | Fix |
|---|---|---|
| unported/stub LLKs silently used | audit found `negative_tile`, `fast_tilize`, `sfpu_reduce`, `copy_tile_to_dst_init_short_with_dt` gaps | verify each LLK is ported before relying on it |
| conv `PACR0_TILE_INC` fault | `tilize_init` leaves stale pack BD base | pack `hw_configure+init+dest_init` before `tilize_in` |
| reduce/buffer-desc validator rejects a non-pow2 or `<16` reduce `face_r_dim` (e.g. 9 from 3×3, 4 from 2×2) | the reduce srcA tile geometry doesn't match a supported LLK shape (see the face-geometry note below) | describe the reduce input as a **full 32×32 four-face** tile (`face_r_dim=16, num_faces=4`) + pad the CB page to 32 rows with the reduce identity |
| conv CB tile 2×2-face (z=4) with `face_r_dim!=16` asserts (`ckernel_trisc_common.h`) | z=4 buffer descriptor requires y_dim==16 (a full 32×32 tile) | dump `l1_addr` to confirm; a 4-face (z=4) tile MUST have `face_r_dim=16` — see the face-geometry note |
| 2D-mcast matmul `"No core at (0,1)"` on 2×1 grid | mcast corner not clamped for single-row/col | clamp +1 mcast corner when a dim has 1 core |

**Reduce / pool tile face geometry (what to set it to).** The Quasar reduce-col strided tilize (`_llk_unpack_reduce_col_tilizeA_strided_`) accepts srcA in only **two** shapes — enforce the right one in the op's `FaceGeometry`:
- a **full 32×32 four-face** tile: `face_r_dim = FACE_HEIGHT (16), num_faces = 4` → `LLK_ASSERT(total_row_dim()==32 && total_col_dim()==32)`, or
- a tiny **N×32** tile: `num_faces = 2, face_r_dim ≤ 8`.

A **4-face tile therefore MUST have `face_r_dim=16`** (2 face-rows × 16 = 32 rows) — it's the only way `z_dim=4` satisfies `validate_buffer_desc`'s `z=4 ⇒ y=16`. **For pools, always describe the input as the full 32×32 four-face tile** (`face_r_dim=16, num_faces=4`) *regardless of the pool window*, and pad the input CB page to a full 32-row tile with the reduce identity (`-inf`/`force_max_clear` for max, `0`/`clear_value_cb` + a `1/true_window` scaler for avg) — reducing the pad rows past the true window is then a no-op. **Do not** derive `face_r_dim` from the window (e.g. `pow2(min(window,16))`): that yields 16 only for windows ≥ 9 (so the resnet stem 3×3 and global-avg 7×7 happen to work) but `<16` for small windows (2×2 → 4, 3×3-partial → 9), which trips both the `z=4⇒y=16` assert and the four-face `32×32` assert — this is the "`face_r_dim=4`" pool-test failure. This is an **op-side** choice (the LLK is correctly enforcing its two supported shapes), so fix it in the factory's `FaceGeometry`, not in the LLK. *(The reduce **scaler** srcB is a Continuous 1-row descriptor `x=16,y=1,z=1`; whether a 1-row scaler or a forced full-face `y=16` scaler is required for **max** pool is an open LLK item at time of writing — coordinate with the LLK team.)*

*(If tt-sim aborts with `UnimplementedFunctionality` / `UnsupportedFunctionality` on an instruction or mode your kernel uses, that's a simulator gap: file a tt-sim ticket rather than changing the kernel. Note that there are gaps intentionally left because using this functionality would lead to potential issues on real silicon. Expect the ticket to be closed with an explanation most of the time. An `UndefinedBehavior` / `UnpredictableValue` abort, by contrast, usually names a real hardware rule the kernel breaks — e.g. a reversed multicast rectangle (§11).)*

### 8.5 More hardware bugs (field experience)
| Symptom | Root cause | Fix |
|---|---|---|
| unpacker/packer traps on `reserve_back`→`push_back` (write-side twin of `wait_front`→`pop_front`) | HW bug: a CB push/pop issued immediately after the matching reserve/wait needs an intervening TDMA op | put a **real pack** (`pack_tile`/`pack_block`, or `copy_tile`→pack) between them — the PACK side needs a **`PACR`**, so **`dummy_unpack` (UNPACR_NOP) does NOT order this pair** (confirm with LLK team); a DPRINT in between only "fixes" it as a timing hack |
| intra-tensix DFB tile-counter aliasing (candidates: GroupNorm, LayerNorm, SDPA) | DM↔tensix DFBs use tile-counter indices 0–15 and ARE remapped; intra-tensix DFBs use 16–31 and were NOT, so non-remapped HW aliases via `index % 16` | **Nothing at the op level** — the remap (all DFBs/tile counters remapped, each taking 2 indices, e.g. 16&17) is implemented in the **runtime**; op authors don't touch it. Same tile-counter family as the K-spill `0x10000`. (DataflowBuffer.md §C3 Remapper, §C7 Intra-tensix DFBs.) |

**Pool reduce tile count / pack bounds (field experience, `amokan/resnet_pool`).** The pool reduce was capped at **4 tiles per reduce** (`MAX_TILES_PER_REDUCTION=4`) because `pack_untilize_dest<N>` faulted `PACR0_TILE_INC` (`0x19`) for `N≥6` — the pack's per-tile L1 increment crossed the scratch CB descriptor's `L1_LIMIT_ADDR` (`N≤5` worked, `N≥6` faulted; seen during simulator bring-up, target not re-verified — tt-sim rejects a non-zero `L1_LIMIT_ADDR` outright, so it can't reproduce this). `8811d17` **removes that cap → up to 8 tiles per reduce**, paired with a raised `CSR_TIMEOUT_COUNT` (§8.2) so the longer reduce MOP doesn't hit the timeout. Same commit simplified the scratch-CB handoff (`reserve_back`/`push_back` once per c-block, dropping the old "reserve-once-per-stick" model) and removed the now-unneeded `in_ntiles_c` template arg from `pack_untilize_dest[_init]`.

---

## 9. Testing protocol

**Order:** BH → WH → Quasar emulator. BH/WH are the parity check that the Metal 2.0 port is a no-op refactor; a regression there means you changed behavior, not just enabled Gen2.

- **User runs all builds/tests.** Don't run or ask to run them — hand the exact command.
- **Control tests to prove WH/BH unaffected:** run the mainline op at the same geometry; if it passes and your build hangs, the LLK is fine and the bug is in your driving/plumbing.
- **Auditing without a device run?** You can't assert parity by test. Argue it structurally in the report — a zero, or fully `ARCH_QUASAR`-guarded, diff ⇒ no WH/BH behavior change — and hand the human the exact test command to run for confirmation.
- **Force JIT** when kernels change: `TT_METAL_FORCE_JIT_COMPILE=1`.
- **DPRINT:** requires `unset TT_METAL_LLK_ASSERTS` **and** the format form `DPRINT("fmt {}", args)`. DPRINT changes timing, so a "DPRINT makes it pass" result is a signal, not a fix.
- **DPRINTing DFB / tile-counter state from a *compute* kernel is role-specific — a plain `DPRINT` can fail to link.** `g_dfb_interface` (and the `ckernel::trisc::tile_counters[]` register view) are defined **only on the UNPACK and PACK TRISCs**, not MATH. A plain `DPRINT("{}", g_dfb_interface[...]...)` compiles for all three TRISC builds of the kernel and **fails to link on MATH** (`undefined reference to g_dfb_interface`). Use the role macros `DPRINT_UNPACK(...)` / `DPRINT_PACK(...)` (they expand to nothing off their TRISC, so the reference is dropped), or wrap the block in `#if defined(UCK_CHLKC_UNPACK)` / `#if defined(UCK_CHLKC_PACK)`. To read a DFB's **live** tile counter: `tc = dfb::get_counter_id(get_local_dfb_interface(dfb::x).tc_slots[0].packed_tile_counter)`, then on a TRISC `ckernel::trisc::tile_counters[tc].f.posted/.acked/.buf_capacity` (posted=live occupancy, acked=free space), or on a DM `overlay::fast_llk_intf_read_posted/read_acked(tensix, tc)`. `get_local_dfb_interface`/`g_dfb_interface` come from `api/dataflow/dataflow_buffer.h`. On Quasar **TRISC2 = PACK** (`jit_build/build.cpp`), TRISC0 = UNPACK, TRISC1 = MATH.
- **Isolate a suspect op — the physical emulator does not reset all HW state between programs.** If an op test only hangs/faults *after another op ran* in the same pytest session, suspect **inherited HW state** (tile counters, DFB credits, engine config) left by the predecessor rather than a bug in the op under test — re-run the op **by itself** to confirm. (The physical emulator does not clear Tensix tile-counter/DFB state across program boundaries or even device close/reopen, so an aborted or non-draining predecessor can poison a later, unrelated op — see §12.)
- **`LLK_ASSERTS`:** a pass with `TT_METAL_LLK_ASSERTS` unset is not proof — several hangs only assert with it *on*. Run both ways, and start with asserts **on** (the LLK team added asserts for unsupported cases: pow2-only, 32×32-tile-only, unimplemented paths).
- **Slow dispatch / per-op serialization:** `enable_fast_runtime_mode:false` = slow dispatch; add `enable_logging:true` for one-op-at-a-time. Faults under it are genuine per-op bugs.
- **Available debuggers depend on the target.** On real WH/BH: `tt-triage` `stack.txt` (`dump_callstacks.py` = per-RISC kernel stacks, authoritative for hangs; `dump_lightweight_asserts.py` = pass/fail) + `generated/watcher/watcher.log`. **On the Quasar emulator `tt-triage`, `tt-exalens`, and device-side gdb are NOT available** — use DPRINT, `log_debug()`, WATCHER, LLK + lightweight asserts, and **host-side gdb**.
- **Debug tooling can hurt on the emulator:** DPRINT/WATCHER can push a kernel over the size limit (build fails) or hang; the DPRINT ring buffer and the NoC sanitizer are unreliable there; and debug slows execution enough to more easily trip the MOP timeout (§8.2). Always run **both** with debug env on and off.
- **Per-op golden-PCC logging:** gate a numeric-fingerprint log behind an env var (e.g. `RESNET_PCC_LOG=1`) after every value-producing op to localize the first op that diverges from golden. Keep it env-gated and off by default.
- **Strip DIAG before committing:** remove `[#… DEBUG]` / `DIAG` / stray `log_*` scaffolding. Keep only (a) functional workarounds (document why) and (b) env-gated instrumentation.

---

## 10. Definition of done

- [ ] Op is uplifted **in place** in its existing directory + namespace — **nothing copied into `experimental/quasar/`, no `::qsr`**.
- [ ] Factory is `create_program_artifacts`/`ProgramArtifacts`; kernels use `dfb::`/`args::`/`tensor::`/`scratch::`; no `CBIndex::c_`, positional `get_arg_val`, or address-RTA `TensorAccessorArgs`.
- [ ] Each kernel's `opt_level` **matches the resolved legacy value** (absent → O2 DM / O3 compute; explicit values carried verbatim).
- [ ] Every DFB has a valid `data_format_metadata`; kernels read sizes via `get_entry_size()`.
- [ ] **Every DFB balanced for the framework's end-of-kernel `finish()`** (§7) — per kernel `reserve_back`==`push_back` and `wait_front`==`pop_front` on every path (incl. `#if`/constexpr branches, early returns, idle cores, last reserve-ahead iteration); across kernels pushed == popped for every core/config; persistent scaler/bias/mask/eps tiles popped at kernel end; self-loop/borrowed outputs drained.
- [ ] Sync-free / DM self-loop DFBs converted to `Scratchpad`/`LocalTensorAccessor` (per `sync_free_dfbs.md`); sharded borrows capacity-checked.
- [ ] **No `disable_dfb_implicit_sync_for_all` / `disable_implicit_sync_for`** — rely on the Gen2 implicit-sync default; any double-count is reported, not worked around.
- [ ] **No WH/BH borrow-with-offset ported as-is** — e.g. `partials_cb_uses_output` aliasing `matmul_partials` onto a several-block output. Metal-2.0 borrowed DFBs have **no address offset**, so a WH/BH offset-borrow clobbers the front block on Quasar. Give multi-block borrows a **private DFB** (`... && !arch_is_quasar`) or flag the missing offset for the runtime team (§7).
- [ ] **Every multicast rectangle arch-normalized to ascending `[min..max]` on Quasar** (§11 ⚠️ box) — checked at **each** mcast call site, especially any rectangle copied from a WH/BH factory (this is the repeat offender behind the block-sharded conv `0x19`).
- [ ] **Every op re-`*_init`ed before each execute on new DFB ids** (§7) — a `reconfig_data_format` alone is not sufficient on Quasar; the same op on different operands needs a fresh `*_init`.
- [ ] **`pack_init` re-called after any `pack_reconfig_data_format` that retargets the packer to a new output DFB** (§7, #58488) — `pack_reconfig` is gasket-only on Quasar; without the re-`pack_init` the packer writes the old ring (all-zero / PCC≈0). Guarded `ARCH_QUASAR`.
- [ ] **No reliance on `-inf`/`NaN` arithmetic** in a ported kernel without re-verifying on Quasar (§7) — softmax/attention masks that can fully-mask a row use a large finite negative (`~-1e9`) on Quasar, not true `-inf`.
- [ ] **No bare DFB `wait_front`→`pop_front` or `reserve_back`→`push_back` in any compute kernel** (TEN-4746, §7) — audited across BARE / CONFIG-ONLY / GUARDED-PATH (control-flow) shapes. Unpack pairs use `dummy_unpack(<dfb_id>)` (post-#54948); pack (`reserve/push`) pairs use a real `PACR` (`pack_tile`/`pack_block`), **not** `dummy_unpack`. DM kernels excluded (NOC-overlay counters).
- [ ] No non-zero-init semaphore dependency.
- [ ] **BH and WH pass** the op's existing test suite unchanged (no PCC/behavior/perf regression).
- [ ] Quasar builds and runs; every Quasar-specific change is `ARCH_QUASAR`-guarded so WH/BH keep the original path.
- [ ] No DIAG/debug leftovers; functional workarounds documented.
- [ ] Genuine missing core-LLK deps (not fixable inside the op) flagged for a dedicated PR, not silently bundled — feed them back into `quasar_audit.md`.
- [ ] `QUASAR_UPLIFT_REPORT.md` written with GREEN/RED status, every changed file + reason, and the WH/BH parity claim; RED-stop conditions checked.

---

## 11. NoC & multicast on Quasar

Quasar does **not** expose the independent **NOC0 / NOC1** pair WH/BH code assumes, so directional NoC tricks (reverse-direction transfers on "the other" NoC, or multicasting bottom-right → top-left) don't translate. Normalize everything to one forward direction from the top-left.

> ### ⚠️ CHECK THIS FIRST on any mcast hang — the mcast RECTANGLE must be ascending `[min..max]` on Quasar
> **This bug has bitten at least TWICE and was NOT recognized the second time — burning multiple sessions chasing a compute/DEST red herring. Whenever a Quasar op multicasts, verify the rectangle before anything else.**
>
> WH/BH swap `start`/`end` for a NOC_1 (high→low, torus) multicast. **Quasar is single-NOC / non-torus, so the rectangle MUST stay ascending regardless of NOC.** But `reader_noc`/`writer_mcast_noc` derive from `preferred_noc_for_dram_*(arch)`, which returns **NOC_1 on Quasar too** — so the inherited WH/BH swap degenerates the rectangle to `[max..min]` (e.g. `start=(1,1) end=(0,1)`, `end_x < start_x`).
>
> **Why it's mis-diagnosed:** the failure does NOT look like an mcast bug. The *sender* blocks forever inside `noc_async_write_multicast` (reader/writer DM, waypoint **`NMLW`**), the NOC sanitizer flags `multicast invalid range 1-1-0-1`, and it surfaces **downstream** as a **compute `0x19` / `0x0119` `MEM_READ_NO_RESPONSE`** (the compute is *starved* of tilized activations). The fault "moves with DPRINT latency," which reads like a compute/DEST-bank timing race — it is NOT. (This is exactly the block-sharded fused-conv `0x19` that was mis-attributed to a "MATH↔PACK DEST bank-recycle deadlock" across several sessions.)
>
> **The fix, and the porting rule:** `setup_mcast_args` (or equivalent) MUST arch-normalize on Quasar —
> `if (arch == QUASAR) return {min(sx,ex), min(sy,ey), max(sx,ex), max(sy,ey)};` — for **every** mcast call site. The Quasar matmul 2D-mcast factory already does this; the conv factory was **missed** (the fix simply wasn't propagated), which is what caused the block-sharded conv hang. **When you copy any mcast rectangle from a WH/BH factory, propagate the ascending-normalization at the same time — do not assume it's already there.**

- **Multicast originates top-left, forward.** You cannot mcast bottom-right → top-left like WH/BH. A reverse rectangle (`start > end`, the NOC1-style backward mcast) must be **swap-normalized** so `start ≤ end` on *both* corners. This is a **hardware** rule: on the emulator a reversed rectangle reaches no core and the sender hangs, and tt-sim aborts with `UndefinedBehavior`. (craq-sim silently reorders the corners, so a pass there proves nothing.) See the boxed warning above — this is the single most-repeated Quasar mcast mistake.
- **No multicast to the sender alone.** A rectangle that is just the sending core is never delivered or acknowledged unless the source is included **and** path reserve is disabled — otherwise the sender hangs. When a grid can degenerate to one core, skip the mcast and copy locally (§6).
- **Clamp the mcast corner on degenerate grids.** The emulator grid is tiny (e.g. height 2 × width 1) while much code assumes ≥ 7×8. The 2D-mcast corner `grid_start + {1,1}` names a nonexistent core on a 1-wide/1-tall grid → `No core at (0,1)`. Clamp the `+1` per dimension so it only steps into a dim spanning > 1 core (see §8.4).
- **Pad the W-dim tail, not only H.** A writer that padded only the H-dim tail left the N/W-dim tail block writing the full (unpadded) width → OOB / wrong output. Pad both tails.
- **Zero-fill via `async_write_zeros()`** — there is no `MEM_ZEROS_BASE` region on Quasar.

---

## 12. Quasar architecture background (why several of the above happen)

- **DFB credits are HW tile counters, behind a remapper.** DM↔tensix DFBs use counter indices **0–15** and are remapped; intra-tensix DFBs use **16–31**. Non-remapped HW aliases via `index % 16`, so intra-tensix counters can collide — hence the "remap all DFBs" workaround (each DFB takes 2 indices). This is the family behind the K-spill `0x10000` and the §8.5 intra-tensix aliasing.
- **Consumer allocation (arena).** Producer adds N tiles → each of C consumers sees N/C (N must be a multiple of C); a consumer's decrement hits **both** its own and the producer's counter. (Group allocation — N/4 per consumer, decrement own only — isn't used on the resnet path.)
- **Implicit sync** (Gen2): the runtime handles FIFO sync via ISR when a DFB is passed straight to `Noc::async_read`/`async_write` — the default, and (per §7) the one you should rely on. On Gen1 it's a no-op and the explicit `reserve/push` / `wait/pop` FIFO pattern remains.
- **DM caches aren't auto-coherent with L1 producers (Quasar DM cache lines are 64B).** A reused L1 slot could read stale from L2. **As of `a00dd45` (#52769) DFB `get_read/write_ptr()` return UNCACHED addresses on Quasar DM**, so kernels using them stop hand-managing L2 — but **do not just delete the manual `invalidate/flush_l2_cache_range()`**: the uncached pointer drops the *invalidate* need, not the ordering **fence**, so a bare deletion can leave stale/reordered accesses (#52769). **Replace each call with `scoped_read_lock()`/`scoped_write_lock()` (or an explicit fence) — required, not optional.** (NOC APIs can't take uncached addresses, so DFB NOC traits keep private cached getters.) This is temporary while a long-term cache strategy is settled; the older explicit-invalidate advice is superseded. (tt-sim doesn't model cache contents — check cache changes on the emulator.)
- **Distinct Quasar targets — and they differ.** The **physical Quasar emulator** is the **most accurate** target, so a `MEM_READ_NO_RESPONSE` / fault / hang there is a **real HW event**, not a modeling artifact. There are also **functional software simulators**, faster but less accurate, each with its own modeling gaps, and all of which can diverge from real HW and from one another. The current one is **tt-sim**; **craq-sim** was used for early bring-up and several historical fixes in this doc came from it (its quirks — e.g. silently accepting reversed multicast rectangles — are not HW behavior). tt-sim aborts on many real HW rule violations (`UndefinedBehavior` / `UnpredictableValue`), but does **not** model timeouts or DM cache contents, so timeout `0x19`s and stale-cache bugs only show on the emulator. Reproduce a suspected simulator artifact on a second target before concluding it's real.
- **The physical emulator does not reset all Tensix HW state between programs.** Tile counters, DFB credits, and engine config can **survive across program boundaries and even device close/reopen**. Consequence: a buggy, aborted, or non-draining predecessor op can leave HW state that **poisons a later, unrelated op** (a hang that appears only when op B runs after op A). This is why per-op tests must sometimes be run in isolation (§9), and why a kernel should leave its DFB counters balanced on exit; a program torn down mid-flight (e.g. by a host-side OOM/`TT_FATAL`) can strand a counter non-idle for whatever launches next. This may be mitigated by runtime resetting state at the start or end of execution, but that is not guaranteed for all state.

---

## 13. References

**Canonical Metal 2.0 op-porting recipe** (branch `akertesz/op-porting-recipe`): `docs/source/tt-metalium/tt_metal/apis/host_apis/metal_2.0/` — start at `human/READ_ME_FIRST.md`; Quasar-uplift gate at `ai/audit/quasar_audit.md`.

**DataflowBuffer reference (in-tree, authoritative for the DFB model):** `tt_metal/impl/dataflow_buffer/DataflowBuffer.md`. Read this before touching DFB sync. Map:
- **Part A — kernel-author guide:** what you bind, **explicit** sync (`reserve_back`/`push_back`/`wait_front`/`pop_front`) vs **implicit** sync (Quasar DM — pass a DFB straight to `Noc::async_read/write` and the runtime handles FIFO sync via ISR), choosing an access pattern, and "you do not manage hardware sync resources."
- **Part B — WH/BH credits** (Gen1 baseline).
- **Part C — Quasar deep dive:** C1 tile counters, C2 access patterns + tile-counter counts, **C3 remapper** (the 0–15 / 16–31 aliasing behind the intra-tensix bug, §8.5/§12), **C4 explicit vs implicit sync, Txn IDs, ISRs** (§7 implicit-sync default), C5 device init + constructor sync, C6 `finish()`, **C7 intra-tensix DFBs**, **C8 wait→pop TDMA hazard (TEN-4746)** (§8.2/§8.5).
- **Part D — debugging:** watcher waypoints + failure modes (pairs with §8/§9).

Several §7/§8/§12 rows here are the field-symptom view of what that doc specifies — when in doubt about DFB behavior, that doc is the source of truth.

**Tenstorrent Confluence:**
- Tensix NEO High-Level Specification — https://tenstorrent.atlassian.net/wiki/spaces/TA/pages/84508873/Tensix+NEO+High+Level+Specification
- Tensix NEO / Quasar Errata — https://tenstorrent.atlassian.net/wiki/spaces/TA/pages/1802436609/Tensix+NEO+Quasar+Errata
- Overlay Tile Counter Interrupt Protocol — https://tenstorrent.atlassian.net/wiki/spaces/TA/pages/408289306/Overlay+Tile+Counter+Interrupt+Protocol
- Quasar — Programming Quirks — https://tenstorrent.atlassian.net/wiki/spaces/LLK/pages/2316533761/Quasar+-+Programming+Quirks
- Resnet OP bring-up — https://tenstorrent.atlassian.net/wiki/spaces/LLK/pages/2608463913/Resnet+OP+bringup
- Tile Counter Remapping Block — https://tenstorrent.atlassian.net/wiki/spaces/TA/pages/1401028761/Tile+Counter+Remapping+Block
- Tensix Formats — https://tenstorrent.atlassian.net/wiki/spaces/TA/pages/237174853/Tensix+Formats

---

*Finding the fix site:* the symptom signatures above (`0x19`, `0x10000`, `face_r_dim=9`, `"Not done phys cores"`, `PACR0_TILE_INC`) are kept verbatim so you can grep the tt-metal / tt-llk source for the exact fault site and the guarding `#ifdef ARCH_QUASAR`.
