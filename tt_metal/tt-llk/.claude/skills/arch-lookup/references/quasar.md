# Quasar sources

## File names

`tt_llk_quasar/llk_lib/` uses **semantic naming** — different from WH/BH's letter-based naming:
- Unpack: `llk_unpack_unary_operand.h`, `llk_unpack_binary_operands.h`, `llk_unpack_binary_broadcast_operands.h`, `llk_unpack_matmul.h`
- Math (SFPU): `llk_math_eltwise_unary_sfpu.h`, `llk_math_eltwise_binary_sfpu.h`, `llk_math_eltwise_ternary_sfpu.h` — all include the shared base `llk_math_eltwise_sfpu_common.h`
- Math (other): `llk_math_eltwise_binary_broadcast.h`, `llk_math_matmul.h`
- Pack: `llk_pack.h`, `llk_pack_matmul.h`
- SFPU: `tt_metal/hw/ckernels/quasar/metal/llk_api/llk_sfpu/ckernel_sfpu_{op}.h`
- Unique to QSR: `llk_srcs.h` (no equivalent in WH/BH)

When searching for a concept (e.g., "binary unpack"), search by the semantic meaning, not by WH/BH file names. The library has no `llk_unpack_AB.h`: its equivalent is `llk_unpack_binary_operands.h`, and `llk_unpack_binary_broadcast_operands.h` with broadcast. The LLK API layer (`llk_api/`) keeps the WH/BH names, for example `llk_unpack_AB_api.h`.

Kernels that depend on tile geometry take `TensorShape`, defined in `common/tensor_shape.h` in the tt-llk root for all architectures.

## Confluence

The authoritative source for instruction semantics and encoding, data formats, Dest
precision, SFPU/FPU capabilities, TDMA, threading and register layout. The spaces "Tensix Neo"
and "Tensix Instruction Set Architecture" have a page per instruction, with far more detail
than `assembly.yaml`.

Key pages (fetch directly with `mcp__atlassian__getConfluencePage`):

| Page ID | Content | Use when |
|---------|---------|----------|
| `1613201604` | Tensix ISA (164 child pages, one per instruction) | Any instruction lookup — start here |
| `1170505767` | Tensix SFPU Instruction Set Architecture | SFPU per-instruction details |
| `1256423592` | Quasar SFPU Micro-Architecture Spec | SFPU pipeline, capabilities, constraints |
| `84508873` | Tensix NEO High Level Specification | General Quasar/Neo architecture overview |
| `48300268` | Microarchitecture tree root (80+ sub-pages) | Deep-dive into any uarch subsystem |
| `1612808713` | REPLAY instruction | Replay buffer for ITERATIONS loops |

Search patterns (when key pages don't cover the topic):
```
mcp__atlassian__searchConfluenceUsingCql
  cql: "space.title = \"Tensix Instruction Set Architecture\" AND text ~ \"{INSTRUCTION}\""

mcp__atlassian__searchConfluenceUsingCql
  cql: "space.title = \"Tensix Neo\" AND text ~ \"{topic}\""

mcp__atlassian__searchConfluenceUsingCql
  cql: "text ~ \"quasar {topic}\""
```

Then fetch the full page with `mcp__atlassian__getConfluencePage` to read the content and its metadata.

## Staleness check (before citing a Confluence page)

Quasar is a pre-silicon, actively-evolving architecture. Docs drift. Before using a Confluence page as a source:

1. Inspect the page metadata returned by `getConfluencePage` — look for `version.when`, `version.createdAt`, `lastModified`, or similar timestamp fields.
2. Compare the last-modified date against today's date (provided in context).
3. Classify the page:
   - **Fresh** (updated within the last ~3 months): cite normally.
   - **Aging** (3–9 months old): cite, but add the staleness disclaimer below.
   - **Stale** (>9 months old, or no visible update date): cite only if no fresher source exists, always with the disclaimer, and recommend the user verify against `assembly.yaml` or ask a HW engineer.

When a page falls into **Aging** or **Stale**, include this disclaimer verbatim in your response under the cited fact:

> ⚠️ **Staleness caveat**: This information comes from Confluence page "{page title}" last updated {date} ({N} months ago). Quasar hardware and data format specs evolve rapidly — treat this as a starting point and verify against current `assembly.yaml` / HW team before relying on it.

If you cannot determine the page's last-modified date from the MCP response, treat it as **Stale** and include the disclaimer noting the date is unknown.

## Inference from Blackhole (last resort)

Quasar and Blackhole share many SFPU instructions. If no Quasar source answers, check
`tt_llk_blackhole/instructions/assembly.yaml`. Always caveat such an answer as "Inferred from
Blackhole — verify for Quasar"; never present it as confirmed Quasar behavior.
