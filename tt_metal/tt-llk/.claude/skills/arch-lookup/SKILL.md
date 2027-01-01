---
name: arch-lookup
description: Look up Tensix architecture, instruction, or LLK implementation details on Wormhole, Blackhole and Quasar, from the right source for the question. Use for any question about Tensix hardware, ISA instructions, data formats, thread synchronization or how an LLK is implemented.
user_invocable: true
---

# /arch-lookup — Architecture Documentation Lookup

## Usage

```
/arch-lookup "How does SFPMAD work?"
/arch-lookup "How does unpack handle Float16 on Blackhole?"
/arch-lookup "What is BroadcastType?"
/arch-lookup "How do T0/T1/T2 synchronize?"
```

## Step 1: Pick the architectures

- Named in the question: answer for those, whatever kind of question it is.
- None named: cover all three. If such a question is only about ISA semantics, Wormhole and
  Blackhole are enough; say that Quasar was not checked.

## Step 2: Pick the first source (MANDATORY)

| Question Type | Examples | Required Primary Source |
|---------------|----------|-------------------------|
| **HW capability / spec** | "What formats does X support?", "How wide is the FPU?", "How many DEST rows?" | **Confluence (QSR) / DeepWiki (WH,BH) FIRST**, code second |
| **Does an instruction exist, what is its encoding** | "Does Quasar have SFPMAD?", "What SFPU instructions exist?" | **`assembly.yaml`**; enough on its own |
| **HW behavior / semantics** | "How does SFPMAD handle NaN?", "When does the pipeline stall?", "What does instruction X do in HW?" | **Confluence / DeepWiki FIRST**, code second |
| **LLK implementation** | "How is matmul implemented?", "What does llk_unpack_AB do?", "Where is X wired up?" | **Code FIRST** (`tt_llk_*/`), docs second |
| **Mixed / end-to-end** | "How is Float16 handled from unpack to pack?" | Both required — docs for HW limits, code for the software path |

**Critical distinction:** LLK code shows what is **wired up in software**. It can lag or diverge from what the **hardware actually supports**. For HW-capability / HW-behavior questions, a grep-only answer is incomplete — the authoritative source is Confluence (Quasar) or DeepWiki / tt-isa-documentation (WH, BH).

If docs and code disagree, report the conflict; do not silently prefer one. If the required
source is not reachable (no MCP server in the session), answer from local sources, and say
which part is not confirmed for that reason.

## Step 3: Look it up

Do it yourself. For a broad question over several architectures you may start one
general-purpose subagent per architecture, in parallel. Give each the user's question
verbatim, the first source from Step 2, and this file to read.

| | Wormhole | Blackhole | Quasar |
|---|---|---|---|
| tt-llk directory | `tt_llk_wormhole_b0/` | `tt_llk_blackhole/` | `tt_llk_quasar/` |
| SFPU kernels, LLK API: `tt_metal/hw/ckernels/<arch>/metal/llk_api/` | `wormhole_b0` | `blackhole` | `quasar` |
| Hardware headers: `tt_metal/hw/inc/internal/` | `tt-1xx/wormhole/` | `tt-1xx/blackhole/` | `tt-2xx/quasar/` |
| Hardware documentation | DeepWiki | DeepWiki | Confluence; **never DeepWiki** |

In each tt-llk directory: `llk_lib/` (LLKs), `common/inc/` (`ckernel_*`, `cmath_*`), and
`instructions/assembly.yaml`. SFPU kernels are `llk_sfpu/ckernel_sfpu_<op>.h`; on WH/BH,
`common/inc/sfpu/` has only shared helpers. Tests in `tests/` cover all architectures.

- **For Quasar, first read [references/quasar.md](references/quasar.md)**: file names differ
  from WH/BH, and it lists the Confluence pages and the staleness check.
- **DeepWiki (WH, BH):** `mcp__deepwiki__ask_question` with
  `repoName: "tenstorrent/tt-isa-documentation"`. It has no Quasar content.
- **`assembly.yaml`** settles whether an instruction exists and what its parameters are:
  `grep -A 50 "^<INSTRUCTION>:" tt_llk_<arch>/instructions/assembly.yaml`. The output runs on
  into the next instructions. If the entry says `arguments: *NAME`, the parameters are at
  `&NAME`. The C++ macros are in `common/inc/ckernel_ops.h`.
- **Confluence:** `mcp__atlassian__searchConfluenceUsingCql`, for example
  `cql: "text ~ \"blackhole <topic>\""`. Supplementary for WH/BH.
- **Glean:** `mcp__glean_default__search`, for other internal documents.

Do not carry a finding from one architecture over to another. Check it there.

## Step 4: Answer

Answer the question first, in two or three sentences, and name the architectures you covered.
Then add what the question needs:

- the hardware constraint behind the behavior, not only what the code does;
- the default behavior, then how variants change it;
- every data format whose path differs;
- the differences between architectures.

Give `file:line` for code. For Confluence give the URL and the last-updated date. If you
found no source for a statement, say so; never guess instruction behavior.
