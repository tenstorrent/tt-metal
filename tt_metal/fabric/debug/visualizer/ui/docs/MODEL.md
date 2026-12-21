# Capture Model & Type Contract

Joins every loaded rank's `fabric_decoded_rank_<r>_of_<n>.json` into one read-only multi-rank `CaptureModel`, and enforces compile-time type alignment between C++ `fabric_decode` and the browser JS codebase.

---

## Role & Boundary

```mermaid
flowchart LR
    cpp["fabric_decode --emit-ts<br/>(C++ DecodedFile)"] -.->|"generates"| dts["decoded_types.d.ts"]
    dts --> mtypes["model_types.d.ts"]
    loaded["LoadedCapture<br/>(per-rank JSON)"] --> builder["buildCaptureModel<br/>(capture_model.js)"]
    mtypes -.->|"type-checks"| builder
    builder --> model["CaptureModel"]
    model --> views["Views & Coordinator"]
```

- **`decoded_types.d.ts` vs. `model_types.d.ts`:** `decoded_types.d.ts` is generated (never hand-edited) and describes *one rank's* raw JSON wire contract as emitted by `fabric_decode --emit-ts`. `model_types.d.ts` is hand-written on top of it: it defines UI-only and multi-rank joined types (`CaptureSource`, `LoadedCapture`, `CaptureModel`, `LinkModel`), names inline C++ variant alternatives through drift-guarded `VariantOf` / `StructAlternative` aliases, and composes generated types directly without duplicating them.
- **`capture_model.js` is the sole wire-format boundary.** It exposes `describeDecodedFile` (for `loadCapture`'s pre-build header checks), `buildCaptureModel` (joining all ranks into one graph), region-narrowing helpers (`fullReadValue`, `readStreamCount`, `readL1Elements`, `readFirstL1Struct`), and shared domain vocabularies (`DIRECTION_NAMES`, `DIRECTION_WORDS`, `VERDICT_DESCRIPTIONS`, `VERDICT_ORDER`, `liveDirectionsOnVc`).
- **Views never inspect raw decoded file layout.** They consume `CaptureModel` entities plus typed pass-through values (`DecodedRegion`, `PacketHeaderView`, `ChipRoutingAnalysis`, `RegionAnalysis`, `UncreditedAtPeer`).

---

## Joined Multi-Rank Domain Model

Each rank's decoded file contains the full static topology of meshes and chips, but populates `local` chip facts, routers, decoded regions, and analyses only for the chips owned by that rank. `buildCaptureModel` merges all loaded ranks into one unified graph:

```mermaid
classDiagram
    class CaptureModel {
        capture / build / fabric
        coverage / findings / problems
        discoverySkippedCores
    }
    class MeshModel {
        meshId / rows x columns
        torus / counterCreditVcs
        chipGrid
    }
    class ChipModel {
        chipId / row, column
        ownerRankNumber / asicId
        localSync / routing
    }
    class RouterModel {
        direction / plane / ethChannel
        captureStatus / verdict
        routerState / routingTableCopy
        liveDirectionsByVc / fields / l1Areas
    }
    class ChannelModel {
        SenderChannelModel | ReceiverChannelModel
        ringBuffer / slotHeaders / fields
        freeSlots / packetsSent / uncreditedAtPeer
    }
    class EdgeModel {
        vc / downstream / throughTensixMux
        fields / freeSlots
    }
    class CreditCounterModel {
        array / active / elements / indexedBy
    }
    class LinkModel {
        ends / wrap / crossRank
        check: both_ends | ends_disagree | peer_not_loaded
    }

    CaptureModel "1" --> "*" MeshModel : meshes
    CaptureModel "1" --> "*" LinkModel : links
    MeshModel "1" --> "*" ChipModel : chips & chipGrid
    ChipModel "1" --> "*" RouterModel : routers
    RouterModel "1" --> "*" ChannelModel : senders & receivers
    RouterModel "1" --> "*" EdgeModel : edges
    RouterModel "1" --> "4" CreditCounterModel : creditCounters
    LinkModel --> "1..2" RouterModel : ends
```

---

## Compile-Time Contract Sync

Drift between the C++ decoder and the browser UI is caught automatically across three layers:

1. **Single-source declaration emission:** `fabric_decode --emit-ts --output tt_metal/fabric/debug/visualizer/ui/js/decoded_types.d.ts` generates TypeScript interfaces and discriminated unions directly from C++ `DecodedFile`.
2. **C++ unit-test guard:** `DecodedTypesTest.GeneratedDeclarationsMatchEmitter` in `test_decode_interpret.cpp` asserts byte-for-byte equality between the checked-in `decoded_types.d.ts` and `emit_decoded_ts()`.
3. **Strict JS type checking & pre-commit:** Every UI module enables `// @ts-check` under strict `ui/tsconfig.json`. `model_types.d.ts` extracts tagged-union alternatives with constrained `VariantOf` / `StructAlternative` helpers so renaming or removing a `kind` literal in C++ fails `tsc` on the alias line rather than silently collapsing to `never`. `run_ui_checks.sh` runs both `tsc --noEmit` and `node --test` on pre-commit whenever UI files or tests change.

---

## Policies & Invariants

- **Single local owner per chip:** Every chip appears in `chipsByPath` from the first rank that lists it, keeping its coordinates even when its owning rank is missing. If two ranks both provide a `local` block for the same chip, the first wins and a problem is recorded in `CaptureModel.problems`.
- **Three-way link reconciliation (`buildLinks`):** Deduplicates router-to-router links into one `LinkModel` per peer pair and classifies each link as `both_ends` (symmetric peer agreement), `ends_disagree` (peer is loaded but points elsewhere or nowhere), or `peer_not_loaded` (peer belongs to a missing rank).
- **Compact sender index to L1 credits (`assignCredits`):** Sender channels are ordered by VC then channel index (`compactIndex`). On VCs backed by L1 credit counters (`counterCreditVcs`), `to_sender_completion` (and `to_sender_ack` when `firstLevelAck` is set) attach directly by `compactIndex`.
- **Typed pass-through regions & analyses:** Per-region analyses (`HandshakeAnalysis`, `CodeProfilingTimersAnalysis`, `TelemetryAnalysis`) attach as a typed `RegionAnalysis` union on `L1RegionModel` rather than untyped records, and ring-buffer slot headers join decoded `PacketHeaderView` elements with `HeaderSlotsAnalysis` (`written` + `path`) into `(SlotHeaderModel | null)[]`.
- **Discovery-skipped core matching:** UMD `discovery_skipped_cores` entries across ranks are matched back to loaded routers by `(asicId, virtualCore)` so the UI can flag affected routers even when capture succeeded in reading them.

---

## Extending This Layer

- **After changing C++ `DecodedFile`:** Regenerate `js/decoded_types.d.ts` with `fabric_decode --emit-ts --output tt_metal/fabric/debug/visualizer/ui/js/decoded_types.d.ts`, then run `bash tests/tt_metal/tt_fabric/fabric_visualizer/ui/run_ui_checks.sh` and fix any `tsc` errors in `model_types.d.ts`, `capture_model.js`, or views.
- **New derived cross-rank fact:** Compute it in `buildCaptureModel`, declare its shape in `model_types.d.ts`, and cover it in `tests/tt_metal/tt_fabric/fabric_visualizer/ui/test_capture_model.mjs`.
