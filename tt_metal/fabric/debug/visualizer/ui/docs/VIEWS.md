# Views & Coordinator

Coordinates capture selection and progressive drill-down across independent read-only view panels (`Summary`, `Hardware`, `Chip`, `Router`), rendering DOM tables and interactive SVGs from a `CaptureModel`.

---

## Role & Boundary

```mermaid
flowchart TB
    app["app.js<br/>(Page Coordinator)"] --> load["load_view.js<br/>(Capture List & Progress)"]
    app --> summary["summary_view.js<br/>(Capture Summary)"]
    app --> hw["hardware_view.js<br/>(Mesh Canvas & Path Overlay)"]
    app --> chip["chip_view.js<br/>(Die Diagram & Router Table)"]
    app --> router["router_view.js<br/>(Facts, Channels & Credits)"]
    hw --> zp["zoom_pan.js"]
    router --> field["field_view.js"]
    router --> pkt["packet_view.js"]
    router --> rt["routing_table_view.js"]
    pkt --> field
```

- **Coordinator (`app.js`):** Owns page state (`loading`, active `CaptureSource`, current `CaptureModel`, active panel handles, selected chip/router paths). Handles capture listing, drag-and-drop / directory picker input, single-run auto-open, refreshing the capture list when returning to the load screen, and cross-panel selection callbacks (`selectChip`, `selectRouter`, `showPacketPath`).
- **Top-level peer views:** `summary_view.js`, `hardware_view.js`, `chip_view.js`, and `router_view.js` have **zero imports between each other**; all cross-panel navigation flows through callbacks registered by `app.js`.
- **Router sub-views:** `field_view.js`, `packet_view.js`, and `routing_table_view.js` render router fields, packet headers/paths, and `routing_l1_info_t` tables for `router_view.js`.
- **Shared primitives:** `format.js` (byte/count/hex/UTC formatting, `escapeXml`, and DOM builder `element`) and `zoom_pan.js` (viewBox wheel/pinch zoom and drag-threshold pan for the hardware SVG).

---

## Drill-Down Panels

| View | What It Renders & Key Interactions |
| --- | --- |
| **Load (`load_view.js`)** | Lists discovered runs newest-first with rank coverage and decoded sizes; shows streaming read/parse progress or `CaptureLoadError` banners; hosts the browser folder picker/drop zone. |
| **Summary (`summary_view.js`)** | Top-level capture metadata (capture ID, duration/rounds, rank coverage, build commit, fabric config, packet slot geometry, mesh counts, verdict breakdown, finding severities) plus notes for warnings, link mismatches, and UMD discovery-skipped cores. |
| **Hardware (`hardware_view.js`)** | Multi-mesh zoomable SVG with chips positioned by `mesh_coord`, colored by worst router verdict (`stuck` → `not_looping` → `unknown` → `looping` → `running`), finding badges, dashed partial-read outlines, dotted unloaded-rank chips, wrap/cross-rank links, routing-plane filter, and hop-by-hop packet path overlay (`Show on hardware`). |
| **Chip (`chip_view.js`)** | Single-chip die diagram placing routers on each edge by direction/plane, intra-chip downstream forwarding arrows (solid when live in `live_downstreams`, dashed when only connected), clickable neighbor labels, discovery-skipped markers, and a full router summary table. |
| **Router (`router_view.js`)** | Router facts, per-ERISC build metadata, round-by-round loop/telemetry heartbeats, to-scale packet slot diagram, sender/receiver channel cards (producers, free slots / packets held, `uncredited_at_peer`, peer completion comparisons, connection info, clickable ring-buffer slots), credit counter matrices, categorized fields (`field_view.js`), slot header + path diagnostics (`packet_view.js`), and chip/router routing tables (`routing_table_view.js`). |

---

## Policies & Invariants

- **Read-only views & memory hygiene:** Views never mutate `CaptureModel`. When opening a new capture, `app.js` drops the previous model and detaches window listeners (`hardwareView.detach()`) before constructing the next model so two multi-rank captures are never resident simultaneously.
- **Exhaustive variant & enum rendering:** All switches over `DecodedRegion`, `ReadValue`, `FieldModel`, `PacketRoute`, `RoutingTableMode`, and `StreamCountDetail` end in `never` exhaustiveness checks, and lookup maps (`FIELD_CATEGORY_NAMES`, `PATH_END_NOTES`, `ACTION_BIT_DIRECTIONS`, `CHANNEL_STATUS_NOTES`, `RECEIVER_CREDIT_MODE_NOTES`, `PAIRED_ARRAYS`) are typed as `Record<Enum, ...>` so `tsc` catches any new C++ enumerator or variant immediately.
- **Safe DOM & SVG construction:** HTML nodes are constructed through `element()` (strings become text nodes) rather than raw `innerHTML`, and SVG templates pass all data strings through `escapeXml()`.
- **Honest slot rendering:** Without `TT_METAL_FABRIC_ENABLE_CHANNEL_PROGRESS_LOG=1`, capture provides only stream counts, so slot boxes are drawn uniformly (solid if ever written, hollow if all-zero) and clicking a slot notes that its header is the last one written there. When the channel progress log is enabled, decode provides per-slot states (`slots`) and cards render slots in ring order from the oldest held slot with pending (amber), held (blue), free (hollow), and overlap (striped red) states plus ring pointers and logged counters.
- **Route-vs-router mismatch surfacing:** `packet_view.js` displays decode's traced route as written and annotates each hop locally from `CaptureModel` with the hop router's verdict, any action directions not live on that VC, and whether receiver forwarding is disabled.
- **Stable hover layout:** Hover readouts in `hardware_view.js` and `chip_view.js` sit beside their SVGs rather than below them so dynamic readout height never shifts the page under the pointer.

---

## Extending This Layer

- **New top-level panel:** Create a view module under `js/` accepting `(container, model, callbacks)`, add its `<section>` in `index.html`, and wire its lifecycle/selection callbacks in `app.js` without importing sibling panels.
- **New router sub-section:** Add a pure renderer function under `js/` (consuming `CaptureModel` / `RouterModel`) and compose it in `router_view.js`'s `showRouter`.
- **New `DecodedRegion` / `ReadValue` / `FieldCategory`:** Add its exhaustive case or `Record` entry in `field_view.js` (`tsc --noEmit` will point directly to every switch/table that needs updating).
