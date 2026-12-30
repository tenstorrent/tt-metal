# Kernel Inputs & Field Tables Layer

This layer extracts typed router configuration from what the router kernel was actually given at build time and enforces **exhaustive accounting**—ensuring no active compile-time argument, define, or runtime argument goes silently undescribed or misread.

**Key files:** `fabric_manifest_fields.hpp`, `fabric_manifest_kernel_inputs.{hpp,cpp}`, `fabric_manifest_runtime_args.{hpp,cpp}`, `fabric_manifest_padding.{hpp,cpp}`.

---

## Role & Boundary

Each ERISC on a fabric router receives three raw input streams: named compile-time arguments, preprocessor defines, and a flat positional array of runtime-argument words. Without a disciplined extraction layer, new fabric features could add kernel inputs or shift runtime-argument packing without the manifest noticing. This is one of the primary methods of forcing the manifest model to be up-to-date with fabric itself.

This layer turns those raw inputs into a checked, declarative contract across four responsibilities:

```mermaid
flowchart TD
    RAW["Raw Per-ERISC Kernel Inputs<br/>(named CT args · defines · positional RT-arg words)"]

    RT["parse_runtime_args()<br/>Replays kernel RT-arg layout walk<br/>→ labels positional words + RT padding"]
    RA["RouterArgs<br/>Accounting ledger & strict read API<br/>(claims every read per ERISC)"]

    ST["SourceTable<br/>Declarative 1:1 mapping to Model fields<br/>(compile-time checked)"]
    DR["describe_router()<br/>Structural & cross-arg reads"]
    PAD["claim_router_padding()<br/>Claims unused builder-padded slots<br/>(outside RouterFieldIndices)"]
    UNR["Unrecorded Lists (k_unrecorded_*)<br/>Explicitly excused inputs with reasons<br/>(zero overlap with claimed inputs)"]

    CHK["fail_on_unclaimed()<br/>Every input must be:<br/>claimed ⊕ padded ⊕ excused"]

    RAW -- "positional RT words" --> RT --> RA
    RAW -- "CT args & defines" --> RA
    ST --> DR
    DR <-- "read & claim" --> RA
    ST -. "indexed arg patterns" .-> PAD
    PAD -- "claim unused slots" --> RA
    RA --> CHK
    UNR --> CHK
```

1. **Runtime-argument layout replay (`parse_runtime_args`):** Runs the kernel's own runtime-argument walker using the router shape read from each ERISC's compile-time arguments. This turns the flat positional word stream into named, logical per-part labels (normalizing packed or densely indexed entries) and marks unused runtime slots as padding—failing immediately if the host's packed words disagree with the kernel's expected layout.
2. **Accounting ledger (`RouterArgs`):** The single gateway through which router description reads kernel inputs. Every read validates its contract (presence, agreement across ERISCs for router-wide values, and gate consistency for config-gated arguments) and marks that input as **claimed** on the ERISC. Once description finishes, `fail_on_unclaimed` verifies that every input fed to every ERISC is accounted for.
3. **Declarative field tables (`SourceTable`):** Maps each member of the per-ERISC fields structs 1:1 in declaration order to its kernel source (compile-time argument or labelled runtime argument), display category, and extraction metadata (indexing, gating, stream role, or active condition). Compile-time checks guarantee every table stays locked to its Model struct and that `field_categories` metadata comes from the same tables.
4. **Padding claims (`claim_router_padding`):** The fabric builder feeds several indexed arrays up to fabric-wide maximums (max VCs, max channels, max downstream slots) even when a specific router has fewer active parts. Using the router's actual part indices (`RouterFieldIndices`), padding claims mark **only** those out-of-range filler slots so real omissions on active parts still fail `fail_on_unclaimed`.

---

## Policies & Invariants

- **Every kernel input must land in exactly one bucket.** At the end of router description, every compile-time argument, define, and labelled runtime argument must be either **claimed by a read**, **claimed as builder padding**, or **listed as unrecorded**—never missing and never both claimed and listed as unrecorded.
- **Always read through `RouterArgs`.** Description code must never bypass `RouterArgs` to inspect raw kernel input maps directly, or accounting breaks.
- **Keep runtime-argument walking shared with the kernel.** `parse_runtime_args` must always drive the kernel's own shared walker and shape reader rather than maintaining a second hand-coded offset table that can drift from device code.
- **Let `SourceTable` handle straightforward fields.** Any per-ERISC input that maps directly to a scalar, flag, enum, L1 region, or stream register belongs declaratively in `SourceTable`—not as imperative extraction code in `describe_router`.
- **Every unrecorded excuse requires a concrete reason.** Adding an entry to the unrecorded lists is a deliberate decision (already represented elsewhere, unused by the router kernel, or explicitly deferred); never add blanket wildcards that hide future fabric arguments.
- **Never claim padding for active parts or past fabric maximums.** `claim_router_padding` only excuses indices between a router's actual counts and the fabric's fixed array limits—never bulk-pad inputs whose presence is required to match the router's described parts.
- **Enforce table/model alignment at compile time.** Table member count, order, names, optionality vs. gating, stream-register mask fit, and non-overlap with unrecorded patterns are compile-time assertions—do not weaken them into runtime checks.

---

## Extending This Layer

- **Adding a new straightforward per-ERISC kernel input (CT arg or RT arg):**
  1. Add the member to the matching fields struct in `fabric_manifest_model.hpp` (see [MODEL.md](MODEL.md)).
  2. Add the corresponding row in declaration order to its `SourceTable` specialization in `fabric_manifest_fields.hpp` (setting indexing, gate, stream role, or active predicate as needed).
  3. If it is a new runtime argument, add its label formatting to `parse_runtime_args` (`fabric_manifest_runtime_args.cpp`) once the shared kernel walker visits it.

  Padding for indexed `SourceTable` entries is claimed automatically.
- **Adding a new indexed CT arg read directly in `describe_router` (outside `SourceTable`):** Read it through `RouterArgs` and register its pattern in the direct-read indexed list in `fabric_manifest_padding.cpp` if the builder pads it up to fabric maximums.
- **Intentionally ignoring a new router kernel input:** Add it with a clear explanation to the matching unrecorded table in `fabric_manifest_fields.hpp`. Remove it as soon as the manifest starts reading it (compile-time and runtime checks will enforce removal).

---

## Vetted Constraints

- **Two distinct channel indexing spaces.** Router compile-time arguments index channels in two ways: **compact** (dense over this router's own channels) and **fabric position** (spaced over the fabric's maximum counts, used by the free-slots stream table). `SourceTable` entries declare which indexing scheme each argument uses so extraction and padding stay aligned.
- **Dense kernel RT-arg layout vs. logical edge numbering.** The kernel packs downstream runtime arguments densely in mask-bit order rather than by logical edge number. `parse_runtime_args` translates those dense entries into logical per-edge labels upfront so `SourceTable` and `describe_router` never deal with dense-vs-sparse indexing.
