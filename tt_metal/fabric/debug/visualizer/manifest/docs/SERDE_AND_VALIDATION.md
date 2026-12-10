# Serialization & Validation Layer

This layer marshals `ManifestFacts` to and from JSON on disk, enforces the same-build and strict round-trip contracts, and validates that a parsed manifest is internally self-consistent before downstream stages rely on it.

**Key files:** `fabric_manifest.{hpp,cpp}`, `fabric_manifest_serialize.hpp`, `fabric_manifest_validate.{hpp,cpp}`.

---

## Role & Boundary

This layer sits at the external I/O edge of `manifest/`, built directly on `common/`'s reflection-based Wire serializer ([SERIALIZE.md](../../common/docs/SERIALIZE.md)). It separates **wire format checks**, **build compatibility**, and **semantic self-consistency** into a clear pipeline:

```mermaid
flowchart LR
    subgraph WRITE["Write Path"]
        MF1(["ManifestFacts"]) --> MK["make_manifest_json()<br/>adds envelope + field_categories<br/>+ Wire serialization"] --> IO["write_fabric_manifest()<br/>broadcasts run_id · atomic rename"] --> FILE[("fabric_manifest_rank_*.json")]
    end

    subgraph READ["Read Path"]
        FILE2[("fabric_manifest_rank_*.json")] --> PRS["parse_manifest_json()<br/>strict envelope, key, type<br/>&amp; BuildIdentity checks"] --> VAL["validate_manifest()<br/>manifest self-consistency"] --> MF2(["ManifestFacts"])
    end
```

1. **Envelope & file I/O (`write_fabric_manifest`, `make_manifest_json`):** Rank 0 generates a shared `run_id` and broadcasts it to the current distributed world; each rank prepends the manifest envelope (`manifest_version`, `file_kind`, and `field_categories` generated from `SourceTable`), serializes `ManifestFacts` compactly, and writes via a temporary file + atomic rename so readers never see partial files.
2. **Manifest-specific Wire serializers (`fabric_manifest_serialize.hpp`):** Plain model structs, enums, and variants serialize automatically through `common/`. This layer supplies thin Wire-type `Serializer<T>` specializations only for non-plain manifest types (typed region wrappers checking their registered type name, `RingBuffer` checking packet-header membership, path-formatted references, and fixed-width hex IDs).
3. **Strict parsing & self-consistency validation (`parse_manifest_json`, `validate_manifest`):** Reading back a manifest checks the envelope and exact `BuildIdentity` match, strictly rejects missing/extra keys or wrong scalar types, and then runs `validate_manifest` to verify three categories of internal coherence:
   - **Reference & ID integrity:** unique mesh, chip, router, and edge identifiers; peer links, sibling producers, downstream edges, and local-sync masters resolve to real entities.
   - **Dimensional & region alignment:** per-ERISC and per-VC lists match router counts; ERISC indices are in bounds; credit counters cover sender channels; inactive regions are never marked multi-sampled.
   - **Cross-part agreement:** ERISCs servicing the same receiver agree on shared routing flags; routers on the same routing plane face distinct directions; host-cleared ranges align with described router regions.

---

## Policies & Invariants

- **Keep the three validation boundaries distinct:**
  - **Wire structure & types** (missing/extra keys, wrong JSON types, registered type names) belong in the **serializer / parser**.
  - **Manifest self-consistency** (references resolve, parallel lists align, invariants downstream readers assume) belongs in **`validate_manifest`**.
  - **Fabric correctness** (whether a hardware or routing configuration is legal) belongs in **fabric**, not here. The manifest must faithfully record what fabric built, even when debugging a misconfigured or buggy fabric.
- **Strict round-trip invariant.** `make_manifest_json(parse_manifest_json(j)) == j` must hold for every valid manifest. Never drop or silently normalize fields on read.
- **Same-build contract.** `parse_manifest_json` must reject any manifest whose `BuildIdentity` differs from the running binary, because registered device C++ layouts and `field_categories` are tied to the exact build.
- **Wire-only `Serializer<T>` specializations.** Only specialize `Serializer<T>` for genuinely non-plain manifest types, using `common/`'s Wire-type interface—never hand-write JSON object builders for reflectable structs.
- **Always write atomically.** Manifest files are written to a process-local temporary path and renamed into place so concurrent or post-hang readers never encounter truncated JSON.

---

## Extending This Layer

- **New plain struct, enum, or variant in the Model:** Handled automatically by `common/` reflection—no changes needed in this layer.
- **New custom-formatted leaf type in the Model:** Add a Wire-type `Serializer<T>` specialization in `fabric_manifest_serialize.hpp` (using `std::string`, a scalar, or a reflectable struct as `Wire`) and validate any string format constraints in `from_wire`.
- **New cross-field invariant that downstream stages rely on:** Add a check in `validate_manifest` (`fabric_manifest_validate.cpp`) reporting a `ManifestViolation` with a logical path, and keep it strictly about manifest self-consistency rather than fabric policy.
- **Breaking JSON format change:** Bump `k_manifest_version` in `common/fabric_visualizer_files.hpp`.
