# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Match the prefill table to the independent history writers exported by a Blaze reload ring."""

from __future__ import annotations

import json
from pathlib import Path


def apply_replica_map(configs: list[dict], layer_ids: list[int], path: str | Path) -> None:
    """Select table rows only. Slabs, model state and per-layer completion remain unchanged."""
    manifest = json.loads(Path(path).read_text())
    if manifest.get("version") != 1 or len(manifest.get("configs", [])) != len(configs):
        raise ValueError("incompatible reload replica map version or config count")
    for c, remote in zip(configs, manifest["configs"]):
        name = c["name"]
        geometry = remote["name"], remote["chunk_n_tokens"], remote["chunk_size_bytes"]
        if geometry != (name, c["rows"] * c["ratio"], c["record_bytes"]):
            raise ValueError(f"{name}: incompatible reload config or record geometry {geometry}")
        producers = remote["producers"]
        if c.get("snapshot"):
            if producers:
                raise ValueError("each decoder must retain its own window")
            continue
        if not isinstance(producers, dict) or any(str(int(k)) != k for k in producers):
            raise ValueError(f"{name}: expected a writer-to-producer map")
        rows = {int(k): v for k, v in producers.items()}
        sources = set(c["alloc"])
        if any(rows.get(src) != src for src in sources):
            raise ValueError(f"{name}: missing source row")
        for writer, src in rows.items():
            if type(src) is not int or writer not in c["layers"] or c.get("of", {}).get(writer, writer) != src:
                raise ValueError(f"{name}: invalid producer {src} for writer {writer}")
        c["layers"] = sorted(rows)
        c["engine"] = [layer_ids.index(i) for i in c["layers"]]
