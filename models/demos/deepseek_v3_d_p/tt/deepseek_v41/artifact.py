# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Manifest for an immutable, packed Flash tensor."""

import json
from dataclasses import dataclass
from math import prod
from pathlib import Path

from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import file_generation


@dataclass(frozen=True)
class PackedArtifact:
    """Keep manifests next to immutable files. Re-adopt after copying to another filesystem."""

    path: Path
    source: dict
    layer: int
    format: str
    shape: tuple[int, ...]
    itemsize: int

    @property
    def manifest(self) -> Path:
        return self.path.with_name(self.path.name + ".json")

    def _record(self) -> dict:
        generation = file_generation(self.path)
        if generation[-1] != prod(self.shape) * self.itemsize:
            raise ValueError(f"Invalid packed length for {self.path}")
        return dict(
            source=self.source,
            layer=self.layer,
            format=self.format,
            shape=list(self.shape),
            itemsize=self.itemsize,
            generation=generation,
        )

    def publish(self) -> None:
        tmp = self.manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._record(), sort_keys=True))
        tmp.replace(self.manifest)

    def check_rename(self, previous_manifest: Path) -> None:
        """Check the source and inode after rename. The caller must still compare all bytes."""
        old = json.loads(previous_manifest.read_text())
        current = self._record()
        generation = old.get("generation") if isinstance(old, dict) else None
        if isinstance(generation, list) and len(generation) == 4 and isinstance(generation[2], int):
            # Rename changes ctime but preserves device, inode and length.
            generation[2] = current["generation"][2]
        if old != current:
            raise ValueError(f"Missing or incompatible Flash cache manifest for {self.path}")

    def verify(self) -> Path:
        if (
            not self.path.is_file()
            or not self.manifest.is_file()
            or json.loads(self.manifest.read_text()) != self._record()
        ):
            raise ValueError(f"Missing or incompatible Flash cache manifest for {self.path}")
        return self.path
