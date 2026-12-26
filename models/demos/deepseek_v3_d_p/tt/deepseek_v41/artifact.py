# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Manifest for an immutable, packed Flash tensor."""

import json
import time
from dataclasses import dataclass
from math import prod
from pathlib import Path


def file_generation(path: Path) -> list[int]:
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size]


@dataclass(frozen=True)
class PackedArtifact:
    """Keep manifests next to immutable files. Re-adopt after copying to another filesystem."""

    path: Path
    source: dict
    layer: int
    format: str
    shape: tuple[int, ...]
    itemsize: int
    prefix_sha256: str | None = None

    @property
    def manifest(self) -> Path:
        return self.path.with_name(self.path.name + ".json")

    def _record(self, generation) -> dict:
        if generation[-1] != prod(self.shape) * self.itemsize:
            raise ValueError(f"Invalid packed length for {self.path}")
        record = dict(
            source=self.source,
            layer=self.layer,
            format=self.format,
            shape=list(self.shape),
            itemsize=self.itemsize,
            generation=generation,
        )

        if self.prefix_sha256 is not None:
            record["prefix_sha256"] = self.prefix_sha256
        return record

    def publish(self, generation=None) -> None:
        tmp = self.manifest.with_suffix(".tmp")
        generation = file_generation(self.path) if generation is None else generation
        tmp.write_text(json.dumps(self._record(generation), sort_keys=True))
        # A same-length overwrite within the publication tick can share the packed file's
        # ctime. For local final artifacts, observe a later tick before making the O(1)
        # manifest visible. Cross-filesystem adopted files must stay immutable.
        if self.prefix_sha256 is None and tmp.stat().st_dev == generation[0]:
            deadline = time.monotonic() + 3
            while tmp.stat().st_ctime_ns <= generation[2]:
                if time.monotonic() >= deadline:
                    raise ValueError(f"Could not establish a later filesystem timestamp for {self.path}")
                time.sleep(0.001)
                tmp.touch()
        tmp.replace(self.manifest)

    def check_recovery(self, old: dict) -> None:
        """Append and rename change ctime. Match the prior source and inode before comparing all bytes."""
        generation = old.get("generation") if isinstance(old, dict) else None
        current = file_generation(self.path)
        if not (
            isinstance(generation, list)
            and len(generation) == 4
            and all(isinstance(x, int) for x in generation)
            and current[:2] == generation[:2]
            and current[-1] >= generation[-1]
            and old == self._record(generation)
        ):
            raise ValueError(f"Missing or incompatible Flash cache manifest for {self.path}")

    def verify(self, data_path: Path | None = None) -> Path:
        data = self.path if data_path is None else data_path
        if (
            not data.is_file()
            or not self.manifest.is_file()
            or json.loads(self.manifest.read_text()) != self._record(file_generation(data))
        ):
            raise ValueError(f"Missing or incompatible Flash cache manifest for {self.path}")
        return self.path
