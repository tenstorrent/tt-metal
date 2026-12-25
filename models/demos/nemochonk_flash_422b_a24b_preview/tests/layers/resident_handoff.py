# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Replay the BF16 layer-25 output between separate 4×4 runs, without a live link."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import ttnn
from models.demos.nemochonk_flash_422b_a24b_preview.reference.golden import fingerprint
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_layout import CHECKPOINT_CONVERSIONS
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK


class ResidentHandoff:
    """One ordered sequence per prompt. Publish the manifest only after all chunks arrive."""

    def __init__(self, directory, case, conversion, rank):
        if rank not in (0, 1) or not case.tokens or len(case.tokens) % CHUNK:
            raise ValueError("Expected rank 0 or 1 and whole F1 chunks")
        self.folder = Path(directory) / ("held-out" if case.held_out else "short")
        self.manifest = self.folder / "manifest.json"
        self.rank = rank
        self.identity = dict(
            prompt=fingerprint(case.root / "manifest.json"),
            conversion=CHECKPOINT_CONVERSIONS[conversion],
            shape=[1, 1, CHUNK, 3 * 5632],
            chunks=len(case.tokens) // CHUNK,
        )
        self.digests = []
        if rank == 0:
            self.folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        else:
            saved = json.loads(self.manifest.read_text())
            if saved["source"] != self.identity or len(saved["digests"]) != self.identity["chunks"]:
                raise ValueError("Incomplete handoff or different prompt or weight conversion")
            self.digests = saved["digests"]
        self.next = 0

    def _file(self, start, rank):
        if rank != self.rank or self.next >= self.identity["chunks"] or start != self.next * CHUNK:
            raise ValueError("Unexpected stage or out-of-order boundary")
        return self.folder / f"{start}.safetensors"

    def _check(self, streams):
        if (
            streams.dtype != torch.bfloat16
            or list(streams.shape) != self.identity["shape"]
            or not torch.isfinite(streams).all()
        ):
            raise ValueError("Expected a finite BF16 stage boundary in SP × TP order")

    def capture(self, mesh, start, output):
        path = self._file(start, 0)
        composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))
        streams = ttnn.to_torch(output, mesh_composer=composer).contiguous()
        self._check(streams)
        save_file({"streams": streams}, path)
        self.digests.append(fingerprint(path))
        self.next += 1

    def upload(self, mesh, start):
        path = self._file(start, 1)
        if fingerprint(path) != self.digests[self.next]:
            raise ValueError(f"Corrupted stage boundary at {start}")
        streams = load_file(path)["streams"]
        self._check(streams)
        self.next += 1
        return ttnn.from_torch(
            streams,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            dtype=ttnn.bfloat16,
        )

    def finish(self):
        if self.next != self.identity["chunks"]:
            raise ValueError("Missing stage boundaries")
        if self.rank == 0:
            tmp = self.manifest.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(source=self.identity, digests=self.digests)))
            tmp.replace(self.manifest)
        print(
            f"Flash handoff rank={self.rank} prompt={self.folder.name} chunks={self.next} sha256={fingerprint(self.manifest)}",
            flush=True,
        )
