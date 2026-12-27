# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity for TTNN tensorbins, including the owner-sharded expert sources."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def _identity(checkpoint, arch):
    root = Path(checkpoint.path)
    # Shards in an immutable HF snapshot resolve to content-addressed blobs.
    # Also include file size and modification time for local consolidated copies.
    shards = []
    for name in sorted(set(checkpoint.weight_map.values())):
        file = (root / name).resolve(strict=True)
        stat = file.stat()
        shards.append([name, str(file), stat.st_size, stat.st_mtime_ns])
    index = json.dumps(checkpoint.weight_map, sort_keys=True).encode()
    return {
        "version": 1,
        "arch": str(arch),
        "layout": "SP4 rows, TP4 columns, contiguous groups of 32 experts, transposed w1 and w2",
        "index_sha256": hashlib.sha256(index).hexdigest(),
        "shards": shards,
    }


def claim_routed_cache(folder, checkpoint, arch):
    """Create one identity for both ranks before writing any tensorbins."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = _identity(checkpoint, arch)
    marker = folder / "identity.json"
    if not marker.exists():
        if any(folder.glob("**/*.tensorbin")) and not marker.exists():
            raise ValueError("Flash routed cache has weights without a checkpoint identity")
        with NamedTemporaryFile(mode="w", dir=folder) as tmp:
            json.dump(identity, tmp, sort_keys=True)
            tmp.flush()
            try:
                os.link(tmp.name, marker)
            except FileExistsError:
                pass
    if json.loads(marker.read_text()) != identity:
        raise ValueError("Flash routed cache identity mismatch")
    return folder
