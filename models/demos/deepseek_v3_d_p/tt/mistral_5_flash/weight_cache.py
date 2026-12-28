# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity for TTNN tensorbins, including the owner-sharded expert sources."""

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


def _shard_digest(path):
    # A read-only HF snapshot links to blobs/<LFS SHA-256>. Use that first
    # link, even when the mount redirects the blob through a second store.
    if path.is_symlink() and not path.stat().st_mode & 0o222:
        link = path.readlink()
        if link.parent.name == "blobs" and re.fullmatch("[0-9a-f]{64}", link.name):
            return link.name
    # Consolidated local copies have no immutable object ID. File size and
    # timestamps cannot distinguish a replacement with the same shape.
    digest = hashlib.sha256()
    with path.open("rb") as shard:
        for block in iter(lambda: shard.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(checkpoint, arch):
    root = Path(checkpoint.path)
    shards = {name: _shard_digest(root / name) for name in sorted(set(checkpoint.weight_map.values()))}
    index = json.dumps(checkpoint.weight_map, sort_keys=True).encode()
    return {
        "version": 2,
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
