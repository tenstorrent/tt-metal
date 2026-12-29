# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity for TTNN tensorbins, including the owner-sharded expert sources."""

import hashlib
import json
import os
import re
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile

import ttnn

SHARED_ROOT = Path("/mnt/weka/model-cache/scratch/mistralai/Mistral-5-Flash-Cache")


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


def claim_routed_cache(folder, checkpoint, arch, *, initialize=True):
    """Validate the identity shared by both ranks, claiming an empty build directory if requested."""
    folder = Path(folder)
    marker = folder / "identity.json"
    identity = _identity(checkpoint, arch)
    if initialize and not marker.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.glob("**/*.tensorbin")) and not marker.exists():
            raise ValueError("Flash routed cache has weights without a checkpoint identity")
        with NamedTemporaryFile(mode="w", dir=folder) as tmp:
            json.dump(identity, tmp, sort_keys=True)
            tmp.flush()
            # NamedTemporaryFile is owner-only. Publish a readable inode before either rank can link it.
            os.fchmod(tmp.fileno(), 0o644)
            try:
                os.link(tmp.name, marker)
            except FileExistsError:
                pass
    if json.loads(marker.read_text()) != identity:
        raise ValueError(f"Flash routed cache identity mismatch at {marker}")
    return folder


def is_read_only_cache(folder):
    """Treat the shared mount as immutable even when running as its publisher."""
    return folder.resolve().is_relative_to(SHARED_ROOT) or (folder.is_dir() and not os.access(folder, os.W_OK))


@contextmanager
def open_weight_cache(folder, checkpoint, arch):
    """Load published weights without repair or conversion. Writable overrides can build a new cache."""
    if folder is None:
        yield None
        return
    folder = Path(folder)
    read_only = is_read_only_cache(folder)
    claim_routed_cache(folder, checkpoint, arch, initialize=not read_only)
    with ttnn.as_tensor_cache_repair(False, allow_create=False) if read_only else nullcontext():
        yield folder
