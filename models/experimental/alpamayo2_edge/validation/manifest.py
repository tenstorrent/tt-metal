# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The capture manifest: what produced a capture and the SHA256 of each of its files.

Shared by the capture, which runs in the reference environment, and the tests, which replay it in tt-metal's; it
needs only the standard library.
"""

import hashlib
import json
from pathlib import Path

MANIFEST = "manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(root: Path, meta: dict) -> str:
    """Writes `root/manifest.json` over every other file under `root` and returns the manifest's own SHA256."""
    files = {
        str(path.relative_to(root)): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != MANIFEST
    }
    (root / MANIFEST).write_text(json.dumps({**meta, "files": files}, indent=1, sort_keys=True) + "\n")
    return sha256(root / MANIFEST)


def read_manifest(root: Path, expected_sha256: str) -> dict:
    """The manifest of the capture at `root`, after checking it is the pinned one.

    Raises:
        ValueError: The manifest's SHA256 is not `expected_sha256`.
    """
    actual = sha256(root / MANIFEST)
    if actual != expected_sha256:
        msg = f"{root / MANIFEST} has SHA256 {actual}, the tests are pinned to {expected_sha256}"
        raise ValueError(msg)
    return json.loads((root / MANIFEST).read_text())


def check_file(root: Path, manifest: dict, name: str) -> Path:
    """`root/name` after checking its SHA256 against the manifest.

    Raises:
        ValueError: The file is not in the manifest or its contents changed.
    """
    expected = manifest["files"].get(name)
    if expected is None:
        raise ValueError(f"{name} is not part of the capture at {root}")
    path = root / name
    if sha256(path) != expected:
        raise ValueError(f"{path} does not match its manifest SHA256")
    return path
