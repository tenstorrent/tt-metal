# SPDX-License-Identifier: Apache-2.0
"""Only keyed digests cross the boundary between the two CI processes."""
import hashlib
from pathlib import Path

root = Path("/tmp/pathb-qwen-cache")
marker = root / ".audit"
receipt = root / ".receipts"


def digest(secret, rid, index, token):
    message = f"{rid}:{index}:{token}".encode()
    return hashlib.blake2s(message, key=secret, digest_size=16).hexdigest()
