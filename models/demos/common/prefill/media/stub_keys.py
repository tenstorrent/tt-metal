# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Media keys of the test producer's synthetic images: the key carries the image's token count, so a stub
embedding reader can rebuild the image's value from the key alone."""

import math
import struct

from models.demos.common.prefill.prefill_chunk import MEDIA_KEY_BYTES

_STUB_KEY = struct.Struct("<4sII")
_STUB_MAGIC = b"STUB"


def stub_media_key(num_tokens: int, index: int) -> bytes:
    return _STUB_KEY.pack(_STUB_MAGIC, num_tokens, index).ljust(MEDIA_KEY_BYTES, b"\0")


def stub_token_grid(num_tokens: int) -> tuple[int, int]:
    """A stub image's token rows and columns: the rows are the largest divisor of the token count up to its square root,
    so the image is as square as its count allows."""
    rows = max(r for r in range(1, math.isqrt(num_tokens) + 1) if num_tokens % r == 0)
    return rows, num_tokens // rows


def stub_key_tokens(media_key: bytes) -> int:
    """The token count a stub key carries; ValueError for any other key."""
    magic, num_tokens, _ = _STUB_KEY.unpack_from(media_key)
    if magic != _STUB_MAGIC:
        raise ValueError(f"not a stub media key: {media_key.hex()}")
    return num_tokens
