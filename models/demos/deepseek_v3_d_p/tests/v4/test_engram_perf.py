# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host work per EngramInputs call, after tokenizer and table setup and before device upload."""

import pytest
import torch

from models.demos.deepseek_v3_d_p.tests.v4.test_engram import checkpoint  # noqa: F401 (pytest fixture)
from models.demos.deepseek_v3_d_p.tt.v4.engram import EngramInputs


def engram_work(valid, capacity, *, layers=2, heads=8, head_dim=256):
    """Logical counts for V4.1 Flash text. Defaults cover both Engram layers in one call.

    Each valid token looks up one compressed ID. Per layer, four products feed
    three rolling XORs shared by all heads. Each head applies a modulus and
    bucket offset for each order (2, 3, 4). One FP8 row has one E8M0 scale per
    32 elements. Repeated addresses count repeatedly. For U distinct (layer,
    row) pairs the table footprint is U * (head_dim + head_dim // 32) bytes.
    Neither quantity predicts mmap page traffic or cache misses. Only the
    returned BF16 rows include padding. History is three int64 IDs per request.
    """
    if not 0 <= valid <= capacity or min(layers, heads, head_dim) <= 0 or head_dim % 32:
        raise ValueError("Invalid Engram token count or table layout")
    rows_per_token = layers * 3 * heads
    rows = valid * rows_per_token
    return {
        "token_lookups": valid,
        "hash_products": valid * layers * 4,
        "hash_xors": valid * layers * 3,
        "remainders": rows,
        "offset_adds": rows,
        "weight_bytes": rows * head_dim,
        "scale_bytes": rows * (head_dim // 32),
        "dequant_multiplies": rows * head_dim,
        "output_bytes": capacity * rows_per_token * head_dim * 2,
        "history_bytes": 3 * 8,
    }


@pytest.mark.parametrize("valid", [0, 4, 7])
def test_engram_work_padded(checkpoint, valid):
    # This fixture encodes each row as two 32-element groups. Repeating
    # tokens saturates the four-token window without reducing logical work.
    ids = torch.ones(8, dtype=torch.long)
    outputs, history = EngramInputs(checkpoint)(ids, valid=valid)
    work = engram_work(valid, len(ids), heads=1, head_dim=64)
    assert work["history_bytes"] == history.nbytes
    assert work["output_bytes"] == sum(t.nbytes for t in outputs.values())
    decoded = sum(t[:valid].numel() for t in outputs.values())
    assert work["weight_bytes"] == work["dequant_multiplies"] == decoded
    assert work["scale_bytes"] == decoded // 32
    assert work["remainders"] == work["offset_adds"] == decoded // 64
    if valid > 4:
        assert all(torch.equal(t[3], t[4]) for t in outputs.values())


def test_engram_work_full_chunk():
    work = engram_work(5120, 5120)
    assert work["token_lookups"] == 5120
    assert work["hash_products"] == 40960
    assert work["hash_xors"] == 30720
    assert work["remainders"] == work["offset_adds"] == 245760
    assert work["weight_bytes"] == work["dequant_multiplies"] == 60 * 2**20
    assert work["scale_bytes"] == 1966080
    assert work["output_bytes"] == 120 * 2**20
