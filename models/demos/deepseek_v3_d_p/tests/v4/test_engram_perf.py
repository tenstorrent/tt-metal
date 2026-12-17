# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host work per EngramInputs call, after tokenizer and table setup and before device upload."""

import os

import pytest
import torch
from tokenizers import Tokenizer

from models.demos.common.prefill.checkpoints import resolve_checkpoint
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.gate import gate
from models.demos.deepseek_v3_d_p.tests.measure.timing import time_untraced
from models.demos.deepseek_v3_d_p.tests.v4.engram_fixtures import checkpoint  # noqa: F401 (pytest fixture)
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


@pytest.mark.parametrize("valid", [0, 4, 7], ids=["all-padding", "one-full-window", "repeated-window"])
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
        for layer, rows in outputs.items():
            assert_equal(rows[3], rows[4], name=f"L{layer} repeated four-token window")


def test_engram_work_full_chunk():
    work = engram_work(5120, 5120)
    assert work["token_lookups"] == 5120
    assert work["hash_products"] == 40960
    assert work["hash_xors"] == 30720
    assert work["remainders"] == work["offset_adds"] == 245760
    assert work["weight_bytes"] == work["dequant_multiplies"] == 60 * 2**20
    assert work["scale_bytes"] == 1966080
    assert work["output_bytes"] == 120 * 2**20


def test_engram_host_performance(capsys):
    """Repeat one full request on real tables. A 128-token period bounds first-touch I/O in CI."""
    root = resolve_checkpoint("deepseek-v4.1-flash", "1017")
    prepare = EngramInputs(root)
    vocab = Tokenizer.from_file(str(root / "tokenizer.json")).get_vocab_size()
    ids = torch.randint(vocab, (128,), generator=torch.Generator().manual_seed(41)).repeat(40)
    work = engram_work(len(ids), len(ids))

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        # Host calls are synchronous. The timer excludes checkpoint setup and warms the same rows.
        samples, (rows, history) = time_untraced(lambda: prepare(ids, valid=len(ids)), lambda: None)
        left, carry = prepare(ids[:2560], valid=2560)
        right, end = prepare(ids[2560:], valid=2560, history=carry)
        assert_equal(end, history, name="final history")
        assert sum(t.nbytes for t in rows.values()) == work["output_bytes"]
        for layer in (1, 14):
            assert_equal(torch.cat((left[layer], right[layer])), rows[layer], name=f"L{layer} resumed rows")
        # A contiguous copy reads and writes half the logical payload each. This is a
        # same-run reference for equal logical bytes, not a measurement of DRAM traffic.
        payload = work["weight_bytes"] + work["scale_bytes"] + work["output_bytes"]
        src = torch.ones(payload // 2, dtype=torch.uint8)
        dst = torch.empty_like(src)
        copy_ms, _ = time_untraced(lambda: dst.copy_(src), lambda: None)
    finally:
        torch.set_num_threads(previous_threads)

    best_ms, model_ms = min(samples), min(copy_ms)
    with capsys.disabled():
        print(
            f"Engram 5120, 4 CPU threads, {payload} logical bytes: "
            f"warm min {best_ms:.3f} ms, "
            f"{payload / best_ms / 1e6:.2f} logical GB/s, "
            f"copy model {model_ms:.3f} ms at {payload / model_ms / 1e6:.2f} GB/s, "
            f"{model_ms / best_ms:.2%} of same-run copy throughput for equal logical bytes"
        )
        # Blaze 50112194089 and 50115500197 plus three earlier runs gave 19 CPU minima from 173.346 to 209.146 ms.
        # Center on the midrange. Add one pooled within-batch SD (4.962 ms) to the radius and round up to 12%.
        target_ms = 191.2 if os.environ.get("DSV41_GATE_ENGRAM_CPU") == "1" else None
        gate("Engram 5120, 4 threads", {"CPU wall": (samples, best_ms, target_ms, 0.12)})
