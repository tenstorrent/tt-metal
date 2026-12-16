# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host regressions for Frozen 554541d6bae, galaxy_8x4-full."""

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.tests.v4.dsv41_inputs import accuracy_tokens, timing_tokens
from models.demos.deepseek_v3_d_p.tests.v4.golden import GoldenTrace


def test_token_boundaries(tmp_path, expect_error):
    path = tmp_path / "agentic_cc.json"
    record = {
        "name": "agentic_cc",
        "token_ids": [0, 7, 9],
        "n": 3,
        "sha256": "3cc8e202eaa951799d46367c03381a4bcd40801c6336b8a45a6e18462cb2d4a0",
    }
    path.write_text(json.dumps(record))
    torch.testing.assert_close(timing_tokens(path, 1), torch.tensor([0]))
    torch.testing.assert_close(timing_tokens(path, 3), torch.tensor([0, 7, 9]))
    for length in (-1, 0, 4, True):
        with expect_error(ValueError, "token count"):
            timing_tokens(path, length)

    # Corruption beyond the requested prefix still invalidates the trace.
    record["token_ids"][-1] = 8
    path.write_text(json.dumps(record))
    with expect_error(ValueError, "digest"):
        timing_tokens(path, 1)


def test_default_accuracy_prompt(expect_error):
    if not os.getenv("DSV41_HF") or not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_HF and DSV41_GOLDEN_CHUNK for native prompt parity")
    ids = accuracy_tokens(Path(os.environ["DSV41_HF"]))
    with expect_error(ValueError, "token count"):
        accuracy_tokens(Path(os.environ["DSV41_HF"]), 524288)
    golden = GoldenTrace(Path(os.environ["DSV41_GOLDEN_CHUNK"]).parent)
    torch.testing.assert_close(ids, golden.token_ids(56320)[0])
    assert (
        hashlib.sha256(json.dumps(ids.tolist()).encode()).hexdigest()
        == "eb27f5890ffbdbec89b69f1f67bc3001b5b6ac546efefc7f0b384407479f2035"
    )


def test_agentic_cc_prompt():
    if not os.getenv("DSV41_AGENTIC_CC"):
        pytest.skip("Set DSV41_AGENTIC_CC to the frozen input/texts/agentic_cc.json")
    path = Path(os.environ["DSV41_AGENTIC_CC"])
    # Digests of the Frozen ladder rung and the prefix through the last measured chunk.
    for length, expected in (
        (524288, "a0e6bc20db80e1360af9949613559d2413006e57e206fffa6deed8fc725f08e4"),
        (1039360 + 5120, "ef6cb0d85af0e148e06f3c76f0f8ffa65e8da04e59a1325c4976c10df9b3a5b4"),
    ):
        ids = timing_tokens(path, length)
        assert hashlib.sha256(json.dumps(ids.tolist()).encode()).hexdigest() == expected
