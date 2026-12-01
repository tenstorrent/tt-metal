# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The prepared-inputs file the demo reads and the capture stores."""

import torch

from models.experimental.alpamayo2_edge.common.inputs import inputs_from, load_inputs, save_inputs
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.validation import cases


def test_inputs_file_round_trip(tmp_path):
    inputs = inputs_from(load(cases.INPUTS)["16x9"])
    save_inputs(inputs, tmp_path / "inputs.pt")
    loaded = load_inputs(tmp_path / "inputs.pt")
    for name, value in vars(inputs).items():
        assert torch.equal(getattr(loaded, name), value), name


def test_inputs_from_rejects_missing_fields(expect_error):
    fields = dict(load(cases.INPUTS)["16x9"])
    del fields["rope_deltas"]
    with expect_error(ValueError, "exactly the fields"):
        inputs_from(fields)
