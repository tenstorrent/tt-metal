# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The prepared-inputs file the demo reads and the capture stores."""

from dataclasses import fields

import torch

from models.experimental.alpamayo2_edge.common.inputs import ModelInputs, inputs_from, load_inputs, save_inputs


def _inputs() -> ModelInputs:
    """Every field filled with seeded values of a distinct shape, so a swapped or dropped field shows."""
    generator = torch.Generator().manual_seed(0)
    shapes = {name.name: (2 + index, 3) for index, name in enumerate(fields(ModelInputs))}
    return ModelInputs(**{name: torch.randn(shape, generator=generator) for name, shape in shapes.items()})


def test_inputs_file_round_trip(tmp_path):
    inputs = _inputs()
    save_inputs(inputs, tmp_path / "inputs.pt")
    loaded = load_inputs(tmp_path / "inputs.pt")
    for name, value in vars(inputs).items():
        assert torch.equal(getattr(loaded, name), value), name


def test_inputs_from_rejects_missing_fields(expect_error):
    data = vars(_inputs())
    del data["rope_deltas"]
    with expect_error(ValueError, "exactly the fields"):
        inputs_from(data)
