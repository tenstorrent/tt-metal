# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENT stats_round_v2: run the selected loose cases once on the copy agrn_v2 (variants by env AGRN_V2) and save
every chip's output to $AGRN_DUMP_DIR/<case>.pt (bit-exact comparisons between variants, offline)."""
import os
from pathlib import Path

import pytest
import torch
import ttnn

from eval.golden_tests.all_gather_rms_norm.helpers import prepare_all_gather_rms_norm
from tests.ttnn.unit_tests.operations.all_gather_rms_norm.perf_experiments.stats_round_v2.perf_v2 import (
    _file_stem,
    _selected,
    all_gather_rms_norm,
    perf_mesh,  # noqa: F401
)


@pytest.mark.parametrize("inputs,axes,extras", _selected())
def test_dump(inputs, axes, extras, perf_mesh, request):
    call, check = prepare_all_gather_rms_norm(
        inputs, mesh_device=perf_mesh, extras=extras, op=all_gather_rms_norm, **axes
    )
    out = call()
    host = torch.stack([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)])
    d = Path(os.environ["AGRN_DUMP_DIR"])
    d.mkdir(parents=True, exist_ok=True)
    torch.save(host, d / f"{_file_stem(request.node.callspec.id)}.pt")
    check(out)
