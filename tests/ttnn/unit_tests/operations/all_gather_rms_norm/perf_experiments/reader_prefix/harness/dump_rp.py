# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENT reader_prefix: run loose cases / golden cells on the op copy agrn_rp (variant from env AGRN_RP), check
them against the golden reference AND dump every device's output to $AGRN_DUMP/<idx>.pt, so two variants can be
compared bit for bit offline (compare_dumps.py). AGRN_CELLS: ';'-separated regexes over golden cell ids."""

import hashlib
import os
import re
from pathlib import Path

import pytest
import torch
import ttnn

from eval.golden_tests.all_gather_rms_norm.helpers import prepare_all_gather_rms_norm
from eval.golden_tests.all_gather_rms_norm.test_golden import _loose_cases, _parametrize_cases

if os.environ.get("AGRN_EXP_OP", "rp") == "rpc":
    from ttnn.operations.all_gather_rms_norm.perf_experiments.reader_prefix.agrn_rpc import all_gather_rms_norm as op
else:
    from ttnn.operations.all_gather_rms_norm.perf_experiments.reader_prefix.agrn_rp import all_gather_rms_norm as op

DUMP = Path(os.environ.get("AGRN_DUMP", "/tmp/agrn_rp_dump"))


def _cells():
    pats = [re.compile(p) for p in os.environ.get("AGRN_CELLS", "").split(";") if p]
    if not pats:
        return []
    sel = [c for c in _parametrize_cases() if all(p.search(c.id) for p in pats)]
    return sel[:: int(os.environ.get("AGRN_CELL_EVERY", "1"))]


def _dump(out, name):
    DUMP.mkdir(parents=True, exist_ok=True)
    ts = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)]
    torch.save(ts, DUMP / f"{hashlib.sha1(name.encode()).hexdigest()[:12]}.pt")
    with open(DUMP / "index.txt", "a") as f:
        f.write(f"{hashlib.sha1(name.encode()).hexdigest()[:12]} {name}\n")


@pytest.mark.parametrize("inputs,axes", _cells())
def test_dump_cell(inputs, axes, mesh_device, request):
    call, check = prepare_all_gather_rms_norm(inputs, mesh_device=mesh_device, op=op, **axes)
    out = call()
    check(out)
    _dump(out, request.node.callspec.id)


@pytest.mark.parametrize("inputs,axes,extras", _loose_cases())
def test_dump_loose(inputs, axes, extras, mesh_device, request):
    call, check = prepare_all_gather_rms_norm(inputs, mesh_device=mesh_device, extras=extras, op=op, **axes)
    out = call()
    check(out)
    _dump(out, "loose-" + request.node.callspec.id)
