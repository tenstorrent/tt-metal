# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The converted drafter's files onto the mesh (fused/dfly2/weights.py load_halves, load_dense; the first step of WP5
in hy4_specs/dfly2_device_spec.md section 6): every loader checks the stamp first, then the streams are allocated
one shard a chip. On the mock nothing runs: the files are read and the mesh tensors allocated.

    HY4_MOCK=1 HY4_DFLY2_WEIGHTS=<converted dir> HY4_DFLY_SHARD=<shard 245> HY4_HF_MODEL=<backbone> pytest <this file>
    (board, the lead's: HY4_DFLY2_BOARD=1 as well; the streams' bytes are then read back on two chips)

The stamp the run asks for is the configuration the directory was made in: the mechanical one (the preview's
backbone in $HY4_HF_MODEL) or the Hy4 one ($HY4_HF_MODEL = tencent/Hy4). Lines start with HY4_DFL.
"""

import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.dfly2 import weights as WT
from models.experimental.hy4_preview.fused.model.program import is_mock
from models.experimental.hy4_preview.tt import prefill_bridge as pb

OUT = os.environ.get("HY4_DFLY2_WEIGHTS")
BOARD = os.environ.get("HY4_DFLY2_BOARD") == "1"
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device", [(dict(pb.device_params()), (8, 4))], indirect=True, ids=["8x4"]
)


def chip_bytes(t) -> int:
    n = 1
    for d in tuple(ttnn.get_device_tensors(t)[0].shape):
        n *= int(d)
    return n


@galaxy
@pytest.mark.skipif(not (is_mock() or BOARD), reason="mock (HY4_MOCK=1) or HY4_DFLY2_BOARD=1")
@pytest.mark.skipif(
    not OUT or not (Path(OUT or ".") / WT.STAMP_FILE).is_file(), reason="HY4_DFLY2_WEIGHTS: no conversion"
)
@pytest.mark.timeout(0)
def test_load_on_the_mesh(mesh_device):
    source = WT.Source.from_shard()
    record = WT.check(OUT, WT.run_stamp(source, mechanical=True))
    want = record["stamp"]
    label = f"[{OUT}, configuration {want['configuration']}, backbone {want['backbone']['name']}]"
    t0 = time.time()
    halves = WT.load_halves(mesh_device, OUT, want)
    t1 = time.time()
    dense = [WT.load_dense(mesh_device, OUT, i, want) for i in range(len(WT.DRAFT_SLOTS))]
    t2 = time.time()
    assert set(halves) == set(WT.HALVES) and len(dense) == 5 and all(len(d) == 2 for d in dense)
    for name, t in halves.items():
        assert len(ttnn.get_device_tensors(t)) == WT.CHIPS, name
        assert tuple(ttnn.get_device_tensors(t)[0].shape)[-2:] == (4608, 256), (name, t.shape)
    if not is_mock():  # (the bytes on two chips against the files)
        for name, t in halves.items():
            for chip in (0, 31):
                got = ttnn.to_torch(ttnn.get_device_tensors(t)[chip]).float()
                file = ttnn.to_torch(ttnn.load_tensor(str(WT.half_path(OUT, name, chip)))).float()
                assert torch.equal(got.reshape(file.shape), file), (name, chip)
    logger.info(
        f"HY4_DFL {label}: the four hidden halves ({sum(chip_bytes(t) for t in halves.values())} values a chip) in "
        f"{t1 - t0:.1f} s, the five dense layers (containers {list(WT.DRAFT_SLOTS)}) in {t2 - t1:.1f} s, loaded onto "
        f"the {'mock ' if is_mock() else ''}mesh; every stamp checked first"
    )
    for t in list(halves.values()) + [s for d in dense for s in d]:
        ttnn.deallocate(t)
