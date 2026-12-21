# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.bringup.grouped_matmul row_split on one chip (rf-pstep lane, DSV41_RFP_WO_ROWS): the unit cases of
ttnn/ttnn/bringup/grouped_matmul_ttnn/tests/unit/test_grouped_matmul.py (row_split == row_split 1 bit for bit, the w_k0 and
base cases unchanged) on a 1 x 1 mesh, plus a repeat loop of the served shape (GMM_ROWS_LOOP calls, every output equal)."""

import os

import pytest
import torch


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.timeout(3600)
@torch.no_grad()
def test_gmm_rows_onechip(mesh_device):
    from ttnn.bringup.grouped_matmul_ttnn.tests.unit import test_grouped_matmul as T

    md = mesh_device
    for case, name in zip(T.CASES, T.IDS):
        T.check(md, *case)
        print(f"GR base {name} ok", flush=True)
    T.check_w_k0(md, 1, 1280, 4096, 1024, 512, 4, 2)
    print("GR w_k0 ok", flush=True)
    for case, name in zip(T.ROW_CASES, T.ROW_IDS):
        T.check_rows(md, *case)
        print(f"GR rows {name} ok", flush=True)
    n = int(os.environ.get("GMM_ROWS_LOOP", "2000"))
    if n:
        # GMM_ROWS_LOOP_CFG = "block_w,depth,row_split,wsplit" (the served shape's config under test)
        bw, depth, rs, ws = (int(v) for v in os.environ.get("GMM_ROWS_LOOP_CFG", "4,4,10,0").split(","))
        T.check_rows(md, 1, 1280, 4096, 1024, 512, bw, depth, (11, 10), rs, reps=n, wsplits=(bool(ws),))
        print(f"GR loop {n} bw {bw} depth {depth} R {rs} wsplit {ws} ok", flush=True)
    print("GR_DONE", flush=True)
