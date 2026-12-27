# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""topk_large_indices' wide_rows_k1024 (the plain server's TKW regime) on the QSA block score row, k = 512.

- ``test_topk_wide_kwarg_correct``: on the allocated row (QWEN38_TKW_ALLOC / 4 blocks) with tied and untied bf16
  scores and NaN / +max garbage past an on-device bound, both forms keep distinct ids under the bound holding the
  reference top-k's values; wide_rows_k1024=False is bit for bit the call without it; on a row of at most 32 chunks
  of 512 (the fused K' 512 body) wide_rows_k1024=True is bit for bit False. Prints how often the two forms' id sets
  differ (equal scores at the k boundary).
- ``test_topk_wide_kwarg_timing``: traced µs per call, R = 1, both forms, whole row and bounded at a ladder of bounds
  (the crossover the regime threshold QWEN38_TOPK_WIDE_FROM_ROWS rests on). Skips under the watcher.

Env: QWEN38_FUSED_DEVICE_TEST=1; QWEN38_TKW_ALLOC (default 131072).
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.test_topk_wide_device import _bound, _row_values, _upload
from models.demos.blackhole.qwen38_flash_next.tests.test_verify_mixer_timing_device import _PARAMS, _free, _host, _timed
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

ALLOCATED_CONTEXT = int(os.environ.get("QWEN38_TKW_ALLOC", "131072"))
TIMING = not os.environ.get("TT_METAL_WATCHER")
NARROW_WIDTH = 32 * 512
K = qsa_module.BLOCK_TOPK
BOUNDS = (50, 512, 1000, 2000, 3000, 4000, 6000, 8000, 16000, 24000, 32000)


def _ids(mesh, host, valid, **form):
    scores = _upload(mesh, host.to(torch.bfloat16), ttnn.bfloat16)
    bound = _bound(mesh, valid)
    out = ttnn.experimental.topk_large_indices(scores, k=K, valid_length_tensor=bound, **form)
    ids = _host(out).to(torch.int64).flatten()[: min(valid, K)]
    _free(scores, bound, out)
    return ids


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_topk_wide_kwarg_correct(mesh_device):
    mesh = mesh_device
    blocks = ALLOCATED_CONTEXT // qsa_module.COMPRESS_RATIO
    generator = torch.Generator().manual_seed(43)
    big = torch.finfo(torch.bfloat16).max
    failures, set_differs, cases = [], 0, 0
    for levels in (4, 64, 0):
        for valid in (1, 50, 511, 700, 4000, 16000, 16384, 20000, 32000, blocks):
            if valid > blocks:
                continue
            values = _row_values(generator, levels, blocks).to(torch.bfloat16).float()
            host = values.clone()
            host[..., valid::2] = float("nan")
            host[..., valid + 1 :: 2] = big
            plain = _ids(mesh, host, valid)
            classic = _ids(mesh, host, valid, wide_rows_k1024=False)
            wide = _ids(mesh, host, valid, wide_rows_k1024=True)
            kept = min(valid, K)
            row = values.flatten()
            reference = torch.topk(row[:valid], kept).values
            checks = {}
            for name, ids in (("classic", classic), ("wide", wide)):
                in_range = bool(((ids >= 0) & (ids < valid)).all())
                distinct = len(set(ids.tolist())) == kept
                got = row[ids.clamp(0, blocks - 1)]
                checks[name] = in_range and distinct and torch.equal(got.sort(descending=True).values, reference)
            same_call = torch.equal(plain, classic)
            sets_equal = set(classic.tolist()) == set(wide.tolist())
            cases += 1
            set_differs += not sets_equal
            print(
                f"RESULT tkwk correct levels={levels} valid={valid}: classic {checks['classic']} wide {checks['wide']} "
                f"False==default {same_call} sets equal {sets_equal} order equal {torch.equal(classic, wide)}",
                flush=True,
            )
            if not (checks["classic"] and checks["wide"] and same_call):
                failures.append(("wide", levels, valid))
    for levels in (4, 0):
        for valid in (700, 9000, NARROW_WIDTH):
            values = _row_values(generator, levels, NARROW_WIDTH)
            values[..., valid:] = qsa_module.INDEXER_MASK_VALUE
            narrow = [_ids(mesh, values, valid, wide_rows_k1024=wide) for wide in (False, True)]
            same = torch.equal(narrow[0], narrow[1])
            print(f"RESULT tkwk narrow levels={levels} valid={valid}: True==False {same}", flush=True)
            if not same:
                failures.append(("narrow", levels, valid))
    print(f"RESULT tkwk correct failures={failures} id sets differ in {set_differs}/{cases} cases", flush=True)
    assert not failures, failures


@pytest.mark.skipif(not TIMING, reason="timed under the watcher are meaningless")
@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_topk_wide_kwarg_timing(mesh_device):
    mesh = mesh_device
    blocks = ALLOCATED_CONTEXT // qsa_module.COMPRESS_RATIO
    generator = torch.Generator().manual_seed(37)
    scores = _upload(mesh, torch.randn((1, 1, 1, blocks), generator=generator).to(torch.bfloat16), ttnn.bfloat16)
    for wide in (False, True):
        form = "k1024" if wide else "classic"
        _timed(
            mesh,
            f"tkwk R=1 width={blocks} full [{form}]",
            lambda: _free(ttnn.experimental.topk_large_indices(scores, k=K, wide_rows_k1024=wide)),
        )
        for valid in BOUNDS:
            if valid > blocks:
                continue
            bound = _bound(mesh, valid)
            _timed(
                mesh,
                f"tkwk R=1 width={blocks} bound={valid} [{form}]",
                lambda: _free(
                    ttnn.experimental.topk_large_indices(scores, k=K, valid_length_tensor=bound, wide_rows_k1024=wide)
                ),
            )
            _free(bound)
    _free(scores)
