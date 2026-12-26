# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""sparse_sdpa with K tilize helpers (``SPARSE_SDPA_TILIZE_HELPERS=1``: an idle core per attended token gathers and
tilizes its K chunks; ``=2`` / ``=4``: also that many cores per token, each for its share of the V columns; + 8: two
helpers per token on alternate chunks) against the one-core form on the verify shape with synthetic inputs: the
attended rows bit for
bit and the padding rows zero, over repeated launches, then both forms timed.

Needs ``QWEN38_FUSED_DEVICE_TEST=1``; run it once under the watcher (``TT_METAL_WATCHER``)."""

import os
import traceback

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.test_sparse_sdpa_phases_device import _attend, _inputs, _timed

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a device")

ENV = "SPARSE_SDPA_TILIZE_HELPERS"
LAUNCHES = 3
# (label, valid keys per row, valid_tokens; 0 = every row)
CASES = [
    ("16K-R4", 2048, 4),
    ("16K-R1", 2048, 1),
    ("short-R4", 200, 4),
    ("partial-R2", 37, 2),
    ("one-key-R3", 1, 3),
    ("all-rows", 300, 0),
]
TIMED = os.environ.get("QWEN38_SDPA_HELPERS_TIMED", "1") == "1"
MODES = [m for m in os.environ.get("QWEN38_SDPA_HELPERS_MODES", "1,2,4,9,10,12").split(",") if m]
RING_ENV = "SPARSE_SDPA_HELPER_K_RING"
ABLATE_ENV = "SPARSE_SDPA_ABLATE"
PUSH_ENV = "SPARSE_SDPA_HELPER_PUSH"
# (helpers mode, helper gather ring depth (0: default), ablated compute phases, helper writes the tiles (else the
# partners read them))
TIMED_VARIANTS = [
    ("1", 0, 0, 1),
    ("2", 0, 0, 1),
    ("2", 15, 0, 0),
    ("4", 0, 0, 0),
    ("4", 15, 0, 0),
    ("2", 0, 15, 0),
    ("4", 15, 15, 0),
    ("10", 0, 15, 0),
    ("12", 0, 15, 0),
]


def _set(name, value):
    if value:
        os.environ[name] = str(value)
    else:
        os.environ.pop(name, None)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576, "trace_region_size": 20_000_000}], indirect=True)
def test_sparse_sdpa_tilize_helpers(device):
    failures = []
    for index, (label, keys, valid) in enumerate(CASES):
        try:
            q, kv, indices = _inputs(device, keys, seed=31 + index)
            rows = valid or 32
            os.environ.pop(ENV, None)
            reference = ttnn.to_torch(_attend(device, q, kv, indices, valid))
            for mode, push in [*[(m, 0) for m in MODES], ("2", 1)]:
                os.environ[ENV] = mode
                _set(PUSH_ENV, push)
                for launch in range(LAUNCHES):
                    got = ttnn.to_torch(_attend(device, q, kv, indices, valid))
                    equal = torch.equal(got[:, :, :rows], reference[:, :, :rows])
                    zeros = not torch.any(got[:, :, rows:] != 0)
                    finite = bool(torch.isfinite(got[:, :, :rows].float()).all())
                    worst = float((got[:, :, :rows].float() - reference[:, :, :rows].float()).abs().max())
                    print(
                        f"RESULT helpers {label} keys={keys} valid={valid} mode={mode} push={push} launch={launch} "
                        f"bitwise={equal} padding_zero={zeros} finite={finite} max_abs_diff={worst:.3e}"
                    )
                    if not (equal and zeros and finite):
                        failures.append(
                            f"{label} mode {mode} push {push} launch {launch}: bitwise={equal} zeros={zeros}"
                        )
            _set(PUSH_ENV, 0)
            if TIMED and keys in (2048, 200):
                for flag, ring, ablate, push in [("0", 0, 0, 0), *[(m, 0, 0, 0) for m in MODES], *TIMED_VARIANTS]:
                    os.environ[ENV] = flag
                    _set(RING_ENV, ring)
                    _set(ABLATE_ENV, ablate)
                    _set(PUSH_ENV, push)
                    step = lambda: ttnn.deallocate(_attend(device, q, kv, indices, valid))
                    tag = (
                        f"helpers {label} keys={keys} valid={valid} helpers={flag} ring={ring} ablate={ablate} "
                        f"push={push}"
                    )
                    if _timed(device, tag, step) is None:
                        failures.append(f"{label}: timing {tag} failed")
                _set(RING_ENV, 0)
                _set(ABLATE_ENV, 0)
                _set(PUSH_ENV, 0)
            os.environ.pop(ENV, None)
            for t in (q, kv, indices):
                ttnn.deallocate(t)
        except Exception as error:
            for name in (ENV, RING_ENV, ABLATE_ENV, PUSH_ENV):
                os.environ.pop(name, None)
            print(f"RESULT helpers {label} FAILED {type(error).__name__}: {str(error)[-3000:]}")
            traceback.print_exc()
            failures.append(f"{label}: {type(error).__name__}")
    print(f"RESULT helpers failures={failures}")
    assert not failures, failures
