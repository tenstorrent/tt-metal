# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""L1 input and output at large M: every program's circular buffers must fit below the caller's L1 tensors and the
output (automatmul's cb_room). Regression: ROWS sized its CBs against a fixed 1400 KB budget and ignored the room, so
shared_fused (2560 x 352, bf8 HiFi2) M=4096 with L1 I/O died in tt-metal ("circular buffers clash with L1 buffers"),
forced and on the auto plan."""
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

DTYPES = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}
PCC = {"bf16": 0.999, "bf8": 0.998}
L1 = ttnn.L1_MEMORY_CONFIG


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def _setup(device, M, K, N, wdt, fid):
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.experimental.automatmul.prepare_weight(device, w_t, dtype=DTYPES[wdt], math_fidelity=fid)
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=L1)
    return w, w_t, a, a_t


def _check(y, a_t, w_t, M, N, wdt, w):
    assert list(y.shape) == [1, 1, M, N]
    assert y.memory_config().buffer_type == ttnn.BufferType.L1
    p = pcc(ttnn.to_torch(y).float(), a_t.float() @ w_t.float())
    assert p >= PCC[wdt], f"PCC {p:.5f} < {PCC[wdt]} ({w.last_info.get('mode')})"


# (M, K, N, wdt, fid, plan): ROWS and 2D picks at large M; shared_fused M=4096 is the reported failure, the 2D points
# are the L1-I/O errors recorded by the A/B sweeps (lm_head, qkv4k, gdn_inproj bf16, ple_key)
POINTS = [
    (4096, 2560, 352, "bf8", "HiFi2", None),
    (4096, 2560, 352, "bf8", "HiFi2", "2D"),
    (4096, 2560, 256, "bf8", "HiFi2", None),
    (4096, 2560, 256, "bf8", "HiFi2", "ROWS"),
    (1024, 2560, 8192, "bf8", "HiFi2", None),
    (1024, 4096, 6144, "bf8", "LoFi", None),
    (1024, 2560, 4160, "bf16", "HiFi2", None),
    (2048, 2560, 2560, "bf16", "HiFi4", None),
]


@pytest.mark.parametrize("M, K, N, wdt, fid, plan", POINTS)
def test_l1_io_large_m(device, M, K, N, wdt, fid, plan):
    w, w_t, a, a_t = _setup(device, M, K, N, wdt, fid)
    y = ttnn.experimental.automatmul.matmul(a, w, plan=plan, memory_config=L1)
    _check(y, a_t, w_t, M, N, wdt, w)


def test_l1_io_rows_refused_when_it_does_not_fit(device):
    """Forced ROWS where its resident weight and activation do not fit beside the caller's L1 tensors: a planner
    refusal (ValueError), never a launch that clashes with the L1 buffers."""
    M, K, N = 4096, 2560, 352
    w, w_t, a, a_t = _setup(device, M, K, N, "bf8", "HiFi2")
    try:
        y = ttnn.experimental.automatmul.matmul(a, w, plan="ROWS", memory_config=L1)
    except ValueError as e:
        assert "ROWS" in str(e)
        return
    _check(y, a_t, w_t, M, N, "bf8", w)


@pytest.mark.parametrize("M, K, N, plan", [(4096, 2560, 352, None), (4096, 2560, 256, "ROWS")])
def test_l1_io_preallocated_output(device, M, K, N, plan):
    """The output preallocated in L1 before the call (its bytes are already in the memory view)."""
    w, w_t, a, a_t = _setup(device, M, K, N, "bf8", "HiFi2")
    y0 = ttnn.experimental.automatmul.matmul(a, w, plan=plan, memory_config=L1)
    out = ttnn.allocate_tensor_on_device(y0.spec, device)
    ttnn.deallocate(y0)
    y = ttnn.experimental.automatmul.matmul(a, w, plan=plan, output_tensor=out)
    _check(y, a_t, w_t, M, N, "bf8", w)
