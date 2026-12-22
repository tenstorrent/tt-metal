# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""V4.1 Flash mHC, one real 160-token attention-to-FFN transition on one Blackhole."""

import os
from math import prod
from pathlib import Path

import pytest
from safetensors import safe_open

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint
from models.demos.deepseek_v3_d_p.reference.mhc.mhc_reference import MHCConfig
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.timing import free, time_untraced
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, time_traced
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import TtMHCWrap
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

pytestmark = [run_for_blackhole(), pytest.mark.use_module_device]


@pytest.fixture
def handoff(device):
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK and DSV41_HF for Flash checkpoint timing")
    checkpoint = FlashCheckpoint(Path(os.environ["DSV41_HF"]))
    checkpoint.verify_revision()
    text = checkpoint.text
    cfg = MHCConfig(
        dim=text["hidden_size"],
        n=text["hc_mult"],
        sinkhorn_iters=text["hc_sinkhorn_iters"],
        eps=text["hc_eps"],
        norm_eps=text["rms_norm_eps"],
    )
    keys = [f"layers.2.{key}" for key in ("hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale", "ffn_norm.weight")]
    weights = checkpoint.load(*keys)
    wrap = TtMHCWrap(device, cfg, *(weights[key] for key in keys[:3]))

    def upload(tensor, dtype=ttnn.float32):
        rows = tensor.contiguous().reshape(1, 1, -1, tensor.shape[-1])
        return ttnn.from_torch(rows, layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype)

    gamma = upload(weights[keys[3]].bfloat16(), ttnn.bfloat16)
    tokens = 160
    with safe_open(Path(os.environ["DSV41_GOLDEN_CHUNK"]) / "layer_02.safetensors", framework="pt") as taps:
        streams = upload(taps.get_slice("in")[:tokens, : cfg.n * cfg.dim])
        h = upload(taps.get_slice("attn_out")[:tokens].bfloat16(), ttnn.bfloat16)
        coefficients = tuple(upload(t) for t in taps.get_slice("attn_hc")[:tokens].split([4, 4, 16], dim=-1))

    def step():
        updated, normalized, mixes = wrap.post_norm(streams, h, coefficients, gamma)
        return updated, normalized, *wrap.split_sinkhorn(mixes)

    # DRAM payload scheduled by reader/writer_mhc_post_norm and the interleaved Sinkhorn kernels.
    # Each 32-token row reads the projection, only the live BF16 gamma row and one set of
    # constants. Every 256-channel block reads all three coefficient tiles for its row.
    row_tiles = tokens // 32
    blocks = cfg.dim // 256
    coefficient_elements = sum(prod(t.padded_shape) for t in coefficients)
    fp32 = (
        2 * prod(streams.padded_shape)
        + row_tiles * (prod(wrap.fn_T.padded_shape) + prod(wrap.consts.padded_shape))
        + (blocks + 1) * coefficient_elements  # Repeated reads plus three Sinkhorn outputs.
        + 2 * tokens * 32  # Padded 24-wide logits written and read back.
    )
    bf16 = 2 * prod(h.padded_shape) + row_tiles * cfg.dim
    yield step, 4 * fp32 + 2 * bf16
    free([streams, h, *coefficients, gamma, wrap.fn_T, wrap.consts])


def test_mhc_performance(device, handoff, request, capsys):
    step, payload = handoff
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    eager, output = time_untraced(step, lambda: ttnn.synchronize_device(device))
    try:
        expected = [ttnn.to_torch(t) for t in output]
    finally:
        free(output)
    with TracedStep(device, step) as traced:
        traced.capture()
        replay = [time_traced(traced)[0] for _ in range(10)]
        for name, ref, got in zip(
            ("streams", "normalized", "pre", "post", "comb"), expected, traced.output, strict=True
        ):
            assert_equal(ref, ttnn.to_torch(got), name=name, bitwise=True)

    # Blackhole peak DRAM GB/s from ttnn/core/operation.cpp. These ratios compare
    # scheduled payload (excluding NoC scratch transfers) with wall time including dispatch.
    floor_ms = payload / (512 * 1e6)
    samples = {"eager": eager, "traced": replay}
    with capsys.disabled():
        for mode, times in samples.items():
            print(
                f"mHC 160 {mode}, CPU clock {clock.status}, synchronized ms {times}, "
                f"{payload} B scheduled DRAM I/O, DRAM floor {floor_ms:.6f} ms, "
                f"effective peak fraction {floor_ms / min(times):.2%}"
            )
