# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""V4.1 Flash mHC, one 160-token slice with an identity sublayer on one Blackhole."""

import os
from math import prod
from pathlib import Path
from statistics import median

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint
from models.demos.deepseek_v3_d_p.reference.mhc.mhc_reference import MHCConfig
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN, gate
from models.demos.deepseek_v3_d_p.tests.measure.timing import free, time_untraced
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, time_traced
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import TtMHCWrap
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program, require_realtime_profiler
from tt_py_test_utils_common.utility_functions import skip_with_llk_assert, skip_with_watcher

pytestmark = [run_for_blackhole(), pytest.mark.use_module_device]


@pytest.fixture
def handoff(device):
    cfg = MHCConfig(dim=5120, norm_eps=1e-20)
    tokens, width = 160, cfg.n * cfg.dim
    rng = torch.Generator().manual_seed(41)
    fn = torch.randn(cfg.mix_hc, width, generator=rng) * 0.02
    base = torch.randn(cfg.mix_hc, generator=rng)
    wrap = TtMHCWrap(device, cfg, fn, base, torch.full((3,), 0.1))

    def upload(tensor):
        return ttnn.from_torch(tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.float32)

    streams = upload(torch.randn(1, 1, tokens, width, generator=rng))
    carry = upload(torch.rand(1, 1, tokens, cfg.n, generator=rng))

    def step():
        return wrap.forward_with_pre(streams, carry, lambda hidden: hidden)

    # Mandatory FP32 traffic for a fused block. Read parameters once and read and
    # write both states once. Include tile padding but exclude intermediate spills.
    def elements(t):
        return prod(t.padded_shape)

    payload = 4 * (elements(wrap.fn_T) + elements(wrap.consts) + 2 * (elements(streams) + elements(carry)))
    yield step, payload
    free([streams, carry, wrap.fn_T, wrap.consts])


@pytest.fixture
def fused_native(device):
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

    def native():
        return wrap.post_norm(streams, h, coefficients, gamma)

    # DRAM payload scheduled by reader/writer_mhc_post_norm and the interleaved Sinkhorn kernels.
    # The five physical workers multicast one projection copy. Each row reads the live BF16 gamma row and one set of
    # constants. Every 256-channel block reads all three coefficient tiles for its row.
    row_tiles = tokens // 32
    blocks = cfg.dim // 256
    coefficient_elements = sum(prod(t.padded_shape) for t in coefficients)
    fp32 = (
        2 * prod(streams.padded_shape)
        + prod(wrap.fn_T.padded_shape)
        + row_tiles * prod(wrap.consts.padded_shape)
        + (blocks + 1) * coefficient_elements  # Repeated reads plus three Sinkhorn outputs.
        + 2 * tokens * 32  # Padded 24-wide logits written and read back.
    )
    bf16 = 2 * prod(h.padded_shape) + row_tiles * cfg.dim
    yield native, wrap, 4 * fp32 + 2 * bf16
    free([streams, h, *coefficients, gamma, wrap.fn_T, wrap.consts])


@pytest.fixture
def fused_handoff(fused_native):
    native, wrap, payload = fused_native

    def step():
        updated, normalized, mixes = native()
        return updated, normalized, *wrap.split_sinkhorn(mixes)

    return step, payload


@pytest.fixture(params=["mix", "engram"])
def post_norm_case(request, device, fused_native):
    native, wrap, _ = fused_native
    if request.param == "mix":
        yield native, False
        return

    rng = torch.Generator().manual_seed(19)

    def put(rows, width, dtype):
        tensor = torch.randn(1, 1, rows, width, generator=rng)
        return ttnn.from_torch(tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype)

    fp32, bf16 = ttnn.float32, ttnn.bfloat16
    args = put(160, 20480, fp32), put(160, 25600, bf16), put(160, 4, fp32), put(160, 4, fp32), put(1, 5120, bf16)
    yield lambda: wrap.engram_norm(*args), True
    free(args)


def test_mhc_post_norm_is_deterministic(device, post_norm_case):
    native, _ = post_norm_case
    for tensor in native():
        ttnn.copy(tensor, ttnn.empty_like(tensor))
    failure = check_determinism(device, native, lambda: TracedStep(device, native))
    assert failure is None, failure


def test_mhc_is_deterministic(device, handoff):
    step, _ = handoff
    # Compile the checker's FP32 and BF16 copies before their first post-capture use.
    for tensor in step():
        ttnn.copy(tensor, ttnn.empty_like(tensor))
    failure = check_determinism(device, step, lambda: TracedStep(device, step))
    assert failure is None, failure


@pytest.mark.parametrize("path", ["handoff", "fused_handoff"])
def test_mhc_performance(device, path, request, capsys):
    step, payload = request.getfixturevalue(path)
    fused = path == "fused_handoff"
    fields = ("streams", "normalized", "pre", "post", "comb") if fused else ("streams", "carry")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    eager, output = time_untraced(step, lambda: ttnn.synchronize_device(device))
    try:
        expected = [ttnn.to_torch(t) for t in output]
    finally:
        free(output)
    gate_profile = os.getenv("DSV41_GATE_MHC")
    with TracedStep(device, step) as traced:
        traced.capture()
        if fused or gate_profile == "bh_sc1":
            replay = [time_traced(traced)[0] for _ in range(10)]
        else:
            replay = time_traced(traced)
        for name, ref, got in zip(fields, expected, traced.output, strict=True):
            assert_equal(ref, ttnn.to_torch(got), name=name, bitwise=True)

    # Blackhole peak DRAM GB/s from ttnn/core/operation.cpp. These ratios compare
    # the compulsory I/O floor with synchronized wall time, including dispatch.
    floor_ms = payload / (512 * 1e6)
    samples = {"untraced": eager, "traced": replay}
    # Galaxy Rev B, 1.35 GHz. Both paths consume the optimized interleaved
    # four-stream Sinkhorn. Time the minimum of ten synchronized calls per mode.
    targets = {}
    if gate_profile == "bh_sc1" or (gate_profile == "1" and fused):
        targets = {"untraced": 0.234, "traced": 0.197} if fused else {"untraced": 0.389, "traced": 0.359}
    elif gate_profile == "1":
        # Preserve the high-power Blaze profile and its one-replay measurement.
        # Run 50195726191, job 154808000553, medians from five processes.
        targets = {"untraced": 0.583, "traced": 0.358}
    results = {mode: (times, min(times), targets.get(mode), MARGIN[mode]) for mode, times in samples.items()}
    with capsys.disabled():
        print(
            f"mHC clock {clock.status}, {payload} B, DRAM floor {floor_ms:.6f} ms, "
            f"eager {floor_ms/min(eager):.2%}, traced {floor_ms/min(replay):.2%}, "
            f"gap {min(eager)-min(replay):.3f} ms"
        )
        gate(f"mHC {path} 160", results)


def post_norm_resource_floors(tokens, width, grid, engram):
    # Each worker processes a 32x256 block. Full row tiles read the FP32 projection weights
    # through multicast. Count on-device DRAM traffic (including all padded coefficient and logit tiles).
    rows, blocks = tokens // 32, (width + 255) // 256
    workers = min(rows * blocks, grid.x * grid.y)
    traffic = 2 * tokens * 4 * width * 4 + 2 * tokens * width * 2
    # On the calibrated Galaxy the five vertically adjacent workers share each FP32
    # weight page. A harvested topology with a discontinuity uses rows independent reads.
    weight_reads = 4 * width * 32 * 4
    traffic += weight_reads + rows * (width * 2 + blocks * (2 if engram else 3) * 4096 + 4096)
    # Optimistic 1.35-GHz Blackhole floors. Matrix projection pads its 24 outputs to 32,
    # HiFi4 issues 1,024 FLOPs/core/cycle. A 32-lane SFPU needs at least 5 terms per
    # updated stream and 4 for collapse. Omit loads/stores, RMS, peer reduction and stalls.
    return {
        "DRAM": traffic / 512,
        "matrix": (2 * tokens * 4 * width * 32) / (workers * 1024 * 1.35),
        "SFPU": tokens * width * (4 * (2 if engram else 5) + 4) / (workers * 32 * 1.35),
    }


@pytest.mark.requires_host_iommu
@skip_with_watcher("Watcher changes device timing")
@skip_with_llk_assert("LLK asserts change device timing")
def test_mhc_post_norm_performance(device, post_norm_case):
    require_realtime_profiler("Flash post-normalization")
    tokens, width = 160, 5120
    native, engram = post_norm_case

    def run():
        for _ in range(11):
            native()

    _, records = profile_realtime_program(device, run, collect_all=True)
    samples = [
        r["duration_ns"]
        for r in sorted(records, key=lambda r: r["runtime_id"])
        if any("compute/mhc_post_norm.cpp" in src for src in r["kernel_sources"])
    ]
    assert len(samples) == 11, samples
    measured = median(samples[1:])
    bounds = post_norm_resource_floors(tokens, width, device.compute_with_storage_grid_size(), engram)
    limit = max(bounds, key=bounds.get)
    print(
        f"post_norm {measured:.0f} ns, samples {samples[1:]}, model floors ns {bounds}, "
        f"full-overlap limit {limit}, utilization { {k: round(v/measured, 3) for k,v in bounds.items()} }"
    )
    # BH Galaxy Rev B at 1.35 GHz, median of ten launches after warmup.
    target_ns = 130_424 if engram else 132_031
    assert 0.90 * target_ns <= measured <= 1.10 * target_ns, (measured, target_ns)


@pytest.fixture
def sinkhorn_case(fused_native):
    native, wrap, _ = fused_native
    states, normalized, mixes = native()
    free([states, normalized])
    yield lambda: wrap.split_sinkhorn(mixes), wrap.iters
    free(mixes)


def test_sinkhorn_is_deterministic(device, sinkhorn_case):
    step, _ = sinkhorn_case
    for out in step():
        ttnn.copy(out, ttnn.empty_like(out))
    failure = check_determinism(device, step, lambda: TracedStep(device, step))
    assert failure is None, failure


@pytest.mark.requires_host_iommu
@skip_with_watcher("Watcher changes device timing")
@skip_with_llk_assert("LLK asserts change device timing")
def test_sinkhorn_performance(device, sinkhorn_case):
    require_realtime_profiler("Flash four-stream Sinkhorn")
    step, iters = sinkhorn_case

    def run():
        for _ in range(11):
            step()

    _, records = profile_realtime_program(device, run, collect_all=True)
    samples = [
        r["duration_ns"]
        for r in sorted(records, key=lambda r: r["runtime_id"])
        if any("compute/mhc_split_sinkhorn_compute.cpp" in src for src in r["kernel_sources"])
    ]
    assert len(samples) == 11, samples
    measured = median(samples[1:])
    # Interleaved 160-token caller: five workers, one tile row each. Each worker
    # loads eight constant tiles and one input, and writes three padded FP32 tiles.
    # Three selector matmuls and two normalization matmuls per iteration issue
    # padded 32x32 tiles at HiFi4. Exclude packing, SFPU, local FIFO and dispatch.
    tokens, tile = 160, 32
    workers = tokens // tile
    floors = {
        "DRAM": workers * (8 + 1 + 3) * tile**2 * 4 / 512,
        "matrix": 2 * tile**3 * (3 + 2 * iters) / (1024 * 1.35),
    }
    print(
        f"sinkhorn {measured:.0f} ns, samples {samples[1:]}, floors ns {floors}, "
        f"limit {max(floors, key=floors.get)}, utilization { {k: round(v/measured, 3) for k,v in floors.items()} }"
    )
    target_ns = 42_582
    assert 0.90 * target_ns <= measured <= 1.10 * target_ns, (measured, target_ns)
