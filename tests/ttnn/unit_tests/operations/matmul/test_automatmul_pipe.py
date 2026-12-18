# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul PIPE (GCB3, DESIGN.md 2.74): tt-metal's matmul / linear with prefetcher_pipes, served natively.

The calls are tt-metal's own prefetcher-pipe tests' calls (tests/ttnn/unit_tests/operations/transformers/
test_prefetcher_worker_pipes.py, test_prefetcher_BH_tensor_large.py: their layouts, weights, pipes and program configs),
with amm.matmul / amm.linear as the consumer; every output is checked against torch, and a second run must hit the
program cache. Worker-sender pipes are fed by ttnn.dram_prefetcher on its own sub-device, DRAM-sender pipes by the
tensor prefetcher (queue_tensor_prefetcher_request, as prefetch_and_linear queues it). "mix" runs alternate automatmul's
and tt-metal's consumer on one set of pipes (each leaves the pipe's durable cursor where the other starts)."""
import pytest
import torch

import ttnn
from loguru import logger

from models.common.utility_functions import is_blackhole
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_pcc
from tests.ttnn.unit_tests.operations.prefetcher_common import (
    make_tensor_prefetcher_pipes,
    round_up,
    tensor_prefetcher_session,
)
from tests.ttnn.unit_tests.operations.prefetcher_support import require_tensor_prefetcher
from tests.ttnn.unit_tests.operations.transformers.test_prefetcher_worker_pipes import (
    _TWO_TENSORS,
    _GatherLayout,
    _Layout,
    _make_pipes,
    _make_weights,
    _matmul_program_config,
    _prefetcher_sub_devices,
    _ring_size,
)
from tests.ttnn.unit_tests.operations.transformers.test_prefetcher_BH_tensor_large import (
    _mcast_in0_pipe_setup,
    _streaming_gather_in0_setup,
)

import ttnn._experimental.automatmul as amm
from ttnn._experimental.automatmul import _debug as amm_debug

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")


def _ckc(device, hifi4=True, fp32=True):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4 if hifi4 else ttnn.MathFidelity.LoFi,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32,
        packer_l1_acc=True,
    )


def _check(label, expected, tt_out, thr):
    passing, s = comp_pcc(expected, ttnn.to_torch(tt_out).float(), thr)
    logger.info(f"[{label}] {s}")
    assert passing, f"{label}: {s}"


def _consume(use_amm, a, w, pipes, pc, **kw):
    """the consumer: automatmul's (amm.linear) or tt-metal's (ttnn.linear)"""
    if use_amm:
        return amm.linear(a, w, program_config=pc, prefetcher_pipes=pipes, **kw)
    return ttnn.linear(a, w, program_config=pc, prefetcher_pipes=pipes, **kw)


def _prefetch_and_linear(use_amm, setup, pipes, pc, **kw):
    """prefetch_and_linear (ttnn/_experimental/tensor_prefetcher_matmul.py) with either consumer: queue the tensor
    prefetcher's request (identity rotation with stream_in1), then the consuming linear"""
    a, w = setup["tt_act"], setup["tt_weight"]
    bc = ttnn.experimental.tensor_prefetcher_block_count_for_matmul_1d(pc, w, prefetcher_pipes=pipes)
    req = (w, bc, list(range(bc))) if pc.stream_in1 else (w, bc)
    ttnn.experimental.queue_tensor_prefetcher_request(a.device(), [req], prefetcher_pipes=pipes, capture_into_trace=True)
    try:
        return _consume(use_amm, a, w, pipes, pc, **kw)
    except Exception:
        # GCB4 (Galaxy 292361): a consumer that raises on the host after the request was queued leaves that layer in
        # the pipes; the tensor prefetcher's DRAM senders then wait for its credits forever and stop_tensor_prefetcher
        # (the session's teardown) never returns. Drain the layer with the other consumer, then re-raise.
        _consume(not use_amm, a, w, pipes, pc, **kw)
        ttnn.synchronize_device(a.device())
        raise


# ---------------------------------------------------------------- worker-sender pipes (ttnn.dram_prefetcher)


def _worker_mcast(device, layout, num_layers, consumers):
    """test_prefetcher_worker_pipes._check_matmuls with the consumers given per call (True: automatmul)"""
    entry_sizes = [layout.entry_size(dtype, pcn) for dtype, pcn in _TWO_TENSORS]
    space, pipes = _make_pipes(device, layout, _ring_size(entry_sizes))
    runs = [_make_weights(device, layout, _TWO_TENSORS, num_layers, seed=run) for run in range(2)]
    M, K = ttnn.TILE_SIZE, layout.k_tiles * ttnn.TILE_SIZE
    pt_act = torch.randn(1, 1, M, K)
    tt_act = ttnn.from_torch(pt_act, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pcs = [_matmul_program_config(layout, pcn) for _, pcn in _TWO_TENSORS]
    ckc = _ckc(device)
    nt = len(_TWO_TENSORS)
    entries = []
    with _prefetcher_sub_devices(device, layout) as sd:
        for run, (pt_w, tt_w, tt_addrs) in enumerate(runs):
            ttnn.dram_prefetcher(tt_w[:nt] + [tt_addrs], num_layers, prefetcher_pipes=pipes)
            device.set_sub_device_stall_group([sd])
            outs = []
            for layer in range(num_layers):
                for t in range(nt):
                    i = layer * nt + t
                    use_amm = consumers[i % len(consumers)]
                    f = amm.matmul if use_amm else ttnn.matmul
                    outs.append(f(tt_act, tt_w[i], program_config=pcs[t], memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                  compute_kernel_config=ckc, sub_device_id=sd, prefetcher_pipes=pipes))
            ttnn.synchronize_device(device)
            device.reset_sub_device_stall_group()
            entries.append(device.num_program_cache_entries())
            for i, y in enumerate(outs):
                _check(f"worker mcast recv={layout.recv_per_reader} run={run} call={i}", pt_act.float() @ pt_w[i].float(),
                       y, 0.999)
    assert entries[1] == entries[0], f"second run built new programs: {entries}"


@pytest.mark.parametrize("num_layers", [1, 2], ids=["1layer", "2layers"])
@pytest.mark.parametrize("recv_per_reader", [1, 2], ids=["1recv", "2recv"])
def test_pipe_worker_mcast(device, recv_per_reader, num_layers):
    """mcast_in0 over worker-sender pipes (DRAM interleaved activation and output), two weights of different entry
    sizes per layer: every tensor switch re-sizes the pipes"""
    _worker_mcast(device, _Layout(device, recv_per_reader), num_layers, [True])


def test_pipe_worker_mcast_mix(device):
    """automatmul's and tt-metal's consumers alternate on one set of pipes"""
    _worker_mcast(device, _Layout(device, recv_per_reader=2), 2, [True, False, False, True])


@pytest.mark.parametrize("stream_order", [False], ids=["k_order"])
def test_pipe_worker_gather_inside_ring(device, stream_order):
    """test_prefetcher_worker_pipes.test_worker_pipes_gather_in0_matmul_senders_inside_ring: gather_in0 over
    worker-sender pipes whose senders sit inside the ring's bounding box (not a rectangle), K order, two layers in a ring
    of a layer and a half more"""
    layout = _GatherLayout(device, recv_per_reader=2)
    num_layers = 2
    dtype, pcn = _TWO_TENSORS[0]
    ring_size = round_up((2 * layout.num_blocks + 3) * layout.entry_size(dtype, pcn) // 2, ttnn.get_l1_alignment())
    _space, pipes = _make_pipes(device, layout, ring_size)
    pt_w, tt_w, tt_addrs = _make_weights(device, layout, [(dtype, pcn)], num_layers)
    M, K, N = ttnn.TILE_SIZE, layout.k_tiles * ttnn.TILE_SIZE, layout.num_blocks * pcn * ttnn.TILE_SIZE

    def ring_sharded(width):
        return ttnn.create_sharded_memory_config(shape=(M, width), core_grid=layout.receiver_cores,
                                                 strategy=ttnn.ShardStrategy.WIDTH,
                                                 orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                 use_height_and_width_as_shard_shape=True)

    pt_act = torch.randn(1, 1, M, K)
    tt_act = ttnn.from_torch(pt_act, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             memory_config=ring_sharded(K // layout.num_blocks))
    grid = device.compute_with_storage_grid_size()
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y), in0_block_w=layout.in0_block_w, out_subblock_h=1,
        out_subblock_w=pcn, per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=False,
        gather_in0=True, hop_cores=ttnn.CoreRangeSet([]), num_global_cb_receivers=1, untilize_out=False,
        stream_in1=stream_order)
    with _prefetcher_sub_devices(device, layout) as sd:
        ttnn.dram_prefetcher(tt_w[:1] + [tt_addrs], num_layers, prefetcher_pipes=pipes)
        device.set_sub_device_stall_group([sd])
        outs = [amm.matmul(tt_act, tt_w[layer], program_config=pc, memory_config=ring_sharded(N // layout.num_blocks),
                           compute_kernel_config=_ckc(device), sub_device_id=sd, prefetcher_pipes=pipes)
                for layer in range(num_layers)]
        ttnn.synchronize_device(device)
        device.reset_sub_device_stall_group()
        for layer, y in enumerate(outs):
            _check(f"worker gather layer={layer}", pt_act.float() @ pt_w[layer].float(), y, 0.999)
        info = amm.last_info(tt_w[0])
        assert info["mode"] == "PIPE" and info["form"] == "gather_in0", info


# ---------------------------------------------------------------- DRAM-sender pipes (the tensor prefetcher)


def _tp_runs(device, setup, pipes, pc, consumers, thr, label, **kw):
    expected = setup["pt_act"].float() @ setup["pt_weight"].float()
    if kw.get("bias") is not None:
        expected = expected + ttnn.to_torch(kw["bias"]).float().reshape(-1)[: expected.shape[-1]]
    if kw.get("activation") == "silu":
        expected = torch.nn.functional.silu(expected)
    first = None
    with tensor_prefetcher_session(device):
        for run, use_amm in enumerate(consumers):
            y = _prefetch_and_linear(use_amm, setup, pipes, pc, memory_config=setup["output_mem_config"],
                                     compute_kernel_config=kw.get("ckc") or _ckc(device), dtype=ttnn.bfloat16,
                                     **{k: v for k, v in kw.items() if k != "ckc"})
            _check(f"{label} run={run} {'amm' if use_amm else 'tt'}", expected, y, thr)
            if run == 0:
                first = device.num_program_cache_entries()
    if all(consumers):
        assert device.num_program_cache_entries() == first, f"{label}: a run after the first missed the program cache"


@pytest.mark.parametrize(
    "name,ksh,npr,rpb,dtype,layers",
    [
        ("qkv_small", 8, 1, 1, ttnn.bfloat16, 1),
        ("ff_wide", 8, 2, 1, ttnn.bfloat16, 1),
        ("o_proj_r64", 2, 2, 8, ttnn.bfloat8_b, 1),  # Llama-3.1-8B, ring 64: K 4096, N 4096
        ("qkv_bf8_r64", 2, 6, 8, ttnn.bfloat8_b, 1),  # K 4096, N 12288
        ("ff1_r64", 2, 7, 8, ttnn.bfloat8_b, 1),  # K 4096, N 14336
        ("qkv_small_two_layers", 8, 1, 1, ttnn.bfloat16, 2),
    ],
)
def test_pipe_tp_gather_krow_major(device, name, ksh, npr, rpb, dtype, layers):
    """test_tensor_prefetcher_gather_in0_pipes_krow_major's calls: K-order gather_in0 over K-row-major weights, one
    pipe per bank; the ring holds `layers` whole layers"""
    require_tensor_prefetcher(device)
    setup = _streaming_gather_in0_setup(device, name, ksh, npr, rpb, dtype, None, out_subblock_w=min(npr, 8),
                                        stream_in1=False)
    _space, pipes = make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"],
                                                 layers * setup["ring_size"] * setup["entry_size"], single_sender=True)
    _tp_runs(device, setup, pipes, setup["program_config"], [True, True], 0.999 if dtype == ttnn.bfloat16 else 0.99,
             f"tp gather krow {name}")


@pytest.mark.parametrize(
    "distribution_strategy",
    [ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D],
    ids=["strided", "contiguous"],
)
@pytest.mark.parametrize(
    "name,ksh,npr,rpb,dtype",
    [("qkv_small_bf16", 1, 1, 2, ttnn.bfloat16), ("ring32_bf8", 2, 6, 4, ttnn.bfloat8_b),
     ("ring32_bf8_spill", 2, 12, 4, ttnn.bfloat8_b)],
)
@pytest.mark.parametrize("ring_half_blocks", [4, 5, 6], ids=["depth2", "depth2p5", "depth3"])
def test_pipe_tp_gather_streaming(device, name, ksh, npr, rpb, dtype, ring_half_blocks, distribution_strategy):
    """test_tensor_prefetcher_gather_in0_pipes' calls: ring-order (stream_in1) gather_in0 over receiver-contiguous
    weights, rings of 2, 2.5 and 3 K blocks (the second run resumes mid-ring; 2.5 skips a gap at every wrap);
    ring32_bf8_spill's 12-tile blocks spill (MR x W > 8)"""
    require_tensor_prefetcher(device)
    setup = _streaming_gather_in0_setup(device, name, ksh, npr, rpb, dtype, distribution_strategy)
    _space, pipes = make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"],
                                                 setup["entry_size"] * ring_half_blocks // 2)
    _tp_runs(device, setup, pipes, setup["program_config"], [True, True], 0.999 if dtype == ttnn.bfloat16 else 0.99,
             f"tp gather stream {name} {distribution_strategy} hb={ring_half_blocks}")


@pytest.mark.parametrize("stream_in1", [True, False], ids=["ring_order", "k_order"])
@pytest.mark.parametrize("k_tiles_short", [0, 5], ids=["full", "padded"])
def test_pipe_tp_gather_padded_k(device, stream_in1, k_tiles_short):
    """a K that does not fill the ring (the last shards padded with NaN past K: only skipping them is right), in ring
    order (AMM_KROT: block b of core i is K block (i + b) % R) and K order; and silu fused"""
    require_tensor_prefetcher(device)
    rpb, ksh = 2, 2
    nb = device.dram_grid_size().x * rpb
    k_tiles = None if k_tiles_short == 0 else ksh * nb - k_tiles_short
    setup = _streaming_gather_in0_setup(device, f"padk_{stream_in1}_{k_tiles_short}", ksh, 2, rpb, ttnn.bfloat16,
                                        ttnn.ShardDistributionStrategy.CONTIGUOUS_1D, stream_in1=stream_in1,
                                        k_tiles=k_tiles)
    blocks = 4 if stream_in1 else 2 * setup["ring_size"] + 3
    _space, pipes = make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], setup["entry_size"] * blocks // 2)
    _tp_runs(device, setup, pipes, setup["program_config"], [True, True], 0.999,
             f"tp gather padk stream={stream_in1} short={k_tiles_short}", activation="silu")


@pytest.mark.parametrize("weight_layout", ["krow_major", "recv_contig_contiguous", "recv_contig_strided"])
@pytest.mark.parametrize("ring_half_blocks,per_core_N", [(4, 2), (6, 1), (5, 1), (5, 2)],
                         ids=["depth2_2tile", "depth3_1tile", "depth2p5_1tile", "depth2p5_2tile"])
def test_pipe_tp_mcast(device, weight_layout, ring_half_blocks, per_core_N):
    """test_tensor_prefetcher_mcast_in0_pipes' calls: mcast_in0 over DRAM-sender pipes, L1 width-sharded activation
    (on the receivers) and output (shard i on worker i)"""
    require_tensor_prefetcher(device)
    setup = _mcast_in0_pipe_setup(device, weight_layout, per_core_N=per_core_N, dtype=ttnn.bfloat16)
    _space, pipes = make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"],
                                                 setup["entry_size"] * ring_half_blocks // 2,
                                                 single_sender=setup["single_sender"])
    _tp_runs(device, setup, pipes, setup["program_config"], [True, True], 0.999,
             f"tp mcast {weight_layout} hb={ring_half_blocks} pcn={per_core_N}")


@pytest.mark.parametrize("bias", [False, True], ids=["nobias", "bias"])
@pytest.mark.parametrize("io", ["dram_il", "l1_il"])
def test_pipe_tp_mcast_interleaved(device, io, bias):
    """mcast_in0 over DRAM-sender pipes with an interleaved activation and output (DRAM or L1): the activation's
    two-phase read (own blocks from the banks, the rest from the other workers' L1) and the posted, fenced output;
    with a fused bias (ttnn.linear's, as tt-metal fuses it over pipes)"""
    require_tensor_prefetcher(device)
    setup = _mcast_in0_pipe_setup(device, "recv_contig_contiguous", per_core_N=2, dtype=ttnn.bfloat16)
    mc = ttnn.DRAM_MEMORY_CONFIG if io == "dram_il" else ttnn.L1_MEMORY_CONFIG
    setup["tt_act"] = ttnn.from_torch(setup["pt_act"], device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                      memory_config=mc)
    setup["output_mem_config"] = mc
    _space, pipes = make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], setup["entry_size"] * 3,
                                                 single_sender=setup["single_sender"])
    kw = {}
    if bias:
        n = setup["pt_weight"].shape[-1]
        kw["bias"] = ttnn.from_torch(torch.randn(1, n), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                                     memory_config=mc)
    _tp_runs(device, setup, pipes, setup["program_config"], [True, True], 0.999, f"tp mcast {io} bias={bias}", **kw)


def test_pipe_tp_mix(device):
    """automatmul's and tt-metal's consumers alternate on one set of DRAM-sender pipes (stream and K order)"""
    require_tensor_prefetcher(device)
    # out_subblock_w 3: tt-metal's consumer runs here too, and its fp32 Dst holds 4 tiles (Galaxy 292361: 6 x 1 refused)
    setup = _streaming_gather_in0_setup(device, "mix", 2, 6, 4, ttnn.bfloat8_b,
                                        ttnn.ShardDistributionStrategy.CONTIGUOUS_1D, out_subblock_w=3)
    _space, pipes = make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], setup["entry_size"] * 5 // 2)
    _tp_runs(device, setup, pipes, setup["program_config"], [True, False, True, False, False, True], 0.99, "tp mix")


# ---------------------------------------------------------------- GCB4: native epilogue / untilize_out / streamed in0

_PCF = ("compute_with_storage_grid_size", "in0_block_w", "out_subblock_h", "out_subblock_w", "out_block_h",
        "out_block_w", "per_core_M", "per_core_N", "fuse_batch", "fused_activation", "mcast_in0", "gather_in0",
        "hop_cores", "num_global_cb_receivers", "untilize_out", "stream_in1")
_TORCH_ACT = {"abs": torch.abs, "sin": torch.sin, "square": torch.square, "mish": torch.nn.functional.mish,
              "silu": torch.nn.functional.silu}


def _pc_with(pc, **over):
    kw = {f: getattr(pc, f) for f in _PCF if hasattr(pc, f)}
    kw.update(over)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(**kw)


def _native_runs(device, setup, pipes, pc, label, act=None, bias=None, hooks=None, thr=0.999, a=None, expected=None):
    """amm.linear twice (the second a program-cache hit) with every conversion inside the program: last_info's io
    stays empty, the output layout is the config's"""
    if expected is None:
        expected = setup["pt_act"].float() @ setup["pt_weight"].float()
    if bias is not None:
        expected = expected + ttnn.to_torch(bias).float().reshape(-1)[: expected.shape[-1]]
    if act is not None:
        expected = _TORCH_ACT[act](expected)
    w = setup["tt_weight"]
    mm = pc.untilize_out  # ttnn.linear ignores untilize_out (tt-metal's linear passes false): the matmul takes it
    with tensor_prefetcher_session(device), amm_debug.force(**(hooks or {})):
        for run in range(2):
            bc = ttnn.experimental.tensor_prefetcher_block_count_for_matmul_1d(pc, w, prefetcher_pipes=pipes)
            req = (w, bc, list(range(bc))) if pc.stream_in1 else (w, bc)
            ttnn.experimental.queue_tensor_prefetcher_request(device, [req], prefetcher_pipes=pipes,
                                                              capture_into_trace=True)
            kw = dict(program_config=pc, prefetcher_pipes=pipes, memory_config=setup["output_mem_config"],
                      compute_kernel_config=_ckc(device), dtype=ttnn.bfloat16, activation=act)
            if a is not None:
                kw["transpose_a"] = True
            try:
                if mm:
                    y = amm.matmul(setup["tt_act"] if a is None else a, w, **kw)
                else:
                    y = amm.linear(setup["tt_act"] if a is None else a, w, bias=bias, **kw)
            except Exception:
                ttnn.linear(setup["tt_act"], w, program_config=setup["program_config"], prefetcher_pipes=pipes,
                            memory_config=setup["output_mem_config"], compute_kernel_config=_ckc(device),
                            dtype=ttnn.bfloat16)  # drain the queued layer (a refusal after the queue)
                ttnn.synchronize_device(device)
                raise
            assert y.layout == (ttnn.ROW_MAJOR_LAYOUT if mm else ttnn.TILE_LAYOUT), f"{label}: {y.layout}"
            _check(f"{label} run={run} amm", expected, y, thr)
            assert not (amm.last_info(setup["tt_weight"]) or {}).get("io"), f"{label}: a conversion ran outside"


@pytest.mark.parametrize(
    "case",
    ["abs", "untilize", "untilize_mish", "dram_untilize_abs", "dram_bias_abs", "l1_untilize", "stream_dram",
     "stream_shards", "stream_dram_untilize_square", "dram_transpose_a", "dram_transpose_a_untilize_abs",
     "stream_dram_transpose_a"],
)
def test_pipe_tp_mcast_native(device, case):
    """mcast_in0 over DRAM-sender pipes: an activation tt-metal does not fuse (fused here by its SFPU op), untilize_out
    (row-major output written by the program), the streamed activation (PIPE_STREAM: the large-M path at a small M)"""
    require_tensor_prefetcher(device)
    setup = _mcast_in0_pipe_setup(device, "recv_contig_contiguous", per_core_N=2, dtype=ttnn.bfloat16)
    io = "dram" if "dram" in case else ("l1" if case.startswith("l1") else None)
    if io is not None:
        mc = ttnn.DRAM_MEMORY_CONFIG if io == "dram" else ttnn.L1_MEMORY_CONFIG
        setup["tt_act"] = ttnn.from_torch(setup["pt_act"], device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                          memory_config=mc)
        setup["output_mem_config"] = mc
    _space, pipes = make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], setup["entry_size"] * 3,
                                                 single_sender=setup["single_sender"])
    act = next((a for a in _TORCH_ACT if a in case), None)
    bias = None
    if "bias" in case:
        n = setup["pt_weight"].shape[-1]
        bias = ttnn.from_torch(torch.randn(1, n), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pc = _pc_with(setup["program_config"], untilize_out="untilize" in case)
    a = None
    if "transpose_a" in case:  # the activation as [K, M] (interleaved), read in place
        a = ttnn.from_torch(setup["pt_act"].transpose(-1, -2).contiguous(), device=device, dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _native_runs(device, setup, pipes, pc, f"tp mcast native {case}", act=act, bias=bias,
                 hooks={"PIPE_STREAM": "1"} if "stream" in case else None, a=a)


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


@pytest.mark.parametrize("mag", ["unit", "dot"])
def test_pipe_sin_vs_tt(device, mag):
    """GCB5: sin fused by automatmul's SFPU epilogue vs tt-metal's way (tt-metal refuses a fused activation over pipes:
    ttnn.linear over the same pipes, then ttnn.sin as its own op on that output), both against fp32 torch sin of the
    same product. "unit": the activation scaled by 1 / sqrt(K) (|x| ~ 1, where tt-metal's sin is accurate): automatmul
    must be accurate there too; "dot": the raw K-sized dot product (|x| ~ 30-100, ill-conditioned for a bf16 output):
    parity with tt-metal (automatmul not worse than tt-metal's PCC)."""
    require_tensor_prefetcher(device)
    setup = _mcast_in0_pipe_setup(device, "recv_contig_contiguous", per_core_N=2, dtype=ttnn.bfloat16)
    pt_act = setup["pt_act"].float()
    if mag == "unit":
        pt_act = pt_act / pt_act.shape[-1] ** 0.5
    a = ttnn.from_torch(pt_act, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                        memory_config=setup["tt_act"].memory_config())
    x = ttnn.to_torch(a).float() @ setup["pt_weight"].float()  # the product of the bf16 inputs, fp32
    ref = torch.sin(x)
    _space, pipes = make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], setup["entry_size"] * 3,
                                                 single_sender=setup["single_sender"])
    pc, w = setup["program_config"], setup["tt_weight"]
    kw = dict(program_config=pc, prefetcher_pipes=pipes, memory_config=setup["output_mem_config"],
              compute_kernel_config=_ckc(device), dtype=ttnn.bfloat16)
    got = {}
    with tensor_prefetcher_session(device):
        for who in ("tt", "amm"):
            bc = ttnn.experimental.tensor_prefetcher_block_count_for_matmul_1d(pc, w, prefetcher_pipes=pipes)
            ttnn.experimental.queue_tensor_prefetcher_request(device, [(w, bc)], prefetcher_pipes=pipes,
                                                              capture_into_trace=True)
            if who == "tt":
                y = ttnn.linear(a, w, **kw)
                y = ttnn.sin(ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG))
            else:
                try:
                    y = amm.linear(a, w, activation="sin", **kw)
                except Exception:
                    ttnn.linear(a, w, **kw)  # drain the queued layer (a refusal after the queue), then re-raise
                    ttnn.synchronize_device(device)
                    raise
            got[who] = ttnn.to_torch(y).float()[..., : ref.shape[-1]].reshape(ref.shape)
    p_tt, p_amm = _pcc(ref, got["tt"]), _pcc(ref, got["amm"])
    e_tt, e_amm = (got["tt"] - ref).abs().max().item(), (got["amm"] - ref).abs().max().item()
    logger.info(f"[sin {mag}] |x| max {x.abs().max():.1f}: pcc tt {p_tt:.6f} amm {p_amm:.6f}; max err tt {e_tt:.4f} amm {e_amm:.4f}")
    print(f"SIN {mag} xmax {x.abs().max():.2f} pcc_tt {p_tt:.6f} pcc_amm {p_amm:.6f} err_tt {e_tt:.5f} err_amm {e_amm:.5f}")
    assert p_amm >= p_tt - 1e-4, f"sin {mag}: automatmul PCC {p_amm} below tt-metal's {p_tt} (a numerics gap)"
    if mag == "unit":
        assert p_amm >= 0.9999, f"sin unit: PCC {p_amm}"


@pytest.mark.parametrize("case", ["mish", "untilize", "untilize_spill_square"])
def test_pipe_tp_gather_native(device, case):
    """ring-order gather_in0: an activation fused by its SFPU op, untilize_out (the ring's row-major output shards),
    a spilled block (12-tile columns) untilized"""
    require_tensor_prefetcher(device)
    npr = 12 if "spill" in case else 6
    setup = _streaming_gather_in0_setup(device, f"nat_{case}", 2, npr, 4, ttnn.bfloat8_b,
                                        ttnn.ShardDistributionStrategy.CONTIGUOUS_1D, out_subblock_w=2)
    _space, pipes = make_tensor_prefetcher_pipes(device, setup["bank_to_receivers"], setup["entry_size"] * 5 // 2)
    act = next((a for a in _TORCH_ACT if a in case), None)
    pc = _pc_with(setup["program_config"], untilize_out="untilize" in case)
    _native_runs(device, setup, pipes, pc, f"tp gather native {case}", act=act, thr=0.99)


# ---------------------------------------------------------------- refusals


def test_pipe_refusals(device):
    """no tt-metal 1D config, a bias with gather_in0 (tt-metal refuses it too): clear ValueErrors before anything
    reaches the device"""
    a = ttnn.from_torch(torch.randn(1, 1, 32, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with pytest.raises(ValueError, match="MatmulMultiCoreReuseMultiCast1DProgramConfig"):
        amm.matmul(a, w, prefetcher_pipes=[object()])
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(2, 1), in0_block_w=1, out_subblock_h=1, out_subblock_w=1, per_core_M=1,
        per_core_N=1, fuse_batch=True, fused_activation=None, mcast_in0=False, gather_in0=True)
    b = ttnn.from_torch(torch.randn(1, 1, 1, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with pytest.raises(ValueError, match="bias"):
        amm.linear(a, w, bias=b, program_config=pc, prefetcher_pipes=[object()])
