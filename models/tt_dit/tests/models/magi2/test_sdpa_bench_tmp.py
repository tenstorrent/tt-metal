"""Temporary (not for the PR): the preview's full-size ring SDPA config, online vs fixed_max, host-timed per call
(as stage 4's test_a71_fixmax.test_ring_sdpa_fixmax)."""

import json
import time

import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2 import ops_magi2 as ops
from models.tt_dit.models.transformers.magi2.layers_magi2 import sdpa_auto_chunks_extra, sdpa_setup
from models.tt_dit.models.transformers.magi2.transformer_magi2 import sdpa_fixed_offset
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.magi2.test_ops_magi2 import CHECKPOINT_SINKS, NUM_LINKS, SP_AXIS, TP_AXIS
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH
from models.tt_dit.utils import tensor


@MESH
def test_sdpa_bench(mesh_device):
    tokens, heads, d = 57612, 24, 128
    sp, tp = tuple(mesh_device.shape)[SP_AXIS], tuple(mesh_device.shape)[TP_AXIS]
    padded = -(-tokens // (32 * sp)) * 32 * sp
    scale = d**-0.5
    axes = [None, TP_AXIS, SP_AXIS, None]
    g = mesh_device.compute_with_storage_grid_size()
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    extra = g.x - 2 * NUM_LINKS
    qa, wa, use_extra = sdpa_auto_chunks_extra(padded // sp, heads // tp, g.x, g.y - 1, 512, extra)
    pc, compute, off = sdpa_setup(mesh_device, q_chunk=qa, k_chunk=512, reserve="row",
                                  worker=(wa, g.y - 1) if wa else None, extra=use_extra, ccl_cores=2 * NUM_LINKS)  # fmt: skip
    pcf = sdpa_setup(mesh_device, q_chunk=qa, k_chunk=512, reserve="row",
                     worker=(wa, g.y - 1) if wa else None, extra=use_extra, ccl_cores=2 * NUM_LINKS)[0]  # fmt: skip
    sink = ops.sink_tensor(CHECKPOINT_SINKS, scale, mesh_device, TP_AXIS)
    gen = torch.Generator().manual_seed(7)
    host = [torch.randn(1, heads, padded, d, generator=gen) for _ in range(3)]
    for t in host[:2]:
        t.mul_(1.7 / t.pow(2).mean(-1, keepdim=True).sqrt())
    host = [t.bfloat16() for t in host]
    for t in host:
        t[:, :, tokens:] = 0
    q, k, v = (tensor.from_torch(t, device=mesh_device, mesh_axes=axes) for t in host)
    qn = host[0][0, :, :tokens].float().norm(dim=-1).max().item()
    kn = host[1][0, :, :tokens].float().norm(dim=-1).max().item()
    pcf.fixed_max = sdpa_fixed_offset(qn * kn * scale)
    res = {"config": f"q{qa} w{wa} extra{use_extra}", "c": pcf.fixed_max}
    for rnd in range(3):
        for name, cfg in (("off", pc), ("fix", pcf)) if rnd % 2 == 0 else (("fix", pcf), ("off", pc)):
            call = lambda: ops.ring_attention_with_sink(q, k, v, sink, ccl_manager=ccl, sp_axis=SP_AXIS,  # noqa: E731
                                                       logical_n=tokens, scale=scale, program_config=cfg,
                                                       compute_kernel_config=compute, ccl_core_grid_offset=off)
            y = call()
            ttnn.synchronize_device(mesh_device)
            times = []
            for _ in range(10):
                ttnn.deallocate(y)
                t0 = time.perf_counter()
                y = call()
                ttnn.synchronize_device(mesh_device)
                times.append((time.perf_counter() - t0) * 1000)
            ttnn.deallocate(y)
            e = res.setdefault(name, {"ms_min": [], "ms_mean": []})
            e["ms_min"].append(round(min(times), 3))
            e["ms_mean"].append(round(sum(times) / len(times), 3))
    logger.info(f"SDPA BENCH {json.dumps(res)}")
