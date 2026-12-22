# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3's persistent TP16 MoE server (tt/decode/persistent_moe.py) on one Wormhole Galaxy, against torch.

Synthetic GLM-shaped layers (D 6144, 256 experts, top-8, I 2048, sigmoid router + correction bias, routed scaling 2.5,
a bf8 shared expert) on the 3x4 MoE submesh at row 5, one 1x4 requester at row 4. To keep the build small only
``DISTINCT`` experts have weights of their own; expert e uses expert ``e % DISTINCT``'s (the router still picks among
all 256, and the reference does the same aliasing). Each step's block of rows goes to a layer; the output must match
torch on the same routing.

Several rows are sent both as the flat request row and as a verify step holds them (``[1, 1, rows, D]`` in (rows x 32)
tiles, WIDTH_SHARDED in L1: ``common.verify_mem``); the two responses must be identical.

    GLM53_PMOE_ROWS=1,2,4,8  GLM53_PMOE_STEPS=6  GLM53_PMOE_TIMING=100 (back-to-back host-loop latency per request)
    GLM53_PMOE_TRACE=50 (latency per request from a captured trace of 50 requests: no host dispatch)
"""

import os
import time

import pytest
import torch
import ttnn
from loguru import logger

from models.experimental.glm53.tt.common import TPContext, verify_mem
from models.experimental.glm53.tt.decode import persistent_moe as pm

D = 6144
E = 256
TOP_K = 8
INTER = 2048
SCALING = 2.5
DISTINCT = int(os.environ.get("GLM53_PMOE_DISTINCT", "16"))
NUM_LAYERS = 2
STEPS = int(os.environ.get("GLM53_PMOE_STEPS", "6"))
TIMING = int(os.environ.get("GLM53_PMOE_TIMING", "0"))
TRACE = int(os.environ.get("GLM53_PMOE_TRACE", "0"))  # requests per captured trace; 0 = no traced timing
PCC = 0.98


def _pcc(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def _quant(t, dtype=ttnn.bfloat4_b):
    """``t`` as the device stores it (bf4 tiles), back on the host."""
    return ttnn.to_torch(ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()


class _Layer:
    """A synthetic layer's host weights (quantized as the device holds them) and its reference."""

    def __init__(self, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.gate = torch.randn(D, E, generator=g) * (1.0 / D**0.5) * 3
        # GLM's bias: ~35 with small spread; bf16 after the mean shift, as the server stores it.
        self.bias = 35.0 + torch.randn(E, generator=g) * 0.05
        self.experts = {}
        for e in range(DISTINCT):
            gate = torch.randn(D, INTER, generator=g) * (1.0 / D**0.5)
            up = torch.randn(D, INTER, generator=g) * (1.0 / D**0.5)
            down = torch.randn(INTER, D, generator=g) * (1.0 / INTER**0.5)
            self.experts[e] = (_quant(gate), _quant(up), _quant(down))
        sg = torch.randn(D, INTER, generator=g) * (1.0 / D**0.5)
        su = torch.randn(D, INTER, generator=g) * (1.0 / D**0.5)
        sd = torch.randn(INTER, D, generator=g) * (1.0 / INTER**0.5)
        self.shared = (_quant(sg, ttnn.bfloat8_b), _quant(su, ttnn.bfloat8_b), _quant(sd, ttnn.bfloat8_b))
        self.gate_q = self.gate.to(torch.bfloat16).float()
        b = self.bias.float()
        self.bias_q = (b - b.mean()).to(torch.bfloat16).float()

    def expert(self, e):
        return self.experts[e % DISTINCT]

    def reference(self, x):
        """``x`` [rows, D] -> ([rows, D], [rows, top_k] ids)."""
        scores = torch.sigmoid(x.double() @ self.gate_q.double())
        ids = (scores + self.bias_q.double()).topk(TOP_K, dim=-1).indices
        out = torch.zeros(x.shape[0], D, dtype=torch.float64)
        for r in range(x.shape[0]):
            w = scores[r, ids[r]]
            w = SCALING * w / (w.sum() + 1e-20)

            def mlp(gate, up, down, xr=x[r].double()):
                return (torch.nn.functional.silu(xr @ gate.double()) * (xr @ up.double())) @ down.double()

            out[r] = mlp(*self.shared)
            for wi, e in zip(w, ids[r].tolist()):
                out[r] += wi * mlp(*self.expert(e))
        return out.float(), ids


def _verify_block(mesh, x):
    """``x`` [rows, D] on ``mesh`` as a verify step's normed rows."""
    rows = x.shape[0]
    return ttnn.from_torch(
        x.reshape(1, 1, rows, D),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile([rows, 32]),
        device=mesh,
        memory_config=verify_mem(TPContext(mesh), D, rows),
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


@pytest.mark.timeout(7200)
@pytest.mark.parametrize(
    "device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D, "trace_region_size": 8 << 20}], indirect=True
)
@pytest.mark.parametrize("mesh_device", [pm.GALAXY_MESH], indirect=True, ids=["8x4"])
@pytest.mark.parametrize("rows", [int(r) for r in os.environ.get("GLM53_PMOE_ROWS", "1").split(",")])
@torch.no_grad()
def test_moe_persistent_tp16(mesh_device, rows):
    moe_mesh, request_meshes = pm.create_meshes(mesh_device)
    logger.info(f"DEVICE IDS moe {moe_mesh.get_device_ids()} req {request_meshes[0].get_device_ids()}")
    start = time.perf_counter()
    host_layers = [_Layer(100 + i) for i in range(NUM_LAYERS)]
    layers = {}
    for i, hl in enumerate(host_layers):
        layers[i] = pm.build_layer(
            moe_mesh,
            hl.gate,
            hl.bias,
            hl.expert,
            hl.shared,
            E,
            distinct={e: e % DISTINCT for e in range(E)},
        )
    logger.info(f"built {NUM_LAYERS} layers in {time.perf_counter() - start:.0f}s")

    server = pm.GLM53PersistentMoE(
        moe_mesh,
        request_meshes,
        layers,
        top_k=TOP_K,
        routed_scaling_factor=SCALING,
        rows=rows,
        single_senders=[os.environ.get("GLM53_PMOE_SINGLE", "1") == "1"] * len(request_meshes),
        num_links=int(os.environ.get("GLM53_PMOE_LINKS", "2")),
    )
    torch.manual_seed(7)
    report, failed = [], False
    try:
        for s in range(STEPS):
            layer = s % NUM_LAYERS
            x = torch.randn(rows, D).to(torch.bfloat16).float()
            req = s // NUM_LAYERS % len(request_meshes)  # every requester in turn
            server.upload(req, x)
            out = server.request(req, layer)
            got = server.block_of(out).float()
            ttnn.deallocate(out)
            if rows > 1:
                block = _verify_block(request_meshes[req], x)
                out = server.request(req, layer, tensor=block)
                assert out.memory_config() == block.memory_config() and tuple(out.shape) == (1, 1, rows, D)
                for c, t in enumerate(ttnn.get_device_tensors(out)):
                    tiled = ttnn.to_torch(t).float().reshape(rows, D)
                    assert torch.equal(tiled, got), f"step {s} chip {c}: the tiled request's response differs"
                ttnn.deallocate(out)
                ttnn.deallocate(block)
            want, ids = host_layers[layer].reference(x)
            pccs = [_pcc(want[r], got[r]) for r in range(rows)]
            if (dump := os.environ.get("GLM53_PMOE_DUMP")) is not None:
                hl = host_layers[layer]
                xr = x[0].double()
                scores = torch.sigmoid(xr @ hl.gate_q.double())
                w = scores[ids[0]]
                w = SCALING * w / (w.sum() + 1e-20)
                mlps = [(gt, up, dn) for gt, up, dn in [hl.shared] + [hl.expert(e) for e in ids[0].tolist()]]
                acts = [torch.nn.functional.silu(xr @ gt.double()) * (xr @ up.double()) for gt, up, _ in mlps]
                comps = [a @ dn.double() for a, (_, _, dn) in zip(acts, mlps)]
                torch.save(
                    dict(
                        x=x,
                        got=got,
                        want=want,
                        w=w,
                        acts=torch.stack(acts),
                        comps=torch.stack(comps),
                        layer=layer,
                        dsum=torch.stack([dn.double().sum(0) for _, _, dn in mlps]),
                        lin=torch.stack([(xr @ gt.double()) @ dn.double() for gt, _, dn in mlps]),
                    ),
                    f"{dump}_{s}.pt",
                )
            failed |= not all(p >= PCC for p in pccs)
            report.append(
                f"step {s} requester {req} layer {layer}: PCC {[f'{p:.5f}' for p in pccs]} ids row0 {ids[0].tolist()} | got max "
                f"{got.abs().max():.4g} nan {int(got.isnan().sum())} zero {int((got == 0).sum())}, want max "
                f"{want.abs().max():.4g}"
            )
            logger.info(report[-1])
        if TIMING:
            x = torch.randn(rows, D).to(torch.bfloat16).float()
            server.upload(0, x)
            for _ in range(5):
                ttnn.deallocate(server.request(0, 0))
            ttnn.synchronize_device(request_meshes[0])
            t0 = time.perf_counter()
            for i in range(TIMING):
                ttnn.deallocate(server.request(0, i % NUM_LAYERS))
            ttnn.synchronize_device(request_meshes[0])
            us = (time.perf_counter() - t0) / TIMING * 1e6
            report.append(f"{rows} row(s): {us:.1f} us per request (host loop, back to back)")
            logger.info(report[-1])
        for tiled in ((False, True) if rows > 1 else (False,)) if TRACE else ():
            # TRACE requests captured into one trace on the requester, replayed: device time without host dispatch
            mesh = request_meshes[0]
            block = _verify_block(mesh, torch.randn(rows, D)) if tiled else None
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            for i in range(TRACE):  # freed in the trace, as a step frees each layer's output
                ttnn.deallocate(server.request(0, i % NUM_LAYERS, tensor=block))
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            reps = 5
            t0 = time.perf_counter()
            for _ in range(reps):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            us = (time.perf_counter() - t0) / (reps * TRACE) * 1e6
            ttnn.release_trace(mesh, tid)
            if block is not None:
                ttnn.deallocate(block)
            report.append(
                f"{rows} row(s): {us:.1f} us per request (traced, {TRACE} per trace{', verify rows' if tiled else ''})"
            )
            logger.info(report[-1])
    finally:
        server.stop()
    logger.info("\n" + "\n".join(report))
    assert not failed, f"PCC below {PCC}:\n" + "\n".join(report)
