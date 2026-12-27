# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``mtp_mix`` on the checkpoint's MTP input mixer against the float reference, beside the composed mixer: one row (the
draft steps), four rows of a 32-row tile (the verify's alignment), and eight and two on the lanes' form, several calls, then traced times.
Env: QWEN38_FUSED_DEVICE_TEST=1. Prints RESULT lines."""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_in_rows_device import _PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TensorPlacement
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_span, transient_l1

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)


def _reference(prepared, embedding, residual):
    """``embedding`` [R, 2560], ``residual`` [4, R, 2560] -> [4, R, 2560] in double precision."""

    p = {k: v.double() for k, v in prepared.items()}
    rms = lambda x, dims: torch.rsqrt((x * x).mean(dims, keepdim=True) + mtp.RMS_NORM_EPS)
    e = embedding * rms(embedding, (-1,)) * p["embedding_norm_scale"].reshape(1, -1)
    h = residual * rms(residual, (0, 2)) * p["hidden_norm_scale"].reshape(4, 1, -1)
    return h @ p["fc_hidden"][0, 0] + (e @ p["fc_embedding"][0, 0])[None]


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_mtp_mix(tp_harness, monkeypatch):
    monkeypatch.setenv(gr_span.LANES_ENV, "4")
    harness = tp_harness
    mesh = harness.mesh_device
    builder = harness.build_builder()
    weights = mtp.Qwen38TTNNMTPInputWeights.from_checkpoint(
        builder.checkpoint,
        builder.placement,
        mesh,
        builder.mesh_contract,
        builder.component_cache_root,
        tt_metal_sha=builder.provenance.tt_metal_sha,
        ttnn_runtime_sha256=builder.provenance.ttnn_runtime_sha256,
        projection_dtype=builder.dense_weight_plan.dtype("mtp"),
    )
    assert weights.fused is not None and weights.fused.forms == (1, 4, 8)
    transient_l1.group(mesh).allocate()
    mixer = mtp.Qwen38TTNNMTPInput(mesh, builder.mesh_contract, weights)
    prepared = mtp._prepare_host_weights({n: builder.checkpoint.tensor(n) for n in mtp.MTP_INPUT_TENSOR_SPECS})
    generator = torch.Generator().manual_seed(3)
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3))

    def upload(host):
        return ttnn.from_torch(
            host,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )

    def inputs(height, valid):
        scale = lambda n: 10.0 ** torch.randn(1, 1, n, 1, generator=generator)  # rows of different magnitudes
        embedding, residual = torch.zeros(1, 1, height, 2560), torch.zeros(1, 4, height, 2560)
        embedding[:, :, :valid] = torch.randn(1, 1, valid, 2560, generator=generator) * scale(valid)
        residual[:, :, :valid] = torch.randn(1, 4, valid, 2560, generator=generator) * scale(valid)
        return embedding.to(torch.bfloat16), residual.to(torch.bfloat16)

    forms = {
        "one row": (1, 1, mixer, mixer.composed),
        "four rows": (32, 4, lambda e, h: mixer.rows(e, h, valid_rows=4), mixer.rows),
        "eight rows": (32, 8, lambda e, h: mixer.rows(e, h, valid_rows=8, lanes=True), mixer.rows),
        "sixteen rows": (32, 16, lambda e, h: mixer.rows(e, h, valid_rows=16, lanes=True), mixer.rows),
        "two rows": (32, 2, lambda e, h: mixer.rows(e, h, valid_rows=2, lanes=True), mixer.rows),
    }
    held = {}
    for name, (height, valid, fused, composed) in forms.items():
        for index in range(4):
            embedding, residual = inputs(height, valid)
            want = _reference(prepared, embedding[0, 0, :valid].double(), residual[0, :, :valid].double())
            device = upload(embedding), upload(residual)
            errors = {}
            for label, call in (("fused", fused), ("composed", composed)):
                out = call(*device)
                builder.mesh_contract.validate_tensor(out, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
                got = torch.cat([ttnn.to_torch(t).double() for t in ttnn.get_device_tensors(out)], dim=3)
                assert tuple(got.shape) == (1, 4, height, 2560)
                if label == "fused":
                    assert not got[:, :, valid:].any()
                errors[label] = [float((got[0, :, r] - want[:, r]).norm() / want[:, r].norm()) for r in range(valid)]
                ttnn.deallocate(out)
            logger.info(
                f"RESULT {name} call {index}: "
                + ", ".join(f"{k} {[round(v, 5) for v in e]}" for k, e in errors.items())
            )
            assert max(errors["fused"]) < 1.2 * max(errors["composed"]) + 0.002
        held[name] = device

    def traced(call, device, reps=16):
        def body():
            for _ in range(reps):
                ttnn.deallocate(call(*device))

        ttnn.deallocate(call(*device))
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        body()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        times = []
        for _ in range(6):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) * 1e6 / reps)
        ttnn.release_trace(mesh, trace)
        return statistics.median(times[1:])

    for name, (_, _, fused, composed) in forms.items():
        for label, call in (("composed", composed), ("fused", fused), ("fused", fused)):
            logger.info(f"RESULT {name} {label}: {traced(call, held[name]):.1f} us")
