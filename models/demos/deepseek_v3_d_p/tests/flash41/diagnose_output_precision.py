# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Isolated Flash projection diagnostic. Use DSV41_HF and DSV41_GOLDEN_CHUNK from the SC1 regression.
Run as a script for CPU reconstruction checks, or explicitly through scripts/run_safe_pytest.sh on one Blackhole.
"""

import json
import os
import statistics
import time
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import FlashAngles

ROWS = 160
END = 56320


def metrics(x, ref):
    x, ref = x.float().flatten(), ref.float().flatten()
    assert torch.isfinite(x).all() and torch.isfinite(ref).all()
    return dict(
        pcc=torch.corrcoef(torch.stack((x, ref)))[0, 1].item(),
        relative=((x - ref).norm() / ref.norm()).item(),
        gain=(x.norm() / ref.norm()).item(),
    )


def passes(result):
    # Same output criteria as test_flash41_attention.py, evaluated here on one chip's rows.
    return result["pcc"] >= 0.99 and result["relative"] <= 0.15


def fixture(layer):
    """Last 160 query rows of chunk 10. Reconstruct the pre-WO-A activation from native attention intermediates."""
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    assert chunk.name == "chunk_10"
    ck = FlashCheckpoint(Path(os.environ["DSV41_HF"]))
    ck.verify_revision()
    names = [f"layers.{layer}.attn.{suffix}" for suffix in ("wq_b.weight", "attn_sink", "wo_a.weight", "wo_b.weight")]
    state = ck.load(*names)
    wq, sink, a, b = (state[name].float() for name in names)
    with safe_open(chunk / f"layer_{layer:02d}.safetensors", framework="pt") as f:
        query = f.get_tensor("q_resid")[-ROWS:] @ wq.T
        native = f.get_tensor("attn_out")[-ROWS:]
        kv = f.get_tensor("kv")[-(ROWS + 127) :]
        keys = kv[torch.arange(ROWS)[:, None] + torch.arange(128)]
        if layer == 2:
            picks = f.get_tensor("topk")[-ROWS:].long()
            assert picks.min() >= 0 and picks.max() < END // 2
            with safe_open(chunk.parent / "kv_cache/layer_2.safetensors", framework="pt") as cache:
                keys = torch.cat((keys, cache.get_tensor("compress_kv_cache_layer_2")[picks]), dim=1)

    # Reuse the model's BF16 trig table. Keep all other reference math in FP32.
    theta = ck.text["compress_rope_theta" if layer == 2 else "rope_theta"]
    angles = FlashAngles(None, END, theta=theta, scaling=ck.text["rope_scaling"] if layer == 2 else None)
    cos, sin = ttnn.to_torch(angles.table)[-ROWS:].float().unsqueeze(1).chunk(2, dim=-1)

    def rotate(x, sign):
        tail = x[..., -64:]
        swapped = torch.stack((-tail[..., 1::2], tail[..., ::2]), dim=-1).flatten(-2)
        return torch.cat((x[..., :-64], tail * cos + swapped * sin * sign), dim=-1)

    q = rotate(query.view(ROWS, 64, 512), 1)
    logits = (q @ keys.mT) * (512**-0.5)
    probs = torch.cat((logits, sink.view(1, 64, 1).expand(ROWS, -1, -1)), dim=-1).softmax(-1)
    grouped = rotate(probs[..., :-1] @ keys, -1).view(1, ROWS, 8, 4096).transpose(1, 2).contiguous()
    a = a.view(1, 8, 1024, 4096).mT.contiguous()
    b = b.T.contiguous()
    latent = grouped @ a
    merged = latent.transpose(1, 2).reshape(1, 1, ROWS, 8192)
    ref = merged @ b
    result = metrics(ref, native)
    print("RECONSTRUCT", layer, result, flush=True)
    assert passes(result)
    return grouped, a, merged, b, native


def timed(device, fn):
    eager = ttnn.to_torch(fn()).clone()
    assert eager.dtype == torch.bfloat16
    ttnn.synchronize_device(device)
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        out = fn()
    finally:
        ttnn.end_trace_capture(device, trace, cq_id=0)
    try:
        ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
        samples = []
        for _ in range(7):
            start = time.perf_counter_ns()
            for _ in range(32):
                ttnn.execute_trace(device, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)
            samples.append((time.perf_counter_ns() - start) / 32000)
        host = ttnn.to_torch(out).clone()
        assert torch.equal(host, eager)
        return host, samples
    finally:
        ttnn.release_trace(device, trace)


@pytest.mark.parametrize("device_params", [dict(l1_small_size=24576, trace_region_size=32 << 20)], indirect=True)
def test_precision(device):
    """Cross weight precision and fidelity on both the original and a fixed candidate schedule."""
    for layer in (0, 2):
        x, a, merged, b, native = fixture(layer)

        def upload(t, dtype=ttnn.bfloat16):
            return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

        xa, xb = upload(x.bfloat16()), upload(merged.bfloat16())
        # Isolated B always receives the same BF16 projection of the reconstructed FP32 latent.
        # The chain instead measures compounding from both matmuls and the intermediate BF16 rounding.
        ref_a = (x.bfloat16().float() @ a).transpose(1, 2).reshape_as(merged)
        ref_b = merged.bfloat16().float() @ b
        for schedule in ("default", "multicast"):
            measure(device, layer, schedule, upload, xa, xb, a, b, ref_a, ref_b, native)


def measure(device, layer, schedule, upload, xa, xb, a, b, ref_a, ref_b, native):
    # The multicast candidate is fixed across dtypes and fidelities, from the 160-row BF16 sweep.
    cfg_a = cfg_b = None
    if schedule == "multicast":
        common = dict(compute_with_storage_grid_size=(11, 10), out_subblock_h=1, fuse_batch=False)
        cfg_a = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            **common, in0_block_w=16, out_subblock_w=4, per_core_M=1, per_core_N=4, transpose_mcast=False
        )
        cfg_b = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            **common, in0_block_w=4, out_subblock_w=2, per_core_M=5, per_core_N=2, mcast_in0=True
        )
    control = {}
    for tag, dtype in (("bf16", ttnn.bfloat16), ("bfp8", ttnn.bfloat8_b)):
        wa, wb = upload(a, dtype), upload(b, dtype)
        for fidelity in ("HiFi4", "HiFi3", "HiFi2"):
            compute = ttnn.types.BlackholeComputeKernelConfig(
                math_fidelity=getattr(ttnn.MathFidelity, fidelity),
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )

            def project_a():
                y = ttnn.matmul(xa, wa, program_config=cfg_a, compute_kernel_config=compute)
                return ttnn.reshape(ttnn.transpose(y, 1, 2), (1, 1, ROWS, 8192))

            def project_b(t=xb):
                return ttnn.matmul(t, wb, program_config=cfg_b, compute_kernel_config=compute)

            for part, run, ref in (
                ("A_merge", project_a, ref_a),
                ("B", project_b, ref_b),
                ("chain", lambda: project_b(project_a()), native),
            ):
                result, us = timed(device, run)
                baseline = control.setdefault(part, result)
                score = metrics(result, ref)
                record = dict(
                    layer=layer,
                    schedule=schedule,
                    weights=tag,
                    fidelity=fidelity,
                    part=part,
                    ref=score,
                    control=metrics(result, baseline),
                    samples_us=us,
                    median_us=statistics.median(us),
                )
                if part == "chain":
                    record["native_pass"] = passes(score)
                    if tag == "bf16" and fidelity == "HiFi4":
                        assert passes(score)
                print("PRECISION", json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    for layer in (0, 2):
        fixture(layer)
