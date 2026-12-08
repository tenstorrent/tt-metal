# Untracked diagnostic (.2.25): the trace test with a compute config injected into ring_indexer_score_dsa only.
# Arms: default (no config, op default LoFi), HiFi2 (bf16 DEST), HiFi2+fp32 (fp32 DEST). Saves logits + selection,
# and a device-synchronized wall time per score call (chunk 0 includes program compile).
import os
import time

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests import test_mistral_large_4_trace as T
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.blocks import shard_grid

OUT = "/home/mvasilijevic/repos/tt-metal.worktrees/.orch/logs/ml4-idx-fp32/dumps"
ARMS = {"default": None, "HiFi2": (ttnn.MathFidelity.HiFi2, False), "HiFi2fp32": (ttnn.MathFidelity.HiFi2, True)}
ARMS.update({a + "k256": ARMS[a] for a in ("HiFi2", "HiFi2fp32")})  # k_chunk_size 256: fp32 CBs overflow L1 at 320
ROWS = [(l, a) for l in (8, 10, 71) for a in ("HiFi2fp32", "HiFi2", "default", "HiFi2fp32k256", "HiFi2k256")]


def _rows(mesh, t):
    g = shard_grid(mesh, t, T.SP_AXIS)
    return torch.cat([x for row in g for x in row], dim=-2)


@T._ML4_STAGE_4X4
@pytest.mark.parametrize("layer,arm", ROWS, ids=[f"L{l}-{a}" for l, a in ROWS])
@pytest.mark.timeout(900)
def test_score_fp32(mesh_device, device_params, layer, arm, monkeypatch):
    os.makedirs(OUT, exist_ok=True)
    cfg = None
    if ARMS[arm] is not None:
        fid, fp32 = ARMS[arm]
        cfg = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=fp32, packer_l1_acc=False
        )
    orig = ttnn.experimental.ring_indexer_score_dsa
    rec = []

    def hook(q, k_full, weights, k_local, *a, **kw):
        kw.pop("compute_kernel_config", None)  # the model's own (ML4 states LoFi); the arm's config replaces it
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        if arm.endswith("k256"):
            pc = kw["program_config"]
            kw["program_config"] = ttnn.IndexerScoreProgramConfig(
                q_chunk_size=pc.q_chunk_size, k_chunk_size=256, head_group_size=pc.head_group_size
            )
        logits = orig(q, k_full, weights, k_local, *a, compute_kernel_config=cfg, **kw)
        ttnn.synchronize_device(mesh_device)
        dt = time.perf_counter() - t0
        rec.append(
            {
                "start": kw["chunk_start_idx"],
                "kv_len": kw["kv_len"],
                "seconds": dt,
                "logits": _rows(mesh_device, logits)[..., : kw["kv_len"]].to(torch.bfloat16),
            }
        )
        print(f"SCORE_TIME L{layer} {arm} start {kw['chunk_start_idx']} kv_len {kw['kv_len']}: {dt * 1e3:.3f} ms")
        return logits

    monkeypatch.setattr(ttnn.experimental, "ring_indexer_score_dsa", hook)
    m = T._run_layer(mesh_device, device_params, layer, 3)
    torch.save({"rec": rec, "measured": m}, f"{OUT}/fp32ab_L{layer}_{arm}.pt")
    print(f"FP32AB L{layer} {arm}: {m}")
