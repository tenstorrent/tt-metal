# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the SDPA host vision tower (``vision_encoder.VisionEncoder``).

* tiny random tower: fp32 SDPA == the in-repo naive reference (1 and 2 images: the per-segment attention), bf16 stays at the noise floor;
* real weights (333 ``model.visual.*`` tensors, shards 11 / 31 / 32 / 33) on the two V1 goldens (b8-vision/golden: ``vision_feat_*`` from the reference tower + HF twin, ``vision_pixels_*`` = the processor's pixel_values of the
  same synthetic images): fp32 == the golden fp32 features, bf16 inside the recorded bf16 noise floor (PCC 0.998 vs fp32); skipped when the snapshot or the goldens are absent.

Threads: the real-weight cells run at 2 threads (``encode(threads=2)``); run them under ``nice -n 19 taskset -c 4-7,12-15``.
"""

import os
import time
from pathlib import Path

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.vision_encoder import VisionEncoder
from models.demos.blackhole.qwen38_flash_next.vision_reference import (
    VisionTowerConfig,
    VisionTowerReference,
    vision_tensor_shapes,
)

GOLDEN = Path(os.environ.get("QWEN4_VISION_GOLDEN", "/home/ttuser/ssinghal/qwen4_program/b8/b8-vision/golden"))


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def rel_l2(a, b):
    return float((a.double() - b.double()).norm() / (b.double().norm() + 1e-30))


TINY = VisionTowerConfig(
    depth=2, hidden_size=64, num_heads=4, intermediate_size=96, num_position_embeddings=16, out_hidden_size=32
)


def tiny_state(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(*s, generator=g) * 0.2 for k, s in vision_tensor_shapes(TINY).items()}


@pytest.mark.parametrize("grid", [[[1, 4, 4]], [[1, 4, 4], [1, 6, 2]], [[1, 8, 8], [1, 2, 4], [1, 4, 6]]])
def test_sdpa_tower_equals_the_reference_and_bf16_is_at_the_noise_floor(grid):
    state, g = tiny_state(), torch.Generator().manual_seed(1)
    grid_t = torch.tensor(grid)
    pv = torch.randn(int(sum(t * h * w for t, h, w in grid)), TINY.patch_dim, generator=g)
    ref = VisionTowerReference(state, TINY).forward(pv, grid_t)
    got = VisionEncoder(state, dtype=torch.float32, config=TINY).forward(pv, grid_t)
    assert got.shape == ref.shape == (pv.shape[0] // 4, 32) and torch.allclose(got, ref, atol=1e-5, rtol=1e-5)
    feats = VisionEncoder(state, dtype=torch.bfloat16, threads=1, config=TINY).encode(pv, grid)
    assert feats.dtype == torch.bfloat16 and feats.shape == ref.shape and pcc(feats.float(), ref) > 0.99


def test_encode_restores_the_thread_count_and_refuses_a_bad_patch_matrix(expect_error):
    enc = VisionEncoder(tiny_state(), dtype=torch.float32, threads=1, config=TINY)
    n = torch.get_num_threads()
    with expect_error(ValueError, match="pixel patches"):
        enc.encode(torch.zeros(16, TINY.patch_dim - 1), [[1, 4, 4]])
    assert torch.get_num_threads() == n


@pytest.fixture(scope="module")
def real_encoders(checkpoint_dir_module):
    return {
        dt: VisionEncoder.load(checkpoint_dir_module, dtype=dt, threads=2) for dt in (torch.float32, torch.bfloat16)
    }


@pytest.fixture(scope="module")
def checkpoint_dir_module():
    root = Path(
        os.environ.get(
            "QWEN4_CHECKPOINT",
            Path.home()
            / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920",
        )
    )
    if not (root / "model.safetensors.index.json").is_file() or not (GOLDEN / "vision_pixels_224x224.pt").is_file():
        pytest.skip("Qwen4 snapshot or the b8-vision goldens are absent")
    return root


@pytest.mark.parametrize("size", ["224x224", "480x640"])
def test_real_weights_match_the_goldens(real_encoders, size):
    gold = torch.load(GOLDEN / f"vision_feat_{size}.pt", weights_only=False)
    px = torch.load(GOLDEN / f"vision_pixels_{size}.pt", weights_only=False)
    pv, grid = px["pixel_values"], px["image_grid_thw"]
    assert pv.shape[0] == gold["patches"] and torch.equal(grid, gold["grid_thw"])
    t0 = time.time()
    f32 = real_encoders[torch.float32].encode(pv, grid)
    t32 = time.time() - t0
    t0 = time.time()
    b16 = real_encoders[torch.bfloat16].encode(pv, grid)
    t16 = time.time() - t0
    print(f"\n{size}: SDPA fp32 {t32:.2f}s, bf16 {t16:.2f}s (2 threads)")
    assert f32.dtype == b16.dtype == torch.bfloat16 and f32.shape == b16.shape == gold["features_fp32"].shape
    ref = gold["features_fp32"]
    assert (
        pcc(f32.float(), ref) > 0.9998 and rel_l2(f32.float(), ref) < 2e-2
    )  # fp32 tower -> bf16 features: the bf16 rounding of the output only
    assert (
        pcc(b16.float(), ref) > 0.997 and rel_l2(b16.float(), ref) < 0.1
    )  # the HF-twin bf16 noise floor is PCC 0.9979 / 0.9984, rel-L2 6.5e-2 / 5.6e-2 [V1]
    assert pcc(b16.float(), gold["hf_bf16_features"].float()) > 0.997  # and the HF bf16 tower is the same kind of noise
