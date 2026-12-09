# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU (mock cluster, no chips): the V3 device tower's wiring, through the REAL ``qwen38_flash_next`` tower code on a torch stand-in for ttnn (``vision_fake_ttnn``).

* the device path == the host tower (``VisionTowerReference`` fp32) on random weights (PCC 0.9999+ with attention small, > 0.98 with attention x4, where a missing rotary or a wrong window drops it to 0.4-0.5; mutants run by hand, see the commit): a tiny tower and the real dims (hidden 1152, 16 x 72 padded to 96, MLP 4304 -> 4320, merger 4608 -> 2048 sharded 4 x 512), 1 and 2 images;
* padding invariance: one image through two buckets gives bit-identical features (the padded patches attend only among themselves);
* a bucket per image, an image above the ladder is a ValueError and never reaches the device; prewarm runs both window forms of every bucket;
* ``load`` order: weights, THEN the programs (before any capture), the checkpoint read through ``Qwen4Checkpoint`` names; the SDPA chunk lever defaults to 128 (D-419, so that the TIS entry, which exports no tower variable, never meets the stock 256 / 256 clash).

What this does NOT prove: the kernels' numerics, the DRAM / L1 footprint, the time (V3_DEVICE_TOWER.md, the silicon cell).
"""

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b import vision_device as VD
from models.demos.blackhole.qwen4_35b_a3b.tests import vision_fake_ttnn as fake
from models.demos.blackhole.qwen38_flash_next.ttnn import vision as tower_module
from models.demos.blackhole.qwen38_flash_next.vision_reference import (
    VisionTowerConfig,
    VisionTowerReference,
    vision_tensor_shapes,
)

TINY = VisionTowerConfig(
    depth=2, hidden_size=64, num_heads=4, intermediate_size=96, num_position_embeddings=16, out_hidden_size=32
)
REAL2 = VisionTowerConfig(depth=2, out_hidden_size=2048)  # the checkpoint's dims, two blocks


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def state_of(config, seed=0, attn=1.0):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for k, s in vision_tensor_shapes(config).items():
        if k.endswith("norm1.weight") or k.endswith("norm2.weight") or k == "merger.norm.weight":
            out[k] = 1 + 0.1 * torch.randn(*s, generator=g)
        else:
            out[k] = torch.randn(*s, generator=g) * (0.2 if config is TINY else 0.03) * (attn if ".attn." in k else 1.0)
    return out


@pytest.fixture
def dev(monkeypatch):
    ttnn, mesh, rec = fake.make()
    monkeypatch.setattr(tower_module, "ttnn", ttnn)
    for g in ("sdpa_chunk_size", "LINEAR_COMPUTE", "ATTENTION", "RESIDUAL", "MATH_ROWS", "MATH_MAX_ROWS"):
        monkeypatch.setattr(
            tower_module, g, getattr(tower_module, g)
        )  # an encoder assigns these module globals: restored after each test
    return mesh, rec


def encoder(dev, config, ladder, seed=0, attn=1.0):
    mesh, _ = dev
    state = state_of(config, seed, attn)
    enc = VD.DeviceVisionEncoder(mesh, state, ladder=ladder, config=config)
    enc.tower.load()
    return enc, state


def pixels(config, grid, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(sum(t * h * w for t, h, w in grid), config.patch_dim, generator=g)


ATTN = [
    (1.0, 0.9995),
    (4.0, 0.98),
]  # (attention weight scale, PCC floor): the second makes attention (rotary, windows) dominate


@pytest.mark.parametrize("attn,floor", ATTN)
@pytest.mark.parametrize("grid", [[[1, 4, 4]], [[1, 4, 4], [1, 6, 2]], [[1, 8, 8], [1, 2, 4], [1, 4, 6]]])
def test_tiny_tower_on_the_stand_in_equals_the_host_tower(dev, grid, attn, floor):
    enc, state = encoder(dev, TINY, (64, 128), attn=attn)
    pv = pixels(TINY, grid)
    ref = VisionTowerReference(state, TINY).forward(pv, torch.tensor(grid))
    got = enc.encode(pv, grid)
    assert got.dtype == torch.bfloat16 and got.shape == ref.shape == (pv.shape[0] // 4, 32)
    assert pcc(got.float(), ref) > floor


@pytest.mark.parametrize("attn,floor", ATTN)
@pytest.mark.parametrize("grid", [[[1, 8, 12]], [[1, 8, 12], [1, 6, 10]]])
def test_real_dims_tower_on_the_stand_in_equals_the_host_tower(dev, grid, attn, floor):
    """hidden 1152, head 72 -> 96, MLP 4304 -> 4320, merger 4608 -> 2048: the padded layouts, the interleaved rotary, the column-sharded fc2 and the host gather of 4 x 512."""
    enc, state = encoder(dev, REAL2, (512,), attn=attn)
    pv = pixels(REAL2, grid)
    ref = VisionTowerReference(state, REAL2).forward(pv, torch.tensor(grid))
    got = enc.encode(pv, grid)
    assert got.dtype == torch.bfloat16 and got.shape == ref.shape == (pv.shape[0] // 4, 2048)
    assert pcc(got.float(), ref) > floor
    # the windows the SDPA ran with: one per frame, the padded rows their own window, closing at the bucket
    _, rec = dev
    n = pv.shape[0]
    bounds = [0] + [sum(t * h * w for t, h, w in grid[: i + 1]) for i in range(len(grid))] + [512]
    assert rec.windows and all(w == bounds for w in rec.windows) and n < 512


def test_one_image_in_two_buckets_gives_the_same_features(dev):
    """The padded patches attend only among themselves: the bucket changes time, not the answer (to bf16 / GEMM-blocking noise)."""
    grid = [[1, 4, 6]]
    pv = pixels(TINY, grid)
    small, _ = encoder(dev, TINY, (64,))
    big, _ = encoder(dev, TINY, (256,))  # same weights (same seed), 256 rows
    assert pcc(small.encode(pv, grid).float(), big.encode(pv, grid).float()) > 0.9999


def test_an_image_above_the_ladder_is_refused_before_the_device(dev, expect_error):
    enc, _ = encoder(dev, TINY, (64,))
    _, rec = dev
    before = len(rec.calls)
    with expect_error(ValueError, match="exceeds the largest row bucket 64"):
        enc.encode(pixels(TINY, [[1, 10, 10]]), [[1, 10, 10]])  # 100 patches
    assert len(rec.calls) == before


def test_a_bucket_per_image_and_prewarm_runs_both_window_forms_of_every_bucket(dev):
    enc, _ = encoder(dev, TINY, (64, 128, 256))
    _, rec = dev
    rec.windows.clear()
    enc.prewarm()
    # per bucket: a full image (windows [0, rows]) and one four patches short ([0, rows - 4, rows]) per block
    per_block = [w for w in rec.windows[:: TINY.depth]]
    assert per_block == [[0, 64], [0, 60, 64], [0, 128], [0, 124, 128], [0, 256], [0, 252, 256]]
    rec.windows.clear()
    enc.encode(pixels(TINY, [[1, 8, 10]]), [[1, 8, 10]])  # 80 patches -> the 128 bucket
    assert rec.windows[0] == [0, 80, 128]


def test_load_uploads_the_weights_then_compiles_the_programs_and_reads_the_checkpoint_names(dev, monkeypatch, caplog):
    state = state_of(TINY)
    order = []

    class Ck:
        def __init__(self, root):
            assert root == "snapshot"

        def names_with_prefix(self, p):
            assert p == "model.visual."
            return ["model.visual." + k for k in state]

        def tensor(self, n):
            return state[n[len("model.visual.") :]]

    monkeypatch.setattr(VD, "Qwen4Checkpoint", Ck)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import persist_guard as pg

    dram, l1s = iter([100, 1100, 1300]), iter([7, 7])  # before, after the weights, after the programs / before, after
    monkeypatch.setattr(pg, "dram_bytes", lambda mesh: next(dram))
    monkeypatch.setattr(pg, "l1_small_bytes", lambda mesh: next(l1s))
    mesh, _ = dev
    orig_load, orig_prewarm = tower_module.VisionTower.load, VD.DeviceVisionEncoder.prewarm
    monkeypatch.setattr(tower_module.VisionTower, "load", lambda self: order.append("weights") or orig_load(self))
    monkeypatch.setattr(VD.DeviceVisionEncoder, "prewarm", lambda self: order.append("programs") or orig_prewarm(self))
    with caplog.at_level("INFO", logger="vllm.qwen4.vision_device"):
        enc = VD.DeviceVisionEncoder.load(mesh, "snapshot", ladder=(64,), config=TINY)
    assert order == ["weights", "programs"] and enc.ladder == (64,) and enc.tower.weights is not None
    # audit F7: the V0 evidence line must FORMAT (loguru does not %-format; a stdlib logger does) and carry the measured bytes per bank
    (line,) = [r.getMessage() for r in caplog.records if r.name == "vllm.qwen4.vision_device"]
    assert (
        "weights +1000 B/bank" in line
        and "programs +200 B/bank" in line
        and "L1_SMALL +0 B/bank" in line
        and "%" not in line
    )


def test_the_sdpa_chunk_lever_defaults_to_128_and_an_explicit_value_overrides_it(dev, monkeypatch, expect_error):
    stock = VD._STOCK_CHUNK
    assert tower_module.sdpa_chunk_size is stock and [stock(r) for r in (4096, 2048, 1024, 512)] == [256, 256, 64, 64]
    monkeypatch.delenv("QWEN4_VISION_SDPA_CHUNK", raising=False)
    encoder(
        dev, TINY, (64,)
    )  # D-419: nothing set = 128 (the launch exports the same value; the TIS catalog entry exports nothing)
    assert [tower_module.sdpa_chunk_size(r) for r in (4096, 2048, 512, 1024, 192, 64)] == [128, 128, 128, 128, 64, 64]
    monkeypatch.setenv("QWEN4_VISION_SDPA_CHUNK", "64")  # the documented fallback
    encoder(dev, TINY, (64,))
    assert [tower_module.sdpa_chunk_size(r) for r in (4096, 2048, 512)] == [64, 64, 64]
    monkeypatch.setenv("QWEN4_VISION_SDPA_CHUNK", "0")  # explicit 0 = the stock chunks, in the same process
    encoder(dev, TINY, (64,))
    assert tower_module.sdpa_chunk_size is stock


def test_the_fidelity_lever_defaults_to_the_exact_linears_and_an_explicit_hifi2_restores_the_old_config(
    dev, monkeypatch, expect_error
):
    stock = VD._LINEAR_FIDELITY[
        "HiFi2"
    ]  # the import-time config, not the module global (an earlier test's encoder has already set the HiFi4 default)
    assert stock is not tower_module.EXACT_COMPUTE
    monkeypatch.setattr(tower_module, "LINEAR_COMPUTE", stock)  # restored by monkeypatch after the test
    monkeypatch.delenv("QWEN4_VISION_FIDELITY", raising=False)
    encoder(dev, TINY, (64,))
    assert tower_module.LINEAR_COMPUTE is tower_module.EXACT_COMPUTE  # D-413: the flag's setting is HiFi4
    monkeypatch.setenv("QWEN4_VISION_FIDELITY", "HiFi2")
    encoder(dev, TINY, (64,))
    assert tower_module.LINEAR_COMPUTE is stock  # an explicit HiFi2 restores the qwen38 config in the same process
    monkeypatch.setenv("QWEN4_VISION_FIDELITY", "HiFi4")
    encoder(dev, TINY, (64,))
    assert tower_module.LINEAR_COMPUTE is tower_module.EXACT_COMPUTE
    monkeypatch.setenv("QWEN4_VISION_FIDELITY", "HiFi3")
    with expect_error(ValueError, match="HiFi3"):
        encoder(dev, TINY, (64,))
