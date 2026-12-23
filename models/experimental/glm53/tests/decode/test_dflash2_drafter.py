# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash 2 drafter on a TP8 stage (``tt/decode/dflash2.py``) against the host reference
(``reference/dflash2.py``) on the real drafter and the target's embedding / LM head: a context written 8 rows at a time
from random taps, then one block whose context ends mid-write (rows past it written but not visible).

    pytest models/experimental/glm53/tests/decode/test_dflash2_drafter.py -s
"""

from __future__ import annotations

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, PP_CACHE, SNAPSHOT, pcc
from models.experimental.glm53.tt.common import RM, TL, TPContext

MAX_SEQ = 4096


@pytest.fixture(scope="module")
def host_weights():
    from models.experimental.glm53.reference.dflash2 import drafter_dir
    from models.experimental.glm53.tt.decode.dflash2 import DFlash2Drafter
    from models.experimental.glm53.tt.weights import ModelSource

    try:
        drafter_dir()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no DFlash 2 checkpoint: {e}")
    from safetensors import safe_open

    cfg, lazy = DFlash2Drafter.load_weights()
    with safe_open(lazy.path, framework="pt", device="cpu") as f:
        w = {k: f.get_tensor(k) for k in f.keys()}
    src = ModelSource(SNAPSHOT)
    return cfg, w, src.embedding(), src.lm_head()


@CHECKPOINT_SKIP
@pytest.mark.parametrize("T", [8, 4])
@pytest.mark.parametrize("n_ctx, written", [(37, 40), (2100, 2104)], ids=["short", "window"])
def test_dflash2_drafter(column, host_weights, n_ctx, written, T) -> None:
    from models.experimental.glm53.reference.dflash2 import DFlash2
    from models.experimental.glm53.tt.decode.dflash2 import ROWS, DFlash2Drafter
    from models.experimental.glm53.tt.decode.model import LM_HEAD_DTYPE

    ctx = TPContext(column)
    cfg, w, embed, lm_head = host_weights
    n_taps, H = len(cfg["dflash_config"]["target_layer_ids"]), cfg["hidden_size"]
    assert written % ROWS == 0 and n_ctx <= written
    g = torch.Generator().manual_seed(n_ctx)
    taps = (torch.randn(written, n_taps, H, generator=g) * 2).to(torch.bfloat16)
    bonus = 3681  # " blue"-ish; any id

    ref = DFlash2(cfg, dict(w, embed=embed, lm_head=lm_head), max_seq=MAX_SEQ)
    ref.ctx(taps, 0)
    hid_w, logits_w = ref.block(bonus, n_ctx)
    drafts_w = ref.select(hid_w, logits_w, bonus)

    up = lambda x, dtype=ttnn.bfloat16, layout=TL: ctx.upload(x, dtype, layout)  # noqa: E731
    t0 = time.perf_counter()
    dev_embed = ttnn.as_tensor(
        embed.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=RM,
        device=ctx.device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ctx.replicate(),
        cache_file_name=str(PP_CACHE / "model.embed.rep"),
    )
    dev_head = ttnn.as_tensor(
        lm_head.t().contiguous().float(),
        dtype=LM_HEAD_DTYPE,
        layout=TL,
        device=ctx.device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ctx.shard(-1),
        cache_file_name=str(PP_CACHE / "model.lm_head.tp8d-1"),
    )
    dr = DFlash2Drafter(ctx, cfg, w, dev_embed, dev_head, dev_head.shape[-1], PP_CACHE, max_seq=MAX_SEQ, step_rows=T)
    logger.info(f"drafter built in {time.perf_counter() - t0:.0f} s")

    f32 = lambda v: up(torch.tensor([[[[float(v)]]]]), ttnn.float32)  # noqa: E731
    for p0 in range(0, written, T):
        acc = None
        for i in range(n_taps):
            part = dr.tap_partial(up(taps[p0 : p0 + T, i].reshape(1, 1, T, H)), i)
            acc = part if acc is None else ttnn.add(acc, part)
        dr.write_context(acc, f32(p0))

    b = up(torch.tensor([[[[bonus]]]], dtype=torch.int32), ttnn.int32, RM)
    hid, logits = dr.block(b, f32(n_ctx))
    drafts = dr.select(hid, logits, b)
    got_hid = ctx.download(hid).float().reshape(ROWS, H)
    got_lg = ctx.download_sharded(logits, -1).float().reshape(ROWS, -1)[:, : logits_w.shape[-1]]
    got_drafts = [int(v) for v in ctx.download(drafts).flatten()]
    assert len(got_drafts) == T - 1

    for r in range(ROWS):
        logger.info(
            f"row {r}: hid pcc {pcc(got_hid[r], hid_w[r].float()):.5f}, logits pcc {pcc(got_lg[r], logits_w[r]):.5f}"
        )
    top_dev = [set(got_lg[r].topk(16).indices.tolist()) for r in range(1, ROWS)]
    top_ref = [set(logits_w[r].topk(16).indices.tolist()) for r in range(1, ROWS)]
    overlap = sum(len(a & b) for a, b in zip(top_dev, top_ref)) / (16 * (ROWS - 1))
    logger.info(f"drafts device {got_drafts}\n       host   {drafts_w}; top-16 overlap {overlap:.1%}")
    # the context: every written row's K / V against the reference's (chip c holds KV head c)
    kv = ctx.download_sharded(dr.cache, 0).float()  # [tp, 1, max_seq, L * 2hd]
    hd = cfg["head_dim"]
    for i in range(cfg["num_hidden_layers"]):
        k_dev = kv[:, 0, :written, i * 2 * hd : i * 2 * hd + hd]
        k_ref = ref.Kc[i, :written].permute(1, 0, 2)  # [nkv, written, hd]
        assert pcc(k_dev.flatten(), k_ref.flatten()) > 0.99, f"layer {i}: context K"
    for r in range(ROWS):
        assert pcc(got_hid[r], hid_w[r].float()) > 0.98, f"row {r}: hidden state"
    # random taps give flat distributions: top-16 sets and drafts are near ties (bf16 weights: ~80% / 6 of 7)
    assert overlap > 0.7, f"top-16 candidates: {overlap:.1%} overlap"
    # the selector itself: the host's on the device's hidden states and logits picks the device's drafts
    own = ref.select(got_hid.to(torch.bfloat16), got_lg, bonus)
    logger.info(f"host selector on the device's block: {own}")
    assert sum(a == b for a, b in zip(got_drafts, own)) >= T - 2, f"drafts {got_drafts} vs {own}"
    # the forward: near ties on random taps (the real taps are scored end to end by the acceptance)
    agree = sum(a == b for a, b in zip(got_drafts, drafts_w))
    assert agree >= (T - 1) // 2, f"drafts {got_drafts} vs {drafts_w}"


@pytest.mark.parametrize("t", [2, 8])
def test_tap_rows_copy(column, t) -> None:
    """``DFlash2Taps.raw_rows`` copies the verify stream ([T, 32] tiles, as the layers leave it) out to RM rows as
    they are: residual-like rows, with a few large outlier channels, to bf16 rounding."""
    from models.experimental.glm53.tt.common import verify_mem
    from models.experimental.glm53.tt.decode.dflash2 import DFlash2Taps

    ctx, d = TPContext(column), 6144
    taps = DFlash2Taps(ctx, {"hidden_size": d, "dflash_config": {"target_layer_ids": [5]}}, {}, [])
    g = torch.Generator().manual_seed(t)
    x = torch.randn(1, 1, t, d, generator=g) * torch.logspace(-2, 1, t).reshape(1, 1, t, 1)
    x[..., :4] = 300.0  # massive-activation channels
    x = x.bfloat16().float()
    xt = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=TL,
        tile=ttnn.Tile([t, 32]),
        device=column,
        memory_config=verify_mem(ctx, d, t),
        mesh_mapper=ctx.replicate(),
    )
    got = ttnn.to_torch(ttnn.get_device_tensors(taps.raw_rows(xt))[0]).float()
    rel = ((got - x).abs() / x.abs().clamp_min(1e-3)).max().item()
    logger.info(f"T={t}: max rel err {rel:.2e}")
    assert rel < 1e-2
