# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3 DFlash 2 host reference against the GLM-5.3-Flash drafter's reference (same math), on small random
weights; the sliding window."""

import torch

from models.autoports.zai_org_glm_5_3_flash.tt.dflash2_ref import DFlash2Ref, random_weights, small_config
from models.experimental.glm53.reference.dflash2 import DFlash2, acceptance


def _pair(window=None, seed=0):
    cfg = small_config(n_taps=3, layers=2)
    cfg["dflash_config"]["target_layer_ids"] = cfg["target_layer_ids"]
    w = random_weights(cfg, seed=seed)
    mask_id = cfg["dflash_config"]["mask_token_id"]
    w["mask_embedding"] = w["embed_tokens.weight"][mask_id].clone()  # GLM-5.3: the mask row is the target's embedding
    ours = {k: v for k, v in w.items() if k not in ("embed_tokens.weight", "lm_head.weight", "mask_embedding")}
    ours["embed"], ours["lm_head"] = w["embed_tokens.weight"], w["lm_head.weight"]
    return cfg, DFlash2Ref(cfg, w), DFlash2(cfg, ours, max_seq=256, window=window)


def _taps(n, cfg, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, len(cfg["target_layer_ids"]), cfg["hidden_size"], generator=g).to(torch.bfloat16)


def test_matches_flash_reference():
    cfg, ref, ours = _pair()
    taps = _taps(40, cfg)
    for r in (ref, ours):
        r.ctx(taps[:30], 0)
        r.ctx(taps[30:], 30)  # appended in two steps, as the decode loop does
    for bonus, c in ((5, 40), (100, 33)):
        want = ref.block(bonus, c, c)
        hid, logits = ours.block(bonus, c)
        assert torch.equal(hid, want["hid"])
        assert torch.allclose(logits, want["logits"], atol=1e-5, rtol=0)
        assert ours.select(hid, logits, bonus) == ref.select(want["hid"], want["logits"], bonus)["drafts"]
    assert len(ours.propose(5, 40)) == ours.K


def test_sliding_window():
    window, q0 = 16, 60
    cfg, _, ours = _pair(window=window)
    taps = _taps(q0, cfg)
    ours.ctx(taps, 0)
    base = ours.block(3, q0)[0]
    # keys <= q0 - window are out of every block row's window (rows sit at q0 .. q0 + K)
    far = taps.clone()
    far[: q0 - window + 1] = _taps(q0 - window + 1, cfg, seed=2)
    ours.ctx(far, 0)
    assert torch.equal(ours.block(3, q0)[0], base)
    # the oldest key the last row sees: q0 + K - window + 1
    near = far.clone()
    near[q0 + ours.K - window + 1] = _taps(1, cfg, seed=3)[0]
    ours.ctx(near, 0)
    assert not torch.equal(ours.block(3, q0)[0], base)


def test_acceptance():
    assert acceptance([1, 2, 3], [1, 2, 3]) == 3
    assert acceptance([1, 2, 3], [1, 9, 3]) == 1
    assert acceptance([4, 2, 3], [1, 2, 3]) == 0
