# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a68 (stage 4 session 19): small ops around the preview attention fused (a36_kernels "qkh", "gseg").
test_a68_kernels: the kernels against the ops they replace at the full-size shapes (bitwise on every device) and
their device time. test_full_size_a68_ab: same-job A/B of the whole preview CFG step, off / on alternated."""

import json
import os
import time

import pytest
import torch
import ttnn
from loguru import logger

from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import FULL_SECONDS, MESH, _ckpt, _pcc

HL, D = 6, 128


def _bits_equal(a: ttnn.Tensor, b: ttnn.Tensor) -> bool:
    for x, y in zip(ttnn.get_device_tensors(a), ttnn.get_device_tensors(b)):
        x, y = ttnn.to_torch(x), ttnn.to_torch(y)
        if list(x.shape) != list(y.shape) or not torch.equal(x.contiguous().view(torch.int16), y.contiguous().view(torch.int16)):
            return False
    return True


def _time(mesh_device, fn, reps=10) -> float:
    fn()
    ttnn.synchronize_device(mesh_device)
    t0 = time.time()
    for _ in range(reps):
        fn()
    ttnn.synchronize_device(mesh_device)
    return 1000 * (time.time() - t0) / reps


@MESH
@pytest.mark.timeout(900)
def test_a68_kernels(mesh_device):
    from models.tt_dit.models.transformers.magi2 import a36_kernels as a36k

    r0, r = [int(v) for v in os.environ.get("MAGI2_A68_ROWS", "7232,14592").split(",")]
    gen = torch.Generator().manual_seed(0)
    rep = ttnn.ReplicateTensorToMesh(mesh_device)

    def dev(t, dtype):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=rep)

    qkv = dev(torch.randn(1, 1, r, 3 * HL * D, generator=gen) * 3, ttnn.bfloat16)
    wq = dev((torch.rand(1, 1, 1, D, generator=gen) + 0.5).expand(1, 1, 32, D).contiguous(), ttnn.float32)
    wk = dev((torch.rand(1, 1, 1, D, generator=gen) + 0.5).expand(1, 1, 32, D).contiguous(), ttnn.float32)
    ang = torch.rand(1, 1, r, 48, generator=gen) * 6
    cos = torch.cat([ang.cos(), ang.cos(), torch.ones(1, 1, r, 32)], dim=-1)
    sin_s = torch.cat([-ang.sin(), ang.sin(), torch.zeros(1, 1, r, 32)], dim=-1)
    cos, sin_s = dev(cos, ttnn.float32), dev(sin_s, ttnn.float32)
    eps, half = 1e-6, 48
    segs = [(0, r0), (r0, r)]

    def ref():
        q_h, k_h, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=HL, num_kv_heads=HL, transpose_k_heads=False)
        q, k = a36k.qk_norm_rope(q_h, k_h, wq, wk, cos, sin_s, eps=eps, half=half)
        out = [ttnn.slice(t, [0, 0, a, 0], [1, HL, b, D]) for a, b in segs for t in (q, k, v)]
        for t in (q_h, k_h, q, k, v):
            ttnn.deallocate(t)
        return out

    def fast():
        return a36k.qkv_heads_norm_rope(qkv, HL, r0, wq, wk, cos, sin_s, eps=eps, half=half)

    res = {"rows": [r0, r]}
    want, got = ref(), fast()
    res["qkh_bitwise"] = [_bits_equal(a, b) for a, b in zip(got, want)]
    # one segment as well
    got1 = a36k.qkv_heads_norm_rope(qkv, HL, r, wq, wk, cos, sin_s, eps=eps, half=half)
    q_h, k_h, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=HL, num_kv_heads=HL, transpose_k_heads=False)
    q, k = a36k.qk_norm_rope(q_h, k_h, wq, wk, cos, sin_s, eps=eps, half=half)
    res["qkh_one_segment_bitwise"] = [_bits_equal(a, b) for a, b in zip(got1, (q, k, v))]
    res["qkh_ref_ms"] = _time(mesh_device, ref)
    res["qkh_ms"] = _time(mesh_device, fast)

    # gseg: SDPA-like per-segment outputs [1, HL, R_s, 128] and linear_g's [R, 32]
    outs = [dev(torch.randn(1, HL, b - a, D, generator=gen), ttnn.bfloat16) for a, b in segs]
    g = dev(torch.randn(1, 1, r, 32, generator=gen) * 2, ttnn.bfloat16)

    def gref():
        cat = ttnn.concat(outs, dim=2)
        merged = ttnn.experimental.nlp_concat_heads(cat)
        y = a36k.gate_mul_g(merged, g, D // 32)
        ttnn.deallocate(cat)
        ttnn.deallocate(merged)
        return y

    def gfast():
        return a36k.gate_mul_gseg(outs, g, D // 32)

    res["gseg_bitwise"] = _bits_equal(gfast(), gref())
    res["gseg_one_segment_bitwise"] = _bits_equal(
        a36k.gate_mul_gseg([outs[0]], ttnn.slice(g, [0, 0, 0, 0], [1, 1, r0, 32]), D // 32),
        a36k.gate_mul_g(ttnn.experimental.nlp_concat_heads(outs[0]), ttnn.slice(g, [0, 0, 0, 0], [1, 1, r0, 32]), D // 32))
    res["gseg_ref_ms"] = _time(mesh_device, gref)
    res["gseg_ms"] = _time(mesh_device, gfast)

    # rtw1: route()'s tail after top-k as one op vs route_probs + ttnn.sum + clamp + route_divide
    s_rows = r  # rows per head
    logits = torch.randn(1, HL, s_rows, 256, generator=gen) * 2
    scores = dev(torch.sigmoid(logits), ttnn.float32)
    bias = dev(torch.randn(1, HL, 1, 256, generator=gen) * 0.1, ttnn.float32)
    _, idx = ttnn.topk(ttnn.add(scores, bias), k=6, dim=-1, sorted=True)
    scale = 2.5

    def rref():
        probs = a36k.route_probs(scores, idx, 6)
        denom = ttnn.clamp(ttnn.sum(probs, dim=-1, keepdim=True), min=1e-12)
        return a36k.route_divide(probs, denom, scale)

    def rfast():
        return a36k.route_weights(scores, idx, 6, scale, mode=3)

    def f32_equal(a, b):
        for x, y in zip(ttnn.get_device_tensors(a), ttnn.get_device_tensors(b)):
            x, y = ttnn.to_torch(x), ttnn.to_torch(y)
            if not torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32)):
                return False
        return True

    res["rtw1_bitwise"] = f32_equal(rfast(), rref())
    res["rtw1_ref_ms"] = _time(mesh_device, rref)
    res["rtw1_ms"] = _time(mesh_device, rfast)
    # rtp: rtw1 + ring2's pack as one op vs pack_kernel(indices, rtw1)
    from models.tt_dit.models.transformers.magi2 import ring2

    def pref():
        w = rfast()
        out = ring2.pack_kernel(idx, w, 1)
        ttnn.deallocate(w)
        return out

    def pfast():
        return a36k.route_weights(scores, idx, 6, scale, mode=3, pack=True)

    res["rtp_bitwise"] = _bits_equal(pfast(), pref())
    res["rtp_ref_ms"] = _time(mesh_device, pref)
    res["rtp_ms"] = _time(mesh_device, pfast)
    logger.info(f"A68 KERNELS {json.dumps(res)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a68_kernels.json"), "w") as f:
        json.dump(res, f, indent=1)
    assert all(res["qkh_bitwise"]) and all(res["qkh_one_segment_bitwise"]), res
    assert res["gseg_bitwise"] and res["gseg_one_segment_bitwise"], res
    assert res["rtw1_bitwise"] and res["rtp_bitwise"], res


@MESH
@pytest.mark.timeout(1500)
def test_full_size_a68_ab(mesh_device):
    """One CFG step at full size (test_full_size_step_time's inputs, untraced), a68 off / on alternated
    MAGI2_AB_REPS times (default 3) after a warm-up of each; outputs on vs off compared (expected bit-identical).
    MAGI2_A68_AB_KEYS: the a36k.A36 keys toggled (default qkh,gseg,rtw1,rtp). Writes a68_ab.json."""
    from models.tt_dit.models.transformers.magi2 import a36_kernels as a36k
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair
    from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
    from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import HEIGHT, SEED, TEXT_TOKENS, WIDTH

    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    reps = int(os.environ.get("MAGI2_AB_REPS", "3"))
    keys = [k for k in os.environ.get("MAGI2_A68_AB_KEYS", "qkh:gseg:rtw1:rtp").replace(",", ":").split(":") if k]
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)
    default = {k: a36k.A36[k] for k in keys}

    def step(on):
        for k in keys:
            failed = any(n == k and not same for (n, _), same in a36k.CHECKED.items())
            a36k.A36[k] = on and default[k] and not failed
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, [tuple(t.clone() for t in o) for o in out]

    res = {"off": [], "on": [], "keys": keys, "local_rows": list(pair.local)}
    outs = {False: step(False)[1], True: step(True)[1]}  # warm-up (compile, first-call self-checks) of both
    res["engaged"] = {k: a36k.A36[k] for k in keys}
    res["self_checks"] = {str(k): v for k, v in a36k.CHECKED.items() if k[0] in keys}
    for _ in range(reps):
        for on in (False, True):
            dt, outs[on] = step(on)
            res["on" if on else "off"].append(round(dt, 4))
            logger.info(f"A68 AB on={on}: {dt:.4f} s")
    cmp = []
    for o1, o2 in zip(outs[False], outs[True]):
        for a, b in zip(o1, o2):
            cmp.append({"pcc": _pcc(a, b), "max_diff": float((a.double() - b.double()).abs().max()),
                        "bit_identical": bool(torch.equal(a, b))})  # fmt: skip
    res.update(mean_off=sum(res["off"]) / reps, mean_on=sum(res["on"]) / reps, outputs_on_vs_off=cmp)
    for k in keys:
        a36k.A36[k] = default[k]
    logger.info(f"A68 AB {json.dumps(res)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a68_ab.json"), "w") as f:
        json.dump(res, f, indent=1)
