# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a69 (stage 4 session 19): the row-split residual's pre mix + pre-norm as one op (a69_kernels "pmn").
test_a69_kernels: pre_mix_norm against mhc_mix (prev3) + sumsq + norm_apply (nrs) at the full-size rows (bitwise on
every device, one and three modalities) and their device time. test_full_size_a69_ab: same-job A/B of the whole
preview CFG step, off / on alternated."""

import json
import os
import time

import pytest
import torch
import ttnn
from loguru import logger

from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import FULL_SECONDS, MESH, _ckpt, _pcc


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
def test_a69_kernels(mesh_device):
    from models.tt_dit.models.transformers.magi2.a69_kernels import pre_mix_norm
    from models.tt_dit.models.transformers.magi2.eltwise_kernel import norm_apply
    from models.tt_dit.models.transformers.magi2.layers_magi2 import sumsq
    from models.tt_dit.models.transformers.magi2.mhc_mix import mhc_mix

    r = int(os.environ.get("MAGI2_A69_ROWS", "3648"))
    C, eps = 3072, 1e-6
    gen = torch.Generator().manual_seed(0)
    rep = ttnn.ReplicateTensorToMesh(mesh_device)

    def dev(t, dtype):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=rep)

    s = dev(torch.randn(1, 1, r, 4 * C, generator=gen) * 2, ttnn.bfloat16)
    hp = dev(torch.rand(1, 1, r, 32, generator=gen) * 1.5, ttnn.bfloat16)
    res = {}
    for M in (1, 3):
        w = torch.rand(M, 1, C, generator=gen) + 0.5
        wb = dev(w.expand(M, 32, C).reshape(1, 1, 32 * M, C).contiguous(), ttnn.float32)
        masks = None
        if M > 1:  # modality runs not aligned to tiles (mixed row-tiles)
            code = torch.zeros(r, dtype=torch.long)
            code[r - 200 : r - 77] = 1
            code[r - 77 :] = 2
            masks = [dev((code == k).float().view(1, 1, r, 1), ttnn.float32) for k in range(M)]

        def ref():
            x = mhc_mix(s, hp, 4, mode=4, n_out=1)
            return norm_apply(x, sumsq(x), wb, masks, dtype=ttnn.bfloat16, ss=(1.0 / C, eps))

        def fast():
            return pre_mix_norm(s, hp, wb, masks, 1.0 / C, eps)

        a, b = fast(), ref()
        res[f"m{M}_bitwise"] = _bits_equal(a, b)
        ta, tb = ttnn.to_torch(ttnn.get_device_tensors(a)[0]).float(), ttnn.to_torch(ttnn.get_device_tensors(b)[0]).float()
        res[f"m{M}_max_diff"] = float((ta - tb).abs().max())
        res[f"m{M}_ms"] = [round(_time(mesh_device, ref), 3), round(_time(mesh_device, fast), 3)]
        logger.info(f"a69 pmn M={M}: bitwise {res[f'm{M}_bitwise']}, max diff {res[f'm{M}_max_diff']}, "
                    f"ref / fast ms {res[f'm{M}_ms']}")  # fmt: skip
    logger.info(f"A69 KERNELS {json.dumps(res)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a69_kernels.json"), "w") as f:
        json.dump(res, f, indent=1)
    assert res["m1_bitwise"] and res["m3_bitwise"], res


@MESH
@pytest.mark.timeout(1500)
def test_full_size_a69_ab(mesh_device):
    """One CFG step at full size (test_full_size_a68_ab's inputs, untraced), a69 pmn off / on alternated
    MAGI2_AB_REPS times (default 3) after a warm-up of each; outputs on vs off compared (expected bit-identical)."""
    from models.tt_dit.models.transformers.magi2 import a36_kernels as a36k
    from models.tt_dit.models.transformers.magi2 import a69_kernels as a69k
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair
    from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
    from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import HEIGHT, SEED, TEXT_TOKENS, WIDTH

    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    reps = int(os.environ.get("MAGI2_AB_REPS", "3"))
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

    disabled = [False]  # the model turned pmn off (setup / compile failure): do not retry it every step

    def step(on):
        failed = disabled[0] or any(n == "a69pmn" and not same for (n, _), same in a36k.CHECKED.items())
        a69k.A69["pmn"] = on and not failed
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, [tuple(t.clone() for t in o) for o in out]

    res = {"off": [], "on": [], "local_rows": list(pair.local)}
    outs = {False: step(False)[1], True: step(True)[1]}  # warm-up (compile, first-call self-checks) of both
    res["engaged"] = bool(a69k.A69["pmn"])
    disabled[0] = not res["engaged"]
    res["self_checks"] = {str(k): v for k, v in a36k.CHECKED.items() if k[0] in ("a69pmn", "hsk", "presk")}
    for _ in range(reps):
        for on in (False, True):
            dt, outs[on] = step(on)
            res["on" if on else "off"].append(round(dt, 4))
            logger.info(f"A69 AB on={on}: {dt:.4f} s")
    cmp = []
    for o1, o2 in zip(outs[False], outs[True]):
        for a, b in zip(o1, o2):
            cmp.append({"pcc": _pcc(a, b), "max_diff": float((a.double() - b.double()).abs().max()),
                        "bit_identical": bool(torch.equal(a, b))})  # fmt: skip
    res.update(mean_off=sum(res["off"]) / reps, mean_on=sum(res["on"]) / reps, outputs_on_vs_off=cmp)
    logger.info(f"A69 AB {json.dumps(res)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a69_ab.json"), "w") as f:
        json.dump(res, f, indent=1)
    assert res["engaged"], "a69 pmn did not engage"
    assert all(c["bit_identical"] for c in cmp), cmp
