# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a52 (stage 4): the preview's linears at full size (10 s clip, both CFG sequences in one pass, 14,496 rows per
device). One job: (1) optional blocking sweep of every matmul shape a full CFG pass runs (the MODSPLIT tails' 1,280
rows too), the winners into layers_magi2.MM_TUNE; (2) same-job A/B of the a52 switches (and a46's) on the whole
preview, one CFG step, off / on alternated."""

import itertools
import json
import os
import time

import pytest
import torch
import ttnn
from loguru import logger

from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
from models.tt_dit.tests.models.magi2.test_a46_full import _full_inputs, _switches
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import FULL_SECONDS, MESH, _ckpt, _pcc


def _candidates(m: int, k: int, n: int, grid) -> list[tuple]:
    """MM_BIG_CFG-format blockings to try for an (m, k, n)-tile matmul."""
    out = [("auto",)]
    ks = [b for b in (8, 4, 16, 6, 12) if k % b == 0][:2] or [next(b for b in range(min(k, 8), 0, -1) if k % b == 0)]
    for gx, gy in ((grid.x, grid.y), (min(grid.x, 11), min(grid.y, 10))):
        for mb, kb, nb in itertools.product((8, 16), ks, (4, 8, 16)):
            nb = min(nb, n)
            if (gx, gy) != (grid.x, grid.y) and ((mb, nb) != (8, 8) or kb != ks[0]):
                continue
            if mb > -(-m // gy) * 2:
                continue
            sb = (2, 2) if mb % 2 == 0 and nb % 2 == 0 else (1, 1)
            if nb % 4 == 0 and (mb == 4 or nb == 4):
                sb = (1, 4)
            out.append(("mm", gx, gy, mb, kb, nb, *sb))
    seen, uniq = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def _sweep(mesh_device, model, run_pass):
    """Records every layers_magi2.matmul call (tiled, bias-free, flat weight) of one pass, then times each unique
    shape (>= MAGI2_A52_MIN_ROWS rows, current >= 0.08 ms): the current path vs the candidates; winners (< 0.97 x
    current, PCC >= 0.9999 vs current) go into MM_TUNE. Returns the per-shape results."""
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm

    calls, orig = {}, lm.matmul

    def rec(x, w, *, compute, dtype, bias=None):
        if bias is None and x.layout == ttnn.TILE_LAYOUT and all(d == 1 for d in list(w.padded_shape)[:-2]) \
                and all(d == 1 for d in list(x.padded_shape)[:-2]):  # fmt: skip
            key = (tuple(x.padded_shape), tuple(w.padded_shape), str(x.dtype), str(w.dtype), str(dtype))
            if key not in calls:
                calls[key] = [ttnn.clone(x), w, compute, dtype, 0]
            calls[key][4] += 1
        return orig(x, w, compute=compute, dtype=dtype, bias=bias)

    lm.matmul = tm.matmul = rec
    try:
        run_pass()
    finally:
        lm.matmul = tm.matmul = orig
    ttnn.synchronize_device(mesh_device)
    logger.info(f"A52 SWEEP: {len(calls)} shapes")
    reps = int(os.environ.get("MAGI2_MM_REPS", "5"))
    grid = mesh_device.compute_with_storage_grid_size()
    min_rows = int(os.environ.get("MAGI2_A52_MIN_ROWS", "1024"))

    def timed(fn):
        y = fn()
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(reps):
            ttnn.deallocate(y)
            y = fn()
        ttnn.synchronize_device(mesh_device)
        return (time.time() - t0) / reps * 1000, y

    host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
    results = []
    tune_was = lm.A52["tune"]
    lm.A52["tune"] = False
    try:
        for key, (x, w, compute, dtype, count) in calls.items():
            m, k, n = key[0][-2] // 32, key[0][-1] // 32, key[1][-1] // 32
            if key[0][-2] < min_rows:
                continue
            res = {"m": m, "k": k, "n": n, "dtypes": key[2:], "calls": count, "times": {}}
            cur, ref = timed(lambda: orig(x, w, compute=compute, dtype=dtype))
            res["times"]["current"] = round(cur, 4)
            if cur < float(os.environ.get("MAGI2_A52_MIN_MS", "0.1")):
                ttnn.deallocate(ref)
                continue
            ref_h = host(ref)
            ttnn.deallocate(ref)
            best = (cur, None)
            for cfg in _candidates(m, k, n, grid):
                try:
                    ms, y = timed(lambda cfg=cfg: lm.run_mm_cfg(x, w, cfg, compute, dtype))
                    p = _pcc(host(y), ref_h)
                    ttnn.deallocate(y)
                    res["times"][str(cfg)] = [round(ms, 4), round(p, 7)]
                    if p >= 0.9999 and ms < best[0]:
                        best = (ms, cfg)
                except Exception as e:  # noqa: BLE001 - recorded
                    res["times"][str(cfg)] = f"err {type(e).__name__}: {str(e)[:80]}"
            res["best"] = [round(best[0], 4), best[1]]
            if best[1] is not None and best[0] < 0.97 * cur:
                lm.MM_TUNE[(m, k, n, *key[2:])] = best[1]
                res["tuned"] = True
            logger.info(f"A52 SWEEP {json.dumps(res, default=str)}")
            results.append(res)
    finally:
        lm.A52["tune"] = tune_was
        for v in calls.values():
            ttnn.deallocate(v[0])
    logger.info(f"A52 MM_TUNE {json.dumps({str(k): v for k, v in lm.MM_TUNE.items()})}")
    return results


model_masks: list = []  # the pair's masks (for the tailreal state)


def _a52_switches(model):
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm

    sw = _switches(model)
    sw["a52remap"] = (lambda on: lm.A52.update(remap=on), lambda: dict(lm.A52))
    sw["tailreal"] = (lambda on: lm.A52.update(tailreal=on), lambda: [lm.A52["tailreal"], lm.tail_of(model_masks[0])
                                                                     if model_masks else None])  # fmt: skip
    sw["moeksplit"] =(lambda on: tm.MOE_KSPLIT.update(on=on), lambda: dict(tm.MOE_KSPLIT))
    sw["gqkv"] = (lambda on: tm.GQKV.update(on=on, mono=True), lambda: dict(tm.GQKV))
    from models.tt_dit.models.transformers.magi2 import a36_kernels as a36k

    bad_gexp = lambda: any(n == "gexp" and not ok for (n, _), ok in a36k.CHECKED.items())  # noqa: E731
    sw["gexp"] = (lambda on: a36k.A36.update(gexp=on and not bad_gexp()),
                  lambda: [a36k.A36["gexp"], {str(k): v for k, v in a36k.CHECKED.items() if k[0] == "gexp"}])  # fmt: skip
    sw["mmtune"] =(lambda on: lm.A52.update(tune=on), lambda: [lm.A52["tune"], len(lm.MM_TUNE)])
    if hasattr(tm, "ROWSPLIT"):  # a50's row-split residual, when merged
        sw["rowsplit"] = (lambda on: tm.ROWSPLIT.update(on=on), lambda: dict(tm.ROWSPLIT))
    group = [k for k in ("a52remap", "mmtune", "gexp") if k in sw]
    sw["a52all"] = (lambda on: [sw[k][0](on) for k in group], lambda: [sw[k][1]() for k in group])
    return sw


_DEFAULT_OFF = ("sdpalofi", "lpexactnorm", "xrmag4", "gqkv", "tailreal", "moeksplit")


@MESH
@pytest.mark.timeout(1500)
def test_a52_full(mesh_device):
    """MAGI2_A52_SWEEP=1: the blocking sweep first (winners in MM_TUNE, used when "mmtune" is on). Then the A/B of
    MAGI2_FULL_AB (names: a52remap, moeksplit, gqkv, mmtune, a52all, rowsplit, and a46's), each off / on alternated
    MAGI2_AB_REPS times after a warm-up of each, untraced; outputs on vs off (max diff, PCC). MAGI2_FULL_AB_LP=1: the
    same in the low-precision configuration. Writes a52_full.json."""
    names = [n for n in os.environ.get("MAGI2_FULL_AB", "").replace("+", ",").split(",") if n]
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model = pipe.transformer
    model.speculate, model.trace = False, False
    pair, pair_rows, tv, ta = _full_inputs(pipe, model, seconds)
    model_masks[:] = [pair.masks]

    def step():
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, out

    t_first = step()[0]
    summary = {"first_step_s": round(t_first, 3)}
    if os.environ.get("MAGI2_A52_SWEEP", "0") == "1":
        t0 = time.time()
        summary["sweep"] = _sweep(mesh_device, model, step)
        summary["sweep_s"] = round(time.time() - t0, 1)
    switches, reps = _a52_switches(model), int(os.environ.get("MAGI2_AB_REPS", "3"))
    lp = os.environ.get("MAGI2_FULL_AB_LP") == "1"
    for tag in ("lossless", "low_precision") if lp else ("lossless",):
        if tag == "low_precision":
            model.set_low_precision(**model.low_precision_env())
            model.prepare_expert_weights()
            step()
        for name in names:
            if name not in switches:
                summary[f"{tag}:{name}"] = "unknown switch"
                continue
            setter, state = switches[name]
            res, outs = {"before": state(), "off": [], "on": []}, {}
            try:
                for on in (False, True):
                    setter(on)
                    step()
                    outs[on] = [tuple(t.clone() for t in o) for o in step()[1]]
                for _ in range(reps):
                    for on in (False, True):
                        setter(on)
                        res["on" if on else "off"].append(round(step()[0], 4))
                res["median_off_on"] = [sorted(res["off"])[reps // 2], sorted(res["on"])[reps // 2]]
                res["max_diff_on_vs_off"] = [float((a - b).abs().max()) for o1, o2 in zip(outs[True], outs[False])
                                             for a, b in zip(o1, o2)]  # fmt: skip
                res["pcc_on_vs_off"] = [round(_pcc(a, b), 7) for o1, o2 in zip(outs[True], outs[False])
                                        for a, b in zip(o1, o2)]  # fmt: skip
            except Exception as e:  # noqa: BLE001 - recorded
                res["error"] = f"{type(e).__name__}: {e}"
            res["after"] = state()
            setter(name not in _DEFAULT_OFF)
            summary[f"{tag}:{name}"] = res
            logger.info(f"A52 AB {tag} {name}: {json.dumps(res, default=str)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        with open(os.path.join(out_dir, "a52_full.json"), "w") as f:
            json.dump(summary, f, indent=1, default=str)
    except OSError as e:
        logger.warning(f"a52_full.json not written: {e}")
    logger.info(f"A52 SUMMARY {json.dumps({k: v for k, v in summary.items() if k != 'sweep'}, default=str)}")


@MESH
@pytest.mark.timeout(600)
def test_a52_remap_kernels(mesh_device):
    """mask_kcat / moe_kcat with a row remap (two row-tile ranges) bitwise equal to the same kernels on the sliced and
    concatenated rows, including mixed row-tiles (several modalities in one tile)."""
    from models.tt_dit.models.transformers.magi2.eltwise_kernel import mask_kcat, moe_kcat
    from models.tt_dit.utils import tensor

    gen = torch.Generator().manual_seed(3)
    rt, c = 64, 256
    r = rt * 32
    mod = torch.zeros(r, dtype=torch.long)
    mod[20 * 32 + 5 : 24 * 32 + 7] = 1  # audio, starting / ending inside a row-tile
    mod[24 * 32 + 7 : 25 * 32 + 3] = 2  # text
    mod[25 * 32 + 3 : 28 * 32] = -1  # padding
    mod[50 * 32 + 17 : 60 * 32] = 1
    mod[60 * 32 : 61 * 32 + 9] = 2
    tail = [(20, 28), (50, 64)]
    dev = lambda t, dt: tensor.from_torch(t, device=mesh_device, dtype=dt)  # noqa: E731
    masks = [dev((mod == m).float().view(1, 1, r, 1), ttnn.float32) for m in range(3)]
    x = dev(torch.randn(1, 1, r, c, generator=gen), ttnn.bfloat16)
    n0, d1, n_out = tail[0][1] - tail[0][0], tail[1][0], sum(b - a for a, b in tail)
    rows = (n0, tail[0][0], d1, n_out)

    def cut(t):
        parts = [ttnn.slice(t, [0, 0, a * 32, 0], [t.shape[0], t.shape[1], b * 32, t.shape[-1]]) for a, b in tail]
        return ttnn.concat(parts, dim=2)

    h = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
    got = h(mask_kcat(x, masks, rows=rows))
    ref = h(mask_kcat(cut(x), [cut(m) for m in masks]))
    assert got.shape == ref.shape and torch.equal(got.view(torch.int16), ref.view(torch.int16)), "mask_kcat remap"
    a = dev(torch.randn(1, 4, r, 64, generator=gen), ttnn.bfloat16)
    b = dev(torch.randn(1, 1, r, 64, generator=gen), ttnn.bfloat16)
    cc = dev(torch.randn(1, 1, r, 96, generator=gen), ttnn.bfloat16)
    got = h(moe_kcat(a, b, cc, masks, rows=rows))
    ref = h(moe_kcat(cut(a), cut(b), cut(cc), [cut(m) for m in masks]))
    assert got.shape == ref.shape and torch.equal(got.view(torch.int16), ref.view(torch.int16)), "moe_kcat remap"
    # moe_kcat with one all-ones mask of 32 rows: c unmasked on every row
    ones = dev(torch.ones(1, 1, 32, 1), ttnn.float32)
    got = h(moe_kcat(a, b, cc, [ones])).float()
    at = h(a).float()
    exp = torch.cat([at[0, i] for i in range(4)] + [h(b).float()[0, 0], h(cc).float()[0, 0]], dim=-1)
    assert torch.equal(got[0, 0], exp), "moe_kcat ones mask"
    logger.info("A52 remap kernels: bitwise")
