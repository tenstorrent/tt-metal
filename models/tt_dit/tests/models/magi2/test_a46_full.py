# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a46 (stage 4): the preview DiT at full size (10 s clip, both CFG sequences in one pass): matmul blocking sweep on
the shapes a full-size pass runs, with the real activations and weights."""

import itertools
import json
import os
import time

import pytest
import torch
import ttnn
from loguru import logger

from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import (
    FULL_SECONDS,
    HEIGHT,
    MESH,
    SEED,
    TEXT_TOKENS,
    WIDTH,
    _ckpt,
    _pcc,
)
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import (  # noqa: F401 - collected here too (final numbers)
    test_full_size_step_time,
)


def _full_inputs(pipe, model, seconds):
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair

    cfg = pipe.config
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = [model.sequence((t_len, h, w), n_audio, n) for n in TEXT_TOKENS]
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    return PreviewSequencePair(*seqs), model.pair_text_rows(rows), tv, ta


def _candidates(x, w, dtype):
    """(name, callable(x, w, compute)) blockings to try for x @ w at large M."""
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm

    xs, ws = list(x.padded_shape), list(w.padded_shape)
    k, n, m = xs[-1] // 32, ws[-1] // 32, (xs[-2] * (xs[0] * xs[1] if len(xs) == 4 else 1)) // 32
    dev = x.device()
    g = dev.compute_with_storage_grid_size()
    out = []
    # 2D multicast with output blocks (per-core output split in out_block_h rows of tiles)
    pm, pn = -(-m // g.y), -(-n // g.x)
    for obh, kb in itertools.product((4, 8), (4, 8)):
        if k % kb or pm % obh:
            continue
        sh, sw = 1, next(s for s in (4, 2, 1) if pn % s == 0)
        cfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(g.x, g.y), in0_block_w=kb, out_subblock_h=sh,
            out_subblock_w=sw, out_block_h=obh, out_block_w=pn, per_core_M=pm, per_core_N=pn, transpose_mcast=False,
            fused_activation=None)  # fmt: skip
        out.append((f"mc2d_obh{obh}_kb{kb}_sb{sh}x{sw}",
                    lambda a, b, c, cfg=cfg: ttnn.matmul(a, b, program_config=cfg, dtype=dtype, compute_kernel_config=c)))  # fmt: skip
    # minimal_matmul on the full grid and on 11 x 10
    from models.tt_dit.utils.matmul import _compute_heuristic_blocking

    combos = [(g.x, g.y, 8, 8, 8, (2, 2)), (g.x, g.y, 16, 8, 8, (2, 2)), (g.x, g.y, 8, 8, 16, (1, 4)),
              (g.x, g.y, 16, 8, 16, (1, 4)), (g.x, g.y, 8, 4, 16, (1, 4))]  # fmt: skip
    for gx, gy in {(g.x, g.y), (min(g.x, 11), min(g.y, 10))}:
        mb, kb, nb, sb = _compute_heuristic_blocking(m * 32, k * 32, n * 32, gx, gy)
        combos.append((gx, gy, mb, kb, nb, sb))
    for gx, gy, mb, kb, nb, sb in combos:
        kb = next(b for b in range(min(kb, k), 0, -1) if k % b == 0)
        nb = min(nb, n)
        mb = max(sb[0], mb)
        if nb % sb[1] or mb % sb[0]:
            sb = (1, 1)
        if True:
            cfg = ttnn.MinimalMatmulConfig(M_block_size=mb, K_block_size=kb, N_block_size=nb, subblock_h=sb[0],
                                           subblock_w=sb[1], compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy))  # fmt: skip
            out.append((f"mm{gx}x{gy}_{mb}_{kb}_{nb}_{sb[0]}x{sb[1]}",
                        lambda a, b, c, cfg=cfg: ttnn.experimental.minimal_matmul(
                            input_tensor=a, weight_tensor=b, config=cfg, compute_kernel_config=c, dtype=dtype)))  # fmt: skip
    return out


@MESH
@pytest.mark.timeout(1500)
def test_mm_sweep_full(mesh_device):
    """Records every layers_magi2.matmul call of one full-size CFG pass of a 4-layer model (real weights, its
    activations), then times each unique shape: the current path, ttnn's auto config, and candidate blockings
    (2D multicast with output blocks, minimal_matmul). Writes mm_sweep.json (ms per call, output vs current)."""
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import Magi2PreviewTransformer

    cache = os.environ.get("MAGI2_DIT_CACHE")
    if not cache or os.environ.get("MAGI2_MM_SWEEP", "0") != "1":
        pytest.skip("set MAGI2_DIT_CACHE and MAGI2_MM_SWEEP=1")
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    model = Magi2PreviewTransformer(pipe.layout, num_layers=int(os.environ.get("MAGI2_PROF_LAYERS", "4")))
    model.load_cache(cache)
    model.speculate, model.trace = False, False
    pair, pair_rows, tv, ta = _full_inputs(pipe, model, seconds)
    model.forward_cfg(pair, pair_rows, tv, ta, 500.0)  # compile, self-checks

    calls, orig = {}, lm.matmul

    def rec(x, w, *, compute, dtype, bias=None):
        key = (tuple(x.padded_shape), tuple(w.padded_shape), str(x.dtype), str(w.dtype), str(dtype), bias is None)
        if key not in calls and bias is None:
            calls[key] = [ttnn.clone(x), w, compute, dtype, 0]
        if key in calls:
            calls[key][4] += 1
        return orig(x, w, compute=compute, dtype=dtype, bias=bias)

    lm.matmul = tm.matmul = rec
    try:
        model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
    finally:
        lm.matmul = tm.matmul = orig
    ttnn.synchronize_device(mesh_device)
    logger.info(f"MM SWEEP: {len(calls)} shapes: {list(calls)}")

    reps = int(os.environ.get("MAGI2_MM_REPS", "4"))

    def timed(fn, x, w, c):
        y = fn(x, w, c)
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(reps):
            ttnn.deallocate(y)
            y = fn(x, w, c)
        ttnn.synchronize_device(mesh_device)
        return (time.time() - t0) / reps * 1000, y

    def host(t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

    results = []
    min_rows = int(os.environ.get("MAGI2_MM_MIN_ROWS", "4096"))
    for key, (x, w, compute, dtype, count) in calls.items():
        rows = x.padded_shape[-2] * (x.padded_shape[0] * x.padded_shape[1])
        if rows < min_rows:
            continue
        res = {"x": key[0], "w": key[1], "dtypes": key[2:5], "calls_per_pass": count, "times_ms": {}, "diff": {}}
        cur_ms, ref = timed(lambda a, b, c: orig(a, b, compute=c, dtype=dtype), x, w, compute)
        ref_h = host(ref)
        ttnn.deallocate(ref)
        res["times_ms"]["current"] = round(cur_ms, 3)
        auto_ms, y = timed(lambda a, b, c: ttnn.matmul(a, b, dtype=dtype, compute_kernel_config=c), x, w, compute)
        res["times_ms"]["auto"] = round(auto_ms, 3)
        ttnn.deallocate(y)
        for name, fn in _candidates(x, w, dtype):
            try:
                ms, y = timed(fn, x, w, compute)
                yh = host(y)
                ttnn.deallocate(y)
                res["times_ms"][name] = round(ms, 3)
                res["diff"][name] = [float((yh - ref_h).abs().max()), round(_pcc(yh, ref_h), 7)]
            except Exception as e:  # noqa: BLE001 - recorded
                res["times_ms"][name] = f"err {type(e).__name__}: {str(e)[:120]}"
        best = min(((v, k) for k, v in res["times_ms"].items() if isinstance(v, float)), default=None)
        res["best"] = best
        logger.info(f"MM SWEEP {json.dumps(res, default=str)}")
        results.append(res)
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "mm_sweep.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)


def _switches(model):
    """name -> (setter(on), state()) for the full-size A/B."""
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm

    sw = {}
    cs_def = {**{k: v for k, v in tm.COLSPLIT_DEFAULTS.items() if k not in ("on", "min_rows")}, "traced": False}
    rows_def = tm.COLSPLIT_DEFAULTS.get("min_rows", 0) or 4096
    sw["colsplit"] = (lambda on: tm.COLSPLIT.update(on=on, min_rows=rows_def if on else 0, **cs_def),
                      lambda: [dict(tm.COLSPLIT), all(layer.colsplit_ok() for layer in model.block.layers)])  # fmt: skip
    if hasattr(lm, "MM_BIG"):
        sw["mmbig"] = (lambda on: lm.MM_BIG.update(on=on), lambda: [dict(lm.MM_BIG), sorted(map(str, lm._MM_BAD))[:4]])
    from models.tt_dit.models.transformers.magi2 import eltwise_kernel as ek

    sw["mixrows"] = (lambda on: ek.MIXROWS.update(on=on), lambda: dict(ek.MIXROWS))
    # LP candidate: ring SDPA at LoFi instead of HiFi2 (lossy; measured under MAGI2_FULL_AB_LP only)
    attns = [layer.attention for layer in model.block.layers]
    dev = model.layout.mesh_device
    mk = lambda f: ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=f, math_approx_mode=False,  # noqa: E731
                                                          fp32_dest_acc_en=False, packer_l1_acc=False)  # fmt: skip
    sdpa_cfgs = {False: mk(ttnn.MathFidelity.HiFi2), True: mk(ttnn.MathFidelity.LoFi)}

    def _sdpa_lofi(on):
        for a in attns:
            a.sdpa_compute = sdpa_cfgs[on]

    sw["sdpalofi"] = (_sdpa_lofi, lambda: str(attns[0].sdpa_compute))
    if hasattr(lm, "MODSPLIT"):
        sw["modsplit"] = (lambda on: lm.MODSPLIT.update(on=on), lambda: dict(lm.MODSPLIT))
    # LP: the exact pre-norms (norm_apply) instead of the fused LP norm, which lets the column-split residual engage
    sw["lpexactnorm"] = (lambda on: model.set_low_precision(**model.low_precision_env("FUSED_NORM=0" if on else "")),
                         lambda: [str(model.low_precision.get("fused_norm")) if model.low_precision else None,
                                  all(layer.colsplit_ok() for layer in model.block.layers)])  # fmt: skip
    sw["xrmag4"] = (lambda on: tm.XRMAG4.update(on=on), lambda: dict(tm.XRMAG4))
    sw["nomask"] = (lambda on: tm.NOMASK.update(on=on), lambda: dict(tm.NOMASK))
    if hasattr(lm, "TP_A2A"):  # a61: row-split TP collectives (all-to-all + full-K matmul / fused all-gather matmul)
        sw["tpa2a"] = (lambda on: lm.TP_A2A.update(on=on), lambda: {k: v for k, v in lm.TP_A2A.items() if k != "mm"})
        sw["tpagmm"] = (lambda on: lm.TP_AGMM.update(on=on), lambda: dict(lm.TP_AGMM))
        sw["tpboth"] = (lambda on: (lm.TP_A2A.update(on=on), lm.TP_AGMM.update(on=on)),
                        lambda: [lm.TP_A2A["on"], dict(lm.TP_AGMM)])  # fmt: skip
        mk = lm.TP_A2A["max_k"]
        # the all-to-all + full-K matmul on the attention projection only (not the MoE output), + TP_AGMM
        sw["tpattn"] = (lambda on: (lm.TP_A2A.update(on=on, max_k=24 if on else mk), lm.TP_AGMM.update(on=on)),
                        lambda: [lm.TP_A2A["on"], lm.TP_A2A["max_k"], dict(lm.TP_AGMM)])  # fmt: skip
        mr = lm.TP_A2A["mmrs_min_k"]
        # both, the MoE output (64 K tiles) by the fused matmul + column reduce-scatter + all-to-all instead
        sw["tpmmrs"] = (lambda on: (lm.TP_A2A.update(on=on, mmrs_min_k=64 if on else mr), lm.TP_AGMM.update(on=on)),
                        lambda: [lm.TP_A2A["on"], lm.TP_A2A["mmrs_min_k"], dict(lm.TP_AGMM)])  # fmt: skip
    group = [k for k in ("mmbig", "mixrows", "modsplit", "colsplit") if k in sw]
    sw["a46all"] = (lambda on: [sw[k][0](on) for k in group], lambda: [sw[k][1]() for k in group])
    return sw


@MESH
@pytest.mark.timeout(1500)
def test_full_ab(mesh_device):
    """Same-job A/B at full size (MAGI2_FULL_AB=name+name, see _switches): the whole preview, one CFG step (both
    sequences in one pass), each switch off / on alternated MAGI2_AB_REPS times after a warm-up of each, untraced
    (traced = untraced at this size); outputs on vs off (max diff, PCC). Writes full_ab.json."""
    spec = os.environ.get("MAGI2_FULL_AB", "")
    extra = os.path.join(os.path.dirname(__file__), "a46_ab_extra.txt")  # more names for a job already queued
    if os.path.exists(extra):
        with open(extra) as f:
            spec = "+".join(s for s in (f.read().strip(), spec) if s)
    names = [n for n in spec.replace("+", ",").split(",") if n]
    if not names:
        pytest.skip("set MAGI2_FULL_AB")
    from models.tt_dit.models.transformers.magi2 import eltwise_kernel as ek

    if "mixrows" in names:  # its first passes with the word loops: a kernel build failure stays inside the A/B
        ek.MIXROWS["on"] = False
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model = pipe.transformer
    model.speculate, model.trace = False, False
    pair, pair_rows, tv, ta = _full_inputs(pipe, model, seconds)

    def step():
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, out

    step()
    switches, reps, summary = _switches(model), int(os.environ.get("MAGI2_AB_REPS", "3")), {}
    # "lp:<name>": measured in the low-precision configuration only (after the lossless ones)
    lp = os.environ.get("MAGI2_FULL_AB_LP") == "1" or any(n.startswith("lp:") for n in names)
    for tag in ("lossless", "low_precision") if lp else ("lossless",):
        if tag == "low_precision":
            model.set_low_precision(**model.low_precision_env())
            model.prepare_expert_weights()
            step()
        for name in names:
            if name.startswith("lp:"):
                if tag != "low_precision":
                    continue
                name = name[3:]
            elif tag == "low_precision" and os.environ.get("MAGI2_FULL_AB_LP") != "1":
                continue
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
            setter(name not in ("sdpalofi", "lpexactnorm", "xrmag4", "nomask", "tpa2a", "tpagmm", "tpboth", "tpattn", "tpmmrs"))  # default
            summary[f"{tag}:{name}"] = res
            logger.info(f"FULL AB {tag} {name}: {json.dumps(res, default=str)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "full_ab.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    logger.info(f"FULL AB SUMMARY {json.dumps(summary, default=str)}")


def _arm_apply(arm, tm, lm, a36k, rk, defaults):
    """a50: one A/B arm's settings from its tokens (pad4, rows, rep, sk<N>, r2, gc4); the rest at the defaults."""
    toks = set(arm.split("+"))
    tm.ROWSPLIT["on"] = "rows" in toks
    tm.COLSPLIT.clear()
    tm.COLSPLIT.update(defaults["colsplit"])
    if "rep" in toks:
        tm.COLSPLIT.update(on=False, min_rows=0)
    tm.PRESK_CORES = next((int(t[2:]) for t in toks if t.startswith("sk") and t[2:].isdigit()), defaults["sk"])
    a36k.A36["router4"] = defaults["router4"] and "r2" not in toks
    rk.SFPI["gc4"] = "gc4" in toks
    for k in ("postrot", "qkrm"):  # a42 kernels ported by a50 (bit-identical, opt-in)
        a36k.A36[k] = k in toks
    lm.CCL_OPS["ag"] = "ag" in toks  # ttnn.all_gather instead of the async op (default off)
    lm.CCL_HYPER["on"] = "nohyper" not in toks
    lm.ROWS_AG["on"] = "rsag" in toks  # row-split gathers by ttnn.all_gather instead of the async op
    return next((t for t in ("pad4", "padB", "padC") if t in toks), "pad1")


@MESH
@pytest.mark.timeout(int(os.environ.get("MAGI2_RS_TIMEOUT", "3600")))
def test_rowsplit_ab(mesh_device):
    """a50: same-job A/B of arms (MAGI2_RS_AB = arm,arm,...; an arm = tokens joined by '+': pad4 = sequences padded to
    whole tiles per TP device, rows = row-split residual, rep = replicated residual (no column split), sk<N> = presk
    Sinkhorn cores, r2 = router2 (+ gres) instead of router4, gc4 = router 4-step SFPI pass) at full size, one CFG
    step, untraced, alternated MAGI2_AB_REPS times after a warm-up of each; outputs (logical tokens) vs the first arm
    and vs MAGI2_RS_REF (PCC, max diff). Writes rowsplit_ab.json."""
    from models.tt_dit.models.transformers.magi2 import a36_kernels as a36k
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.models.transformers.magi2 import router_kernel as rk
    from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm

    arms = [a for a in os.environ.get("MAGI2_RS_AB", "").replace("/", ",").split(",") if a]  # (/: sbatch --export)
    if not arms:
        pytest.skip("set MAGI2_RS_AB")
    ref_arm = os.environ.get("MAGI2_RS_REF", "")
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model = pipe.transformer
    model.speculate, model.trace = False, False
    if os.environ.get("MAGI2_RS_LP") == "1":  # every arm in the low-precision configuration
        model.set_low_precision(**model.low_precision_env())
        model.prepare_expert_weights()
    defaults = {"colsplit": dict(tm.COLSPLIT), "sk": tm.PRESK_CORES, "router4": a36k.A36["router4"]}
    inputs = {}
    sp = model.layout.sp
    # padB / padC: only the pair's total rows per device in whole tiles per TP device (seq rows per device forced)
    force = {"padB": [7232 * sp, 7360 * sp], "padC": [7264 * sp, 7328 * sp]}
    for pad in sorted({_arm_apply(a, tm, lm, a36k, rk, defaults) for a in arms}):
        lm.ROW_PAD["tp"] = model.layout.tp if pad == "pad4" else 1
        lm.ROW_PAD["force"] = list(force.get(pad, []))
        inputs[pad] = _full_inputs(pipe, model, seconds)
        logger.info(f"rowsplit ab: {pad}: rows per device {inputs[pad][0].local}")
    lm.ROW_PAD["tp"], lm.ROW_PAD["force"] = 1, None

    def step(pad):
        pair, pair_rows, tv, ta = inputs[pad]
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, out

    reps = int(os.environ.get("MAGI2_AB_REPS", "3"))
    res = {a: {"s": []} for a in arms}
    outs = {}
    for a in arms:  # warm-up (compile, plans) and outputs
        try:
            pad = _arm_apply(a, tm, lm, a36k, rk, defaults)
            res[a]["first_s"] = round(step(pad)[0], 3)
            outs[a] = [tuple(t.clone() for t in o) for o in step(pad)[1]]
            res[a]["rowsplit_on_after"] = tm.ROWSPLIT["on"]
        except Exception as e:  # noqa: BLE001 - recorded
            res[a]["error"] = f"{type(e).__name__}: {e}"
            logger.warning(f"rowsplit ab arm {a} failed: {res[a]['error']}")
    ok = [a for a in arms if a in outs]
    for _ in range(reps):
        for a in ok:
            pad = _arm_apply(a, tm, lm, a36k, rk, defaults)
            res[a]["s"].append(round(step(pad)[0], 4))
    for a in ok:
        res[a]["median_s"] = sorted(res[a]["s"])[len(res[a]["s"]) // 2] if res[a]["s"] else None
        for tag, b in (("vs_first", ok[0]), ("vs_ref", ref_arm)):
            if b in outs and b != a:
                res[a][f"pcc_{tag}"] = [round(_pcc(x, y), 7) for o1, o2 in zip(outs[a], outs[b]) for x, y in zip(o1, o2)]
                res[a][f"maxdiff_{tag}"] = [float((x - y).abs().max()) for o1, o2 in zip(outs[a], outs[b])
                                            for x, y in zip(o1, o2)]  # fmt: skip
        logger.info(f"ROWSPLIT AB {a}: {json.dumps(res[a], default=str)}")
    _arm_apply(arms[0], tm, lm, a36k, rk, defaults)
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "rowsplit_ab.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    logger.info(f"ROWSPLIT AB SUMMARY {json.dumps(res, default=str)}")


@MESH
@pytest.mark.timeout(1500)
def test_sdpa_op_sweep_full(mesh_device):
    """Ring SDPA op alone at the full-size shape (one CFG sequence: 57,612 tokens, 24 heads x 128, SP 8 x TP 4, random
    bf16 q / k / v, the checkpoint's sinks, HiFi2), no model weights: ms per call for the auto config and each config
    in a46_sdpa_sweep.txt / MAGI2_SDPA_SWEEP ("q<rows>k<rows>[w<width>]"), outputs vs auto (PCC on sampled rows).
    MAGI2_SDPA_B2=1: also the auto config on both sequences batched (B=2, same length) for the shared-pass question."""
    import re

    from models.tt_dit.models.transformers.magi2 import ops_magi2 as ops
    from models.tt_dit.models.transformers.magi2.layers_magi2 import sdpa_auto_chunks, sdpa_setup
    from models.tt_dit.parallel.manager import CCLManager
    from models.tt_dit.tests.models.magi2.test_ops_magi2 import CHECKPOINT_SINKS, NUM_LINKS, SP_AXIS, TP_AXIS
    from models.tt_dit.utils import tensor

    spec = os.environ.get("MAGI2_SDPA_SWEEP", "")
    f = os.path.join(os.path.dirname(__file__), "a46_sdpa_sweep.txt")
    if not spec and os.path.exists(f):
        with open(f) as fh:
            spec = fh.read().strip()
    names = [n for n in spec.replace("+", ",").split(",") if n]
    tokens, heads, d = int(os.environ.get("MAGI2_SDPA_TOKENS", "57612")), 24, 128
    sp, tp = tuple(mesh_device.shape)[SP_AXIS], tuple(mesh_device.shape)[TP_AXIS]
    padded = -(-tokens // (32 * sp)) * 32 * sp
    scale = d**-0.5
    gen = torch.Generator().manual_seed(7)
    axes = [None, TP_AXIS, SP_AXIS, None]
    mk = lambda b: [tensor.from_torch(torch.randn(b, heads, padded, d, generator=gen).bfloat16(), device=mesh_device,  # noqa: E731
                                      mesh_axes=axes) for _ in range(3)]  # fmt: skip
    q, k, v = mk(1)
    sink = ops.sink_tensor(CHECKPOINT_SINKS, scale, mesh_device, TP_AXIS)
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    g = mesh_device.compute_with_storage_grid_size()
    reps = int(os.environ.get("MAGI2_SDPA_REPS", "5"))
    compute = ttnn.init_device_compute_kernel_config(mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                     math_approx_mode=False, fp32_dest_acc_en=False)  # fmt: skip
    rows = torch.randperm(tokens, generator=gen)[:1024].sort().values

    def timed(pc, off, qq=q, kk=k, vv=v):
        call = lambda: ops.ring_attention_with_sink(qq, kk, vv, sink, ccl_manager=ccl, sp_axis=SP_AXIS,  # noqa: E731
                                                    logical_n=tokens, scale=scale, program_config=pc,
                                                    compute_kernel_config=compute, ccl_core_grid_offset=off)  # fmt: skip
        y = call()
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(reps):
            ttnn.deallocate(y)
            y = call()
        ttnn.synchronize_device(mesh_device)
        ms = (time.time() - t0) / reps * 1000
        return ms, y

    qa, wa = sdpa_auto_chunks(padded // sp, heads // tp, g.x, g.y - 1, 512)
    pc, _, off = sdpa_setup(mesh_device, q_chunk=qa, k_chunk=512, reserve="row", worker=(wa, g.y - 1) if wa else None)
    ms, y = timed(pc, off)
    ref = tensor.to_torch(y, mesh_axes=axes).float()[:, :, rows]
    res = {"grid": [g.x, g.y], "tokens": tokens, f"auto_q{qa}k512w{wa or 0}": round(ms, 3)}
    logger.info(f"SDPA OP auto q{qa} k512 w{wa}: {ms:.3f} ms")
    for name in names:
        m = re.fullmatch(r"q(\d+)k(\d+)(?:w(\d+))?", name)
        if not m:
            continue
        try:
            pc, _, off = sdpa_setup(mesh_device, q_chunk=int(m[1]), k_chunk=int(m[2]), reserve="row",
                                    worker=(int(m[3]), g.y - 1) if m[3] else None)  # fmt: skip
            ms, y = timed(pc, off)
            out = tensor.to_torch(y, mesh_axes=axes).float()[:, :, rows]
            res[name] = [round(ms, 3), round(_pcc(out, ref), 6)]
        except Exception as e:  # noqa: BLE001 - recorded
            res[name] = f"err {type(e).__name__}: {str(e)[:160]}"
        logger.info(f"SDPA OP {name}: {res[name]}")
    if os.environ.get("MAGI2_SDPA_B2", "1") == "1":
        try:
            q2, k2, v2 = mk(2)
            pc, _, off = sdpa_setup(mesh_device, q_chunk=qa, k_chunk=512, reserve="row",
                                    worker=(wa, g.y - 1) if wa else None)  # fmt: skip
            res["auto_batch2"] = round(timed(pc, off, q2, k2, v2)[0], 3)
        except Exception as e:  # noqa: BLE001
            res["auto_batch2"] = f"err {type(e).__name__}: {str(e)[:160]}"
    logger.info(f"SDPA OP SUMMARY {json.dumps(res, default=str)}")


@MESH
@pytest.mark.timeout(1200)
def test_sdpa_sweep_full(mesh_device):
    """Ring SDPA config sweep at full size, whole CFG step (both sequences, untraced): the auto config, then each
    config in MAGI2_SDPA_SWEEP or a46_sdpa_sweep.txt ("q<rows>k<rows>[w<width>]", "+"-separated) fixed for every
    layer: 1 warm-up + MAGI2_AB_REPS timed steps each, outputs vs auto (PCC), auto again at the end."""
    import re

    from models.tt_dit.models.transformers.magi2.layers_magi2 import sdpa_setup

    spec = os.environ.get("MAGI2_SDPA_SWEEP", "")
    f = os.path.join(os.path.dirname(__file__), "a46_sdpa_sweep.txt")
    if not spec and os.path.exists(f):
        with open(f) as fh:
            spec = fh.read().strip()
    names = [n for n in spec.replace("+", ",").split(",") if n]
    if not names or os.environ.get("MAGI2_SDPA_MODEL_SWEEP", "0") != "1":
        pytest.skip("set MAGI2_SDPA_MODEL_SWEEP=1 and MAGI2_SDPA_SWEEP")
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model = pipe.transformer
    model.speculate, model.trace = False, False
    pair, pair_rows, tv, ta = _full_inputs(pipe, model, seconds)
    attns = [layer.attention for layer in model.block.layers]
    dev = model.layout.mesh_device
    g = dev.compute_with_storage_grid_size()
    reps = int(os.environ.get("MAGI2_AB_REPS", "2"))

    def step():
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, out

    def auto():
        for a in attns:
            a.sdpa_auto, a._sdpa_configs = True, {}

    def run():
        step()
        times = [round(step()[0], 4) for _ in range(reps)]
        out = [tuple(t.clone() for t in o) for o in step()[1]]
        return times, out

    auto()
    res = {}
    t_auto, ref = run()
    res["auto"] = {"s": t_auto, "grid": [g.x, g.y],
                   "configs": {r: [pc.q_chunk_size, pc.k_chunk_size, str(pc.compute_with_storage_grid_size)]
                               for r, (pc, _) in attns[0]._sdpa_configs.items()}}  # fmt: skip
    logger.info(f"SDPA SWEEP auto {res['auto']}")
    for name in names:
        m = re.fullmatch(r"q(\d+)k(\d+)(?:w(\d+))?", name)
        if not m:
            res[name] = "bad name"
            continue
        q, k, w = int(m[1]), int(m[2]), m[3]
        try:
            pc, _, off = sdpa_setup(dev, q_chunk=q, k_chunk=k, reserve="row", worker=(int(w), g.y - 1) if w else None)
            for a in attns:
                a.sdpa_auto, a.program_config, a.ccl_offset = False, pc, off
            t, out = run()
            res[name] = {"s": t, "pcc_vs_auto": [round(_pcc(x, y), 6) for o1, o2 in zip(out, ref)
                                                 for x, y in zip(o1, o2)]}  # fmt: skip
        except Exception as e:  # noqa: BLE001 - recorded
            res[name] = f"err {type(e).__name__}: {str(e)[:160]}"
        logger.info(f"SDPA SWEEP {name} {res[name]}")
    auto()
    res["auto_end"] = run()[0]
    logger.info(f"SDPA SWEEP SUMMARY {json.dumps(res, default=str)}")
