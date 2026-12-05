# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a71 (stage 4): the ring SDPA's fixed-offset softmax (SDPAProgramConfig.fixed_max, MAGI2_SDPA_FIXMAX) against the
online softmax, at the preview's full-size shape (one CFG sequence: 57,612 tokens, 24 heads x 128, SP 8 x TP 4, the
model's auto config, HiFi2, the checkpoint's sinks).

test_ring_sdpa_fixmax: the op alone on two inputs (random bf16 q / k / v as a59; RMS-normed q / k with gain 1.7 as the
model's norms give), off / on alternated (A71_ROUNDS rounds, A71_REPS calls each), PCC and RMSE/std of on vs off and
of both vs fp32 torch on sampled rows. c is the inputs' own Cauchy-Schwarz bound, plus a looser c (A71_LOOSE).
test_step_ab_fixmax: the full-size preview CFG step off / on / off / on (untraced and traced), outputs on vs off."""

import json
import math
import os
import time

import pytest
import torch
import ttnn
from loguru import logger

from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH


def _metrics(out: torch.Tensor, expected: torch.Tensor) -> list[float]:
    a, b = expected.flatten().double(), out.flatten().double()
    cov = torch.cov(torch.stack([a, b]))
    pcc = (cov[0, 1] / (cov[0, 0].sqrt() * cov[1, 1].sqrt())).item()
    return [round(pcc, 7), round((torch.nn.functional.mse_loss(a, b).sqrt() / cov[0, 0].sqrt()).item(), 6)]


@MESH
@pytest.mark.timeout(900)
def test_ring_sdpa_fixmax(mesh_device):
    from models.tt_dit.models.transformers.magi2 import ops_magi2 as ops
    from models.tt_dit.models.transformers.magi2.layers_magi2 import sdpa_auto_chunks, sdpa_setup
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import sdpa_fixed_offset, sdpa_with_fixed_max
    from models.tt_dit.parallel.manager import CCLManager
    from models.tt_dit.tests.models.magi2.test_ops_magi2 import CHECKPOINT_SINKS, NUM_LINKS, SP_AXIS, TP_AXIS
    from models.tt_dit.utils import tensor

    tokens, heads, d = int(os.environ.get("A71_TOKENS", "57612")), 24, 128
    sp, tp = tuple(mesh_device.shape)[SP_AXIS], tuple(mesh_device.shape)[TP_AXIS]
    padded = -(-tokens // (32 * sp)) * 32 * sp
    scale = d**-0.5
    reps, rounds = int(os.environ.get("A71_REPS", "10")), int(os.environ.get("A71_ROUNDS", "3"))
    loose = [float(x) for x in os.environ.get("A71_LOOSE", "40,60").split(",") if x]
    datasets = [x for x in os.environ.get("A71_DATA", "randn,normed").split(",") if x]
    axes = [None, TP_AXIS, SP_AXIS, None]
    g = mesh_device.compute_with_storage_grid_size()
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    extra = g.x - 2 * NUM_LINKS
    qa, wa = sdpa_auto_chunks(padded // sp, heads // tp, g.x, g.y - 1, 512, extra=extra)
    pc, compute, off = sdpa_setup(mesh_device, q_chunk=qa, k_chunk=512, reserve="row",
                                  worker=(wa, g.y - 1) if wa else None, extra=True, ccl_cores=2 * NUM_LINKS)  # fmt: skip
    sink = ops.sink_tensor(CHECKPOINT_SINKS, scale, mesh_device, TP_AXIS)
    logger.info(f"a71: tokens {tokens}, q{qa} k512 w{wa} extra{extra}, reps {reps} x rounds {rounds}")

    def sink_fixed(c):
        return ttnn.from_torch(
            (-torch.exp(CHECKPOINT_SINKS.float().view(-1) - c)).view(1, -1, 1, 1), dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape),
                                               dims=[None, 1] if TP_AXIS == 1 else [1, None]),
        )  # fmt: skip

    res = {"config": f"q{qa} k512 w{wa} extra{extra}", "tokens": tokens}
    for data in datasets:
        gen = torch.Generator().manual_seed(7)
        host = [torch.randn(1, heads, padded, d, generator=gen) for _ in range(3)]
        if data == "normed":  # x / rms(x) * 1.7: |q| = |k| = 1.7 sqrt(d), as after the model's q / k norms
            for t in host[:2]:
                t.mul_(1.7 / t.pow(2).mean(-1, keepdim=True).sqrt())
        host = [t.bfloat16() for t in host]
        for t in host:
            t[:, :, tokens:] = 0
        q, k, v = (tensor.from_torch(t, device=mesh_device, mesh_axes=axes) for t in host)
        qn = host[0][0, :, :tokens].float().norm(dim=-1).max().item()
        kn = host[1][0, :, :tokens].float().norm(dim=-1).max().item()
        c_tight = sdpa_fixed_offset(qn * kn * scale)
        rows = torch.randperm(tokens, generator=gen)[:1024].sort().values
        outs = []
        for h in range(heads):  # fp32 reference on sampled rows
            qh, kh, vh = (t[0, h, :tokens].float() for t in host)
            s = (qh[rows] @ kh.T) * scale
            s = torch.cat([s, CHECKPOINT_SINKS[h].expand(len(rows), 1)], dim=-1)
            outs.append(torch.softmax(s, dim=-1)[:, :tokens] @ vh)
        expected = torch.stack(outs).unsqueeze(0)
        del s, outs
        # fix: P@V after the Q@K^T phase (TT_SDPA_FIXMAX_IL=0); il: interleaved. The env var is not in the program
        # hash, so the interleaved variants use c + 1/8 (another program); loose c values interleaved.
        variants = [("off", pc, sink, None), (f"fix{c_tight:g}", sdpa_with_fixed_max(pc, c_tight), sink_fixed(c_tight), "0")]
        variants += [(f"il{c:g}", sdpa_with_fixed_max(pc, c), sink_fixed(c), "1")
                     for c in [c_tight + 0.125] + [x for x in loose if x > c_tight + 0.125]]  # fmt: skip
        # Larger K blocks with the fixed offset (A71_KCHUNKS, rows): fewer K steps and bf16 O accumulations.
        for kc in [int(x) for x in os.environ.get("A71_KCHUNKS", "").split(",") if x]:
            pck = sdpa_setup(mesh_device, q_chunk=qa, k_chunk=kc, reserve="row", worker=(wa, g.y - 1) if wa else None,
                             extra=True, ccl_cores=2 * NUM_LINKS)[0]  # fmt: skip
            variants.append((f"fix_k{kc}", sdpa_with_fixed_max(pck, c_tight), sink_fixed(c_tight), "0"))
        kv8 = None
        if os.environ.get("A71_KV8") == "1":  # bf8 K / V (LP SDPA_KV8), online and fixed offset
            kv8 = (ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(v, ttnn.bfloat8_b))
            variants += [("off_kv8", pc, sink, None),
                         ("fix_kv8", sdpa_with_fixed_max(pc, c_tight), sink_fixed(c_tight), "0")]  # fmt: skip
        entry = {"c_tight": c_tight, "max_score_bound": round(qn * kn * scale, 3)}
        first = {}
        for rnd in range(rounds):
            for name, cfg, snk, il in variants if rnd % 2 == 0 else [variants[0]] + variants[1:][::-1]:
                if il is not None:
                    os.environ["TT_SDPA_FIXMAX_IL"] = il

                kk, vv = kv8 if name.endswith("_kv8") else (k, v)

                def call():
                    return ops.ring_attention_with_sink(q, kk, vv, snk, ccl_manager=ccl, sp_axis=SP_AXIS,
                                                        logical_n=tokens, scale=scale, program_config=cfg,
                                                        compute_kernel_config=compute, ccl_core_grid_offset=off)  # fmt: skip

                try:
                    y = call()
                    ttnn.synchronize_device(mesh_device)
                    times = []
                    for _ in range(reps):
                        ttnn.deallocate(y)
                        t0 = time.perf_counter()
                        y = call()
                        ttnn.synchronize_device(mesh_device)
                        times.append((time.perf_counter() - t0) * 1000)
                    e = entry.setdefault(name, {"ms_min": [], "ms_mean": []})
                    e["ms_min"].append(round(min(times), 3))
                    e["ms_mean"].append(round(sum(times) / len(times), 3))
                    if name not in first:
                        out = tensor.to_torch(y, mesh_axes=axes).float()[:, :heads, rows]
                        first[name] = out
                        e["vs_torch"] = _metrics(out, expected)
                        if name != "off":
                            e["vs_off"] = _metrics(out, first["off"])
                            e["finite"] = bool(torch.isfinite(out).all())
                    ttnn.deallocate(y)
                except Exception as ex:  # noqa: BLE001 - recorded
                    entry[name] = f"err {type(ex).__name__}: {str(ex)[:400]}"
                logger.info(f"A71 {data} round {rnd} {name}: {entry.get(name)}")
        res[data] = entry
        for t in (q, k, v):
            ttnn.deallocate(t)
    logger.info(f"A71 OP SUMMARY {json.dumps(res)}")
    out_dir = os.environ.get("MAGI2_OUTPUT")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "a71_op.json"), "w") as f:
            json.dump(res, f, indent=1)
    bad = [(dname, n) for dname in datasets for n, r in res[dname].items() if isinstance(r, str)]
    assert not bad, f"variants failed: {bad}"


@MESH
@pytest.mark.timeout(900)
def test_step_ab_fixmax(mesh_device):
    """Same-job A/B of MAGI2_SDPA_FIXMAX on the full-size preview CFG step (the fullstep inputs: real weights, random
    text features), off / on / off / on, untraced and traced. Outputs on vs off: PCC and max diff. a71_step_ab.json."""
    from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair
    from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
    from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import (
        FULL_SECONDS,
        HEIGHT,
        SEED,
        TEXT_TOKENS,
        WIDTH,
        _ckpt,
        _pcc,
    )

    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    traced_too = os.environ.get("MAGI2_FULL_TRACE", "1") == "1"
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    tm.SDPA_FIXMAX["on"] = True
    model.prepare_sdpa_fixed()
    offsets = [layer.attention.fix_c for layer in model.block.layers]
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)

    def step():
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, out

    res = {"tokens": [s.n for s in seqs], "offsets": offsets, "limit": tm.SDPA_FIXMAX["limit"],
           "off": {"untraced": [], "traced": []}, "on": {"untraced": [], "traced": []}}  # fmt: skip
    outs = {}
    for on in (False, True, False, True):
        tm.SDPA_FIXMAX["on"] = on
        model.trace = False
        model.release_trace()
        step()  # compile, plans
        key = "on" if on else "off"
        res[key]["untraced"] += [step()[0] for _ in range(2)]
        o = [tuple(t.clone() for t in o) for o in step()[1]]
        outs.setdefault(on, o)
        outs[(on, "last")] = o  # the second round's: run-to-run determinism
        if traced_too:
            try:
                model.trace = True
                step()  # capture
                res[key]["traced"] += [step()[0] for _ in range(2)]
            except Exception as e:  # noqa: BLE001 - recorded
                res[key]["trace_error"] = f"{type(e).__name__}: {e}"
            model.trace = False
            model.release_trace()
        logger.info(f"A71 STEP AB partial {json.dumps(res, default=str)}")
    # Noise level: the same step with the ring SDPA's matmuls at HiFi4 (online softmax), the accepted-lossless
    # fidelity step above HiFi2 (stage 4 precision rule). on and off are each compared with it.
    attns = [m for m in model._all_modules() if isinstance(m, tm.PreviewAttention)]
    saved = [m.sdpa_compute for m in attns]
    hifi4 = ttnn.init_device_compute_kernel_config(mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                   math_approx_mode=False, fp32_dest_acc_en=False)  # fmt: skip
    for m in attns:
        m.sdpa_compute = hifi4
    for on in (False, True):
        tm.SDPA_FIXMAX["on"] = on
        step()
        outs[("hifi4", on)] = [tuple(t.clone() for t in o) for o in step()[1]]
    for m, c in zip(attns, saved):
        m.sdpa_compute = c
    tm.SDPA_FIXMAX["on"] = False

    def pccs(x, y):
        return [round(_pcc(a, b), 7) for o1, o2 in zip(outs[x], outs[y]) for a, b in zip(o1, o2)]

    res["pcc_off_vs_hifi4"] = pccs(False, ("hifi4", False))
    res["pcc_on_vs_hifi4"] = pccs(True, ("hifi4", False))
    res["pcc_hifi4_on_vs_off"] = pccs(("hifi4", True), ("hifi4", False))
    res["bitwise_rerun"] = {k: all(torch.equal(a, b) for o1, o2 in zip(outs[k], outs[(k, "last")])
                                   for a, b in zip(o1, o2)) for k in (False, True)}  # fmt: skip
    res["pcc_on_vs_off"] = [round(_pcc(a, b), 7) for o1, o2 in zip(outs[True], outs[False]) for a, b in zip(o1, o2)]
    res["max_diff_on_vs_off"] = [float((a - b).abs().max()) for o1, o2 in zip(outs[True], outs[False])
                                 for a, b in zip(o1, o2)]  # fmt: skip
    res["finite_on"] = [bool(torch.isfinite(a).all()) for o in outs[True] for a in o]
    for key in ("off", "on"):
        for kind in ("untraced", "traced"):
            if res[key][kind]:
                res[key][f"{kind}_min_s"] = min(res[key][kind])
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a71_step_ab.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    logger.info(f"A71 STEP AB {json.dumps(res, default=str)}")
    assert all(res["finite_on"])


@MESH
@pytest.mark.timeout(3600)
def test_pipeline_fixmax_other(mesh_device):
    """The pipeline test (same prompt, seed, steps) with MAGI2_SDPA_FIXMAX the other way round from the job's
    environment, output in <MAGI2_OUTPUT>_fixmax_<on|off>: a same-job A/B with the `pipe` step."""
    from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm
    from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import CLIP_TEXT, PROMPT, _pipeline

    on = os.environ.get("MAGI2_SDPA_FIXMAX", "0") != "1"
    saved = tm.SDPA_FIXMAX["on"]
    tm.SDPA_FIXMAX["on"] = on
    try:
        _pipeline(mesh_device, PROMPT, CLIP_TEXT,
                  f"{os.environ.get('MAGI2_OUTPUT', 'magi2_output')}_fixmax_{'on' if on else 'off'}")  # fmt: skip
    finally:
        tm.SDPA_FIXMAX["on"] = saved


@MESH
@pytest.mark.timeout(2400)
def test_lp_repeat(mesh_device):
    """s24: run-to-run check of the 10 s LP CFG step (the 10 s LP pipeline fails at random). The same inputs
    (real weights, random text, t = A71_T, default 999) A71_REPEAT times (default 5) per LP configuration in
    A71_LP_SPECS ("name:KEY=v+KEY=v;..."; first lossless when A71_LOSSLESS=1), untraced. Per run vs run 0 of the same
    configuration: elements that differ, max abs diff, rows that differ (16 bins over each output's rows), NaN / inf
    counts, max |value|. Writes a71_lp_repeat.json."""
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair
    from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
    from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import (
        FULL_SECONDS,
        HEIGHT,
        SEED,
        TEXT_TOKENS,
        WIDTH,
        _ckpt,
    )

    reps = int(os.environ.get("A71_REPEAT", "5"))
    t_step = float(os.environ.get("A71_T", "999"))
    specs = [tuple(s.split(":", 1)) for s in os.environ.get("A71_LP_SPECS", "default:").split(";") if ":" in s]
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    (t_len, h, w), n_audio = pipe.latent_shape(float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS)), WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)

    def step():
        out = model.forward_cfg(pair, pair_rows, tv, ta, t_step)
        ttnn.synchronize_device(mesh_device)
        return [t.clone().float() for o in out for t in o]

    def stats(outs, ref):
        res = []
        for a, b in zip(outs, ref):
            sa = a.squeeze()  # rows first (leading size-1 dims dropped)
            a2, b2 = sa.reshape(sa.shape[0], -1), b.squeeze().reshape(sa.shape[0], -1)
            diff = (a2 - b2).abs()
            bad_rows = (diff > 0).any(dim=1) | ~torch.isfinite(a2).all(dim=1)
            n = a2.shape[0]
            bins = torch.bincount((torch.nonzero(bad_rows).flatten() * 16 // max(n, 1)), minlength=16).tolist()
            res.append({"shape": list(a.shape), "n_diff": int((diff > 0).sum()), "max_diff": float(torch.nan_to_num(diff, nan=1e30).max()),
                        "rows_diff_bins16": bins, "nan": int(torch.isnan(a2).sum()), "inf": int(torch.isinf(a2).sum()),
                        "max_abs": float(torch.nan_to_num(a2.abs(), nan=1e30).max())})  # fmt: skip
        return res

    res = {"t": t_step, "tokens": [s.n for s in seqs]}
    if os.environ.get("A71_LOSSLESS", "0") == "1":
        specs = [("lossless", None)] + specs
    for name, spec in specs:
        if spec is not None:
            model.set_low_precision(**model.low_precision_env(spec))
            model.prepare_expert_weights()
        step()  # warm-up
        ref = step()
        runs = [stats(ref, ref)]
        for i in range(reps - 1):
            runs.append(stats(step(), ref))
            logger.info(f"A71 REPEAT {name} run {i + 1}: {json.dumps(runs[-1])}")
        res[name] = runs
    logger.info(f"A71 REPEAT SUMMARY {json.dumps(res)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a71_lp_repeat.json"), "w") as f:
        json.dump(res, f, indent=1)
