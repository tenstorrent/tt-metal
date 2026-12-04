# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a59 (stage 4): the preview's ring SDPA op alone at the full-size shape (one CFG sequence: 57,612 tokens, 24 heads x
128, SP 8 x TP 4, random bf16 q / k / v, the checkpoint's sinks, HiFi2, the model's auto config), timed per variant.

A59_VARIANTS: comma-separated variants, each "name" or "name:VAR=VAL;VAR=VAL" (environment variables the op reads when
it builds its program, e.g. TT_SDPA_RING_ABLATE=1). The program cache is cleared between variants. Each variant's
output is compared with the first variant's (PCC, RMSE/std on sampled rows) and, for A59_REF=1, with fp32 torch."""

import json
import math
import os
import time

import pytest
import torch
import ttnn
from loguru import logger

from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH


def _metrics(out: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a, b = expected.flatten().double(), out.flatten().double()
    cov = torch.cov(torch.stack([a, b]))
    pcc = (cov[0, 1] / (cov[0, 0].sqrt() * cov[1, 1].sqrt())).item()
    return pcc, (torch.nn.functional.mse_loss(a, b).sqrt() / cov[0, 0].sqrt()).item()


def _variants() -> list[tuple[str, dict]]:
    spec = os.environ.get("A59_VARIANTS", "base")
    if os.environ.get("TT_METAL_PROFILER_MID_RUN_DUMP") == "1":  # the job's prof step
        spec = os.environ.get("A59_PROF_VARIANTS", spec)
    out = []
    for item in [s for s in spec.replace("+", ",").split(",") if s]:  # "+": sbatch --export splits on ","
        name, _, assigns = item.partition(":")
        env = dict(a.split("=", 1) for a in assigns.split(";") if a)
        out.append((name, env))
    return out


@MESH
def test_ring_sdpa_variants(mesh_device):
    from models.tt_dit.models.transformers.magi2 import ops_magi2 as ops
    from models.tt_dit.models.transformers.magi2.layers_magi2 import sdpa_auto_chunks, sdpa_setup
    from models.tt_dit.parallel.manager import CCLManager
    from models.tt_dit.tests.models.magi2.test_ops_magi2 import CHECKPOINT_SINKS, NUM_LINKS, SP_AXIS, TP_AXIS
    from models.tt_dit.utils import tensor

    tokens, heads, d = int(os.environ.get("A59_TOKENS", "57612")), 24, 128
    sp, tp = tuple(mesh_device.shape)[SP_AXIS], tuple(mesh_device.shape)[TP_AXIS]
    padded = -(-tokens // (32 * sp)) * 32 * sp
    scale = d**-0.5
    gen = torch.Generator().manual_seed(7)
    axes = [None, TP_AXIS, SP_AXIS, None]
    host = [torch.randn(1, heads, padded, d, generator=gen).bfloat16() for _ in range(3)]
    for t in host:
        t[:, :, tokens:] = 0
    q, k, v = (tensor.from_torch(t, device=mesh_device, mesh_axes=axes) for t in host)
    sink = ops.sink_tensor(CHECKPOINT_SINKS, scale, mesh_device, TP_AXIS)
    ccls = {}
    g = mesh_device.compute_with_storage_grid_size()
    reps = int(os.environ.get("A59_REPS", "10"))
    rows = torch.randperm(tokens, generator=gen)[:1024].sort().values

    def make_config():
        """The model's auto config; per variant A59_EXTRA=1 (extra CCL-row cores), A59_Q / A59_K overrides,
        A59_LINKS (ring links)."""
        nonlocal ccl
        links = int(os.environ.get("A59_LINKS", NUM_LINKS))
        if links not in ccls:
            ccls[links] = CCLManager(mesh_device=mesh_device, num_links=links, topology=ttnn.Topology.Ring)
        ccl = ccls[links]
        k_chunk = int(os.environ.get("A59_K", "512"))
        extra = (g.x - 2 * links) if os.environ.get("A59_EXTRA", "0") == "1" else 0
        qa, wa = sdpa_auto_chunks(padded // sp, heads // tp, g.x, g.y - 1, k_chunk, extra=extra)
        k1 = int(os.environ.get("A59_K1", "0"))  # the model's one-Q-chunk-per-core choice (MAGI2_SDPA_EXTRA_K1)
        if extra and k1 and "A59_Q" not in os.environ and "A59_K" not in os.environ:
            from models.tt_dit.models.transformers.magi2.layers_magi2 import sdpa_single_chunk

            cores, t = g.x * (g.y - 1) + extra, padded // sp // 32
            busiest = -(-(heads // tp) * -(-t // (qa // 32)) // cores) * (qa // 32)
            qt = sdpa_single_chunk(padded // sp, heads // tp, cores, busiest)
            if qt:
                qa, k_chunk = qt * 32, k1
        qa = int(os.environ.get("A59_Q", qa))
        pc, compute, off = sdpa_setup(mesh_device, q_chunk=qa, k_chunk=k_chunk, reserve="row",
                                      worker=(wa, g.y - 1) if wa else None, extra=bool(extra),
                                      ccl_cores=2 * links)  # fmt: skip
        if os.environ.get("A59_PACK"):
            pc.min_blocked_pack_tiles = int(os.environ["A59_PACK"])
        if os.environ.get("A59_FIXMAX"):  # a71: fixed-offset softmax with this c (sink as -exp(sink - c))
            from models.tt_dit.models.transformers.magi2.transformer_magi2 import sdpa_with_fixed_max

            pc = sdpa_with_fixed_max(pc, float(os.environ["A59_FIXMAX"]))
        return pc, compute, off, f"q{qa} k{k_chunk} w{wa} extra{extra} pack{pc.min_blocked_pack_tiles} links{links}"

    ccl = None
    pc, compute, off, desc = make_config()
    logger.info(f"a59 ring SDPA: tokens {tokens}, grid {g.x}x{g.y}, {desc}, reps {reps}")

    sinks = {}

    def sink_for(pc):
        c = getattr(pc, "fixed_max", None)
        if c is None:
            return sink
        if c not in sinks:
            sinks[c] = ttnn.from_torch(
                (-torch.exp(CHECKPOINT_SINKS.float().view(-1) - c)).view(1, -1, 1, 1), dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape),
                                                   dims=[None, 1] if TP_AXIS == 1 else [1, None]),
            )  # fmt: skip
        return sinks[c]

    def call():
        return ops.ring_attention_with_sink(q, k, v, sink_for(pc), ccl_manager=ccl, sp_axis=SP_AXIS, logical_n=tokens,
                                            scale=scale, program_config=pc, compute_kernel_config=compute,
                                            ccl_core_grid_offset=off)  # fmt: skip

    expected = None
    if os.environ.get("A59_REF", "1") == "1":
        outs = []
        for h in range(heads):  # fp32, one head at a time (1024 x 57,612 scores)
            qh, kh, vh = (t[0, h, :tokens].float() for t in host)
            s = (qh[rows] @ kh.T) * scale
            s = torch.cat([s, CHECKPOINT_SINKS[h].expand(len(rows), 1)], dim=-1)
            outs.append(torch.softmax(s, dim=-1)[:, :tokens] @ vh)
        expected = torch.stack(outs).unsqueeze(0)
        del s, outs

    res, first = {}, None
    for name, env in _variants():
        old = {key: os.environ.get(key) for key in env}
        os.environ.update(env)
        mesh_device.clear_program_cache()
        pc, compute, off, desc = make_config()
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
            out = tensor.to_torch(y, mesh_axes=axes).float()[:, :heads, rows]
            ttnn.deallocate(y)
            entry = {"config": desc, "ms_mean": round(sum(times) / len(times), 3), "ms_min": round(min(times), 3)}
            if first is None:
                first = out
            else:
                entry["vs_first"] = [round(x, 7) for x in _metrics(out, first)]
                entry["bit_identical_first"] = bool(torch.equal(out, first))
            if expected is not None:
                entry["vs_torch"] = [round(x, 7) for x in _metrics(out, expected)]
            res[name] = entry
        except Exception as e:  # noqa: BLE001 - recorded
            res[name] = f"err {type(e).__name__}: {str(e)[:300]}"
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        logger.info(f"A59 VARIANT {name} {env}: {res[name]}")
    mesh_device.clear_program_cache()
    logger.info(f"A59 SUMMARY {json.dumps(res)}")
    out_dir = os.environ.get("MAGI2_OUTPUT")
    if out_dir and os.environ.get("TT_METAL_PROFILER_MID_RUN_DUMP") == "1":  # keep the raw zones (prof step)
        import glob
        import gzip
        import shutil

        try:
            ttnn.ReadDeviceProfiler(mesh_device)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"ReadDeviceProfiler: {e}")
        os.makedirs(out_dir, exist_ok=True)
        root = os.environ.get("TT_METAL_HOME", ".")
        for path in glob.glob(f"{root}/generated/profiler/.logs/profile_log_device*.csv"):
            with open(path, "rb") as src, gzip.open(os.path.join(out_dir, os.path.basename(path) + ".gz"), "wb") as dst:
                shutil.copyfileobj(src, dst)
            logger.info(f"copied {path}")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "a59_ringsdpa.json"), "w") as f:
            json.dump(res, f, indent=1)
    bad = [n for n, r in res.items() if isinstance(r, str)]
    assert not bad, f"variants failed: {bad}"
    assert not any(math.isnan(r["ms_mean"]) for r in res.values())


@MESH
@pytest.mark.timeout(900)
def test_step_ab_sdpa_extra(mesh_device):
    """Same-job A/B of MAGI2_SDPA_EXTRA (the ring SDPA also on the CCL row's free cores) on the full-size preview CFG
    step (the fullstep test's inputs: real weights, random text features), lossless, untraced and traced, off / on /
    off / on. Outputs on vs off: PCC and max diff. Writes a59_step_ab.json."""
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
    attns = [layer.attention for layer in model.block.layers]
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)

    def set_extra(on):
        for a in attns:
            a.sdpa_extra, a._sdpa_configs = on, {}

    def step():
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, out

    res = {"tokens": [s.n for s in seqs], "off": {"untraced": [], "traced": []}, "on": {"untraced": [], "traced": []}}
    outs = {}
    for on in (False, True, False, True):
        set_extra(on)
        model.trace = False
        model.release_trace()
        step()  # compile, plans
        key = "on" if on else "off"
        res[key]["untraced"] += [step()[0] for _ in range(2)]
        outs.setdefault(on, [tuple(t.clone() for t in o) for o in step()[1]])
        if traced_too:
            try:
                model.trace = True
                step()  # capture
                res[key]["traced"] += [step()[0] for _ in range(2)]
            except Exception as e:  # noqa: BLE001 - recorded
                res[key]["trace_error"] = f"{type(e).__name__}: {e}"
            model.trace = False
            model.release_trace()
        if on:
            res["configs"] = {r: [pc.q_chunk_size, pc.k_chunk_size, str(pc.sub_core_grids)]
                              for r, (pc, _) in attns[0]._sdpa_configs.items()}  # fmt: skip
        logger.info(f"A59 STEP AB partial {json.dumps(res, default=str)}")
    set_extra(False)
    res["pcc_on_vs_off"] = [round(_pcc(a, b), 7) for o1, o2 in zip(outs[True], outs[False]) for a, b in zip(o1, o2)]
    res["max_diff_on_vs_off"] = [float((a - b).abs().max()) for o1, o2 in zip(outs[True], outs[False])
                                 for a, b in zip(o1, o2)]  # fmt: skip
    for key in ("off", "on"):
        for kind in ("untraced", "traced"):
            if res[key][kind]:
                res[key][f"{kind}_min_s"] = min(res[key][kind])
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a59_step_ab.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    logger.info(f"A59 STEP AB {json.dumps(res, default=str)}")
