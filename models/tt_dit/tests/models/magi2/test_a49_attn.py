# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a49 (stage 4): the preview's full attention at the production size (10 s clip, 57,612 + 58,023 tokens).

- test_attn_sparsity_full: how sparse the attention is on real inputs (real weights, real text from the text encoder,
  the real denoising trajectory of the pipeline at 10 s). The pipeline samples; at the planned steps every ring
  attention call's q / k are read back and, for a window of Q rows on every SP device, the exact softmax (with the
  sink) over all keys is computed on the host. Per (Q block, K block) tile granularity it records the fraction of
  tiles whose softmax mass is below eps for every row of the Q block (skippable), the mass those skips drop per row,
  and the oracle density (fewest K blocks per Q block keeping all but delta of every row's mass).
- test_sdpa_limits_full: what limits the dense ring SDPA op at the full-size shape (random q / k / v): the ring op vs
  plain local SDPA on all keys (no ring, compute only) at HiFi2 / LoFi / HiFi4, bf8 K / V, approximate exp; and the
  block-sparse sparse_ring_sdpa at several densities (no sink) against the dense ring.
"""

import json
import math
import os
import time

import pytest
import torch
import ttnn
from loguru import logger

from models.tt_dit.pipelines.magi2.pipeline_magi2 import NEGATIVE_PROMPT, Magi2Pipeline
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import (
    FULL_SECONDS,
    HEIGHT,
    MESH,
    PROMPT,
    SEED,
    WIDTH,
    _ckpt,
)

# (Q block rows, K block rows) tile granularities; K blocks are aligned to each device's shard (as the ring streams
# them), Q blocks to the local rows.
PAIRS = ((64, 64), (64, 128), (64, 512), (224, 512), (448, 512))
EPS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
DELTAS = (1e-4, 1e-3, 1e-2, 5e-2)


class _Stop(Exception):
    pass


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))


def block_stats(qw: torch.Tensor, k: torch.Tensor, sink: torch.Tensor, scale: float, n_valid: int, sp: int, w: int,
                pairs=PAIRS, eps=EPS, deltas=DELTAS) -> dict:  # fmt: skip
    """qw [H, sp * w, D]: device d's Q window at rows d*w ... (local rows aligned to every Q block size in `pairs`);
    k [H, sp * R, D] all keys in device order (key g valid iff g < n_valid); sink [H] logits. Softmax in fp32 with the
    sink in the denominator. Returns per pair: skip fraction / max and mean dropped mass per eps, density per delta,
    averaged (max for the max) over heads and Q blocks; and the mean sink share."""
    h_n, q_n = qw.shape[0], qw.shape[1]
    r = k.shape[1] // sp
    valid = torch.arange(sp * r) < n_valid
    acc = {f"{bq}x{bk}": {"skip": [0.0] * len(eps), "maxdrop": [0.0] * len(eps), "meandrop": [0.0] * len(eps),
                          "density": [0.0] * len(deltas)} for bq, bk in pairs}  # fmt: skip
    sink_share = 0.0
    maps = {"max": [], "mean": [], "sink": []}  # per head: [nqb64, nkb64] worst-row / mean-row mass at 64 x 64
    for h in range(h_n):
        s = qw[h].float() @ k[h].float().T
        s.mul_(scale)
        s[:, ~valid] = -float("inf")
        m = torch.maximum(s.amax(-1, keepdim=True), sink[h].float().view(1, 1))
        s.sub_(m).exp_()
        sk = torch.exp(sink[h].float() - m)  # [Q, 1]
        denom = s.sum(-1, keepdim=True) + sk
        s.div_(denom)
        sink_share += float((sk / denom).mean()) / h_n
        maps["sink"].append((sk / denom).view(-1).half())
        # 64-key blocks per device (shard padded to a multiple of 64)
        r64 = 64 * math.ceil(r / 64)
        p = torch.nn.functional.pad(s.view(q_n, sp, r), (0, r64 - r))
        del s
        p64 = p.view(q_n, sp, r64 // 64, 64).sum(-1)  # [Q, sp, nb64]
        v64 = torch.nn.functional.pad(valid.view(sp, r).float(), (0, r64 - r)).view(sp, r64 // 64, 64).sum(-1) > 0
        del p
        for bq, bk in pairs:
            g = bk // 64
            nb = math.ceil(p64.shape[2] / g)
            mrow = torch.nn.functional.pad(p64, (0, nb * g - p64.shape[2])).view(q_n, sp, nb, g).sum(-1)
            vk = (torch.nn.functional.pad(v64.float(), (0, nb * g - v64.shape[1])).view(sp, nb, g).sum(-1) > 0).flatten()
            mrow = mrow.reshape(q_n, sp * nb)[:, vk]  # valid K blocks only
            nqb = q_n // bq
            mr = mrow.view(nqb, bq, -1)
            mq = mr.amax(1)  # [nqb, nkb]: worst row
            if (bq, bk) == (64, 64):  # all K blocks (invalid ones zero), for offline mask studies
                full = torch.zeros(nqb, sp * nb)
                full[:, vk] = mq
                maps["max"].append(full.half())
                full = torch.zeros(nqb, sp * nb)
                full[:, vk] = mr.mean(1)
                maps["mean"].append(full.half())
            a = acc[f"{bq}x{bk}"]
            for i, e in enumerate(eps):
                skip = mq < e
                drop = (mr * skip[:, None, :]).sum(-1)
                a["skip"][i] += float(skip.float().mean()) / h_n
                a["maxdrop"][i] = max(a["maxdrop"][i], float(drop.max()))
                a["meandrop"][i] += float(drop.mean()) / h_n
            order = mr.mean(1).argsort(-1, descending=True)  # [nqb, nkb]
            cum = torch.gather(mr, 2, order[:, None, :].expand_as(mr)).cumsum(-1)
            total = mr.sum(-1, keepdim=True)
            nkb = mr.shape[-1]
            for i, d in enumerate(deltas):
                ok = (total - cum) <= d  # [nqb, bq, nkb]: dropping all after this rank loses <= d
                first = torch.where(ok.any(-1), ok.float().argmax(-1), torch.full_like(ok[..., 0], nkb - 1, dtype=torch.long))
                need = first.amax(1) + 1
                a["density"][i] += float(need.float().mean()) / nkb / h_n
            del mrow, mr, mq, order, cum
    out = {"sink_share": sink_share, "_maps": {k: torch.stack(v) for k, v in maps.items() if v}}
    for key, a in acc.items():
        out[key] = {
            "skip": {str(e): round(v, 5) for e, v in zip(eps, a["skip"])},
            "maxdrop": {str(e): float(f"{v:.3g}") for e, v in zip(eps, a["maxdrop"])},
            "meandrop": {str(e): float(f"{v:.3g}") for e, v in zip(eps, a["meandrop"])},
            "density": {str(d): round(v, 5) for d, v in zip(deltas, a["density"])},
        }
    return out


def _plan() -> dict:
    """MAGI2_SPARSITY_PLAN "step:seqs:layer_stride,..." (seqs: c, u or cu; steps 0-based of the 100-step schedule)."""
    spec = os.environ.get("MAGI2_SPARSITY_PLAN", "20:c:2,50:cu:1,80:c:2")
    plan = {}
    for item in spec.split(","):
        step, seqs, stride = item.split(":")
        plan[int(step)] = (sorted({"c": 0, "u": 1}[c] for c in seqs), int(stride))
    return plan


@MESH
@pytest.mark.timeout(5400)
def test_attn_sparsity_full(mesh_device):
    from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import Magi2PreviewTransformer
    from models.tt_dit.utils import tensor

    torch.set_num_threads(max(torch.get_num_threads(), os.cpu_count() or 1))
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    steps = int(os.environ.get("MAGI2_STEPS", "100"))
    win = int(os.environ.get("MAGI2_SPARSITY_WIN", "448"))
    plan = _plan()
    last = max(plan)
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    jl = os.path.join(out_dir, "attn_sparsity.jsonl")
    open(jl, "w").close()
    map_dir = os.path.join(out_dir, "attn_maps")
    os.makedirs(map_dir, exist_ok=True)

    pipe = Magi2Pipeline(mesh_device, _ckpt(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))
    text, null_text = pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT])
    logger.info(f"TEXT TOKENS prompt / negative: {text.shape[-2]} / {null_text.shape[-2]}")
    cache = os.environ.get("MAGI2_DIT_CACHE")
    if not (cache and Magi2PreviewTransformer.cache_exists(cache)):
        logger.info("no DiT cache on this node: loading the checkpoint (no cache written)")
        cache = None
    pipe.load_transformer(cache)
    model = pipe.transformer
    lay = model.layout
    axes = [None, lay.tp_axis, lay.sp_axis, None]
    sp = tuple(mesh_device.shape)[lay.sp_axis]
    gen = torch.Generator().manual_seed(1234)
    state = {"step": -1, "call": 0, "on": False, "seqs": [], "stride": 1, "t": 0.0, "records": []}
    orig_ring = tm.ring_attention_with_sink

    def hooked(q, k, v, sink, **kw):
        i = state["call"]
        state["call"] += 1
        layer, seq = i // 2, i % 2
        if state["on"] and seq in state["seqs"] and layer % state["stride"] == 0:
            t0 = time.time()
            r = q.shape[2]
            n_win = min(r, kw["logical_n"] - (sp - 1) * r) // win  # no padding rows (the last device's tail)
            off = int(torch.randint(0, n_win, (1,), generator=gen)) * win
            qs = ttnn.slice(q, [0, 0, off, 0], [1, q.shape[1], off + win, q.shape[3]])
            qw = tensor.to_torch(qs, mesh_axes=axes)[0]
            ttnn.deallocate(qs)
            kh = tensor.to_torch(k, mesh_axes=axes)[0]
            sk = tensor.to_torch(sink, mesh_axes=[None, lay.tp_axis, None, None]).float().flatten() * kw["scale"]
            t1 = time.time()
            rec = block_stats(qw, kh, sk, kw["scale"], kw["logical_n"], sp, win)
            maps = rec.pop("_maps")
            # pooled (mean) q of the sampled 64-row blocks and pooled k of every device-aligned 64-key block, for
            # offline proxy-mask studies (Sol-Attn style); padding keys excluded from the means
            hn, d_ = kh.shape[0], kh.shape[-1]
            r64 = 64 * math.ceil(r / 64)
            kv = (torch.arange(sp * r) < kw["logical_n"]).float().view(sp, r)
            kp = torch.nn.functional.pad(kh.float().view(hn, sp, r, d_) * kv[None, :, :, None], (0, 0, 0, r64 - r))
            cnt = torch.nn.functional.pad(kv, (0, r64 - r)).view(sp, r64 // 64, 64).sum(-1).clamp_min(1)
            maps["pooled_k"] = (kp.view(hn, sp, r64 // 64, 64, d_).sum(3) / cnt[None, :, :, None]).half()
            maps["pooled_q"] = qw.float().view(hn, -1, 64, d_).mean(2).half()
            maps["meta"] = {"step": state["step"], "layer": layer, "seq": seq, "rows": r, "win": win, "win_off": off,
                            "sp": sp, "logical_n": kw["logical_n"], "scale": kw["scale"], "sink": sk}  # fmt: skip
            try:
                torch.save(maps, os.path.join(map_dir, f"s{state['step']}_l{layer}_{'cu'[seq]}.pt"))
            except Exception as e:  # noqa: BLE001 - stats still logged
                logger.warning(f"map save failed: {e}")
            rec.update(step=state["step"], layer=layer, seq=seq, rows=r, win_off=off, logical_n=kw["logical_n"],
                       secs=[round(t1 - t0, 2), round(time.time() - t1, 2)])  # fmt: skip
            logger.info(f"SPARSITY {json.dumps(rec)}")
            with open(jl, "a") as f:
                f.write(json.dumps(rec) + "\n")
            state["records"].append(rec)
        return orig_ring(q, k, v, sink, **kw)

    orig_fwd = model.forward_cfg

    def fwd(*args, **kwargs):
        state["step"] += 1
        state["call"] = 0
        state["on"] = state["step"] in plan
        if state["on"]:
            state["seqs"], state["stride"] = plan[state["step"]]
        out = orig_fwd(*args, **kwargs)
        if state["on"]:
            logger.info(f"step {state['step']}: {state['call']} ring calls")
        if state["step"] >= last:
            raise _Stop()
        return out

    tm.ring_attention_with_sink = hooked
    model.forward_cfg = fwd
    try:
        pipe.sample(text, null_text, seconds=seconds, width=WIDTH, height=HEIGHT, num_inference_steps=steps, seed=SEED)
    except _Stop:
        pass
    finally:
        tm.ring_attention_with_sink = orig_ring
        model.forward_cfg = orig_fwd

    # Summary: per step / seq, mean over layers (max of maxdrop), and per layer at the mid step.
    summary = {}
    for rec in state["records"]:
        key = f"step{rec['step']}_{'cu'[rec['seq']]}"
        summary.setdefault(key, []).append(rec)
    agg = {}
    for key, recs in summary.items():
        a = {"layers": len(recs), "sink_share": sum(r["sink_share"] for r in recs) / len(recs)}
        for bq, bk in PAIRS:
            p = f"{bq}x{bk}"
            a[p] = {
                "skip": {e: round(sum(r[p]["skip"][e] for r in recs) / len(recs), 4) for e in recs[0][p]["skip"]},
                "maxdrop": {e: max(r[p]["maxdrop"][e] for r in recs) for e in recs[0][p]["maxdrop"]},
                "density": {d: round(sum(r[p]["density"][d] for r in recs) / len(recs), 4) for d in recs[0][p]["density"]},
                "density_max_layer": {d: max(r[p]["density"][d] for r in recs) for d in recs[0][p]["density"]},
            }
        agg[key] = a
    logger.info(f"SPARSITY SUMMARY {json.dumps(agg)}")
    with open(os.path.join(out_dir, "attn_sparsity_summary.json"), "w") as f:
        json.dump(agg, f, indent=1)


@MESH
@pytest.mark.timeout(1500)
def test_sdpa_limits_full(mesh_device):
    """The dense ring SDPA at the full-size shape (one CFG sequence, 57,612 tokens, 24 heads x 128, SP 8 x TP 4,
    random bf16, the checkpoint's sinks) against variants that isolate its limits; ms per call, PCC vs the ring on
    sampled rows. MAGI2_LIMITS: "+"-separated subset of the variant names (default all)."""
    from models.tt_dit.models.transformers.magi2 import ops_magi2 as ops
    from models.tt_dit.models.transformers.magi2.layers_magi2 import sdpa_auto_chunks, sdpa_setup
    from models.tt_dit.parallel.manager import CCLManager
    from models.tt_dit.tests.models.magi2.test_ops_magi2 import CHECKPOINT_SINKS, NUM_LINKS, SP_AXIS, TP_AXIS
    from models.tt_dit.utils import tensor

    want = [n for n in os.environ.get("MAGI2_LIMITS", "").split("+") if n]
    tokens, heads, d = int(os.environ.get("MAGI2_SDPA_TOKENS", "57612")), 24, 128
    sp, tp = tuple(mesh_device.shape)[SP_AXIS], tuple(mesh_device.shape)[TP_AXIS]
    padded = -(-tokens // (32 * sp)) * 32 * sp
    rows = padded // sp
    scale = d**-0.5
    gen = torch.Generator().manual_seed(7)
    axes = [None, TP_AXIS, SP_AXIS, None]
    qt, kt, vt = (torch.randn(1, heads, padded, d, generator=gen).bfloat16() for _ in range(3))
    q, k, v = (tensor.from_torch(t, device=mesh_device, mesh_axes=axes) for t in (qt, kt, vt))
    sink = ops.sink_tensor(CHECKPOINT_SINKS, scale, mesh_device, TP_AXIS)
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    g = mesh_device.compute_with_storage_grid_size()
    reps = int(os.environ.get("MAGI2_SDPA_REPS", "5"))
    sample = torch.randperm(tokens, generator=gen)[:1024].sort().values
    mk = lambda f, approx=False: ttnn.init_device_compute_kernel_config(  # noqa: E731
        mesh_device.arch(), math_fidelity=f, math_approx_mode=approx, fp32_dest_acc_en=False)  # fmt: skip
    hifi2 = mk(ttnn.MathFidelity.HiFi2)

    def timed(call):
        y = call()
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(reps):
            ttnn.deallocate(y)
            y = call()
        ttnn.synchronize_device(mesh_device)
        return (time.time() - t0) / reps * 1000, y

    qa, wa = sdpa_auto_chunks(rows, heads // tp, g.x, g.y - 1, 512)
    pc, _, off = sdpa_setup(mesh_device, q_chunk=qa, k_chunk=512, reserve="row", worker=(wa, g.y - 1) if wa else None)

    def ring(qq=q, kk=k, vv=v, compute=hifi2, prog=pc, sk=sink):
        return lambda: ops.ring_attention_with_sink(qq, kk, vv, sk, ccl_manager=ccl, sp_axis=SP_AXIS, logical_n=tokens,  # noqa: E731
                                                    scale=scale, program_config=prog, compute_kernel_config=compute,
                                                    ccl_core_grid_offset=off)  # fmt: skip

    ms, y = timed(ring())
    ref = tensor.to_torch(y, mesh_axes=axes).float()[:, :, sample]
    res = {"grid": [g.x, g.y], "tokens": tokens, "rows_per_device": rows, "auto": [qa, 512, wa],
           "ring_hifi2": round(ms, 3)}  # fmt: skip
    logger.info(f"LIMITS ring_hifi2 q{qa} k512: {ms:.3f} ms")
    ref_ns = None

    def record(name, fn, compare="ring"):
        nonlocal ref_ns
        if want and name not in want:
            return
        try:
            ms, y = fn()
            out = y if isinstance(y, torch.Tensor) else tensor.to_torch(y, mesh_axes=axes).float()[:, :, sample]
            entry = [round(ms, 3)]
            if compare == "ring":
                entry.append(round(_pcc(out, ref), 6))
            elif compare == "nosink":
                if ref_ns is None:
                    ref_ns = out
                entry.append(round(_pcc(out, ref_ns), 6))
            res[name] = entry
        except Exception as e:  # noqa: BLE001 - recorded
            res[name] = f"err {type(e).__name__}: {str(e)[:200]}"
        logger.info(f"LIMITS {name}: {res[name]}")

    # LP candidates on the ring op
    record("ring_lofi", lambda: timed(ring(compute=mk(ttnn.MathFidelity.LoFi))))
    record("ring_hifi4", lambda: timed(ring(compute=mk(ttnn.MathFidelity.HiFi4))))
    kb8, vb8 = ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(v, ttnn.bfloat8_b)
    record("ring_bf8kv", lambda: timed(ring(kk=kb8, vv=vb8)))
    qb8 = ttnn.typecast(q, ttnn.bfloat8_b)
    record("ring_bf8qkv", lambda: timed(ring(qq=qb8, kk=kb8, vv=vb8)))
    pc_ax, _, _ = sdpa_setup(mesh_device, q_chunk=qa, k_chunk=512, reserve="row", worker=(wa, g.y - 1) if wa else None)
    pc_ax.exp_approx_mode = True
    record("ring_expapprox", lambda: timed(ring(prog=pc_ax)))
    record("ring_bf8kv_lofi", lambda: timed(ring(kk=kb8, vv=vb8, compute=mk(ttnn.MathFidelity.LoFi))))
    record("ring_nosink", lambda: timed(ring(sk=None)), compare="nosink")

    # Plain local SDPA on all keys (no ring, no sink): each device's Q rows against the whole K / V
    kfull = tensor.from_torch(kt, device=mesh_device, mesh_axes=[None, TP_AXIS, None, None])
    vfull = tensor.from_torch(vt, device=mesh_device, mesh_axes=[None, TP_AXIS, None, None])

    def local(grid, compute, qc=qa, kc=512):
        prog = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(*grid), q_chunk_size=qc,
                                      k_chunk_size=kc, exp_approx_mode=False)  # fmt: skip
        # keys beyond `tokens` are padding: the ring masks them by logical_n; here they are random keys, so the
        # outputs differ slightly from the ring (timing only)
        return lambda: ttnn.transformer.scaled_dot_product_attention(q, kfull, vfull, is_causal=False, scale=scale,  # noqa: E731
                                                                     program_config=prog, compute_kernel_config=compute)  # fmt: skip

    worker = (wa or g.x, g.y - 1)
    record("local_hifi2_ringgrid", lambda: timed(local(worker, hifi2)), compare=None)
    record("local_hifi2_fullgrid", lambda: timed(local((g.x, g.y), hifi2)), compare=None)
    record("local_lofi_ringgrid", lambda: timed(local(worker, mk(ttnn.MathFidelity.LoFi))), compare=None)
    record("local_hifi4_ringgrid", lambda: timed(local(worker, mk(ttnn.MathFidelity.HiFi4))), compare=None)
    record("local_hifi2_q256k256", lambda: timed(local(worker, hifi2, 256, 256)), compare=None)

    # Block-sparse ring (sparse_ring_sdpa, no sink) at several densities: 64-token blocks, the mask head-independent
    # and random (diagonal block and >= 1 per (Q block, shard) kept), K chunk MAGI2_SPARSE_KC.
    block = 64
    nb = math.ceil(rows / block)
    nb_pad = 32 * math.ceil(nb / 32)
    counts = torch.zeros(1, 1, 1, sp * nb_pad, dtype=torch.int32)
    for s in range(sp):
        for b in range(nb):
            counts[0, 0, 0, s * nb_pad + b] = max(0, min(block, tokens - (s * rows + b * block)))
    counts_t = ttnn.from_torch(counts, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
    hl = heads // tp
    for kc in [int(x) for x in os.environ.get("MAGI2_SPARSE_KC", "512").split(",")]:
        for wg in [tuple(int(a) for a in x.split("x")) for x in os.environ.get("MAGI2_SPARSE_GRID", "11x10").split(",")]:
            for dens in [float(x) for x in os.environ.get("MAGI2_SPARSE_DENS", "1.0,0.5,0.25,0.125").split(",")]:
                name = f"sparse_b{block}_k{kc}_g{wg[0]}x{wg[1]}_d{dens}"
                mg = torch.Generator().manual_seed(11)
                mask = torch.zeros(sp, 1, nb_pad, sp * nb_pad, dtype=torch.int32)
                for s in range(sp):
                    keep = (torch.rand(nb, sp, nb, generator=mg) < dens)
                    keep[torch.arange(nb), s, torch.arange(nb)] = True
                    for t in range(sp):
                        keep[:, t, 0] |= ~keep[:, t].any(-1)
                    real = (counts[0, 0, 0].view(sp, nb_pad)[:, :nb] > 0)  # [sp, nb]
                    keep &= real[None]
                    m = torch.zeros(nb, sp, nb_pad, dtype=torch.int32)
                    m[:, :, :nb] = keep.int()
                    mask[s, 0, :nb] = m.view(nb, sp * nb_pad)
                dims = [None, None]
                dims[SP_AXIS] = 0
                mask_t = ttnn.from_torch(mask.expand(-1, hl, -1, -1).contiguous(), dtype=ttnn.uint32,
                                         layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device,
                                         memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                         mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape),
                                                                            dims=dims))  # fmt: skip
                prog, comp, soff = sdpa_setup(mesh_device, q_chunk=block, k_chunk=kc, reserve="column", worker=wg)
                buf_k = ccl.get_ag_ping_pong_buffer(k.shape, 2, SP_AXIS, dtype=k.dtype)
                buf_v = ccl.get_ag_ping_pong_buffer(v.shape, 2, SP_AXIS, dtype=v.dtype)

                def call(mask_t=mask_t, prog=prog, soff=soff, buf_k=buf_k, buf_v=buf_v, kk=k, vv=v):
                    return ttnn.transformer.sparse_ring_sdpa(
                        q, kk, vv, mask_t, persistent_output_buffer_k=buf_k, persistent_output_buffer_v=buf_v,
                        logical_n=tokens, program_config=prog, compute_kernel_config=hifi2, dim=2,
                        multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(SP_AXIS),
                        num_links=ccl.num_links, cluster_axis=SP_AXIS, mesh_device=mesh_device,
                        topology=ccl.topology, subdevice_id=ccl.ccl_sub_device_id, ccl_core_grid_offset=soff,
                        use_column_major_ccl=True, block_size=block, block_counts=counts_t, scale=scale)  # fmt: skip

                record(name, lambda: timed(call), compare="nosink" if dens == 1.0 else None)
                if dens in (1.0, 0.25):  # bf8 K / V (q bf16)
                    b8k = ccl.get_ag_ping_pong_buffer(k.shape, 2, SP_AXIS, dtype=ttnn.bfloat8_b)
                    b8v = ccl.get_ag_ping_pong_buffer(v.shape, 2, SP_AXIS, dtype=ttnn.bfloat8_b)
                    c8 = lambda call=call, b8k=b8k, b8v=b8v: call(buf_k=b8k, buf_v=b8v, kk=kb8, vv=vb8)  # noqa: E731
                    record(name + "_bf8kv", lambda: timed(c8), compare="nosink" if dens == 1.0 else None)
    logger.info(f"LIMITS SUMMARY {json.dumps(res, default=str)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "sdpa_limits.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
