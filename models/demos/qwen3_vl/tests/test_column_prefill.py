# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL prefill on one (1, 4) Blackhole column, gated against HF fp32 references.

Reference files (COL_REF_DIR/<case>.ref.pt) hold the processor inputs plus HF fp32 per-layer inputs
(layer_in [L+1, S, H]), last-token logits, mRoPE position ids and the vision tower outputs.

Env:
  COL_REF_DIR   dir of <case>.ref.pt        COL_CASES   comma list of cases
  COL_PROFILE   accuracy | column            COL_VISION  hf (reference vision features) | tt (device vision tower)
  COL_OUT       results dir (results.jsonl)  COL_LAYERS  1 = read back every layer for per-layer PCC
"""
import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.qwen3_vl.tt.column import BLOCK, make_exact, make_profile, mrope_cos_sin
from models.demos.qwen3_vl.tt.column import pad_len as column_pad_len
from models.demos.qwen3_vl.tt.common import PagedAttentionConfig
from models.demos.qwen3_vl.tt.generator import Generator
from models.demos.qwen3_vl.tt.model import Transformer
from models.ttt_compat.tt.model_config import DecodersPrecision, ModelArgs

MAX_SEQ = int(os.environ.get("COL_MAX_SEQ", 8192))


def pad_len(n):
    """Bucket length: next power of two (>= 128), or the next multiple of COL_PADQ when set (column.pad_len)."""
    return column_pad_len(n, int(os.environ.get("COL_PADQ", "0")))


def hf_layer0_kv(ckpt_dir, text_cfg, x0, position_ids):
    """HF K (post k_norm + mRoPE, HF half-split layout) and V of decoder layer 0 for layer input x0 [S, H]."""
    import glob
    from types import SimpleNamespace

    from safetensors import safe_open
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding, rotate_half

    pre = "model.language_model.layers.0."
    names = ["input_layernorm.weight", "self_attn.k_proj.weight", "self_attn.k_norm.weight", "self_attn.v_proj.weight"]
    w = {}
    for f in glob.glob(os.path.join(ckpt_dir, "*.safetensors")):
        with safe_open(f, "pt") as sf:
            for n in names:
                if pre + n in sf.keys():
                    w[n] = sf.get_tensor(pre + n).float()
    eps, hd = text_cfg.rms_norm_eps, text_cfg.head_dim

    def rms(t, g):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps) * g

    h = rms(x0.float(), w["input_layernorm.weight"])
    S = h.shape[0]
    k = rms((h @ w["self_attn.k_proj.weight"].T).view(S, -1, hd), w["self_attn.k_norm.weight"]).transpose(0, 1)
    v = (h @ w["self_attn.v_proj.weight"].T).view(S, -1, hd).transpose(0, 1)
    rot = Qwen3VLTextRotaryEmbedding(text_cfg)
    cos, sin = rot(SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32), position_ids[:, None, :])
    k = k * cos[0] + rotate_half(k) * sin[0]
    return k, v  # [n_kv, S, hd]


IM_START = 151644


def traced_prefix_tail(model, args, mesh_device, kv_cache, x, ds_full, cos, sin, S, prefix_align=128, reps=7):
    """Latency path: system-prompt prefix KV prefilled once (untraced), then the tail [P, S) as a traced
    decoder-stack replay over persistent inputs (chunked SDPA against the paged prefix), untraced
    last-tile slice + final norm + LM head. Returns (logits, stats)."""
    from models.ttt_compat.tt.common import Mode

    H = x.shape[-1]
    shard = lambda t, d: ttnn.from_torch(
        t,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(None, d), mesh_shape=args.cluster_shape),
    )
    repl = lambda t, dt, layout: ttnn.from_torch(
        t, dtype=dt, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device)
    )
    return_stats = {}
    P = traced_prefix_tail.prefix_len
    T = S - P
    t_pad = pad_len(T)
    n_tot = (P + t_pad) // BLOCK
    full_pt = torch.arange(MAX_SEQ // BLOCK, dtype=torch.int32).reshape(1, -1)

    # 1) prefix (untraced, once per system prompt)
    if P > 0:
        xp = ttnn.to_device(shard(x[:P].unsqueeze(0).unsqueeze(0).to(torch.bfloat16), 3), mesh_device)
        cp, sp = [
            ttnn.to_device(repl(m[:, :, :P].to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT), mesh_device)
            for m in (cos, sin)
        ]
        ptp = ttnn.to_device(repl(full_pt[:, : P // BLOCK], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), mesh_device)
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        out = model.ttnn_prefill_forward(
            xp,
            rot_mats_global=[cp, sp],
            user_id=0,
            page_table=ptp,
            kv_cache=kv_cache,
            get_last_token=-1,
            deepstack_visual_embeds=None,
        )
        ttnn.synchronize_device(mesh_device)
        return_stats["prefix_s"] = round(time.time() - t0, 4)
        for t in (out, xp, cp, sp, ptp):
            ttnn.deallocate(t)

    # 2) persistent tail inputs (host copies refreshed in place before every replay)
    xt = torch.zeros(t_pad, H)
    xt[:T] = x[P:S]
    host = {
        "x": shard(xt.unsqueeze(0).unsqueeze(0).to(torch.bfloat16), 3),
        "cos": repl(cos[:, :, P : P + t_pad].to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        "sin": repl(sin[:, :, P : P + t_pad].to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        # chunked SDPA reads the page table as int32 sticks that must be 32 B wide -> multiple of 8 blocks
        "pt": repl(full_pt[:, : ((n_tot + 7) // 8) * 8], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
        "cpt": repl(full_pt[:, P // BLOCK : n_tot], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
        "start": repl(torch.tensor([P], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
    }
    if ds_full is not None:
        for j in range(ds_full.shape[0]):
            dt_ = torch.zeros(t_pad, H)
            dt_[:T] = ds_full[j, P:S]
            host[f"ds{j}"] = shard(dt_.to(torch.bfloat16), 1)
    dev = {k: ttnn.to_device(v, mesh_device) for k, v in host.items()}
    n_ds = 0 if ds_full is None else ds_full.shape[0]

    def fwd():
        return model.ttnn_prefill_forward(
            dev["x"],
            rot_mats_global=[dev["cos"], dev["sin"]],
            user_id=0,
            page_table=dev["pt"],
            chunk_page_table=dev["cpt"],
            chunk_start_idx=dev["start"] if P > 0 else None,
            get_last_token=-1,
            kv_cache=kv_cache,
            deepstack_visual_embeds=[dev[f"ds{j}"] for j in range(n_ds)] or None,
        )

    def refresh():
        for k, v in host.items():
            ttnn.copy_host_to_device_tensor(v, dev[k])

    ttnn.deallocate(fwd())  # compile
    ttnn.deallocate(fwd())
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    x_out = fwd()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.synchronize_device(mesh_device)

    g = ((T - 1) // 32) * 32
    layers = model.layers

    def tail_logits():
        model.layers = []
        try:
            y = model.forward(x_out, None, mode=Mode.PREFILL, get_last_token=g)
        finally:
            model.layers = layers
        return model.process_output_prefill(y.cpu(), last_token_idx=(T - 1) % 32)

    times, trace_only = [], []
    for _ in range(reps):
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        refresh()
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        t1 = time.time()
        logits = tail_logits()
        times.append(time.time() - t0)
        trace_only.append(t1 - t0)
    ttnn.release_trace(mesh_device, tid)
    for v in dev.values():
        ttnn.deallocate(v)
    times.sort()
    trace_only.sort()
    return_stats.update(
        {
            "P": P,
            "T": T,
            "T_pad": t_pad,
            "traced_e2e_ms": round(1e3 * times[len(times) // 2], 2),
            "traced_stack_ms": round(1e3 * trace_only[len(trace_only) // 2], 2),
        }
    )
    return logits.float().reshape(-1), return_stats


def teacher_forced(model, args, mesh_device, kv_cache, x_prompt, ds_full, embed, text_cfg, ref, golden):
    """Teacher-forced top-1 over the golden continuation with the column's prefill path: one prefill of
    prompt + generated[:-1] (causal, so row i sees exactly what decode step i would), then argmax per row."""
    from models.ttt_compat.tt.common import Mode

    gen_ids = golden["generated_ids"].reshape(-1)
    gaps = golden["top12_gap"].reshape(-1).float()
    S, N = x_prompt.shape[0], gen_ids.shape[0]
    L = S + N - 1
    l_pad = pad_len(L)
    assert l_pad <= MAX_SEQ, f"teacher-forced length {L} pads to {l_pad} > {MAX_SEQ}"
    x = torch.zeros(l_pad, x_prompt.shape[-1])
    x[:S] = x_prompt
    x[S:L] = embed[gen_ids[:-1]]
    cos, sin = mrope_cos_sin(text_cfg, ref["position_ids"], l_pad)
    xt = ttnn.from_torch(
        x.unsqueeze(0).unsqueeze(0).to(torch.bfloat16),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(None, 3), mesh_shape=args.cluster_shape),
    )
    rm = [
        ttnn.from_torch(
            m.to(torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        for m in (cos, sin)
    ]
    ds = None
    if ds_full is not None:
        ds = []
        for j in range(ds_full.shape[0]):
            d = torch.zeros(l_pad, x.shape[-1])
            d[:S] = ds_full[j, :S]
            ds.append(
                ttnn.from_torch(
                    d.to(torch.bfloat16),
                    device=mesh_device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(None, 1), mesh_shape=args.cluster_shape),
                )
            )
    pt = ttnn.from_torch(
        torch.arange(l_pad // BLOCK, dtype=torch.int32).reshape(1, -1),
        device=mesh_device,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    h = model.ttnn_prefill_forward(
        xt,
        rot_mats_global=rm,
        user_id=0,
        page_table=pt,
        kv_cache=kv_cache,
        get_last_token=-1,
        deepstack_visual_embeds=ds,
    )
    layers, model.layers = model.layers, []
    preds = []
    try:
        for g in range(((S - 1) // 32) * 32, L, 32):
            y = model.forward(h, None, mode=Mode.PREFILL, get_last_token=g)
            lg = model.concat_host_output(y.cpu())[0, 0, :, : model.vocab_size].float()
            preds.append(lg.argmax(-1))
            ttnn.deallocate(y)
    finally:
        model.layers = layers
    preds = torch.cat(preds)
    off = S - 1 - ((S - 1) // 32) * 32
    pred = preds[off : off + N]
    ok = pred == gen_ids
    miss = (~ok).nonzero().flatten()
    return {
        "tf_tokens": N,
        "tf_top1_agree": round(ok.float().mean().item(), 5),
        "tf_miss": int(miss.numel()),
        "tf_miss_gap_lt_0.2": int((gaps[miss] < 0.2).sum()),
        "tf_miss_gap_lt_1": int((gaps[miss] < 1.0).sum()),
        "tf_miss_max_gap": round(gaps[miss].max().item(), 3) if miss.numel() else 0.0,
        "tf_first_miss": int(miss[0]) if miss.numel() else -1,
    }


class _Capture:
    """Wraps a decoder layer and reads its (pre-deepstack) output back to host."""

    def __init__(self, layer, idx, store, composer):
        self._layer, self._idx, self._store, self._composer = layer, idx, store, composer

    def __call__(self, x, *args, **kwargs):
        y = self._layer(x, *args, **kwargs)
        self._store[self._idx] = ttnn.to_torch(y, mesh_composer=self._composer).float()
        return y

    def __getattr__(self, name):
        return getattr(self._layer, name)


def _pcc(a, b):
    return comp_pcc(a.float(), b.float())[1]


@pytest.mark.parametrize(
    "device_params",
    [
        {
            "fabric_config": getattr(ttnn.FabricConfig, os.environ.get("COL_FABRIC", "FABRIC_1D_RING")),
            "trace_region_size": 50_000_000,
            "num_command_queues": 1,
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
def test_column_prefill(mesh_device, reset_seeds):
    ref_dir = os.environ["COL_REF_DIR"]
    cases = os.environ["COL_CASES"].split(",")
    profile = os.environ.get("COL_PROFILE", "column")
    vision = os.environ.get("COL_VISION", "hf")
    per_layer = os.environ.get("COL_LAYERS", "1") == "1"
    out_dir = os.environ.get("COL_OUT", ".")
    os.makedirs(out_dir, exist_ok=True)
    logger.info(
        f"cluster_type={ttnn.cluster.get_cluster_type()} mesh={mesh_device.shape} profile={profile} vision={vision}"
    )

    args = ModelArgs(
        mesh_device, instruct=True, max_batch_size=1, optimizations=make_profile(profile), max_seq_len=MAX_SEQ
    )
    if os.environ.get("COL_RING", "1") == "1":
        args.ccl_topology = lambda: ttnn.Topology.Ring
    else:  # e.g. a (1,4) row of a LoudBox: no wrap link between the end chips
        args.ccl_topology = lambda: ttnn.Topology.Linear
    logger.info(f"ccl_topology={args.ccl_topology()} max_prefill_chunk={args.max_prefill_chunk_size} {args.model_name}")
    args.use_qk_fused = False
    state_dict = args.load_state_dict()
    embed = state_dict["tok_embeddings.weight"].float().clone()
    paged = PagedAttentionConfig(block_size=BLOCK, max_num_blocks=MAX_SEQ // BLOCK)
    model = Transformer(
        args=args,
        mesh_device=mesh_device,
        dtype=ttnn.bfloat8_b,
        state_dict=state_dict,
        weight_cache_path=args.weight_cache_path(ttnn.bfloat8_b),
        paged_attention_config=paged,
    )
    del state_dict
    if os.environ.get("COL_EXACT", "0") == "1":
        logger.info(f"exact norms + HiFi4 LM head: {make_exact(model)} RMSNorms patched")
    kv_cache = [l.attention.layer_past for l in model.layers]
    gen = Generator(model, args, mesh_device)
    page_table = torch.arange(MAX_SEQ // BLOCK, dtype=torch.int32).reshape(1, -1)
    composer = ttnn.ConcatMeshToTensor(mesh_device, dim=-1)
    hf_cfg = args.hf_config
    text_cfg = getattr(hf_cfg, "text_config", hf_cfg)

    k0 = kv_cache[0][0]
    kv_info = {"k_shape_per_chip": list(k0.shape), "dtype": str(k0.dtype), "n_kv_cache_tensors": len(kv_cache[0])}
    logger.info(f"KV cache layer 0: {kv_info}")

    tt_vision = None
    if vision == "tt":
        from transformers import Qwen3VLForConditionalGeneration

        from models.demos.qwen3_vl.tt.common import get_hf_visual
        from models.demos.qwen3_vl.tt.model import DropInVisionTransformer
        from models.demos.qwen3_vl.tt.model_config import VisionModelArgs

        hf = Qwen3VLForConditionalGeneration.from_pretrained(args.CKPT_DIR, dtype=torch.float32)
        hf_visual = get_hf_visual(hf).eval()
        del hf
        vargs = VisionModelArgs(
            mesh_device,
            max_batch_size=1,
            max_seq_len=MAX_SEQ * 4,
            optimizations=DecodersPrecision.accuracy(hf_cfg.vision_config.depth, args.CKPT_DIR),
        )
        vargs.ccl_topology = (
            (lambda: ttnn.Topology.Ring) if os.environ.get("COL_RING", "1") == "1" else (lambda: ttnn.Topology.Linear)
        )
        # COL_VIS_W16=1: bf16 vision weights (default bf8)
        w16 = os.environ.get("COL_VIS_W16", "0") == "1"
        tt_vision = DropInVisionTransformer(hf_visual, vargs, dtype=ttnn.bfloat16 if w16 else ttnn.bfloat8_b)

    results = []
    for case in cases:
        ref = torch.load(os.path.join(ref_dir, case + ".ref.pt"))
        ids = ref["input_ids"][0]
        S = ids.shape[0]
        s_pad = pad_len(S)
        assert s_pad <= MAX_SEQ, f"{case}: S={S} pads to {s_pad} > {MAX_SEQ}"
        x = embed[ids]
        ds_full = None
        rec = {
            "padq": os.environ.get("COL_PADQ", "0"),
            "case": case,
            "profile": profile + ("+act16" if os.environ.get("COL_ACT16") == "1" else ""),
            "exact": os.environ.get("COL_EXACT", "0"),
            "vision": vision,
            "S": S,
            "S_pad": s_pad,
        }
        if "image_embeds" in ref:
            img = ids == hf_cfg.image_token_id
            if vision == "tt":
                t0 = time.time()
                tt_img, tt_ds = tt_vision.forward(
                    ref["pixel_values"].float(), ref["image_grid_thw"]
                )  # per image: no cross-image attention
                img_emb = ttnn.to_torch(tt_img, mesh_composer=composer).float()
                ds = torch.stack([ttnn.to_torch(t, mesh_composer=composer).float() for t in tt_ds])
                rec["vision_s"] = round(time.time() - t0, 3)
                rec["vision_pcc"] = _pcc(img_emb, ref["image_embeds"])
                rec["deepstack_pcc"] = [_pcc(ds[j], ref["deepstack"][j]) for j in range(ds.shape[0])]
                logger.info(f"{case}: vision pcc {rec['vision_pcc']:.5f} deepstack {rec['deepstack_pcc']}")
            else:
                img_emb, ds = ref["image_embeds"], ref["deepstack"]
            assert img.sum() == img_emb.shape[0], f"{img.sum()} image tokens vs {img_emb.shape[0]} embeds"
            x[img] = img_emb
            ds_full = torch.zeros(ds.shape[0], s_pad, x.shape[-1])
            ds_full[:, :S][:, img] = ds
            rec["n_image_tokens"] = int(img.sum())
        # layer-0 input check (embedding + vision merge)
        rec["embed_pcc"] = _pcc(x, ref["layer_in"][0])
        x = torch.cat([x, torch.zeros(s_pad - S, x.shape[-1])])  # causal: pad rows never reach real rows
        cos, sin = mrope_cos_sin(text_cfg, ref["position_ids"], s_pad)

        def run(capture):
            store = {}
            if capture:
                originals = model.layers
                model.layers = [_Capture(l, i, store, composer) for i, l in enumerate(originals)]
            x_tt = ttnn.from_torch(
                x.unsqueeze(0).to(torch.bfloat16),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(None, 2), mesh_shape=args.cluster_shape),
            )
            ds_tt = None
            if ds_full is not None:
                ds_tt = [
                    ttnn.from_torch(
                        d.to(torch.bfloat16),
                        device=mesh_device,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(None, 1), mesh_shape=args.cluster_shape),
                    )
                    for d in ds_full
                ]
            pt_user = gen._ttt_generator._get_prefill_user_page_table(page_table, kv_cache, S)
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            logits = gen.prefill_forward_single_user_text(
                x_tt,
                page_table=pt_user,
                user_id=0,
                last_token_idx=S - 1,
                rot_mats=(cos, sin),
                kv_cache=kv_cache,
                deepstack_visual_embeds=ds_tt,
            )
            ttnn.synchronize_device(mesh_device)
            dt = time.time() - t0
            if capture:
                model.layers = originals
            return logits.float().reshape(-1), store, dt

        logits, store, _ = run(per_layer)
        _, _, dt1 = run(False)
        _, _, dt2 = run(False)
        rec["prefill_s"] = round(min(dt1, dt2), 4)
        ref_lg = ref["logits_last"]
        rec["logits_pcc"] = _pcc(logits, ref_lg)
        rec["top1_tt"], rec["top1_hf"] = int(logits.argmax()), int(ref_lg.argmax())
        rec["top1_match"] = rec["top1_tt"] == rec["top1_hf"]
        rec["top5_overlap"] = len(set(logits.topk(5).indices.tolist()) & set(ref_lg.topk(5).indices.tolist()))
        rec["hf_top12_gap"] = round(float(ref["top12_gap"]), 4)
        rec["tt_logit_of_hf_top1_minus_max"] = round(float(logits[rec["top1_hf"]] - logits.max()), 4)
        if store:
            pccs, last = [], []
            for i in range(len(store)):
                y = store[i][0, 0, :S, : x.shape[-1]]
                if ds_full is not None and i < ds_full.shape[0]:
                    y = y + ds_full[i, :S]
                r = ref["layer_in"][i + 1].float()
                pccs.append(round(_pcc(y, r), 5))
                last.append(round(_pcc(y[-1], r[-1]), 5))
            rec["layer_pcc"], rec["layer_pcc_last_tok"] = pccs, last
            rec["min_layer_pcc"] = min(pccs)
        if os.environ.get("COL_TRACE", "0") == "1":
            im = (ids == IM_START).nonzero().flatten().tolist()
            p0 = im[1] if len(im) > 1 else 0
            traced_prefix_tail.prefix_len = (p0 // 128) * 128 if os.environ.get("COL_PREFIX", "1") == "1" else 0
            cos_l, sin_l = mrope_cos_sin(text_cfg, ref["position_ids"], MAX_SEQ)
            tl, st = traced_prefix_tail(model, args, mesh_device, kv_cache, x, ds_full, cos_l, sin_l, S)
            st["traced_logits_pcc"] = _pcc(tl, ref_lg)
            st["traced_top1_match"] = int(tl.argmax()) == rec["top1_hf"]
            rec["trace"] = st
            logger.info(f"{case}: traced {st}")
        gdir = os.environ.get("COL_GOLDEN_DIR")
        if os.environ.get("COL_TF", "0") == "1" and gdir and os.path.exists(os.path.join(gdir, case + ".pt")):
            golden = torch.load(os.path.join(gdir, case + ".pt"))
            assert torch.equal(golden["input_ids"].reshape(-1), ids), f"{case}: golden prompt ids differ from ref"
            x_prompt = x[:S].clone()
            rec["tf"] = teacher_forced(
                model, args, mesh_device, kv_cache, x_prompt, ds_full, embed, text_cfg, ref, golden
            )
            logger.info(f"{case}: teacher-forced {rec['tf']}")
        rec["kv"] = kv_info
        if os.environ.get("COL_KVCHECK", "1") == "1":
            hd = text_cfg.head_dim
            k_hf, v_hf = hf_layer0_kv(args.CKPT_DIR, text_cfg, ref["layer_in"][0], ref["position_ids"])
            meta = torch.stack([torch.arange(hd // 2), torch.arange(hd // 2) + hd // 2], -1).flatten()
            kc = ttnn.to_torch(kv_cache[0][0], mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=1)).float()
            vc = ttnn.to_torch(kv_cache[0][1], mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=1)).float()
            nb = (S + BLOCK - 1) // BLOCK
            kc = kc[:nb].permute(1, 0, 2, 3).reshape(kc.shape[1], nb * BLOCK, hd)[:, :S]
            vc = vc[:nb].permute(1, 0, 2, 3).reshape(vc.shape[1], nb * BLOCK, hd)[:, :S]
            rec["kv_l0"] = {
                "k_shape_concat_heads": list(kc.shape),
                "k_pcc_hf_layout": _pcc(kc, k_hf),
                "k_pcc_meta_layout": _pcc(kc, k_hf[..., meta]),
                "v_pcc": _pcc(vc, v_hf),
                "per_head_k_pcc_meta": [round(_pcc(kc[i], k_hf[i][..., meta]), 4) for i in range(kc.shape[0])],
                "rope_deltas": int(ref["rope_deltas"].reshape(-1)[0]),
                "next_text_pos": int(ref["position_ids"].max()) + 1,
            }
            logger.info(f"{case}: KV layer0 {rec['kv_l0']}")
        logger.info(json.dumps({k: v for k, v in rec.items() if k not in ("layer_pcc", "layer_pcc_last_tok")}))
        results.append(rec)
        with open(os.path.join(out_dir, "results.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")

    bad = [
        r["case"]
        for r in results
        if not r["top1_match"] or r["logits_pcc"] < 0.99 or ("trace" in r and not r["trace"]["traced_top1_match"])
    ]
    assert not bad, f"cases below gate: {bad}"
