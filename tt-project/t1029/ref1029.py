#!/usr/bin/env python3
"""t1029: fp32 torch reference of a 10Eros-Max v1.0 Turbo text-to-video+sound request, on the CPU.

What the reference is: the official diffusers MiniMax-H3 code (huggingface/diffusers PR #14355, head f37ab93e,
checked out at --pr) for the text encoder call, the packed layout, the row timesteps, the transformer's modules,
the scheduler and the two VAEs, with the 10Eros-Max checkpoint (ComfyUI key layout, BF16 on disk) loaded as fp32
through the repo's key converter (convert_comfy_minimax_h3.py of the --tree snapshot). The transformer forward is
`MiniMaxH3Transformer3DModel.forward` line by line on the model's own submodules, with three stated departures:
  (a) the AdaLN input is ComfyUI's table lookup of the checkpoint's `adaln_t_table` (lerp on a 1025-point grid),
      not `time_embedder(time_proj(t))`: the pruned checkpoint has no timestep MLP;
  (b) no SiLU before the AdaLN linears (ComfyUI's table mode has none);
  (c) attention is softmax(QK^T/sqrt(d))V computed in chunks of heads and query rows, fp32, no mask: the same
      math as `dispatch_attention_fn`, which would need 56 x N x N floats at once.
`selftest` checks the mirror against the official forward on a small random model with (a) and (b) switched off.

  ref1029.py selftest --pr P --tree T
  ref1029.py time     --pr P --tree T --frames 107 [--rows 512] [--heads 56]
  ref1029.py encode   --pr P --tree T --models M --prompt-json cases.json --seed 6 --out embeds.pt
  ref1029.py run      --pr P --tree T --models M --ckpt v1t.safetensors --embeds embeds.pt --seed 6 --frames 107
                      --out DIR [--noise device_start.pt] [--from-step K --state rows.pt --only-step]
  ref1029.py decode   --pr P --tree T --models M --rows fwd4.pt --frames 107 --out DIR
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

HEIGHT, WIDTH, FPS = 768, 1344, 24
TEXT_TAG, VIDEO_TAG, AUDIO_TAG, AUDIO_CHANNELS, MODALITIES = 1, 0, 2, 2, 3
POOL = 0  # attention worker threads (--pool); 0: batched matmul over `head_chunk` heads and `rows` rows


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def tree_modules(tree):
    packing = load_by_path("t1029_packing", f"{tree}/models/tt_dit/pipelines/minimax_h3/packing.py")
    comfy = load_by_path(
        "t1029_comfy", f"{tree}/models/tt_dit/models/transformers/minimax_h3/convert_comfy_minimax_h3.py"
    )
    return packing, comfy


def shapes(frames):
    n = (frames - 5) // 17
    assert 17 * n + 5 == frames, f"{frames} frames is not 17n+5"
    return dict(F=5 * n + 2, H=HEIGHT // 16, W=WIDTH // 16, A=round(frames / FPS * 40))


def official_layout(text_tags, s, patch):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep

    return MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        text_tags, s["F"], s["H"], s["W"], s["A"], patch, AUDIO_CHANNELS, AUDIO_TAG, VIDEO_TAG
    )


# ---------------------------------------------------------------- the forward


def attention(attn, n, cos, sin, heads, rows, head_chunk):
    """softmax(QK^T/sqrt(d))V of the official processor, chunked over heads and query rows."""
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

    q = attn.norm_q(attn.to_q(n).unflatten(-1, (heads, -1)))
    k = attn.norm_k(attn.to_k(n).unflatten(-1, (heads, -1)))
    v = attn.to_v(n).unflatten(-1, (heads, -1))
    q = _apply_rotary_emb(q, cos, sin)
    k = _apply_rotary_emb(k, cos, sin)
    d = q.shape[-1]
    q = (q[0] * (1.0 / math.sqrt(d))).permute(1, 0, 2).contiguous()  # (heads, S, d)
    kt = k[0].permute(1, 2, 0).contiguous()  # (heads, d, S)
    v = v[0].permute(1, 0, 2).contiguous()  # (heads, S, d)
    S = q.shape[1]
    out = torch.empty(heads, S, d, dtype=q.dtype)
    if POOL:
        # one head and `rows` query rows a task, one BLAS thread each: the scores of a task stay in the core's
        # cache (bench: about twice the batched matmul at 16 threads, results equal bit for bit)
        def task(args):
            h, r0 = args
            s = torch.softmax(torch.mm(q[h, r0:r0 + rows], kt[h]), dim=-1)
            out[h, r0:r0 + rows] = torch.mm(s, v[h])

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with ThreadPoolExecutor(POOL) as pool:
                list(pool.map(task, [(h, r0) for h in range(heads) for r0 in range(0, S, rows)]))
        finally:
            torch.set_num_threads(threads)
    else:
        for h0 in range(0, heads, head_chunk):
            h1 = min(h0 + head_chunk, heads)
            for r0 in range(0, S, rows):
                r1 = min(r0 + rows, S)
                s = torch.softmax(torch.matmul(q[h0:h1, r0:r1], kt[h0:h1]), dim=-1)
                out[h0:h1, r0:r1] = torch.matmul(s, v[h0:h1])
                del s
    out = out.permute(1, 0, 2).reshape(1, S, heads * d)
    return attn.to_out[0](out)


def block_forward(block, h, temb, adaln_indices, cos, sin, heads, rows, head_chunk, silu):
    hidden = h.shape[-1]
    mod = block.adaln_proj.linear(torch.nn.functional.silu(temb) if silu else temb)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.view(-1, 6 * hidden).chunk(6, dim=-1)
    n = block.norm1(h) * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
    h = h + gate_msa.index_select(0, adaln_indices) * attention(block.attn, n, cos, sin, heads, rows, head_chunk)
    n = block.norm2(h) * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
    return h + gate_mlp.index_select(0, adaln_indices) * block.ff(n)


@torch.no_grad()
def forward(model, lay, video_rows, audio_rows, text_embeds, timestep, timestep_indices, *, table, curve_fn,
            rows=512, head_chunk=56, resume=None, tag=""):
    """`MiniMaxH3Transformer3DModel.forward` on the model's submodules; `table=None` runs the official timestep MLP."""
    heads = model.config.num_attention_heads
    cos, sin = model.rope(lay["position_ids"])
    video_embeds = model.proj_in(video_rows[None])
    audio_embeds = model.audio_proj_in(audio_rows[None])
    text = model.token_refiner(model.context_embedder(text_embeds))
    h = text.new_zeros((1, lay["position_ids"].shape[0], text.shape[-1]))
    h = h.index_copy(1, lay["text_indices"], text)
    h = h.index_copy(1, lay["video_indices"], video_embeds)
    h = h.index_copy(1, lay["audio_indices"], audio_embeds)
    if table is None:
        temb, silu = model.time_embedder(model.time_proj(timestep)), True
    else:
        temb, silu = curve_fn(table, timestep), False
    adaln_indices = timestep_indices * MODALITIES + lay["token_tags"]
    start = 0
    if resume is not None and resume.exists():
        saved = torch.load(resume)
        start, h = saved["block"], saved["h"]
        log(f"{tag} resumed after block {start}")
    # For a run cut into timed jobs (exabox, 30 minutes each): REF_CKPT_EVERY blocks between checkpoints (10),
    # REF_DEADLINE (epoch seconds) ends the run with exit 75 after a checkpoint when the next block would not fit.
    # For a cross-host check: REF_SUB=<block>:<file> keeps every 16th token of that block's output,
    # REF_STOP_AFTER=<block> ends the run there.
    every, deadline = int(os.environ.get("REF_CKPT_EVERY", "10")), float(os.environ.get("REF_DEADLINE", "0"))
    sub, stop = os.environ.get("REF_SUB", ""), int(os.environ.get("REF_STOP_AFTER", "0"))
    for index, block in enumerate(model.transformer_blocks):
        if index < start:
            continue
        t0 = time.time()
        h = block_forward(block, h, temb, adaln_indices, cos, sin, heads, rows, head_chunk, silu)
        took, n = time.time() - t0, index + 1
        log(f"{tag} block {n}/{len(model.transformer_blocks)} {took:.1f} s rms {h.pow(2).mean().sqrt():.4f}")
        if sub and int(sub.split(":", 1)[0]) == n:
            torch.save({"block": n, "sub": h[0, ::16].clone(), "shape": tuple(h.shape)}, sub.split(":", 1)[1])
        if stop == n:
            log(f"{tag} stopped after block {n} (REF_STOP_AFTER)")
            sys.exit(0)
        if resume is not None and n < len(model.transformer_blocks):
            late = deadline > 0 and time.time() + 1.5 * took + 30 > deadline
            if n % every == 0 or late:
                torch.save({"block": n, "h": h}, str(resume) + ".tmp")
                os.replace(str(resume) + ".tmp", resume)
            if late:
                log(f"{tag} out of time after block {n}: checkpoint kept")
                sys.exit(75)
    out = model.norm_out
    shift, scale = out.linear(torch.nn.functional.silu(temb) if silu else temb).chunk(2, dim=-1)
    h = out.norm(h) * (1.0 + scale[timestep_indices]) + shift[timestep_indices]
    video = model.proj_out(h).index_select(1, lay["video_indices"])
    audio = model.audio_proj_out(h).index_select(1, lay["audio_indices"])
    return video[0], audio[0]


def build_model(config, layers=None):
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel

    config = {k: v for k, v in config.items() if not k.startswith("_")}
    config["patch_size"] = tuple(config["patch_size"])
    if layers is not None:
        config["num_layers"] = layers
    reset = torch.nn.Linear.reset_parameters
    torch.nn.Linear.reset_parameters = lambda self: None  # the weights are loaded or filled by the caller
    try:
        model = MiniMaxH3Transformer3DModel(**config)
    finally:
        torch.nn.Linear.reset_parameters = reset
    return model.float().eval()


def layout_dict(parts):
    position_ids, token_tags, video_indices, audio_indices, text_indices, num_cond, num_cond_audio = parts
    assert num_cond == 0 and num_cond_audio == 0
    return dict(position_ids=position_ids, token_tags=token_tags, video_indices=video_indices,
                audio_indices=audio_indices, text_indices=text_indices)


# ---------------------------------------------------------------- commands


def cmd_selftest(a):
    """The mirror against the official forward, small random model, official timestep MLP and SiLU."""
    _, comfy = tree_modules(a.tree)
    torch.manual_seed(0)
    config = json.loads(Path(a.models, "transformer/config.json").read_text())
    config.update(num_attention_heads=3, hidden_size=96, num_layers=3, ffn_dim=160, text_dim=40,
                  time_embed_hidden_dim=64, time_embed_dim=48)
    model = build_model(config)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.3 if p.ndim > 1 else 0.1)
        if p.ndim == 1 and "norm" in "".join(n for n, q in model.named_parameters() if q is p):
            p.data.add_(1.0)
    s = dict(F=4, H=6, W=8, A=7)
    patch = config["patch_size"]
    text_tags = torch.full((9,), TEXT_TAG, dtype=torch.long)
    lay = layout_dict(official_layout(text_tags, s, tuple(patch)))
    nv, na = lay["video_indices"].numel(), lay["audio_indices"].numel()
    video, audio, text = torch.randn(nv, 96), torch.randn(na, 32), torch.randn(1, 9, 40)
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep

    ts, ti = MiniMaxH3SetTimestepsStep.build_row_timesteps(
        lay["video_indices"], lay["audio_indices"], 0, 0, 9, 0.2, 0.5, 0.2, 1.0)
    with torch.no_grad():
        want_v, want_a = model(hidden_states=video[None], audio_hidden_states=audio[None],
                               encoder_hidden_states=text, timestep=ts, timestep_indices=ti, return_dict=False, **lay)
    global POOL
    for rows, head_chunk, POOL in ((5, 2, 0), (512, 56, 0), (4, 56, 3)):
        got_v, got_a = forward(model, lay, video, audio, text, ts, ti, table=None, curve_fn=None,
                               rows=rows, head_chunk=head_chunk)
        ev = (got_v - want_v[0]).abs().max().item() / want_v.abs().max().item()
        ea = (got_a - want_a[0]).abs().max().item() / want_a.abs().max().item()
        log(f"selftest rows={rows} head_chunk={head_chunk} pool={POOL}: max rel err video {ev:.2e} audio {ea:.2e}")
        assert ev < 1e-4 and ea < 1e-4
    table = torch.randn(1025, 8)
    c = comfy.adaln_curve_embedding(table, torch.tensor([0.0, 0.2, 1.0]))
    assert torch.allclose(c[0], table[0]) and torch.allclose(c[2], table[1024])
    assert torch.allclose(c[1], torch.lerp(table[204], table[205], torch.tensor(0.8)), atol=1e-5)
    log("selftest ok")


def cmd_time(a):
    """Seconds of one block at the request's shape (random weights and inputs: timing only)."""
    torch.set_num_threads(a.threads)
    config = json.loads(Path(a.models, "transformer/config.json").read_text())
    config["time_embed_dim"] = 8
    model = build_model(config, layers=1)
    for p in model.parameters():
        p.data.normal_(std=0.02)
    s = shapes(a.frames)
    text_tags = torch.full((a.text_tokens,), TEXT_TAG, dtype=torch.long)
    lay = layout_dict(official_layout(text_tags, s, tuple(config["patch_size"])))
    S = lay["position_ids"].shape[0]
    log(f"frames {a.frames}: latent {s['F']}x{s['H']}x{s['W']}, audio {s['A']}, sequence {S}, threads {a.threads}")
    h = torch.randn(1, S, config["hidden_size"])
    temb = torch.randn(2, 8)
    adaln = torch.zeros(S, dtype=torch.long)
    cos, sin = model.rope(lay["position_ids"])
    block = model.transformer_blocks[0]
    with torch.no_grad():
        for rows, head_chunk in [tuple(int(x) for x in v.split(":")) for v in a.variants.split(",")]:
            t0 = time.time()
            n = block.norm1(h)
            t1 = time.time()
            if a.max_rows:
                heads = config["num_attention_heads"]
                # a slice of the query rows, scaled up
                saved = attention.__defaults__
                o = _attention_rows(block.attn, n, cos, sin, heads, rows, head_chunk, a.max_rows)
                t2 = time.time()
                att = (t2 - t1)
                log(f"rows={rows} head_chunk={head_chunk}: attention on {a.max_rows} of {S} rows {att:.1f} s "
                    f"-> about {o:.0f} s a block for attention")
            else:
                attention(block.attn, n, cos, sin, config["num_attention_heads"], rows, head_chunk)
                t2 = time.time()
                log(f"rows={rows} head_chunk={head_chunk}: attention {t2 - t1:.1f} s")
            t3 = time.time()
            block.ff(block.norm2(h))
            log(f"feed-forward {time.time() - t3:.1f} s; norm {t1 - t0:.1f} s")


def _attention_rows(attn, n, cos, sin, heads, rows, head_chunk, max_rows):
    """Timing only: projections for all rows, the score/softmax/value part for the first `max_rows` rows."""
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

    t0 = time.time()
    q = _apply_rotary_emb(attn.norm_q(attn.to_q(n).unflatten(-1, (heads, -1))), cos, sin)
    k = _apply_rotary_emb(attn.norm_k(attn.to_k(n).unflatten(-1, (heads, -1))), cos, sin)
    v = attn.to_v(n).unflatten(-1, (heads, -1))
    d = q.shape[-1]
    q = (q[0] * (1.0 / math.sqrt(d))).permute(1, 0, 2).contiguous()
    kt = k[0].permute(1, 2, 0).contiguous()
    v = v[0].permute(1, 0, 2).contiguous()
    S = q.shape[1]
    out = torch.empty(heads, S, d)
    t1 = time.time()
    for h0 in range(0, heads, head_chunk):
        h1 = min(h0 + head_chunk, heads)
        for r0 in range(0, max_rows, rows):
            r1 = min(r0 + rows, max_rows)
            s = torch.softmax(torch.matmul(q[h0:h1, r0:r1], kt[h0:h1]), dim=-1)
            out[h0:h1, r0:r1] = torch.matmul(s, v[h0:h1])
    t2 = time.time()
    attn.to_out[0](out.permute(1, 0, 2).reshape(1, S, heads * d))
    t3 = time.time()
    return (t1 - t0) + (t2 - t1) * S / max_rows + (t3 - t2)


def read_prompt(a):
    if a.prompt_json:
        cases = {c["seed"]: c for c in json.loads(Path(a.prompt_json).read_text())}
        return cases[a.seed]["video_prompt"]
    return Path(a.prompt_file).read_text().strip()


def cmd_encode(a):
    """Prompt embeddings from the released Qwen3-VL conditioner in fp32, as the official `get_qwen3vl_prompt_embeds`."""
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    torch.set_num_threads(a.threads)
    prompt = read_prompt(a)
    tokenizer = AutoTokenizer.from_pretrained(str(Path(a.models, "tokenizer")))
    input_ids = torch.tensor([tokenizer(prompt, add_special_tokens=False)["input_ids"]], dtype=torch.long)
    log(f"prompt: {input_ids.shape[1]} tokens; loading the text encoder as fp32")
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        str(Path(a.models, "text_encoder")), dtype=torch.float32
    ).model.eval()
    with torch.no_grad():
        out = encoder(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                      mm_token_type_ids=torch.zeros_like(input_ids), use_cache=False, output_hidden_states=True)
    embeds = out.hidden_states[50].float()
    torch.save({"prompt_embeds": embeds, "input_ids": input_ids, "prompt": prompt, "encoder": "torch fp32 Qwen3-VL"},
               a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    log(f"saved {a.out}: {tuple(embeds.shape)} rms {embeds.pow(2).mean().sqrt():.4f}")


def draw_noise(packing, seed, s, channels, audio_channels, patch):
    """The device pipeline's `draw_request_latents` for a text request: video first, then audio, one generator."""
    generator = torch.Generator().manual_seed(seed)
    video = torch.randn((1, channels, s["F"], s["H"], s["W"]), generator=generator, dtype=torch.float32)
    video_rows = packing.patchify_video_latents(video, patch)
    audio_rows = torch.randn((s["A"] * AUDIO_CHANNELS, audio_channels), generator=generator, dtype=torch.float32)
    return video_rows, audio_rows


def cmd_run(a):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep
    from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
    from safetensors.torch import load_file

    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    packing, comfy = tree_modules(a.tree)
    config = json.loads(Path(a.models, "transformer/config.json").read_text())
    patch = tuple(config["patch_size"])
    s = shapes(a.frames)

    saved = torch.load(a.embeds)
    text_embeds = saved["prompt_embeds"].float()
    if text_embeds.ndim == 2:
        text_embeds = text_embeds[None]
    num_text = text_embeds.shape[1]
    text_tags = torch.full((num_text,), TEXT_TAG, dtype=torch.long)
    lay = layout_dict(official_layout(text_tags, s, patch))
    repo = packing.build_packed_sequence(text_tags, s["F"], s["H"], s["W"], s["A"], patch)
    assert torch.equal(repo.token_tags, lay["token_tags"]) and torch.equal(repo.video_indices, lay["video_indices"])
    assert torch.equal(repo.audio_indices, lay["audio_indices"]) and torch.equal(repo.text_indices, lay["text_indices"])
    pos_gap = (repo.position_ids.double() - lay["position_ids"].double()).abs().max().item()
    log(f"layout: sequence {lay['position_ids'].shape[0]} ({num_text} text, {lay['audio_indices'].numel()} audio, "
        f"{lay['video_indices'].numel()} video); official vs repo position ids max gap {pos_gap:.2e}")

    video_rows, audio_rows = draw_noise(packing, a.seed, s, config["in_channels"], config["audio_in_channels"], patch)
    if a.noise:
        dev = torch.load(a.noise)
        gv = (dev["video_rows"].float() - video_rows).abs().max().item()
        ga = (dev["audio_rows"].float() - audio_rows).abs().max().item()
        log(f"starting noise: device dump against seed {a.seed} drawn here, max gap video {gv:.2e} audio {ga:.2e}")
        video_rows, audio_rows = dev["video_rows"].float().clone(), dev["audio_rows"].float().clone()

    scheduler, audio_scheduler = MiniMaxH3Scheduler(shift=a.shift), MiniMaxH3Scheduler(shift=a.audio_shift)
    scheduler.set_timesteps(a.steps)
    audio_scheduler.set_timesteps(a.steps)
    log(f"video sigmas {scheduler.sigmas.tolist()} audio sigmas {audio_scheduler.sigmas.tolist()}")
    torch.save({"video_rows": video_rows, "audio_rows": audio_rows, "sigmas": scheduler.sigmas,
                "audio_sigmas": audio_scheduler.sigmas, "shapes": s, "seed": a.seed, "frames": a.frames,
                **{k: v for k, v in lay.items()}}, out / "start.pt")

    first = 0
    if a.from_step:
        state = torch.load(a.state)
        video_rows, audio_rows = state["video_rows"].float().clone(), state["audio_rows"].float().clone()
        first = a.from_step - 1
        log(f"teacher-forced: forward {a.from_step} starts from {a.state}")
    else:
        for i in range(len(scheduler.timesteps), 0, -1):
            if (out / f"fwd{i}.pt").exists():
                done = torch.load(out / f"fwd{i}.pt")
                video_rows, audio_rows, first = done["video_rows"], done["audio_rows"], i
                log(f"resumed after forward {i}")
                break
    last = first + 1 if a.only_step else len(scheduler.timesteps)
    if first >= last:
        log("nothing left to run")
        return

    log(f"loading {a.ckpt} as fp32")
    t0 = time.time()
    state = load_file(a.ckpt)
    table = state["adaln_t_table"].float()
    state = comfy.convert_comfy_state_dict(state)
    state.pop("adaln_t_table", None)
    state = {k: v.float() for k, v in state.items()}
    config["time_embed_dim"] = table.shape[1]
    model = build_model(config)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    del state
    bad = [k for k in missing if not k.startswith("time_embedder.")]
    assert not bad and not unexpected, f"missing {bad[:5]} unexpected {list(unexpected)[:5]}"
    assert all(p.dtype == torch.float32 for p in model.parameters())
    log(f"loaded in {time.time() - t0:.0f} s; missing only the timestep MLP ({len(missing)} keys), unexpected none")

    for i in range(first, last):
        t, ta = scheduler.timesteps[i], audio_scheduler.timesteps[i]
        ts, ti = MiniMaxH3SetTimestepsStep.build_row_timesteps(
            lay["video_indices"], lay["audio_indices"], 0, 0, num_text, float(t), float(ta), float(t), 1.0)
        t0 = time.time()
        tag = f"forward {i + 1}"
        resume = out / (f"blk_f{i + 1}.pt" if not a.from_step else f"blk_tf{i + 1}.pt")
        if i == 0 and a.first_from:
            # forward 1 sees the same noise, embeddings and timestep 0 whatever the step count: take its velocity
            other, begin = torch.load(Path(a.first_from) / "fwd1.pt"), torch.load(Path(a.first_from) / "start.pt")
            assert torch.equal(begin["video_rows"], video_rows) and torch.equal(begin["audio_rows"], audio_rows)
            assert other["t"] == float(t) and other["t_audio"] == float(ta), (other["t"], float(t))
            v, au = other["video_velocity"], other["audio_velocity"]
            log(f"{tag}: velocity taken from {a.first_from}")
        else:
            v, au = forward(model, lay, video_rows, audio_rows, text_embeds, ts, ti, table=table,
                            curve_fn=comfy.adaln_curve_embedding, rows=a.rows, head_chunk=a.head_chunk,
                            resume=resume, tag=tag)
        scheduler._step_index = None
        audio_scheduler._step_index = None
        video_rows = scheduler.step(v.float(), t, video_rows, return_dict=False)[0]
        audio_rows = audio_scheduler.step(au.float(), ta, audio_rows, return_dict=False)[0]
        name = f"fwd{i + 1}.pt" if not a.from_step else f"tf{i + 1}.pt"
        torch.save({"video_rows": video_rows, "audio_rows": audio_rows, "video_velocity": v, "audio_velocity": au,
                    "timesteps": ts, "t": float(t), "t_audio": float(ta)}, str(out / name) + ".tmp")
        os.replace(str(out / name) + ".tmp", out / name)
        resume.unlink(missing_ok=True)
        log(f"{tag} done in {time.time() - t0:.0f} s: t {float(t):.5f} audio t {float(ta):.5f} -> {name}")
    log("run done")


def cmd_decode(a):
    """Rows to frames and sound with the official VAEs in fp32 (plain decode), as the official decode blocks."""
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio

    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{a.name}.defer").exists():  # run 3812: the driver's step F is put off until the forwards are done
        log(f"decode {a.name}: put off by {out / (a.name + '.defer')}")
        sys.exit(3)
    packing, _ = tree_modules(a.tree)
    s = shapes(a.frames)
    rows = torch.load(a.rows)
    video_rows, audio_rows = rows["video_rows"].float(), rows["audio_rows"].float()
    config = json.loads(Path(a.models, "transformer/config.json").read_text())
    patch = tuple(config["patch_size"])
    if not a.no_audio:
        audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(str(Path(a.models, "audio_vae")),
                                                                torch_dtype=torch.float32).eval()
        lat = packing.unpack_audio_tokens(audio_rows, s["A"])
        mean = torch.tensor(audio_vae.config.latents_mean).view(1, -1, 1)
        std = torch.tensor(audio_vae.config.latents_std).view(1, -1, 1)
        with torch.no_grad():
            wave = audio_vae.decode(lat * std + mean, return_dict=False)[0].float().permute(1, 0, 2)
        np.save(out / f"{a.name}.audio.npy", wave[0].cpu().numpy())
        log(f"audio {tuple(wave.shape)} -> {a.name}.audio.npy")
    vae = AutoencoderKLMiniMaxH3.from_pretrained(str(Path(a.models, "vae")), torch_dtype=torch.float32).eval()
    lat = packing.unpatchify_video_tokens(video_rows, s["F"], s["H"], s["W"], config["in_channels"], patch)
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    t0 = time.time()
    with torch.no_grad():
        video = vae.decode(lat * std + mean, return_dict=False)[0]
    pm = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1)
    ps = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1)
    video = (video.float() * ps + pm).clamp(0, 1)
    frames = (video[0].permute(1, 2, 3, 0) * 255.0).round().to(torch.uint8).numpy()  # (F, H, W, 3)
    np.save(out / f"{a.name}.rgb.npy", frames)
    log(f"video {frames.shape} decoded in {time.time() - t0:.0f} s -> {a.name}.rgb.npy")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["selftest", "time", "encode", "run", "decode"])
    p.add_argument("--pr", required=True)
    p.add_argument("--tree", required=True)
    p.add_argument("--models", default="/home/smarton/models/minimax-h3")
    p.add_argument("--ckpt")
    p.add_argument("--embeds")
    p.add_argument("--noise")
    p.add_argument("--prompt-json")
    p.add_argument("--prompt-file")
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--frames", type=int, default=107)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--shift", type=float, default=12.0)
    p.add_argument("--audio-shift", type=float, default=3.0)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--pool", type=int, default=16)
    p.add_argument("--first-from", help="run: folder of a finished run whose forward 1 is this run's too")
    p.add_argument("--head-chunk", type=int, default=56)
    p.add_argument("--variants", default="512:56")
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--text-tokens", type=int, default=90)
    p.add_argument("--from-step", type=int, default=0)
    p.add_argument("--state")
    p.add_argument("--only-step", action="store_true")
    p.add_argument("--rows-file", dest="rows_file")
    p.add_argument("--name", default="ref")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--out")
    a = p.parse_args()
    global POOL
    POOL = a.pool
    if a.cmd == "decode":
        a.rows, a.rows_file = a.rows_file, None
    sys.path.insert(0, str(Path(a.pr) / "src"))
    {"selftest": cmd_selftest, "time": cmd_time, "encode": cmd_encode, "run": cmd_run, "decode": cmd_decode}[a.cmd](a)


if __name__ == "__main__":
    main()
