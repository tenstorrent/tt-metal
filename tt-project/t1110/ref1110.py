#!/usr/bin/env python3
"""t1110: the start-frame recipe (fl2va, first frame only) as an fp32 PyTorch reference on the CPU.

What it is: tt-project/t1029/ref1029.py (the official diffusers MiniMax-H3 modules of PR 14355 with a checkpoint
loaded as fp32, exact attention on every forward; its header lists its three departures) with, added here, what a
start-frame job needs, each piece the official block's own code or call:
  encode  the official fl2va presentation ('<Picture 1>: ' label, a vision block, the prompt verbatim) through the
          released Qwen3-VL in fp32 (`get_qwen3vl_prompt_embeds`, hidden_states[50])
  run     the start frame through the fp32 torch VAE (`encode_vae_condition`, encode seed 42), noised to t = 0.999
          (`scale_noise`), the official layout with keyframe_anchors=('first',), the start noise off one generator
          in the official order (condition, video, sound), the condition rows held at max(t, 0.999) and never
          stepped, Euler steps x + (sigma - sigma_next) v on the target rows (the arithmetic of our scheduler.py's
          step_coefficient, which the device applies), video shift 12 and sound shift 3
  decode  rows (the reference's or the device's) through the fp32 torch VAE to frames
  mp4     frames (rgb from decode, or the device's yuv420p) to the export every measure reads
  time    seconds of one block at a length and size (random weights)
  x0      the clean-clip prediction of one forward from the rows before and after it (a preview of where the run goes:
          `run --stop-after K` ends a stage after forward K, a later `run` resumes there)
The size is settable (ref1029's is fixed). `--dev PREFIX` names the device job's dumps of the same cell
(PREFIX.presentation.pt, .prompt.pt, .cond.pt, .noise.pt): each stage logs its gap to them, and `run` takes the
device's start noise when its own draw is not bit-equal.

    ref1110.py time   --pr P --tree T --frames 243 --height 256 --width 448 --text-tokens 400
    ref1110.py encode --pr P --tree T --prompt-file F --key KEY.png [--dev PREFIX] --out embeds.pt
    ref1110.py run    --pr P --tree T --ckpt F --embeds embeds.pt --key KEY.png --frames N --height H --width W
                      [--dev PREFIX] --out DIR
    ref1110.py decode --pr P --tree T --rows-file DIR/final.pt|PREFIX.rows.pt --frames N --height H --width W --out x.rgb.npy
    ref1110.py x0     --pr P --tree T --a DIR/start.pt --b DIR/fwd1.pt --i 1 --out DIR/x0_f1.pt
    ref1110.py mp4    --pr P --tree T (--rgb x.rgb.npy | --yuv x.yuv --frames N --height H --width W) --out clip.mp4
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
FIRST = [1.0, 0.988235, 0.972973, 0.952381, 0.923077, 0.878049, 0.8, 0.631579, 0.0]  # 8 forwards, video shift 12
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
NOISE_AUG, ENCODE_SEED = 0.999, 42  # the official components' keyframe_noise_aug and keyframe_encode_seed
PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# the export of the spec, from lossless frames
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv", "-threads", "4", "-an"]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


r = load("ref1029", str(HERE.parent / "t1029" / "ref1029.py"))


def save(obj, path):
    torch.save(obj, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def flat(x):
    """A dump item (a tensor, or a list of them: one per keyframe) as one flat tensor."""
    if isinstance(x, (list, tuple)):
        return torch.cat([flat(y) for y in x])
    return torch.as_tensor(x).detach().flatten()


def gap(name, mine, theirs):
    """One log line: how far a reference tensor is from the device job's dump of the same thing."""
    mine, theirs = flat(mine).float(), flat(theirs).float()
    if mine.numel() != theirs.numel():
        r.log(f"gap {name}: sizes differ, reference {mine.numel()} device {theirs.numel()}")
        return None
    diff = (mine - theirs).abs()
    pcc = torch.corrcoef(torch.stack([mine.double(), theirs.double()]))[0, 1].item() if mine.numel() > 1 else 1.0
    r.log(f"gap {name}: max abs {diff.max().item():.3e} mean abs {diff.mean().item():.3e} pcc {pcc:.6f} "
          f"(reference rms {mine.pow(2).mean().sqrt().item():.4f}, device rms {theirs.pow(2).mean().sqrt().item():.4f})")
    return diff.max().item()


def dev(a, kind):
    if not a.dev:
        return None
    path = Path(f"{a.dev}.{kind}.pt")
    if not path.exists():
        r.log(f"no device dump {path}")
        return None
    return torch.load(path)


def cmd_time(a):
    a.max_rows = 0
    a.text_tokens += (a.height // 32) * (a.width // 32)  # the start frame's condition rows ride along
    r.cmd_time(a)


def cmd_encode(a):
    import numpy as np
    from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds
    from PIL import Image
    from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

    torch.set_num_threads(a.threads)
    prompt = Path(a.prompt_file).read_text()  # as the device job reads it: not stripped
    key = Image.open(a.key).convert("RGB")
    assert key.size == (a.width, a.height), key.size
    if a.source:  # the official resize block: the first keyframe stretched onto the canvas with LANCZOS
        own = Image.open(a.source).convert("RGB").resize((a.width, a.height), Image.LANCZOS)
        d = np.abs(np.asarray(own).astype(np.int16) - np.asarray(key).astype(np.int16))
        r.log(f"start frame: the device's prepared keyframe against the official resize of the source: "
              f"max {int(d.max())} mean {float(d.mean()):.4f} of 255 (the reference takes the device's)")
    tokenizer = AutoTokenizer.from_pretrained(str(Path(a.models, "tokenizer")))
    processor = AutoProcessor.from_pretrained(str(Path(a.models, "processor")))
    vision = processor.image_processor(images=[key], return_tensors="pt")
    grid = vision["image_grid_thw"]
    vision_inputs = {"pixel_values": vision["pixel_values"], "image_grid_thw": grid}
    merge = processor.image_processor.merge_size ** 2
    num_image_tokens = int(grid[0].prod()) // merge
    label_ids = tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
    vision_ids = ([tokenizer.convert_tokens_to_ids("<|vision_start|>")]
                  + [tokenizer.convert_tokens_to_ids("<|image_pad|>")] * num_image_tokens
                  + [tokenizer.convert_tokens_to_ids("<|vision_end|>")])
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    token_ids = label_ids + vision_ids + prompt_ids
    token_tags = [r.TEXT_TAG] * len(label_ids) + [r.VIDEO_TAG] * len(vision_ids) + [r.TEXT_TAG] * len(prompt_ids)
    r.log(f"presentation: {len(token_ids)} tokens ({len(label_ids)} label, {len(vision_ids)} vision block, "
          f"{len(prompt_ids)} prompt), vision grid {grid.tolist()}")
    theirs = dev(a, "presentation")
    if theirs is not None:  # the device's _build_presentation: input ids, tags, mm token types, pixel values, grid
        their_ids, their_tags, _, their_pixels, their_grid = theirs
        same = flat(their_ids).long().tolist() == token_ids
        tags = flat(their_tags).long().tolist() == token_tags
        r.log(f"device presentation: token ids {'equal' if same else 'DIFFER'}, tags {'equal' if tags else 'DIFFER'}, "
              f"grid {flat(their_grid).long().tolist()}")
        gap("vision pixel values", vision["pixel_values"], their_pixels)
        assert same and tags, "the device job presented other tokens: not the same request"
    r.log("loading the text encoder as fp32")
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(str(Path(a.models, "text_encoder")),
                                                              dtype=torch.float32).eval()
    t0 = time.time()
    with torch.no_grad():
        embeds = get_qwen3vl_prompt_embeds(encoder, processor, token_ids, vision_inputs, text_encoder_layer=50,
                                           device=torch.device("cpu"), dtype=torch.float32)
    r.log(f"encoded in {time.time() - t0:.0f} s: {tuple(embeds.shape)} rms {embeds.pow(2).mean().sqrt():.4f}")
    theirs = dev(a, "prompt")
    if theirs is not None:
        gap("prompt embeds (device bf16 text encoder and vision tower against fp32)", embeds, theirs["embeds"])
    save({"prompt_embeds": embeds, "token_tags": torch.tensor(token_tags, dtype=torch.long),
          "input_ids": torch.tensor([token_ids]), "grid_thw": grid, "encoder": "torch fp32 Qwen3-VL, official fl2va"},
         a.out)
    r.log(f"saved {a.out}")


def cmd_run(a):
    import numpy as np
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep, MiniMaxH3SetTimestepsStep
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from PIL import Image
    from safetensors.torch import load_file

    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    packing, comfy = r.tree_modules(a.tree)
    sched = r.load_by_path("t1110_scheduler", f"{a.tree}/models/tt_dit/pipelines/minimax_h3/scheduler.py")
    config = json.loads(Path(a.models, "transformer/config.json").read_text())
    patch = tuple(config["patch_size"])
    s = r.shapes(a.frames)
    emb = torch.load(a.embeds)
    text_embeds, text_tags = emb["prompt_embeds"].float(), emb["token_tags"]
    if text_embeds.ndim == 2:
        text_embeds = text_embeds[None]
    num_text = text_embeds.shape[1]
    parts = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        text_tags, s["F"], s["H"], s["W"], s["A"], patch, r.AUDIO_CHANNELS, r.AUDIO_TAG, r.VIDEO_TAG,
        keyframe_anchors=("first",))
    position_ids, token_tags, video_indices, audio_indices, text_indices, ncond, ncond_audio = parts
    assert ncond == (s["H"] // patch[1]) * (s["W"] // patch[2]) and ncond_audio == 0, (ncond, ncond_audio)
    lay = dict(position_ids=position_ids, token_tags=token_tags, video_indices=video_indices,
               audio_indices=audio_indices, text_indices=text_indices)
    r.log(f"size {a.width}x{a.height}, {a.frames} frames: latent {s}, sequence {position_ids.shape[0]} "
          f"({num_text} text, {ncond} start-frame rows, {audio_indices.numel()} sound, "
          f"{video_indices.numel() - ncond} video rows)")

    # the start: the official order off one generator, condition noise first, then video, then sound
    if (out / "start.pt").exists():
        start = torch.load(out / "start.pt")
    else:
        vae = AutoencoderKLMiniMaxH3.from_pretrained(str(Path(a.models, "vae")), torch_dtype=torch.float32).eval()
        key = Image.open(a.key).convert("RGB")
        assert key.size == (a.width, a.height), key.size
        pixels = torch.from_numpy(np.array(key)).permute(2, 0, 1)[None, :, None]
        with torch.no_grad():
            cond = encode_vae_condition(vae, pixels, PIXEL_MEAN, PIXEL_STD, ENCODE_SEED)
        del vae
        assert tuple(cond.shape[2:]) == (1, s["H"], s["W"]), cond.shape
        theirs = dev(a, "cond")
        if theirs is not None:
            gap("clean start-frame rows (device VAE encoder against the fp32 torch VAE)",
                packing.patchify_video_latents(cond, patch), theirs["clean_condition_rows"])
        generator = torch.Generator().manual_seed(a.seed)
        cond_noise = torch.randn(cond.shape, generator=generator, dtype=torch.float32)
        video = torch.randn((1, config["in_channels"], s["F"], s["H"], s["W"]), generator=generator, dtype=torch.float32)
        video_rows = packing.patchify_video_latents(video, patch)
        audio_rows = torch.randn((s["A"] * r.AUDIO_CHANNELS, config["audio_in_channels"]), generator=generator,
                                 dtype=torch.float32)
        cond_noise_rows = packing.patchify_video_latents(cond_noise, patch)
        noise_from = "the reference's own draw (seed, official order)"
        theirs = dev(a, "noise")
        if theirs is not None:
            # the device draws the condition noise in latent layout (not rows): compare it both ways
            their_cond = flat(theirs["condition"]).float()
            if their_cond.numel() == cond_noise.numel() and torch.equal(their_cond, cond_noise.flatten()):
                their_cond = cond_noise_rows.flatten()
            gaps = [gap("start noise, start-frame rows", cond_noise_rows, their_cond),
                    gap("start noise, video rows", video_rows, theirs["video"]),
                    gap("start noise, sound rows", audio_rows, theirs["audio"])]
            if any(g is None or g > 0 for g in gaps):
                assert all(g is not None for g in gaps[1:]), "the device's start noise has another shape"
                assert gaps[0] == 0, "the device's start-frame noise differs: its layout is not known here"
                video_rows = flat(theirs["video"]).float().reshape(video_rows.shape)
                audio_rows = flat(theirs["audio"]).float().reshape(audio_rows.shape)
                noise_from = "the device job's dump (the reference's own draw was not bit-equal)"
            else:
                noise_from = "the reference's own draw, bit-equal to the device job's"
        # scale_noise: x_t = t x_0 + (1 - t) noise; patchify only permutes, so mixing rows is the same arithmetic
        cond_rows = NOISE_AUG * packing.patchify_video_latents(cond, patch) + (1.0 - NOISE_AUG) * cond_noise_rows
        start = {"cond_rows": cond_rows, "video_rows": video_rows, "audio_rows": audio_rows, "noise_from": noise_from}
        save(start, out / "start.pt")
    r.log(f"start noise: {start['noise_from']}")
    cond_rows, video_rows, audio_rows = start["cond_rows"], start["video_rows"], start["audio_rows"]
    assert cond_rows.shape[0] == ncond and video_rows.shape[0] == video_indices.numel() - ncond

    vs, au_s = sched.MiniMaxH3Scheduler(shift=VIDEO_SHIFT), sched.MiniMaxH3Scheduler(shift=AUDIO_SHIFT)
    vs.set_timesteps(9)
    au_s.set_timesteps(9)
    if len(vs.sigmas) != 9:  # the argument counts forwards, not sigma points
        vs.set_timesteps(8)
        au_s.set_timesteps(8)
    got = [float(x) for x in vs.sigmas]
    assert len(got) == 9 and max(abs(x - y) for x, y in zip(got, FIRST)) < 2e-6, f"video sigmas {got}"
    n = len(vs.timesteps)
    r.log(f"sampler euler, {n} forwards; video sigmas {[round(x, 6) for x in got]} "
          f"sound sigmas {[round(float(x), 6) for x in au_s.sigmas]}")

    first = 0
    for i in range(n, 0, -1):
        if (out / f"fwd{i}.pt").exists():
            done = torch.load(out / f"fwd{i}.pt")
            video_rows, audio_rows, first = done["video_rows"], done["audio_rows"], i
            r.log(f"resumed after forward {i}")
            break
    stop = min(n, a.stop_after)  # a stage: the forwards up to this one; a later call resumes after it
    if first < stop:
        r.log(f"loading {a.ckpt} as fp32")
        t0 = time.time()
        state = load_file(a.ckpt)
        table = state["adaln_t_table"].float()
        state = comfy.convert_comfy_state_dict(state)
        state.pop("adaln_t_table", None)
        state = {k: v.float() for k, v in state.items()}
        config["time_embed_dim"] = table.shape[1]
        model = r.build_model(config)
        missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
        del state
        bad = [k for k in missing if not k.startswith("time_embedder.")]
        assert not bad and not unexpected, f"missing {bad[:5]} unexpected {list(unexpected)[:5]}"
        r.log(f"loaded in {time.time() - t0:.0f} s")
    for i in range(first, stop):
        t, ta = float(vs.timesteps[i]), float(au_s.timesteps[i])
        ts, ti = MiniMaxH3SetTimestepsStep.build_row_timesteps(
            video_indices, audio_indices, ncond, 0, num_text, t, ta, max(t, NOISE_AUG), 1.0)
        t0 = time.time()
        v, au = r.forward(model, lay, torch.cat([cond_rows, video_rows]), audio_rows, text_embeds, ts, ti, table=table,
                          curve_fn=comfy.adaln_curve_embedding, rows=a.rows, head_chunk=a.head_chunk,
                          resume=out / f"blk_f{i + 1}.pt", tag=f"forward {i + 1}")
        video_rows = video_rows + vs.step_coefficient(i) * v[ncond:].float()  # the start-frame rows are never stepped
        audio_rows = audio_rows + au_s.step_coefficient(i) * au.float()
        save({"video_rows": video_rows, "audio_rows": audio_rows, "t": t, "t_audio": ta}, out / f"fwd{i + 1}.pt")
        (out / f"blk_f{i + 1}.pt").unlink(missing_ok=True)
        r.log(f"forward {i + 1} done in {time.time() - t0:.0f} s (wall, pauses included): t {t:.5f} sound t {ta:.5f} "
              f"video rows rms {video_rows.pow(2).mean().sqrt():.4f}")
    if stop < n:
        r.log(f"stage done: forwards up to {stop} of {n}")
        return
    save({"video_rows": video_rows, "audio_rows": audio_rows, "cond_rows": cond_rows}, out / "final.pt")
    r.log("run done")


def target_rows(path):
    """The target video rows (the start-frame rows left out) of a reference file, a device rows dump or a device
    per-forward dump."""
    saved = torch.load(path)
    if "video_rows" in saved:  # the reference's start.pt, fwd<i>.pt, final.pt
        return saved["video_rows"].float()
    if "raw" in saved:  # the device job's dump after a forward: the device's running latent, padded past the rows
        return saved["raw"].float().reshape(-1, int(saved["channels"]))[: int(saved["rows"])]
    if "rows" in saved:  # the device job's final rows, the start-frame rows first
        return saved["rows"].float().reshape(-1, saved["rows"].shape[-1])[int(saved["num_condition_video_rows"]):]
    return flat(saved["video"]).float()  # the device job's start noise (reshaped by the caller)


def cmd_x0(a):
    """The clean-clip prediction of forward --i: the Euler line through the rows before and after it, taken to sigma 0
    (x0 = x_i - sigma_i (x_{i+1} - x_i) / (sigma_{i+1} - sigma_i)). The last forward's is the final rows."""
    before, after = target_rows(a.a), target_rows(a.b)
    before = before.reshape(after.shape)
    i = a.i - 1
    x0 = before - FIRST[i] * (after - before) / (FIRST[i + 1] - FIRST[i])
    save({"video_rows": x0, "forward": a.i, "from": [a.a, a.b]}, a.out)
    r.log(f"forward {a.i}: clean-clip prediction (sigma {FIRST[i]:.6f} -> {FIRST[i + 1]:.6f}, the step taken to 0: "
          f"x {FIRST[i] / (FIRST[i] - FIRST[i + 1]):.1f}) rms {x0.pow(2).mean().sqrt():.4f} -> {a.out}")


def cmd_cmp(a):
    """Two runs of one cell after each forward both have (--a against --b; a side is a device cell's file prefix:
    <prefix>.noise.pt, <prefix>.fwd<k>.pt, or a reference folder: start.pt, fwd<k>.pt): PCC of the running rows, of the
    forward's step and of its clean-clip prediction, over the whole latent and over the top 45% band (where the sign and
    wall are) at latent frames 0/25/50/75/100%. --rows-file: a device job's final rows, set beside --a's last forward
    (the same render in another job). One JSON line a forward to --out."""
    packing, _ = r.tree_modules(a.tree)
    config = json.loads(Path(a.models, "transformer/config.json").read_text())
    s = r.shapes(a.frames)

    def lat(rows):
        return packing.unpatchify_video_tokens(rows, s["F"], s["H"], s["W"], config["in_channels"], tuple(config["patch_size"]))[0]

    def pcc(x, y):
        x, y = x.double().flatten() - x.double().mean(), y.double().flatten() - y.double().mean()
        return round(float((x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-30)), 5)

    def files(side, k):
        folder = os.path.isdir(side)
        return f"{side}/{'start' if k == 0 else f'fwd{k}'}.pt" if folder else f"{side}.{'noise' if k == 0 else f'fwd{k}'}.pt"

    one, two = [target_rows(files(a.a, 0))], [target_rows(files(a.b, 0))]
    one[0] = one[0].reshape(two[0].shape)
    top = slice(0, round(0.45 * s["H"]))
    lines = [{"a": a.a, "b": a.b, "pcc_start": pcc(one[0], two[0])}]
    for k in range(1, len(FIRST)):
        if not (os.path.exists(files(a.a, k)) and os.path.exists(files(a.b, k))):
            break
        one.append(target_rows(files(a.a, k)).reshape(two[0].shape))
        two.append(target_rows(files(a.b, k)).reshape(two[0].shape))
        i = k - 1
        x0 = [lat(x[i] - FIRST[i] * (x[k] - x[i]) / (FIRST[k] - FIRST[i])) for x in (one, two)]  # (C, F, H, W)
        lines.append({"forward": k, "sigma_after": FIRST[k], "pcc_rows": pcc(one[k], two[k]),
                      "pcc_step": pcc(one[k] - one[i], two[k] - two[i]), "pcc_x0": pcc(*x0),
                      "pcc_x0_top": pcc(x0[0][:, :, top], x0[1][:, :, top]),
                      "pcc_x0_bottom": pcc(x0[0][:, :, top.stop:], x0[1][:, :, top.stop:]),
                      "pcc_x0_top_at": {f"{q}%": pcc(x0[0][:, f, top], x0[1][:, f, top])
                                        for q in (0, 25, 50, 75, 100) for f in [round(q / 100 * (s["F"] - 1))]},
                      "rms_a_minus_b_rows": round(float((one[k] - two[k]).pow(2).mean().sqrt()), 5),
                      "rms_b_rows": round(float(two[k].pow(2).mean().sqrt()), 5)})
    assert len(lines) > 1, "no forward that both sides have"
    if a.rows_file:
        final = target_rows(a.rows_file).reshape(two[0].shape)
        lines.append({"a_last_forward": len(one) - 1, "final_rows": a.rows_file, "pcc": pcc(one[-1], final),
                      "max_abs_diff": float((one[-1] - final).abs().max()), "identical": bool(torch.equal(one[-1], final))})
    for row in lines:
        r.log(json.dumps(row))
    tmp = a.out + ".tmp"
    Path(tmp).write_text("".join(json.dumps(x) + "\n" for x in lines))
    os.replace(tmp, a.out)


def cmd_decode(a):
    """Target video rows through the fp32 torch VAE (plain decode) to (F, H, W, 3) uint8 frames."""
    import numpy as np
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3

    torch.set_num_threads(a.threads)
    packing, _ = r.tree_modules(a.tree)
    config = json.loads(Path(a.models, "transformer/config.json").read_text())
    s = r.shapes(a.frames)
    saved = torch.load(a.rows_file)
    if "rows" in saved:  # the device job's dump: all video rows, the start-frame rows first
        rows = saved["rows"].float().reshape(-1, saved["rows"].shape[-1])[int(saved["num_condition_video_rows"]):]
        assert (int(saved["F"]), int(saved["H"]), int(saved["W"])) == (s["F"], s["H"], s["W"]), (saved["F"], saved["H"], saved["W"])
    else:
        rows = saved["video_rows"].float()
    patch = tuple(config["patch_size"])
    want = s["F"] * (s["H"] // patch[1]) * (s["W"] // patch[2])
    assert rows.shape[0] >= want, (rows.shape, want)
    if rows.shape[0] > want:
        r.log(f"{rows.shape[0]} rows, {want} wanted: the rows past them (padding) are dropped")
        rows = rows[:want]
    vae = AutoencoderKLMiniMaxH3.from_pretrained(str(Path(a.models, "vae")), torch_dtype=torch.float32).eval()
    lat = packing.unpatchify_video_tokens(rows, s["F"], s["H"], s["W"], config["in_channels"], tuple(config["patch_size"]))
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    r.log(f"latent {tuple(lat.shape)} mean {lat.mean():.4f} std {lat.std():.4f}")
    t0 = time.time()
    with torch.no_grad():
        video = vae.decode(lat * std + mean, return_dict=False)[0]
    pm, ps = torch.tensor(PIXEL_MEAN).view(1, 3, 1, 1, 1), torch.tensor(PIXEL_STD).view(1, 3, 1, 1, 1)
    video = (video.float() * ps + pm).clamp(0, 1)
    frames = (video[0].permute(1, 2, 3, 0) * 255.0).round().to(torch.uint8).numpy()
    np.save(a.out + ".tmp.npy", frames)
    os.replace(a.out + ".tmp.npy", a.out)
    r.log(f"video {frames.shape} decoded in {time.time() - t0:.0f} s -> {a.out}")


def cmd_mp4(a):
    import numpy as np

    ff = ["/usr/bin/ffmpeg", "-v", "error", "-y", "-f", "rawvideo"]
    tmp = a.out + ".tmp.mp4"
    if a.rgb:
        frames = np.load(a.rgb)  # (F, H, W, 3) uint8
        f, h, w, _ = frames.shape
        subprocess.run([*ff, "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24", "-i", "-", *X264, tmp],
                       input=frames.tobytes(), check=True)
    else:  # the device VAE's frames: yuv420p planes, one frame after another
        f, h, w = a.frames, a.height, a.width
        assert os.path.getsize(a.yuv) == f * h * w * 3 // 2, (os.path.getsize(a.yuv), f, h, w)
        subprocess.run([*ff, "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "24", "-i", a.yuv, *X264, tmp], check=True)
    os.replace(tmp, a.out)
    r.log(f"{f} frames {w}x{h} at 24 fps -> {a.out} (x264 veryfast crf 17 yuv420p, the spec's x264 params, no sharpen, "
          f"from lossless frames)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["time", "encode", "run", "decode", "mp4", "x0", "cmp"])
    p.add_argument("--pr", required=True)
    p.add_argument("--tree", required=True)
    p.add_argument("--models", default="/home/smarton/models/minimax-h3")
    p.add_argument("--ckpt")
    p.add_argument("--embeds")
    p.add_argument("--prompt-file")
    p.add_argument("--key")
    p.add_argument("--source")
    p.add_argument("--dev")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--frames", type=int, default=243)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--width", type=int, default=1344)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--pool", type=int, default=4)
    p.add_argument("--head-chunk", type=int, default=56)
    p.add_argument("--variants", default="64:56")
    p.add_argument("--text-tokens", type=int, default=400)
    p.add_argument("--rows-file")
    p.add_argument("--rgb")
    p.add_argument("--yuv")
    p.add_argument("--out")
    p.add_argument("--stop-after", type=int, default=8)
    p.add_argument("--a")
    p.add_argument("--b")
    p.add_argument("--i", type=int)
    p.add_argument("--ref-dir")
    a = p.parse_args()
    assert a.threads <= 4 and a.pool <= 4, "at most 4 threads on blx04 (fasth3-cpu)"
    assert a.height % 32 == 0 and a.width % 32 == 0, (a.height, a.width)
    sys.path.insert(0, f"{a.pr}/src")
    r.HEIGHT, r.WIDTH, r.POOL = a.height, a.width, a.pool
    with torch.no_grad():
        {"time": cmd_time, "encode": cmd_encode, "run": cmd_run, "decode": cmd_decode, "mp4": cmd_mp4,
         "x0": cmd_x0, "cmp": cmd_cmp}[a.cmd](a)


if __name__ == "__main__":
    main()
