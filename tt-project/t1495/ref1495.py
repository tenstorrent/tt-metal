#!/usr/bin/env python3
"""Task 1495: the 10Eros-Max v1.0 card's two-pass start-picture workflow (H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json)
run with ComfyUI's own node code on CPU in fp32, in two arms from the same request and the same noise:
  --arm N  node 11 (MiniMaxH3ReferenceToVideo) with no reference connected: what our tree runs, and what tasks 1342
           and 1437 rendered
  --arm W  the workflow as the card ships it: the start picture (node 190's output, the centre crop to the final
           size) also goes to node 11 as ref_image_0, size mode "match", with the video VAE and the audio VAE
           connected and the first pass's width and height (workflow subgraph 'Starting-image two-pass generation',
           node 11's inputs; comfy_extras/nodes_minimax_h3.py:307-382). Its conditioning, with the reference rows,
           goes through both MiniMaxH3AddGuide nodes to both passes.
Defaults are the card's: lcm, BasicScheduler simple 8 steps at 896x512, the learned upscaler, linear_quadratic 3
steps at denoise 0.3 at 1344x768, shift 12 / 3, seed 43, 243 frames.
Not the card's, each with its reason: dense attention in fp32 on CPU (the card's BlockSparseAttention at 10% is
CUDA only); the unquantized files (the card's int8 / w4g128 / hybrid files need its CUDA kernels); no RTX video
super resolution and no film grain after the decode (they change every frame and are not part of the model).
--split-attn turns on ComfyUI's split attention: the same dense maths in slices sized by free memory (one unsliced
attention call over the second pass's 72,576 tokens would need about 1.2 TB in fp32).
--tokens-only (arm W) stops node 11 at its text-encoder call and prints what the tokenizer made of the reference.

A copy of task 1437's ref1437.py with those changes; its own text follows.

Task 1412: the 10Eros-Max card's two-pass workflow for the old Eros file (beta 7 fix 1, the file served as
h3-10eros: H3_Turbo_2Pass_ErosMax_b7_simple_v7.json) run with ComfyUI's own node code on CPU in fp32, from a start
picture. A copy of task 1342's ref1342.py with that workflow's sampler, schedulers and first-pass size.

What the workflow does, node by node, and what this file calls for it:
  MiniMaxH3ReferenceToVideo, no reference connected: text-only conditioning and the empty first-pass latent
  ImageResizeKJv2 (lanczos, centre crop) of the start picture to the final size
  MiniMaxH3AddGuide, frame 0, on the first-pass latent's size   -> first pass's conditioning
  MiniMaxH3AddGuide, frame 0, on the final size                 -> second pass's conditioning
  MiniMaxH3SigmaShift 12 / 3
  SamplerCustomAdvanced: er_sde, BasicScheduler sgm_uniform 8 steps, RandomNoise(seed)
  the learned latent upscaler (LBH node, "target dimensions", sharpness 1, align 32, chunked) on the first
           pass's video latent; the network code and its call are task 1094's copy (upscale1094.py, h3up_model.py)
  LTXVConcatAVLatent: the upscaled video with the first pass's audio
  SamplerCustomAdvanced: er_sde, BasicScheduler simple 3 steps at denoise 0.3, the same RandomNoise
  VAEDecode
Left out, each named in the answer: BlockSparseAttention vsa 10% (CUDA only; dense attention here), the quantized
files (the fp32 / bf16 / fp16 originals here), RTX Video Super Resolution x1.2 and the film grain after the decode.

Every forward is kept (p1-fwd-<n>.npy, p2-fwd-<n>.npy) with the hash of its input, so a rerun replays the forwards it
already has and computes only the next one. --max-forwards N ends the process with exit 7 before forward N+1 of this
process, so the run can go piece by piece through fasth3-cpu and other CPU work of the task can take a turn between.
"""
import argparse
import contextlib
import gc
import hashlib
import json
import os
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--comfy", required=True)
p.add_argument("--up-code", required=True, help="folder with upscale1094.py and h3up_model.py")
p.add_argument("--out", required=True)
p.add_argument("--unet")
p.add_argument("--te")
p.add_argument("--vae")
p.add_argument("--audio-vae")
p.add_argument("--up-weights")
p.add_argument("--prompt-file")
p.add_argument("--image")
p.add_argument("--seed", type=int, default=43)
p.add_argument("--width", type=int, default=1344)
p.add_argument("--height", type=int, default=768)
p.add_argument("--low-width", type=int, default=896)
p.add_argument("--low-height", type=int, default=512)
p.add_argument("--frames", type=int, default=243)
p.add_argument("--steps", type=int, default=8)
p.add_argument("--refine-steps", type=int, default=3)
p.add_argument("--refine-denoise", type=float, default=0.3)
p.add_argument("--shift-video", type=float, default=12.0)
p.add_argument("--shift-audio", type=float, default=3.0)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--max-forwards", type=int, default=0)
p.add_argument("--noise-only", action="store_true")
# task 1437: N forwards in one pass at full size (the served recipe); 0 = the card's two passes
p.add_argument("--one-pass", type=int, default=0)
p.add_argument("--sampler", default="lcm")
# the schedulers of the two passes (old Eros card: sgm_uniform then simple; ErosMax v1.0 card: simple then linear_quadratic)
p.add_argument("--p1-scheduler", default="simple")
p.add_argument("--p2-scheduler", default="linear_quadratic")
# a reference-picture job (serving's r2v shape): the picture goes to the authors' reference node at the final size and no
# start frame is set; needs --one-pass
p.add_argument("--ref-image")
# task 1495: the two arms of the card's two-pass start-picture workflow (see the top of the file)
p.add_argument("--arm", choices=("N", "W"), default="N")
p.add_argument("--split-attn", action="store_true")
p.add_argument("--tokens-only", action="store_true")
p.add_argument("--decode-p1", action="store_true", help="after pass 1, decode its small latent as it is to frames-p1/ (the interim read)")
a = p.parse_args()
assert not a.ref_image or a.one_pass, "--ref-image needs --one-pass"
assert a.arm == "N" or (a.image and not a.one_pass and not a.ref_image), "arm W is the two-pass start-picture workflow"
assert not a.tokens_only or a.arm == "W", "--tokens-only is for arm W"

sys.argv = [sys.argv[0], "--cpu", "--fp32-unet", "--fp32-vae", "--fp32-text-enc", "--disable-dynamic-vram"] + (
    ["--use-split-cross-attention"] if a.split_attn else [])
sys.path.insert(0, a.comfy)
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(a.threads)
import comfy.k_diffusion.sampling  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_custom_sampler as cs  # noqa: E402
import comfy_extras.nodes_lt as lt  # noqa: E402
import comfy_extras.nodes_minimax_h3 as h3  # noqa: E402

os.makedirs(a.out, exist_ok=True)
T0 = time.time()
SIZES = {"p1": (a.low_width, a.low_height), "p2": (a.width, a.height)}
STEPS = {"p1": a.steps, "p2": a.one_pass or a.refine_steps}


def path(name):
    return os.path.join(a.out, name)


def have(*names):
    return all(os.path.exists(path(n)) for n in names)


def mem():
    out = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmRSS", "VmHWM")):
            out[line.split(":")[0]] = int(line.split()[1]) / 1048576
    return f"process memory {out.get('VmRSS', 0):.1f} GB now, {out.get('VmHWM', 0):.1f} GB peak"


def say(text):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}Z +{time.time() - T0:6.0f}s] {text}", flush=True)


def sha(t):
    return hashlib.sha256(t.detach().contiguous().float().numpy().tobytes()).hexdigest()


def save(name, t):
    arr = t.detach().contiguous().float().numpy()
    with open(path(name + ".npy.part"), "wb") as f:
        np.save(f, arr)
    os.replace(path(name + ".npy.part"), path(name + ".npy"))
    return f"{name} {tuple(arr.shape)} sha256 {hashlib.sha256(arr.tobytes()).hexdigest()[:16]}"


def load(name):
    return torch.from_numpy(np.load(path(name + ".npy"), allow_pickle=False))


def save_json(name, obj):
    with open(path(name + ".part"), "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path(name + ".part"), path(name))


def save_own(name, obj):
    torch.save(obj, path(name + ".part"))
    os.replace(path(name + ".part"), path(name))


def load_own(name):
    # a file this script wrote itself (conditioning: tensors in lists and dicts)
    try:
        return torch.load(path(name), weights_only=True)
    except Exception as e:  # noqa: BLE001
        say(f"{name}: the safe loader refused it ({type(e).__name__}); it is this run's own file, read in full")
        return torch.load(path(name), weights_only=False)


def load_vae(file):
    sd, metadata = comfy.utils.load_torch_file(file, return_metadata=True)
    return comfy.sd.VAE(sd=sd, metadata=metadata)


def empty(tag):
    w, h = SIZES[tag]
    return h3.EmptyMiniMaxH3LatentAV.execute(w, h, a.frames).args[0]


def stage_noise():
    if have("noise.json"):
        return
    rec = {}
    for tag in ("p1", "p2"):
        latent = empty(tag)
        noise = cs.RandomNoise.execute(a.seed).args[0]
        start = noise.generate_noise(latent)
        video, audio = start.unbind()
        say(f"{tag} start noise: " + save(f"{tag}-noise-video", video) + "; " + save(f"{tag}-noise-audio", audio))
        packed, shapes = comfy.utils.pack_latents(list(start.unbind()))
        draw = comfy.k_diffusion.sampling.default_noise_sampler(packed, seed=a.seed)
        for i in range(STEPS[tag] - 1):
            parts = comfy.utils.unpack_latents(draw(None, None), shapes)
            say(f"{tag} step noise {i}: " + save(f"{tag}-stepnoise{i}-video", parts[0]) + "; " + save(f"{tag}-stepnoise{i}-audio", parts[1]))
        rec[tag] = {"size": SIZES[tag], "video": list(video.shape), "audio": list(audio.shape), "packed": list(packed.shape),
                    "noise_video_sha256": sha(video), "noise_audio_sha256": sha(audio), "step_noises": STEPS[tag] - 1}
    save_json("noise.json", {"seed": a.seed, "frames": a.frames, **rec})


def stage_text():
    if have("cond.pt"):
        return
    say("loading the text encoder")
    clip = comfy.sd.load_clip([a.te], clip_type=comfy.sd.CLIPType.MINIMAX)
    say("text encoder loaded; " + mem())
    prompt = open(a.prompt_file).read().strip()
    if a.ref_image:
        from PIL import Image

        img = torch.from_numpy(np.array(Image.open(a.ref_image).convert("RGB")).astype(np.float32) / 255.0)[None,]
        vae = load_vae(a.vae)
        cond, latent = h3.MiniMaxH3ReferenceToVideo.execute(clip, prompt, a.width, a.height, a.frames, "match", vae=vae,
                                                            ref_images={"ref_image_0": img}).args[:2]
        refs = cond[0][1]["minimax_refs"]
        assert len(refs) == 1 and refs[0]["kind"] == "image", [r.get("kind") for r in refs]
        say(f"reference picture {tuple(img.shape)} -> latent {refs[0]['latent_w']}x{refs[0]['latent_h']}: "
            + save("ref0-latent", refs[0]["latent"]))
        save_json("ref.json", {"picture": a.ref_image, "picture_sha256": hashlib.sha256(open(a.ref_image, "rb").read()).hexdigest(),
                               "picture_in": list(img.shape), "size_mode": "match", "latent_w": refs[0]["latent_w"],
                               "latent_h": refs[0]["latent_h"], "latent": list(refs[0]["latent"].shape),
                               "latent_sha256": sha(refs[0]["latent"])})
        del vae
    elif a.arm == "W":
        from PIL import Image

        w, h = SIZES["p1"]
        img = torch.from_numpy(np.array(Image.open(a.image).convert("RGB")).astype(np.float32) / 255.0)[None,]
        # node 190's output (the centre crop to the final size) is what the workflow connects to ref_image_0
        pic = h3._resize(img, a.width, a.height, "center")
        vae = load_vae(a.vae)
        if a.tokens_only:
            real_tokenize = clip.tokenize

            def tokenize_and_stop(text, **kw):
                tokens = real_tokenize(text, **kw)
                items = kw.get("minimax_ref_items") or []
                say("node 11 reached the tokenizer with %d reference item(s): %s" % (
                    len(items), [(i.get("type"), tuple(i["data"].shape)) for i in items]))
                for key, rows in tokens.items():
                    row = rows[0] if isinstance(rows, list) and rows else rows
                    kinds = {}
                    for t in (row if isinstance(row, list) else []):
                        first = t[0] if isinstance(t, tuple) else t
                        k = type(first).__name__ if not isinstance(first, dict) else "dict:" + str(first.get("type"))
                        kinds[k] = kinds.get(k, 0) + 1
                    say(f"tokens[{key!r}]: {len(row) if hasattr(row, '__len__') else '?'} entries, kinds {kinds}")
                say("REF1495 tokens ok")
                sys.stdout.flush()
                os._exit(0)

            clip.tokenize = tokenize_and_stop
        cond, latent = h3.MiniMaxH3ReferenceToVideo.execute(clip, prompt, w, h, a.frames, "match", vae=vae,
                                                            audio_vae=load_vae(a.audio_vae),
                                                            ref_images={"ref_image_0": pic}).args[:2]
        refs = cond[0][1]["minimax_refs"]
        assert len(refs) == 1 and refs[0]["kind"] == "image", [r.get("kind") for r in refs]
        say(f"arm W: reference picture {tuple(pic.shape)} -> latent {refs[0]['latent_w']}x{refs[0]['latent_h']}: "
            + save("ref0-latent", refs[0]["latent"]))
        save_json("ref.json", {"picture": a.image, "picture_sha256": hashlib.sha256(open(a.image, "rb").read()).hexdigest(),
                               "picture_in": list(pic.shape), "size_mode": "match", "latent_w": refs[0]["latent_w"],
                               "latent_h": refs[0]["latent_h"], "latent": list(refs[0]["latent"].shape),
                               "latent_sha256": sha(refs[0]["latent"])})
        del vae
    else:
        w, h = SIZES["p1"]
        cond, latent = h3.MiniMaxH3ReferenceToVideo.execute(clip, prompt, w, h, a.frames).args[:2]
    say(f"text encoded: cond {tuple(cond[0][0].shape)}, keys {sorted(cond[0][1])}; " + mem())
    say("cond: " + save("cond", cond[0][0]))
    save_own("cond.pt", cond)
    back = load_own("cond.pt")
    assert torch.equal(back[0][0], cond[0][0]), "cond.pt does not read back"
    save_json("text.json", {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "prompt_chars": len(prompt),
                            "cond": list(cond[0][0].shape), "latent_video": list(latent["samples"].unbind()[0].shape),
                            "latent_audio": list(latent["samples"].unbind()[1].shape)})
    del clip
    gc.collect()
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()


def stage_guides():
    if a.ref_image:
        # a reference-picture job has no start frame: the pass runs on the reference conditioning as it is
        if not have("cond-p2.pt", "guides.json"):
            cond = load_own("cond.pt")
            assert "minimax_refs" in cond[0][1] and "minimax_keyframes" not in cond[0][1]
            save_own("cond-p2.pt", cond)
            save_json("guides.json", {"start_frame": None, "reference": json.load(open(path("ref.json")))})
            say("no start frame: reference-picture job")
        return
    if have("cond-p1.pt", "cond-p2.pt", "guides.json"):
        return
    from PIL import Image

    cond = load_own("cond.pt")
    img = torch.from_numpy(np.array(Image.open(a.image).convert("RGB")).astype(np.float32) / 255.0)[None,]
    # node 190: lanczos with a centre crop to the final size
    pic = h3._resize(img, a.width, a.height, "center")
    Image.fromarray((pic[0].clamp(0, 1) * 255.0).round().byte().numpy()).save(path("start-picture.png"))
    say(f"start picture {tuple(img.shape)} -> {tuple(pic.shape)}, kept as start-picture.png")
    vae = load_vae(a.vae)
    rec = {"picture_in": list(img.shape), "picture": list(pic.shape)}
    for tag in ("p1", "p2"):
        t = time.time()
        pos = h3.MiniMaxH3AddGuide.execute(cond, empty(tag), 0, vae=vae, image=pic).args[0]
        kfs = pos[0][1]["minimax_keyframes"]
        assert len(kfs) == 1, len(kfs)
        assert ("minimax_refs" in pos[0][1]) == (a.arm == "W"), f"arm {a.arm}: reference rows {sorted(pos[0][1])}"
        say(f"{tag} guide at frame {kfs[0].get('resolved_frame_index')}: " + save(f"{tag}-keyframe0-latent", kfs[0]["latent"])
            + f" in {time.time() - t:.0f} s; " + mem())
        save_own(f"cond-{tag}.pt", pos)
        rec[tag] = {"frame": kfs[0].get("resolved_frame_index"), "latent": list(kfs[0]["latent"].shape),
                    "latent_sha256": sha(kfs[0]["latent"])}
    assert "minimax_keyframes" not in cond[0][1], "the text-only conditioning was changed in place"
    rec["arm"] = a.arm
    rec["reference"] = json.load(open(path("ref.json"))) if a.arm == "W" else None
    save_json("guides.json", rec)
    del vae
    gc.collect()


MODEL = [None]


def declare_heads(sd, meta):
    """The served old Eros file stacks 32 output heads per stream (a PDD head bank), but its `config`
    metadata does not say so, and that is the only place ComfyUI reads the head count from
    (comfy/model_detection.py). Declare the count the file's own contract names; ComfyUI's own code
    (comfy/ldm/minimax/model.py FinalLayer, _pdd_head) then uses the bank. A plain file is untouched."""
    meta = dict(meta or {})
    cfg = json.loads(meta.get("config") or "{}")
    tr = cfg.setdefault("transformer", {})
    rows_v = sd["final_layer.video_out.weight"].shape[0]
    rows_a = sd["final_layer.audio_out.weight"].shape[0]
    lat, alat = int(tr.get("latents_dim", 24)), int(tr.get("audio_latents_dim", 32))
    heads = rows_v // (4 * lat)
    if heads == 1 or "pdd_steps" in tr:
        say(f"output heads: {tr.get('pdd_steps', 1)} per stream as the file declares (video_out rows {rows_v})")
        return meta
    contract = json.loads(meta.get("source_inference_contract") or "{}")
    assert rows_v == heads * 4 * lat and rows_a == heads * alat, (rows_v, rows_a, heads)
    assert int(contract.get("pdd_steps", -1)) == heads, (heads, contract.get("pdd_steps"))
    assert "offset-from-head0" in meta.get("pdd_head_storage", ""), meta.get("pdd_head_storage")
    tr["pdd_steps"] = heads
    meta["config"] = json.dumps(cfg)
    say(f"output heads: {heads} per stream (video_out rows {rows_v}, audio_out rows {rows_a}); the file's config "
        f"metadata has no pdd_steps, declared {heads} from its source_inference_contract (pdd_steps "
        f"{contract.get('pdd_steps')}, pdd_step_indices {contract.get('pdd_step_indices')}, storage "
        f"{meta.get('pdd_head_storage')})")
    return meta


def log_heads():
    """Log which heads of the bank each forward uses (ComfyUI's own choice; the arithmetic is untouched)."""
    import comfy.ldm.minimax.model as mm

    own = mm._pdd_head

    def logged(head, h, grid, start, stop):
        say(f"pdd heads [{start}, {stop}) of {len(grid) - 1}, grid sigma {grid[start]:.5f} -> {grid[stop]:.5f}, "
            f"rows {head.weight.shape[0]}")
        return own(head, h, grid, start, stop)

    mm._pdd_head = logged


def model():
    if MODEL[0] is None:
        t = time.time()
        sd, meta = comfy.utils.load_torch_file(a.unet, return_metadata=True)
        m = comfy.sd.load_diffusion_model_state_dict(sd, metadata=declare_heads(sd, meta))
        assert m is not None, "ComfyUI did not recognise the diffusion model file"
        log_heads()
        (install_block_checkpoint(m) if DEADLINE else None)
        MODEL[0] = h3.MiniMaxH3SigmaShift.execute(m, a.shift_video, a.shift_audio).args[0]
        say(f"diffusion model loaded in {time.time() - t:.0f} s; " + mem())
    return MODEL[0]


COMPUTED = [0]


BLK = {"resume": -1, "h": None, "tag": "", "n": 0, "key": "", "spent": 0.0, "t0": 0.0}
DEADLINE = float(os.environ.get("REF1495_DEADLINE", "0") or 0)  # epoch seconds; 0: a piece never stops inside a forward
YIELD_CMD = os.environ.get("REF1495_YIELD_CMD", "")  # exabox: prints a line per other user's job pending for this node


def yield_to_others(tag, n, steps):
    """Before a computed forward on a shared node: when another user's job waits for it, end here (exit 9, state kept).
    Not before a piece's first computed forward, so a queue that is never empty cannot stall the render."""
    if not YIELD_CMD or COMPUTED[0] == 0:
        return
    import subprocess

    try:
        out = subprocess.run(YIELD_CMD, shell=True, capture_output=True, text=True, timeout=90).stdout.strip()
    except Exception as e:  # the queue could not be read: the forward goes on
        say(f"{tag} forward {n + 1}/{steps}: the queue could not be read ({e!r})")
        return
    if out:
        say(f"{tag} forward {n + 1}/{steps} is left for the next piece (exit 9): another user's job waits for this node: " + out.splitlines()[0][:200])
        sys.stdout.flush()
        os._exit(9)


def install_block_checkpoint(m):
    """A piece with a deadline stops inside a forward: the hidden state after a block is kept, and the next piece goes on
    from it (the blocks before it are skipped; what comes before the blocks is computed again from the same inputs)."""
    blocks = m.model.diffusion_model.blocks
    total = len(blocks)

    def wrap(i, block):
        inner = block.forward

        def forward(h, *args, **kw):
            if i < BLK["resume"]:
                return h
            if i == BLK["resume"]:
                out = BLK["h"].to(h.dtype)
                assert out.shape == h.shape, (out.shape, h.shape)
                BLK["resume"], BLK["h"], BLK["t0"] = -1, None, time.time()
                say(f"{BLK['tag']} forward {BLK['n'] + 1} goes on after block {i + 1}/{total} from disk ({BLK['spent']:.0f} s spent before)")
                return out
            out = inner(h, *args, **kw)
            spent = BLK["spent"] + time.time() - BLK["t0"]
            if i == 0 or (i + 1) % 8 == 0 or i + 1 == total:
                say(f"{BLK['tag']} forward {BLK['n'] + 1}: block {i + 1}/{total} at {spent:.0f} s")
            if DEADLINE and time.time() > DEADLINE and i + 1 < total:
                name = f"{BLK['tag']}-fwd-{BLK['n']}-blk"
                torch.save(out, path(name + ".pt.part"))
                os.replace(path(name + ".pt.part"), path(name + ".pt"))
                save_json(name + ".json", {"block": i, "blocks": total, "input_sha256": BLK["key"], "spent_seconds": round(spent, 1),
                                           "forward": BLK["n"] + 1, "shape": list(out.shape), "dtype": str(out.dtype)})
                say(f"{BLK['tag']} forward {BLK['n'] + 1}: kept after block {i + 1}/{total} at the piece's deadline (exit 8); " + mem())
                sys.stdout.flush()
                os._exit(8)
            return out

        block.forward = forward

    for i, block in enumerate(blocks):
        wrap(i, block)
    say(f"block checkpoints on {total} blocks; deadline " + ("in %.0f s" % (DEADLINE - time.time()) if DEADLINE else "none"))


def blk_begin(tag, n, key):
    BLK.update(resume=-1, h=None, tag=tag, n=n, key=key, spent=0.0, t0=time.time())
    name = f"{tag}-fwd-{n}-blk"
    if have(name + ".pt", name + ".json"):
        kept = json.load(open(path(name + ".json")))
        if kept["input_sha256"] == key:
            BLK["h"] = torch.load(path(name + ".pt"), weights_only=True)
            BLK["resume"], BLK["spent"] = kept["block"], kept["spent_seconds"]


def blk_end(tag, n):
    for ext in (".pt", ".json"):
        if os.path.exists(path(f"{tag}-fwd-{n}-blk" + ext)):
            os.remove(path(f"{tag}-fwd-{n}-blk" + ext))


def run_pass(tag, latent, sigmas):
    """One SamplerCustomAdvanced call with the er_sde sampler; forwards kept and replayed."""
    if have(f"{tag}-latent-video.npy", f"{tag}-latent-audio.npy", f"{tag}-done.json"):
        return
    m = model()
    steps = STEPS[tag]
    assert len(sigmas) == steps + 1 and float(sigmas[-1]) == 0.0, sigmas
    np.save(path(f"{tag}-sigmas.npy"), sigmas.numpy())
    say(f"{tag} sigmas {[round(float(s), 6) for s in sigmas]}")
    calls = [0]

    def forward_or_replay(apply_model, args):
        n = calls[0]
        calls[0] += 1
        x = args["input"]
        key = sha(x)
        if have(f"{tag}-fwd-{n}.npy", f"{tag}-fwd-{n}.json"):
            kept = json.load(open(path(f"{tag}-fwd-{n}.json")))
            if kept["input_sha256"] == key:
                say(f"{tag} forward {n + 1}/{steps}: replayed from disk")
                return load(f"{tag}-fwd-{n}").to(x.dtype)
            say(f"{tag} forward {n + 1}/{steps}: the kept forward has another input; computed again")
        yield_to_others(tag, n, steps)
        if a.max_forwards and COMPUTED[0] >= a.max_forwards:
            say(f"{tag} forward {n + 1}/{steps} is left for the next piece (exit 7); " + mem())
            sys.stdout.flush()
            os._exit(7)
        t = time.time()
        (blk_begin(tag, n, key) if DEADLINE else None)
        out = apply_model(x, args["timestep"], **args["c"])
        (blk_end(tag, n) if DEADLINE else None)
        took = time.time() - t + BLK["spent"]
        COMPUTED[0] += 1
        line = save(f"{tag}-fwd-{n}", out)
        save_json(f"{tag}-fwd-{n}.json", {"forward": n + 1, "input_sha256": key, "output_sha256": sha(out),
                                         "input_shape": list(x.shape), "timestep": [float(v) for v in args["timestep"].flatten()],
                                         "seconds": round(took, 1), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        say(f"{tag} forward {n + 1}/{steps} computed in {took:.0f} s: {line}; " + mem())
        return out

    m.set_model_unet_function_wrapper(forward_or_replay)
    sampler = cs.KSamplerSelect.execute(a.sampler).args[0]
    guider = cs.BasicGuider.execute(m, load_own(f"cond-{tag}.pt")).args[0]
    noise = cs.RandomNoise.execute(a.seed).args[0]
    last = {}

    def recorder(step, x0, x, total_steps):
        def keep(name, t):
            if getattr(t, "is_nested", False):
                return "; ".join(save(f"{name}-{s}", part) for s, part in zip(("video", "audio"), t.unbind()))
            return save(name, t)

        keep(f"{tag}-x-in-{step}", x)
        keep(f"{tag}-x0-{step}", x0)
        last["x0"] = x0

    latent_image = comfy.sample.fix_empty_latent_channels(guider.model_patcher, latent["samples"], None, None)
    start = noise.generate_noise(latent)
    if os.path.exists(path("noise-device.json")):  # devnoise1437.py put the device twin's start noise in the kept files
        import glob as dn_glob
        dn_parts = []
        for dn_s, dn_part in zip(("video", "audio"), start.unbind()):
            dn_names = sorted(dn_glob.glob(str(path(f"{tag}-noise*{dn_s}*.npy"))))
            assert len(dn_names) == 1, f"{tag}: kept {dn_s} start noise files: {dn_names}"
            dn_t = torch.from_numpy(np.load(dn_names[0], allow_pickle=False)).to(dn_part.dtype)
            assert dn_t.shape == dn_part.shape, f"{tag}: kept {dn_s} start noise is {tuple(dn_t.shape)}, the seed's draw {tuple(dn_part.shape)}"
            dn_parts.append(dn_t)
        start = type(start)(dn_parts)
        say(f"{tag}: start noise read from the kept files (the device twin's), not drawn from the seed")
    kept = json.load(open(path("noise.json")))[tag]
    v, au = start.unbind()
    assert sha(v) == kept["noise_video_sha256"] and sha(au) == kept["noise_audio_sha256"], f"{tag}: the start noise is not the kept one"
    samples = guider.sample(start, latent_image, sampler, sigmas, denoise_mask=latent.get("noise_mask"),
                            callback=recorder, disable_pbar=True, seed=noise.seed)
    samples = samples.to(comfy.model_management.intermediate_device())
    video, audio = samples.unbind()
    say(f"{tag} latents: " + save(f"{tag}-latent-video", video) + "; " + save(f"{tag}-latent-audio", audio))
    rec = {"steps": steps, "sigmas": [float(s) for s in sigmas], "video": list(video.shape), "audio": list(audio.shape),
           "video_sha256": sha(video), "audio_sha256": sha(audio)}
    if "x0" in last:
        # the node's second output (denoised_output), which the workflow hands to the upscaler
        x0 = last["x0"]
        if samples.is_nested and not getattr(x0, "is_nested", False):
            x0 = comfy.nested_tensor.NestedTensor(comfy.utils.unpack_latents(x0, [t.shape for t in samples.unbind()]))
        x0 = guider.model_patcher.model.process_latent_out(x0.cpu())
        dv = (x0.unbind()[0].float() - video.float()).abs().max().item()
        rec["denoised_minus_samples_max_abs_video"] = dv
        say(f"{tag}: the node's denoised output and its samples differ by at most {dv:.3g} on the video latent")
    save_json(f"{tag}-done.json", rec)


def stage_upscale():
    if have("p2-up-video.npy", "upscale.json"):
        return
    sys.path.insert(0, a.up_code)
    import upscale1094 as up

    x = load("p1-latent-video").float()
    net, cfg = up.load_model(a.up_weights)
    h_out, w_out, scale = up.node_target(a.width, a.height, x.shape[3], x.shape[4], 32)
    mean = torch.tensor(up.LATENTS_MEAN).view(1, -1, 1, 1, 1)
    std = torch.tensor(up.LATENTS_STD).view(1, -1, 1, 1, 1)
    tier = 1 if cfg.get("tier_dim", 0) > 0 else None
    t = time.time()
    with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
        y = net((x - mean) / std, scale=scale, target_hw=(h_out, w_out), enable_chunking=True, chunk_frames=32, tier=tier)
        y = y * std + mean
    y = y.clone().float()
    ref = torch.nn.functional.interpolate(x, size=(x.shape[2], h_out, w_out), mode="trilinear", align_corners=False)
    corr = float(np.mean([np.corrcoef(y[0, c].flatten().numpy(), ref[0, c].flatten().numpy())[0, 1] for c in range(y.shape[1])]))
    spread = float(y.std() / ref.std())
    say(f"upscaled {tuple(x.shape)} -> {tuple(y.shape)} at scale {scale:.4f} in {time.time() - t:.0f} s: " + save("p2-up-video", y)
        + f"; against a trilinear resize: correlation {corr:.3f}, spread ratio {spread:.3f}")
    assert tuple(y.shape[3:]) == (a.height // 16, a.width // 16), y.shape
    assert corr >= 0.4 and 0.6 <= spread <= 1.8, "the upscaled latent does not look like the input: wrong space?"
    save_json("upscale.json", {"in": list(x.shape), "out": list(y.shape), "scale": scale, "tier": tier,
                               "corr_trilinear": corr, "spread_ratio": spread, "sha256": sha(y)})
    del net
    gc.collect()


def stage_decode_p1():
    """The interim read: pass 1's small latent decoded as it is. The diffusion model is dropped first and loads again for pass 2."""
    from PIL import Image

    if have("frames-p1.json"):
        return
    MODEL[0] = None
    gc.collect()
    comfy.model_management.unload_all_models()
    video = load("p1-latent-video").float()
    vae = load_vae(a.vae)
    t = time.time()
    images = vae.decode(video)
    if len(images.shape) == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    os.makedirs(path("frames-p1"), exist_ok=True)
    for i, frame in enumerate(images):
        Image.fromarray((frame.clamp(0, 1) * 255.0).round().byte().cpu().numpy()).save(path(f"frames-p1/{i:04d}.png"))
    say(f"pass 1 decoded as it is: {tuple(images.shape)} in {time.time() - t:.0f} s; " + mem())
    save_json("frames-p1.json", {"frames": int(images.shape[0]), "size": [int(images.shape[2]), int(images.shape[1])],
                                 "decode_seconds": round(time.time() - t, 1)})
    del vae, images
    gc.collect()


def stage_decode():
    from PIL import Image

    if not have("frames.json"):
        video = load("p2-latent-video").float()
        vae = load_vae(a.vae)
        t = time.time()
        images = vae.decode(video)
        if len(images.shape) == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        os.makedirs(path("frames"), exist_ok=True)
        for i, frame in enumerate(images):
            Image.fromarray((frame.clamp(0, 1) * 255.0).round().byte().cpu().numpy()).save(path(f"frames/{i:04d}.png"))
        say(f"decoded {tuple(images.shape)} in {time.time() - t:.0f} s; " + mem())
        save_json("frames.json", {"frames": int(images.shape[0]), "size": [int(images.shape[2]), int(images.shape[1])],
                                  "decode_seconds": round(time.time() - t, 1)})
        del vae
        gc.collect()
    if not have("audio.json"):
        try:
            import wave

            from comfy_extras.nodes_audio import vae_decode_audio

            audio = vae_decode_audio(load_vae(a.audio_vae), {"samples": load("p2-latent-audio" if a.one_pass else "p1-latent-audio").float()})
            wav = audio["waveform"][0].clamp(-1, 1)
            pcm = (wav.t().contiguous() * 32767.0).round().short().numpy()
            with wave.open(path("audio.wav.part"), "wb") as f:
                f.setnchannels(int(wav.shape[0]))
                f.setsampwidth(2)
                f.setframerate(int(audio["sample_rate"]))
                f.writeframes(pcm.tobytes())
            os.replace(path("audio.wav.part"), path("audio.wav"))
            save_json("audio.json", {"sample_rate": int(audio["sample_rate"]), "shape": list(wav.shape)})
            say("the first pass's sound decoded")
        except Exception as e:  # noqa: BLE001  the sound is not part of the reading
            say(f"sound decode failed, left out: {type(e).__name__}: {e}")


with torch.inference_mode():
    say(f"ref1495 arm {a.arm}: {a.frames} frames, {a.low_width}x{a.low_height} then {a.width}x{a.height}, seed {a.seed}, {a.threads} threads")
    stage_noise()
    if a.noise_only:
        say("REF1495 noise ok")
        sys.exit(0)
    stage_text()
    stage_guides()
    if a.one_pass:
        if not have("p2-done.json"):
            run_pass("p2", empty("p2"), cs.BasicScheduler.execute(model(), a.p2_scheduler, a.one_pass, 1.0).args[0])
    else:
        if not have("p1-done.json"):
            run_pass("p1", empty("p1"), cs.BasicScheduler.execute(model(), a.p1_scheduler, a.steps, 1.0).args[0])
        (stage_decode_p1() if a.decode_p1 else None)
        stage_upscale()
        if not have("p2-done.json"):
            latent2 = lt.LTXVConcatAVLatent.execute({"samples": load("p2-up-video").float()},
                                                   {"samples": load("p1-latent-audio").float()}).args[0]
            run_pass("p2", latent2, cs.BasicScheduler.execute(model(), a.p2_scheduler, a.refine_steps, a.refine_denoise).args[0])
    MODEL[0] = None
    gc.collect()
    comfy.model_management.unload_all_models()
    if DEADLINE and time.time() > DEADLINE - 900 and not have("frames.json"):
        say("the decode is left for the next piece (exit 8)")
        sys.stdout.flush()
        os._exit(8)
    stage_decode()
    seconds = {}
    for tag in (("p2",) if a.one_pass else ("p1", "p2")):
        seconds[tag] = [json.load(open(path(f"{tag}-fwd-{n}.json")))["seconds"] for n in range(STEPS[tag])]
    save_json("done.json", {"comfyui": a.comfy, "unet": a.unet, "seed": a.seed, "frames": a.frames, "sizes": SIZES,
                            "sampler": a.sampler, "one_pass": a.one_pass, "pass1": None if a.one_pass else "%s %d" % (a.p1_scheduler, a.steps),
                            "pass2": "%s %d at denoise 1.0" % (a.p2_scheduler, a.one_pass) if a.one_pass
                            else "%s %d at denoise %s" % (a.p2_scheduler, a.refine_steps, a.refine_denoise),
                            "ref_image": a.ref_image, "arm": a.arm, "split_attn": a.split_attn,
                            "shift": [a.shift_video, a.shift_audio], "forward_seconds": seconds,
                            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    say("REF1495 ok")
