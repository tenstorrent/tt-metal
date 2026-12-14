# t1870, CPU only, on yyz2-d30u08 (no device, no model weights loaded): rebuilds for every arm the prompt token ids
# and the packed layout with the run's own tree (packing.py, packing_ref2va.py of tree-bd5ff4ccf50e, loaded by file so
# ttnn is never imported), the model's tokenizer and image processor, and checks them against the sha256 the device
# run wrote into dump/meta.json (token_tags, position_ids, index lists, prompt_rows). Prints one JSON object.
# Run: ssh yyz2-d30u08 'nice -n 19 <venv>/bin/python -I -' < tok1870.py
import hashlib
import importlib
import json
import sys
import types

import numpy as np
import torch
from PIL import Image

torch.set_num_threads(4)
T = "/mnt/raid/smarton/fasth3-d30u08"
Q = T + "/t1870"
M = T + "/models/minimax-h3"
D = T + "/tree-bd5ff4ccf50e/models/tt_dit/pipelines/minimax_h3"
pkg = types.ModuleType("h3p")
pkg.__path__ = [D]
sys.modules["h3p"] = pkg
packing = importlib.import_module("h3p.packing")
pr = importlib.import_module("h3p.packing_ref2va")
assert "ttnn" not in sys.modules

from transformers import AutoImageProcessor, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(M, subfolder="tokenizer")
ip = AutoImageProcessor.from_pretrained(M, subfolder="text_encoder")
NS = types.SimpleNamespace


def sha(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


def ids_sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def runs(tags):
    t = tags.tolist()
    out, a = [], 0
    for i in range(1, len(t) + 1):
        if i == len(t) or t[i] != t[a]:
            out.append([a, i, t[a]])
            a = i
    return out


def span(pos, a, b):
    p = pos[a:b]
    out = {"rows": [a, b]}
    for k, name in enumerate(("t", "h", "w")):
        col = p[:, k]
        u = torch.unique(col)
        out[name] = {"min": float(col.min()), "max": float(col.max()), "distinct": int(u.numel())}
        if name == "t" and 2 < u.numel() <= 512:
            out[name]["first3"] = [float(x) for x in u[:3]]
            out[name]["last2"] = [float(x) for x in u[-2:]]
    return out


def one(arm):
    meta = json.load(open(f"{Q}/out/{arm}/dump/meta.json"))
    d = meta["denoise"][0]
    L = d["layout"]
    IN = meta["env"]["T1809_IN"]
    prompt = meta["inputs"]["prompt_as_sent"]
    res = {"arm": arm, "mode": meta["mode"], "notes": []}
    res["prompt_sha256_ok"] = hashlib.sha256(prompt.encode()).hexdigest() == meta["inputs"]["prompt_as_sent_sha256"]
    first = Image.open(IN + "/first.png").convert("RGB")
    last = Image.open(IN + "/last.png").convert("RGB")
    res["pictures"] = {
        n: {"size_wh": list(im.size), "mode": im.mode, "rgb_bytes_sha256": hashlib.sha256(im.tobytes()).hexdigest()}
        for n, im in (("first.png", first), ("last.png", last))
    }
    vis = ip(images=[first, last], return_tensors="pt")
    grids = list(vis["image_grid_thw"])
    merge = ip.merge_size**2
    counts = [int(g.prod()) // merge for g in grids]
    res["text_encoder_vision"] = {
        "image_grid_thw": [g.tolist() for g in grids], "merge_size": int(ip.merge_size), "image_pad_tokens": counts,
        "pixel_values_shape": list(vis["pixel_values"].shape), "pixel_values_dtype": str(vis["pixel_values"].dtype),
        "pixel_values_sha256": sha(vis["pixel_values"]),
    }
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    res["prompt_tokens"] = {"count": len(prompt_ids), "sha256_int64le": ids_sha(prompt_ids),
                            "head": prompt_ids[:6], "tail": prompt_ids[-4:]}
    lh, lw = d["denoise_args"]["canvas"]
    nlf = d["num_latent_frames"]
    na = d["target_audio_rows"] // packing.MINIMAX_H3_AUDIO_CHANNELS
    per = (lh // 2) * (lw // 2)
    patch = (1, 2, 2)
    if meta["mode"] == "ref":
        ca = d["cond_audio_rows"]
        refs = [NS(kind="audio", has_audio=True, anchor=None, num_video_rows=0, num_audio_rows=ca,
                   num_audio_latents=ca // packing.MINIMAX_H3_AUDIO_CHANNELS, latent_height=None, latent_width=None,
                   block_timestamps=[])]
        for anchor in ("first", "last"):
            refs.append(NS(kind="image", has_audio=False, anchor=anchor, num_video_rows=per, num_audio_rows=0,
                           num_audio_latents=0, latent_height=lh, latent_width=lw, block_timestamps=[]))
        ids, tags = pr.build_ref2va_presentation(tok, prompt, refs, counts, [])
        layout = pr.build_ref2va_packed_sequence(torch.tensor(tags, dtype=torch.long), refs, nlf, lh, lw, na, patch)
        n = len(ids)
        segs = [("text rows (labels, picture blocks, prompt)", 0, n), ("reference voice rows", n, n + ca),
                ("first picture rows", n + ca, n + ca + per), ("last picture rows", n + ca + per, n + ca + 2 * per),
                ("target sound rows", n + ca + 2 * per, n + ca + 2 * per + 2 * na),
                ("target video rows", n + ca + 2 * per + 2 * na, layout.sequence_length)]
    else:  # pipeline_minimax_h3.py:1660-1711 (_build_presentation), keyframes first then last
        vs, pad, ve = (tok.convert_tokens_to_ids(x) for x in ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"))
        ids, tags = [], []
        for i in range(2):
            label = tok(f"<Picture {i + 1}>: ", add_special_tokens=False)["input_ids"]
            block = [vs] + [pad] * counts[i] + [ve]
            ids += label + block
            tags += [packing.MINIMAX_H3_TEXT_TAG] * len(label) + [packing.MINIMAX_H3_VIDEO_TAG] * len(block)
        ids += prompt_ids
        tags += [packing.MINIMAX_H3_TEXT_TAG] * len(prompt_ids)
        anchors = tuple(d["denoise_args"]["keyframe_anchors"])
        layout = packing.build_packed_sequence(torch.tensor(tags, dtype=torch.long), nlf, lh, lw, na, patch, anchors)
        n = len(ids)
        segs = [("text rows (labels, picture blocks, prompt)", 0, n)]
        for k, anchor in enumerate(anchors):
            segs.append((f"{anchor} picture rows", n + k * per, n + (k + 1) * per))
        c = n + len(anchors) * per
        segs += [("target sound rows", c, c + 2 * na), ("target video rows", c + 2 * na, layout.sequence_length)]
    res["presentation_tokens"] = {"count": len(ids), "sha256_int64le": ids_sha(ids), "head": ids[:8],
                                  "text_tag_runs_start_stop_tag": runs(torch.tensor(tags))}
    res["labels"] = {s: tok(s, add_special_tokens=False)["input_ids"] for s in ("<Audio 1>: ", "<Picture 1>: ", "<Picture 2>: ")}
    res["check_against_meta"] = {
        "prompt_rows": [len(ids), d["prompt_rows"], len(ids) == d["prompt_rows"]],
        "sequence_length": [int(layout.sequence_length), d["sequence_length"], int(layout.sequence_length) == d["sequence_length"]],
    }
    for key in ("token_tags", "position_ids", "video_indices", "audio_indices", "text_indices"):
        got = sha(getattr(layout, key))
        res["check_against_meta"][key + "_sha256_equal"] = got == L[key]["sha256"]
    res["token_tag_runs_start_stop_tag"] = runs(layout.token_tags)
    res["tag_values"] = {"video": packing.MINIMAX_H3_VIDEO_TAG, "text": packing.MINIMAX_H3_TEXT_TAG, "audio": packing.MINIMAX_H3_AUDIO_TAG}
    res["rope_spans"] = [dict(segment=name, **span(layout.position_ids, a, b)) for name, a, b in segs]
    res["padded_length"] = d["pad_to"][0]
    try:
        wave, rate = pr.decode_reference_audio(IN + "/voice.wav")
        wave = torch.as_tensor(wave)
        res["voice_decoded"] = {"shape": list(wave.shape), "dtype": str(wave.dtype), "rate": int(rate), "sha256": sha(wave),
                                "used_by_this_arm": bool(meta["inputs"].get("voice_used"))}
        # references.py:184: prepare_reference_waveform(audio, its rate, the audio VAE's rate, max_duration=frames/24);
        # the VAE's rate is taken here from the clip's own sound rate in meta.json
        vr = int(meta["clip"]["sound"]["rate"])
        prep = pr.prepare_reference_waveform(wave, int(rate), vr, max_duration=meta["frames"] / packing.MINIMAX_H3_FPS)
        res["voice_prepared"] = {"shape": list(prep.shape), "dtype": str(prep.dtype), "rate": vr, "sha256": sha(prep),
                                 "seconds": round(prep.shape[-1] / vr, 4)}
    except Exception as e:  # noqa: BLE001
        res["voice_error"] = f"{type(e).__name__}: {e}"[:200]
    return res


out = {"what": "t1870: token ids and packed layout rebuilt on CPU with the run's tree, checked against dump/meta.json",
       "tree": open(T + "/tree-bd5ff4ccf50e/COMMIT").read().strip(), "arms": {}}
for arm in ("v6", "t6", "v4", "t4", "p6"):
    try:
        out["arms"][arm] = one(arm)
    except Exception as e:  # noqa: BLE001
        out["arms"][arm] = {"error": f"{type(e).__name__}: {e}"[:400]}
print("JSON-BEGIN")
print(json.dumps(out, indent=1))
print("JSON-END")
