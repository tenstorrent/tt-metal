"""Task 1305: the host-side stage reads of the picture conditioning, with the authors' code in fp32 on CPU (no device).

 f. forward 2 of each arm against the CPU's, the CPU's state after forward 2 rebuilt the way task 1296 does it
    (ref1296.py:574-582: a step factor fitted on step 1).
 p. the pixels entering the tower, their grid, the token ids and tags: the authors' image processor and
    _build_presentation (diffusers' minimax_h3 encoders.py) against arm twin's saves.
 t. the tower's merged tokens and its three deepstack features: the authors' Qwen3VLVisionModel in fp32 on those pixels
    against arm twin's saves (bf16 on the mesh).
Reads task 1296's folder and the model folder (read only). Two threads. Usage: tower1305.py <out folder>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)
REF = Path("/home/smarton/fasth3/data/t1296/ref/ex4-158-s44")
M = Path("/home/smarton/models/minimax-h3")
OUT5 = "/home/smarton/fasth3/data/t1305/out/pin/pin-%s-s44"
ARMS = ("twin", "cpu-text", "cpu-both")
OUT = Path(sys.argv[1])
PARTS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["f", "p", "t"]
res = {}


def flush():
    tmp = OUT / "tower.json.tmp"
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(OUT / "tower.json")


def st(arm, key):
    return np.load(f"{OUT5 % arm}.st-{key}.npy", allow_pickle=False)


def f64(x):
    return np.asarray(x, dtype=np.float64).ravel()


def rel(c, d):  # |c - d| / |c|: the CPU is the base
    c, d = f64(c), f64(d)
    return float(np.linalg.norm(c - d) / np.linalg.norm(c))


def pcc(a, b):
    a, b = f64(a), f64(b)
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def est(before, after, s0, s1):  # FWD1-CHECK's formula
    return before.astype(np.float64) + (after.astype(np.float64) - before.astype(np.float64)) * (s0 / (s0 - s1))


def big(x):  # very large rows: norm > 5 x the side's median row norm
    nr = np.linalg.norm(x.astype(np.float64), axis=1)
    med = float(np.median(nr))
    idx = np.nonzero(nr > 5 * med)[0]
    return med, [[int(i), round(float(nr[i] / med), 1)] for i in idx[:16]]


def rows(c, d):  # one stage: the CPU's rows against the device's
    c, d = c.astype(np.float64), d.astype(np.float64)
    rr = np.linalg.norm(c - d, axis=1) / np.maximum(np.linalg.norm(c, axis=1), 1e-12)
    out = {"shape": list(c.shape), "rel_l2": rel(c, d), "pcc": pcc(c, d), "rows_over_10pct": int((rr > 0.1).sum()),
           "rows_over_30pct": int((rr > 0.3).sum()), "median_row_rel": float(np.median(rr)), "max_row_rel": float(rr.max()),
           "worst_rows": [int(i) for i in np.argsort(-rr)[:8]]}
    out["cpu_median_norm"], out["cpu_big_rows"] = big(c)
    out["dev_median_norm"], out["dev_big_rows"] = big(d)
    h = c.shape[0] // 2
    out["picture_1"] = {"rel_l2": rel(c[:h], d[:h]), "pcc": pcc(c[:h], d[:h])}
    out["picture_2"] = {"rel_l2": rel(c[h:], d[h:]), "pcc": pcc(c[h:], d[h:])}
    return out


def pt(name):
    return torch.load(REF / name, map_location="cpu", weights_only=False)


if "f" in PARTS:
    start = json.load(open(REF / "start.json"))
    sv, sa, n = start["video_sigmas"], start["audio_sigmas"], start["video_rows"]
    f0 = pt("forward00.pt")
    x0, x0a = f0["x"].double().numpy().reshape(-1, 96), f0["xa"].double().numpy().reshape(-1, 32)
    v0, v0a = f0["v"].double().numpy().reshape(-1, 96), f0["va"].double().numpy().reshape(-1, 32)
    del f0
    f1 = pt("forward01.pt")
    x1, x1a = f1["x"].double().numpy().reshape(-1, 96), f1["xa"].double().numpy().reshape(-1, 32)
    v1, v1a = f1["v"].double().numpy().reshape(-1, 96), f1["va"].double().numpy().reshape(-1, 32)
    del f1
    nc, na = x0.shape[0] - n, x0a.shape[0]
    f = {}

    def fit(xa_, xb_, v_, s0, s1):  # ref1296.py:574-582
        dx = (xb_ - xa_).ravel()
        v_ = v_.ravel()
        c = float((dx @ v_) / (v_ @ v_)) / (s1 - s0)
        return c, float(np.linalg.norm(dx - c * (s1 - s0) * v_) / np.linalg.norm(dx))

    cv, rv = fit(x0[nc:], x1[nc:], v0[-n:], sv[0], sv[1])
    ca, ra = fit(x0a, x1a, v0a[-na:], sa[0], sa[1])
    f["fit"] = {"video_factor": cv, "video_residual": rv, "audio_factor": ca, "audio_residual": ra}
    x2 = x1[nc:] + cv * (sv[2] - sv[1]) * v1[-n:]
    x2a = x1a + ca * (sa[2] - sa[1]) * v1a[-na:]
    c2, c2a = est(x1[nc:], x2, sv[1], sv[2]), est(x1a, x2a, sa[1], sa[2])
    e2 = {}
    for arm in ARMS:
        d1, d2 = st(arm, "fwd1-video"), st(arm, "fwd2-video")
        d1a, d2a = st(arm, "fwd1-audio")[-na:], st(arm, "fwd2-audio")[-na:]
        e2[arm] = est(d1, d2, sv[1], sv[2])
        r = {"fwd2_video": {"rel_l2": rel(c2, e2[arm]), "pcc": pcc(c2, e2[arm])},
             "fwd2_audio": {"rel_l2": rel(c2a, est(d1a, d2a, sa[1], sa[2])), "pcc": pcc(c2a, est(d1a, d2a, sa[1], sa[2]))},
             "state_after_fwd2_rel_l2_vs_cpu": rel(x2, d2)}
        if arm != "twin":
            r["fwd2_video_vs_twin"] = {"rel_l2": rel(e2["twin"], e2[arm]), "pcc": pcc(e2["twin"], e2[arm])}
        f[arm] = r
    res["f_forward2"] = f
    print("F", json.dumps(f))
    del x0, x1, v0, v1, x2, c2, e2
    flush()

pix = grid = None
if "p" in PARTS or "t" in PARTS:
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
    from transformers import AutoProcessor, AutoTokenizer

    v = pt("text-state.pt")["values"]
    refs, prompt = v["normalized_references"], v["prompt"]
    cpu_tags = v["text_token_tags"].long().numpy().reshape(-1)
    del v
    processor = AutoProcessor.from_pretrained(M / "processor")
    tokenizer = AutoTokenizer.from_pretrained(M / "tokenizer")
    step = MiniMaxH3Ref2VATextEncoderStep()
    vision_inputs, counts, vcounts, vstamps = step._gather_vision_features(processor, refs, 24.0)
    ids, tags = step._build_presentation(tokenizer, prompt, refs, counts, vcounts, vstamps)
    pix, grid = vision_inputs["pixel_values"], vision_inputs["image_grid_thw"]
    p = {"refs": [[r.kind, type(r.image).__name__, list(getattr(r.image, "size", []))] for r in refs],
         "image_processor": type(processor.image_processor).__name__, "cpu_pixels_shape": list(pix.shape),
         "cpu_pixels_dtype": str(pix.dtype), "cpu_grid": grid.tolist(), "token_counts": counts, "ids": len(ids)}
    dp, dg = st("twin", "pixels"), st("twin", "grid-thw")
    p["dev_pixels_shape"], p["dev_grid"] = list(dp.shape), dg.reshape(-1, 3).tolist()
    cp = pix.float().numpy().reshape(dp.shape) if tuple(pix.shape) == tuple(dp.shape) or pix.numel() == dp.size else None
    if cp is not None:
        diff = np.abs(cp.astype(np.float64) - dp.astype(np.float64))
        p["pixels_max_abs"], p["pixels_mean_abs"], p["pixels_rel_l2"] = float(diff.max()), float(diff.mean()), rel(cp, dp)
        p["pixels_equal"] = bool(np.array_equal(cp, dp))
        p["pixels_range_cpu"] = [float(cp.min()), float(cp.max())]
        h = cp.shape[0] // 2
        p["pixels_max_abs_per_picture"] = [float(diff[:h].max()), float(diff[h:].max())]
        del diff
    di, dt = st("twin", "pres-input-ids").reshape(-1), st("twin", "pres-tags").reshape(-1)
    p["dev_ids"] = int(di.shape[0])
    p["ids_equal"] = bool(len(ids) == di.shape[0] and np.array_equal(np.asarray(ids), di))
    p["tags_equal_dev"] = bool(len(tags) == dt.shape[0] and np.array_equal(np.asarray(tags), dt))
    p["tags_equal_cpu_run"] = bool(np.array_equal(np.asarray(tags), cpu_tags))
    if not p["ids_equal"] and len(ids) == di.shape[0]:
        p["ids_differ_at"] = [int(i) for i in np.nonzero(np.asarray(ids) != di)[0][:12]]
    res["p_pixels_ids"] = p
    print("P", json.dumps(p))
    flush()

if "t" in PARTS:
    from safetensors import safe_open
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    cfg = Qwen3VLVisionConfig(**json.load(open(M / "text_encoder" / "config.json"))["vision_config"])
    vis = Qwen3VLVisionModel(cfg).float().eval()
    sd, stored = {}, set()
    with safe_open(str(M / "text_encoder" / "model-00014-of-00014.safetensors"), "pt") as fh:
        for k in fh.keys():
            if k.startswith("model.visual."):
                w = fh.get_tensor(k)
                stored.add(str(w.dtype))
                sd[k[len("model.visual."):]] = w.float()
    vis.load_state_dict(sd, strict=True)
    del sd
    t = {"weights_stored_as": sorted(stored), "run_as": "torch.float32", "tensors": len(vis.state_dict())}
    with torch.no_grad():
        out = vis(pix.float(), grid_thw=grid)
    if isinstance(out, (tuple, list)):
        merged, deep = out[0], out[1]
    else:
        deep = out.deepstack_features
        merged = next(x for k, x in out.items() if isinstance(x, torch.Tensor) and x.shape[-1] == cfg.out_hidden_size)
    merged = merged.float().numpy().reshape(-1, cfg.out_hidden_size)
    nrow = merged.shape[0]
    np.save(OUT / "cpu-tower-merged.npy", merged)
    t["merged"] = rows(merged, st("twin", "tower-merged").reshape(-1, merged.shape[1])[:nrow])
    for i, d in enumerate(deep):
        d = d.float().numpy().reshape(-1, cfg.out_hidden_size)
        np.save(OUT / f"cpu-tower-deep{i}.npy", d)
        t[f"deep{i}"] = rows(d, st("twin", f"tower-deep{i}").reshape(-1, d.shape[1])[:nrow])
    res["t_tower"] = t
    print("T", json.dumps(t))
    flush()
print("done")
