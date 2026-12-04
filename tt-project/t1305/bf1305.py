"""Task 1305: two more host-side reads with the authors' code (no device), written to <out folder>/bf.json.

 i. the decoder's position ids and the modality type ids: the authors' Qwen3VLModel.get_rope_index on the token ids
    against arm twin's saves (st-pos-ids, st-pres-type-ids), over the 2288 rows of the presentation.
 b. the authors' vision tower run in bf16 on the host on the same pixels: what bf16 alone costs at the tower's output
    and at each deepstack level (against the fp32 run tower1305.py saved), and that run against the device's.
Two threads. Usage: bf1305.py <out folder> [i,b]
"""
import inspect
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)
M = Path("/home/smarton/models/minimax-h3")
PIN = "/home/smarton/fasth3/data/t1305/out/pin/pin-twin-s44.st-%s.npy"
OUT = Path(sys.argv[1])
PARTS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["i", "b"]
res = {}


def flush():
    tmp = OUT / "bf.json.tmp"
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(OUT / "bf.json")


def st(key):
    return np.load(PIN % key, allow_pickle=False)


def pair(c, d):  # rel L2 with c as the base, PCC, rows more than 10% and 30% apart
    c, d = c.astype(np.float64), d.astype(np.float64)
    rr = np.linalg.norm(c - d, axis=1) / np.maximum(np.linalg.norm(c, axis=1), 1e-12)
    a, b = c.ravel() - c.mean(), d.ravel() - d.mean()
    return {"rel_l2": float(np.linalg.norm(c - d) / np.linalg.norm(c)), "pcc": float(a @ b / np.sqrt((a @ a) * (b @ b))),
            "rows_over_10pct": int((rr > 0.1).sum()), "rows_over_30pct": int((rr > 0.3).sum()), "median_row_rel": float(np.median(rr))}


cfg_json = json.load(open(M / "text_encoder" / "config.json"))
if "i" in PARTS:
    r = {}
    try:
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

        cfg = Qwen3VLConfig(**cfg_json)
        ids = torch.from_numpy(st("pres-input-ids").reshape(1, -1)).long()
        n = ids.shape[1]
        grid = torch.from_numpy(st("grid-thw").reshape(-1, 3)).long()
        typ = st("pres-type-ids").reshape(-1)
        r["rows"], r["image_token_id"] = n, int(cfg.image_token_id)
        r["type_ids_values"] = [int(v) for v in np.unique(typ)]
        r["image_pad_rows"] = int((ids[0] == cfg.image_token_id).sum())
        r["type_ids_nonzero_equal_image_pad_rows"] = bool(np.array_equal(typ[:n] != 0, (ids[0] == cfg.image_token_id).numpy()))
        sig = inspect.signature(Qwen3VLModel.get_rope_index)
        r["signature"] = [p for p in sig.parameters]
        kw = {"input_ids": ids, "image_grid_thw": grid, "attention_mask": torch.ones_like(ids)}
        if "video_grid_thw" in sig.parameters:
            kw["video_grid_thw"] = None
        if "mm_token_type_ids" in sig.parameters:
            kw["mm_token_type_ids"] = torch.from_numpy(typ[:n].reshape(1, -1)).long()
        kw = {k: v for k, v in kw.items() if k in sig.parameters}
        stub = Qwen3VLModel.__new__(Qwen3VLModel)  # the authors' methods with no weights loaded
        torch.nn.Module.__init__(stub)
        stub.config = cfg
        pos = Qwen3VLModel.get_rope_index(stub, **kw)
        pos = (pos[0] if isinstance(pos, (tuple, list)) else pos).long().numpy()
        dev = st("pos-ids")
        r["cpu_pos_shape"], r["dev_pos_shape"] = list(pos.shape), list(dev.shape)
        d = dev.reshape(3, -1)[:, :n].astype(np.int64)
        c = pos.reshape(3, -1)[:, :n]
        r["pos_ids_equal"] = bool(np.array_equal(c, d))
        if not r["pos_ids_equal"]:
            bad = np.nonzero((c != d).any(axis=0))[0]
            r["pos_ids_differ_rows"], r["first"] = int(bad.size), [int(v) for v in bad[:8]]
            r["cpu_at_first"], r["dev_at_first"] = c[:, bad[0]].tolist(), d[:, bad[0]].tolist()
        r["pos_max"] = [int(v) for v in c.max(axis=1)]
    except Exception as e:  # reported as not compared
        r["error"] = f"{type(e).__name__}: {e}"[:400]
    res["i_ids"] = r
    print("I", json.dumps(r))
    flush()

if "b" in PARTS:
    from safetensors import safe_open
    from transformers import AutoProcessor
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    cfg = Qwen3VLVisionConfig(**cfg_json["vision_config"])
    vis = Qwen3VLVisionModel(cfg).eval()
    sd = {}
    with safe_open(str(M / "text_encoder" / "model-00014-of-00014.safetensors"), "pt") as fh:
        for k in fh.keys():
            if k.startswith("model.visual."):
                sd[k[len("model.visual."):]] = fh.get_tensor(k)
    vis.load_state_dict(sd, strict=True)
    del sd
    vis = vis.to(torch.bfloat16)
    pix = torch.from_numpy(st("pixels")).to(torch.bfloat16)  # equal bit for bit to the authors' processor's (tower1305.py part p)
    grid = torch.from_numpy(st("grid-thw").reshape(-1, 3)).long()
    with torch.no_grad():
        out = vis(pix, grid_thw=grid)
    deep = out.deepstack_features
    merged = next(x for k, x in out.items() if isinstance(x, torch.Tensor) and x.shape[-1] == cfg.out_hidden_size)
    b = {"run_as": "torch.bfloat16 on the host"}
    for name, x in [("merged", merged)] + [(f"deep{i}", d) for i, d in enumerate(deep)]:
        x = x.float().numpy().reshape(-1, cfg.out_hidden_size)
        c = np.load(OUT / f"cpu-tower-{name}.npy", allow_pickle=False)
        d = st(f"tower-{name}").reshape(-1, x.shape[1])[: x.shape[0]]
        b[name] = {"host_bf16_vs_fp32": pair(c, x), "device_vs_host_bf16": pair(x, d)}
    res["b_bf16_tower"] = b
    print("B", json.dumps(b))
    flush()
print("done")
