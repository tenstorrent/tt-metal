#!/usr/bin/env python3
"""Task 1125 (a): what ComfyUI's own loader hands its model for a 10Eros-Max (ErosMax) file, against what
our converter (convert_comfy_minimax_h3.py) hands ours, tensor by tensor. CPU only, no forward of the model.

ComfyUI side: comfy.sd.load_diffusion_model on the file, then the model's own state_dict() (parameters and
buffers after its load), and its log lines about missing and unexpected keys.
Our side: every tensor of the file through convert_comfy_state_dict, one key at a time.
Each of our tensors is mapped back to ComfyUI's name and row order by the rule written in this file (not by
the converter), and compared in fp32: name, shape, dtype on each side, largest absolute difference.

Beside the tensors, the three things a tensor compare cannot show:
- qkv split and the SwiGLU half order, by running ComfyUI's own Attention.qkv_proj and MLP of blocks 0 and
  49 on a random input against the same maths done with our converted tensors in our model's convention
  (`up, gate = proj(x).chunk(2); up * silu(gate)`, transformer_block_minimax_h3.py:209);
- the time-embedding curve lookup (ComfyUI `_time_embedding` against our `adaln_curve_embedding`);
- rope.inv_freq, which ComfyUI reads from the file and ours computes (packing.py:376).

Run with `python -I` from a folder that is not the clone; ComfyUI is not ours and is only called.
"""
import argparse
import importlib.util
import json
import logging
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--comfy", required=True)
ap.add_argument("--unet", required=True)
ap.add_argument("--converter", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()

sys.argv = [sys.argv[0], "--cpu", f"--{a.dtype}-unet", "--disable-dynamic-vram"]
sys.path.insert(0, a.comfy)
os.makedirs(a.out, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(a.out, "run.log"), "a")


def say(text):
    line = f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC +{time.time() - T0:5.0f}s] {text}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import torch  # noqa: E402

torch.set_num_threads(a.threads)
torch.manual_seed(0)

comfy_log = []


class Keep(logging.Handler):
    def emit(self, record):
        try:
            comfy_log.append(f"{record.levelname}: {record.getMessage()}"[:4000])
        except Exception as exc:  # a log line must never stop the compare
            comfy_log.append(f"log line lost: {exc!r}")


logging.getLogger().addHandler(Keep())
logging.getLogger().setLevel(logging.INFO)

import comfy.sd  # noqa: E402
from safetensors import safe_open  # noqa: E402

spec = importlib.util.spec_from_file_location("conv1125", a.converter)
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)

say(f"ComfyUI loads {a.unet} ({a.dtype} storage)")
patcher = comfy.sd.load_diffusion_model(a.unet)
dm = patcher.model.diffusion_model
csd = dm.state_dict()
say(f"ComfyUI model: {type(dm).__name__}, {len(csd)} tensors in its state_dict")
cfg = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in patcher.model.model_config.unet_config.items()}

rows, dropped, only_ours = [], [], []
seen = set()
ours_cache = {}
KEEP = ("blocks.0.attn.qkv_proj.weight", "blocks.0.mlp.fc1.weight", "blocks.0.mlp.fc2.weight",
        "blocks.49.attn.qkv_proj.weight", "blocks.49.mlp.fc1.weight", "blocks.49.mlp.fc2.weight")
with safe_open(a.unet, "pt") as f:
    meta = f.metadata() or {}
    keys = sorted(f.keys())
    say(f"file: {len(keys)} tensors")
    for n, key in enumerate(keys):
        t = f.get_tensor(key)
        file_dtype, file_shape = str(t.dtype).replace("torch.", ""), list(t.shape)
        ours = conv.convert_comfy_state_dict({key: t})
        if not ours:
            c = csd.get(key)
            dropped.append({
                "file": key, "shape": file_shape, "dtype": file_dtype,
                "comfy_has": c is not None,
                "comfy_dtype": None if c is None else str(c.dtype).replace("torch.", ""),
                "comfy_equals_file": None if c is None else bool(torch.equal(c.float(), t.float())),
                "values": t.float().flatten().tolist() if t.numel() <= 16 else None,
            })
            continue
        if key in KEEP:
            ours_cache.update({k: v.float().clone() for k, v in ours.items()})
        names = list(ours)
        # back to ComfyUI's name and row order, by this file's own rule
        if key.endswith("qkv_proj.weight"):
            stem = conv.comfy_key_to_diffusers(key)[: -len("qkv_proj.weight")]
            back = torch.cat([ours[f"{stem}to_{p}.weight"] for p in "qkv"], dim=0)
        elif ".mlp.fc1." in key:
            value, gate = ours[names[0]].chunk(2, dim=0)      # ours: [up; gate]
            back = torch.cat([gate, value], dim=0)            # ComfyUI: [gate; up] (comfy/ops.py _swiglu_eager)
        else:
            back = ours[names[0]]
        c = csd.get(key)
        if c is None:
            only_ours.append({"file": key, "ours": names, "shape": file_shape})
            continue
        seen.add(key)
        row = {"file": key, "ours": names, "shape": file_shape, "file_dtype": file_dtype,
               "comfy_shape": list(c.shape), "comfy_dtype": str(c.dtype).replace("torch.", ""),
               "ours_dtype": str(ours[names[0]].dtype).replace("torch.", ""),
               "ours_shapes": [list(ours[k].shape) for k in names]}
        if list(c.shape) != list(back.shape):
            row["max_abs_diff"] = None
        else:
            cf, bf = c.float(), back.float()
            row["max_abs_diff"] = float((cf - bf).abs().max())
            row["abs_max"] = float(cf.abs().max())
            row["comfy_equals_file"] = bool(torch.equal(cf, t.float()))
            del cf, bf
        rows.append(row)
        del t, ours, back
        if n % 60 == 0:
            say(f"  {n}/{len(keys)} {key}")
only_comfy = [{"comfy": k, "shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")} for k, v in csd.items() if k not in seen]
differ = [r for r in rows if r["max_abs_diff"] is None or r["max_abs_diff"] != 0.0]
say(f"compared {len(rows)}; differ {len(differ)}; dropped by ours {len(dropped)}; only ComfyUI {len(only_comfy)}; only ours {len(only_ours)}")

# --- functional checks ---------------------------------------------------------------------------
func = {}
try:
    silu = torch.nn.functional.silu
    for b in (0, 49):
        blk = dm.blocks[b]
        hidden = blk.attn.qkv_proj.weight.shape[1]
        x = torch.randn(1, 6, hidden, dtype=torch.float32)
        with torch.no_grad():
            third = blk.attn.qkv_proj.weight.shape[0] // 3
            cq, ck, cv = blk.attn.qkv_proj(x).float().split(third, dim=-1)
            p = f"transformer_blocks.{b}.attn."
            oq, ok, ov = (x @ ours_cache[p + f"to_{n}.weight"].T for n in "qkv")
            func[f"block{b}.qkv"] = {"max_abs_diff": float(max((cq - oq).abs().max(), (ck - ok).abs().max(), (cv - ov).abs().max())),
                                     "abs_max": float(cq.abs().max())}
            cm = blk.mlp(x.clone()).float()
            w1 = ours_cache[f"transformer_blocks.{b}.ff.net.0.proj.weight"]
            w2 = ours_cache[f"transformer_blocks.{b}.ff.net.2.weight"]
            up, gate = (x @ w1.T).chunk(2, dim=-1)
            om = (up * silu(gate)) @ w2.T
            wrong = (gate * silu(up)) @ w2.T
            func[f"block{b}.mlp"] = {"max_abs_diff": float((cm - om).abs().max()), "abs_max": float(cm.abs().max()),
                                     "max_abs_diff_if_halves_were_swapped": float((cm - wrong).abs().max())}
    say(f"functional: {json.dumps(func)}")
except Exception as exc:
    func["error"] = repr(exc)
    say(f"functional check failed: {exc!r}")

curve = {}
try:
    with safe_open(a.unet, "pt") as f:
        table = f.get_tensor(conv.CURVE_TABLE_KEY).float()      # pipeline_minimax_h3.py:1050
    grid = table.shape[0]
    ts = torch.cat([torch.linspace(0, 1, 20001), torch.linspace(0, 1, grid), torch.tensor([-0.1, 1.1])])
    with torch.no_grad():
        c = dm._time_embedding(ts.tolist(), torch.device("cpu"), torch.float32).float()
        o = conv.adaln_curve_embedding(table, ts)
    curve = {"points": int(ts.numel()), "max_abs_diff": float((c - o).abs().max()), "abs_max": float(c.abs().max()),
             "comfy_table_dtype": str(dm.adaln_t_table.dtype).replace("torch.", ""),
             "comfy_table_equals_file": bool(torch.equal(dm.adaln_t_table.float(), table))}
    say(f"curve lookup: {json.dumps(curve)}")
except Exception as exc:
    curve["error"] = repr(exc)
    say(f"curve check failed: {exc!r}")

rope = {}
try:
    with safe_open(a.unet, "pt") as f:
        file_inv = f.get_tensor("rope.inv_freq")
    comfy_inv = dm.rope.inv_freq.detach().float()
    n = comfy_inv.numel()
    ours_inv = 1.0 / (10000.0 ** (torch.arange(0, 2 * n, 2, dtype=torch.float32) / (2 * n)))   # packing.py:376
    rel = ((comfy_inv - ours_inv) / ours_inv)
    rope = {"file_dtype": str(file_inv.dtype).replace("torch.", ""), "comfy_dtype": str(dm.rope.inv_freq.dtype).replace("torch.", ""),
            "comfy_equals_file": bool(torch.equal(comfy_inv, file_inv.float())),
            "file": file_inv.float().tolist(), "ours": ours_inv.tolist(), "relative_diff": rel.tolist(),
            "max_relative_diff": float(rel.abs().max()),
            "angle_error_rad_at_position": {str(p): float(((comfy_inv - ours_inv) * p).abs().max()) for p in (8, 16, 24, 32, 42, 48, 64, 84, 128)}}
    say(f"rope: max relative difference {rope['max_relative_diff']:.3e}; angle error {rope['angle_error_rad_at_position']}")
except Exception as exc:
    rope["error"] = repr(exc)
    say(f"rope check failed: {exc!r}")

pdd = {
    "video_out_rows": list(csd["final_layer.video_out.weight"].shape),
    "audio_out_rows": list(csd["final_layer.audio_out.weight"].shape),
    "comfy_pdd_steps": int(getattr(dm.final_layer, "pdd_steps", 0) or 0) or cfg.get("pdd_steps"),
    "ours_pdd_contract": conv.pdd_contract(meta),
    "metadata_has_source_inference_contract": "source_inference_contract" in meta,
    "metadata_has_config": "config" in meta,
}
out = {"unet": a.unet, "comfy_storage": a.dtype, "comfy_unet_config": cfg, "metadata": meta,
       "compared": len(rows), "differ": differ, "dropped_by_ours": dropped, "only_comfy": only_comfy, "only_ours": only_ours,
       "functional": func, "curve": curve, "rope": rope, "pdd": pdd, "comfy_log": comfy_log,
       "comfy_dtypes": sorted({(r["comfy_dtype"]) for r in rows}),
       "comfy_fp32_tensors": [r["file"] for r in rows if r["comfy_dtype"] == "float32"][:80],
       "rows": rows}
with open(os.path.join(a.out, "loader-compare.json"), "w") as fh:
    json.dump(out, fh, indent=1, default=str)
say(f"wrote {os.path.join(a.out, 'loader-compare.json')}")
say("LOADERCMP DONE")
