"""Task 1463 step 2 (CPU only): Flash's two time embeddings and their mix, two ways, for the 6-forward grid.

  dev32  the land head's device path redone on the host: float32, the device's op order
         (Timesteps cos/sin -> linear_1 -> silu -> linear_2, then temb + (endpoint - temb) * gate).
  host64 head 8dd303a1d6d0's host class MiniMaxH3FlashTimeEmbedding, its source taken from git and run as it is.

Run:  python -I embed_cpu.py <tree with both heads in git> <flash folder> <out.json> [<out.pt>]
Weights are data: read with safetensors only, under python -I.
"""

import importlib.util
import json
import math
import re
import subprocess
import sys
import types
from dataclasses import dataclass  # noqa: F401  (the extracted class uses it)
from pathlib import Path

import torch
from safetensors import safe_open

TREE, FLASH, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT_PT = Path(sys.argv[4]) if len(sys.argv) > 4 else None
LAND, OLD = "10155687b2b4", "8dd303a1d6d0"
PKG = "models/tt_dit/pipelines/minimax_h3"
KEYFRAME_NOISE_AUG = 0.999  # packing.py MINIMAX_H3_KEYFRAME_NOISE_AUG
AUDIO_CONDITION_TIMESTEP = 1.0  # pipeline_minimax_h3.py MINIMAX_H3_AUDIO_CONDITION_TIMESTEP
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
GRID6 = (1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0)
KEYS = ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias")


def git_show(rev: str, path: str) -> str:
    return subprocess.run(["git", "-C", str(TREE), "show", f"{rev}:{path}"], check=True, capture_output=True, text=True).stdout


def load_pkg(rev: str):
    """scheduler.py and hyperflow_minimax_h3.py of one head as a stand-alone package (they import torch only)."""
    name = f"mh3_{rev}"
    pkg = types.ModuleType(name)
    pkg.__path__ = []
    sys.modules[name] = pkg
    for mod in ("scheduler", "hyperflow_minimax_h3"):
        spec = importlib.util.spec_from_loader(f"{name}.{mod}", loader=None)
        module = importlib.util.module_from_spec(spec)
        module.__package__ = name
        sys.modules[f"{name}.{mod}"] = module
        exec(compile(git_show(rev, f"{PKG}/{mod}.py"), f"{rev}:{mod}.py", "exec"), module.__dict__)
    return sys.modules[f"{name}.scheduler"], sys.modules[f"{name}.hyperflow_minimax_h3"]


def levels(rev: str):
    """Per step (t, r) of every slot kind, as the head's pipeline builds them (step_levels)."""
    scheduler, hyperflow = load_pkg(rev)
    contract = hyperflow.MiniMaxH3HyperFlow(version="flash", gate=GATE, sigmas=GRID6, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT)
    out = {}
    scheds = {}
    for kind, shift in (("video", VIDEO_SHIFT), ("audio", AUDIO_SHIFT)):
        s = scheduler.MiniMaxH3Scheduler(shift=shift)
        s.set_timesteps(sigmas=contract.modality_sigmas(shift))
        scheds[kind] = s
        out[kind] = (s.timesteps.clone(), contract.endpoints(s.sigmas))
    t = scheds["video"].timesteps
    cond = torch.tensor([max(float(x), KEYFRAME_NOISE_AUG) for x in t], dtype=torch.float32)
    out["condition_video"] = (cond, cond.clone())  # conditioning slots keep r == t
    one = torch.full((len(t),), AUDIO_CONDITION_TIMESTEP, dtype=torch.float32)
    out["condition_audio"] = (one, one.clone())
    return out


def read_state(prefix: str) -> dict[str, torch.Tensor]:
    directory = FLASH / "fl2va_bf16"
    index = json.loads((directory / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    state = {}
    for key in KEYS:
        with safe_open(directory / index[prefix + key], framework="pt") as f:
            state[key] = f.get_tensor(prefix + key)
    return state


def dev32(t, r, time, endpoint, gate):
    """The land head's device op order in host float32. Returns every stage."""
    half = 128
    factor = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / (half - 0))

    def proj(x):
        emb = 1 * x.float().reshape(-1, 1) * factor
        return torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)

    def embed(state, p):
        hidden = torch.nn.functional.silu(p @ state["linear_1.weight"].float().T + state["linear_1.bias"].float())
        return hidden, hidden @ state["linear_2.weight"].float().T + state["linear_2.bias"].float()

    pt, pr = proj(t), proj(r)
    ht, et = embed(time, pt)
    hr, er = embed(endpoint, pr)
    mix = et + (er - et) * gate
    return {"proj_t": pt, "proj_r": pr, "hidden_t": ht, "hidden_r": hr, "emb_t": et, "emb_r": er, "mix": mix}


def host64_stages(cls_obj, t, r):
    pt, pr = cls_obj.project(t), cls_obj.project(r)

    def embed(state, p):
        hidden = torch.nn.functional.silu(p @ state["linear_1.weight"].double().T + state["linear_1.bias"].double())
        return hidden, hidden @ state["linear_2.weight"].double().T + state["linear_2.bias"].double()

    ht, et = embed(cls_obj.time, pt)
    hr, er = embed(cls_obj.endpoint, pr)
    return {"proj_t": pt, "proj_r": pr, "hidden_t": ht, "hidden_r": hr, "emb_t": et, "emb_r": er, "mix": et + cls_obj.gate * (er - et)}


config = json.loads((FLASH / "fl2va_bf16" / "config.json").read_text())
GATE, WIDTH = float(config["hyperflow_gate"]), int(config["time_embed_dim"])
time_state, endpoint_state = read_state("time_embedder."), read_state("endpoint_time_embedder.")

source = git_show(OLD, f"{PKG}/pipeline_minimax_h3_flash.py")
match = re.search(r"^@dataclass\(frozen=True\)\nclass MiniMaxH3FlashTimeEmbedding:.*?(?=^\S)", source, re.S | re.M)
namespace = {"torch": torch, "dataclass": dataclass}
exec("from __future__ import annotations\n" + match.group(0), namespace)
Host = namespace["MiniMaxH3FlashTimeEmbedding"]
host = Host(time=time_state, endpoint=endpoint_state, gate=GATE, width=WIDTH)

land_levels, old_levels = levels(LAND), levels(OLD)
report = {
    "gate": GATE,
    "time_embed_dim": WIDTH,
    "stored_dtype": {k: str(v.dtype) for k, v in time_state.items()},
    "stored_dtype_endpoint": {k: str(v.dtype) for k, v in endpoint_state.items()},
    "shapes": {k: list(v.shape) for k, v in time_state.items()},
    "levels": {},
    "inputs_equal_between_heads": True,
    "rows": [],
}
dump = {}
worst = {"rel_to_row_max": 0.0, "where": None}
for kind, (t, r) in land_levels.items():
    t_old, r_old = old_levels[kind]
    same = bool(torch.equal(t, t_old) and torch.equal(r, r_old))
    report["inputs_equal_between_heads"] &= same
    report["levels"][kind] = {"t": [float(x) for x in t], "r": [float(x) for x in r], "same_as_old_head": same}
    a = dev32(t, r, time_state, endpoint_state, GATE)
    b = host64_stages(host, t, r)
    whole = host(t, r)  # the class's own __call__ (float32 out, padded to width)
    assert torch.allclose(whole.double(), b["mix"], rtol=0, atol=1e-6), "stage split differs from the class's __call__"
    for stage in a:
        diff = (a[stage].double() - b[stage]).abs()
        scale = b[stage].abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
        rel = diff / scale
        row = {
            "slot": kind,
            "stage": stage,
            "max_abs": float(diff.max()),
            "mean_abs": float(diff.mean()),
            "max_rel_to_row_max": float(rel.max()),
            "mean_rel_to_row_max": float(rel.mean()),
            "row_max_abs": float(b[stage].abs().max()),
        }
        report["rows"].append(row)
        if stage == "mix" and row["max_rel_to_row_max"] > worst["rel_to_row_max"]:
            worst = {"rel_to_row_max": row["max_rel_to_row_max"], "where": kind}
        dump[f"{kind}/{stage}"] = b[stage]
    dump[f"{kind}/t"], dump[f"{kind}/r"] = t, r
    # How far apart the mix and the plain time embedding are: the size of what the mix adds.
    report["levels"][kind]["mix_minus_emb_t_max_abs"] = float((b["mix"] - b["emb_t"]).abs().max())
    report["levels"][kind]["mix_host64"] = [[round(float(x), 6) for x in row] for row in b["mix"]]
report["largest_rel_diff_of_mix"] = worst
OUT.write_text(json.dumps(report, indent=1))
if OUT_PT is not None:
    torch.save(dump, OUT_PT)
print(json.dumps({k: report[k] for k in ("gate", "time_embed_dim", "stored_dtype", "stored_dtype_endpoint", "shapes", "inputs_equal_between_heads", "largest_rel_diff_of_mix")}))
for kind in report["levels"]:
    print(kind, "t", [round(x, 6) for x in report["levels"][kind]["t"]], "r", [round(x, 6) for x in report["levels"][kind]["r"]])
for row in report["rows"]:
    print(f"{row['slot']:16s} {row['stage']:9s} max_abs {row['max_abs']:.3e} mean_abs {row['mean_abs']:.3e} max_rel {row['max_rel_to_row_max']:.3e} row_max {row['row_max_abs']:.4f}")
