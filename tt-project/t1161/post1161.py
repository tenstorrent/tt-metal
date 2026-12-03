#!/usr/bin/env python3
"""t1161: the mechanical reading of the fix job (chain fx, blx04 job 301), so the wake after it reads pictures and numbers.

  post1161.py <out folder>      CPU only; start it through fasth3-cpu with python_env's python, -I

Per case (c4 text seed 42, ex4 hedgehog start frame seed 44), five clips from one start noise, each exported from its
lossless frames with x264 veryfast crf 17, no sharpening: the authors' code on CPU, tt-metal main, ours with every
optimization off before the fix, the same with the fix (host float32 time embedding), ours as served on 3159993419c8.
Writes clips/, pairs/ (the authors' clip left), diff/ (difference video of each clip), strips/, look/, FIX.txt, fix.json.
The rule in PASS-RULE.txt (written before the job) is applied as written; the numbers are aids beside the pictures.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1124")
import sheet1124 as s  # noqa: E402
from method1124 import difference_video, lines, method  # noqa: E402

D, R = Path("/home/smarton/fasth3/data/t1124"), Path("/home/smarton/fasth3/data/t1161")
MODEL = Path("/home/smarton/models/minimax-h3/transformer")
CASES = {  # case: (reference folder, {column: clip stem})
    "c4": ("ref-r3", {"main": D / "out/lx.e/lx.e-c4-s42", "before": R / "out/lx.d/lx.d-c4-s42-own",
                      "fix": R / "out/lx.d/lx.d-c4-s42-fix", "served": D / "out/lx.s/lx.s-c4-s42"}),
    "ex4": ("ref-ex4-lx", {"main": D / "out/lx.e/lx.e-ex4-s44", "before": D / "out/lx.d/lx.d-ex4-s44",
                           "fix": R / "out/lx.d/lx.d-ex4-s44-fix", "served": D / "out/lx.s/lx.s-ex4-s44"}),
}
FACTS = ("job", "tree", "pattern_ran", "sol_schedule", "ring_matmul_lofi", "render_s", "step_s", "switches", "request_env")


def rel(a, b):
    return round(float((a.double() - b.double()).norm() / b.double().norm()), 4)


def forward1(stem):
    """Forward 1's update of the text clip against r3's: video and audio rows (split1161.py's `device`)."""
    f0, f1 = (torch.load(D / f"ref-r3/forward0{i}.pt", weights_only=True) for i in (0, 1))
    out = {}
    for key, name, width in (("x", ".fwd.pt", 96), ("xa", ".afwd.pt", 32)):
        a, b = (f[key].double().reshape(-1, width) for f in (f0, f1))
        ours = torch.load(stem.with_name(stem.name + name), weights_only=True)[0].double().reshape(-1, width)[: a.shape[0]]
        out["video" if key == "x" else "audio"] = rel(ours - a, b - a)
    return out


def embedder(dump):
    """The device's time embedder at t = 0, op by op, each op against float32 torch on the device's own input to it."""
    from safetensors import safe_open
    index = json.loads((MODEL / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    w = {}
    for key in ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias"):
        with safe_open(MODEL / index[f"time_embedder.{key}"], framework="pt", device="cpu") as f:
            w[key] = f.get_tensor(f"time_embedder.{key}").float()
    d = {k: v.float().reshape(-1) for k, v in torch.load(dump, weights_only=True).items()}
    half = w["linear_1.weight"].shape[1] // 2
    proj = torch.cat([torch.ones(half), torch.zeros(half)])  # cos then sin of t = 0
    silu = torch.nn.functional.silu
    host1 = proj @ w["linear_1.weight"].T + w["linear_1.bias"]
    host = silu(host1) @ w["linear_2.weight"].T + w["linear_2.bias"]
    return {"proj": rel(d["proj"], proj),
            "linear_1_on_device_proj": rel(d["linear_1"], d["proj"] @ w["linear_1.weight"].T + w["linear_1.bias"]),
            "silu_on_device_linear_1": rel(d["silu"], silu(d["linear_1"])),
            "linear_2_on_device_silu": rel(d["linear_2"], d["silu"] @ w["linear_2.weight"].T + w["linear_2.bias"]),
            "linear_1_against_host": rel(d["linear_1"], host1), "silu_against_host": rel(d["silu"], silu(host1)),
            "linear_2_against_host": rel(d["linear_2"], host),
            # what each op's own error alone does to the embedding: the host chain with only that op's device output
            "embedding_with_only_device_silu_error": rel(
                (silu(host1) + d["silu"] - silu(d["linear_1"])) @ w["linear_2.weight"].T + w["linear_2.bias"], host),
            "embedding_with_only_device_linear_1_error": rel(
                silu(host1 + d["linear_1"] - (d["proj"] @ w["linear_1.weight"].T + w["linear_1.bias"]))
                @ w["linear_2.weight"].T + w["linear_2.bias"], host)}


def main():
    out = Path(sys.argv[1])
    for sub in ("clips", "pairs", "diff", "strips", "look"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    result, text = {}, []
    for case, (ref, cols) in CASES.items():
        got = {}
        for name, src in (("authors", ("png", D / ref)), *((n, ("yuv", stem)) for n, stem in cols.items())):
            if src[0] == "yuv" and not (Path(f"{src[1]}.json").exists() and Path(f"{src[1]}.yuv").exists()):
                text.append(f"{case} {name}: no clip at {src[1]}")
                continue
            clip = out / "clips" / f"{case}.{name}.mp4"
            s.export(*src, clip)
            got[name] = (src, clip, s.decode(clip))
        entry = result[case] = {}
        for name, ((kind, src), clip, frames) in got.items():
            cell = entry[name] = {"clip": str(clip), "source": str(src)}
            cell["method"] = method(clip, s.PICTURE.get(case), still_camera=case == "ex4")
            difference_video(frames, out / "diff" / f"{case}.{name}.mp4")
            s.tiles([frames[i] for i in s.STRIP], 5).save(out / "strips" / f"{case}.{name}.jpg", quality=92)
            if kind == "yuv":
                rec = json.loads(Path(f"{src}.json").read_text())
                cell["record"] = {k: rec[k] for k in FACTS if k in rec}
                cell["psnr_against_authors"] = s.psnr(frames, got["authors"][2])
                cell["latents_against_authors"] = s.latents(D / ref, src)
                s.pair(got["authors"][2], "authors' code, CPU", frames, name, out / "pairs" / f"{case}.authors-vs-{name}.mp4")
        if "before" in got and "fix" in got:
            entry["fix"]["psnr_against_before"] = s.psnr(got["fix"][2], got["before"][2])
            s.pair(got["before"][2], "before the fix", got["fix"][2], "with the fix", out / "pairs" / f"{case}.before-vs-fix.mp4")
        ys = {name: s.luma(v[2]) for name, v in got.items()}
        for sheet, picks in (("start", (0, 2, 8, 24)), ("mid", (58, 60, 62, 64))):
            s.tiles([s.tag(v[2][i], f"{name} f{i}") for name, v in got.items() for i in picks], 4).save(out / "look" / f"{case}.{sheet}.png")
        s.tiles([s.tag(s.gray(np.abs(y[i + 1] - y[i]), 8), f"{name} |f{i + 1}-f{i}| x8") for name, y in ys.items()
                 for i in (58, 60, 62, 64)], 4).save(out / "look" / f"{case}.change.png")
        for name, cell in entry.items():
            text.append(f"== {case} {name}: {cell['source']}")
            if "record" in cell:
                text.append(f"   record: {json.dumps(cell['record'])[:900]}")
                text.append(f"   PSNR against the authors' clip: {cell['psnr_against_authors']}"
                            + (f"; against before: {cell['psnr_against_before']}" if "psnr_against_before" in cell else ""))
                for row in (cell["latents_against_authors"] or [])[1:]:
                    text.append(f"   forward {row['after_forward']}: update rel rms {row['update_rel_rms']} pcc {row['update_pcc']}; "
                                f"state rel rms {row['state_rel_rms']}")
            text += [f"   {line}" for line in lines(cell["method"])]
    rule = {"forward1_before": forward1(CASES["c4"][1]["before"])}
    fix = CASES["c4"][1]["fix"]
    if fix.with_name(fix.name + ".fwd.pt").exists():
        rule["forward1_fix"] = f = forward1(fix)
        db = {c: (result[c].get("fix", {}).get("psnr_against_authors", {}).get("mean"),
                  result[c].get("before", {}).get("psnr_against_authors", {}).get("mean")) for c in CASES}
        rule["db_fix_before"] = db
        rule["part1_forward1"] = f["video"] <= 0.229 and f["audio"] <= 0.096
        rule["part2_clips"] = all(a is not None and b is not None and a >= b - 0.3 for a, b in db.values())
        rule["passes"] = rule["part1_forward1"] and rule["part2_clips"]
        rule["closes_the_gap"] = f["video"] <= 0.15
    dump = R / "out/lx.d/lx.d-embedder-t0.pt"
    if dump.exists():
        result["embedder_t0"] = embedder(dump)
    elif dump.with_suffix(".err").exists():
        result["embedder_t0"] = {"error": dump.with_suffix(".err").read_text().strip()}
    result["rule"] = rule
    (out / "fix.json").write_text(json.dumps(result, indent=1) + "\n")
    text = [f"RULE (PASS-RULE.txt as written): {json.dumps(rule)}", f"device embedder at t = 0, rel rms: {json.dumps(result.get('embedder_t0'))}", *text]
    (out / "FIX.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text[:2]))


if __name__ == "__main__":
    main()
