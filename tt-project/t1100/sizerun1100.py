"""Task 1100, upscaler-size: where the learned latent upscaler's host time goes, on a short slice (no device).

  tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1100/sizerun1100.py \
      --weights W.safetensors --in p1-046-fl-c4-s42.safetensors --frames 8 --json OUT.json

Loads the net exactly as task 1094 ran it (t1094/upscale1094.py load_model: the node's own module, fp32 on the CPU,
4 threads), runs VideoLatentResizer._forward_full once on the first --frames frames of a first-pass latent
([1, 24, T, 32, 56] to 48x84, no chunking: one frame-pass a frame) with a timer around each part, twice (the second
run is the one reported), and prints seconds a frame-pass by part beside the whole call. Nothing is written but the
JSON record; the upscaled slice is thrown away.
"""
import argparse
import collections
import contextlib
import importlib.util
import json
import os
import sys
import time

import torch
from safetensors.torch import load_file

T1094 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "t1094")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--out-hw", type=int, nargs=2, default=(48, 84))
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    spec = importlib.util.spec_from_file_location("upscale1094", os.path.join(T1094, "upscale1094.py"))
    up = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(up)
    t0 = time.perf_counter()
    model, cfg = up.load_model(args.weights)
    load_s = time.perf_counter() - t0
    x = load_file(args.src)["latent"].float()[:, :, : args.frames].contiguous()
    mean = torch.tensor(up.LATENTS_MEAN).view(1, -1, 1, 1, 1)
    std = torch.tensor(up.LATENTS_STD).view(1, -1, 1, 1, 1)
    x = (x - mean) / std
    r = model.resizer
    spent, calls, stack = collections.OrderedDict(), collections.Counter(), {}

    def watch(mod, part):
        def pre(m, inp):
            stack[id(m)] = time.perf_counter()

        def post(m, inp, out):
            spent[part] = spent.get(part, 0.0) + time.perf_counter() - stack.pop(id(m))
            calls[part] += 1

        mod.register_forward_pre_hook(pre)
        mod.register_forward_hook(post)

    hw_in = "x".join(map(str, x.shape[-2:]))
    hw_out = "x".join(map(str, args.out_hw))
    watch(r.conv_in, f"conv_in 24->640 3x3 at {hw_in}")
    for b in r.in_blocks:
        # inside a block: the two 3x3 convs apart from its norms, SiLU and scale/shift
        watch(b.in_layers[2], f"in blocks: 3x3 convs 640->640 at {hw_in}")
        watch(b.out_layers[2], f"in blocks: 3x3 convs 640->640 at {hw_in}")
        watch(b, f"in blocks: whole ({type(b).__name__}) at {hw_in}")
    if len(model.temporal_blocks) > 0:
        watch(model.temporal_blocks[0], f"temporal conv (k 5 over frames + 1x1) at {hw_in}")
    if r.post_up is not None:
        watch(r.post_up, f"post_up at {hw_out}")
    for b in r.out_blocks:
        watch(b.in_layers[2], f"out blocks: 3x3 convs 640->640 at {hw_out}")
        watch(b.out_layers[2], f"out blocks: 3x3 convs 640->640 at {hw_out}")
        watch(b, f"out blocks: whole ({type(b).__name__}) at {hw_out}")
    if len(model.temporal_blocks) > 1:
        watch(model.temporal_blocks[1], f"temporal conv (k 5 over frames + 1x1) at {hw_out}")
    watch(r.norm_out, f"norm_out at {hw_out}")
    watch(r.conv_out, f"conv_out 640->24 3x3 at {hw_out}")
    mid = r._upsample_mid

    def timed_mid(feat, size):
        t = time.perf_counter()
        y = mid(feat, size)
        part = f"middle resize of the 640-channel features {hw_in} -> {hw_out} (bilinear)"
        spent[part] = spent.get(part, 0.0) + time.perf_counter() - t
        calls[part] += 1
        return y

    r._upsample_mid = timed_mid
    tier = 1 if cfg.get("tier_dim", 0) > 0 else None
    runs = []
    with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
        for _ in range(2):
            spent.clear()
            calls.clear()
            t = time.perf_counter()
            y = model._forward_full(x, tuple(args.out_hw), tier=tier)
            whole = time.perf_counter() - t
            runs.append((whole, dict(spent), dict(calls)))
    whole, parts, n = runs[-1]
    f = args.frames
    top = {k: v for k, v in parts.items() if ": 3x3 convs" not in k}  # the convs are inside "whole" blocks
    assigned = sum(top.values())
    rec = {
        "weights": args.weights, "in": args.src, "frames": f, "shape_in": list(x.shape), "shape_out": list(y.shape),
        "cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        "threads": torch.get_num_threads(), "load_s": round(load_s, 2), "load1": round(os.getloadavg()[0], 1),
        "whole_call_s": round(whole, 3), "first_run_s": round(runs[0][0], 3),
        "s_a_frame_pass": round(whole / f, 4),
        "parts_s_a_frame_pass": {k: round(v / f, 4) for k, v in parts.items()},
        "parts_share_of_call": {k: round(v / whole, 4) for k, v in parts.items()},
        "calls": n, "unassigned_s_a_frame_pass": round((whole - assigned) / f, 4),
        "unassigned_is": "reshapes between frames-as-batch and 5-D, the embedding, timer overhead",
        "pst": time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600)),
    }
    with open(args.json, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
