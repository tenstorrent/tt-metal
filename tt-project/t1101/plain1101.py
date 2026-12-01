"""Task 1101: plain interpolation of a first-pass latent to the second pass's latent size (no learned upscaler).

    python -I plain1101.py --in p1-<arm>-<key>.safetensors --out up-b-<arm>-<key>.safetensors \
        --width 1344 --height 768 [--mode bicubic|trilinear] [--threads 4] --log plain.jsonl

Reads the first pass's denoised latent ([1, C, T, h, w], key "latent") and writes the latent of the target pixel size
([1, C, T, height/16, width/16], key "latent", the input's dtype). The frame axis is never resampled.
  bicubic    torch.nn.functional.interpolate(x, size=(H, W), mode="bicubic", align_corners=False, antialias=False),
             x = the latent with its frames as the batch axis ([T, C, h, w]): each frame is resized by itself
             (as task 1100's plain1100.py made its up-bic latents)
  trilinear  torch.nn.functional.interpolate(latent, size=(T, H, W), mode="trilinear", align_corners=False): the call
             of the pipeline's own low-res hand-off (only used if task 1100's verdict names it the better plain mode)
One line a latent in the log: shapes, sha256 heads, the seconds of the interpolation alone and of the whole call.
"""
import argparse
import hashlib
import json
import time

import torch
from safetensors.torch import load_file, save_file


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--mode", choices=("bicubic", "trilinear"), default="bicubic")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--log", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    latent = load_file(args.src)["latent"]
    dtype = latent.dtype
    x = latent.to(torch.float32)
    n, c, t, h, w = x.shape
    size = (args.height // 16, args.width // 16)
    assert n == 1 and args.height % 16 == 0 and args.width % 16 == 0, (x.shape, args.width, args.height)
    best = None
    for _ in range(3):  # the interpolation alone, best of 3 (the first call pays thread start)
        t1 = time.perf_counter()
        if args.mode == "bicubic":
            frames = x[0].permute(1, 0, 2, 3).contiguous()  # [T, C, h, w]
            up = torch.nn.functional.interpolate(frames, size=size, mode="bicubic", align_corners=False, antialias=False)
            up = up.permute(1, 0, 2, 3)[None].contiguous()
        else:
            up = torch.nn.functional.interpolate(x, size=(t, *size), mode="trilinear", align_corners=False)
        dt = time.perf_counter() - t1
        best = dt if best is None else min(best, dt)
    assert list(up.shape) == [1, c, t, *size], up.shape
    assert torch.isfinite(up).all()
    save_file({"latent": up.to(dtype)}, args.out)
    rec = {"in": args.src, "in_sha256": sha(args.src), "out": args.out, "out_sha256": sha(args.out), "mode": args.mode,
           "in_shape": [n, c, t, h, w], "out_shape": list(up.shape), "scale": [round(size[0] / h, 4), round(size[1] / w, 4)],
           "dtype": str(dtype), "threads": args.threads, "interpolate_s": round(best, 4),
           "call_s": round(time.perf_counter() - t0, 3), "in_std": round(float(x.std()), 4), "out_std": round(float(up.std()), 4),
           "at": time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600))}
    with open(args.log, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
