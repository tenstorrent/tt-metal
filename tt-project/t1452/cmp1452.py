# FastH3 task 1452: the Beanfield smoke clip against its blx04 twin (1344x768 yuv420 files, 243 frames).
#   cmp1452.py pick CLIP.yuv OUT.npz           frames 0,8,24,120,240 (whole yuv420 frames), the file's sha256 and
#                                              the frame-to-frame change of three windows over the whole clip
#   cmp1452.py rows TWIN.npz BOX.npz OUT.jpg   rows per frame (PSNR of Y, luma, window detail) and one crop pair
# numpy only (PIL for the crop pair); run with python -I. Windows as in task 1422's look1422.py.
import hashlib
import sys

import numpy as np

W, H = 1344, 768
FB = W * H * 3 // 2
PICK = (0, 8, 24, 120, 240)
WIN = {"sign": (1150, 300, 192, 192), "leaves": (0, 270, 192, 192), "fur": (100, 330, 320, 240)}


def cut(y, name):
    x0, y0, w, h = WIN[name]
    return y[y0 : y0 + h, x0 : x0 + w].astype(np.float32)


def detail(a):  # mean absolute Laplacian: hair-scale detail
    return float(np.abs(4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]).mean())


def pick(src, out):
    sha, keep, prev, change, n = hashlib.sha256(), {}, None, {k: [] for k in WIN}, 0
    with open(src, "rb") as f:
        while True:
            b = f.read(FB)
            if len(b) < FB:
                break
            sha.update(b)
            y = np.frombuffer(b, np.uint8, W * H).reshape(H, W)
            if n in PICK:
                keep["f%d" % n] = np.frombuffer(b, np.uint8).copy()
            cur = {k: cut(y, k) for k in WIN}
            if prev is not None:
                for k in WIN:
                    change[k].append(float(np.abs(cur[k] - prev[k]).mean()))
            prev, n = cur, n + 1
    np.savez_compressed(out, frames=n, sha256=sha.hexdigest(), **keep, **{"change_" + k: np.array(v, np.float32) for k, v in change.items()})
    print("pick: %d frames, sha256 %s, change sign %.3f leaves %.3f fur %.3f" % (
        n, sha.hexdigest()[:16], *(float(np.mean(change[k])) for k in ("sign", "leaves", "fur"))))


def rows(a, b, out):
    A, B = np.load(a), np.load(b)
    print("frames twin %d box %d; whole file %s" % (int(A["frames"]), int(B["frames"]),
          "identical (sha256)" if str(A["sha256"]) == str(B["sha256"]) else "differs"))
    for k in WIN:
        print("change frame to frame, %s window: twin %.3f box %.3f" % (k, A["change_" + k].mean(), B["change_" + k].mean()))
    pair = None
    for n in PICK:
        ya, yb = (X["f%d" % n][: W * H].reshape(H, W) for X in (A, B))
        d = ya.astype(np.float32) - yb.astype(np.float32)
        mse = float((d * d).mean())
        psnr = 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)
        print("frame %3d: PSNR(Y) %.1f dB, luma twin %.2f box %.2f, fur detail twin %.2f box %.2f, sign detail twin %.2f box %.2f" % (
            n, psnr, ya.mean(), yb.mean(), detail(cut(ya, "fur")), detail(cut(yb, "fur")), detail(cut(ya, "sign")), detail(cut(yb, "sign"))))
        if n == 24:
            pair = np.hstack([np.hstack([cut(ya, k), cut(yb, k)])[:192] for k in ("fur", "sign")])
    from PIL import Image

    Image.fromarray(pair.astype(np.uint8)).resize((pair.shape[1] * 2, pair.shape[0] * 2), Image.LANCZOS).save(out, quality=90)
    print("crop pair (frame 24, 2x: fur twin | fur box | sign twin | sign box):", out)


if __name__ == "__main__":
    {"pick": pick, "rows": rows}[sys.argv[1]](*sys.argv[2:])
