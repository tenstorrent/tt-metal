# Task 1965 pairs: the same-noise pairs of an A/B job (round 1's timed clips; arm off = host LCM step, arm on =
# MINIMAX_H3_LCM_DEVICE_STEP=1). First-pass numbers (luma PSNR and PCC at the key frames from the device frames,
# PSNR over all frames of the exports, audio cosine) and one sheet a seed: off left, on right, |off - on| x 8 beside.
#   fasth3-cpu python pairs1965.py <out/label> <sheet folder>
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

KEYS_AT = (0, 8, 24, 120, 242)
SEEDS = (42, 43, 44)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else round(10 * np.log10(255.0**2 / mse), 2)


def read(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            return out
        out.append(frame)


def label(img, text):
    cv2.putText(img, text, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5)
    cv2.putText(img, text, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    return img


def main(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        y = [np.load(src / f"ykeys-{arm}-s{seed}.npy") for arm in ("off", "on")]
        au = [np.load(src / f"audio-{arm}-s{seed}.npy").astype(np.float64).ravel() for arm in ("off", "on")]
        clips = [read(src / f"clip-{arm}-s{seed}.mp4") for arm in ("off", "on")]
        assert len(clips[0]) == len(clips[1]) > max(KEYS_AT), (seed, len(clips[0]), len(clips[1]))
        per_frame = [psnr(a, b) for a, b in zip(*clips)]
        rows.append(
            {
                "seed": seed,
                "frames": len(clips[0]),
                "luma_psnr_keys_db": {k: psnr(y[0][i], y[1][i]) for i, k in enumerate(KEYS_AT)},
                "luma_pcc_keys": round(float(np.corrcoef(y[0].ravel(), y[1].ravel())[0, 1]), 5),
                "luma_mean_keys": [[round(float(a[i].mean()), 2) for i in range(len(KEYS_AT))] for a in y],
                "export_psnr_db": {"mean": round(float(np.mean(per_frame)), 2), "min": min(per_frame)},
                "export_psnr_min_at": int(np.argmin(per_frame)),
                "audio_cosine": round(
                    float(au[0] @ au[1] / (np.linalg.norm(au[0]) * np.linalg.norm(au[1]) + 1e-12)), 5
                ),
            }
        )
        lines = []
        for k in KEYS_AT:
            off, on = clips[0][k].copy(), clips[1][k].copy()
            gap = np.clip(cv2.absdiff(off, on).astype(np.int32) * 8, 0, 255).astype(np.uint8)
            lines.append(
                np.hstack(
                    [label(off, f"off  s{seed}  f{k}"), label(on, f"on  s{seed}  f{k}"), label(gap, "|off - on| x 8")]
                )
            )
        cv2.imwrite(str(dst / f"sheet-s{seed}.png"), np.vstack(lines))
        for arm in ("off", "on"):
            shutil.copyfile(src / f"clip-{arm}-s{seed}.mp4", dst / f"{arm}-s{seed}.mp4")
    (dst / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows:
        print("PAIR " + json.dumps(r))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
