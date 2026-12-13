"""last1717b.py <last picture> <clip.mp4>...: PSNR (dB, BGR, 8 bit) of each clip's last frame against the last picture
(RULE-padding.txt line 6). One JSON line a clip."""
import json
import sys

import cv2
import numpy as np


def last_frame(path):
    cap = cv2.VideoCapture(path)
    frame = None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frame = f
    cap.release()
    return frame


def main(pic, clips):
    ref = cv2.imread(pic)
    for c in clips:
        f = last_frame(c)
        if f is None or ref is None:
            print(json.dumps({"clip": c, "measure": "last_frame_psnr", "error": "no frame or no picture"}))
            continue
        r = (
            cv2.resize(ref, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_AREA)
            if ref.shape[:2] != f.shape[:2]
            else ref
        )
        mse = float(np.mean((f.astype(np.float64) - r.astype(np.float64)) ** 2))
        psnr = 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)
        print(
            json.dumps(
                {
                    "clip": c,
                    "measure": "last_frame_psnr",
                    "psnr_db": round(float(psnr), 3),
                    "resized_picture": ref.shape[:2] != f.shape[:2],
                }
            )
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
