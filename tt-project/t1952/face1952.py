"""Task 1952, order of message id 6556: is the card's ref2va file softer at frame 24, or does it move earlier?

Streamer scene, seeds 42-44, hybrid (left) against the card's file (right) from the same noise, the split as served
(b2) and one pass of 4 forwards (b1). Per clip: the face window (Haar detector per frame, a square of 1.5 x the
start frame's face box, so it follows the head) at frames 0 / 8 / 24 / 120 / 230 with its sharpness (variance of
the Laplacian of the luma, `lap` of h3_clip_measures.py, raw export, no resize) and the share of pixels that moved
against frame 0 (|luma change| > 16 grey levels), whole frame and face window. Writes the full-resolution face crops
at frames 24 and 120, the frames 24 / 120 / 230 side by side, rows.jsonl and index.html to the sheet folder.

    fasth3-cpu python -I face1952.py <out folder>
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1952/models/tt_dit/tests/models/ltx/tools")
from h3_clip_measures import lap  # noqa: E402

Q = "/home/smarton/fasth3/data/t1952/out"
FORMS = {
    "split": ("b2-a/voice/clip-st-s{}.mp4", "b2-r/voice/clip-st-s{}.mp4"),
    "onepass4": ("b1-a/voice/clip-s4l-s{}.mp4", "b1-r/voice/clip-s4l-s{}.mp4"),
}
FORM_NAMES = {"split": "split as served", "onepass4": "one pass, 4 forwards"}
SEEDS = (42, 43, 44)
FRAMES = (0, 8, 24, 120, 230)
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")


def frames_of(path):
    cap, out, i = cv2.VideoCapture(path), {}, 0
    while i <= max(FRAMES):
        ok, f = cap.read()
        if not ok:
            break
        if i in FRAMES:
            out[i] = f
        i += 1
    cap.release()
    return out


def face(gray):
    boxes = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(80, 80))
    return max(boxes, key=lambda b: b[2] * b[3]) if len(boxes) else None


def square(box, side, w, h):
    cx, cy = box[0] + box[2] // 2, box[1] + box[3] // 2
    x, y = min(max(cx - side // 2, 0), w - side), min(max(cy - side // 2, 0), h - side)
    return int(x), int(y), side


def label(img, text):
    bar = np.full((34, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def main(out):
    rows, html = [], []
    for form, pair in FORMS.items():
        for seed in SEEDS:
            clips = {
                "hybrid": frames_of(f"{Q}/{pair[0].format(seed)}"),
                "card": frames_of(f"{Q}/{pair[1].format(seed)}"),
            }
            gray0 = cv2.cvtColor(clips["hybrid"][0], cv2.COLOR_BGR2GRAY)
            h, w = gray0.shape
            box0 = face(gray0)
            side = int(1.5 * max(box0[2], box0[3])) // 2 * 2
            crops, small = {}, {}
            for arm, fr in clips.items():
                g0 = cv2.cvtColor(fr[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
                for f in FRAMES:
                    g = cv2.cvtColor(fr[f], cv2.COLOR_BGR2GRAY)
                    box = face(g)
                    x, y, s = square(box0 if box is None else box, side, w, h)
                    gf = g.astype(np.float32)
                    moved = np.abs(gf - g0) > 16
                    x0, y0, _ = square(box0, side, w, h)
                    rows.append(
                        {
                            "form": form,
                            "seed": seed,
                            "arm": arm,
                            "frame": f,
                            "face_found": box is not None,
                            "window": [x, y, s],
                            "face_sharp": lap(gf[y : y + s, x : x + s]),
                            "frame_sharp": lap(gf, 16),
                            "moved_frame": float(moved.mean()),
                            "moved_face": float(moved[y0 : y0 + side, x0 : x0 + side].mean()),
                        }
                    )
                    crops[arm, f] = fr[f][y : y + s, x : x + s]
                    small[arm, f] = cv2.resize(fr[f], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            tag = f"{form}-s{seed}"
            name = {"hybrid": "hybrid (served)", "card": "card's ref2va file"}
            crop = np.hstack(
                [label(crops[a, f], f"{name[a]}, frame {f}") for f in (24, 120) for a in ("hybrid", "card")]
            )
            side_by = np.vstack(
                [
                    np.hstack([label(small[a, f], f"{name[a]}, frame {f}") for a in ("hybrid", "card")])
                    for f in (24, 120, 230)
                ]
            )
            cv2.imwrite(f"{out}/face-{tag}.png", crop)
            cv2.imwrite(f"{out}/frames-{tag}.png", side_by)
            html.append(
                f"<h2>{FORM_NAMES[form]}, seed {seed}</h2><p>Face window at full resolution, frames 24 and 120 "
                f"(hybrid left, card's file right)</p><img src='face-{tag}.png'><p>Frames 24 / 120 / 230 at half size"
                f"</p><img src='frames-{tag}.png'>"
            )
    with open(f"{out}/rows.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    with open(f"{out}/index.html", "w") as f:
        f.write(
            "<html><body style='font-family:sans-serif'><h1>Streamer scene with voice B: hybrid (left) against the "
            "card's ref2va file (right), same noise, seeds 42-44</h1><p>Raw exports (no serving-host correction). "
            "Result: motion, not a softer picture, on 3 of 3 seeds in both forms (read.txt beside this page; all "
            "numbers in table.txt).</p>" + "".join(html) + "</body></html>"
        )


if __name__ == "__main__":
    main(sys.argv[1])
