"""Task 1100: the first pass's 640x480 start and last frame, from the controls' 1024x768 frames.

Run:  tt-project/harness/bin/fasth3-cpu python -I tt-project/t1100/frames1100.py <data folder>/frames
Reads <frames>/1024x768/ca-s6-f{0,242}.png (task 1086's frames: the centre crop, columns 160-1183, of the 1344x768
frames) and writes <frames>/640x480/ of the same names with PIL's LANCZOS filter, the filter the pipeline's own
keyframe fitting uses (pipelines/minimax_h3/packing.py); a frame already at the request's size is not resampled there.
"""
import hashlib
import sys

from PIL import Image


def main(root):
    for n in (0, 242):
        src, dst = f"{root}/1024x768/ca-s6-f{n}.png", f"{root}/640x480/ca-s6-f{n}.png"
        im = Image.open(src).convert("RGB")
        assert im.size == (1024, 768), im.size
        im.resize((640, 480), Image.Resampling.LANCZOS).save(dst)
        print(dst, Image.open(dst).size, hashlib.sha256(open(dst, "rb").read()).hexdigest()[:12], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
