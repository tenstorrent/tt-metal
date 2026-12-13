# enc1757.py: PyAV copy of the one ffmpeg line of tt-project/t1712/ruleB1712.sh (-f rawvideo -pix_fmt yuv420p -s 1344x768
# -r 24 -i clip.yuv -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -threads 4); changed: PyAV in place of the ffmpeg
# tool, and no sound track is copied in (the .sh copied one from a served mp4 beside the frames when there was one).
# No colour tags are added. Frame threads as the ffmpeg tool uses them (PyAV's own default would cut each frame in slices).
# Usage: enc1757.py <out dir> <clip.yuv>...   writes <out dir>/<clip>.mp4 (through <clip>.tmp.mp4), one line a clip.
import os, sys
from fractions import Fraction
import numpy as np
import av
W, H, FPS = 1344, 768, 24
out, clips = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
fs = W * H * 3 // 2
bad = 0
for y in clips:
    name = os.path.basename(y)
    name = name[:-4] if name.endswith(".yuv") else name
    tmp, dst = os.path.join(out, name + ".tmp.mp4"), os.path.join(out, name + ".mp4")
    n = 0
    with open(y, "rb") as src, av.open(tmp, "w", format="mp4") as f:
        st = f.add_stream("libx264", rate=FPS, options={"preset": "veryfast", "crf": "17"})
        st.width, st.height, st.pix_fmt = W, H, "yuv420p"
        st.codec_context.thread_count = 4
        st.codec_context.thread_type = "AUTO"
        while True:
            b = src.read(fs)
            if len(b) < fs: break
            fr = av.VideoFrame.from_ndarray(np.frombuffer(b, np.uint8).reshape(H * 3 // 2, W), format="yuv420p")
            fr.pts, fr.time_base = n, Fraction(1, FPS)
            f.mux(st.encode(fr))
            n += 1
        f.mux(st.encode())
    if n:
        os.replace(tmp, dst)
        print("enc1757: %s %d frames %d bytes" % (dst, n, os.path.getsize(dst)))
    else:
        os.remove(tmp); bad = 1
        print("enc1757: no whole frame in %s" % y, file=sys.stderr)
sys.exit(bad)
