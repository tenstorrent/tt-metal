# dec1757.py: new (copies nothing), a test helper: PyAV decode of an mp4 to raw yuv420p frames, what
# `ffmpeg -i clip.mp4 -f rawvideo -pix_fmt yuv420p out.yuv` writes. Usage: dec1757.py <clip.mp4> <out.yuv>
import sys
import av
n = 0
with av.open(sys.argv[1]) as f, open(sys.argv[2], "wb") as o:
    st = f.streams.video[0]; st.codec_context.thread_count = 4
    for fr in f.decode(st):
        o.write(fr.to_ndarray(format="yuv420p").tobytes()); n += 1
print("dec1757: %s %d frames" % (sys.argv[2], n))
