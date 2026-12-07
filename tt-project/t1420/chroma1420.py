import subprocess, sys, numpy as np
W, H = 1344, 768; fs = W * H * 3 // 2
def planes(b):
    a = np.frombuffer(b, np.uint8).reshape(-1, fs)
    return a[:, W*H:W*H + W*H//4].reshape(-1, H//2, W//2), a[:, W*H + W*H//4:].reshape(-1, H//2, W//2)
raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-framerate", "24", "-i", sys.argv[1] + "/%04d.png", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
cl = {"ref": planes(raw)}
for a in sys.argv[2:]:
    n, p = a.split("=", 1); cl[n] = planes(open(p, "rb").read())
for n, (u, v) in cl.items():
    r = []
    for pl in (u, v):
        for (x0, y0, S) in ((575, 150, 96), (0, 135, 96)):
            w = pl[24:, y0:y0+S, x0:x0+S].astype(np.float32); d = w[1:] - w[:-1]
            r.append(np.abs(d - d.mean((1, 2), keepdims=True)).mean())
    print("CHROMA %-4s U text %.4f leaves %.4f | V text %.4f leaves %.4f" % (n, r[0], r[1], r[2], r[3]))
