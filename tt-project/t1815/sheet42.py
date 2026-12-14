# t1815: one contact sheet of the seed-42 first + last pair: twin (top) and arm (bottom) at frames 24, 96, 192.
import sys, cv2, numpy as np
def grab(p, idx):
    c = cv2.VideoCapture(p); out = {}; i = 0
    while True:
        ok, f = c.read()
        if not ok: break
        if i in idx: out[i] = cv2.resize(f, (448, 256), interpolation=cv2.INTER_AREA)
        i += 1
    return [out[k] for k in idx]
idx = [24, 96, 192]
rows = [np.hstack(grab(p, idx)) for p in sys.argv[1:3]]
ok, buf = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
sys.stdout.buffer.write(buf.tobytes())
