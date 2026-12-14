# t1815: the two windows of the seed-42 first + last pair at native size (rows: sign twin, sign arm, leaves twin,
# leaves arm; columns: frames 24, 48, 96, 144, 192, 240), jpg on stdout; and on stderr, per window and frame against
# frame 24: mean |diff|, the share of pixels over 10 grey levels, and the best whole-window shift within 16 px with
# what is left after it (a rigid shift leaves little; a moving object or a repaint leaves most).
import sys, cv2, numpy as np
idx = [24, 48, 96, 144, 192, 240]; WIN = (("sign", (1150, 300, 192)), ("leaves", (0, 270, 192))); M = 16
def grab(p):
    c = cv2.VideoCapture(p); out = {}; i = 0
    while True:
        ok, f = c.read()
        if not ok: break
        if i in idx: out[i] = f
        i += 1
    return out
clips = [("twin", grab(sys.argv[1])), ("arm", grab(sys.argv[2]))]; rows = []
for name, (x0, y0, S) in WIN:
    for tag, fr in clips:
        h, w = fr[24].shape[:2]; sx, sy = w / 1344.0, h / 768.0
        a, q, n = int(x0 * sx), int(y0 * sy), int(S * sx)
        rows.append(np.hstack([cv2.resize(fr[k][q:q + n, a:a + n], (192, 192)) for k in idx]))
        g = {k: cv2.cvtColor(fr[k], cv2.COLOR_BGR2GRAY).astype(np.float32) for k in idx}
        ref = g[24][q + M:q + n - M, a + M:a + n - M]
        for k in idx[1:]:
            d0 = np.abs(g[k][q + M:q + n - M, a + M:a + n - M] - ref)
            best = (1e9, 0, 0)
            for dy in range(-M, M + 1):
                for dx in range(-M, M + 1):
                    v = float(np.abs(g[k][q + M + dy:q + n - M + dy, a + M + dx:a + n - M + dx] - ref).mean())
                    if v < best[0]: best = (v, dx, dy)
            print("Z42", name, tag, "frame", k, "mean|diff|", round(float(d0.mean()), 1), "share>10", round(float((d0 > 10).mean()), 2),
                  "best shift dx,dy", best[1], best[2], "left", round(best[0], 1), file=sys.stderr)
ok, buf = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
sys.stdout.buffer.write(buf.tobytes())
