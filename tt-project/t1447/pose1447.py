# pose1447.py: copy of tt-project/t1420/pose1420.py; one change: REF may be a .yuv clip (the hfo arm), read like a twin.
#!/usr/bin/env python3
"""pose1420.py OUT_DIR REF_FRAMES_DIR NAME=CLIP.yuv ...: the pose-matched row of task 1420 (coordinator, 09:15 PST 12-07).
RULE-1420.txt's P1 reads the fur at frame 96 in a fixed window (BOX=100,330,320,240); by then each clip's hedgehog has moved
its own way, so a fixed window and a fixed frame number compare different poses. This script takes both out:
- the head is tracked per clip (HEAD window of frame 0, matched on 2x pooled luma within 12 px of the last place; the template
  is the last key frame, renewed when the match falls under 0.75, so slow motion does not drift);
- every measure is taken on windows that follow the head: fur = variance of the Laplacian (BOX and the quills window),
  fine detail per unit of coarser detail (var(Y-box3)/var(box3-box9), quills window), thin = the chat's thin-line measure
  (mean of band(t) x band(t+1), band = G(0.8) - G(2.4), frame t+1 matched within 3 px; quills and eyes windows);
- each reference frame of 80-106 is paired with the twin's frame of 80-106 (a) of the same number, (b) with the nearest head
  position, (c) with the best pose match (correlation of the head windows after a 4x pool, which holds pose and no fine detail).
Rows are twin / reference, from the lossless sources (reference PNG frames through swscale to yuv420p luma; a twin's .yuv).
A sheet of 2x colour crops of the head (reference | each twin at its best pose match) goes to OUT_DIR for the look."""
import subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
W, H = 1344, 768
BOX, QUILLS, EYES, HEAD = (100, 330, 320, 240), (210, 335, 260, 120), (280, 395, 170, 60), (200, 325, 280, 200)
LO, HI, M = 80, 106, 16
out_dir, ref_dir, pairs = sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]
fs = W * H * 3 // 2
def pool(a, k):
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))
def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))
def track(Y):  # head position per frame, px relative to frame 0
    x, y, w, h = [v // 2 for v in HEAD]
    cx, cy, pos = x, y, [(0, 0)]
    key = pool(Y[0].astype(np.float32), 2)[y:y + h, x:x + w]
    prev = key
    def best(tpl, cur):
        r = (-2.0, 0, 0)
        for dy in range(-6, 7):
            for dx in range(-6, 7):
                yy, xx = cy + dy, cx + dx
                if 0 <= yy and 0 <= xx and yy + h <= H // 2 and xx + w <= W // 2:
                    s = ncc(tpl, cur[yy:yy + h, xx:xx + w])
                    if s > r[0]:
                        r = (s, dx, dy)
        return r
    for t in range(1, len(Y)):
        cur = pool(Y[t].astype(np.float32), 2)
        r = best(key, cur)
        if r[0] < 0.75:
            key = prev
            r = best(key, cur)
        cx, cy = cx + r[1], cy + r[2]
        prev = cur[cy:cy + h, cx:cx + w]
        pos.append(((cx - x) * 2, (cy - y) * 2))
    return np.array(pos)
def at(win, p):  # a window moved with the head, kept M px inside the frame
    x, y, w, h = win
    return max(M, min(W - w - M, x + int(p[0]))), max(M, min(H - h - M, y + int(p[1]))), w, h
def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())
def box(a, k):
    c = np.cumsum(np.cumsum(np.pad(a.astype(np.float64), ((1, 0), (1, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
def hfmf(f):
    b3, b9 = box(f, 3)[3:-3, 3:-3], box(f, 9)
    return float((f[4:-4, 4:-4] - b3).var() / (b3 - b9).var())
def gauss(a, s):
    r = int(4 * s + 0.5)
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * s * s))
    k /= k.sum()
    p = np.pad(a, ((r, r), (0, 0)), mode="symmetric")
    a = sum(k[i] * p[i:i + a.shape[0]] for i in range(2 * r + 1))
    p = np.pad(a, ((0, 0), (r, r)), mode="symmetric")
    return sum(k[i] * p[:, i:i + a.shape[1]] for i in range(2 * r + 1))
def cut(f, win):
    x, y, w, h = win
    return f[y:y + h, x:x + w].astype(np.float32)
def band(f, win):  # the band of the window and M px around it
    x, y, w, h = win
    c = f[y - M:y + h + M, x - M:x + w + M].astype(np.float32)
    return gauss(c, 0.8) - gauss(c, 2.4)
def thin(f, g, wf, wg):  # band(t) in its window x band(t+1) in its own window, best of a 3 px shift
    a, c = band(f, wf)[M:-M, M:-M], band(g, wg)
    h, w = a.shape
    return max(float((a * c[M + dy:M + dy + h, M + dx:M + dx + w]).mean()) for dy in range(-3, 4) for dx in range(-3, 4))
KEYS = ("fixed", "box", "quills", "fine", "thinq", "thine")
def measure(Y, pos):
    out = {k: np.full(len(Y), np.nan) for k in KEYS}
    for t in range(LO - 1, min(HI + 1, len(Y))):
        p = pos[t]
        out["fixed"][t] = lap(cut(Y[t], BOX))
        out["box"][t] = lap(cut(Y[t], at(BOX, p)))
        q = cut(Y[t], at(QUILLS, p))
        out["quills"][t], out["fine"][t] = lap(q), hfmf(q)
        if t + 1 < len(Y):
            out["thinq"][t] = thin(Y[t], Y[t + 1], at(QUILLS, p), at(QUILLS, pos[t + 1]))
            out["thine"][t] = thin(Y[t], Y[t + 1], at(EYES, p), at(EYES, pos[t + 1]))
    return out
def low(Y, pos, t):
    return pool(cut(Y[t], at(HEAD, pos[t])), 4)
if ref_dir.endswith(".yuv"):  # task 1447: the reference is a twin's lossless clip (the hfo arm of the same seed)
    clips = {"ref": np.memmap(ref_dir, np.uint8, "r").reshape(-1, fs)}
else:
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-framerate", "24", "-i", ref_dir + "/%04d.png", "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-"], capture_output=True).stdout
    clips = {"ref": np.frombuffer(raw, np.uint8).reshape(-1, fs)}
for name, path in pairs:
    clips[name] = np.memmap(path, np.uint8, "r").reshape(-1, fs)
n = min(len(c) for c in clips.values())
luma = {k: c[:n, :W * H].reshape(n, H, W) for k, c in clips.items()}
pos = {k: track(y) for k, y in luma.items()}
meas = {k: measure(y, pos[k]) for k, y in luma.items()}
T = [t for t in range(LO, min(HI, n - 2) + 1)]
print("frames %d; frames read %d-%d; twin / reference, lossless sources" % (n, T[0], T[-1]))
print("head position (x,y px from frame 0) at frames 24, 48, 72, 80, 96, %d:" % T[-1])
for k in clips:
    print("  %-4s %s" % (k, "  ".join("%+d,%+d" % tuple(pos[k][t]) for t in (24, 48, 72, 80, 96, T[-1]))))
r = meas["ref"]
print("reference's own spread over these frames (lowest and highest frame as a share of its mean): " + ", ".join(
    "%s %.2f-%.2f" % (k, np.nanmin(r[k][T]) / np.nanmean(r[k][T]), np.nanmax(r[k][T]) / np.nanmean(r[k][T])) for k in KEYS))
lows = {k: {t: low(luma[k], pos[k], t) for t in T} for k in clips}
match = {}
print("columns: fixed = fur in the fixed BOX (RULE's window) | box = fur, BOX following the head | quills = fur, quills window "
      "following the head | fine = fine detail per coarser detail, quills | thinq, thine = thin lines, quills and eyes")
for name, _ in pairs:
    m, p, pr = meas[name], pos[name], pos["ref"]
    same = [(t, t) for t in T]
    near = [(t, min(T, key=lambda u: ((p[u] - pr[t]) ** 2).sum() * 1000 + abs(u - t))) for t in T]
    pose = [(t, max(T, key=lambda u: ncc(lows["ref"][t], lows[name][u]))) for t in T]
    match[name] = dict(pose)
    print("%s:" % name)
    for label, prs in (("same frame number", same), ("nearest head position", near), ("best pose match", pose)):
        dist = np.mean([np.sqrt(((p[u] - pr[t]) ** 2).sum()) for t, u in prs])
        sim = np.mean([ncc(lows["ref"][t], lows[name][u]) for t, u in prs])
        rat = {k: np.mean([m[k][u] / r[k][t] for t, u in prs]) for k in KEYS}
        tot = {k: np.mean([m[k][u] for t, u in prs]) / np.mean([r[k][t] for t, u in prs]) for k in KEYS}
        print("  %-21s | head apart %4.1f px | pose match %.3f | frames used %d | " % (label, dist, sim, len({u for _, u in prs}))
              + " | ".join("%s %.3f" % (k, rat[k]) for k in KEYS) + " || ratio of means: "
              + " ".join("%s %.3f" % (k, tot[k]) for k in KEYS))
    print("  at reference frame 96: same number: " + " ".join("%s %.3f" % (k, m[k][96] / r[k][96]) for k in KEYS)
          + " | best pose match (twin frame %d): " % match[name][96]
          + " ".join("%s %.3f" % (k, m[k][match[name][96]] / r[k][96]) for k in KEYS))
# the look: 2x colour crops of the head, reference | each twin at its best pose match
def rgb(k, t):
    if k == "ref" and not ref_dir.endswith(".yuv"):
        return np.asarray(Image.open(ref_dir + "/%04d.png" % t).convert("RGB"))
    f = clips[k][t]
    y = f[:W * H].reshape(H, W).astype(np.float32)
    u = f[W * H:W * H * 5 // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128
    v = f[W * H * 5 // 4:].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128
    y = (y - 16) * 255 / 219
    return np.clip(np.stack([y + 1.596 * v, y - 0.392 * u - 0.813 * v, y + 2.017 * u], -1), 0, 255).astype(np.uint8)
def crop(k, t):
    x, y, w, h = at(HEAD, pos[k][t])
    im = Image.fromarray(rgb(k, t)[y:y + h, x:x + w]).resize((2 * w, 2 * h), Image.LANCZOS)
    ImageDraw.Draw(im).text((6, 4), "%s frame %d" % (k, t), fill=(255, 255, 0))
    return im
rows = [t for t in (84, 90, 96, 102) if t in T]
names = [k for k, _ in pairs]
for t in rows:
    row = Image.new("RGB", (2 * HEAD[2] * (1 + len(names)), 2 * HEAD[3]))
    row.paste(crop("ref", t), (0, 0))
    for i, k in enumerate(names):
        row.paste(crop(k, match[k][t]), (2 * HEAD[2] * (i + 1), 0))
    row.save("%s/pose-crops-f%d.png" % (out_dir, t))
    print("sheet %s/pose-crops-f%d.png: ref frame %d | %s" % (out_dir, t, t, " | ".join("%s frame %d" % (k, match[k][t]) for k in names)))
