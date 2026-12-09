"""Task 1432: the pulse measure over clips, CPU only.

  pulse1432.py read OUT.jsonl LIST        LIST lines: name|model|forwards|clip.mp4   (# starts a comment)
  pulse1432.py group OUT.jsonl LIST       the same with one still mask for the whole list (pixels still in every
                                          clip; kept as OUT.jsonl.mask.npy): arms of one scene from one start noise
  pulse1432.py table OUT.jsonl            the table, one row per clip and region
  pulse1432.py summary OUT.jsonl          one row per arm (mean over its seeds), with the held-frame read
  pulse1432.py held OUT.jsonl LIST        the repeated pose (RULE-held.txt): the share of near-held frame steps

Frames are the stored Y plane (as tt-project/t1320/wobble1320.py with WOBBLE_SCALE=y), frames after 24 only.
s[t] = mean |d - mean d| of the change into frame t over a region's pixels, in grey levels (the region's own mean
change is taken out, so a brightness step of the whole region does not count).
Regions:
  still  pixels that stay put through the clip: |blur5(Y[k]) - blur5(Y[8])| < 3 for k = 24, 48, ... and the last frame,
         16 px border left out (perframe.py's still pixels, held over the whole clip instead of frames 8 to 24 only)
  fur    BOX 100,330,320,240 (the hedgehog's fur; it moves, so its level 'rewards grain')
  sign   1150,300,192x192 (the sign text window of tasks 1320-1397)
Pulse, two reads:
  chunk  the tree's decode: 5 latent frames a chunk, 17 video frames; a latent frame starts at t mod 17 in 5, 9, 13,
         the chunk steps at 0, 1, the fade frame is 3. L = mean s at 5, 9, 13; plain = mean s at the 11 other phases;
         amp = L - plain (grey levels), R = L / max(plain, 0.02).
  free   no chunk assumed: m[t] = s[t] - mean of the other three of s[t-1..t+2], taken where s[t] is the largest of
         the four; amp4 = median of those; a clip without a period reads the same for groups of 3 and 5 (amp3, amp5).
         Period: the lag in 2..20 with the highest autocorrelation of s minus its 9-frame running median.
Held step (held): step[t] = mean |Y[t+1] - Y[t]|, frames after 8; a step is held when it is under 25% of the mean of
         its two neighbours. W = the whole frame at half size (as /home/smarton/chat-run/cadence.py), M = the fur
         window at full size. A read whose mean step is under 0.3 grey levels is too still to decide anything.
Held frame (summary): the fur window's s folded at t mod g, g = 3 and 4: hold = lowest phase mean / median of the
         other phases' means, with the phase. 1.0 = no frame is held; near 0 = one frame in g repeats the pose before.
"""
import json
import os
import subprocess
import sys

import numpy as np

# t1622 copy of tt-project/t1438/pulse1432.py: env CANVAS=WxH is the clips' size, env FUR and SIGN = x,y,w,h in the
# clip's own pixels replace the two windows; with nothing set it computes what the original does.
W, H = [int(v) for v in os.environ.get("CANVAS", "1344x768").split("x")]
T0 = 24
LATENT, JOIN = (5, 9, 13), (0, 1, 3)
FUR = tuple(int(v) for v in os.environ.get("FUR", "100,330,320,240").split(","))
SIGN = tuple(int(v) for v in os.environ.get("SIGN", "1150,300,192,192").split(","))
M = 16


def luma(path):
    if path.endswith(".yuv"):  # the lossless frames a device job kept
        raw = np.fromfile(path, np.uint8)
        return np.ascontiguousarray(raw.reshape(-1, H * W * 3 // 2)[:, : H * W]).reshape(-1, H, W)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True,
        check=True,
    ).stdout
    raw = np.frombuffer(raw, np.uint8)
    return np.ascontiguousarray(raw.reshape(-1, H * W * 3 // 2)[:, : H * W]).reshape(-1, H, W)


def blur5(a):
    a = a.astype(np.float32)
    c = np.cumsum(np.cumsum(np.pad(a, ((3, 2), (3, 2)), mode="edge"), 0), 1)
    return (c[5:, 5:] - c[:-5, 5:] - c[5:, :-5] + c[:-5, :-5]) / 25.0


def still_mask(y):
    ref = blur5(y[8])
    keep = np.ones((H, W), bool)
    for k in list(range(24, len(y), 24)) + [len(y) - 1]:
        keep &= np.abs(blur5(y[k]) - ref) < 3
    keep[:M], keep[-M:], keep[:, :M], keep[:, -M:] = False, False, False, False
    return keep


def series(y, mask=None, box=None):
    out = [np.nan]
    for t in range(1, len(y)):
        if box:
            x0, y0, w, h = box
            d = y[t, y0 : y0 + h, x0 : x0 + w].astype(np.float32) - y[t - 1, y0 : y0 + h, x0 : x0 + w]
        else:
            d = y[t].astype(np.float32)[mask] - y[t - 1].astype(np.float32)[mask]
        out.append(float(np.abs(d - d.mean()).mean()))
    return np.array(out)


def level(s, phases, inside=True):
    t = np.arange(T0 + 1, len(s))
    hit = np.isin(t % 17, phases)
    return float(s[t[hit if inside else ~hit]].mean())


def free(s, g):
    v = s[T0 + 1 :]
    m = []
    for i in range(len(v) - g + 1):
        w = v[i : i + g]
        j = int(np.argmax(w))
        if j == 1:  # each peak is counted once: where it sits second in its group
            m.append(float(w[j] - (w.sum() - w[j]) / (g - 1)))
    return float(np.median(m)) if m else 0.0


def period(s):
    v = s[T0 + 1 :]
    pad = np.pad(v, 4, mode="edge")
    hp = v - np.array([np.median(pad[i : i + 9]) for i in range(len(v))])
    hp = hp - hp.mean()
    ac = {k: float((hp[k:] * hp[:-k]).sum() / (hp * hp).sum()) for k in range(1, 21)}
    best = max(range(2, 21), key=lambda k: ac[k])
    return best, ac[best], ac[4], ac[17]


def region(s):
    plain = level(s, JOIN + LATENT, inside=False)
    lat = level(s, LATENT)
    p, acp, ac4, ac17 = period(s)
    return {
        "F": float(s[T0 + 1 :].mean()),
        "L": lat,
        "plain": plain,
        "amp": lat - plain,
        "R": lat / max(plain, 0.02),
        "join": level(s, JOIN),
        "amp4": free(s, 4),
        "amp3": free(s, 3),
        "amp5": free(s, 5),
        "period": p,
        "ac": acp,
        "ac4": ac4,
        "ac17": ac17,
        "profile17": [round(level(s, (q,)), 4) for q in range(17)],
        "s": [None] + [round(float(v), 4) for v in s[1:]],
    }


def group(out, lst):
    """Clips of one scene from one start noise: the still pixels are those still in every clip of the list."""
    keep = np.ones((H, W), bool)
    for line in open(lst):
        if line.strip() and not line.startswith("#"):
            keep &= still_mask(luma(line.strip().split("|")[3]))
    np.save(out + ".mask.npy", keep)
    print("shared still mask %.1f%% of the pixels" % (100 * keep.mean()), flush=True)
    read(out, lst, keep)


def read(out, lst, shared=None):
    done = set()
    try:
        done = {json.loads(l)["name"] for l in open(out)}
    except FileNotFoundError:
        pass
    for line in open(lst):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, model, fwd, path = line.split("|")
        if name in done:
            continue
        y = luma(path)
        mask = still_mask(y) if shared is None else shared
        row = {
            "name": name,
            "model": model,
            "forwards": fwd,
            "clip": path,
            "frames": int(len(y)),
            "still_pct": round(100 * float(mask.mean()), 1),
        }
        row["still"] = region(series(y, mask=mask)) if mask.sum() > 2000 else None
        row["fur"] = region(series(y, box=FUR))
        row["sign"] = region(series(y, box=SIGN))
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(name, "frames", len(y), "still %.1f%%" % row["still_pct"], flush=True)


def table(out):
    print(
        "%-26s %-22s %-9s %4s %6s | %s | %s | %s"
        % (
            "clip",
            "model",
            "forwards",
            "n",
            "still%",
            "still: F  L  plain  amp  R  amp4/3/5  per(ac)",
            "fur: F amp R amp4/3/5 per(ac)",
            "sign: F amp R amp4/3/5 per(ac)",
        )
    )
    for l in open(out):
        r = json.loads(l)
        cells = []
        for k in ("still", "fur", "sign"):
            g = r[k]
            if g is None:
                cells.append("none still")
            elif k == "still":
                cells.append(
                    "%.3f %.3f %.3f %+.3f %.2f %.3f/%.3f/%.3f %2d(%+.2f)"
                    % (
                        g["F"],
                        g["L"],
                        g["plain"],
                        g["amp"],
                        g["R"],
                        g["amp4"],
                        g["amp3"],
                        g["amp5"],
                        g["period"],
                        g["ac"],
                    )
                )
            else:
                cells.append(
                    "%.3f %+.3f %.2f %.3f/%.3f/%.3f %2d(%+.2f)"
                    % (g["F"], g["amp"], g["R"], g["amp4"], g["amp3"], g["amp5"], g["period"], g["ac"])
                )
        print(
            "%-26s %-22s %-9s %4d %6.1f | %s | %s | %s"
            % (r["name"], r["model"], r["forwards"], r["frames"], r["still_pct"], *cells)
        )


def hold(s, g):
    v = np.array(s[T0 + 1 :], float)
    t = np.arange(T0 + 1, T0 + 1 + len(v))
    m = [float(v[t % g == q].mean()) for q in range(g)]
    q = int(np.argmin(m))
    return m[q] / float(np.median([x for i, x in enumerate(m) if i != q])), q


def summary(out):
    arms = {}
    for l in open(out):
        r = json.loads(l)
        arm, seed = r["name"].rsplit("-s", 1)
        arms.setdefault(arm, []).append((seed, r))
    print(
        "%-8s %-28s %-4s %-9s %6s | %-34s | %-22s | %-22s | %s"
        % (
            "arm",
            "model",
            "fwd",
            "seeds",
            "still%",
            "still px: F  amp  R  period(ac)  ac17",
            "sign: F  amp  R",
            "fur: F  amp  R",
            "fur held frame: 1 in 4 (phase) / 1 in 3 (phase), per seed",
        )
    )
    for arm, rows in arms.items():
        r0 = rows[0][1]
        mean = lambda k, f: np.mean([r[k][f] for _, r in rows if r[k]])
        st = [r for _, r in rows if r["still"]]
        still = (
            "none still"
            if not st
            else "%.3f %+.3f %.2f  %s  %+.2f"
            % (
                mean("still", "F"),
                mean("still", "amp"),
                mean("still", "R"),
                ",".join("%d(%+.2f)" % (r["still"]["period"], r["still"]["ac"]) for r in st),
                mean("still", "ac17"),
            )
        )
        held = " ".join("%.2f(%d)/%.2f(%d)" % (*hold(r["fur"]["s"], 4), *hold(r["fur"]["s"], 3)) for _, r in rows)
        print(
            "%-8s %-28s %-4s %-9s %6.1f | %-34s | %5.2f %+.3f %.2f | %5.2f %+.3f %.2f | %s"
            % (
                arm,
                r0["model"][:28],
                r0["forwards"],
                ",".join(s for s, _ in rows),
                np.mean([r["still_pct"] for _, r in rows]),
                still,
                mean("sign", "F"),
                mean("sign", "amp"),
                mean("sign", "R"),
                mean("fur", "F"),
                mean("fur", "amp"),
                mean("fur", "R"),
                held,
            )
        )


def steps(y, box=None):
    if box:
        x0, y0, w, h = box
        v = y[:, y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    else:  # half size, as cadence.py's area scale
        v = np.rint(y.reshape(len(y), H // 2, 2, W // 2, 2).mean((2, 4), dtype=np.float32))
    return np.abs(v[1:] - v[:-1]).mean((1, 2))  # [i]: the step from frame i to frame i + 1


def held_of(st, t0=8):
    v = st[t0:]
    hit = v[1:-1] < 0.25 * (v[:-2] + v[2:]) / 2
    frames = np.nonzero(hit)[0] + t0 + 2  # the frames that repeat the frame before them
    return {
        "held": float(hit.mean()),
        "mean_step": float(v.mean()),
        "frames": frames.tolist(),
        "mod17": np.bincount(frames % 17, minlength=17).tolist(),
        "mod4": np.bincount(frames % 4, minlength=4).tolist(),
        "mod3": np.bincount(frames % 3, minlength=3).tolist(),
        "step": [round(float(x), 4) for x in st],
    }


def held(out, lst):
    for line in open(lst):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, model, fwd, path = line.split("|")
        y = luma(path)
        row = {"name": name, "model": model, "forwards": fwd, "clip": path, "frames": int(len(y))}
        row["W"], row["M"] = held_of(steps(y)), held_of(steps(y, FUR))
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            "%-30s %-9s W held %4.1f%% (step %.2f) M held %4.1f%% (step %.2f) | M by t mod 17 %s | mod 4 %s | mod 3 %s"
            % (
                name,
                fwd,
                100 * row["W"]["held"],
                row["W"]["mean_step"],
                100 * row["M"]["held"],
                row["M"]["mean_step"],
                " ".join(map(str, row["M"]["mod17"])),
                row["M"]["mod4"],
                row["M"]["mod3"],
            ),
            flush=True,
        )


if __name__ == "__main__":
    {
        "read": lambda: read(sys.argv[2], sys.argv[3]),
        "group": lambda: group(sys.argv[2], sys.argv[3]),
        "table": lambda: table(sys.argv[2]),
        "summary": lambda: summary(sys.argv[2]),
        "held": lambda: held(sys.argv[2], sys.argv[3]),
    }[sys.argv[1]]()
