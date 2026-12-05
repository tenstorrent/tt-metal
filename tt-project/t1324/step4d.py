#!/usr/bin/env python3
"""step4d.py [test]: rows (d) of task 1324 for the candidate arm M-E (one pass, 8 forwards, 1120x640, Euler) beside
S-E (896x512) and F-E (1344x768) on seeds 42-51, all from the exports in the private clips folder:
  - detail and luma at frames 8, 24, 120 with the chat's perframe.py, and the three bands with the chat's bands.py
    (both run read-only with python -I and MARGIN=16, a border of 16 px left out; their sha256 is recorded);
  - the still-pixel flicker on the sign text: measure1260's TEXT window (1150, 300, side 192), frames 24 to the end,
    each frame pair's mean step removed, on the export's luma scaled to 1344x768 (bicubic), full-range grey levels
    (the earlier figures of tasks 1260/1280 were on the lossless frames: these are on the export);
  - the background row: t990/bgstab.py, each arm against F-E (the dense full-resolution steps) on the same seeds.
Writes rows/step4d.json, rows/step4d.txt and rows/step4d-bg.jsonl in the private folder (test: /tmp-free, beside
this script as step4d-test.*; one seed, S-E and F-E, one background pair). Run through harness/bin/fasth3-cpu."""
import hashlib, json, os, re, subprocess, sys
import numpy as np

R = "/home/smarton/fasth3/tt-metal"
X = "/home/smarton/fasth3/private/head-dip-rate"
C = X + "/clips"
PIC = "/home/smarton/fasth3/data/t1324/frames/ex4-first.png"
TOOLS = {"perframe": "/home/smarton/chat-run/perframe.py", "bands": "/home/smarton/chat-run/bands.py"}
BG = R + "/tt-project/t990/bgstab.py"
ARMS = [("M-E", "me"), ("S-E", "se"), ("F-E", "eu")]
SEEDS = list(range(42, 52))
TEXT = (1150, 300, 192)
LINE = {8: 1.25, 24: 1.37, 120: 1.27}
FR = (8, 24, 120)
TEST = len(sys.argv) > 1 and sys.argv[1] == "test"
if TEST:
    ARMS, SEEDS = ARMS[1:], [42]
OUT = os.path.dirname(os.path.abspath(__file__)) + "/step4d-test" if TEST else X + "/rows/step4d"


def clip(code, seed):
    return f"{C}/v1t-ex4s-10-f8-{code}-s{seed}.mp4"


def tool(name, clips):
    p = subprocess.run([sys.executable, "-I", TOOLS[name], PIC] + clips, capture_output=True, text=True,
                       env=dict(os.environ, MARGIN="16"))
    if p.returncode:
        print(f"{name} rc {p.returncode}: {p.stderr[-300:]}", file=sys.stderr)
    return p.stdout


def num(s):
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_perframe(out):
    res, cur = {}, None
    for ln in out.splitlines():
        m = re.match(r"(\S+\.mp4) frames (\d+) still (\S+)% flicker (\S+)", ln)
        if m:
            cur = res.setdefault(m.group(1), {"still": num(m.group(3)), "flicker": num(m.group(4))})
            continue
        m = re.match(r"\s*(frame|detail|luma)\s*:\s*(.*)", ln)
        if m and cur is not None:
            cur[m.group(1)] = [num(v) for v in m.group(2).split()]
    for v in res.values():
        idx = {int(f): i for i, f in enumerate(v.pop("frame", []))}
        for k in ("detail", "luma"):
            row = v.get(k, [])
            v[k] = {f: row[idx[f]] for f in (0,) + FR if f in idx and idx[f] < len(row)}
    return res


def parse_bands(out):
    res, cur = {}, None
    for ln in out.splitlines():
        s = ln.strip()
        if s.endswith(".mp4"):
            cur = res.setdefault(s, {})
            continue
        m = re.match(r"(finest|mid|coarse)\s+(.*)", s)
        if m and cur is not None:
            cur[m.group(1)] = {int(a): num(b) for a, b in re.findall(r"f(\d+)\s+(\S+)", m.group(2))}
    return res


def sign_flicker(path):
    x0, y0, s = TEXT
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf",
                          f"scale=1344:768:flags=bicubic,crop={s}:{s}:{x0}:{y0}", "-f", "rawvideo", "-pix_fmt", "gray",
                          "pipe:1"], capture_output=True).stdout
    g = np.frombuffer(raw, np.uint8).reshape(-1, s, s).astype(np.float32)
    d = g[25:] - g[24:-1]
    d = d - d.mean((1, 2), keepdims=True)
    return float(np.abs(d).mean())


def find(o, key):
    if isinstance(o, dict):
        if key in o:
            return o[key]
        for v in o.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


def background(pairs):
    pf, rows = OUT + "-bg.pairs", OUT + "-bg.jsonl"
    open(pf, "w").write("".join(f"{a} {b} {c}\n" for a, b, c in pairs))
    if os.path.exists(rows):
        os.remove(rows)
    p = subprocess.run([sys.executable, BG, "--pairs", pf, "--out", rows, "--viz", OUT + "-bg-viz"],
                       capture_output=True, text=True)
    if p.returncode:
        print(f"bgstab rc {p.returncode}: {p.stderr[-400:]}", file=sys.stderr)
    res, keys = {}, ""
    for i, ln in enumerate(open(rows) if os.path.exists(rows) else []):
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        keys = keys or ",".join(list(r)[:14])
        label = next((r[k] for k in ("label", "cell", "name", "pair") if isinstance(r.get(k), str)), None)
        if label is None and i < len(pairs):
            label = pairs[i][0]
        res[label] = {"ratio_own": find(r, "ratio_own")}
    return res, keys


def stat(vals):
    v = [x for x in vals if x is not None and x == x]
    return f"{np.mean(v):.2f} ({min(v):.2f}-{max(v):.2f})" if v else "none"


def main():
    sha = {k: hashlib.sha256(open(p, "rb").read()).hexdigest() for k, p in TOOLS.items()}
    have = {(a, s): clip(c, s) for a, c in ARMS for s in SEEDS if os.path.exists(clip(c, s))}
    clips = sorted(set(have.values()))
    pf, bd = parse_perframe(tool("perframe", clips)), parse_bands(tool("bands", clips))
    pairs = [(f"{a}-s{s}", have[("F-E", s)], have[(a, s)]) for a, _ in ARMS if a != "F-E" for s in SEEDS
             if (a, s) in have and ("F-E", s) in have]
    bg, bgkeys = background(pairs)
    T = {"tools": sha, "margin": 16, "line": LINE, "text_window": TEXT, "bg_keys": bgkeys, "arms": {}}
    L = ["step 4d rows, task 1324: candidate M-E (one pass 8 forwards, 1120x640, Euler) beside S-E (896x512) and F-E "
         "(1344x768), ErosMax v1t, hedgehog ex4, 10 s, exports",
         f"tools (python -I, MARGIN=16: a border of 16 px left out): perframe.py sha256 {sha['perframe']}",
         f"  bands.py sha256 {sha['bands']}",
         "line (TT Console LightX2V, border left out): detail 1.25 / 1.37 / 1.27 at frames 8 / 24 / 120",
         "each cell: mean (lowest-highest) over the seeds measured"]
    for a, _ in ARMS:
        A = T["arms"][a] = {}
        for s in SEEDS:
            if (a, s) not in have:
                continue
            n = os.path.basename(have[(a, s)])
            A[s] = {"perframe": pf.get(n), "bands": bd.get(n), "sign_flicker": sign_flicker(have[(a, s)]),
                    "bg": bg.get(f"{a}-s{s}")}
        g = lambda f: [f(v) for v in A.values()]
        d = lambda k, fr: g(lambda v: ((v["perframe"] or {}).get(k) or {}).get(fr))
        b = lambda k, fr: g(lambda v: ((v["bands"] or {}).get(k) or {}).get(fr))
        L.append(f"{a}: {len(A)} seeds")
        L.append("  detail (perframe) f8 / f24 / f120: " + " / ".join(stat(d("detail", f)) for f in FR))
        L.append("  finest band (bands) f8 / f24 / f120: " + " / ".join(stat(b("finest", f)) for f in FR))
        L.append("  mid band f8 / f24 / f120: " + " / ".join(stat(b("mid", f)) for f in FR))
        L.append("  luma offset f8 / f24 / f120: " + " / ".join(stat(d("luma", f)) for f in FR))
        L.append("  still-pixel flicker, whole frame (perframe): " + stat(g(lambda v: (v["perframe"] or {}).get("flicker")))
                 + " | on the sign text: " + stat(g(lambda v: v["sign_flicker"])))
        if a != "F-E":
            L.append("  background against F-E on the same seeds, ratio_own: "
                     + stat(g(lambda v: (v["bg"] or {}).get("ratio_own"))))
        if a == "M-E":
            L.append("  per seed detail f8/f24/f120: " + " ".join(
                f"{s}:" + "/".join(f"{((v['perframe'] or {}).get('detail') or {}).get(f, float('nan')):.2f}" for f in FR)
                for s, v in A.items()))
    L.append(f"background rows: {OUT}-bg.jsonl (first row's keys: {bgkeys})")
    json.dump(T, open(OUT + ".json", "w"), indent=1, default=str)
    open(OUT + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


main()
