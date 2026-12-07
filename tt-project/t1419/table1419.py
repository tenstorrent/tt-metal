"""t1419 table: reads what post1419.sh wrote under /home/smarton/fasth3/data/t1419/post and prints the rows.
  python -I table1419.py [n107|n243|all] [--md]
Per clip: method.py's figures (sign text, leaves and still-pixel flicker; whole-picture detail and luma against the
start picture), the fur window (perframe.py at 10 s, measure1345 rows at 4 s: fur flicker and detail at 8/24/last),
bgkept.py's kept_min, cadence.py's pulse and held share, seconds per clip and the start-noise sha from the job record.
Export of every row: raw x264 veryfast crf 17 mbtree=0 from lossless frames, except rows named 'srv filter' (serving's
hqdn3d + unsharp 0.2 filter, same encoder) and the relayer's clips (cb-b4: their own front-door mp4 files)."""
import json
import re
import sys
from pathlib import Path

D = Path("/home/smarton/fasth3/data/t1419")
R = D / "post"
SEEDS = (44, 42, 43)
ARMS = {  # key: (title, name pattern with {k} shape key and {s} seed, record folder)
    "M": ("main 87a83b29395d", "main-hf-ex4s-{k}-f8-a-s{s}-raw", "mhf"),
    "P": ("Parshwa f537e97173d1", "pshah-hf-ex4s-{k}-f8-a-s{s}-raw", "phf"),
    "P sol": ("Parshwa f537e97173d1, MINIMAX_H3_SOL_ATTN=1", "pshahsol-hf-ex4s-{k}-f8-a-s{s}-raw", "phs"),
    "S": ("ltx-rt as served 3170ed33b257", "hfs-ex4s-{k}-f8-a-s{s}-raw", "hfs"),
    "S srv filter": ("S under serving's export filter", "hfs-ex4s-{k}-f8-a-s{s}-srv", "hfs"),
    "O": ("S tree, speed defaults off", "hfo-ex4s-{k}-f8-a-s{s}-raw", "hfo"),
    "S+vae4": ("bisect: S with VAE decoder matmuls HiFi4", "hfv-ex4s-{k}-f8-a-s{s}-raw", "hfv"),
    "S+mm4": ("bisect: S with QKV, FF-up, SDPA matmuls HiFi4", "hfm-ex4s-{k}-f8-a-s{s}-raw", "hfm"),
    "S+both": ("S with VAE decoder and QKV, FF-up, SDPA matmuls HiFi4", "hfvm-ex4s-{k}-f8-a-s{s}-raw", "hfvm"),
    "S+rest": ("bisect: S with all-gather accurate, no step cache, AdaLN precompute or prompt reuse", "hfa-ex4s-{k}-f8-a-s{s}-raw", "hfa"),
    "LX4": ("LightX2V 4 forwards as served", "lxs-ex4s-{k}-f4-a-s{s}-raw", "lxs"),
    "FULL": ("base H3 50 steps, dense", "h3-ex4s-10-f49-d-s{s}-raw", "h3*"),
    "relayer hf": ("HyperFlow front door (relayer cb/b4)", "cb-b4-hf-s{s}", None),
    "TT Console": ("TT Console LightX2V (relayer cb/b4)", "cb-b4-ttc-s{s}", None),
    "chili": ("nvidia render (relayer cb/b4)", "cb-b4-chili-s{s}", None),
}
ONLY_243 = ("LX4", "FULL", "relayer hf", "TT Console", "chili")


def record(folder, name):
    if not folder:
        return {}
    base = re.sub(r"-(raw|srv)$", "", name)
    for p in list(D.glob(f"out/{folder}/{base}.json")):
        try:
            return json.loads(p.read_text())
        except ValueError:
            return {}
    return {}


def clip(name, folder, last):
    m = R / "method" / f"{name}.json"
    if not m.is_file():
        return None
    v = json.loads(m.read_text())[0]
    lastk = str(max(int(k) for k in v["sharp"]))
    row = {
        "frames": v["frames"], "sign": v["static_text"], "leaves": v["static_leaves"], "still": v["static_still"],
        "d8": v["sharp"]["8"], "d24": v["sharp"]["24"], "dlast": v["sharp"][lastk], "lastk": int(lastk),
        "a0": v["luma"]["0"]["a"], "b0": v["luma"]["0"]["b"], "m8": v["luma"]["8"]["mean"], "m24": v["luma"]["24"]["mean"],
        "a24": v["luma"]["24"]["a"], "b24": v["luma"]["24"]["b"], "mlast": v["luma"][lastk]["mean"],
        "u24": v["chroma"]["24"][0], "v24": v["chroma"]["24"][1],
    }
    f = R / "pf-fur" / f"{name}.txt"
    if f.is_file():
        t = f.read_text()
        g = re.search(r"still\s+(\d+)%\s+flicker\s+([\d.]+)", t)
        if g:
            row["fur_still"], row["fur"] = int(g.group(1)), float(g.group(2))
        fr = re.search(r"frame\s*:(.*)", t)
        de = re.search(r"detail\s*:(.*)", t)
        lu = re.search(r"luma\s*:(.*)", t)
        if fr and de:
            ks = fr.group(1).split()
            dv = dict(zip(ks, map(float, de.group(1).split())))
            lv = dict(zip(ks, map(float, lu.group(1).split()))) if lu else {}
            for k in ("8", "24", str(last)):
                if k in dv:
                    row[f"f{'last' if k == str(last) else k}"] = dv[k]
                if k in lv:
                    row[f"fl{'last' if k == str(last) else k}"] = lv[k]
    b = R / "bgkept" / f"{name}.json"
    if b.is_file():
        row["kept"] = json.loads(b.read_text())["kept_min"]
    c = R / "cadence" / f"{name}.txt"
    if c.is_file():
        g = re.search(r"pulse\s+([\d.]+)\s+held\s+(\d+)%", c.read_text())
        if g:
            row["pulse"], row["held"] = float(g.group(1)), int(g.group(2))
    rec = record(folder, name)
    if rec:
        row["s"] = rec.get("render_s") or rec.get("call_s")  # the main driver names it call_s
        n = rec.get("noise_sha256")
        if isinstance(n, list) and n:
            n = n[0]
        if isinstance(n, dict):
            row["noise"] = str(n.get("video", ""))[:16]
        row["latent"] = str(rec.get("latent_sha256", ""))[:8]
    return row


COLS = [("sign", "sign"), ("leaves", "leaves"), ("still", "still"), ("fur", "fur flk"), ("d8", "det8"), ("d24", "det24"),
        ("dlast", "detL"), ("f8", "fur8"), ("f24", "fur24"), ("flast", "furL"), ("a0", "gain0"), ("b0", "off0"),
        ("a24", "gain24"), ("b24", "off24"), ("m24", "luma24"), ("mlast", "lumaL"), ("kept", "kept"), ("pulse", "pulse"),
        ("held", "held%"), ("s", "s/clip")]


NOISE = {}  # (shape, seed) -> {arm: first 16 hex of the sha256 of the start noise's video rows}


def noise_lines(k):
    out = []
    for (kk, seed), d in sorted(NOISE.items()):
        if kk == k:
            v = set(d.values())
            out.append(f"start noise seed {seed}: " + (f"{v.pop()} in every arm in ({', '.join(d)})" if len(v) == 1 else f"DIFFERS {d}"))
    return "\n".join(out)


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 1.2 and round(v, 2) != v else f"{v:.2f}"
    return str(v)


def table(k, md):
    last = 96 if k == "n107" else 120
    out = [f"shape {k} ({'4 s, 107 frames' if k == 'n107' else '10 s, 243 frames'}); L = frame {last} in the fur window, the clip's "
           f"{'last frame (106)' if k == 'n107' else 'frame 120'} in det; flicker in grey levels on still pixels; detail = clip / start picture"]
    head = ["arm", "seed"] + [t for _, t in COLS] + ["noise"]
    lines = [head]
    means = {}
    for arm, (title, pat, folder) in ARMS.items():
        if k == "n107" and arm in ONLY_243:
            continue
        rows = []
        for s in SEEDS:
            name = pat.format(k=k, s=s)
            r = clip(name, folder, last)
            if not r or (k == "n243") != (r["frames"] > 121):
                continue
            rows.append(r)
            if r.get("noise"):
                NOISE.setdefault((k, s), {})[arm] = r["noise"]
            lines.append([arm, str(s)] + [fmt(r.get(c)) for c, _ in COLS] + [r.get("noise", "-")])
        if rows:
            m = {}
            for c, _ in COLS:
                vals = [r[c] for r in rows if isinstance(r.get(c), (int, float))]
                # seconds per clip: the first clip of a process carries its compile, so the mean leaves seed 44 out
                if c == "s" and len(rows) > 1:
                    vals = [r[c] for r in rows[1:] if isinstance(r.get(c), (int, float))]
                m[c] = sum(vals) / len(vals) if vals else None
            means[arm] = m
            lines.append([arm, f"mean{len(rows)}"] + [fmt(m[c]) for c, _ in COLS] + [title])
    w = [max(len(str(l[i])) for l in lines) for i in range(len(head))]
    for i, l in enumerate(lines):
        out.append(("| " + " | ".join(l) + " |") if md else "  ".join(str(x).ljust(w[j]) for j, x in enumerate(l)))
        if md and i == 0:
            out.append("|" + "---|" * len(head))
    return "\n".join(out), means


def verdict(k, means):
    """RULE lines 1-4 on the means, S against main and Parshwa's branch (those that exist)."""
    if "S" not in means:
        return "no S rows yet"
    s = means["S"]
    refs = {a: means[a] for a in ("M", "P") if a in means}
    if not refs:
        return "main and Parshwa rows not in yet: S is judged when they are"
    out = []
    for c, label in (("f8", "fur detail 8"), ("f24", "fur detail 24"), ("flast", "fur detail L")):
        hi = max(r[c] for r in refs.values() if r.get(c) is not None)
        out.append(f"{label}: S {s[c]:.2f} against {hi:.2f} -> {'holds' if s[c] >= hi - 0.10 else 'MISSES'}")
    for c, label in (("sign", "sign flicker"), ("leaves", "leaves flicker"), ("fur", "fur flicker")):
        vals = [r[c] for r in refs.values() if r.get(c) is not None]
        if s.get(c) is None or not vals:
            continue
        lo = min(vals)
        out.append(f"{label}: S {s[c]:.3f} against {lo:.3f} -> {'holds' if s[c] <= 1.03 * lo else 'MISSES'}")
    for c, label in (("b0", "luma offset f0"), ("b24", "luma offset f24"), ("mlast", "luma mean L")):
        best = min((abs(r[c]) for r in refs.values() if r.get(c) is not None), default=None)
        if best is not None and s.get(c) is not None:
            out.append(f"{label}: S {s[c]:+.1f} against best |{best:.1f}| -> {'holds' if abs(s[c]) <= best + 1.0 else 'MISSES'}")
    vals = [r["kept"] for r in refs.values() if r.get("kept") is not None]
    if vals and s.get("kept") is not None:
        out.append(f"kept_min: S {s['kept']:.2f} against {max(vals):.2f} -> {'holds' if round(s['kept'], 2) >= round(max(vals), 2) else 'MISSES'}")
    return "\n".join(out)


def note(k, means):
    """Compact rows for a progress note: three-seed means per arm."""
    last = 96 if k == "n107" else 120

    def g(m, c, f="{:.2f}"):
        return f.format(m[c]) if m.get(c) is not None else "-"

    out = [f"means over the seeds in; flicker sign / leaves / fur window (grey levels) | fur detail f8 / f24 / f{last} (x start picture) | "
           f"luma offset f0 / f24, mean at last | kept_min | near-copy frames | warm s per clip"]
    for arm, m in means.items():
        out.append(f"{arm} ({ARMS[arm][0]}): {g(m, 'sign')} / {g(m, 'leaves')} / {g(m, 'fur')} | {g(m, 'f8')} / {g(m, 'f24')} / {g(m, 'flast')} | "
                   f"{g(m, 'b0', '{:+.1f}')} / {g(m, 'b24', '{:+.1f}')}, {g(m, 'mlast', '{:+.1f}')} | {g(m, 'kept')} | {g(m, 'held', '{:.0f}')}% | {g(m, 's', '{:.1f}')}")
    return "\n".join(out)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "all"
    md = "--md" in sys.argv
    for k in ("n107", "n243"):
        if which in (k, "all"):
            t, means = table(k, md)
            if "--note" in sys.argv:
                print(note(k, means))
            else:
                print(t)
            print(verdict(k, means))
            print(noise_lines(k))
            print()
