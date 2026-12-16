# Task 1936: read the speed-off parts (each a job of its own with plan base, so its clips are named base-s4x)
# as arms beside the base of another job of the same box.
#   parts1936.py <base lane folder> <arm name>=<part lane folder> [...]
# Writes a view folder /home/smarton/fasth3/data/t1936/parts/<base folder name>/ (measures.jsonl, shim.txt,
# first_frames.jsonl: the base folder's reference and base rows plus each part's base rows under the arm's name;
# the clips as symlinks under those names),
# runs table1936.py on it (table.txt there) and prints the seconds of each clip from the folders' rows.jsonl.
# Seconds: the first clip of a process is cold and left out of the steady mean; base and parts are separate jobs
# (the keys are read at model build), so each row carries its own job's 1-minute load and chip clock.
# Reads only outside the view folder.
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LANE = sys.argv[1] == "--lane"
if LANE:
    del sys.argv[1]
base = sys.argv[1].rstrip("/")
parts = [a.split("=", 1) for a in sys.argv[2:]]
view = base if LANE else os.path.join("/home/smarton/fasth3/data/t1936/parts", os.path.basename(base))


def jl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


have = []
if not LANE:
    os.makedirs(view, exist_ok=True)
    meas = [r for r in jl(os.path.join(base, "measures.jsonl")) if r["arm"] in ("lx2v-srv", "emfast-srv", "full", "base")]
    shim = [l for l in open(os.path.join(base, "shim.txt")) if l.startswith("base-s")]
    ff = [r for r in jl(os.path.join(base, "first_frames.jsonl")) if os.path.basename(r["clip"]).startswith("base-s")]
    for name, d in parts:
        d = d.rstrip("/")
        sp = os.path.join(d, "shim.txt")
        if not os.path.exists(sp):
            print(f"T1936 PARTS {name}: no shim.txt in {d} yet: left out")
            continue
        have.append((name, d))
        for r in jl(os.path.join(d, "measures.jsonl")):
            if r["arm"] == "base":
                meas.append(dict(r, arm=name, clip=f"{name}-s{r['seed']}"))
        shim += [name + l[4:] for l in open(sp) if l.startswith("base-s")]
        for r in jl(os.path.join(d, "first_frames.jsonl")):
            b = os.path.basename(r["clip"])
            if b.startswith("base-s"):
                ff.append(dict(r, clip=os.path.join(d, name + b[4:])))
    # the clips under the view's names, as symlinks, so sheet1936.sh reads the view like a lane folder
    for name, d in [("base", base)] + have:
        for b in sorted(os.listdir(d)):
            if b.startswith("base-s") and b.endswith(".mp4"):
                dst = os.path.join(view, name + b[4:])
                if not os.path.lexists(dst):
                    os.symlink(os.path.realpath(os.path.join(d, b)), dst)
    for fn, rows in (("measures.jsonl", meas), ("first_frames.jsonl", ff)):
        with open(os.path.join(view, fn + ".tmp"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        os.replace(os.path.join(view, fn + ".tmp"), os.path.join(view, fn))
    with open(os.path.join(view, "shim.txt.tmp"), "w") as f:
        f.writelines(shim)
    os.replace(os.path.join(view, "shim.txt.tmp"), os.path.join(view, "shim.txt"))
    t = subprocess.run([sys.executable, "-I", os.path.join(HERE, "table1936.py"), view], capture_output=True, text=True)
    open(os.path.join(view, "table.txt"), "w").write(t.stdout + t.stderr)
    print(f"T1936 PARTS table rc {t.returncode}: {os.path.join(view, 'table.txt')}")


def secs(d, arm="base"):
    """One dict per clip of the arm in the folder's rows.jsonl, in the order rendered. Cold = the seed of the first
    clip of the process (in a job of several arms the whole first round is left out of the steady mean)."""
    out, cold = [], None
    for r in jl(os.path.join(d, "rows.jsonl")):
        if r.get("kind") == "load":
            cold = None
        if r.get("kind") != "clip":
            continue
        if cold is None:
            cold = r["seed"]
        first = r["seed"] == cold
        if r.get("arm") != arm:
            continue
        L = r.get("lines") or []
        def at(pat, nth=0):
            hits = [(tt, m) for tt, m in L if re.search(pat, m)]
            return hits[nth] if len(hits) > nth else (None, "")
        def num(pat, s):
            m = re.search(pat, s)
            return float(m.group(1)) if m else None
        t_lr, _ = at("low-res first stage")
        t_b1, b1 = at("denoise breakdown", 0)
        _, up = at("learned latent upscale")
        t_rf, _ = at("refine pass: \\d+ forwards")
        t_b2, b2 = at("denoise breakdown", 1)
        t_dec, dec = at("VAE decode profile")
        t_before_dec = max([tt for tt, m in L if t_dec is not None and tt < t_dec] or [None], default=None) if t_dec is not None else None
        d2 = lambda a, b: None if a is None or b is None else round(a - b, 3)
        out.append({
            "seed": r["seed"], "cold": first, "wall_s": r.get("wall_s"),
            "small_s": d2(t_b1, t_lr), "small_ms_step": num(r"\((\d+) ms/step\)", b1),
            "upscale_s": num(r": ([0-9.]+)s", up),
            "full_s": d2(t_b2, t_rf), "full_first_step_s": num(r"first step ([0-9.]+)s", b2),
            "decode_wall_s": d2(t_dec, t_before_dec), "decode_dev_s": num(r"profile: ([0-9.]+) s", dec),
            "decode_units": (re.search(r"over (\d+ waves / \d+ units)", dec) or [None, None])[1],
            "load1": (r.get("before") or {}).get("load1"), "aiclk": (r.get("before") or {}).get("aiclk"),
        })
    return out


SEC_LINES = []


def out(*a):
    SEC_LINES.append(" ".join(a))
    print(*a)


KEYS = ("wall_s", "small_s", "small_ms_step", "upscale_s", "full_s", "full_first_step_s", "decode_wall_s", "decode_dev_s")
steady = {}
if LANE:  # every arm of the job, beside the base clips of the same job
    arms = []
    for r in jl(os.path.join(base, "rows.jsonl")):
        if r.get("kind") == "clip" and r["arm"] != "base" and r["arm"] not in arms:
            arms.append(r["arm"])
    have = [(a, base) for a in arms]
for name, d in [("base", base)] + have:
    rs = secs(d, name if LANE else "base")
    for r in rs:
        out("SEC", name, json.dumps(r))
    st = [r for r in rs if not r["cold"]]
    if st:
        steady[name] = {k: round(sum(r[k] for r in st if r[k] is not None) / max(1, sum(1 for r in st if r[k] is not None)), 3) for k in KEYS}
        steady[name]["n"] = len(st)
        steady[name]["load1"] = [r["load1"] for r in st]
        out("STEADY", name, json.dumps(steady[name]))
for name, _ in have:
    if name in steady and "base" in steady:
        out("DELTA (part minus base, steady)", name, json.dumps({k: round(steady[name][k] - steady["base"][k], 3) for k in KEYS}))
open(os.path.join(view, "seconds.txt"), "w").write("\n".join(SEC_LINES) + "\n")
