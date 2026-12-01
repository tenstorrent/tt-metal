#!/usr/bin/env python3
"""Stage tables of t1066's clips from the driver's results.jsonl (stdlib only; run with python3 -I).

  table1066.py note <out prefix> <label>    short table of one job's arms for a ttp note
  table1066.py full <out prefix>            every arm of every label
  table1066.py json <out prefix>            the same as one JSON object

<out prefix> is e.g. /home/smarton/fasth3/data/t1066/out/8f79ff9811f4 (the label follows a dash).
A clip's seconds = text encode + frame encode + set-up + dense forwards + sparse forwards
+ denoise other + audio decode + video decode + rest; the residue of that sum is printed.
Warm-up clips (the first of each arm's block) and failed clips are left out and counted.
"""
import json
import re
import sys
from pathlib import Path

LABELS = ("a", "b", "c", "v32", "lofi")
# job a padded its start + last-frame clips to rung 120320 (serving: 77824); label b repeats them on 77824 and owns
# the plain names, job a's rows keep this suffix
WRONG_RUNG = "@120320"
CONTROL = {
    "s8-sol3": "s8-dense",
    "s8-sol2": "s8-dense",
    "fl8-sol3": "fl8-dense",
    "fl8-sol2": "fl8-dense",
    "fl4-v32-10s": "fl4-ctl-10s",
    "fl4-v32-4s": "fl4-ctl-4s",
    "fl8-sol3-v32": "fl8-sol3",
    "fl4-lofi-10s": "fl4-ctl-10s",
    "fl4-lofi-4s": "fl4-ctl-4s",
    "fl8-sol3-lofi": "fl8-sol3",
    "fl8-sol3" + WRONG_RUNG: "fl8-dense" + WRONG_RUNG,
}
ORDER = [
    "s8-dense", "s8-sol3", "s8-sol2", "fl8-dense", "fl8-sol3", "fl8-sol2", "fl4-ctl-10s", "fl4-ctl-4s",
    "fl4-v32-10s", "fl4-v32-4s", "fl8-sol3-v32", "fl4-lofi-10s", "fl4-lofi-4s", "fl8-sol3-lofi",
    "fl8-dense" + WRONG_RUNG, "fl8-sol3" + WRONG_RUNG,
]  # fmt: skip
KIND = {"s": "start frame", "fl": "start + last frame"}
QUEUE = ("host_prep", "upload", "device", "dispatch", "compute")
WAIT = ("readback", "readback_join")
JOIN = ("unpatchify", "tiling", "stitch", "blend", "concat")
TARGET_S = 3.7
# a counted clip whose first forward is this far over a steady dense forward compiled programs for a rung the
# arm's warm-up clip had not used: left out of the means and named
COMPILED_S = 1.0


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def stem(name, label=None):
    s = re.sub(r"-c[0-9a-z]+-s\d+$", "", re.sub(r"^warm_j[^_]*_", "", name))
    return s + WRONG_RUNG if label == "a" and s.startswith("fl") else s


def load(prefix):
    rows = []
    for label in LABELS:
        f = Path(f"{prefix}-{label}") / "results.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            r.setdefault("label", label)
            rows.append(r)
    return rows


def split(r):
    """One clip's parts in seconds."""
    n = r["forwards"]
    steps = r.get("step_s") or []
    flags = (r.get("dense_steps") or [])[-n:]
    if len(steps) != n or len(flags) != n:
        return None
    dense = [s for s, d in zip(steps[1:], flags[1:]) if d]
    sparse = [s for s, d in zip(steps[1:], flags[1:]) if not d]
    sec = r.get("sections_s") or {}
    p = r.get("decode_profile") or {}
    vae = sec.get("vae", 0.0)
    queue, wait, join = (sum(p.get(k, 0.0) for k in ks) for ks in (QUEUE, WAIT, JOIN))
    d = mean(dense)
    out = {
        "clip": r["render_s"],
        "text": sec.get("encoder", 0.0),
        "frame": sec.get("vae_encode", 0.0),
        "dense_n": len(dense) + (1 if d is not None else 0),
        "dense": d,
        "sparse_n": len(sparse),
        "sparse": mean(sparse),
        # the first forward is dense in every arm: what it takes over a steady dense forward is set-up
        "setup": steps[0] - d if d is not None else None,
        "first": steps[0],
        "denoise": sec.get("denoising", 0.0),
        "denoise_other": sec.get("denoising", 0.0) - sum(steps),
        "audio": sec.get("audio", 0.0),
        "vae": vae,
        "vae_queue": queue,
        "vae_wait": wait,
        "vae_join": join,
        "vae_other": vae - queue - wait - join,
        "rest": r["render_s"] - sum(sec.get(k, 0.0) for k in ("encoder", "vae_encode", "denoising", "audio", "vae")),
        "export": r.get("export_s"),
        "load1": (r.get("host") or {}).get("load1"),
    }
    return out


def arms(rows):
    out = {}
    for r in rows:
        a = out.setdefault(
            stem(r["name"], r.get("label")),
            {"clips": [], "warm": [], "failed": [], "compiled": [], "rung": set(), "flags": set(), "bad_flags": 0, "lat": {}},
        )
        a.setdefault("label", r.get("label"))
        for line in r.get("log") or []:
            m = re.search(r"packed sequence\D*(\d+)\D+(\d+)", line)
            if m:
                a["rung"].add(f"{m.group(1)} rows, rung {m.group(2)}")
        if r.get("error"):
            a["failed"].append(f"{r['name']}: {r['error'][:120]}")
            continue
        if r.get("warm_up"):
            a["warm"].append(r["render_s"])
            continue
        s = split(r)
        if s is None:
            a["failed"].append(f"{r['name']}: steps or flags missing")
            continue
        if s["setup"] is not None and s["setup"] > COMPILED_S:
            a["compiled"].append(f"{r['name']} {r['render_s']:.2f} s (forward 1 {s['first']:.2f} s)")
            continue
        a["meta"] = {k: r.get(k) for k in ("kind", "attention", "forwards", "frames", "per_request_env", "label")}
        a["meta"]["job"] = r.get("job")
        a["flags"].add("".join("d" if d else "s" for d in (r.get("dense_steps") or [])[-r["forwards"] :]))
        a["bad_flags"] += 0 if r.get("flags_ok", True) else 1
        a["lat"][f"c{r['case']}-s{r['seed']}"] = r.get("latent_sha256")
        a["clips"].append(s)
    for a in out.values():
        if a["clips"]:
            a["mean"] = {k: mean([c[k] for c in a["clips"]]) for k in a["clips"][0]}
            a["lo"], a["hi"] = (f(c["clip"] for c in a["clips"]) for f in (min, max))
    return out


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def line(name, a, table):
    if not a.get("clips"):
        return f"{name}: no steady clip yet ({len(a['warm'])} warm-up, {len(a['failed'])} failed)."
    m, meta = a["mean"], a["meta"]
    secs = round((meta["frames"] - 1) / 24.0) if meta.get("frames") else "?"
    parts = [f"text encode {f2(m['text'])}", f"frame encode {f2(m['frame'])}"]
    if m["dense"] is not None:
        parts += [f"set-up {f2(m['setup'])}", f"{m['dense_n']:.0f} x {m['dense']:.3f} dense"]
    else:
        parts += [f"forward 1 {f2(m['first'])} (dense, set-up inside)"]
    if m["sparse"] is not None:
        parts += [f"{m['sparse_n']:.0f} x {m['sparse']:.3f} sparse"]
    parts += [
        f"denoise other {f2(m['denoise_other'])}",
        f"audio decode {f2(m['audio'])}",
        f"video decode {f2(m['vae'])} (queueing ops {f2(m['vae_queue'])}, readback and wait {f2(m['vae_wait'])}, "
        f"joining {f2(m['vae_join'])}, other {f2(m['vae_other'])})",
        f"rest {f2(m['rest'])}",
    ]
    total = (
        m["text"] + m["frame"] + m["first"] + (m["dense"] or 0) * (m["dense_n"] - 1 if m["dense"] else 0)
        + (m["sparse"] or 0) * m["sparse_n"] + m["denoise_other"] + m["audio"] + m["vae"] + m["rest"]
    )  # fmt: skip
    env = " ".join(f"{k}={v}" for k, v in (meta.get("per_request_env") or {}).items()) or "none"
    text = (
        f"{name} ({KIND.get(meta['kind'], meta['kind'])}, {secs} s clip, {meta['forwards']} forwards "
        f"{'/'.join(sorted(a['flags']))}, attention {meta['attention']}, per-request env {env}, n={len(a['clips'])}): "
        f"clip {f2(m['clip'])} s ({f2(a['lo'])}-{f2(a['hi'])}) = " + " + ".join(parts) + f"; residue {m['clip'] - total:+.2f}."
    )
    c = CONTROL.get(name)
    if c and table.get(c, {}).get("clips"):
        cm = table[c]["mean"]
        text += f" Against {c} ({f2(cm['clip'])} s): {cm['clip'] - m['clip']:+.2f} s saved a clip"
        if "v32" in name or "lofi" in name:
            same = [k for k, v in a["lat"].items() if v and table[c]["lat"].get(k) == v]
            text += (
                f", video decode {f2(cm['vae'])} -> {f2(m['vae'])} s ({cm['vae'] - m['vae']:+.2f}); "
                f"same decode input as the control on {len(same)} of {len(a['lat'])} clips"
            )
        text += "."
    elif c:
        text += f" Control {c} not measured yet."
    if isinstance(secs, int):
        text += f" Clip length {secs} s: {secs - m['clip']:+.2f} s spare a clip."
        if secs == 10:
            text += f" Over the 3.7 s target for a 10 s clip by {m['clip'] - TARGET_S:.2f} s."
    if a["rung"]:
        text += f" Packed: {'; '.join(sorted(a['rung']))}."
    if name.endswith(WRONG_RUNG):
        text += " NOT serving's time: this job's ladder padded the clip to rung 120320; serving pads it to 77824."
    if a["warm"]:
        text += f" Warm-up clip (not counted): {', '.join(f2(w) for w in a['warm'])} s."
    if a["compiled"]:
        text += (
            f" Left out of the means (compiled programs for a rung its warm-up clip had not used): "
            f"{'; '.join(a['compiled'])}."
        )
    if a["bad_flags"]:
        text += f" WARNING: {a['bad_flags']} clips ran other dense flags than planned."
    if a["failed"]:
        text += f" Failed: {'; '.join(a['failed'])}."
    return text


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("note", "full", "json"):
        sys.exit(__doc__)
    mode, prefix = sys.argv[1], sys.argv[2]
    table = arms(load(prefix))
    if mode == "json":
        for a in table.values():
            a["rung"], a["flags"] = sorted(a["rung"]), sorted(a["flags"])
        print(json.dumps(table, indent=1))
        return
    names = [n for n in ORDER if n in table] + sorted(n for n in table if n not in ORDER)
    if mode == "note":
        label = sys.argv[3]
        names = [n for n in names if table[n].get("label") == label]
    print(
        "export: times are device and host seconds of the request without the export; "
        "kept clips are the /v1 export (x264 ultrafast crf 20, no sharpen)."
    )
    for n in names:
        print("- " + line(n, table[n], table))


if __name__ == "__main__":
    main()
