#!/usr/bin/env python3
"""rows1584.py: task 1584's timing rows, model-free, from the files of two labels (CPU light, stdlib only).
  rows1584.py <on label> <off label> [--root /home/smarton/fasth3/data/t1526/out]
For every timed clip token of either label (warm-ups `w...` are never rows) one line per arm, then one line per token
`on - off`. A token an arm has no record of prints `<token> <arm>: missing`.
Counted as tasks 1526 / 1560 and harness/bin/fasth3_ab.py do:
  record     the clip's last line in results.jsonl (bucket, call_s, export_s, host), else <label>-<token>.json
  events     the clip's last render in progress.jsonl (SectionStart/End, DenoiseStep), else the record's marks/step_t
  forward    a gap between two DenoiseStep events, the first from the start of the denoising section (post1526.forwards)
  steady     the median of the later forwards (fasth3_ab: `ms per forward`)
  set-up     the first forward minus one steady forward (fasth3_ab.split)
  vae, encoder, audio   SectionEnd - SectionStart
  other      the residue: call_s minus all parts above, so the parts add up to call_s. It holds the gaps between
             sections, the denoising section's tail after its last step, the later forwards' distance from their
             median, and the call's time outside the sections.
  packed     `packed sequence N -> bucket B` of run.log before the clip's own `T1205 clip <name>:` line (post1526)
  noise      video and audio sha256_of_bytes of noise/<label>-<scene><mode>[-z<size>]-n<frames>-s<seed>.json, else the
             record's noise_sha256 (marked `record`); equal = both parts there and equal in on and off
export_s is outside call_s and printed apart.
"""
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = "/home/smarton/fasth3/data/t1526/out"
TOKEN = re.compile(r"([a-z]*?)([a-z0-9]+?)s-(?:z(\d+x\d+)-)?n(\d+)-f(\d+)-([a-z])-s(\d+)")
PACKED = re.compile(r"packed sequence (\d+) -> bucket (\d+)")
CLIP_LINE = re.compile(r"T1205 clip ([A-Za-z0-9_-]+): ")
PARTS = ("forwards", "set-up", "vae", "encoder", "audio", "other")


def jlines(path):
    out = []
    try:
        for line in open(path, errors="replace"):
            if line.strip().startswith("{"):
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass  # a line still being written
    except OSError:
        pass
    return out


def jload(path):
    try:
        v = json.load(open(path))
        return v[0] if isinstance(v, list) and v else v
    except (OSError, ValueError):
        return None


def tokens(folder, label):
    """the timed clip tokens of a label: its clip json files and the clips of results.jsonl, warm-ups left out"""
    found = {f.name[len(label) + 1 : -5] for f in folder.glob(f"{label}-*.json")}
    found |= {str(r.get("clip", ""))[len(label) + 1 :] for r in jlines(folder / "results.jsonl") if str(r.get("clip", "")).startswith(label + "-")}
    return {t for t in found if t and not t.startswith("w")}


def packed(folder):
    """clip name -> (packed sequence, bucket) of its last render, from run.log"""
    out, pending = {}, None
    try:
        for line in open(folder / "run.log", errors="replace"):
            m = PACKED.search(line)
            if m:
                pending = (int(m.group(1)), int(m.group(2)))
                continue
            m = CLIP_LINE.search(line)
            if m:
                out[m.group(1)] = pending
                pending = None
    except OSError:
        pass
    return out


def events(folder, name, rec):
    """(section name -> (start, end), step times, source) of the clip's last render"""
    mine = [e for e in jlines(folder / "progress.jsonl") if e.get("clip") == name]
    starts = [i for i, e in enumerate(mine) if e.get("kind") == "SectionStart" and e.get("name") == "encoder"]
    mine = mine[starts[-1] :] if starts else mine
    sec, steps, open_at = {}, [], {}
    for e in mine:
        if e.get("kind") == "SectionStart":
            open_at[e.get("name")] = e["t"]
        elif e.get("kind") == "SectionEnd" and e.get("name") in open_at:
            sec[e["name"]] = (open_at[e["name"]], e["t"])
        elif e.get("kind") == "DenoiseStep":
            steps.append(e["t"])
    if "denoising" in sec and steps:
        return sec, steps, "progress.jsonl"
    marks = rec.get("marks") or {}
    sec = {k[:-6]: (marks[k], marks[k[:-6] + ":end"]) for k in marks if k.endswith(":start") and k[:-6] + ":end" in marks}
    return sec, list(rec.get("step_t") or []), "record"


def noise(folder, label, tok, rec):
    """({"video": sha, "audio": sha} or None, where it was read)"""
    m = TOKEN.fullmatch(tok)
    if m:
        kind = m.group(2) + m.group(6) + (f"-z{m.group(3)}" if m.group(3) else "")
        j = jload(folder / "noise" / f"{label}-{kind}-n{m.group(4)}-s{m.group(7)}.json")
        if j:
            got = {p: (j.get(p) or {}).get("sha256_of_bytes") for p in ("video", "audio")}
            if all(got.values()):
                return got, "noise/*.json"
    got = rec.get("noise_sha256") or None
    return (got, "record") if got else (None, "none")


def row(root, label, tok, logs):
    """the arm's row of one token, or None when the label holds no record of it"""
    folder, name = root / label, f"{label}-{tok}"
    recs = [r for r in jlines(folder / "results.jsonl") if r.get("clip") == name]
    rec = recs[-1] if recs else jload(folder / f"{name}.json")
    if not rec or rec.get("call_s") is None:
        return None
    r = {"rec": rec, "call": float(rec["call_s"]), "export": rec.get("export_s"), "bucket": rec.get("bucket")}
    if label not in logs:
        logs[label] = packed(folder)
    r["packed"] = (logs[label].get(name) or (None, None))[0]
    req, shape, fps = rec.get("request") or {}, rec.get("frames_shape") or [], rec.get("fps") or 24
    r["frames"] = req.get("num_frames") or (shape[0] if shape else None)
    r["size"] = f"{req.get('width', '?')}x{req.get('height', '?')}"
    r["seconds"] = int(r["frames"] / fps) if r["frames"] else None
    sec, steps, r["events"] = events(folder, name, rec)
    r["n"] = len(steps)
    span = {k: sec[k][1] - sec[k][0] for k in sec}
    parts = None
    if "denoising" in sec and len(steps) >= 2 and all(k in span for k in ("vae", "encoder", "audio")):
        gaps = [b - a for a, b in zip([sec["denoising"][0]] + steps, steps)]
        r["steady"] = statistics.median(gaps[1:])
        parts = {"forwards": len(steps) * r["steady"], "set-up": gaps[0] - r["steady"], "vae": span["vae"], "encoder": span["encoder"], "audio": span["audio"]}
        parts["other"] = r["call"] - sum(parts.values())
    r["parts"] = parts
    r["noise"], r["noise_from"] = noise(folder, label, tok, rec)
    return r


def show(tok, arm, r, same):
    host = r["rec"].get("host") or {}
    out = [f"{tok} {arm}: {r['seconds']} s {r['size']} {r['frames']} frames"]
    out.append(f"packed {r['packed'] if r['packed'] is not None else 'not recorded'} bucket {r['bucket'] if r['bucket'] is not None else 'not recorded'}")
    p = r["parts"]
    if p:
        out.append(
            f"call_s {r['call']:.3f} = {r['n']} x {r['steady']:.3f} forwards ({p['forwards']:.3f}) + set-up {p['set-up']:.3f} + vae {p['vae']:.3f}"
            f" + encoder {p['encoder']:.3f} + audio {p['audio']:.3f} + other {p['other']:.3f}"
        )
    else:
        out.append(f"call_s {r['call']:.3f} (no split: sections or steps not recorded)")
    out.append("export_s " + ("not recorded" if r["export"] is None else f"{float(r['export']):.3f}"))
    if host:
        gb = lambda k: "?" if host.get(k) is None else f"{host[k] / 1024:.0f}"
        out.append(f"host load1 {host.get('load1', float('nan')):.1f} free {gb('mem_free_mb')} GB available {gb('mem_available_mb')} GB")
    else:
        out.append("host not recorded")
    out.append(f"noise {str((r['noise'] or {}).get('video'))[:12]} ({r['noise_from']}) {same}")
    return " | ".join(out)


def main(argv):
    root = Path(ROOT)
    if "--root" in argv:
        i = argv.index("--root")
        if i + 1 >= len(argv):
            sys.exit(__doc__.strip())
        root = Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
    if len(argv) != 2:
        sys.exit(__doc__.strip())
    on, off = argv
    toks = sorted(tokens(root / on, on) | tokens(root / off, off))
    if not toks:
        print(f"no timed clip under {root / on} or {root / off}")
        return 1
    logs = {}
    for tok in toks:
        a, b = row(root, on, tok, logs), row(root, off, tok, logs)
        if a and b:
            eq = bool(a["noise"]) and a["noise"] == b["noise"] and all(a["noise"].values())
            same = "on = off" if eq else "on and off DIFFER or not recorded: no row"
        else:
            same = "not compared"
        for arm, r in (("on", a), ("off", b)):
            print(show(tok, arm, r, same) if r else f"{tok} {arm}: missing")
        if a and b:
            line = f"{tok} on - off: call_s {a['call'] - b['call']:+.3f} s"
            if a["parts"] and b["parts"]:
                line += f" (steady forward {a['steady'] - b['steady']:+.3f}; " + ", ".join(f"{k} {a['parts'][k] - b['parts'][k]:+.3f}" for k in PARTS) + ")"
            if a["export"] is not None and b["export"] is not None:
                line += f"; export_s {float(a['export']) - float(b['export']):+.3f}"
            print(line + ("" if same == "on = off" else "; start noise not equal: not a row"))
        else:
            print(f"{tok} on - off: not there (an arm is missing)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
