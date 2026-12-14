"""t1896 rows by the RULE (data/t1896/RULE), from the dump folders drive1896.py writes. numpy + stdlib only.

Run: python -I rows1896.py <a1 dump dir> [<a2 dump dir>]
  a1: arms D, sham, R, Z of one job. a2 (the conditional pair): arms R0, Z0 of a second job.
Writes rows.json into the last folder given and prints a short summary. Exit 0: rows.json written; 2: unusable input.

Per stream (audio velocity, video velocity), in float64:
  relative RMS of (A, B) = rms(x_A - x_B) / rms(x_D), x_D = arm D's velocity of that stream in the a1 dump;
  floor = max(10 x relative RMS of (D, sham), 1e-6);
  D-R, R-Z, D-Z: 'detected' when every value of both arms is finite and the relative RMS is above the floor, else
  'not detected'; a non-finite value: 'invalid'; D-sham is reported, not judged; any failed check: 'check failed'.
  a2: voice-response norm = relative RMS of (R0, Z0) over the SAME rms(x_D) of a1; 'flag met' when it is more than
  2 x the R-Z norm of a1 and above the floor, else 'flag not met'.
Checks: (a) forward arguments (indices, positions, levels, padding; not the target rows, which are reported beside),
host time levels and the text / picture prefix segments equal between arms; (b) consumed voice rows == bfloat16 cast
of the fed rows, bit for bit; (c) voice t = r = 1, endpoint t = r = 0.999; (d) sham's consumed voice rows == D's;
(e) one forward per arm, halted right after forward 0, no errors, finite velocities. a2 runs (a), (b), (c), (e).
A required item the driver did not record is named 'not recorded' and fails its check. Labels only, no verdict.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ARMS1, ARMS2 = ("D", "sham", "R", "Z"), ("R0", "Z0")
PAIRS = (("D", "sham"), ("D", "R"), ("R", "Z"), ("D", "Z"))
STREAMS = (("audio", "a"), ("video", "v"))
FLOOR_X, FLOOR_MIN, FLAG_X = 10.0, 1e-6, 2.0
VOICE_ROLE, ENDPOINT_ROLE, VOICE_LEVEL, ENDPOINT_LEVEL = "condition_audio", "condition_video", 1.0, 0.999
NR = "not recorded"
MISSING = object()
K_BIT = "consumed voice rows equal the bfloat16 cast of the fed rows bit for bit"
K_HALT = "halted right after forward 0"
K_ARGS = "forward arguments"
K_SEGS = "prefix segments (refined text, picture projection, voice projection)"
K_PROJ = "relative RMS against D's (over rms of D's)"
K_ENDS = "equal the bfloat16 cast of the fed endpoint rows bit for bit"
SEGS = ("refined text", "picture projection", "voice projection: shape, dtype, first row")
# The rows the forward starts from are its state, not a discrete argument: reported beside the checks, not judged.
TARGETS = ("video_1BVC", "audio_1BAC")
K_IN = ("target video rows in: sha256", "target audio rows in: sha256")
K_IN_OK = (
    "target video rows in equal the cast of the fed rows",
    "target audio rows in equal the cast of the fed rows",
    "fed rows outside the voice slot equal the request's",
    "host rows untouched by the arm",
)
MAX_LINES = 25


def fsha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def rms(a):
    with np.errstate(all="ignore"):
        return float(np.sqrt(np.mean(np.square(np.asarray(a, dtype=np.float64)))))


def rel_rms(a, b, den):
    with np.errstate(all="ignore"):  # a zero or non-finite denominator gives a non-finite row, not a crash
        return float(np.float64(rms(a.astype(np.float64) - b.astype(np.float64))) / np.float64(den))


def bf16(x):
    """float32 -> bfloat16 (round to nearest, ties to even) -> float32, on the uint32 view; NaN -> 0x7FC0 (torch)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    top = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    top = np.where(np.isnan(x), 0x7FC0, top)
    return (top << 16).astype(np.uint32).view(np.float32)


def same_bits(a, b):
    return a is not None and b is not None and a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def finite(a):
    return bool(np.isfinite(a).all())


def load(folder, name, gone):
    try:
        return np.load(folder / name, allow_pickle=False)
    except Exception as e:  # noqa: BLE001 - a missing or broken file is a named gap, not a crash
        gone.append(f"{name}: {type(e).__name__}")
        return None


def read_job(folder, tag, expected):
    """One dump folder: meta.json, the arms with a record and their arrays. (None, why) when meta.json is unusable."""
    try:
        meta = json.loads((folder / "meta.json").read_text())
        if not isinstance(meta, dict):
            raise ValueError("not an object")
    except Exception as e:  # noqa: BLE001
        return None, f"{folder / 'meta.json'}: {type(e).__name__}: {str(e)[:120]}"
    recs = meta.get("arms") if isinstance(meta.get("arms"), dict) else {}
    arms = {}
    for name, rec in recs.items():
        if not isinstance(rec, dict):
            continue
        arm = {"rec": rec, "gone": []}
        for stream, s in STREAMS:
            arm[stream] = load(folder, f"{name}-vel-{s}.npy", arm["gone"])
        for key in ("fed", "consumed", "proj"):
            arm[key] = load(folder, f"{name}-voice-{key}.npy", arm["gone"])
        arms[name] = arm
    req = meta.get("request") if isinstance(meta.get("request"), dict) else {}
    roles = req.get("roles") if isinstance(req.get("roles"), list) else None
    return {
        "tag": tag,
        "dir": folder,
        "meta": meta,
        "arms": arms,
        "req": req,
        "roles": roles,
        "expected": expected,
    }, None


def level0(rec, roles):
    """The time levels of forward 0: the first record before forward 0 with one value per slot role. (The first arm
    of a process can also carry the 32-slot writes of the adaLN tables; those are not a forward's levels.)"""
    levels = rec.get("levels")
    if roles is None or not isinstance(levels, list):
        return None
    for lv in levels:
        if (
            isinstance(lv, dict)
            and lv.get("before_forward") == 0
            and isinstance(lv.get("t"), list)
            and len(lv["t"]) == len(roles)
        ):
            return lv
    return None


def differing(names, item, values):
    """None when the item is recorded in every arm and equal between them, else what is wrong with it. A tensor is
    compared by shape, dtype and its sha256 on the first and the last device (every device where all arms read all)."""

    def canon(v, unique):
        if isinstance(v, dict):
            keys = ("shape", "dtype", "first", "last", "values", "first_row") + (("unique",) if unique else ())
            return {k: v[k] for k in keys if k in v}
        return v

    gone = [
        a
        for a in names
        if values[a] is MISSING
        or (isinstance(values[a], dict) and not {"shape", "dtype", "first", "last"} <= set(values[a]))
    ]
    failed = [a for a in names if isinstance(values[a], str) and values[a].startswith("<read failed")]
    if gone or failed:
        return f"{item}: {NR} in {', '.join(gone)}" if gone else f"{item}: read failed in {', '.join(failed)}"
    unique = all(isinstance(values[a], dict) and "unique" in values[a] for a in names)
    differ = [a for a in names if canon(values[a], unique) != canon(values[names[0]], unique)]
    return f"{item}: {', '.join(differ)} differ from {names[0]}" if differ else None


def arm_args(arms):
    return {a: arm["rec"].get(K_ARGS) if isinstance(arm["rec"].get(K_ARGS), dict) else {} for a, arm in arms.items()}


def target_rows(arms):
    """The rows each arm's forward starts from (the fixed forward-0 state): equal between the arms? Not a check."""
    names, args = list(arms), arm_args(arms)
    todo = [(k, {a: args[a].get(k, MISSING) for a in names}) for k in TARGETS]
    todo += [(k, {a: arms[a]["rec"].get(k, MISSING) for a in names}) for k in K_IN]
    bad = [why for why in (differing(names, item, values) for item, values in todo) if why]
    driver = {a: {k: arms[a]["rec"].get(k, NR) for k in K_IN_OK} for a in names}
    return {"equal between arms": bool(names) and not bad, "items that differ": bad, "driver recorded": driver}


def check_a(arms, roles, skip=TARGETS):
    """Every recorded forward argument but the target rows, the host time levels, traced / pad_to and the text and
    picture prefix segments: equal between the arms."""
    names = list(arms)
    items, bad = [], []

    def compare(item, values):
        items.append(item)
        why = differing(names, item, values)
        if why:
            bad.append(why)

    if not names:
        return {"pass": False, "items": 0, "mismatches": 1, "names": [f"arms: {NR}"], "compared": []}
    args = arm_args(arms)
    keys = [k for k in dict.fromkeys(k for a in names for k in args[a]) if k not in skip]
    for k in keys:
        compare(k, {a: args[a].get(k, MISSING) for a in names})
    groups = {
        "indices": [k for k in keys if "indices" in k],
        "positions (rope)": [k for k in keys if k.startswith("rope")],
    }
    groups.update({k: [k] if k in keys else [] for k in ("logical_n", "pad_to", "traced")})
    for group, found in groups.items():
        if not found:
            items.append(group)
            bad.append(f"{group}: {NR}")
    for key in ("t", "r"):
        lv = {a: level0(arms[a]["rec"], roles) for a in names}
        compare(
            f"time level {key} (forward 0, per slot)",
            {a: lv[a][key] if lv[a] and isinstance(lv[a].get(key), list) else MISSING for a in names},
        )
    for key in ("traced", "pad_to"):
        compare(f"{key} (arm record)", {a: arms[a]["rec"].get(key, MISSING) for a in names})
    for j, what in enumerate(SEGS):
        values = {}
        for a in names:
            segs = arms[a]["rec"].get(K_SEGS)
            v = segs[j] if isinstance(segs, list) and len(segs) == len(SEGS) and isinstance(segs[j], dict) else MISSING
            if v is not MISSING and j == 2:  # the voice projection's values differ by design
                v = [v.get("shape", NR), v.get("dtype", NR), v.get("first_row", NR)]
            values[a] = v
        compare(f"prefix segment {j} ({what})", values)
    return {
        "pass": not bad,
        "items": len(items),
        "mismatches": len(bad),
        "names": bad,
        "compared": items,
        "arms": names,
    }


def check_b(arms):
    out, bad = {}, []
    for a, arm in arms.items():
        fed, got = arm["fed"], arm["consumed"]
        if fed is None or got is None:
            mine = NR
        elif fed.dtype != np.float32 or got.dtype != np.float32:
            mine = f"dtype {fed.dtype} / {got.dtype}, float32 wanted"
        else:
            mine = bool(same_bits(bf16(fed), got))
        out[a] = {"computed here": mine, "driver recorded": arm["rec"].get(K_BIT, NR)}
        if mine is not True or out[a]["driver recorded"] is not True:
            bad.append(f"{a}: here {mine}, driver {out[a]['driver recorded']}")
    return {"pass": bool(out) and not bad, "arms": out, "detail": "; ".join(bad) or f"{len(out)} arms bit-equal"}


def check_c(arms, roles):
    if roles is None or VOICE_ROLE not in roles or ENDPOINT_ROLE not in roles:
        return {"pass": False, "detail": f"slot roles: {NR if roles is None else roles}", "roles": roles}
    iv, ie = roles.index(VOICE_ROLE), roles.index(ENDPOINT_ROLE)
    f32 = np.float32
    out, bad = {}, []
    for a, arm in arms.items():
        lv = level0(arm["rec"], roles)
        t, r = (lv.get("t"), lv.get("r")) if lv else (None, None)
        numbers = isinstance(t, list) and isinstance(r, list) and len(r) == len(roles)
        numbers = numbers and all(isinstance(v, (int, float)) for v in (t[iv], r[iv], t[ie], r[ie]))
        if not numbers:
            out[a] = NR
            bad.append(f"{a}: time levels t and r of forward 0 {NR}")
            continue
        out[a] = {
            "voice t, r": [t[iv], r[iv]],
            "endpoint t, r": [t[ie], r[ie]],
            "level records": len(arm["rec"]["levels"]),
        }
        ok = f32(t[iv]) == f32(VOICE_LEVEL) == f32(r[iv]) and f32(t[ie]) == f32(ENDPOINT_LEVEL) == f32(r[ie])
        if not ok:
            bad.append(f"{a}: voice t, r {t[iv]:.6g}, {r[iv]:.6g}; endpoint t, r {t[ie]:.6g}, {r[ie]:.6g}")
    return {"pass": bool(out) and not bad, "arms": out, "roles": roles, "voice slot": iv, "endpoint slot": ie,
            "detail": "; ".join(bad) or f"{len(out)} arms: voice t = r = 1, endpoint t = r = 0.999"}  # fmt: skip


def check_d(arms):
    gone = [a for a in ("D", "sham") if a not in arms or arms[a]["consumed"] is None]
    if gone:
        return {"pass": False, "detail": f"consumed voice rows of {', '.join(gone)}: {NR}"}
    same = bool(same_bits(arms["D"]["consumed"], arms["sham"]["consumed"]))
    return {
        "pass": same,
        "detail": (
            "sham's consumed voice rows equal D's bit for bit" if same else "sham's consumed voice rows differ from D's"
        ),
    }


def check_e(job):
    meta, out, bad = job["meta"], {}, []
    ledger = meta.get("ledger") if isinstance(meta.get("ledger"), list) else None
    job_id = "?" if meta.get("job") is None else str(meta["job"])
    for a, arm in job["arms"].items():
        rec = arm["rec"]
        forwards = NR
        if ledger is not None:  # a ledger line: "<time> <job> <arm>", written before the forward
            forwards = sum(
                1
                for p in (str(line).split() for line in ledger)
                if len(p) >= 2 and p[-1] == a and " ".join(p[1:-1]) == job_id
            )
        levels = rec.get("levels") if isinstance(rec.get("levels"), list) else []
        o = {"forwards of this job in the ledger": forwards, K_HALT: rec.get(K_HALT, NR), "errors": rec.get("errors", NR),
             "fatal": rec.get("fatal", NR), "notes": rec.get("notes", NR),
             "level records after forward 0": sum(1 for lv in levels if not (isinstance(lv, dict) and lv.get("before_forward") == 0)),
             "velocities finite": {s: finite(arm[s]) if arm[s] is not None else NR for s, _ in STREAMS}}  # fmt: skip
        out[a] = o
        why = []
        if forwards != 1:
            why.append(f"forwards {forwards}")
        if o[K_HALT] is not True:
            why.append(f"halted {o[K_HALT]}")
        if o["errors"] != [] or o["fatal"] is not None:
            why.append(f"errors {str(o['errors'])[:80]}, fatal {str(o['fatal'])[:80]}")
        why += [
            f"{s} velocity {'not finite' if v is False else v}"
            for s, v in o["velocities finite"].items()
            if v is not True
        ]
        if why:
            bad.append(f"{a}: {', '.join(why)}")
    return {
        "pass": bool(out) and not bad,
        "arms": out,
        "detail": "; ".join(bad) or f"{len(out)} arms: one forward, halted, no errors, finite",
    }


def run_checks(job, letters):
    arms, roles = job["arms"], job["roles"]
    every = {"a": lambda: check_a(arms, roles), "b": lambda: check_b(arms), "c": lambda: check_c(arms, roles),
             "d": lambda: check_d(arms), "e": lambda: check_e(job)}  # fmt: skip
    return {k: every[k]() for k in letters}


def arm_report(job, name, proj_d):
    arm, out = job["arms"][name], {}
    vel = arm["rec"].get("velocity") if isinstance(arm["rec"].get("velocity"), dict) else {}
    for stream, s in STREAMS:
        x, f = arm[stream], f"{name}-vel-{s}.npy"
        rec = vel.get(stream) if isinstance(vel.get(stream), dict) else {}
        if x is None:
            out[stream] = {"file": f, "cannot be given": "file missing or unreadable"}
            continue
        data = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        out[stream] = {"file": f, "file sha256": fsha(job["dir"] / f), "data sha256": data, "shape": list(x.shape),
                       "dtype": str(x.dtype), "finite": finite(x), "rms": rms(x),
                       "driver recorded": {k: rec.get(k, NR) for k in ("sha256", "rms", "finite")},
                       "data sha256 equals the driver's record": data == rec["sha256"] if "sha256" in rec else NR}  # fmt: skip
    p = arm["proj"]
    if p is None or proj_d is None or p.shape != proj_d.shape:
        why = (
            "this arm's voice-proj file" if p is None else "D's voice-proj file" if proj_d is None else "shapes differ"
        )
        out["voice projection"] = {"cannot be given": why}
    else:
        out["voice projection"] = {K_PROJ: rel_rms(p, proj_d, rms(proj_d)),
                                   "rms": rms(p), "shape": list(p.shape)}  # fmt: skip
    if arm["gone"]:
        out["files missing or unreadable"] = arm["gone"]
    return out


def pair_row(x, a, b, den, stream):
    """Relative RMS of (a, b) over the fixed denominator den; 'cannot be given' names what is missing."""
    row = {"pair": f"{a}-{b}", "label": None}
    gone = list(dict.fromkeys(n for n in (a, b) if x.get(n) is None))
    if gone or den is None:
        row["cannot be given"] = (
            f"no {stream} velocity of {', '.join(gone)}" if gone else f"no {stream} velocity of D (the denominator)"
        )
    elif x[a].shape != x[b].shape:
        row["cannot be given"] = f"shapes differ: {list(x[a].shape)} / {list(x[b].shape)}"
    else:
        row["rel_rms"] = rel_rms(x[a], x[b], den)
        row["finite"] = bool(finite(x[a]) and finite(x[b]) and np.isfinite(row["rel_rms"]))
    return row


def stream_rows(j1, stream, failed):
    x = {a: j1["arms"][a][stream] if a in j1["arms"] else None for a in ARMS1}
    den = rms(x["D"]) if x["D"] is not None else None
    rows = {f"{a}-{b}": pair_row(x, a, b, den, stream) for a, b in PAIRS}
    sham = rows["D-sham"]
    floor = max(FLOOR_X * sham["rel_rms"], FLOOR_MIN) if sham.get("finite") else None
    for key, row in rows.items():
        if "cannot be given" in row:
            continue
        if failed:
            row["label"] = "check failed" if row["finite"] else "check failed, invalid"
        elif not row["finite"]:
            row["label"] = "invalid"
        elif key == "D-sham":
            row["label"] = "reported, not judged"
        elif floor is None:
            row["cannot be given"] = "no floor: the D-sham row is missing or invalid"
        else:
            row["label"] = "detected" if row["rel_rms"] > floor else "not detected"
    return {"denominator rms(x_D)": den, "floor": floor, "rows": rows}


def response_row(j1, j2, stream, s1, failed):
    """a2: the voice-response norm of a stream beside the R-Z norm and the floor of a1."""
    x = {a: j2["arms"][a][stream] if j2 and a in j2["arms"] else None for a in ARMS2}
    row = pair_row(x, "R0", "Z0", s1["denominator rms(x_D)"], stream)
    orig = s1["rows"]["R-Z"]
    row.update({"original R-Z norm": orig.get("rel_rms"), "floor": s1["floor"]})
    d = j1["arms"]["D"][stream] if "D" in j1["arms"] else None
    if "cannot be given" in row:
        return row
    if d is not None and x["R0"].shape != d.shape:
        row["cannot be given"] = f"shape {list(x['R0'].shape)} is not a1's {list(d.shape)}"
    elif orig.get("rel_rms") is None or s1["floor"] is None:
        row["cannot be given"] = "no R-Z norm or no floor in a1"
    elif failed:
        row["label"] = "check failed" if row["finite"] and orig.get("finite") else "check failed, invalid"
    elif not (row["finite"] and orig.get("finite")):
        row["label"] = "invalid"
    else:
        row["voice-response norm"] = row["rel_rms"]
        met = row["rel_rms"] > FLAG_X * orig["rel_rms"] and row["rel_rms"] > s1["floor"]
        row["label"] = "flag met" if met else "flag not met"
    return row


def clean(v):
    """JSON values only: numpy scalars to Python, a non-finite number to its name."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else str(float(v))
    return v if v is None or isinstance(v, str) else str(v)


def g(v):
    return "-" if v is None else v if isinstance(v, str) else f"{v:.4g}"


def job_head(job):
    meta = job["meta"]
    gone = [a for a in job["expected"] if a not in job["arms"]]
    return {"dir": str(job["dir"]), "job": meta.get("job", NR), "arms asked": meta.get("arms_asked", NR),
            "arms with a record": list(job["arms"]), "arms without a record": gone, "complete": meta.get("complete", NR),
            "forwards in the ledger": meta.get("forwards_in_ledger", NR), "cap": meta.get("cap", NR),
            "driver notes": meta.get("notes", NR)}  # fmt: skip


def checks_lines(tag, checks):
    """One line with every check, then one line per failed check."""

    def short(k, c):
        extra = f" {c['items']} items, {c['mismatches']} mismatches" if k == "a" else ""
        return f"({k}) {'pass' if c['pass'] else 'fail'}{extra}"

    head = f"{tag} checks: " + " | ".join(short(k, c) for k, c in checks.items())
    fails = [
        f"{tag} ({k}) fail: {('; '.join(c['names']) if k == 'a' else c['detail'])[:150]}"
        for k, c in checks.items()
        if not c["pass"]
    ]
    return head, fails


def target_words(tr):
    if tr["equal between arms"]:
        return " | target rows in: equal between arms (reported)"
    return f" | target rows in: NOT equal between arms (reported): {'; '.join(tr['items that differ'])[:90] or NR}"


def arm_line(name, rep):
    parts = []
    for stream, s in STREAMS:
        r = rep[stream]
        odd = " (data sha256 is not the driver's)" if r.get("data sha256 equals the driver's record") is False else ""
        parts.append(
            f"vel-{s} {r['file sha256'][:16]} rms {g(r['rms'])}{odd}" if "rms" in r else f"vel-{s} cannot be given"
        )
    p = rep["voice projection"]
    parts.append(f"proj vs D {g(p.get(K_PROJ, 'cannot be given'))}")
    return f"{name:<4} " + " | ".join(parts)


def main(argv):
    if len(argv) not in (2, 3):
        print("usage: python -I rows1896.py <a1 dump dir> [<a2 dump dir>]")
        return 2
    folders = [Path(a) for a in argv[1:]]
    for f in folders:
        if not f.is_dir():
            print(f"unusable input: {f} is not a folder")
            return 2
    j1, why = read_job(folders[0], "a1", ARMS1)
    if j1 is None:
        print(f"unusable input: {why}")
        return 2
    lines, fails = [], []
    res = {"what": "t1896 rows by the RULE from drive1896.py dumps; labels only, no verdict",
           "rule": {"relative RMS": "rms(x_A - x_B) / rms(x_D), x_D of the a1 dump, float64",
                    "floor": f"max({FLOOR_X:g} x relative RMS of (D, sham), {FLOOR_MIN:g})",
                    "flag": f"voice-response norm > {FLAG_X:g} x the R-Z norm of a1 and above the floor"}}  # fmt: skip

    # a1: checks, rows, the conditional pair's trigger
    c1 = run_checks(j1, "abcde")
    failed1 = not all(c["pass"] for c in c1.values())
    streams = {stream: stream_rows(j1, stream, failed1) for stream, _ in STREAMS}
    rz = {stream: streams[stream]["rows"]["R-Z"] for stream in streams}
    said = {stream: rz[stream]["label"] or f"cannot be given ({rz[stream].get('cannot be given')})" for stream in rz}
    cond = "run" if rz["audio"]["label"] == "not detected" else "not run"
    proj_d = j1["arms"]["D"]["proj"] if "D" in j1["arms"] else None
    reps1 = {a: arm_report(j1, a, proj_d) for a in j1["arms"]}
    tr1 = target_rows(j1["arms"])
    res["a1"] = {**job_head(j1), "checks": c1, "any check failed": failed1, "streams": streams,
                 "conditional pair": cond, "conditional pair from": {"R-Z audio": said["audio"], "R-Z video": said["video"]},
                 "target rows in (reported, not a check)": tr1, "arms": reps1}  # fmt: skip
    h = res["a1"]
    lines.append(
        f"a1 {j1['dir']}: arms {' '.join(j1['arms']) or '-'}, complete {h['complete']}, ledger {h['forwards in the ledger']}/{h['cap']}"
    )
    if h["arms without a record"]:
        lines.append(f"a1 arms without a record: {' '.join(h['arms without a record'])} (their rows cannot be given)")
    head, f = checks_lines("a1", c1)
    lines.append(head + target_words(tr1))
    fails += f
    for stream, s in streams.items():
        cells = []
        for key, row in s["rows"].items():
            label = row["label"] if row["label"] else "cannot be given: " + row["cannot be given"]
            cells.append(f"{key} {g(row.get('rel_rms'))} {'(reported)' if label == 'reported, not judged' else label}")
        lines.append(f"{stream}: rms(D) {g(s['denominator rms(x_D)'])} floor {g(s['floor'])} | " + " | ".join(cells))
    lines.append(f"conditional pair: {cond} (R-Z audio: {said['audio']}; video: {said['video']})")
    lines += [arm_line(a, r) for a, r in reps1.items()]

    # a2: the conditional pair
    if len(folders) == 2:
        j2, why = read_job(folders[1], "a2", ARMS2)
        if j2 is None:
            res["a2"] = {"dir": str(folders[1]), "cannot be given": f"every a2 row: {why}"}
            lines.append(f"a2 rows cannot be given: {why}")
        else:
            c2 = run_checks(j2, "abce")
            failed2 = failed1 or not all(c["pass"] for c in c2.values())
            rows2 = {stream: response_row(j1, j2, stream, streams[stream], failed2) for stream, _ in STREAMS}
            reps2 = {a: arm_report(j2, a, proj_d) for a in j2["arms"]}
            ends, cast = {}, {}
            for a, arm in j2["arms"].items():
                held = [
                    arm["rec"][k]
                    for k in ("_tt_cond_video_short", "_tt_cond_video")
                    if isinstance(arm["rec"].get(k), dict)
                ]
                ends[a] = held[0].get("max abs", NR) if held else NR
                cast[a] = held[0].get(K_ENDS, NR) if held else NR
            with_d = {**({"D": j1["arms"]["D"]} if "D" in j1["arms"] else {}), **j2["arms"]}
            cross = check_a(with_d, j2["roles"], skip=())
            same_rows = {k: (j1["req"][k] == j2["req"][k] if k in j1["req"] and k in j2["req"] else NR)
                         for k in ("video_rows_sha256", "audio_rows_sha256")}  # fmt: skip
            tr2 = target_rows(j2["arms"])
            res["a2"] = {**job_head(j2), "checks": c2, "any check failed (a1 or a2)": failed2, "streams": rows2,
                         "endpoint rows": {"by design": "zeroed in R0 and Z0 (not a failed check)", "read back max abs": ends,
                                           "read back equal the cast of the fed rows (driver recorded)": cast},
                         "target rows in (reported, not a check)": tr2,
                         "a2 against a1's D (reported, not a check)": {"items that differ": cross["names"],
                                                                      "request rows equal a1's": same_rows},
                         "arms": reps2}  # fmt: skip
            h = res["a2"]
            zero = ", ".join(f"{a} {g(v)}" for a, v in ends.items())
            lines.append(
                f"a2 {j2['dir']}: arms {' '.join(j2['arms']) or '-'}, complete {h['complete']}, ledger {h['forwards in the ledger']}/{h['cap']}"
            )
            lines.append(f"a2 endpoint rows zeroed by design (read back max abs: {zero or NR}); not a failed check")
            if h["arms without a record"]:
                lines.append(
                    f"a2 arms without a record: {' '.join(h['arms without a record'])} (their rows cannot be given)"
                )
            head, f = checks_lines("a2", c2)
            lines.append(head + target_words(tr2))
            fails += f
            for stream, row in rows2.items():
                label = row["label"] if row["label"] else "cannot be given: " + row["cannot be given"]
                lines.append(f"{stream}: voice-response norm R0-Z0 {g(row.get('rel_rms'))} | original R-Z {g(row['original R-Z norm'])}"
                             f" | floor {g(row['floor'])} | {label}")  # fmt: skip
            lines += [arm_line(a, r) for a, r in reps2.items()]
            lines.append(
                f"a2 against a1's D, items that differ (reported): {'; '.join(cross['names'])[:150] or 'none'}"
            )

    out = folders[-1] / "rows.json"
    tmp = out.with_name("rows.json.tmp")
    tmp.write_text(json.dumps(clean(res), indent=1, allow_nan=False) + "\n")
    tmp.replace(out)
    room = MAX_LINES - 1 - len(lines)
    if len(fails) > room:
        fails = fails[: max(room - 1, 0)] + [
            f"({len(fails) - max(room - 1, 0)} more failed-check lines: see rows.json)"
        ]
    print("\n".join(lines + fails + [f"wrote {out}"]))
    return 0


if __name__ == "__main__":
    try:
        code = main(sys.argv)
    except Exception as e:  # noqa: BLE001 - a dump this script cannot read at all: one line, exit 2
        where = e.__traceback__
        while where.tb_next is not None:
            where = where.tb_next
        print(f"unusable input: {type(e).__name__}: {str(e)[:160]} (rows1896.py line {where.tb_lineno})")
        code = 2
    sys.exit(code)
