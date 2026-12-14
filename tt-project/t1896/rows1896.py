"""t1896 rows by the RULE (data/t1896/RULE), from the dump folders drive1896.py writes. numpy + stdlib only.

Run: python -I rows1896.py <a1 dump dir> [<a2 dump dir>]
  a1: arms D, sham, R, Z of one job. a2 (the conditional pair): arms R0, Z0 of a second job.
Writes rows.json into the last folder given and prints a short summary. Exit 0: rows.json written; 2: unusable input.

Per stream (audio velocity, video velocity), in float64:
  relative RMS of (A, B) = rms(x_A - x_B) / max(rms(x_D), 1e-12), x_D = arm D's velocity of that stream in the a1
  dump. Each row also gives the reference RMS rms(x_D), the absolute RMS and the largest absolute value of the
  difference, the finite counts of both arms and whether the two are bit-equal; with a reference RMS below 1e-12
  the row says that the absolute RMS is its number;
  floor = max(10 x relative RMS of (D, sham), 1e-6): never raised or changed here;
  D-R, R-Z, D-Z: 'detected' when every value of both arms is finite and the relative RMS is above the floor, else
  'not detected'; a non-finite value: 'invalid'; D-sham is reported and 'invalid replay' is not judged (the design
  gives no number); any failed check: 'check failed' (the rows are given, not to be read as a result).
  a2: voice-response norm = relative RMS of (R0, Z0) over the SAME denominator of a1; 'flag met' when it is more than
  2 x the R-Z norm of a1 and above the floor, else 'flag not met'.
Checks, all judged: (a) forward arguments (indices, positions, levels, lengths; the target rows are in f), host time
levels, traced / pad_to and the prefix segments' shapes and first rows equal between arms; (b) consumed voice rows ==
bfloat16 cast of the fed rows, bit for bit; (c) voice t = r = 1, endpoint t = r = 0.999; (d) sham's consumed voice
rows == D's; (e) one forward per arm, halted right after forward 0, no errors, finite velocities; (f) every unchanged
input byte-identical across the arms (target rows in, endpoint rows, text and picture prefix segments); (g) the
layout the driver read from the bound tensors: equal across the arms and the design's numbers (a self-test dump: a
sequence, read in order, equal across the arms); (h) the voice projection is refreshed in every arm and the source
table's voice rows after the forward equal it. a2 runs (a), (b), (c), (e), (f), (g), its form of (h) and 'a2 against
a1' (its unchanged inputs against a1's arm D; its endpoint rows are zero by design).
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
FLOOR_X, FLOOR_MIN, FLAG_X, DEN_MIN = 10.0, 1e-6, 2.0, 1e-12
VOICE_ROLE, ENDPOINT_ROLE, VOICE_LEVEL, ENDPOINT_LEVEL = "condition_audio", "condition_video", 1.0, 0.999
NR, NC = "not recorded", "not counted"
MISSING = object()
K_BIT = "consumed voice rows equal the bfloat16 cast of the fed rows bit for bit"
K_HALT = "halted right after forward 0"
K_ARGS = "forward arguments"
K_SEGS = "prefix segments (refined text, picture projection, voice projection)"
K_PROJ = "relative RMS against D's (over rms of D's)"
K_ENDS = "equal the bfloat16 cast of the fed endpoint rows bit for bit"
K_ENDS_SHA = "sha256 of the first 2016 rows"
K_ENDS_FED = "endpoint rows fed after the bfloat16 cast sha256"
K_SCHED = "scheduler step calls in the arm (step, step_coefficient)"
K_NOWRITE = "halted before any scheduler write"
K_TABLE = "source table voice rows equal the voice projection read before the forward"
K_PROJ_SHA = "voice projection rows sha256 (first 510, last device)"
SEGS = ("refined text", "picture projection", "voice projection")
ENDS = ("_tt_cond_video_short", "_tt_cond_video")  # the device buffers that can hold the endpoint rows
# The rows the forward starts from: its two target arguments, judged by check f with their hashes and dumps.
TARGETS = ("video_1BVC", "audio_1BAC")
K_IN = ("target video rows in: sha256", "target audio rows in: sha256")
K_IN_OK = (
    "target video rows in equal the cast of the fed rows",
    "target audio rows in equal the cast of the fed rows",
    "fed rows outside the voice slot equal the request's",
    "host rows untouched by the arm",
)
IN_FILES = (("in-a", K_IN[1]), ("in-v", K_IN[0]))  # <arm>-in-a.npy: every arm; <arm>-in-v.npy: a job's first arm
# The design's layout (ltx-rt-mac's design file, line 29; RULE check g): asked of every arm of a real job.
WANT_ROWS = {"voice rows": 510, "endpoint rows": 2016, "target audio rows": 810, "logical_n": 78205, "pad_to": 79872}
WANT_SEQ = {
    "voice": [[2293, 2803]],
    "endpoint latents": [[2803, 4819]],
    "target audio": [[4819, 5629]],
    "target video": [[5629, 78205]],
    "padding": [[78205, 79872]],
}
SHAM_LINE = (
    "'invalid replay' is not judged: the design gives no number for an 'unexpectedly large' sham difference"
    " (asked of ltx-rt-mac)"
)
SCHED_LINE = (
    "no scheduler step runs: each arm halts right after its single forward, before any scheduler write, so no"
    " 'updated target state' exists; the scheduler step calls of each arm are counted (0 wanted after the forward)"
)
PAD_LINE = (
    "zero participation of padded keys: not tested by a perturbation;"
    " the padding range and lengths are reported only"
)
NOT_A_RESULT = "the rows are given but are not to be read as a result"
MAX_LINES = 48


def fsha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def sha_of(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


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
    req = meta.get("request") if isinstance(meta.get("request"), dict) else {}
    roles = req.get("roles") if isinstance(req.get("roles"), list) else None
    arms = {}
    for name, rec in recs.items():
        if not isinstance(rec, dict):
            continue
        arm = {"rec": rec, "gone": [], "roles": roles, "due": []}
        for stream, s in STREAMS:
            arm[stream] = load(folder, f"{name}-vel-{s}.npy", arm["gone"])
        for key in ("fed", "consumed", "proj"):
            arm[key] = load(folder, f"{name}-voice-{key}.npy", arm["gone"])
        files = rec.get("files") if isinstance(rec.get("files"), list) else []
        for key, _ in IN_FILES:  # a dump the driver does not write for this arm is not a gap
            f = f"{name}-{key}.npy"
            if key == "in-a" or rec.get("order") == 0 or f in files:
                arm["due"].append(key)
            arm[key] = load(folder, f, arm["gone"]) if key in arm["due"] or (folder / f).exists() else None
        arms[name] = arm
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


def differing(names, item, values, plain=False):
    """None when the item is recorded in every arm and equal between them, else what is wrong with it. A tensor is
    compared by shape, dtype and its sha256 on the first and the last device (every device where all arms read all);
    plain: a record that is not a tensor's, compared whole."""

    def canon(v, unique):
        if isinstance(v, dict) and not plain:
            keys = ("shape", "dtype", "first", "last", "values", "first_row") + (("unique",) if unique else ())
            return {k: v[k] for k in keys if k in v}
        return v

    gone = [
        a
        for a in names
        if values[a] is MISSING
        or (not plain and isinstance(values[a], dict) and not {"shape", "dtype", "first", "last"} <= set(values[a]))
    ]
    failed = [a for a in names if isinstance(values[a], str) and values[a].startswith("<read failed")]
    if gone or failed:
        return f"{item}: {NR} in {', '.join(gone)}" if gone else f"{item}: read failed in {', '.join(failed)}"
    unique = all(isinstance(values[a], dict) and "unique" in values[a] for a in names)
    differ = [a for a in names if canon(values[a], unique) != canon(values[names[0]], unique)]
    return f"{item}: {', '.join(differ)} differ from {names[0]}" if differ else None


class Tally:
    """The items compared between arms (the first one is the reference) and what is wrong with them."""

    def __init__(self, names):
        self.names, self.items = list(names), []
        self.bad = [] if self.names else [f"arms: {NR}"]

    def compare(self, item, values, plain=False):
        self.items.append(item)
        why = differing(self.names, item, values, plain)
        if why:
            self.bad.append(why)

    def judge(self, item, why):
        """An item judged in its own way: why is None when it holds."""
        self.items.append(item)
        if why:
            self.bad.append(f"{item}: {why}")

    def result(self, **more):
        said = f"{len(self.items)} items, {len(self.bad)} mismatches" + (f": {self.bad[0]}" if self.bad else "")
        return {
            "pass": not self.bad,
            "items": len(self.items),
            "mismatches": len(self.bad),
            "names": self.bad,
            "compared": self.items,
            "arms": self.names,
            "detail": said,
            **more,
        }


def arm_args(arms):
    return {a: arm["rec"].get(K_ARGS) if isinstance(arm["rec"].get(K_ARGS), dict) else {} for a, arm in arms.items()}


def by_arm(arms, key):
    return {a: arm["rec"].get(key, MISSING) for a, arm in arms.items()}


def not_true(arms, key):
    """None when the driver recorded True under the key in every arm, else the arms and what they recorded."""
    seen = {a: arm["rec"].get(key, NR) for a, arm in arms.items()}
    return ", ".join(f"{a} {str(v)[:40]}" for a, v in seen.items() if v is not True) or None


def segment(arms, j, shape_only=False):
    """Prefix segment j of each arm as recorded; shape_only: its shape, dtype and first row (not its values)."""
    out = {}
    for a, arm in arms.items():
        segs = arm["rec"].get(K_SEGS)
        v = segs[j] if isinstance(segs, list) and len(segs) == len(SEGS) and isinstance(segs[j], dict) else MISSING
        if v is not MISSING and shape_only:
            v = [v.get("shape", NR), v.get("dtype", NR), v.get("first_row", NR)]
        out[a] = v
    return out


def fixed_items(tally, arms, skip, by_value):
    """Into the tally: every recorded forward argument but `skip`, the host time levels of forward 0, traced /
    pad_to and the three prefix segments (those in `by_value` by their hashes, the others by shape, dtype and first
    row). Returns the names of the arguments compared."""
    names, args = tally.names, arm_args(arms)
    keys = [k for k in dict.fromkeys(k for a in names for k in args[a]) if k not in skip]
    for k in keys:
        tally.compare(k, {a: args[a].get(k, MISSING) for a in names})
    lv = {a: level0(arms[a]["rec"], arms[a]["roles"]) for a in names}
    for key in ("t", "r"):
        tally.compare(
            f"time level {key} (forward 0, per slot)",
            {a: lv[a][key] if lv[a] and isinstance(lv[a].get(key), list) else MISSING for a in names},
        )
    for key in ("traced", "pad_to"):
        tally.compare(f"{key} (arm record)", by_arm(arms, key))
    for j, what in enumerate(SEGS):
        if j in by_value:
            tally.compare(f"prefix segment {j} ({what})", segment(arms, j))
        else:
            tally.compare(f"prefix segment {j} ({what}: shape, dtype, first row)", segment(arms, j, True))
    return keys


def dump_items(tally, arms):
    """Into the tally: the target rows in as the driver dumped them (<arm>-in-a.npy in every arm, <arm>-in-v.npy in
    a job's first arm): readable, the data of the sha256 the arm recorded, bit-equal to the reference arm's."""
    ref = tally.names[0]
    for key, k_sha in IN_FILES:
        due = [a for a in tally.names if key in arms[a]["due"] or arms[a][key] is not None]
        got = {a: arms[a][key] for a in due if arms[a][key] is not None}
        why = [f"missing or unreadable in {', '.join(a for a in due if a not in got)}"] if len(got) < len(due) else []
        said = {a: arms[a]["rec"].get(k_sha) for a in got}
        odd = [a for a, x in got.items() if isinstance(said[a], str) and sha_of(x) != said[a]]
        if odd:
            why.append(f"not the data of the recorded sha256 in {', '.join(odd)}")
        differ = [a for a, x in got.items() if ref in got and not same_bits(x, got[ref])]
        if differ:
            why.append(f"{', '.join(differ)} differ from {ref}")
        tally.judge(f"target rows in dump (<arm>-{key}.npy)", "; ".join(why) or None)


def endpoint_items(tally, arms):
    """Into the tally: the endpoint rows: the hash of the rows fed (after the cast) and, per device buffer that
    holds them, the hash of its first 2016 rows, the per-device record of the whole buffer and the driver's flag
    that the rows read back are the cast of the rows fed."""
    names = tally.names
    tally.compare(K_ENDS_FED, by_arm(arms, K_ENDS_FED))
    recs = {a: arms[a]["rec"] for a in names}
    held = {n: {a: recs[a].get(n) if isinstance(recs[a].get(n), dict) else None for a in names} for n in ENDS}
    none = [a for a in names if all(held[n][a] is None for n in ENDS)]
    tally.judge("endpoint rows read back from the device", f"{NR} in {', '.join(none)}" if none else None)
    for n in ENDS:
        got = held[n]
        if all(v is None for v in got.values()):
            continue
        for k, what in ((K_ENDS_SHA, K_ENDS_SHA), ("devices", "the whole buffer on every device")):
            tally.compare(f"{n}: {what}", {a: v.get(k, MISSING) if v else MISSING for a, v in got.items()})
        flag = {a: v.get(K_ENDS, NR) if v else NR for a, v in got.items()}
        off = [f"{a} {str(v)[:40]}" for a, v in flag.items() if v is not True]
        tally.judge(f"{n}: {K_ENDS}", ", ".join(off) or None)


def check_a(arms):
    """Every recorded forward argument but the target rows (check f), the host time levels, traced / pad_to and the
    prefix segments' shapes and first rows: equal between the arms."""
    tally = Tally(arms)
    if not tally.names:
        return tally.result()
    keys = fixed_items(tally, arms, TARGETS, ())
    groups = {
        "indices": [k for k in keys if "indices" in k],
        "positions (rope)": [k for k in keys if k.startswith("rope")],
    }
    groups.update({k: [k] if k in keys else [] for k in ("logical_n", "pad_to", "traced")})
    for group, found in groups.items():
        if not found:
            tally.judge(group, NR)
    return tally.result()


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
    return {
        "pass": bool(out) and not bad,
        "arms": out,
        "roles": roles,
        "voice slot": iv,
        "endpoint slot": ie,
        "detail": "; ".join(bad) or f"{len(out)} arms: voice t = r = 1, endpoint t = r = 0.999",
    }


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
        later = sum(1 for lv in levels if not (isinstance(lv, dict) and lv.get("before_forward") == 0))
        o = {
            "forwards of this job in the ledger": forwards,
            K_HALT: rec.get(K_HALT, NR),
            "errors": rec.get("errors", NR),
            "fatal": rec.get("fatal", NR),
            "notes": rec.get("notes", NR),
            "level records after forward 0": later,
            "velocities finite": {s: finite(arm[s]) if arm[s] is not None else NR for s, _ in STREAMS},
        }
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


def check_f(job):
    """Every unchanged input is byte-identical across the arms of the job: the target rows into the forward (the two
    forward arguments, the hashes of the rows read back, the driver's flags, the dumps), the endpoint rows and the
    text and picture prefix segments."""
    arms = job["arms"]
    tally = Tally(arms)
    if not tally.names:
        return tally.result()
    names, args = tally.names, arm_args(arms)
    for k in TARGETS:
        tally.compare(f"forward argument {k}", {a: args[a].get(k, MISSING) for a in names})
    for k in K_IN:
        tally.compare(k, by_arm(arms, k))
    for k in K_IN_OK:
        tally.judge(k, not_true(arms, k))
    dump_items(tally, arms)
    endpoint_items(tally, arms)
    for j in (0, 1):
        tally.compare(f"prefix segment {j} ({SEGS[j]})", segment(arms, j))
    flags = {a: {k: arms[a]["rec"].get(k, NR) for k in K_IN_OK} for a in names}
    return tally.result(**{"driver recorded": flags})


def check_g(job):
    """The layout the driver read from the tensors bound to the forward: recorded, no 'layout:' error line, equal
    across the arms and the design's numbers and ranges. A self-test dump has stand-in sizes: there a sequence, each
    kind read in order (where recorded) and equality across the arms are asked instead of the design's numbers."""
    arms, selftest = job["arms"], job["meta"].get("selftest") is True
    out, bad, lays, loose = {}, [], {}, []
    for a, arm in arms.items():
        rec = arm["rec"]
        lay = rec.get("layout") if isinstance(rec.get("layout"), dict) else None
        errs = rec.get("errors") if isinstance(rec.get("errors"), list) else []
        why = [str(e)[:110] for e in errs if str(e).startswith("layout:")]
        if lay is None:
            out[a] = NR
            why.append(f"layout {NR}")
        else:
            lays[a] = lay
            seq = lay.get("sequence") if isinstance(lay.get("sequence"), dict) else None
            order = lay.get("in order") if isinstance(lay.get("in order"), dict) else {}
            out[a] = {k: lay.get(k, NR) for k in (*WANT_ROWS, "target video rows", "sequence", "in order")}
            unordered = [f"{k} not read in order" for k, v in order.items() if v is not True]
            if seq is None:
                why.append(f"no sequence ({str(lay.get('why no sequence', NR))[:80]})")
            if selftest:
                why += unordered
            else:
                loose += [f"{a}: {u}" for u in unordered]
                why += [f"{k} {lay.get(k, NR)}, {v} wanted" for k, v in WANT_ROWS.items() if lay.get(k) != v]
                got = {k: (seq or {}).get(k, NR) for k in WANT_SEQ}
                why += [f"rows of {k} {str(got[k])[:60]}, {v} wanted" for k, v in WANT_SEQ.items() if got[k] != v]
        if why:
            bad.append(f"{a}: {'; '.join(why)}")
    first = next(iter(lays), None)
    differ = [a for a in lays if lays[a] != lays[first]]
    if differ:
        bad.append(f"layout: {', '.join(differ)} differ from {first}")
    said = ""
    if lays:
        pad = (lays[first].get("sequence") or {}).get("padding", NR)
        said = f"{len(out)} arms equal: logical_n {lays[first].get('logical_n')}, pad_to {lays[first].get('pad_to')}"
        said += f", padding {pad}; " + ("self-test dump: a sequence, in order" if selftest else "the design's numbers")
        said += f"; not read in order (reported): {', '.join(loose)}" if loose else ""
    return {
        "pass": bool(out) and not bad,
        "arms": out,
        "self-test dump (the design's numbers are not asked)": selftest,
        "design": {**WANT_ROWS, "sequence": WANT_SEQ},
        "in order, reported only in a real job": loose,
        "detail": "; ".join(bad) or said or f"arms: {NR}",
    }


def check_h(job, j1=None):
    """The voice projection is refreshed in every arm. a1: sham's projection equals D's bit for bit, R's and Z's
    differ from D's and from each other. a2: R0's and Z0's differ from each other; whether they equal R's and Z's of
    a1 is reported, not judged. In every arm the driver's flag that the source table's voice rows after the forward
    equal the projection read before it is True, and the dumped projection is the data of its recorded sha256. A
    self-test dump has no source table: the flag is not recorded there and is then not asked."""
    arms, selftest = job["arms"], job["meta"].get("selftest") is True
    first = job["tag"] == "a1"
    same = (("sham", "D"),) if first else ()
    differ = (("R", "D"), ("Z", "D"), ("R", "Z")) if first else (("R0", "Z0"),)
    proj = {a: arm["proj"] for a, arm in arms.items()}
    pairs, per, bad, held = {}, {}, [], []
    for want, group in ((True, same), (False, differ)):
        for a, b in group:
            gone = [n for n in (a, b) if proj.get(n) is None]
            got = f"voice projection of {', '.join(gone)}: {NR}" if gone else bool(same_bits(proj[a], proj[b]))
            pairs[f"{a}-{b}"] = {"bit-equal": got, "wanted": want}
            if gone:
                bad.append(got)
            elif proj[a].shape != proj[b].shape or proj[a].dtype != proj[b].dtype:
                bad.append(f"{a}'s voice projection has not the shape and dtype of {b}'s")
            elif got is not want:
                bad.append(f"{a}'s voice projection {'is bit-equal to' if got else 'differs from'} {b}'s")
            else:
                held.append(f"{a} {'==' if got else '!='} {b}")
    good = ["voice projection, bit for bit: " + ", ".join(held)] if held else []
    for a, arm in arms.items():
        flag, sha = arm["rec"].get(K_TABLE, NR), arm["rec"].get(K_PROJ_SHA)
        mine = NR if proj[a] is None or not isinstance(sha, str) else sha_of(proj[a]) == sha
        per[a] = {K_TABLE: flag, "the dumped projection is the data of the recorded sha256": mine}
        if flag is not True and not (selftest and flag == NR):
            bad.append(f"{a}: source table flag {str(flag)[:60]}")
        if mine is False:
            bad.append(f"{a}-voice-proj.npy is not the data of the recorded sha256")
    flags = [v[K_TABLE] for v in per.values()]
    if flags and all(v is True for v in flags):
        good.append(f"source table flag True in {len(flags)} arms")
    elif selftest:
        good.append(f"source table flag {NR} (self-test dump: not asked)")
    out = {"pass": bool(arms) and not bad, "pairs": pairs, "arms": per, "self-test dump": selftest}
    if j1 is not None:  # a2 beside a1: reported, not judged
        seen, said = {}, []
        for a, b in (("R0", "R"), ("Z0", "Z")):
            p, q = proj.get(a), j1["arms"][b]["proj"] if b in j1["arms"] else None
            same_ab = NR if p is None or q is None else bool(same_bits(p, q))
            seen[f"{a}'s voice projection bit-equal to a1's {b}'s"] = same_ab
            said.append(f"{a} == a1's {b}: {same_ab}")
        out["reported, not judged"] = seen
        good.append("reported, not judged: " + ", ".join(said))
    out["detail"] = "; ".join(bad or good)
    return out


def against_a1(j1, j2):
    """a2's unchanged inputs against a1's arm D: every forward argument, the host time levels, traced / pad_to, the
    text prefix segment, the target rows in (hashes and dumps), the layout and the request's rows and slot roles.
    By design and not a failure: a2's endpoint rows are zero, so their projection (the picture prefix segment) is
    compared with a1's by shape, dtype and first row only, and whether its values differ is reported."""
    ref = "a1's D"
    if "D" not in j1["arms"] or not j2["arms"]:
        tally = Tally(j2["arms"])
        if tally.names:
            tally.judge("a1's arm D", NR)
        return tally.result()
    arms = {ref: j1["arms"]["D"], **j2["arms"]}
    tally = Tally(arms)
    fixed_items(tally, arms, (), (0,))
    for k in K_IN:
        tally.compare(k, by_arm(arms, k))
    dump_items(tally, arms)
    tally.compare("layout", by_arm(arms, "layout"), plain=True)
    for k in ("video_rows_sha256", "audio_rows_sha256"):
        tally.compare(f"request {k}", {a: (j1 if a == ref else j2)["req"].get(k, MISSING) for a in arms})
    roles = {a: MISSING if arm["roles"] is None else arm["roles"] for a, arm in arms.items()}
    tally.compare("request slot roles", roles)
    design = {
        "endpoint rows": "zero in a2 by design: not compared with a1's",
        "picture prefix segment (the projection of the endpoint rows), values": (
            differing(tally.names, "by design", segment(arms, 1)) or f"equal to {ref}"
        ),
    }
    return tally.result(**{"by design, not judged": design})


def run_checks(job, letters, j1=None):
    arms = job["arms"]
    every = {
        "a": lambda: check_a(arms),
        "b": lambda: check_b(arms),
        "c": lambda: check_c(arms, job["roles"]),
        "d": lambda: check_d(arms),
        "e": lambda: check_e(job),
        "f": lambda: check_f(job),
        "g": lambda: check_g(job),
        "h": lambda: check_h(job, j1),
    }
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
        data = sha_of(x)
        out[stream] = {
            "file": f,
            "file sha256": fsha(job["dir"] / f),
            "data sha256": data,
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "finite": finite(x),
            "rms": rms(x),
            "driver recorded": {k: rec.get(k, NR) for k in ("sha256", "rms", "finite")},
            "data sha256 equals the driver's record": data == rec["sha256"] if "sha256" in rec else NR,
        }
    p = arm["proj"]
    if p is None or proj_d is None or p.shape != proj_d.shape:
        why = (
            "this arm's voice-proj file" if p is None else "D's voice-proj file" if proj_d is None else "shapes differ"
        )
        out["voice projection"] = {"cannot be given": why}
    else:
        out["voice projection"] = {K_PROJ: rel_rms(p, proj_d, rms(proj_d)), "rms": rms(p), "shape": list(p.shape)}
    if arm["gone"]:
        out["files missing or unreadable"] = arm["gone"]
    return out


def pair_row(x, a, b, ref, stream):
    """One pair of a stream over the fixed denominator max(ref, 1e-12), ref = rms(x_D) of a1: the relative RMS, the
    reference RMS, the absolute RMS and largest absolute value of the difference (float64), the finite counts of
    both arms and whether they are bit-equal. 'cannot be given' names what is missing."""
    row = {"pair": f"{a}-{b}", "label": None}
    gone = list(dict.fromkeys(n for n in (a, b) if x.get(n) is None))
    if gone or ref is None:
        row["cannot be given"] = (
            f"no {stream} velocity of {', '.join(gone)}" if gone else f"no {stream} velocity of D (the denominator)"
        )
    elif x[a].shape != x[b].shape or not x[a].size:
        row["cannot be given"] = f"shapes differ or no values: {list(x[a].shape)} / {list(x[b].shape)}"
    else:
        with np.errstate(all="ignore"):  # a non-finite value gives a non-finite row ('invalid'), not a crash
            diff = x[a].astype(np.float64) - x[b].astype(np.float64)
            den = max(ref, DEN_MIN) if np.isfinite(ref) else ref
            row["abs_rms"] = rms(diff)
            row["rel_rms"] = float(np.float64(row["abs_rms"]) / np.float64(den))
            row["max_abs"] = float(np.max(np.abs(diff)))
        row["reference rms"] = ref
        row["finite counts"] = {n: f"{int(np.isfinite(x[n]).sum())} / {x[n].size}" for n in (a, b)}
        row["bit-equal"] = bool(same_bits(x[a], x[b]))
        row["finite"] = bool(finite(x[a]) and finite(x[b]) and np.isfinite(row["rel_rms"]))
        if ref < DEN_MIN:
            row["number"] = f"the reference RMS is below {DEN_MIN:g}: the absolute RMS is the row's number"
    return row


def stream_rows(j1, stream, failed):
    x = {a: j1["arms"][a][stream] if a in j1["arms"] else None for a in ARMS1}
    ref = rms(x["D"]) if x["D"] is not None and x["D"].size else None
    rows = {f"{a}-{b}": pair_row(x, a, b, ref, stream) for a, b in PAIRS}
    sham = rows["D-sham"]
    floor = max(FLOOR_X * sham["rel_rms"], FLOOR_MIN) if sham.get("finite") else None
    sham["'invalid replay'"] = SHAM_LINE.split(": ", 1)[1]
    for key, row in rows.items():
        if "cannot be given" in row:
            continue
        if failed:
            row["label"] = "check failed" if row["finite"] else "check failed, invalid"
        elif not row["finite"]:
            row["label"] = "invalid"
        elif key == "D-sham":
            row["label"] = "reported, 'invalid replay' not judged"
        elif floor is None:
            row["cannot be given"] = "no floor: the D-sham row is missing or invalid"
        else:
            row["label"] = "detected" if row["rel_rms"] > floor else "not detected"
    den = max(ref, DEN_MIN) if ref is not None and np.isfinite(ref) else ref
    return {"denominator rms(x_D)": ref, f"denominator max(rms(x_D), {DEN_MIN:g})": den, "floor": floor, "rows": rows}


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


def identities(meta):
    """What the job's process loaded, as the driver recorded it, compact; 'not recorded' for what is absent."""
    ids = meta.get("identities")
    if not isinstance(ids, dict):
        return NR
    flash = ids.get("flash weights") if isinstance(ids.get("flash weights"), dict) else {}
    sums = flash.get("sums file") if isinstance(flash.get("sums file"), dict) else {}
    configs = ids.get("model configs sha256")
    out = {
        "interpreter": ids.get("interpreter", NR),
        "python": ids.get("python", NR),
        "versions": ids.get("versions", NR),
        "tree COMMIT file": ids.get("tree COMMIT file", NR),
        "module files": ids.get("modules", NR),
        "flash weights sums file sha256": sums.get("sha256", NR),
        "model config hashes": len(configs) if isinstance(configs, dict) else NR,
    }
    if "error" in ids:
        out["driver error"] = ids["error"]
    return out


def identity_line(tag, ids):
    if not isinstance(ids, dict):
        return f"identities {tag}: {NR}"
    ver, mods = ids["versions"], ids["module files"]
    ver = ", ".join(f"{k} {v}" for k, v in ver.items()) if isinstance(ver, dict) else ver
    ttnn = f"module files {mods}"
    if isinstance(mods, dict):
        ttnn = f"ttnn {mods.get('ttnn', NR)} ({len(mods)} module files)"
    return (
        f"identities {tag}: python {ids['python']} {ids['interpreter']} | {ver} | tree COMMIT {ids['tree COMMIT file']}"
        f" | {ttnn} | weights sums sha256 {str(ids['flash weights sums file sha256'])[:16]}"
        f" | model config hashes: {ids['model config hashes']}"
    )


def scheduler_record(rec):
    """The driver's count of scheduler step calls in an arm; 'not counted' when absent or nothing could be wrapped."""
    s = rec.get(K_SCHED) if isinstance(rec.get(K_SCHED), dict) else {}
    on = s.get("counted") if isinstance(s.get("counted"), list) else []
    counted = bool(on) and all(type(s.get(k)) is int for k in ("before the forward", "after the forward"))
    return {
        "step calls after the forward (0 wanted)": s["after the forward"] if counted else NC,
        "step calls before the forward": s["before the forward"] if counted else NC,
        "counted on": on or NC,
        K_NOWRITE: rec.get(K_NOWRITE, NR),
        K_IN_OK[3]: rec.get(K_IN_OK[3], NR),
    }


def lengths_record(rec):
    lay = rec.get("layout") if isinstance(rec.get("layout"), dict) else {}
    seq = lay.get("sequence") if isinstance(lay.get("sequence"), dict) else {}
    return {"logical_n": lay.get("logical_n", NR), "pad_to": lay.get("pad_to", NR), "padding": seq.get("padding", NR)}


def per_arm(values):
    """'all x' when every arm has the same value, else each arm's."""
    seen = list(values.values())
    if seen and all(v == seen[0] for v in seen):
        return f"all {seen[0]}"
    return ", ".join(f"{a} {v}" for a, v in values.items())


def scheduler_line(tag, arms):
    after = ", ".join(f"{a} {v['step calls after the forward (0 wanted)']}" for a, v in arms.items())
    return (
        f"not tested, {tag}: no scheduler step runs; step calls after the forward (0 wanted): {after or NR}"
        f" | {K_NOWRITE}: {per_arm({a: v[K_NOWRITE] for a, v in arms.items()}) or NR}"
        f" | {K_IN_OK[3]}: {per_arm({a: v[K_IN_OK[3]] for a, v in arms.items()}) or NR}"
    )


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
    return {
        "dir": str(job["dir"]),
        "job": meta.get("job", NR),
        "self-test dump": meta.get("selftest", NR),
        "arms asked": meta.get("arms_asked", NR),
        "arms with a record": list(job["arms"]),
        "arms without a record": gone,
        "complete": meta.get("complete", NR),
        "forwards in the ledger": meta.get("forwards_in_ledger", NR),
        "cap": meta.get("cap", NR),
        "driver notes": meta.get("notes", NR),
    }


def head_lines(tag, job, h):
    selftest = " | SELF-TEST dump (stand-ins, no device)" if job["meta"].get("selftest") is True else ""
    lines = [
        f"{tag} {job['dir']}: arms {' '.join(job['arms']) or '-'}, complete {h['complete']},"
        f" ledger {h['forwards in the ledger']}/{h['cap']}{selftest}"
    ]
    gone = h["arms without a record"]
    if gone:
        lines.append(f"{tag} arms without a record: {' '.join(gone)} (their rows cannot be given)")
    return lines


def check_lines(tag, checks):
    """One line per check: pass or FAIL and the first reason."""
    return [
        f"{f'{tag} ({k})' if len(k) == 1 else k} {'pass' if c['pass'] else 'FAIL'}: {c['detail'][:170]}"
        for k, c in checks.items()
    ]


def row_tail(row):
    counts = ", ".join(f"{n} {c}" for n, c in row["finite counts"].items())
    tail = (
        f" | ref rms {g(row['reference rms'])} | abs rms {g(row['abs_rms'])} | max abs {g(row['max_abs'])}"
        f" | finite {counts} | {'bit-equal' if row['bit-equal'] else 'not bit-equal'}"
    )
    return tail + (f" | {row['number']}" if "number" in row else "")


def row_line(stream, row, floor):
    if "rel_rms" not in row:
        return f"{stream} {row['pair']}: cannot be given: {row['cannot be given']}"
    label = row["label"] if row["label"] else "cannot be given: " + row["cannot be given"]
    return f"{stream} {row['pair']}: rel {g(row['rel_rms'])} against floor {g(floor)}: {label}" + row_tail(row)


def response_line(stream, row):
    if "rel_rms" not in row:
        return f"{stream} R0-Z0: cannot be given: {row['cannot be given']}"
    label = row["label"] if row["label"] else "cannot be given: " + row["cannot be given"]
    return (
        f"{stream} R0-Z0: voice-response norm {g(row['rel_rms'])} | original R-Z {g(row['original R-Z norm'])}"
        f" | floor {g(row['floor'])} | {label}" + row_tail(row)
    )


def trigger_line(row, floor):
    """The conditional job by the RULE: called for only when R-Z is 'not detected' in the audio velocity."""
    label = row["label"] or f"cannot be given ({row.get('cannot be given')})"
    called = "is" if label == "not detected" else "is not"
    only = "" if label in ("detected", "not detected") else " (only 'not detected' calls for it)"
    return (
        f"R-Z in the audio velocity: {label} (relative RMS {g(row.get('rel_rms'))} against floor {g(floor)}):"
        f" job a2 (R0, Z0) {called} called for by the RULE{only}"
    )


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


def failed_line(tag, failed):
    return f"{tag}: failed: {', '.join(failed)}: {NOT_A_RESULT}"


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
    rule = {
        "relative RMS": f"rms(x_A - x_B) / max(rms(x_D), {DEN_MIN:g}), x_D of the a1 dump, float64",
        "floor": f"max({FLOOR_X:g} x relative RMS of (D, sham), {FLOOR_MIN:g}); never raised or changed here",
        "flag": f"voice-response norm > {FLAG_X:g} x the R-Z norm of a1 and above the floor",
        "D-sham": SHAM_LINE,
    }
    res = {"what": "t1896 rows by the RULE from drive1896.py dumps; labels only, no verdict", "rule": rule}
    res["identities"] = {"a1": identities(j1["meta"])}
    sched = {"a1": {a: scheduler_record(arm["rec"]) for a, arm in j1["arms"].items()}}
    pads = {"a1": {a: lengths_record(arm["rec"]) for a, arm in j1["arms"].items()}}
    lines, extra, tail = [], [], [identity_line("a1", res["identities"]["a1"])]

    # a1: checks, rows, the conditional pair's trigger
    c1 = run_checks(j1, "abcdefgh")
    bad1 = [f"a1 ({k})" for k, c in c1.items() if not c["pass"]]
    streams = {stream: stream_rows(j1, stream, bool(bad1)) for stream, _ in STREAMS}
    rz = {stream: streams[stream]["rows"]["R-Z"] for stream in streams}
    said = {stream: rz[stream]["label"] or f"cannot be given ({rz[stream].get('cannot be given')})" for stream in rz}
    cond = "run" if rz["audio"]["label"] == "not detected" else "not run"
    trigger = trigger_line(rz["audio"], streams["audio"]["floor"])
    proj_d = j1["arms"]["D"]["proj"] if "D" in j1["arms"] else None
    reps1 = {a: arm_report(j1, a, proj_d) for a in j1["arms"]}
    res["a1"] = {
        **job_head(j1),
        "checks": c1,
        "any check failed": bool(bad1),
        "failed checks": bad1,
        "streams": streams,
        "conditional pair": cond,
        "conditional pair from": {"R-Z audio": said["audio"], "R-Z video": said["video"]},
        "conditional pair line": trigger,
        "arms": reps1,
    }
    if bad1:
        res["a1"]["rows"] = NOT_A_RESULT
    lines += head_lines("a1", j1, res["a1"]) + check_lines("a1", c1) + ([failed_line("a1", bad1)] if bad1 else [])
    for stream, s in streams.items():
        lines += [row_line(stream, row, s["floor"]) for row in s["rows"].values()]
    lines += [f"D-sham: {SHAM_LINE}", trigger]
    extra += [arm_line(a, r) for a, r in reps1.items()]
    tail.append(scheduler_line("a1", sched["a1"]))
    counts = [f"a1 {len(c1) - len(bad1)} of {len(c1)} pass"]

    # a2: the conditional pair
    if len(folders) == 2:
        j2, why = read_job(folders[1], "a2", ARMS2)
        if j2 is None:
            res["a2"] = {"dir": str(folders[1]), "cannot be given": f"every a2 row: {why}"}
            lines.append(f"a2 rows cannot be given: {why}")
        else:
            c2 = {**run_checks(j2, "abcefgh", j1), "a2 against a1": against_a1(j1, j2)}
            bad2 = bad1 + [f"a2 ({k})" if len(k) == 1 else k for k, c in c2.items() if not c["pass"]]
            rows2 = {stream: response_row(j1, j2, stream, streams[stream], bool(bad2)) for stream, _ in STREAMS}
            reps2 = {a: arm_report(j2, a, proj_d) for a in j2["arms"]}
            ends, cast = {}, {}
            for a, arm in j2["arms"].items():
                held = [arm["rec"][k] for k in ENDS if isinstance(arm["rec"].get(k), dict)]
                ends[a] = held[0].get("max abs", NR) if held else NR
                cast[a] = held[0].get(K_ENDS, NR) if held else NR
            res["identities"]["a2"] = identities(j2["meta"])
            ids = [j["meta"].get("identities") for j in (j1, j2)]
            ids = [i if isinstance(i, dict) else {} for i in ids]
            off = [k for k in dict.fromkeys([*ids[0], *ids[1]]) if ids[0].get(k, MISSING) != ids[1].get(k, MISSING)]
            res["identities"]["a2's record against a1's, keys that differ (reported)"] = off if all(ids) else NR
            sched["a2"] = {a: scheduler_record(arm["rec"]) for a, arm in j2["arms"].items()}
            pads["a2"] = {a: lengths_record(arm["rec"]) for a, arm in j2["arms"].items()}
            res["a2"] = {
                **job_head(j2),
                "checks": c2,
                "any check failed (a1 or a2)": bool(bad2),
                "failed checks (a1 or a2)": bad2,
                "streams": rows2,
                "endpoint rows": {
                    "by design": "zeroed in R0 and Z0 (not a failed check)",
                    "read back max abs": ends,
                    "read back equal the cast of the fed rows (driver recorded)": cast,
                },
                "arms": reps2,
            }
            if bad2:
                res["a2"]["rows"] = NOT_A_RESULT
            zero = ", ".join(f"{a} {g(v)}" for a, v in ends.items())
            lines += head_lines("a2", j2, res["a2"])
            lines.append(f"a2 endpoint rows zeroed by design (read back max abs: {zero or NR}); not a failed check")
            lines += check_lines("a2", c2) + ([failed_line("a2", bad2)] if bad2 else [])
            lines += [response_line(stream, row) for stream, row in rows2.items()]
            extra += [arm_line(a, r) for a, r in reps2.items()]
            same = f"differs from a1's record in: {', '.join(off)}" if off else "equal to a1's record"
            tail.append(identity_line("a2", res["identities"]["a2"]) + (f" | {same}" if all(ids) else ""))
            tail.append(scheduler_line("a2", sched["a2"]))
            counts.append(f"a2 {sum(1 for c in c2.values() if c['pass'])} of {len(c2)} pass")

    res["not tested"] = {
        "scheduler step": {"said": SCHED_LINE, **sched},
        "padded keys": {"said": PAD_LINE, "lengths and padding range as recorded": pads},
    }
    out = folders[-1] / "rows.json"
    tmp = out.with_name("rows.json.tmp")
    tmp.write_text(json.dumps(clean(res), indent=1, allow_nan=False) + "\n")
    tmp.replace(out)
    tail += [f"not tested: {PAD_LINE}", f"checks: {'; '.join(counts)}", f"wrote {out}"]
    room = MAX_LINES - len(lines) - len(tail)
    if len(extra) > room:  # the per-arm lines go first: they are in rows.json
        extra = extra[: max(room - 1, 0)] + [f"({len(extra) - max(room - 1, 0)} more per-arm lines: see rows.json)"]
    print("\n".join(lines + extra + tail))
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
