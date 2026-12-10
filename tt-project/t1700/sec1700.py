"""t1700: the seconds tables of the lane driver's records (drive_flash1700.py), arms beside the base, and the hash
rows. From task 1686's sec1686.py; new here: each forward's own seconds (the records' `forward_start_t`), the kind of
each forward (dense, LoFi, low-res), and the tables of a blocks run (one process, the keys switched per block).
Usage: python3 -I sec1700.py <root>/out <ARM>=<label>[/<clip prefix>] ... [--ab <file.jsonl>]
  clip stage: sec1700.py /home/smarton/fasth3/data/t1700/out B=fl1700a-stock LOFI56=fl1700a-lofi-56 --ab /tmp/a.jsonl
  blocks run: sec1700.py <root>/out A=fl1700s-blocks/fl1700s-blocks-a C=fl1700s-blocks/fl1700s-blocks-c E=... F=...
  (block letters A to F; E and F are task 1700's LoFi lists 4,5,6 and 3,4,5,6, so their dense forwards are 1-3 and 1-2)
The first arm named is the base. A clip is its arm's when its name is `<prefix>[<block ordinal>]-[w]<clip token>`.
Which clips count (the steady clips); every clip left out is listed with its reason:
  clip stage: not a warm-up clip, and its job is not in <label>/ROWS-FAILED (job1700.sh: wrong keys, or a forward
    that did not run as its arm names);
  blocks run: also not the process's first clip, not the first clip of a block (the keys changed before it: it
    builds the block's programs), and only a clip whose record says its forwards ran as its block asks
    (`sdpa_arm_ok`) under the block's keys.
A clip's call is split as text + picture encode + set-up + forwards + after the last step + audio decode + video
decode + rest. A forward's seconds are its step's end minus the time its `_before_step` ran; forwards is their sum,
set-up is everything else between the denoise section's start and the last step's end (the work before the first
forward, the upscale after a low-res forward, a forward that sent no step event). A record without usable start
times is split as task 1686 did: set-up is the first step's end minus one steady forward (the median of the later
ones). rest is the residue: the call's seconds that no section mark covers. The video decode's device and joining
parts come from the decoder's own profile; they are read only from clips past the first two decodes of their process
(`dec` column: y). --ab writes the records in fasth3_ab.py's format for its table and --reconcile.
"""
import json
import re
import statistics
import sys
from pathlib import Path

PARTS = ["text", "picture", "set-up", "forwards", "after", "audio", "decode", "rest"]
DENSE_MS = 10.0  # a block or arm whose dense forwards differ from the base's by more than this is flagged
MARK = {"dense": "d", "lofi": "L", "lowres": "r"}
# block letter: (MINIMAX_H3_SDPA_LOFI_FORWARDS, MINIMAX_H3_LOWRES_STEPS, MINIMAX_H3_LOWRES_SCALE, forced by the hook);
# `*` is the run's T1700_BLOCK_LOFI (drive_flash1700.py: block_keys)
BLOCK_KEYS = {
    "A": (None, "0", None, None),
    "B": (None, "1", "2/3", None),
    "C": ("*", "0", None, None),
    "D": (None, "1", "2/3", "*"),
    "E": ("4,5,6", "0", None, None),
    "F": ("3,4,5,6", "0", None, None),
}


def forward_times(r):
    """([(seconds or None, kind)] per forward in the order run, how). kind: `lowres` (its stage has no canvas), `lofi`
    (the forward ran with a fidelity set) or `dense`. how: `starts` (step end minus `_before_step` time) or `ends`
    (no usable start times: differences of the steps' ends, the first forward not timed)."""
    st = r.get("step_t") or []
    fs = r.get("forward_start_t") or []
    steps, stages = r.get("sdpa_steps") or [], r.get("sdpa_stages") or []

    def kind(k):
        if k < len(stages) and stages[k][3] is not None and stages[k][2] is None:
            return "lowres"
        if k < len(steps) and steps[k][1] is not None:
            return "lofi"
        return "dense"

    off = len(fs) - len(st)  # 1: the first forward (a low-res stage) sent no step event
    if fs and st and 0 <= off <= 1:
        out = [(None, kind(k)) for k in range(off)] + [(st[k - off] - fs[k], kind(k)) for k in range(off, len(fs))]
        if all(s is None or 0.0 < s < 300.0 for s, _ in out):
            return out, "starts"
    o = max(len(steps) - len(st), 0)
    out = [(None, kind(k)) for k in range(o + 1)]
    return out + [(b - a, kind(o + 1 + i)) for i, (a, b) in enumerate(zip(st, st[1:]))], "ends"


def clip_split(r):
    m, st = r["marks"], r["step_t"]
    d = lambda k: m.get(k + ":end", 0.0) - m.get(k + ":start", 0.0)
    fts, how = forward_times(r)
    if how == "starts":
        forwards = sum(s for s, _ in fts if s is not None)
    else:
        later = [b - a for a, b in zip(st, st[1:])]
        forwards = st[-1] - st[0] + (statistics.median(later) if later else 0.0)
    p = {
        "text": d("encoder"),
        "picture": d("vae_encode"),
        "set-up": st[-1] - m["denoising:start"] - forwards,
        "forwards": forwards,
        "after": m["denoising:end"] - st[-1],
        "audio": d("audio"),
        "decode": d("vae"),
    }
    p["rest"] = r["call_s"] - sum(p.values())
    return p, fts, how


def keys_ok(r):
    """A blocks run's clip: are the keys in its record its block's? None for a clip of no block."""
    if r.get("block") not in BLOCK_KEYS:
        return None
    bl = r.get("block_lofi_env")
    lofi, steps, scale, force = (bl if v == "*" else v for v in BLOCK_KEYS[r["block"]])
    low = r.get("lowres_env") or {}
    return (
        r.get("sdpa_lofi_forwards_env") == lofi
        and low.get("MINIMAX_H3_LOWRES_STEPS") == steps
        and low.get("MINIMAX_H3_LOWRES_SCALE") == scale
        and low.get("MINIMAX_H3_LOWRES_UPSCALE") is None
        and list(r.get("force_lofi") or []) == ([int(x) for x in force.split(",")] if force else [])
    )


def stage_steps(r):
    """The stages' step counts for fasth3_ab.py's split, when the step events match them; else None."""
    per = [x[3] for x in r.get("sdpa_stages") or []]
    out, k = [], 0
    while k < len(per) and per[k]:
        out.append(per[k])
        k += per[k]
    n = len(r["step_t"])
    if out and k == len(per) and sum(out) == n:
        return out
    if out[:1] == [1] and sum(out) - 1 == n:  # the low-res forward sent no step event
        return out[1:]
    return None


def why_out(r, blocks):
    w = []
    if r["warm"]:
        w.append("warm-up clip")
    if r["failed"]:
        w.append("its job is in ROWS-FAILED")
    if blocks:
        if r["first"] and not r["warm"]:
            w.append("first clip of the process")
        if r["fresh"]:
            w.append("first clip of its block")
        if r["armok"] is not True:
            w.append(f"its forwards are not confirmed as the block's (sdpa_arm_ok={r['armok']})")
        if r["keysok"] is False:
            w.append("the keys in its record are not the block's")
    return w


def fmeans(rs):
    """Per forward over the rows: (mean seconds or None, kind or `mixed`)."""
    out = []
    for k in range(max((len(r["fts"]) for r in rs), default=0)):
        xs = [r["fts"][k] for r in rs if k < len(r["fts"])]
        secs = [s for s, _ in xs if s is not None]
        kinds = {kd for _, kd in xs}
        out.append((statistics.mean(secs) if secs else None, kinds.pop() if len(kinds) == 1 else "mixed"))
    return out


def fline(fm):
    return " ".join(f"{'   -   ' if s is None else format(s, '7.4f')} {MARK.get(kd, '?')}" for s, kd in fm)


def dense_line(fm, bm, bname):
    """The group's dense forwards against the base's same forwards: text, and whether it is over DENSE_MS."""
    idx = [
        k
        for k, (s, kd) in enumerate(fm)
        if kd == "dense" and s is not None and k < len(bm) and bm[k][1] == "dense" and bm[k][0] is not None
    ]
    if not idx:
        return f"no dense forward timed in both this and {bname}", False
    g, b = statistics.mean(fm[k][0] for k in idx), statistics.mean(bm[k][0] for k in idx)
    worst = max(idx, key=lambda k: abs(fm[k][0] - bm[k][0]))
    dw = (fm[worst][0] - bm[worst][0]) * 1000
    dm = (g - b) * 1000
    flag = "   OVER 10 ms" if abs(dm) > DENSE_MS else ("   (one forward over 10 ms)" if abs(dw) > DENSE_MS else "")
    return (
        f"dense {','.join('f' + str(k + 1) for k in idx)}: {g:.4f} against {bname}'s {b:.4f}: {dm:+.1f} ms"
        f" (largest: f{worst + 1} {dw:+.1f} ms){flag}",
        abs(dm) > DENSE_MS,
    )


def main(argv):
    ab = None
    if "--ab" in argv:
        i = argv.index("--ab")
        ab, argv = argv[i + 1], argv[:i] + argv[i + 2 :]
    root, arms = Path(argv[0]), []
    for a in argv[1:]:
        name, lp = a.split("=")
        label, _, prefix = lp.partition("/")
        arms.append((name, label, re.compile("^" + re.escape(prefix or label) + r"(\d+)?-w?(ex4s|mos|sc1s)-")))
    base = arms[0][0]
    rows, notes = [], []
    for label in dict.fromkeys(l for _, l, _ in arms):
        seen = {}
        ff = root / label / "ROWS-FAILED"
        failed = {x.split()[0]: x.strip() for x in open(ff) if x.strip()} if ff.exists() else {}
        for line in open(root / label / "results.jsonl"):
            r = json.loads(line)
            if "call_s" not in r or "marks" not in r:
                continue
            seen[r.get("job")] = seen.get(r.get("job"), 0) + 1
            arm = next((n for n, l, p in arms if l == label and p.match(r["clip"])), None)
            if arm is None:
                continue
            if not r.get("step_t") or "denoising:start" not in r["marks"] or "denoising:end" not in r["marks"]:
                notes.append(f"{r['clip']}: no step times or no denoise marks in its record, not read")
                continue
            p, fts, how = clip_split(r)
            dp = r.get("decode_profile") or {}
            by = lambda kd: [s for s, k in fts if k == kd and s is not None]
            inblock = r.get("block") is not None
            job = r.get("job")
            row = dict(
                arm=arm,
                label=label,
                clip=r["clip"],
                seed=r["seed"],
                warm=bool(r.get("warm_up_clip")),
                first=bool(r.get("first_clip_of_process")),
                fresh=bool(r.get("first_after_key_change")),
                block=r.get("block"),
                ordinal=r.get("block_ordinal"),
                job=job,
                nth=seen[job],
                call=r["call_s"],
                **p,
                fts=fts,
                how=how,
                dense=statistics.median(by("dense")) if by("dense") else None,
                lofi_s=statistics.mean(by("lofi")) if by("lofi") else None,
                lowres_s=statistics.mean(by("lowres")) if by("lowres") else None,
                dev=dp.get("device"),
                join=dp.get("blend"),
                rbj=dp.get("readback_join"),
                dtotal=dp.get("total"),
                overlap=r.get("decode_tile_overlap"),
                load=r["host"]["load1"],
                mem=r["host"].get("mem_available_mb"),
                noise=json.dumps(r.get("noise_sha256"), sort_keys=True),
                latent=r.get("latent_sha256"),
                frames=(r.get("frames_sha256") or "")[:16],
                audio_sha=(r.get("audio_sha256") or "")[:16],
                rarm=r.get("arm"),
                lofi=r.get("sdpa_lofi_forwards_env"),
                low=r.get("lowres_env") or {},
                force=r.get("force_lofi"),
                armok=r.get("sdpa_arm_ok"),
                keysok=keys_ok(r),
                build=r.get("build"),
                ovc=(r.get("overlay_commit") or r.get("tree") or "")[:12],
                # a blocks run's clips are judged one by one, but for a job whose keys at load were wrong
                failed=job in failed and (not inblock or "keys are not" in failed[job]),
                failnote=failed.get(job),
                sections={
                    k: r["marks"].get(k + ":end", 0.0) - r["marks"].get(k + ":start", 0.0)
                    for k in ("encoder", "vae_encode", "denoising", "audio", "vae")
                },
                step_end=[t - r["marks"]["denoising:start"] for t in r["step_t"]],
                stage_steps=stage_steps(r),
            )
            rows.append(row)
    blocks = any(r["block"] for r in rows)
    for r in rows:
        r["why"] = why_out(r, blocks)
        r["tag"] = f"{r['block']}{r['ordinal']}" if r["block"] else ""
    if ab:
        with open(ab, "w") as f:
            for r in rows:
                rec = {
                    "arm": r["arm"],
                    "seed": r["seed"],
                    "kind": "warm" if r["why"] else "timed",
                    "job": r["job"],
                    "pid": r["label"],
                    "wall_s": r["call"],
                    "sections_s": r["sections"],
                    "step_end_s": r["step_end"],
                    "log": [f"device (dispatch) {r['dev'] or 0.0} s (", f"blend {r['join'] or 0.0} s ("],
                    "load1": r["load"],
                    "mem_avail_gb": round((r["mem"] or 0) / 1024, 1),
                }
                if r["stage_steps"]:
                    rec["stage_steps"] = r["stage_steps"]
                f.write(json.dumps(rec) + "\n")
    f2 = lambda v: "   -  " if v is None else f"{v:6.3f}"
    f4 = lambda v: "   -   " if v is None else f"{v:7.4f}"
    print(
        "clip rows (seconds). flg: w warm-up, p first clip of the process, k first clip of its block, x forwards not"
        " confirmed as the arm's. dense = median of the clip's dense full-size forwards, LoFi = mean of its LoFi"
        " forwards, low-res = its low-res forward; dec y = past the first two decodes of its process"
    )
    print(
        f"{'arm':10} {'blk':3} {'seed':4} {'flg':4} {'call':>7} "
        + " ".join(f"{k:>8}" for k in PARTS)
        + "    dense    LoFi low-res  dec  dev   join   rb-join  ovl  load  job"
    )
    for r in rows:
        flg = (
            ("w" if r["warm"] else "")
            + ("p" if r["first"] else "")
            + ("k" if r["fresh"] else "")
            + ("x" if r["armok"] is not True or r["keysok"] is False else "")
        )
        print(
            f"{r['arm']:10} {r['tag']:3} {r['seed']:4} {flg:4} {r['call']:7.3f} "
            + " ".join(f"{r[k]:8.3f}" for k in PARTS)
            + f"  {f4(r['dense'])} {f4(r['lofi_s'])} {f4(r['lowres_s'])}  {'y' if r['nth'] > 2 else 'n':3} {f2(r['dev'])} {f2(r['join'])} {f2(r['rbj'])}  {str(r['overlap']):4} {r['load']:5.1f}  {r['job']}"
            + ("  split from the steps' ends (no start times)" if r["how"] == "ends" else "")
            + ("  ROWS-FAILED: not compared" if r["failed"] else "")
        )
    out = [r for r in rows if r["why"]]
    print(f"\nclips left out of the means ({len(out)} of {len(rows)}):" + ("" if out or notes else " none"))
    for r in out:
        print(f"  {r['clip']}: {'; '.join(r['why'])}")
    for n in notes:
        print(f"  {n}")
    for note in dict.fromkeys(r["failnote"] for r in rows if r["failnote"]):
        print(f"  ROWS-FAILED says: {note[:300]}")
    last = {}
    for r in rows:
        if not r["why"]:
            last[(r["arm"], r["seed"], r["clip"])] = r
    timed = list(last.values())

    def stem(r):  # the box tag is <job>-<arm>, and an arm's name has dashes of its own
        job, arm = str(r["job"]), str(r["rarm"] or "")
        return job[: -len(arm) - 1] if arm and job.endswith("-" + arm) else job.rsplit("-", 1)[0]

    jobs = sorted({stem(r) for r in timed})
    print(
        f"\njobs of the steady clips: {', '.join(jobs) or 'none'}: "
        + (
            "one job"
            if len(jobs) == 1
            else "MIXED: the arms did not all run in one job, the deltas are not a clean comparison"
        )
    )
    seeds = list(dict.fromkeys(r["seed"] for r in timed))
    per = {s: sorted({stem(r) for r in timed if r["seed"] == s}) for s in seeds}
    print(
        "per seed, the arms' jobs: "
        + "; ".join(f"s{s} {'one job' if len(j) == 1 else 'MIXED ' + ','.join(j)}" for s, j in per.items())
    )
    print(
        "\nmeans over the steady clips (decode device, joining and readback-join over `dec y` clips only); rest is the"
        " residue: the call's seconds no section mark covers"
    )
    mean, of = {}, {}
    for arm in dict.fromkeys(n for n, _, _ in arms):
        rs = [r for r in timed if r["arm"] == arm]
        if not rs:
            print(f"{arm:10} no steady clip")
            continue
        of[arm] = rs
        dec = [r for r in rs if r["nth"] > 2 and r["dev"] is not None]
        mm = {k: statistics.mean(r[k] for r in rs) for k in ["call"] + PARTS}
        for k in ("dense", "lofi_s", "lowres_s"):
            xs = [r[k] for r in rs if r[k] is not None]
            mm[k] = statistics.mean(xs) if xs else None
        for k in ("dev", "join", "rbj", "dtotal"):
            mm[k] = statistics.mean(r[k] for r in dec) if dec else None
        mm["decode_y"] = statistics.mean(r["decode"] for r in dec) if dec else None
        mm["n"], mm["ndec"], mm["load"] = len(rs), len(dec), statistics.mean(r["load"] for r in rs)
        mm["call_spread"] = max(r["call"] for r in rs) - min(r["call"] for r in rs)
        mean[arm] = mm
        print(
            f"{arm:10} n={mm['n']} call {mm['call']:.3f} (spread {mm['call_spread']:.3f}) "
            + " ".join(f"{k} {mm[k]:.3f}" for k in PARTS)
            + f" | forward: dense {f4(mm['dense']).strip()} LoFi {f4(mm['lofi_s']).strip()} low-res {f4(mm['lowres_s']).strip()}"
            + f" | decode(dec y, n={mm['ndec']}) {f2(mm['decode_y'])} device {f2(mm['dev'])} joining {f2(mm['join'])} readback-join {f2(mm['rbj'])} | load {mm['load']:.1f}"
        )
    others = [a for a in mean if a != base and base in mean]
    for arm in others:
        mm, b = mean[arm], mean[base]
        dl = lambda k: "  -  " if mm.get(k) is None or b.get(k) is None else f"{mm[k] - b[k]:+.3f}"
        print(
            f"DELTA {arm} - {base}: call {dl('call')} "
            + " ".join(f"{k} {dl(k)}" for k in PARTS)
            + f" | forward: dense {dl('dense')} | decode(dec y) {dl('decode_y')} device {dl('dev')} joining {dl('join')} readback-join {dl('rbj')}"
        )
    common = [s for s in seeds if all(any(r["seed"] == s for r in of[a]) for a in of)]
    print(
        f"\nsaving against {base} (mean call of the steady clips; second figure: over the seeds every arm has, {common or 'none'})"
    )
    for arm in others:
        mm, b = mean[arm], mean[base]
        line = (
            f"  {arm:10} {mm['call']:.3f} against {b['call']:.3f}: saves {b['call'] - mm['call']:+.3f} s"
            f" ({(b['call'] - mm['call']) / b['call'] * 100:+.1f} %), n={mm['n']} against n={b['n']}"
        )
        if common:
            g = lambda a: statistics.mean(r["call"] for r in of[a] if r["seed"] in common)
            line += f"; same seeds: {g(arm):.3f} against {g(base):.3f}: saves {g(base) - g(arm):+.3f} s"
        print(line)
    print("\nper seed (arm - base, call and decode; base = mean of its clips of that seed)")
    for arm in others:
        for seed in seeds:
            a = [r for r in of[arm] if r["seed"] == seed]
            b = [r for r in of[base] if r["seed"] == seed]
            if a and b:
                g = lambda rs, k: statistics.mean(r[k] for r in rs)
                print(
                    f"  {arm} s{seed}: call {g(a, 'call'):.3f} vs {g(b, 'call'):.3f} ({g(a, 'call') - g(b, 'call'):+.3f}); "
                    f"decode {g(a, 'decode'):.3f} vs {g(b, 'decode'):.3f} ({g(a, 'decode') - g(b, 'decode'):+.3f}); "
                    f"forwards {g(a, 'forwards'):.3f} vs {g(b, 'forwards'):.3f}; load {g(a, 'load'):.0f} / {g(b, 'load'):.0f}"
                )
    print(
        "\nforwards per arm (mean seconds over the steady clips, forward 1 first; d dense full size, L LoFi full size,"
        " r low-res, - not timed), and the arm's dense forwards against the base's same forwards"
    )
    bm = fmeans(of[base]) if base in of else []
    over = []
    for arm, rs in of.items():
        fm = fmeans(rs)
        text, flag = dense_line(fm, bm, base) if arm != base else ("the base", False)
        print(f"  {arm:10} n={len(rs):2}  {fline(fm)}  | {text}")
        if flag:
            over.append(arm)
    if blocks:
        order = list(dict.fromkeys((r["arm"], r["tag"]) for r in rows))
        print(
            f"\nblocks in the order run (steady clips; load = the host's 1-minute load read as each clip's record was"
            f" written), each block's forwards, and its dense forwards against {base}'s mean over all its blocks"
        )
        print(f"  {'blk':4} {'arm':10} clips steady  call mean (min - max)        load mean (min - max)   seeds")
        for arm, tag in order:
            allr = [r for r in rows if (r["arm"], r["tag"]) == (arm, tag)]
            rs = [r for r in timed if (r["arm"], r["tag"]) == (arm, tag)]
            if not rs:
                print(f"  {tag:4} {arm:10} {len(allr):5} {0:6}  no steady clip")
                continue
            c, ld = [r["call"] for r in rs], [r["load"] for r in rs]
            print(
                f"  {tag:4} {arm:10} {len(allr):5} {len(rs):6}  {statistics.mean(c):7.3f} ({min(c):.3f} - {max(c):.3f})"
                f"     {statistics.mean(ld):5.1f} ({min(ld):.1f} - {max(ld):.1f})      {' '.join(str(r['seed']) for r in rs)}"
            )
        print("  forwards per block:")
        for arm, tag in order:
            rs = [r for r in timed if (r["arm"], r["tag"]) == (arm, tag)]
            if not rs:
                continue
            fm = fmeans(rs)
            text, flag = dense_line(fm, bm, base)
            print(f"  {tag:4} n={len(rs)}  {fline(fm)}  | {text}")
            if flag:
                over.append(tag)
    print(
        f"dense forwards over {DENSE_MS:.0f} ms from {base}'s: " + (", ".join(dict.fromkeys(over)) if over else "none")
    )
    hashed = [r for r in rows if not r["warm"] and not r["failed"]] if blocks else timed
    print(
        "\nhashes per seed"
        + (" (every clip but the warm-up; a blocks run's clips are equal only inside one arm)" if blocks else "")
    )
    for seed in dict.fromkeys(r["seed"] for r in hashed):
        rs = [r for r in hashed if r["seed"] == seed]
        print(f"  s{seed}: noise equal {len({r['noise'] for r in rs}) == 1}")
        for r in rs:
            low = r["low"]
            print(
                f"     {r['arm']:10} {r['clip']:46} latent {r['latent']} frames {r['frames']} audio {r['audio_sha']} ovl {r['overlap']}"
                f" arm={r['rarm']} lofi_forwards={r['lofi']} lowres={low.get('MINIMAX_H3_LOWRES_STEPS')}/{low.get('MINIMAX_H3_LOWRES_SCALE')}"
                f" force={r['force']} ok={r['armok']} build={r['build']} overlay={r['ovc']}"
            )
        if blocks:
            for arm in dict.fromkeys(r["arm"] for r in rs):
                xs = [r for r in rs if r["arm"] == arm]
                if len(xs) > 1:
                    same = len({(r["latent"], r["frames"], r["audio_sha"]) for r in xs}) == 1
                    print(
                        f"     {arm} s{seed}: its {len(xs)} blocks ({' '.join(r['tag'] for r in xs)}) "
                        + ("gave equal latent, frames and audio" if same else "DIFFER in latent, frames or audio")
                    )


if __name__ == "__main__":
    main(sys.argv[1:])
