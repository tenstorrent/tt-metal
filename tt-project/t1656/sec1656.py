"""t1656 (a copy of task 1634's sec1656.py; new: the wide key and the overlay commit in the hash rows, a one-job
check per seed, the pair FACBAL - BAL is gone): the seconds rows of the lane driver's records (drive_flash1656.py), arms beside base, and the hash checks.
A copy of task 1633's sec1633.py; added: the job of every row and a one-job check (the arms of a comparison must come
from one job), rows of a job listed in <label>/ROWS-FAILED (wrong keys or no `Flash factored:` line: job1656.sh)
marked and left out, the pair FACBAL - BAL, the two arm keys in the hash rows.
Usage: python3 -I sec1656.py <root>/out <ARM>=<label>[/<clip prefix>] ... [--ab <file.jsonl>]
  e.g. sec1656.py /home/smarton/fasth3/data/t1656/out B=fl1656c-base FAC=fl1656c-fac --ab /tmp/a.jsonl
The first arm named is the base. An arm named twice (two blocks of one process) is one arm.
A clip's call is split as: text + picture encode + set-up + forwards + after the last step + audio decode + video decode
+ rest. Set-up is the first step's end minus one steady forward (the median of the later ones). The video decode's
device and joining parts come from the decoder's own profile; they are read only from clips past the first two decodes
of their process (`dec` column: y). --ab writes the records in fasth3_ab.py's format for its table and --reconcile.
"""
import json
import statistics
import sys
from pathlib import Path

PARTS = ["text", "picture", "set-up", "forwards", "after", "audio", "decode", "rest"]


def clip_split(r):
    m, st = r["marks"], r["step_t"]
    d = lambda k: m.get(k + ":end", 0.0) - m.get(k + ":start", 0.0)
    fw = statistics.median(b - a for a, b in zip(st, st[1:]))
    setup = st[0] - m["denoising:start"] - fw
    p = {
        "text": d("encoder"),
        "picture": d("vae_encode"),
        "set-up": setup,
        "forwards": st[-1] - m["denoising:start"] - setup,
        "after": m["denoising:end"] - st[-1],
        "audio": d("audio"),
        "decode": d("vae"),
    }
    p["rest"] = r["call_s"] - sum(p.values())
    p["forward"] = fw
    return p


def main(argv):
    ab = None
    if "--ab" in argv:
        i = argv.index("--ab")
        ab, argv = argv[i + 1], argv[:i] + argv[i + 2 :]
    root, arms = Path(argv[0]), []
    for a in argv[1:]:
        name, lp = a.split("=")
        label, _, prefix = lp.partition("/")
        arms.append((name, label, prefix or label))
    base = arms[0][0]
    rows, abrecs = [], []
    for label in dict.fromkeys(l for _, l, _ in arms):
        seen = {}
        ff = root / label / "ROWS-FAILED"
        failed = {x.split()[0] for x in open(ff) if x.strip()} if ff.exists() else set()
        for line in open(root / label / "results.jsonl"):
            r = json.loads(line)
            if "call_s" not in r or "marks" not in r:
                continue
            seen[r.get("job")] = seen.get(r.get("job"), 0) + 1
            arm = next(
                (
                    n
                    for n, l, p in arms
                    if l == label and r["clip"].startswith((p + "-ex4s", p + "-wex4s", p + "-mos", p + "-wmos"))
                ),
                None,
            )
            if arm is None:
                continue
            p = clip_split(r)
            dp = r.get("decode_profile") or {}
            row = dict(
                arm=arm,
                clip=r["clip"],
                seed=r["seed"],
                warm=bool(r.get("warm_up_clip")),
                job=r.get("job"),
                nth=seen[r.get("job")],
                call=r["call_s"],
                **p,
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
                qkv=r.get("qkv_env"),
                ff=r.get("ff_up_env"),
                ov=r.get("overlap_env"),
                fac=r.get("factored_env"),
                agmm=r.get("agmm_mode_env"),
                wide=r.get("factored_wide_env"),
                ovc=(r.get("overlay_commit") or r.get("tree") or "")[:12],
                failed=r.get("job") in failed,
            )
            rows.append(row)
            m, st = r["marks"], r["step_t"]
            abrecs.append(
                {
                    "arm": arm,
                    "seed": r["seed"],
                    "kind": "warm" if row["warm"] else "timed",
                    "job": r.get("job"),
                    "pid": label,
                    "wall_s": r["call_s"],
                    "sections_s": {
                        k: m.get(k + ":end", 0.0) - m.get(k + ":start", 0.0)
                        for k in ("encoder", "vae_encode", "denoising", "audio", "vae")
                    },
                    "step_end_s": [t - m["denoising:start"] for t in st],
                    "log": [f"device (dispatch) {dp.get('device', 0.0)} s (", f"blend {dp.get('blend', 0.0)} s ("],
                    "load1": row["load"],
                    "mem_avail_gb": round((row["mem"] or 0) / 1024, 1),
                }
            )
    if ab:
        with open(ab, "w") as f:
            for r in abrecs:
                f.write(json.dumps(r) + "\n")
    f2 = lambda v: "   -  " if v is None else f"{v:6.3f}"
    print("clip rows (seconds; dec y = past the first two decodes of its process)")
    print(
        f"{'arm':6} {'seed':4} {'warm':4} {'call':>7} "
        + " ".join(f"{k:>8}" for k in PARTS)
        + "  forward  dec  dev   join   rb-join  ovl  load  job"
    )
    for r in rows:
        print(
            f"{r['arm']:6} {r['seed']:4} {'w' if r['warm'] else '':4} {r['call']:7.3f} "
            + " ".join(f"{r[k]:8.3f}" for k in PARTS)
            + f"  {r['forward']:7.4f}  {'y' if r['nth'] > 2 else 'n':3} {f2(r['dev'])} {f2(r['join'])} {f2(r['rbj'])}  {str(r['overlap']):4} {r['load']:5.1f}  {r['job']}{'  ROWS-FAILED: not compared' if r['failed'] else ''}"
        )
    timed = [r for r in rows if not r["warm"] and not r["failed"]]
    last = {}
    for r in timed:
        last[(r["arm"], r["seed"], r["clip"])] = r
    timed = list(last.values())
    jobs = sorted({str(r["job"]).rsplit("-", 1)[0] for r in timed})  # the box tag is <job>-<arm>
    print(
        f"\njobs of the timed clips: {', '.join(jobs) or 'none'}: "
        + (
            "one job"
            if len(jobs) == 1
            else "MIXED: the arms did not all run in one job, the deltas are not a clean comparison"
        )
    )
    stem = lambda r: str(r["job"]).rsplit("-", 1)[0]
    per = {s: sorted({stem(r) for r in timed if r["seed"] == s}) for s in dict.fromkeys(r["seed"] for r in timed)}
    print(
        "per seed, the arms' jobs: "
        + "; ".join(f"s{s} {'one job' if len(j) == 1 else 'MIXED ' + ','.join(j)}" for s, j in per.items())
    )
    nf = sum(1 for r in rows if r["failed"] and not r["warm"])
    if nf:
        print(
            f"ROWS-FAILED: {nf} timed rows left out (their job is in <label>/ROWS-FAILED: wrong keys or `Flash factored:` line)"
        )
    print("\nmeans over the timed clips (decode device, joining and readback-join over `dec y` clips only)")
    mean = {}
    for arm in dict.fromkeys(n for n, _, _ in arms):
        rs = [r for r in timed if r["arm"] == arm]
        if not rs:
            continue
        dec = [r for r in rs if r["nth"] > 2 and r["dev"] is not None]
        mm = {k: statistics.mean(r[k] for r in rs) for k in ["call", "forward"] + PARTS}
        for k in ("dev", "join", "rbj", "dtotal"):
            mm[k] = statistics.mean(r[k] for r in dec) if dec else None
        mm["decode_y"] = statistics.mean(r["decode"] for r in dec) if dec else None
        mm["n"], mm["ndec"], mm["load"] = len(rs), len(dec), statistics.mean(r["load"] for r in rs)
        mm["call_spread"] = max(r["call"] for r in rs) - min(r["call"] for r in rs)
        mean[arm] = mm
        print(
            f"{arm:6} n={mm['n']} call {mm['call']:.3f} (spread {mm['call_spread']:.3f}) forward {mm['forward']:.4f} "
            + " ".join(f"{k} {mm[k]:.3f}" for k in PARTS)
            + f" | decode(dec y, n={mm['ndec']}) {f2(mm['decode_y'])} device {f2(mm['dev'])} joining {f2(mm['join'])} readback-join {f2(mm['rbj'])} | load {mm['load']:.1f}"
        )
    pairs = [(a, base) for a in mean if a != base and base in mean]
    for arm, bname in pairs:
        mm, b = mean[arm], mean[bname]
        dl = lambda k: "  -  " if mm.get(k) is None or b.get(k) is None else f"{mm[k] - b[k]:+.3f}"
        print(
            f"DELTA {arm} - {bname}: call {dl('call')} forward {dl('forward')} "
            + " ".join(f"{k} {dl(k)}" for k in PARTS)
            + f" | decode(dec y) {dl('decode_y')} device {dl('dev')} joining {dl('join')} readback-join {dl('rbj')}"
        )
    # per seed, same seed pairs
    print("\nper seed (arm - base, call and decode; base = mean of its clips of that seed)")
    for arm in mean:
        if arm == base or base not in mean:
            continue
        for seed in dict.fromkeys(r["seed"] for r in timed):
            a = [r for r in timed if r["arm"] == arm and r["seed"] == seed]
            b = [r for r in timed if r["arm"] == base and r["seed"] == seed]
            if a and b:
                g = lambda rs, k: statistics.mean(r[k] for r in rs)
                print(
                    f"  {arm} s{seed}: call {g(a, 'call'):.3f} vs {g(b, 'call'):.3f} ({g(a, 'call') - g(b, 'call'):+.3f}); "
                    f"decode {g(a, 'decode'):.3f} vs {g(b, 'decode'):.3f} ({g(a, 'decode') - g(b, 'decode'):+.3f}); "
                    f"forward {g(a, 'forward'):.4f} vs {g(b, 'forward'):.4f}; load {g(a, 'load'):.0f} / {g(b, 'load'):.0f}"
                )
    print("\nhashes per seed")
    for seed in dict.fromkeys(r["seed"] for r in timed):
        rs = [r for r in timed if r["seed"] == seed]
        print(f"  s{seed}: noise equal {len({r['noise'] for r in rs}) == 1}")
        for r in rs:
            print(
                f"     {r['arm']:6} {r['clip']:44} latent {r['latent']} frames {r['frames']} audio {r['audio_sha']} ovl {r['overlap']} env ov={r['ov']} qkv={r['qkv']} ff={r['ff']} factored={r['fac']} wide={r['wide']} agmm={r['agmm']} overlay={r['ovc']}"
            )


if __name__ == "__main__":
    main(sys.argv[1:])
