# t832: rows from the driver's per-gen records (results.jsonl of test_t832_drive.py).
# Per group (the arms of one comparison, all timed by one job in one model load: the job named by the group's
# `group_done` record; rows of a group cut by a deadline in an earlier job are dropped) and per arm
# (forwards, k, scale): the timed walls of the first seed in run order and their median, the median of each
# pipeline section, and the denoising section split so that it reconciles:
#   denoising = start + n_low x low step + switch + n_full x full step + tail
#     full step: median duration of the full-resolution steps after the stage's first
#     low step:  median duration of the low-resolution steps after the first (k >= 2), else the first's
#     start:     what the first step of the gen costs above a steady step of its stage (preamble included)
#     switch:    what the first full-resolution step of a low-res arm costs above a full step
#                (the 2x latent upsample, re-noise, the stage's preamble and its first-step overhead)
#     tail:      end of the last step to the end of the section
#   wall = encoder + denoising + audio + vae + gaps (time between sections, the residue)
# and against the group's default (k=0, same forwards): the change of wall and of each term.
# Usage: rows832.py [--json out.json] <results.jsonl>...
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

TOP = ("encoder", "denoising", "audio", "vae")


def med(xs):
    return round(st.median(xs), 3)


def split(r):
    """One gen's terms, in seconds."""
    k, ends = r["k"], r["step_end_s"]
    d = [b - a for a, b in zip([0.0] + ends, ends)]
    n = len(d)
    full = d[k + 1 :] or d[k:]
    full_step = st.median(full)
    out = {"n_low": k, "n_full": n - k, "full_step": full_step}
    if k:
        low_step = st.median(d[1:k]) if k > 1 else d[0]
        out.update(low_step=low_step, start=d[0] - low_step, switch=d[k] - full_step)
    else:
        out.update(low_step=0.0, start=d[0] - full_step, switch=0.0)
    sec = r["sections_s"]
    out["tail"] = sec["denoising"] - ends[-1]
    out["gaps"] = r["wall_s"] - sum(sec.get(name, 0.0) for name in TOP)
    out["other"] = sum(v for name, v in sec.items() if name not in TOP)
    out.update({name: sec.get(name, 0.0) for name in TOP})
    out["wall"] = r["wall_s"]
    out["steps"] = d
    return out


def main(argv):
    out_json = None
    if argv and argv[0] == "--json":
        out_json, argv = argv[1], argv[2:]
    table = []
    for path in argv:
        recs = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        gens = [r for r in recs if r["kind"] != "group_done"]
        if not gens:
            continue
        ended = {r["group"]: r["job"] for r in recs if r["kind"] == "group_done"}
        r0 = gens[0]
        print(f"== {path}: model {r0['model']}, {r0['frames']} frames, env {r0['env']}, node {sorted({r['host'] for r in gens})}, jobs {sorted({r['job'] for r in gens})}")
        print(f"   groups finished: {ended or 'none'}")
        print("-- every gen in run order: utc kind group arm seed wall_s job misses | step durations")
        for r in gens:
            d = [round(b - a, 2) for a, b in zip([0.0] + r["step_end_s"], r["step_end_s"])]
            if len(d) > 10:
                d = d[:3] + ["..."] + d[r["k"] - 1 : r["k"] + 3] + ["..."] + d[-2:]
            arm = f"f{r['forwards']} k{r['k']}{r['scale'] and '@' + r['scale']}"
            miss = sum(r["cache_misses"].values()) if r["cache_misses"] else "-"
            print(f"   {r['utc'][11:]} {r['kind']:5} g{r['group']} {arm:12} s{r['seed']} {r['wall_s']:8.3f} job {r['job']} miss {miss} vae {r['sections_s']['vae']:.2f} | {d}")
        # VAE decode of the first clip against the later ones, per job (the spec's update): the first gen of a
        # process compiles; "first clean" is the first gen whose VAE compiled nothing.
        for job in sorted({r["job"] for r in gens}):
            js = [r for r in gens if r["job"] == job]
            clean = [r["sections_s"]["vae"] for r in js if r["cache_misses"] and r["cache_misses"].get("vae") == 0]
            if clean:
                later = clean[1:] or clean
                print(f"   vae decode, job {job}: first gen {js[0]['sections_s']['vae']:.2f} s (vae misses {(js[0]['cache_misses'] or {}).get('vae', '-')}); "
                      f"first clean {clean[0]:.2f} s; {len(clean) - 1} later clean gens median {med(later):.2f} (min {min(later):.2f}, max {max(later):.2f})")
        cells = defaultdict(list)
        for r in gens:
            if r["kind"] == "timed" and ended.get(r["group"]) == r["job"]:
                cells[(r["group"], r["forwards"], r["k"], r["scale"])].append(r)
        base = {}
        for (group, fw, k, scale), rs in cells.items():
            seed0 = rs[0]["seed"]
            reps = [r for r in rs if r["seed"] == seed0]
            sp = [split(r) for r in reps]
            m = {key: med([s[key] for s in sp]) for key in sp[0] if key != "steps"}
            steps = [med([s["steps"][i] for s in sp]) for i in range(len(sp[0]["steps"]))]
            walls = [r["wall_s"] for r in reps]
            others = {r["seed"]: r["wall_s"] for r in rs if r["seed"] != seed0}
            arm = f"f{fw} k{k}{scale and '@' + scale}"
            print(f"-- group {group} {arm}: seed {seed0} walls {walls} median {m['wall']} s (spread {max(walls) - min(walls):.3f}); other seeds {others}")
            shown = steps if len(steps) <= 10 else steps[:3] + ["..."] + steps[k - 1 : k + 3] + ["..."] + steps[-2:]
            print(f"   step durations (median): {shown}")
            den = m["start"] + m["n_low"] * m["low_step"] + m["switch"] + m["n_full"] * m["full_step"] + m["tail"]
            print(
                f"   denoising {m['denoising']} = start {m['start']} + {int(m['n_low'])} x {m['low_step']} + switch {m['switch']}"
                f" + {int(m['n_full'])} x {m['full_step']} + tail {m['tail']} (sum {den:.3f}, medians of terms: off by {m['denoising'] - den:+.3f})"
            )
            tot = sum(m[name] for name in TOP) + m["gaps"]
            print(
                f"   wall {m['wall']} = encoder {m['encoder']} + denoising {m['denoising']} + audio {m['audio']} + vae {m['vae']}"
                f" + gaps {m['gaps']} (sum {tot:.3f}, off by {m['wall'] - tot:+.3f}); other sections {m['other']}"
            )
            print(f"   export median {med([r.get('export_s', 0.0) for r in rs if 'export_s' in r] or [0.0])} s (not in wall)")
            row = dict(path=path, model=r0["model"], frames=r0["frames"], env=r0["env"], group=group, forwards=fw, k=k, scale=scale)
            row.update(job=rs[0]["job"], host=rs[0]["host"], walls=walls, other_seed_walls=others, steps=steps, **m)
            if k == 0:
                base[(group, fw)] = m
            elif (group, fw) in base:
                b = base[(group, fw)]
                dsteps = m["n_low"] * m["low_step"] + m["n_full"] * m["full_step"] - b["n_full"] * b["full_step"]
                terms = {
                    "steps": dsteps,
                    "start": m["start"] - b["start"],
                    "switch": m["switch"],
                    "tail": m["tail"] - b["tail"],
                    "encoder": m["encoder"] - b["encoder"],
                    "audio": m["audio"] - b["audio"],
                    "vae": m["vae"] - b["vae"],
                    "gaps": m["gaps"] - b["gaps"],
                }
                dwall = m["wall"] - b["wall"]
                print(f"   against the default of this group: wall {dwall:+.3f} s = " + " ".join(f"{n} {v:+.3f}" for n, v in terms.items()) + f"; residue {dwall - sum(terms.values()):+.3f}")
                row.update(d_wall=round(dwall, 3), d_terms={n: round(v, 3) for n, v in terms.items()}, d_residue=round(dwall - sum(terms.values()), 3))
            for line in reps[len(reps) // 2]["log"]:
                print(f"   log: {line[:300]}")
            table.append(row)
    if out_json:
        Path(out_json).write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
