"""Task 1488, CPU only, reads records: the 15 s first + last cell against the dense-to-dense spread (rule addendum 2).

  python scratch/spread15.py            # timing split of the arms that exist, then the three missed lines
Input: the clip records /home/smarton/fasth3/data/t1488/out/<label>/*.json and the two quality tables
QUAL-flashon15-vs-flashoff15-n362.txt (ON / OFF) and QUAL-flashld15-vs-flashoff15-n362.txt (LD / OFF) that
qual1488.sh wrote. LD = the spread arm: dense, no floor, rung 113664; OFF = dense, no floor, rung 120320.
Spread of a measure = |mean OFF - mean LD| over the seeds both tables hold. A missed line is tolerated only when
the ON-to-OFF difference of the means is no larger than that spread (the stricter reading; the amount past the
line's own threshold is printed beside it).
"""
import glob, json, os, re, statistics as st

OUT = "/home/smarton/fasth3/data/t1488/out"
TAB = "/home/smarton/fasth3/private/flash/timings/QUAL-%s-vs-flashoff15-n362.txt"
SEEDS = (44, 42, 43)


def timing_rows(label):
    rows = []
    for seed in SEEDS:
        f = f"{OUT}/{label}/{label}-ex4s-n362-f6-e-s{seed}.json"
        if not os.path.exists(f):
            continue
        j = json.load(open(f))
        m = j["marks"]
        t = j["step_t"]
        fwd = (t[-1] - t[0]) / (len(t) - 1)
        pre = m["denoising:start"]  # text encoder, picture encode and the gaps before the first forward
        setup = t[0] - m["denoising:start"] - fwd
        tail = m["denoising:end"] - t[-1]
        audio = m["audio:end"] - m["audio:start"]
        vae = m["vae:end"] - m["vae:start"]
        parts = dict(
            pre=pre,
            setup=setup,
            fwd=fwd,
            tail=tail,
            audio=audio,
            vae=vae,
            call=j["call_s"],
            load1=j["host"]["load1"],
            rungs=j.get("extra_rungs"),
            seed=seed,
        )
        parts["residue"] = j["call_s"] - (pre + setup + 6 * fwd + tail + audio + vae)
        rows.append(parts)
    return rows


def timing():
    for label in ("flashon15", "flashoff15", "flashld15"):
        rows = timing_rows(label)
        if not rows:
            print(f"{label}: no timed clip")
            continue
        mean = lambda k: st.mean(r[k] for r in rows)
        load = open(f"{OUT}/{label}/load.txt").read().split("\n") if os.path.exists(f"{OUT}/{label}/load.txt") else []
        print(
            f"{label}: seeds {[r['seed'] for r in rows]} clips {' / '.join('%.2f' % r['call'] for r in rows)} mean {mean('call'):.2f} s"
            f" | {mean('fwd'):.3f} s a forward x 6 = {6 * mean('fwd'):.2f} + decode {mean('vae'):.2f} + first-forward set-up {mean('setup'):.2f}"
            f" + before denoise {mean('pre'):.2f} + audio {mean('audio'):.2f} + after last forward {mean('tail'):.2f}"
            f" = {mean('call') - mean('residue'):.2f}, residue {mean('residue'):.2f} s"
            f" | host load1 per clip {' / '.join('%.0f' % r['load1'] for r in rows)}; job load {' ; '.join(x for x in load if x)}"
            f" | extra rungs {rows[0]['rungs']}"
        )


LINES = (
    ("3 HELD FRAMES %", "held frames %", "higher", 0.0),
    ("4 FUR DETAIL frame 120", "fur detail frame 120", "lower", 0.10),
    ("6 LUMA mean Y frame 120", "luma frame 120", "either", 1.0),
)


def cells(table, key):
    for line in open(table):
        if line.startswith(key):
            got = re.findall(r"(-?\d+\.\d+)/(-?\d+\.\d+)\*?", line)
            return [(float(a), float(b)) for a, b in got]  # per seed 44, 42, 43, then the table's own mean
    return None


def lines():
    on_t, ld_t = TAB % "flashon15", TAB % "flashld15"
    if not os.path.exists(ld_t):
        print(f"no table {ld_t}: the spread arm's rows are not in")
        return
    hdr = [l.strip() for l in open(ld_t) if l.startswith(("sparse", "dense"))]
    print("spread table:", " || ".join(hdr))
    verdicts = []
    for key, name, way, thr in LINES:
        on, ld = cells(on_t, key), cells(ld_t, key)
        if not on or not ld:
            print(f"{name}: row missing (ON {bool(on)}, LD {bool(ld)})")
            verdicts.append(False)
            continue
        n = min(len(on), len(ld)) - 1  # seeds in both tables (the last cell is the mean)
        n = min(n, 3)
        on_m = st.mean(a for a, _ in on[:n])
        off_m = st.mean(b for _, b in on[:n])
        ld_m = st.mean(a for a, _ in ld[:n])
        off2 = st.mean(b for _, b in ld[:n])
        diff = on_m - off_m
        spread = abs(off_m - ld_m)
        past = {"higher": diff - thr, "lower": -diff - thr, "either": abs(diff) - thr}[way]
        ok = abs(diff) <= spread + 1e-9
        verdicts.append(ok)
        print(
            f"{name} ({n} seeds): ON {on_m:.2f} OFF {off_m:.2f} LD {ld_m:.2f} (OFF in the LD table {off2:.2f}) | per seed ON/OFF {on[:n]} LD/OFF {ld[:n]}"
            f" | ON - OFF {diff:+.2f} (past the line by {past:.2f}) | dense-to-dense spread |OFF - LD| {spread:.2f}"
            f" | {'TOLERATED MISS' if ok else 'MISS (larger than the spread)'}"
        )
    print(
        "cell by rule addendum 2:",
        "passes with tolerated misses (each told with its numbers)"
        if all(verdicts)
        else "does not pass: a miss is larger than the spread",
    )


if __name__ == "__main__":
    timing()
    lines()
