#!/usr/bin/env python3
"""Fills the look folder of task 1736 from what rows1736.sh left on the project host (copies and text only).
Task 1700's look1700.py with this task's names; an arm or a part whose files are not there is skipped and named.

  look1736.py [<look folder>]          default /home/smarton/fasth3/private/flash-sol

clips/   the three arms' original clips, seeds 42/43/44 (the mp4 each job exported, not re-encoded)
pairs/   stock left, arm right, labelled, 1280 px wide (the chain's pair videos)
rows/    the rule tables, the stock twin check when there is one, the per-seed picture rows, and what later steps add
README.txt  per clip: prompt, seed, arm keys, tree commit, box, job, render seconds, file sha256
A file that is there with the same size is kept, so a second run only adds what is new.
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

D = Path("/home/smarton/fasth3/data/flash-sol")
L = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/private/flash-sol")
CASE, FX, SEEDS, BASE = "mos-n243-f6-t", "mos-n243-fx-t", (42, 43, 44), "fl1736-stock"
FL = "ex4s-n243-f6-e"  # the first + last picture case
PROMPT = (
    "A smooth sideways tracking shot: the camera travels alongside a man in a brown leather jacket as he walks at an "
    "even pace along a row of shopfronts on a quiet high street. Window displays with mannequins, a bakery with a "
    "painted sign, a red telephone box, a barber's pole and stone doorways glide past behind him while the camera "
    "keeps moving with him. Morning light, footsteps on pavement, a shop bell ringing."
)
ARMS = [  # letter, label, file name part, what it is, keys
    ("A", "fl1736-stock", "stock", "stock (as ltx-rt a03c58046a92 renders the cell)", "none"),
    (
        "S",
        "fl1736-sol6",
        "sol-all-6",
        "Sol-Attn on every block of all 6 forwards, tau 1.25",
        "H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=0 T1736_SOL_ALL=1",
    ),
    (
        "F",
        "fl1736-lofi3456",
        "lofi-3-4-5-6",
        "LoFi attention on forwards 3-6",
        "MINIMAX_H3_SDPA_LOFI_FORWARDS=3,4,5,6",
    ),
    (
        "D",
        "fl1736-sol5d1",
        "sol-first-dense",
        "Sol-Attn on every block of forwards 2-6, tau 1.25, the first forward dense",
        "H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1 T1736_SOL_ALL=1",
    ),
    (
        "L",
        "fl1736-sol6lofi",
        "sol-all-6-lofi-3-4-5-6",
        "Sol-Attn on every block of all 6 forwards, tau 1.25, with LoFi on forwards 3-6",
        "H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=0 T1736_SOL_ALL=1 MINIMAX_H3_SDPA_LOFI_FORWARDS=3,4,5,6",
    ),
    (
        "T",
        "fl1736-sol6t10",
        "sol-all-6-tau-1.0",
        "Sol-Attn on every block of all 6 forwards, tau 1.0 (the author's code default)",
        "H3_SOL_ATTN=1 H3_SOL_TAU=1.0 H3_SOL_DENSE_STEPS=0 T1736_SOL_ALL=1",
    ),
    (
        "P",
        "fl1736-sol36",
        "sol-forwards-3-6-tau-1.25",
        "Sol-Attn on every block of forwards 3-6, tau 1.25, forwards 1-2 dense (the forwards sweep, message id 5176)",
        "H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=2 T1736_SOL_ALL=1",
    ),
    (
        "Q",
        "fl1736-sol46",
        "sol-forwards-4-6-tau-1.25",
        "Sol-Attn on every block of forwards 4-6, tau 1.25, forwards 1-3 dense (the forwards sweep, message id 5176)",
        "H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=3 T1736_SOL_ALL=1",
    ),
    (
        "R",
        "fl1736-sol56",
        "sol-forwards-5-6-tau-1.25",
        "Sol-Attn on every block of forwards 5-6, tau 1.25, forwards 1-4 dense (the forwards sweep, message id 5176)",
        "H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=4 T1736_SOL_ALL=1",
    ),
    (
        "X",
        "fl1736-sol36t10",
        "sol-forwards-3-6-tau-1.0",
        "Sol-Attn on every block of forwards 3-6, tau 1.0, forwards 1-2 dense (the forwards sweep, message id 5176)",
        "H3_SOL_ATTN=1 H3_SOL_TAU=1.0 H3_SOL_DENSE_STEPS=2 T1736_SOL_ALL=1",
    ),
    (
        "Y",
        "fl1736-sol46t10",
        "sol-forwards-4-6-tau-1.0",
        "Sol-Attn on every block of forwards 4-6, tau 1.0, forwards 1-3 dense (the forwards sweep, message id 5176)",
        "H3_SOL_ATTN=1 H3_SOL_TAU=1.0 H3_SOL_DENSE_STEPS=3 T1736_SOL_ALL=1",
    ),
    (
        "Z",
        "fl1736-sol56t10",
        "sol-forwards-5-6-tau-1.0",
        "Sol-Attn on every block of forwards 5-6, tau 1.0, forwards 1-4 dense (the forwards sweep, message id 5176)",
        "H3_SOL_ATTN=1 H3_SOL_TAU=1.0 H3_SOL_DENSE_STEPS=4 T1736_SOL_ALL=1",
    ),
]
JOBS = {}  # job id -> start, EST (to fill in when the jobs have run; without it the id's own clock time is shown)


def started(jid):
    # the job's own log line 'job1736 HH:MM:SS EST: start <jid>:' (the lane box's clock), shown in PST
    log = D / "jobs" / f"{jid.split('-')[0]}.log"
    if jid not in JOBS and log.exists():
        m = re.search(rf"^job1736 (\d\d):(\d\d):\d\d EST: start {re.escape(jid)}:", log.read_text(errors="replace"), re.M)
        if m:
            JOBS[jid] = f"{(int(m.group(1)) - 3) % 24:02d}:{m.group(2)} PST"
    t = jid.rsplit("-", 1)[-1]
    return JOBS.get(jid) or (f"{t[:2]}:{t[2:4]} on the project host's clock" if re.fullmatch(r"\d{6}", t) else "?")


def put(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not (dst.exists() and dst.stat().st_size == src.stat().st_size):
        shutil.copyfile(src, dst.with_suffix(dst.suffix + ".tmp"))
        dst.with_suffix(dst.suffix + ".tmp").rename(dst)
    return dst


def there(*ps):
    return all(p.is_file() and p.stat().st_size for p in ps)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rule_rows(pair):
    """The per-seed cells of one rule table: line name -> the three seed cells as written (seed 44, 42, 43)."""
    out = {}
    for ln in (D / "post" / f"RULE-{pair}.txt").read_text().splitlines()[2:]:
        m = re.match(r"(.{41}) (\S+)\s+(.*)", ln)
        if not m:
            continue
        cells = re.split(r"\s{2,}", m.group(3).strip())
        out[m.group(1).strip()] = cells[:3]
    return out


def main():
    lines = [
        "Flash 10 s text clip, 1344x768, 243 frames, 6 forwards: three arms on seeds 42, 43 and 44 (FastH3 task 1736)",
        "",
        "Tree: ltx-rt tip a03c58046a92, build 7521c0d87053. Box: yyz2-d35u02 (one Blackhole Galaxy).",
        "Model: HyperFlow Flash (MiniMaxH3FlashPipeline), text only, no start picture. The same seed in every arm; the",
        "start-noise row of each picture table (QUAL-<arm>-vs-<stock>.txt) says whether the noise was equal.",
        f"Prompt (the same for every clip): {PROMPT}",
        "",
        "Arms:",
    ]
    for a, _, _, what, keys in ARMS:
        lines.append(f"  {a}  {what}. Keys: {keys}")
    lines += [
        "",
        "Clips (clips/): the mp4 each job exported, as is. 'render s' is the pipeline call on the device for that clip",
        "(text encode to decoded frames), read on yyz2-d35u02 (1-minute load beside it): these are not the task's",
        "speed rows, which are made from the records' step times.",
        "",
        f"{'file (arm, kind, seed)':44} {'arm':3} {'seed':4} {'render s':8} {'load':5} {'job (start)':44} sha256 of the file",
    ]
    skipped = []  # what is not there: named in the README and on the terminal, never an error
    kept, sheets = set(), []
    for a, lab, name, _, _ in ARMS:
        need = [D / "out" / lab / f"{lab}-{CASE}-s{s}{x}" for s in SEEDS for x in (".json", ".mp4")]
        if not there(*need):
            skipped.append(f"clips of arm {a}: {sum(there(p) for p in need)} of {len(need)} files in {D / 'out' / lab}")
            continue
        for s in SEEDS:
            rec = json.loads((D / "out" / lab / f"{lab}-{CASE}-s{s}.json").read_text())
            dst = put(D / "out" / lab / f"{lab}-{CASE}-s{s}.mp4", L / "clips" / f"{a}-{name}-text-s{s}.mp4")
            kept.add(dst.name)
            job = rec["job"]
            jid = "-".join(job.split("-")[:2])
            lines.append(
                f"{'clips/' + dst.name:44} {a:3} {s:<4} {float(rec['call_s']):<8.2f} {rec['host']['load1']:<5.0f} "
                f"{jid + ' (' + started(jid) + ')':44} {sha(dst)}"
            )
        # first + last picture clips (ex4 start picture and its last picture), where the arm has them
        for src in sorted((D / "out" / lab).glob(f"{lab}-{FL}-s*.mp4")):
            s = src.stem.rsplit("-s", 1)[1]
            if not s.isdigit() or not there(src.with_suffix(".json")):
                continue
            rec = json.loads(src.with_suffix(".json").read_text())
            r2 = src.with_name(src.stem + "-r2.json")  # the timed repeat of the first clip of its kind in the process
            if there(r2, r2.with_suffix(".mp4")) and sha(r2.with_suffix(".mp4")) == sha(src):
                rec = json.loads(r2.read_text())  # the same bytes: the seconds of the warm repeat
            dst = put(src, L / "clips" / f"{a}-{name}-first-last-s{s}.mp4")
            kept.add(dst.name)
            jid = "-".join(rec["job"].split("-")[:2])
            lines.append(
                f"{'clips/' + dst.name:44} {a:3} {s:<4} {float(rec['call_s']):<8.2f} {rec['host']['load1']:<5.0f} "
                f"{jid + ' (' + started(jid) + ')':44} {sha(dst)}"
            )
    for q in (L / "clips").glob("*.mp4"):  # a clip under an older name of this script
        if q.name not in kept:
            q.unlink()
    # the crop stills of each pair (left, centre, right, ground), as the picture chain made them
    for a, lab, name, _, _ in ARMS[1:]:
        look = D / "post" / f"{lab}-vs-{BASE}" / "look"
        got = sorted(look.glob(f"{FX}-s*-*.png"))
        for q in got:
            put(q, L / "sheet" / f"sheet-A-stock-vs-{a}-{name}-text-{q.name.split(FX + '-')[1]}")
        if got:
            sheets.append(f"  sheet/sheet-A-stock-vs-{a}-{name}-text-s<seed>-<left|centre|right|ground>.png  ({len(got)} files)")
    if sheets:
        lines += ["", "Pair sheets (sheet/): stills of stock beside the arm at the rule's frames, one crop per file:"] + sheets
    lines += [
        "",
        "Pairs (pairs/): stock on the left, the arm on the right, labelled, 1280 px wide, 24 fps, same seed:",
    ]
    ruled = []  # the arms whose rule table is there
    for a, lab, name, what, _ in ARMS[1:]:
        pair = f"{lab}-vs-{BASE}"
        look = D / "post" / pair / "look"
        if there(*[look / f"{FX}-s{s}-pair.mp4" for s in SEEDS]):
            for s in SEEDS:
                dst = put(look / f"{FX}-s{s}-pair.mp4", L / "pairs" / f"pair-A-stock-vs-{a}-{name}-s{s}.mp4")
                lines.append(f"  pairs/{dst.name}")
        else:
            skipped.append(f"pair videos of arm {a}: not every seed's file in {look}")
        for q in sorted((L / "pairs").glob(f"pair-A-stock-vs-{a}-{name}-first-last-s*.mp4")):
            # made by pairfl1736.sh from the two exported clips: full size (2688x768), the stock clip's sound
            lines.append(f"  pairs/{q.name}   first + last picture (ex4), full size, the stock clip's sound")
        if there(D / "post" / f"RULE-{pair}.txt"):
            put(D / "post" / f"RULE-{pair}.txt", L / "rows" / f"RULE-TABLE-{a}-vs-A.txt")
            ruled.append((a, lab, what))
        else:
            skipped.append(f"rule table of arm {a}: {D / 'post' / f'RULE-{pair}.txt'}")
    for a, lab, name, _, _ in ARMS[1:]:  # the difference video says where the arm's clip differs from stock's
        look = D / "post" / f"{lab}-vs-{BASE}" / "look"
        if not there(*[look / f"{FX}-s{s}-absdiff.mp4" for s in SEEDS]):
            skipped.append(f"difference videos of arm {a}: not every seed's file in {look}")
            continue
        for s in SEEDS:
            put(look / f"{FX}-s{s}-absdiff.mp4", L / "pairs" / f"difference-A-stock-vs-{a}-{name}-s{s}.mp4")
    lines += [
        "  pairs/difference-A-stock-vs-<arm>-s<seed>.mp4: where the arm differs from stock (S changes all six",
        "  forwards, F is stock's clip but for its last four).",
        "",
        "Rows (rows/): PICTURE-ROWS.txt (per seed, each arm against A), RULE-TABLE-<arm>-vs-A.txt (every line of the",
        "rule written before the renders: tt-project/t1700/RULE.md with tt-project/t1736/RULE-ADDENDUM.md), STOCK-TWIN.txt",
        "when the task made one, and BACKGROUND.txt (bgsheet1736.py). Later steps add their files as they finish.",
    ]
    if there(D / "post" / "STOCK-EQ.txt"):
        put(D / "post" / "STOCK-EQ.txt", L / "rows" / "STOCK-TWIN.txt")
    else:
        skipped.append(f"stock twin check: {D / 'post' / 'STOCK-EQ.txt'}")

    want = [
        ("luma PSNR dB (min)", "first pass: luma PSNR dB (min)"),
        ("PCC denoised latent", "first pass: PCC denoised latent"),
        ("PCC frames, arm/stock-twin", "first pass: PCC frames (steps1429)"),
        ("audio cosine", "first pass: audio cosine"),
        ("flicker, still area (arm/stock)", "1 FLICKER still area, own (flicker1634c)"),
        ("pulse, whole frame (arm/stock)", "2 PULSE whole frame amp (pulse1634c)"),
        ("held frames % (arm/stock)", "3 HELD FRAMES % (cadence)"),
        ("luma frame 0 (arm/stock)", "6 LUMA mean Y frame 0 (dark)"),
        ("luma frame 8 (arm/stock)", "6 LUMA mean Y frame 8 (dark)"),
        ("luma frame 24 (arm/stock)", "6 LUMA mean Y frame 24 (dark)"),
        ("luma frame 120 (arm/stock)", "6 LUMA mean Y frame 120 (dark)"),
        ("background ratio (line 1.10)", "BACKGROUND ratio_own (bgstab)"),
        ("background swim px/frame (arm/stock)", "swim px a frame (own mask)"),
        ("background-kept share (arm/stock)", "static_frac"),
    ]
    rows = [
        "Picture rows per seed: each arm against arm A (stock), Flash 10 s text 1344x768, tree a03c58046a92,",
        "yyz2-d35u02. Each cell is as the rule table writes it: arm/stock, the gap (above 0 = arm worse), and ok or OVER",
        "against the per-seed allowance of the rule (task 1686's table; the full tables are RULE-TABLE-<arm>-vs-A.txt).",
        "Background-kept share is the share of the frame the background tool counts as still background (static_frac).",
        "",
    ]
    for a, lab, what in ruled:
        r = rule_rows(f"{lab}-vs-{BASE}")
        if r.get("line") != ["seed 44", "seed 42", "seed 43"]:  # the table's own head: other seeds would sit under wrong titles
            skipped.append(f"picture rows of arm {a}: its rule table's seeds are {r.get('line')}, not 44 42 43")
            continue
        rows.append(f"Arm {a}: {what}")
        rows.append(f"  {'line':38} {'seed 44':28} {'seed 42':28} seed 43")
        for title, key in want:
            c = r.get(key, ["?", "?", "?"])
            rows.append(f"  {title:38} {c[0]:28} {c[1]:28} {c[2]}")
        last = (D / "post" / f"RULE-{lab}-vs-{BASE}.txt").read_text().splitlines()[-1]
        rows.append(f"  {last}")
        rows.append("")
    (L / "rows").mkdir(parents=True, exist_ok=True)
    (L / "rows" / "PICTURE-ROWS.txt").write_text("\n".join(rows))
    if skipped:
        lines += ["", "Not there when this folder was filled (skipped):"] + [f"  {x}" for x in skipped]
        print("\n".join(f"SKIPPED {x}" for x in skipped))
    (L / "README.txt").write_text("\n".join(lines) + "\n")
    print(
        f"LOOK {L}: {len(list((L / 'clips').glob('*.mp4')))} clips, {len(list((L / 'pairs').glob('*.mp4')))} pair files"
    )


if __name__ == "__main__":
    main()
