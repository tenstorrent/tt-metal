#!/usr/bin/env python3
"""Fills the look folder of task 1700 from what the picture chain left on the project host (copies and text only).

  look1700.py [<look folder>]          default /home/smarton/fasth3/private/flash-look-1210

clips/   the four arms' original clips, seeds 42/43/44 (the mp4 each job exported, not re-encoded)
pairs/   stock left, arm right, labelled, 1280 px wide (the chain's pair videos)
rows/    the rule tables, the stock twin check, the per-seed picture rows, and what later steps add
README.txt  per clip: prompt, seed, arm keys, tree commit, box, job, render seconds, file sha256
A file that is there with the same size is kept, so a second run only adds what is new.
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

D = Path("/home/smarton/fasth3/data/t1700")
L = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/private/flash-look-1210")
CASE, FX, SEEDS, BASE = "mos-n243-f6-t", "mos-n243-fx-t", (42, 43, 44), "fl1700a-stock"
PROMPT = (
    "A smooth sideways tracking shot: the camera travels alongside a man in a brown leather jacket as he walks at an "
    "even pace along a row of shopfronts on a quiet high street. Window displays with mannequins, a bakery with a "
    "painted sign, a red telephone box, a barber's pole and stone doorways glide past behind him while the camera "
    "keeps moving with him. Morning light, footsteps on pavement, a shop bell ringing."
)
ARMS = [  # letter, label, file name part, what it is, keys
    ("A", "fl1700a-stock", "stock", "stock (as ltx-rt d9649bb06011 renders the cell)", "none"),
    (
        "B",
        "fl1700b-lr23",
        "first-forward-two-thirds",
        "first forward at two-thirds size",
        "MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3",
    ),
    (
        "C",
        "fl1700a-lofi-56",
        "lofi-5-6",
        "LoFi attention multiplies on forwards 5 and 6",
        "MINIMAX_H3_SDPA_LOFI_FORWARDS=5,6",
    ),
    (
        "D",
        "fl1700b-lr23-lofi-56",
        "both",
        "both: first forward at two-thirds size, LoFi on forwards 5 and 6",
        "MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3, LoFi on forwards 5 and 6 set by the driver "
        "(T1700_FORCE_LOFI=5,6): on this tree the key MINIMAX_H3_SDPA_LOFI_FORWARDS does nothing after a two-thirds "
        "first forward, because the full-size pass is then a 5-step window and the key's code needs 6",
    ),
]
JOBS = {  # job id -> start, EST
    "k1700j11-105056": "2026-12-10 05:50 EST",
    "k1700j21-110735": "2026-12-10 06:07 EST",
}


def put(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not (dst.exists() and dst.stat().st_size == src.stat().st_size):
        shutil.copyfile(src, dst.with_suffix(dst.suffix + ".tmp"))
        dst.with_suffix(dst.suffix + ".tmp").rename(dst)
    return dst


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
        "Flash 10 s text clip, 1344x768, 243 frames, 6 forwards: four arms on seeds 42, 43 and 44 (FastH3 task 1700)",
        "",
        "Tree: ltx-rt d9649bb06011aba0e8272a4565e38fc8c6602122 (build a29b7b89691c). Box: yyz2-c21u08 (one galaxy).",
        "Model: HyperFlow Flash (MiniMaxH3FlashPipeline), text only, no start picture. Same start noise per seed in",
        "every arm (the noise sha256 is equal across the arms).",
        f"Prompt (the same for every clip): {PROMPT}",
        "",
        "Arms:",
    ]
    for a, _, _, what, keys in ARMS:
        lines.append(f"  {a}  {what}. Keys: {keys}")
    lines += [
        "",
        "Clips (clips/): the mp4 each job exported, as is. 'render s' is the pipeline call on the device for that clip",
        "(text encode to decoded frames), read on yyz2-c21u08 with other work on the host (1-minute load beside it):",
        "these are not the seconds of the speed row, which come from one job on yyz2-d30u08 (rows/SECONDS.txt).",
        "",
        f"{'file':44} {'arm':3} {'seed':4} {'render s':8} {'load':5} {'job (start)':44} sha256 of the file",
    ]
    for a, lab, name, _, _ in ARMS:
        for s in SEEDS:
            rec = json.loads((D / "out" / lab / f"{lab}-{CASE}-s{s}.json").read_text())
            dst = put(D / "out" / lab / f"{lab}-{CASE}-s{s}.mp4", L / "clips" / f"{a}-{name}-s{s}.mp4")
            job = rec["job"]
            jid = "-".join(job.split("-")[:2])
            lines.append(
                f"{'clips/' + dst.name:44} {a:3} {s:<4} {float(rec['call_s']):<8.2f} {rec['host']['load1']:<5.0f} "
                f"{jid + ' (' + JOBS.get(jid, '?') + ')':44} {sha(dst)}"
            )
    lines += [
        "",
        "Pairs (pairs/): stock on the left, the arm on the right, labelled, 1280 px wide, 24 fps, same seed:",
    ]
    for a, lab, name, what, _ in ARMS[1:]:
        pair = f"{lab}-vs-{BASE}"
        for s in SEEDS:
            dst = put(
                D / "post" / pair / "look" / f"{FX}-s{s}-pair.mp4", L / "pairs" / f"pair-A-stock-vs-{a}-{name}-s{s}.mp4"
            )
            lines.append(f"  pairs/{dst.name}")
        put(D / "post" / f"RULE-{pair}.txt", L / "rows" / f"RULE-TABLE-{a}-vs-A.txt")
    for s in SEEDS:  # C is the same clip as stock but for the last two forwards: its difference video says where
        put(
            D / "post" / f"fl1700a-lofi-56-vs-{BASE}" / "look" / f"{FX}-s{s}-absdiff.mp4",
            L / "pairs" / f"difference-A-stock-vs-C-lofi-5-6-s{s}.mp4",
        )
    lines += [
        "  pairs/difference-A-stock-vs-C-lofi-5-6-s<seed>.mp4: where C differs from stock (C is stock's clip but for",
        "  its last two forwards). B and D are other clips from the same noise (the smaller first forward changes the",
        "  scene: other shops, another framing), so a difference video of them is bright everywhere and is left out.",
        "",
        "Rows (rows/): PICTURE-ROWS.txt (per seed, B, C and D against A), RULE-TABLE-<arm>-vs-A.txt (every line of the",
        "rule written before the renders, tt-project/t1700/RULE.md), STOCK-TWIN.txt (arm A is byte for byte the stock",
        "clips of task 1686), READS.md (the by-eye reads), SECONDS.txt, VBENCH.txt, AUDIO.txt and BACKGROUND.txt.",
        "All are in place; the folder is complete since 08:18 EST 12-10 (VBENCH.txt was the last).",
    ]
    put(D / "post" / "STOCK-EQ.txt", L / "rows" / "STOCK-TWIN.txt")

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
        "Picture rows per seed: arms B, C and D against arm A (stock), Flash 10 s text 1344x768, tree d9649bb06011,",
        "yyz2-c21u08. Each cell is as the rule table writes it: arm/stock, the gap (above 0 = arm worse), and ok or OVER",
        "against the per-seed allowance of the rule (task 1686's table; the full tables are RULE-TABLE-<arm>-vs-A.txt).",
        "Background-kept share is the share of the frame the background tool counts as still background (static_frac).",
        "B and D are other clips than stock from the same noise (frame PCC 0.14-0.37), so their frame-against-frame",
        "lines (PSNR, PCC, luma per frame) compare two different scenes; flicker, pulse, held frames and background are",
        "each clip's own.",
        "",
    ]
    for a, lab, name, what, _ in ARMS[1:]:
        r = rule_rows(f"{lab}-vs-{BASE}")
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
    (L / "README.txt").write_text("\n".join(lines) + "\n")
    print(
        f"LOOK {L}: {len(list((L / 'clips').glob('*.mp4')))} clips, {len(list((L / 'pairs').glob('*.mp4')))} pair files"
    )


if __name__ == "__main__":
    main()
