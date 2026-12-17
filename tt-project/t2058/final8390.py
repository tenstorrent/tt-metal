#!/usr/bin/env python3
"""Task 2058, run 8390: the final hand-off on top of result8385.py's output.

Adds the cells the spec's 15-cell line names beside the eight his / ours cells (card-sparse-baseline, the two pilot
cells, ours-console-settings, the three mode cells), the box and W a chip of each row, and the answer-first message
that carries only rows not yet in chat. Usage: final8390.py <result.json>
"""
import collections
import json
import os
import sys

Q = "/home/smarton/fasth3/data/t2058/out"
PAIRS = "/home/smarton/fasth3/private/t2058/pairs"
PROXY = "proxy; Console deployed identity unverified"
BOX = "blx04 through its broker (32 chips, chip clock 1350, no power cap set)"


def watts():
    """Mean W a chip during the denoise of the timed clips: {(arm, case, frames): (mean, peak chip sample, n)}."""
    out = {}
    for arm in sorted(os.listdir(Q)):
        path = f"{Q}/{arm}/results.jsonl"
        if not os.path.exists(path):
            continue
        groups = collections.defaultdict(list)
        for line in open(path):
            if not line.strip():
                continue
            row = json.loads(line)
            power = row.get("power_denoise") or {}
            if not row.get("timed") or power.get("w_chip_mean") is None:
                continue
            name = str(row.get("name"))
            frames = 107 if "n107" in name else 243 if "n243" in name else row.get("frames")
            groups[(arm, row.get("case"), frames)].append((power["w_chip_mean"], power.get("w_chip_max") or 0))
        for key, rows in groups.items():
            out[key] = (sum(r[0] for r in rows) / len(rows), max(r[1] for r in rows), len(rows))
    return out


def main(path):
    d = json.load(open(path))
    w = watts()

    def wline(arm, frames=243):
        parts = []
        for case, label in (("st1", "text"), ("ex4", "first + last")):
            got = w.get((arm, case, frames))
            if got:
                parts.append(f"{label} {got[0]:.1f}")
        return "W a chip in the denoise (mean of 32 chips): " + ", ".join(parts) if parts else "W a chip: not recorded"

    def wpair(arm):
        t, e = w.get((arm, "st1", 243)), w.get((arm, "ex4", 243))
        return f"{t[0]:.0f} / {e[0]:.0f}" if t and e else "not recorded"

    cells = d["cells"]
    card = cells.pop("card-sparse-40s", None) or cells.get("card-sparse-baseline")
    cells.pop("card-sparse", None)
    arm_of = {
        "his-hf-text": ("hhd", "hhs"), "his-hf-fl": ("hhd", "hhs"), "his-flash-text": ("hfd", "hfs"),
        "his-flash-fl": ("hfd", "hfs"), "ours-hf-text": ("ohd", "ohc"), "ours-hf-fl": ("ohd", "ohc"),
        "ours-flash-text": ("ofd", "ofc"), "ours-flash-fl": ("ofd", "ofc"),
    }
    for cell, (dense, sol) in arm_of.items():
        case = "st1" if cell.endswith("text") else "ex4"
        value = str(cells[cell]).replace("card-sparse-40s", "card-sparse-baseline")
        if "Box: " not in value:
            bits = []
            for label, arm in (("dense", dense), ("Sol", sol)):
                got = w.get((arm, case, 243))
                if got:
                    bits.append(f"{label} {got[0]:.1f}")
            value += f" Box: {BOX}; W a chip in the denoise (mean of 32 chips): {', '.join(bits)}."
        cells[cell] = value
    if "Box: " not in card:
        card += f" Box: {BOX}; {wline('ohk')}."
    cells["card-sparse-baseline"] = card

    pilot_tail = (
        f" Box: {BOX}. Lossless frames, playable clips and hashes in the pair folder. No score or verdict of ours: "
        "whether the case tells the arms apart is ltx-rt-mac's read."
    )
    cells["pilot-hedgehog"] = (
        "4 s Flash, 6 forwards, hedgehog ex4 start picture, seed 44, single clip, same start noise; clip s (s a "
        f"forward): his Sol ({PROXY}) 4.72 (0.514); ours with his Sol settings 4.50 (0.533); ours as served, dense, "
        f"5.58 (0.712); his dense ({PROXY}) 5.86 (0.643). Pair folder {PAIRS}/ex4-n107-i-s44." + pilot_tail
    )
    cells["pilot-text3"] = (
        "4 s Flash, 6 forwards, text, seed 42, single clip, same start noise; clip s (s a forward) for his Sol "
        f"({PROXY}) | ours with his Sol settings | ours as served, dense | his dense ({PROXY}): st1 cafe 4.10 (0.460) "
        "| 3.97 (0.484) | 5.08 (0.672) | 5.33 (0.607); st2 library 4.27 (0.460) | 3.99 (0.484) | 5.12 (0.671) | 5.30 "
        "(0.609); st3 doorstep 4.22 (0.459) | 4.01 (0.485) | 5.12 (0.671) | 5.31 (0.606). Outside the forwards: ours "
        f"1.05-1.31 s, his 1.34-1.64 s with Sol and 1.65-2.00 s dense. Pair folders {PAIRS}/st1-n107-t-s42, "
        "st2-n107-t-s42, st3-n107-t-s42." + pilot_tail
    )
    cells["ours-console-settings"] = (
        "Our tree (ltx-rt 0f426385c2fe) with the proxy's Sol settings, H3_SOL_ATTN=1 H3_SOL_TAU=1.25 "
        "H3_SOL_DENSE_STEPS=0 H3_SOL_DENSE_LAYERS=0, 10 s 1344x768, mean of seeds 42-44, text / first + last: HyperFlow "
        "13.14 / 14.56 s (job 383; 8 x 1.402 / 8 x 1.526 s forwards), Flash 9.49 / 11.21 s (job 390; 6 x 1.267 / 6 x "
        "1.489), 0.4 to 1.0 s under the proxy's tree on each case (13.55 / 15.52, 10.31 / 12.07). 10 at once: HyperFlow "
        "13.45 / 14.79 s a clip, Flash 9.80 / 11.57. For Flash this is the proxy's schedule; for HyperFlow the front "
        "rows (sinks) stay off because the preset has no key for them. Console's own settings are unverified: these are "
        f"the switches of server change 5712 ({PROXY}). Box: {BOX}; W a chip in the denoise, text / first + last: "
        f"HyperFlow {wpair('ohc')}, Flash {wpair('ofc')}. Full splits in ours-hf-* and ours-flash-*."
    )
    cells["mode-fl2va"] = (
        f"First + last with sound (FL2VA): supported by the proxy's stack ({PROXY}): server change 5712 serves it for "
        "Flash and the tree runs it for HyperFlow too. Measured: every first + last row of this task is an FL2VA row "
        "with its sound decoded in both trees (the audio stage of each split); seconds in his-hf-fl, his-flash-fl, "
        "ours-hf-fl, ours-flash-fl. Open in the proxy's tree: its conditioning guard stopped Sol first + last twice "
        "when text clips had run before in the same process (jobs 374, 386); alone it passed (jobs 377, 388, 395)."
    )
    cells["mode-ref2va"] = (
        f"References (Ref2VA): supported by the proxy's stack ({PROXY}): its tree has the ref2va task with picture, "
        "video and sound references, and server change 5712 serves Flash Ref2VA with "
        "MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE=0 MINIMAX_H3_DIT_FSDP=0 beside the Sol switches. Seconds and picture "
        "beside our tree: not measured in this task (the driver has no reference case, and 5712's own comment gives "
        "a cold boot of 2812 s, which needs its caches built across jobs of at most 600 s); it is the `continue:` "
        "follow-up."
    )
    cells["mode-fl-voice"] = (
        f"First + last with a voice: unsupported in the proxy's tree ({PROXY}). A voice is a ref2va sound reference, "
        "and its pipeline refuses start or last pictures together with references (pipeline_minimax_h3.py:1525 and "
        "1720: 'keyframes (fl2va) and references (ref2va) are different tasks; pass one or neither'); its "
        "references.py has no reference picture anchored as the clip's first or last frame. Our tree has anchored "
        "reference pictures (references.py:162-165), so it runs this form as ref2va. Whether Console's deployed route "
        "differs is unverified. Our tree's seconds for this form: not measured in this task; in the `continue:` "
        "follow-up."
    )
    order = [
        "his-hf-text", "his-hf-fl", "his-flash-text", "his-flash-fl", "ours-hf-text", "ours-hf-fl", "ours-flash-text",
        "ours-flash-fl", "card-sparse-baseline", "pilot-hedgehog", "pilot-text3", "ours-console-settings",
        "mode-fl2va", "mode-ref2va", "mode-fl-voice",
    ]
    d["cells"] = {k: cells[k] for k in order}

    m = d["message"].split("\n\n")
    head, answers, dense, his_sol, takes, gap, settings, guard = m[0], m[1], m[2], m[3], m[4], m[8], m[9], m[10]
    assert answers.startswith("Your questions") and gap.startswith("Gap to 8.0 s") and guard.startswith("Open:"), m
    head = head.replace("Parshwa's Sol stack beside our tree:", "Parshwa's Sol stack beside our tree, final:")
    head += " Against Console itself: not measured."
    table = "\n".join([
        "All arms, single clip: s a clip, text | first + last (s a forward in brackets). The full split of each row "
        "is in the rows already in chat.",
        f"- His HyperFlow dense ({PROXY}): 20.19 (2.162) | 21.87 (2.342); his tracker 20.1 | 25.0",
        f"- His HyperFlow Sol ({PROXY}): 13.55 (1.382) | 15.52 (1.619); tracker 14.0 | 18.1",
        "- Ours HyperFlow as served (dense): 19.87 (2.247) | 23.25 (2.622)",
        "- Ours HyperFlow, his Sol settings: 13.14 (1.402) | 14.56 (1.526)",
        "- Ours HyperFlow, the card's sparse set-up: 15.36 | 17.45 (2 dense forwards, then 6 sparse at 1.505 | 1.662)",
        f"- His Flash dense ({PROXY}): 15.11 (2.026) | 16.35 (2.196)",
        f"- His Flash Sol ({PROXY}): 10.31 (1.298) | 12.07 (1.521, seeds 43 and 44); tracker 12.1 | 16.8",
        "- Ours Flash as served (dense): 14.11 (2.043) | 15.14 (2.161)",
        "- Ours Flash, his Sol settings: 9.49 (1.267) | 11.21 (1.489)",
        "Each clip is its forwards plus set-up, text, decode and sound: 1.9 to 2.4 s on ours, 2.5 to 3.2 s on his; "
        "every row sums to its clip within 0.02 s.",
    ])
    new = "\n".join([
        "New row: HyperFlow first + last, 10 at once (job 405; 9 requests an arm so that both arms fit one 600 s job)",
        "- As served (dense): 23.54 s a clip to the end of device work, 23.62 s to the last finished file; single clip "
        "23.25 s.",
        "- His Sol settings: 14.79 s / 14.87 s; single clip 14.56 s. Frames equal to the single clips, 3 of 3.",
        "10 at once, all four cases on our tree (s a clip to the end of device work): as served | his Sol settings | "
        "over 8.0 s",
        "- Flash text: 14.46 | 9.80 | +1.80",
        "- Flash first + last: 15.60 | 11.57 | +3.57",
        "- HyperFlow text: 20.13 | 13.45 | +5.45",
        "- HyperFlow first + last: 23.54 | 14.79 | +6.79",
        "Each is 0.23 to 0.46 s over its single clip; 0.20 s of that is my driver's own host work between calls, "
        "not pipeline or device time. The export (0.26 to 0.31 s a clip) runs on a host thread and does not hold the "
        "device. His tree: not measured at 10 at once (his runner in the tree is a one-clip test; his server runner "
        "takes only Flash first + last and reference).",
    ])
    modes = "\n".join([
        f"Modes: does his stack support each? (read from his tree and server change 5712; {PROXY})",
        "- First + last with sound (FL2VA): supported, and measured: every first + last row above is an FL2VA row with "
        "its sound, in both trees.",
        "- References (Ref2VA): supported (picture, video and sound references; 5712 serves it for Flash). Not yet "
        "measured beside ours: my driver has no reference case and 5712's comment gives a cold boot of 2812 s, which "
        "has to be built across 600 s jobs. It is a follow-up.",
        "- First + last with a voice: unsupported in his tree. A voice is a reference, and his pipeline refuses start "
        "or last pictures together with references; it has no reference picture pinned as the first or last frame. "
        "Our tree has that and runs this form. Whether Console's deployed route differs is unverified.",
    ])
    box = (
        f"Box and power: every row ran on {BOX}; host load 26 to 46, so not clean-host rows. Mean W a chip in the "
        f"denoise, text / first + last: his HyperFlow dense {wpair('hhd')}, his HyperFlow Sol {wpair('hhs')}, ours "
        f"HyperFlow dense {wpair('ohd')}, ours HyperFlow with his Sol settings {wpair('ohc')}, card set-up "
        f"{wpair('ohk')}; his Flash dense {wpair('hfd')}, his Flash Sol {wpair('hfs')}, ours Flash dense "
        f"{wpair('ofd')}, ours Flash with his Sol settings {wpair('ofc')}. A TYO2 run at 160 W a chip would need a "
        "TYO2 box through its broker, both trees built and the weights there, the 160 W limit set, and the same job "
        "files; none of it ran here. The dense arms sit at about 160 W here, so their seconds may not hold under that "
        "limit."
    )
    pilot = (
        "Pilot cases of ltx-rt-mac (4 s Flash: hedgehog start picture seed 44, three text scenes seed 42; rows already "
        f"in chat): pair folders with lossless frames and hashes in {PAIRS}/ex4-n107-i-s44 and st1, st2, "
        "st3-n107-t-s42. Which cases tell the arms apart is ltx-rt-mac's read."
    )
    renders = (
        f"Renders, 10 s, same noise, his dense as the base: {PAIRS}/hyperflow-st1-n243-t-s42, hyperflow-ex4-n243-e-s42, "
        "flash-st1-n243-t-s42, flash-ex4-n243-e-s42; same-submit pairs with the captured Console clip beside: "
        f"{PAIRS}/same-submit-*-s42..44. Nothing landed, nothing was promoted and nothing changed on a serving box."
    )
    d["message"] = "\n\n".join(
        [head, answers, dense, his_sol, takes, table, new, gap, modes, box, settings, pilot, guard, renders]
    )

    d["summary"] = (
        "Parshwa's stack (the proxy for Console; its deployed identity is unverified) and our tree ran on blx04 on "
        "the same cases, seeds 42-44 and start noise: nine single-clip arms, two same-submit pairs, the 4 s pilot and "
        "our tree at 10 at once on all four cases (jobs 371-405). His tree reproduces his tracker rows (HyperFlow Sol "
        "13.55 / 15.52 s, Flash Sol 10.31 / 12.07 s); our tree with his Sol settings is 0.4 to 1.0 s under his on "
        "each case (HyperFlow 13.14 / 14.56 s, Flash 9.49 / 11.21 s) and is dense as served (19.87 / 23.25 s, 14.11 "
        "/ 15.14 s). Modes read from his source: FL2VA supported and measured, Ref2VA supported but not measured "
        "beside ours, first + last with a voice unsupported in his tree; the two unmeasured modes are the "
        "`continue:` follow-up. No picture verdict is given and no arm is given up; nothing landed (no_push) and "
        "nothing changed on a serving box."
    )
    gaps = d["context_gaps"]
    more = (
        "Whether Console's deployed Ref2VA route takes a voice together with start and last pictures: server change "
        "5712 does not show it, and the proxy's tree refuses keyframes with references."
    )
    if more not in gaps:
        gaps.append(more)

    title = (
        "continue: task #2058's two open modes on Flash, the proxy's stack beside our tree: references (Ref2VA) and "
        "first + last with a voice, seeds 42-44"
    )
    spec = (
        "Goal: finish the modes part of FastH3 task #2058 (its update of 01:36 PST 12-17: 'Check first + last with "
        "sound (FL2VA), references (Ref2VA) and first + last with a voice separately, and say for each whether "
        "Console's stack supports it: an unsupported mode is written as unsupported, not skipped'). Done in #2058: "
        "FL2VA measured on every arm; read from source: the proxy's tree (tt-metal main a1a797985f28 at "
        "/home/smarton/fasth3/data/t2058/tree-a1a797985f28; every row of it carries 'proxy; Console deployed identity "
        "unverified') has ref2va with picture, video and sound references, refuses keyframes together with references "
        "(pipeline_minimax_h3.py:1525, 1720) and has no anchored reference picture, so first + last with a voice is "
        "unsupported there. Left: (1) Flash Ref2VA with picture references, 10 s 1344x768, seeds 42-44, same start "
        "noise, each beside its plain text twin, three arms in one box: the proxy with server change 5712's switches "
        "(MINIMAX_H3_TOPOLOGY=ring MINIMAX_H3_SOL_ATTN=1 MINIMAX_H3_SOL_TAU=1.25 MINIMAX_H3_SOL_LENGTH_TENSOR=1 "
        "MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE=0 MINIMAX_H3_DIT_FSDP=0), our tree (ltx-rt 0f426385c2fe, build at "
        "/home/smarton/fasth3/data/t2056/tree-0f426385c2fe) with H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=0 "
        "H3_SOL_DENSE_LAYERS=0, and ours as served; (2) first + last with a voice on our tree only (anchored "
        "reference pictures and a sound reference), as served and with those Sol keys, with the proxy's row written "
        "'unsupported'. Kit: tt-project/t2058/ (drive2058.py has no reference case: add one for both trees' "
        "`references=` argument; job2058.sh, table2058.py, rows2058.py, NOTES.md). Server change 5712's comment gives "
        "a cold boot of 2812 s: build the proxy's ref2va caches across preemptable jobs of at most 600 s, one arm a "
        "job, never a bigger limit. Device jobs only through a box's broker, never on a box serving users. blx04 "
        "reason: the proxy's tree and both builds exist only on blx04. Rows: seconds a clip with the stage split "
        "(seconds a forward x forwards + stages = clip, the residue named), the box and W a chip in each row, pair "
        "folders under /home/smarton/fasth3/private/t2058/pairs/. No picture verdict of ours (ltx-rt-mac owns "
        "criteria and verdict), nothing lands on ltx-rt, nothing changes on a serving box, nothing goes to Parshwa or "
        "on his changes, no note to sulphur. gap: clip time against the target (8.0 s for the 10 s clip in #2058; 3.7 "
        "s standing); each open cut with seconds per clip, measured or estimated; the gap left. ab-check: each bucket "
        "beside the earlier A/B of the same stage (task, saving per step); profiler overhead a bucket; a gap is "
        "reconciled or named. Hand-off: no_push: measurement and notes only."
    )
    if not any(f["title"] == title for f in d["followups"]):
        d["followups"].insert(0, {"title": title, "spec": spec, "kind": "work"})
    for p in (f"{PAIRS}/ex4-n107-i-s44", f"{PAIRS}/st1-n107-t-s42",
              "/home/smarton/fasth3/tt-metal/tt-project/t2058/final8390.py"):
        if p not in d["artifacts"]:
            d["artifacts"].append(p)
    d["metrics"]["cells_named"] = len(d["cells"])
    d["metrics"]["modes_measured_beside"] = "fl2va"

    tmp = path + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
    print("cells", len(d["cells"]), "message", len(d["message"]), "followups", len(d["followups"]))
    print(box)


if __name__ == "__main__":
    main(sys.argv[1])
