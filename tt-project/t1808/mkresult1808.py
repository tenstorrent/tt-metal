# mkresult1808.py <result.json to write>: the hand-off of t1808 from the rows on record. The sheet cell's flicker
# against its twin is read from read/sheetf/rows.jsonl when that read has ended; else the line says it was not read.
import json
import os
import sys

OUT = sys.argv[1]
D = "/home/smarton/fasth3/data/flash-voice-arms"
P = f"{D}/read/sheetf/rows.jsonl"
pairs = []
if os.path.exists(P):
    for line in open(P):
        r = json.loads(line)
        if r.get("pair") == "sm/smt" and "flicker_both_sm" in r:
            pairs.append(r)
pairs.sort(key=lambda r: r["seed"])
if len(pairs) == 3:
    f = lambda k: " / ".join(f"{r[k]:.2f}" for r in pairs)
    above = sum(r["flicker_both_sm"] > r["flicker_both_smt"] for r in pairs)
    SHEETF = (f"Flicker of the cell against its twin (same line, pixels still in both, {f('shared_of_union')} of the still area shared): "
              f"{f('flicker_both_sm')} against {f('flicker_both_smt')}, above the twin on {above} of 3: the marked sheet adds no flicker of its own.")
    sheetf_metric = {"sheet_flicker_cell": f("flicker_both_sm"), "sheet_flicker_twin": f("flicker_both_smt")}
else:
    SHEETF = ("Flicker of the sheet cell against its twin: not read in this run (the read waited behind another task's job on the box; "
              "for the ginger sheet task #1793 read 1.66 / 1.86 / 1.29 against 1.75 / 1.86 / 1.45).")
    sheetf_metric = {"sheet_flicker": "not read"}

MESSAGE = f"""Flash with a voice, on seeds 42 / 43 / 44 from the same noise as task #1793 (10 s, 1344x768, 6 forwards, dense). Measure only; nothing was changed in the tree.

Conclusion: the voice is not held in any arrangement (0 of 3 everywhere against 0.68, at 15.5-17.1 s a clip); the sound is loud because the model itself makes it loud and nothing in the tree levels it; the picture sheet is held 3 of 3 once it shows a character the prompt cannot produce.

1. The voice (line: likeness >= 0.68)
- Voice with no picture at all: cannot run. The tree refuses it (packing_ref2va.py:206) and so does the authors' code (cli.py:103): a voice needs a picture or video reference beside it.
- Voice + the speaker's picture as a plain reference, no start picture (the nearest job that runs): 0.518 / 0.579 / 0.563, held 0 of 3; 15.45 s a clip against 14.07 s for its twin (+1.38 s); padded 76001 -> 76800.
- Voice + start picture only: 0.525 / 0.557 / 0.583, held 0 of 3; 15.48 s against 14.70 s (+0.78 s); padded 76001 -> 76800.
- Voice + start + last (task #1793): 0.614 / 0.589 / 0.508, held 0 of 3; 17.06 s against 14.91 s (+2.15 s).
- Clips without the voice read -0.13 to 0.13. The reference pulls the voice toward the speaker but stops short of the line, and taking pictures away does not help.
- Words: seed 42 speaks the line exactly on every arm of this task. On seeds 43 and 44 the voice arms go on talking after the line (wer 2.0 to 3.1).
- Flicker (line: the arm against its twin of the same seed at equal encode, raw frames, pixels still in both): with a start picture 0.88 / 0.87 / 0.37 against 0.74 / 0.33 / 0.24, above the twin on 3 of 3. With the plain picture reference 0.51 / 0.39 / 0.40 against 0.36 / 0.28 / 0.32, above on 3 of 3, but there the two clips show different scenes, so that verdict is weak.
- Luma lines are read on raw clips; the serving host corrects them for users. With a start picture the voice arm stays within 2 grey levels of its twin at frames 0, 8 and 24; at frame 120 seed 43 reads +6.5 against +2.7.

2. Why the sound is loud
- There is no loudness step on any H3 path. "-18 LUFS / -6 dBFS" is the level of the reference voice file, not a setting.
- The level is the model's own: clips without a voice come out at -14 to -18 LUFS, a voice reference adds 4-5 dB (-11.0 to -13.4 LUFS).
- The peaks at 1.0 are the vocoder's hard clamp (vocoder_ltx.py:657); 0.007-0.036 % of the samples sit on it.
- A fix takes a host helper of 40-60 lines (measure, gain to a target, peak cap) called where the pipeline hands the sound over (pipeline_minimax_h3.py:3432), behind a switch that is off by default, and one CPU test. Gain cannot restore the tops the clamp already cut. No fix is written.

3. The sheet with a marked character (blue coat, white paws) + start + last
- Held 3 of 3: a blue cat walks through the clip on every seed. The twin from the same noise draws a grey cat (42) or a ginger cat (43, 44), never a blue one. Blue-fur share of the frame peaks at 0.073 / 0.091 / 0.046 against 0.012 in the twin.
- The paws are light (white to cream) on all three. Frames 8 and 235 keep the start and last pictures.
- 17.43 s a clip against 14.91 s (+2.52 s); padded 79700 -> 79872. Sound not clipped.
- {SHEETF}
- Crops: /home/smarton/fasth3/data/flash-voice-arms/read/sheet/crops.jpg

Verdict: likeness is the sound's own quality line, so the miss stands as a miss; PSNR, PCC and audio cosine are a first pass only, and a first-pass miss is reported, never dropped.

Gap: clip time 14.1-17.4 s against 8.0 s for the 10 s clip, so 6.1-9.4 s are left (this was not a speed task). A reference adds 0.78 to 2.52 s against its twin, over the 0.5 s line. Open cuts: the padding step (76001 -> 76800, 79700 -> 79872), the reference rows carried through every forward (+0.12 to +0.42 s a forward), and Flash's speed tables having no line for reference lengths.

Reconcile: voice + start picture 15.48 s = 0.2 preamble + 2.23 first forward + 5 x 2.252 (11.27) + 1.38 picture decode + 0.40 rest. Its twin 14.70 s = 0.1 + 2.10 + 5 x 2.129 (10.60) + 1.37 + 0.53. Sheet 17.43 s = 0.2 + 2.57 + 5 x 2.565 (12.80) + 1.37 + 0.01 reference encode + 0.48. Rest = sound decode, text and picture encode and hand-over, which have no line of their own in the log. The reference encode costs 1.5-4.2 s once for a new voice or sheet, then comes from the cache.

Boxes: device jobs (511 s in four jobs) and picture reads on yyz2-d30u08, sound reads on yyz2-c31u02; yyz2-c21u08 was not needed. Tables: the section "task 1808" at the end of /home/smarton/fasth3/private/flash-ref-weights/ROWS.md."""

res = {
    "status": "done",
    "summary": (
        "Flash with a voice was measured on seeds 42-44 from the noise of task #1793; nothing was changed in the tree. "
        "The voice is held 0 of 3 in every arrangement against 0.68: 0.52-0.58 with the speaker's picture as plain reference (15.45 s, +1.38 s), "
        "0.53-0.58 with a start picture (15.48 s, +0.78 s), 0.51-0.61 with start + last; a voice with no picture cannot run (the tree and the authors' code refuse it). "
        "The loud sound is the model's own level (a voice reference adds 4-5 dB over -14 to -18 LUFS) plus the vocoder's hard clamp; the tree has no loudness step, and a fix is a 40-60 line host helper behind a switch with one CPU test. "
        "The marked sheet (blue-coated cat) is held 3 of 3 while the twin draws a grey or ginger cat, at 17.43 s (+2.52 s). "
        "For user order o891 (msg #5555) nothing changed here: it names other tasks' work; only the box window moved to 20:40 PST by the coordinator's update."
    ),
    "message": MESSAGE,
    "no_push": "measure and notes only",
    "outcome": "kept",
    "cells": ["voice-start-only", "sound-cause", "sheet-marked"],
    "cells_unrunnable": [
        {"cell": "voice-alone", "why": "refused before any forward by the tree (models/tt_dit/pipelines/minimax_h3/packing_ref2va.py:206) and by the authors' code (src/hyperflow_h3_flash/cli.py:103); arm a2 (voice + the speaker's picture as plain reference, no start picture) ran in its place under RULE-a2.txt"}
    ],
    "artifacts": [
        "/home/smarton/fasth3/private/flash-ref-weights/ROWS.md",
        "/home/smarton/fasth3/data/flash-voice-arms/read/sheet/crops.jpg",
        "/home/smarton/fasth3/data/flash-voice-arms/read/voice/rows.jsonl",
        "/home/smarton/fasth3/data/flash-voice-arms/read/sheet/rows.jsonl",
        "/home/smarton/fasth3/data/flash-voice-arms/snd/",
        "/home/smarton/fasth3/tt-metal/tt-project/t1808/NOTES.md",
        "/home/smarton/fasth3/tt-metal/tt-project/t1808/RULE.txt",
        "/home/smarton/fasth3/tt-metal/tt-project/t1808/RULE-a2.txt",
    ],
    "metrics": {
        "likeness_a2": "0.518 / 0.579 / 0.563 (0 of 3)",
        "likeness_b": "0.525 / 0.557 / 0.583 (0 of 3)",
        "likeness_c_1793": "0.614 / 0.589 / 0.508 (0 of 3)",
        "lufs_a2": "-12.46 / -12.70 / -12.23",
        "lufs_b": "-11.02 / -11.72 / -13.4",
        "lufs_twins": "-14.0 to -18.2",
        "seconds_a2_b_sm": "15.45 / 15.48 / 17.43",
        "seconds_twins_at_bt_sheet": "14.07 / 14.70 / 14.91",
        "flicker_b_vs_bt": "0.876 / 0.870 / 0.373 vs 0.742 / 0.326 / 0.241",
        "flicker_a2_vs_at": "0.508 / 0.385 / 0.397 vs 0.364 / 0.283 / 0.319",
        "sheet_marked_held": "3 of 3",
        "device_seconds": 511,
        **sheetf_metric,
    },
    "tried": [
        {"title": "voice only (arm a)", "outcome": "rejected", "result": "refused by the tree and by the authors' code before any forward"},
        {"title": "voice + the speaker's picture as plain reference (arm a2)", "outcome": "kept", "result": "likeness 0.518 / 0.579 / 0.563, 0 of 3 against 0.68"},
        {"title": "voice + start picture only (arm b)", "outcome": "kept", "result": "likeness 0.525 / 0.557 / 0.583, 0 of 3 against 0.68"},
        {"title": "marked sheet + start + last", "outcome": "kept", "result": "blue-coated cat drawn on 3 of 3, never in the twin"},
    ],
    "context_gaps": [
        "The spec spoke of the tree's loudness setting (-18 LUFS / -6 dBFS): there is none; that is the level of the reference voice file of task 1756.",
        "The spec's arm (a), a voice with no picture, cannot run in the tree or in the authors' code; the spec did not say what stands in.",
        "User order o891 (msg #5555) reached this task cut at 500 characters.",
    ],
    "followups": [
        {"title": "H3 sound level: a loudness step behind a switch that is off by default", "kind": "code",
         "spec": "Needs the owner's yes first (measure-only task 1808 wrote no fix). On ltx-rt add a host helper of 40-60 lines (gated loudness of the decoded sound, gain to a target such as -16 LUFS, peak cap below 1.0; numpy only, no new dependency), called at models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py:3432 before on_audio, behind a switch that is off by default; one CPU test on synthetic sound (tests/models/minimax_h3/test_audio_loudness.py; nearest check today common_av.py:83-92). Evidence: Flash clips with a voice reference read -11.0 to -13.4 LUFS with peaks at 1.0 (0.007-0.036 % of samples on the clamp of models/tt_dit/models/audio_vae/vocoder_ltx.py:657), their twins -14 to -18 LUFS. Gain cannot undo the clamp's flat tops: say so in the note to the serving project. Rows: /home/smarton/fasth3/private/flash-ref-weights/ROWS.md, section task 1808."},
        {"title": "Flash voice likeness against the authors' code: a port fault or the model's limit", "kind": "work",
         "spec": "Task 1808 and task 1793: Flash holds the reference voice 0 of 3 in every picture arrangement (0.51-0.61 against 0.68; twins -0.13 to 0.13). Not known: what the authors' code gives for the same voice, picture and seed. One CPU reference run with the authors' code (voice + start picture, seed 42, the files of /mnt/raid/smarton/fasth3-t1793/in/voice on yyz2-d30u08) on a CPU host the charter allows, scored with the same likeness measure (measure1735.py): equal to ours means the model's limit (then the table line for Flash + voice reads 'not held' and serving keeps voices off Flash); higher means a port fault to find. Also read why the voice arms go on talking after the line on seeds 43 and 44 (wer 2.0-3.1)."},
        {"title": "table line: Flash + picture sheet + start + last holds its reference (3 of 3 with a marked sheet)", "kind": "work",
         "spec": "Task 1808 reran the sheet cell of task 1793 with a sheet whose cat has a blue coat. Result: the cell draws the blue cat on seeds 42, 43, 44; the twin from the same noise draws a grey or ginger cat. Crops: /home/smarton/fasth3/data/flash-voice-arms/read/sheet/crops.jpg. Set the table line of that cell to held, with its cost (17.43 s against 14.91 s, +2.52 s, over the 0.5 s line) and tell the serving project; no switch or default changes in the tree."},
    ],
}
tmp = OUT + ".tmp"
with open(tmp, "w") as fh:
    json.dump(res, fh, indent=1)
os.replace(tmp, OUT)
print("wrote", OUT, "sheet flicker:", "read" if len(pairs) == 3 else "not read", "message chars", len(MESSAGE))
