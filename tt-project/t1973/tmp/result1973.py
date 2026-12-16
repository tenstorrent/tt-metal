#!/usr/bin/env python3
"""Task 1973: write the hand-off (result.json) from the message draft and the recount lines.

  python3 result1973.py RUN_DIR
"""
import json, sys
from pathlib import Path

T = Path(__file__).resolve().parent.parent
P = "/home/smarton/fasth3/tt-metal/tt-project/t1973/"
D = "/home/smarton/fasth3/data/t1973/rows/"
recount = (T / "tmp/recount.txt").read_text().strip()
r = {
    "status": "done",
    "summary": (
        "Rows only; no code change to the tree, nothing changed at serving, no note to sulphur, no device job. "
        "Transcripts: all 18 hybrid voice clips of task #1966's job 033 say the full 11-word line and all hold sound the user did "
        "not write (17 with 1.8-4.1 s of speech-like filler, 1 that starts the line twice); Whisper medium writes 85 extra words on 12 of them. "
        "Plain twin: it adds words too (18 of 18 near twins, 117 words by Whisper medium on 15; task #1966's 6 exact plain twins at 4 forwards 6 of 6). "
        "Cause: the model fills the 10 s clip after a line of 3.8-5.0 s; it is not the voice reference, the step count, the file or a leak of the prompt or the sample "
        "(of 202 extra words 146 match nothing, 1 is a word of the sample). "
        "Stop options: nothing on the prompt side stops it on record; a host step that keeps only the stretches holding the line (cut1973.py) leaves the full line and no other "
        "word on 35 of 36 clips at 1.38 s a clip with Whisper base or 0.71 s with Whisper tiny, but leaves 2-4 s of lips moving in silence; a clip as long as the line and a longer line are being rendered by task #1966. "
        + recount
    ),
    "message": (T / "tmp/message.txt").read_text().strip(),
    "cells": ["transcripts", "plain-twin", "cause", "stop-options"],
    "no_push": "rows and notes only; no code change to the tree",
    "outcome": "kept",
    "artifacts": [
        P + "NOTES.md", P + "tmp/message.txt", P + "WORDS-times.txt", P + "cuttable1973.txt", P + "cuttable1973-tiny.txt",
        P + "reftable1973.txt", P + "readfolder1973.sh", P + "tmp/commands.txt", P + "cut1973.py", P + "seg1973.py", P + "words1973.py", P + "refwords1973.py", P + "reftable1973.py",
        D + "words-hv.jsonl", D + "words-p.jsonl", D + "seg-hv.jsonl", D + "seg-p.jsonl", D + "small.jsonl", D + "mouth.jsonl",
        D + "cut-base.jsonl", D + "cut-tiny.jsonl", D + "ref.jsonl",
    ],
    "metrics": json.loads((T / "tmp/metrics.json").read_text()),
    "tried": [
        {"title": "Prompt side (long, short, short + a sentence on sound, long without it)", "outcome": "rejected",
         "result": "extra sound in 36 of 36 clips on record; no prompt on record stops it"},
        {"title": "Mute outside the line: split at pauses, read each stretch with a small Whisper, keep the line (cut1973.py)", "outcome": "shelved",
         "result": "35 of 36 clips clean; 1.38 s a clip (base), 0.71 s (tiny); a proposal only, since it changes what users hear"},
        {"title": "Pause finder or speech detector alone", "outcome": "rejected",
         "result": "the filler is speech to both, and with the short prompt it comes before the line"},
        {"title": "Clip length matched to the line, or a line that fills the clip", "outcome": "shelved",
         "result": "untested here: task #1966 renders both candidates on blx04 (update of 07:37 PST); this task sent no device job"},
    ],
    "outside_writes": [
        "blx04 /home/smarton/fasth3/data/t1973 (copies of sound tracks, word rows): ledger #11065, undo `rm -rf /home/smarton/fasth3/data/t1973`, ends 12-19 06:54 PST; left in place",
        "yyz2-c31u02 /mnt/raid/smarton/fasth3-t1735/t1973 (tracks, rows, Whisper base and tiny from the public Systran repos, copies of task #1966's 30 tracks): "
        "ledger #11068, undo `ssh yyz2-c31u02 rm -rf /mnt/raid/smarton/fasth3-t1735/t1973`, expires in 2 days; left in place for the follow-up reads",
    ],
    "context_gaps": [
        "The spec named the plain twins as 'near' only by their job folders; that the pictures sit a few pixels off job 033's had to be read from task #1949's records.",
        "The spec did not say that task #1966's exact plain twins (job 051) would exist by the time of this hand-off; the 07:28 PST update named them.",
    ],
    "notes": [
        "Order o1033 (update of 07:05 PST) is for task #1971; it changed nothing in this task.",
        "Milestone card-file-plain-seeds-42-45-47 of o954 is task #1966's; this task recorded no receipt for it.",
        "Notes '(2 of 3)' and '(3 of 3)' carry 07:27 PST and 07:29 PST in their text but were posted at 07:23 PST; note 3's header split was corrected in the cause note of 07:24 PST.",
        "Update of 07:37 PST: the follow-up for a device test of the clip length and the longer line is dropped (task #1966 renders both); "
        "the command lines of the readers are in `commands` here, in the note 'COMMANDS readers' and in NOTES.md. "
        "For that the line became a parameter of the readers (LINE1973; the default is the 11-word line, and the tables of the 36 clips come out unchanged) and readfolder1973.sh was added.",
        "Order o954 (user msg #6623, sent with that update): it changed nothing else in this task; the recount note 'ROWS reference-sample words recount' was posted at 07:42 PST (its text carries 07:47 PST, a slip of my clock read).",
        "readfolder1973.sh was tested at 07:46 PST on 2 of this task's clips with Whisper tiny: rc 0, and its words, segment and cut rows equal the earlier rows of the same clips "
        "(/home/smarton/fasth3/data/t1973/rows/rf-test/). The scaled thresholds for a 22-word line are untested.",
        "No device job was started by this task; every read ran on yyz2-c31u02's host CPUs at nice 19 under the CPU lock.",
    ],
    "commands": (T / "tmp/commands.txt").read_text().strip(),
    "followups": json.loads((T / "tmp/followups.json").read_text()),
}
out = Path(sys.argv[1]) / "result.json"
out.write_text(json.dumps(r, indent=1))
print("wrote", out, "message chars", len(r["message"]), "summary chars", len(r["summary"]))
