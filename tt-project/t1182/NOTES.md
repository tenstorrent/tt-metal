# Task #1182: ErosMax low-step file, text scene forward 1: ComfyUI on the device's text rows (CPU only)

Order o423 (message id 2377, item 1). No device job, no code change under models/, no push.

## State (run 4327, 2026-12-02 17:55 PST): finished

Answer: the blocks, not the text encode. Result files: section "CHECKED BY TASK #1182" of
`/home/smarton/fasth3/private/turbo-sampler/DIFF.txt` (lines 596-713), cell 4 of `CELLS.txt`, the last block of
`TABLE.txt`; full tables in `reference/blocks-f1-c4-devtext.txt`, `blocks-f1-c4-devtext-features.txt`,
`end-f1-c4-devtext.txt` there. Copies with their .json here (`blocks-devtext*.txt*`, `end-devtext.txt*`,
`done-devtext.json`, `run-devtext.log`, `layout-devtext.json`, `blocks-devtext.jsonl`).

- Run 4316: steps 0 and 1. `chain1182` (ComfyUI forward 1 with the device's 270 text rows of blx04 job 289 put in at
  the entry of block 1; 17:20 to 17:38 PST, 940 s for the forward; then `cmp1182.py` and `feat1182.py`) ended rc 0.
- Run 4327: step 2 read, `end1182.py` (the clean estimates, device against this run), `mk1182.py` (the tables for the
  result files and the change against task #1176), steps 3 and 4.

## The two answers

(a) What the device's text rows alone cost in fp32, clean estimates of forward 1 (PCC, rel err):

| pair | audio | video |
| --- | --- | --- |
| device against ComfyUI, each on its own text rows (job 289) | 0.9577126, 0.3054 | 0.9940306, 0.1093 |
| ComfyUI on the device's text rows against ComfyUI's saved x0-0 | 0.9972934, 0.0741 | 0.9983599, 0.0570 |
| device against ComfyUI on the device's text rows (equal text rows) | 0.9474126, 0.3368 | 0.9948878, 0.1011 |

(b) Device rows against this run's rows. Gate passed: audio 0.9999928, video 0.9999929, text 1.0000000.
First block under 0.9999 / 0.999 / 0.99: audio plain 31 / 33 / 38, video plain 1 / 26 / 33; per feature audio
1 / 4 / 34, video 1 / 3 / 31. The same numbers as task #1176 (each side on its own text rows). After block 50:
audio 0.996930 plain, 0.899419 per feature; video 0.985624, 0.941134. No single block breaks.

## Not checked

The error each block adds on its own; the output head on its own; which operation in the blocks; base H3 on the same
table; which part of the device's text encode differs; forwards 2 to 8; a second seed, scene or size; the four on.
Nobody listened to or looked at a clip: first-pass numbers only.

## Removed (step 4)

`/home/smarton/fasth3/data/t1176` (2.7 G: job 289's device rows, ComfyUI's in.npy) and
`/home/smarton/fasth3/data/t1182` (4.4 G: this run's ComfyUI rows), after an `ls` of each and a grep showing only
tt-project/t1176 and tt-project/t1182 name them (task #1147's spec names t1176 only as needed by this task). Ledger
entries 7026 and 7040 on blx04 closed. `/home/smarton/fasth3/data/t1125/ref/text-c4` untouched (82 files).
The rows come back with one device job like job 289 (`tt-project/t1176/run1176.sh`, 108 s; task #1176 found two runs
bit-equal) and about 18 CPU-minutes of `run1182cpu.sh`.

## Proposed, not started

1. The error of each block on its own: ComfyUI's block N on the device's rows that enter block N, against the
   device's rows after block N (one device job to re-make the rows, then CPU only).
2. The same job and table for base H3 against its CPU reference: the device's arithmetic in general, or particular
   to the ErosMax file?
No device arm with an fp32 or CPU text encode is proposed as the fix of the audio gap: by (a) it would move the audio
by about rel err 0.074 and leave the gap open.
