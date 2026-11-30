# t1060 notes (row 2: tt-metal main against ltx-rt)

State at 14:20 PST 2026-11-30 (run 3850). Read this first; do not redo finished work.

## Done
- main a98a1131f38ff0f681043e9516672fe3f5332eb7 built in `tt-project/worktrees/t1060-main` (rc 0, 13:38 PST).
  Cell `main-can-run` noted 13:20 PST.
- Rule: `RULE.txt` (c27d08860147) + addendum of 14:08 PST (907e586f34bb), both before any main clip.
- CPU post step `post1060.py` tested on stand-in clips (row 1's hf-served-sol posing as main: test only,
  never report those numbers), `post1060.ready` set, committed in 907e586f34bb.
- blx04 job 713 (hf.1, weights job): exit 7 at 14:11 PST as designed. HyperFlow transformer leaf whole in
  one job (534 tensors, 66,664,931,968 bytes; state 188 s, convert 321 s, save 127 s), cache_dict.json
  present, device closed clean. Stopped: "OutOfTime: text_encoder: 52 s left, its conversion takes about 350 s".

## Running
- Chain `chain1060` (detached from run 3850, pid 1414776): `tt-project/t1060/chain1060.sh`.
  State `chain1060.state`, lines `chain1060.results` (PST), log `chain1060.log`; detach log and rc in
  `tt-project/state/runs/3850/chain1060.log|.rc`.
- hf.2 = blx04 job 720, submitted 14:14 PST (text encoder, other leaves, `weights.ready`, then the render).
  Exit 7 = out of time, the chain resubmits (up to 10 jobs a model). Exit 0 = both clips on disk.
- After a model's clips: `post1060.py <label>` runs from the chain under `fasth3-cpu`, log
  `chain1060.post-<label>.log`; each `NOTE: ` line goes out as a `ttp note`; marker `chain1060.<label>.posted`.
- Then the same for `lx` (LightX2V 4 steps). The chain exits 0 on a model failure too (it notes
  `result: <cell>: no clips yet ...` first): look at `<out>/batch/run.last.log` before anything else.

## Next step (when `chain1060.hf.posted` exists or the chain's rc exists)
1. `tail tt-project/t1060/chain1060.results`; read `chain1060.post-hf.log` and
   `/home/smarton/fasth3/private/fine-noise/row2-main/ROW2.txt`.
2. A fur window not placed (match score under 0.6): look at `row2-main/stills/<name>-f100-grid.png`, then
   `python -I post1060.py place <clip> <fur x> <fur y> <edge x> <edge y>` and rerun
   `tt-project/harness/bin/fasth3-cpu <python> -I tt-project/t1060/post1060.py hf`; send the corrected notes.
3. Look at the sheets `row2-main/sheets/hf-s4[23]-{fur,edge}.png` (an AI look, said so).
4. Write the per-model conclusion (same, weaker, absent; ltx-rt's changes or upstream) as a dated section
   in `ROW2-head.txt`, then `post1060.py tables`.
5. `ttp obligation progress o278 "<evidence>"`; once both models are in and checked,
   `ttp obligation receipt o278 "<evidence>"`.
6. LightX2V: if row 1 (#1059) has no lx clips when main's are scored, the verdict stays open against
   ltx-rt; render the ltx-rt side with #1059's driver only if #1059 will not.
7. Commit runtime files with `tp-commit` (message with the Co-Authored-By trailer); `tp-commit --check` clean.

## Reference (seed 42)
- Chili: T 0.447, fur F/A 2.13 / 3.27. ltx-rt HyperFlow at lossless (row 1): exact-dense T 0.267,
  fur 2.88 / 5.81; served-dense T 0.247, fur 2.66 / 5.51; served-default T 0.250, fur 1.90 / 4.11.
- ABSENT rule fires if main's seed-42 T <= 0.447 and fur F <= 2.13 while ltx-rt is above on one of them.
