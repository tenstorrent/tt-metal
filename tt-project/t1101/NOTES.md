# Task 1101: shortened two-pass recipe for stream clips (state for the next run)

Times are PST, 2026-12-01. Nothing here goes to ltx-rt (`no_push`): a measure and a look only.

## Where things are

- Rule, written 08:49 PST before any clip was opened, never changed: `/home/smarton/fasth3/private/fine-noise/two-pass-short/RULE.txt`
  (sha256 2f8b2382...e62d). Table: `TABLE.txt` beside it (rewritten by `m1101.py table`).
- Data: `/home/smarton/fasth3/data/t1101/` (`out/ad0eadcc6592-v1tm025/` latents and clips, `exports/`, `measures/`, `measures/stills/`).
- Drivers (tracked): `chain1101.sh` (device jobs through `blx04-submit.sh` and `chain_job`), `run1101.sh`, `drive_t1101.py`,
  `cpu1101.sh` (host worker under `fasth3-cpu`), `plain1101.py`, `m1101.py` (measures, table, page).
- Sections the table reads: `controls`, `sources`, `modelcard`, `page`, `decisions`, `gap` (`*.section.txt`); `look.section.txt` and
  `look.json` are NOT written yet (the table says 'the look is in' as soon as `look.json` exists: write it only when the whole look is in).

## Jobs (blx04 broker, preemptable, 600 s)

- job 928, group p1: 08:46-08:49 PST, exit 0: the 8 first-pass latents.
- job 932, group b: 08:57-09:02 PST, exit 0: the 14 plain (bicubic) second passes.
- job l (the third and last job): submitted by the chain `chain1101c` once 8 `up-l-*` files exist (expected about 10:03 PST).
  Its id and times go into `decisions.section.txt` in place of `LEARNED_JOB`.
- The chain died once after job 928 (08:54 PST, a marker read in a pipe under `pipefail`); fixed and relaunched as `chain1101c`
  at 08:55 PST (commit 7c70da8741ab). No job lost or run twice.
- Detached in run 3989: `chain1101c` and `cpu1101c` (rc files `tt-project/state/runs/3989/<name>.rc`). The worker ends by itself
  when the chain has ended and nothing is left (`cpu1101.done`, `measures/all.done`).

## Result so far (plain upscale, 14 clips; report 2 sent 09:28 PST)

No plain arm keeps the fix: all 7 steady the hedgehog (whole frame 0.010-0.025 against the anchor's 0.023 at 1344x768 and 0.025 at
1024x768) and all 7 leave the alley over one pass all dense (dddd) on the whole frame. Only P4-736-S2-plain fits a stream clip
(8.52 s against 9.3 s); P4-896-S2 9.46 s; P4-640-S2 7.12 s against 7. Numbers: `measures/measures.jsonl`, TABLE.txt.

Look by AI on stills (09:35 PST, `look.plain.draft.json`): no plain arm is softer; the hedgehog's fur is harder and darker than the
anchor's; 6 of 7 show ghost double contours (strongest at P4-736, a ring under the feet at 640x480); P4-896-S2-plain was clean on
the three crops. No tile seam, no ghost frame.

Ghost outline (alley), plain clips and controls, by AI on stills (09:42 PST, in `look.plain.draft.json` as `ghost`, `ghost_frame`,
`ghost_note`): seen in all 7 plain clips (strong at P4-896-S3, P4-736-S3, P4-640-S3; faint at P4-896-S2: only a second edge on the
letterbox and above the door frame at frame 200) and, faint, in the existing bicubic 8 + 3 clip (`ctl-1344x768-b83`); not seen in
the dense anchors, dddd, the learned 8 + 3 clip or the 1024x768 controls. The learned clips are not looked at yet.

## Orders taken after the spec

- 09:06 PST: keep both upscale kinds; give the detail line for every clip; say for each plain clip whether it is 'harsher' than the
  learned clip of the same first pass on stills; one still pair a scene in the page folder; no device port of the upscaler here.
- 09:15 PST: host upscales in the order P4-736, P4-640, P4-896, P8-640 (hedgehog then alley); report 2l as the first learned
  numbers exist (the worker sends `report2l.txt` itself); the 'under dddd on both' column; bicubic beside learned in the page folder.
- 09:31 PST: check every alley clip, plain and learned, at frames 120-200 for the pale ghost outline task 1102 found (door frame,
  seated woman, letterbox, scooter mirror); table column 'ghost outline (alley)'; one still pair in the page folder where it is
  seen; a clip where it is seen is not a servable arm ('no artifact'). In `m1101.py` since commit f26542398da5:
  `measures/stills/halo-<size>-<ctl|b|l>.f{120,140,160,180,200}.jpg` (whole frames at half size) and
  `ghost-<size>-<arm id>.f{160,200}.jpg` (anchor left, arm right, full size). In `look.json`: `"ghost": true|false` for every arm
  id and for the controls (`ctl-<size>-<kind>`), `"ghost_frame": 160|200` for the page's pair.

## How the reports reach the user

`ttp notify` writes to the calling run's folder and the daemon sends it when that run ends. The host worker `cpu1101c` belongs to
run 3989, so its own send of `report2l.txt` after that run ended is not relied on (`report2l.posted` then only says the worker
called notify). A live run sends it: `bash tt-project/t1101/send2l.sh` (checks the length, notifies, writes `report2l.sent`, notes).
Plan: wake 1 (light) once `wait2l.sh` passes: run `send2l.sh`, then hand off `waiting` again, `wake_tier` standard, `retry_when`
`/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/3989/cpu1101c.rc`.
Wake 2 (standard) after the worker ended: the steps below. If `report2l.sent` is missing then, run `send2l.sh` first.

## Next steps (after job l and the last measures)

1. `report2l.sent` must exist (see above); if only `report2l.draft.txt` was left, trim it under 800 characters and run `send2l.sh`.
2. Look at the learned stills: `look-<size>-l-<scene>.f*.jpg`, `sheets-<size>-l-*`, `cmp-<size>-<scene>.f*.jpg` (plain beside learned:
   the 'harsher' call), `halo-<size>-{ctl,b,l}.f*.jpg` (ghost outline, every alley clip).
3. Write `look.json` (the plain draft, which already holds the plain clips' and controls' `ghost` calls, + the learned arms with
   `softer`, `artifact`, `ghost`, `ghost_frame` + `harsher` for each plain arm) and `look.section.txt` (the look is by AI on stills).
4. Put job l's id and times in `decisions.section.txt` (`LEARNED_JOB`).
5. From a scratch folder: `python m1101.py page` (table, for-the-page/, index.html). Check TABLE.txt carries every required line.
6. Report 3 (`ttp notify --severity normal`, under 800 characters), `ttp note` the verdict, `ttp obligation progress o379` (due
   before 11:28 PST) and `ttp obligation receipt o379` once the page folder is checked.
7. Remove `exports/*.qp0.mp4`, scratch and `__pycache__`; data folder under 15 G; commit records with tp-commit; `tp-commit --check`.
