# Task #1220 notes (fold of task #1205's and task #1216's chain rows into the #1215 report; settle the pick)

State at 04:10 PST 2026-12-03. CPU only: no render, no blx04 submit, no request to a serving box, no tree change.

## Where things are
- Report: `/home/smarton/fasth3/private/lx-chain-runaway/REPORT.md` (lines P, T, S, W; the 03:17 PST version is kept as
  `REPORT-1220-0317.md`), state in `STATE.txt`, the rule in `RULE.txt` (task #1215's, unchanged) and `RULE-TONE.txt` (clause g, my
  reading of the coordinator's 03:21 PST tone order, written 03:36 PST before any mlev085, m or lev085 clip existed: do not change).
- Rows on the chat's scale (as served clip 1 = 1.40; D = variance of the 4-neighbour Laplacian of a clip's last frame at 672x384 grey
  on the served mp4, as a share of the first picture's): `t1205/chatscale.txt`, `t1205/rows.json`, tone `t1205/tone.txt`,
  `t1205/tone.json`, flicker `t1205/flick.txt`, the frames around each join `dip.txt`, HyperFlow `t1216-stat.txt`, `t1216-flick.txt`.
- Task #1205's own scale reads 1.16-1.20 x the chat's (mlev085 clip 1: 1.72 own = 1.45 chat).

## The pick (settled 04:02 PST on blx04 rows)
Task #1205's arm mlev085: each fed-back frame gets its luma mean, spread and saturation matched to the stream's first picture, then its
detail levelled to 0.85 of the first picture's; only the picture that conditions the model is treated, the frame-0 pin stays the picture
as the client sent it. 8 clips on blx04: D 1.45 1.28 1.18 1.34 1.35 1.38 1.39 1.48, spread 53.9 -> 54.4, saturation 100 -> 99.
Each half alone fails (level alone: 1.68 at clip 8 and the tone climbs; match alone: 1.45 -> 4.68). Softened start frame, strength,
8 forwards and shift do not hold. HyperFlow 8 does not run away by the rule (D_4/D_1 1.25) but is not level (x1.70 by clip 8, 23
grey levels darker). Evidence is one picture (ex4), one seed list (44-51), 8 clips, one render of each arm.

## How to fold again (when task #1205 has more clips)
From the project root, detached only (the fold takes over 2 minutes):
`ttp detach refoldN -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1220/refold.sh`
then `python3 -I tt-project/t1220/rows1220.py` prints the report's blx04 table rows and RULE.txt clause rows.
- `fold1220.py`: copies each clip's client export (task #1205's `out/lxhc/` and `tmp/chainmeas/`), measures D (last, middle, first 25
  frames), grey and join on the chat's scale. `tone1220.py`: luma mean, spread, saturation, shares under 24 and over 232
  (recipe of task #1211's hf_stills.py). `batch1220.sh`: flicker rows. `dip1220.py`: D of the frames around each join.
- Stills: `armsheet1220.sh` (sheets/t1205-match-crops.jpg, t1205-match-whole.jpg), `softsheet1220.sh` (sheets/t1205-soft-crops.jpg),
  `join1220.sh` (sheets/join78-crop.jpg), `rampsheet1220.sh` (sheets/ramp-reencoded-crops.jpg).
- The report itself: `python3 -I tt-project/t1220/fill2.py [template] [output]` fills the template
  `/home/smarton/fasth3/private/lx-chain-runaway/REPORT.new.md` from rows.json, tone.json, flick.txt, `hf1216.row` (task #1216's row) and
  `look.json` (the hand-written look and limits texts) beside it; give an output path outside the tree, read it, then copy it over REPORT.md.
- `probe1220.sh KEPT BOUND`: exit 0 once task #1205's kept-clip count passes KEPT or the time passes BOUND.

## Wording to keep right
- Task #1205's and task #1216's chains feed back the frame as a client gets it (frame-0 pin, x264 veryfast crf 17, last frame
  decoded). The lossless frames are kept only for measuring. "Lossless frames fed back" is wrong.
- Levelling and matching were applied only to what conditions the model (pin as sent). The other variant (the client treats its own
  upload, so the pin shows the treated picture) steps at each join: 2.40-3.04 for level 0.85 on the front door, 3.2-4.7 for mlev085 in
  task #1205's own measure, against the limit 2.01.
- The ramp row is re-encoded on the CPU from front-door frames, never rendered or streamed.

## Not done here
- No proposal to sulphur from this task: it is folded into task #1205's remedy note (coordinator, 03:21 PST).
- Milestone in-hand-0300 of obligation o469 (a chat message by 03:00 PST) cannot be checked from a worker run: no receipt filed for it.
- Commit a65b5086414c (this task's first) lacks the Co-Authored-By trailer; not amended (the root's HEAD is never rewritten).
