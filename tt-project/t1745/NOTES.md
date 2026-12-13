# Task 1745 notes (TT Console LightX2V scored with our rule lines)

State at 00:35 PST 12-13 (run 6850):
- Done: rule addendum `RULE-add-console-1213.txt` (commit 98ad2161411a), written before any Console clip.
- Console call: `POST /v1/video/jobs`, model `tenstorrent/minimax-h3-fl2va-lightx2v` (the name the chat's calls of
  12-05 were accepted with; `MiniMaxAI/MiniMax-H3-FL2VA-LightX2V` and the bare name answer 404 model_not_found; the
  13 refused records of the first try are in `/home/smarton/fasth3/data/console-lines/refused-0036/`).
- Running: detached `console1745b` (log and rc in tt-project/state/runs/6850/), 13 tokens, clips into
  `/home/smarton/fasth3/data/console-lines/clips/ttc-lx-<token>/` with `record.json`.
- Next: one encode step per clip (`enc/`), first.py, dark.py, B3, bgstab pairs, stills, VBench by
  `fasth3-score --list` (detached), table into /home/smarton/fasth3/private/best-timings/TABLE.md, pairs into
  /home/smarton/fasth3/private/console-compare/lines-1213/, note `ROWS console lines:`, DONE file, result.json.

## State at 00:47 PST 12-13 (after the 4th compaction)

- Console clips: all 13 saved (`console1745b`: "done 13 of 13"), each 1344x768, 243 frames, 24 fps, like our rows.
  `ttc-lx-ex4s-a-s44r2` has the sha256 of `ttc-lx-ex4s-a-s44` (ba3d425512b5...): the seed is honoured. The service
  took `last_image` (201) for first+last. Service's own run 16-18 s a clip, 19-21 s from submit to the final state
  as we saw it. Table of records: `records1745.py` -> `/home/smarton/fasth3/data/console-lines/measures/console-records.json`.
- Running detached: `chain1745` (`chain1745.sh`; log and rc in the run folder of run 6850; markers
  `measures/CHAIN-<step>.done`, steps enc, lines-enc, b3-ours, bg, stills, lines-del, cam; a rerun resumes).
- Next: when `CHAIN-enc.done` exists, start VBench: `ttp detach score1745 --idle-ok "waits on the scoring host" --
  tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/console-lines/measures/vb.list`
  (12 encoded clips, tags `t1745-ttc-<token>`, the three dimensions, logs `measures/vb-t1745-ttc-<token>.log`).
- Then `table1745.py`: both sides from the rule files (t1712 measures `{lx,hf,fl,em-a,em-b,mys}.rule.txt`,
  `lineD.json`, `bg-*.jsonl`, `ours.b3.txt`; Console `console-enc.rule.txt`, `console-enc.b3.txt`, `bg-*.jsonl`,
  `vb-*.log`), the addendum's tolerances, the two columns per row; section into
  `/home/smarton/fasth3/private/best-timings/TABLE.md`; pairs into
  `/home/smarton/fasth3/private/console-compare/lines-1213/`; note `ROWS console lines:`; then the DONE file.
