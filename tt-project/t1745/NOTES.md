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
