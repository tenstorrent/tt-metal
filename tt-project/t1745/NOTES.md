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

## State at 00:50 PST 12-13 (after the 5th compaction)
Done: addendum (RULE-add-console-1213.txt, before any Console clip was opened); 13 Console clips in
/home/smarton/fasth3/data/console-lines/clips/ (1344x768, 243 frames, 24 fps: same as ours; the repeat of seed 44 has the
same sha256, so the seed is honoured; first+last accepted); records in measures/console-records.json; the one encode of
all 13 in enc/.
Running detached (run folder tt-project/state/runs/6850):
- chain1745 (chain1745.sh; markers measures/CHAIN-<step>.done; a rerun resumes): lines-enc, b3-ours, bg (15 pairs),
  stills, lines-del, cam. Ends with CHAIN-END in chain1745.log.
- score1745b: VBench of the 12 encoded clips (measures/vb.list, logs measures/vb-t1745-ttc-<token>.log, a `VB {json}` line
  each). The first try (score1745) ended rc 75: the route to yyz2-c21u08 dropped (ssh forward refused), 0 scored;
  restarted 00:49 PST when `fasth3-score-bean up` named yyz2-c31u02. If no route: line D stays open, said in the table.
Next: table1745.py (parse both sides, tolerances of the addendum) -> measures/table1745.md; look at stills (line E);
TABLE.md section in /home/smarton/fasth3/private/best-timings/TABLE.md (state line under line 155's heading, new
`###` sub-section); pairs1745.sh -> /home/smarton/fasth3/private/console-compare/lines-1213/; note `ROWS console lines:`;
DONE file /home/smarton/fasth3/data/console-lines/DONE; obligation o705 receipt; result.json (message for chat c3897f6).
