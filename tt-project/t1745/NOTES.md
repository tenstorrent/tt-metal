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

## State at 01:00 PST 12-13 (run 6850, after its 7th compaction)

Done: addendum (98ad2161411a), 13 Console clips, one encode, lines A/B/B3 on the encoded clips, B3 of our four
first+last rows, VBench of the 12 encoded Console clips (score1745b: 12 scored on yyz2-c31u02 in 546 s; logs
measures/vb-t1745-ttc-*.log), table script table1745.py (tested on the records present).
Running detached (run folder tt-project/state/runs/6850): chain1745 (bg pairs 6 of 15 at 00:56 PST, then stills,
lines-del, cam; ends with CHAIN-END in chain1745.log), pairs1745b (9 labelled pairs).
Pairs folder: the folder the spec names, /home/smarton/fasth3/private/console-compare/lines-1213, is a link onto
/mnt/MLPerf, which is 100% full (mkdir: No space left on device; first pairs job made 0 files). The pairs go to
/home/smarton/fasth3/private/console-lines-1213/ on /home. Say so in the note and the hand-off.
Update of 00:50 PST (order o706, message 5171) reached this task cut off after its point 2; its readable points are
tasks 1735 and 1736's; nothing changed here for it.

Preliminary readings (encoded once; D, E, C of most rows and the delivered-file readings still to come):
no picture row is level or better than Console on every line; Console's luma is very flat (B1 0.8, ends 0.3-0.7,
B3 0.4). LightX2V rows are better than Console on A and B2, worse on B1 (and B3 for first+last). Console misses
line A on both picture modes after the one encode step (start picture: text 0.19 at seed 44, mean 0.84 with seed 42
at 1.39; first+last: text 0.20 at seed 44, leaves 0.17).

Next step, exactly:
1. wait for CHAIN-END (ttp detach --check .../runs/6850/chain1745.rc) and pairs1745b.rc
2. look at stills/ttc-lx-*-s44.png, write tt-project/t1745/lineE1745.json (keys ttc-lx-ex4s-a, ttc-lx-ex4s-e,
   ttc-lx-mos-t, ttc-lx-ex4s-t; "" = nothing named)
3. python -I tt-project/t1745/table1745.py measures/table1745.md measures/table1745.json
4. put the section and a state line in /home/smarton/fasth3/private/best-timings/TABLE.md (task 1712 section, line 155 on)
5. ttp note "ROWS console lines: ...", touch /home/smarton/fasth3/data/console-lines/DONE, ttp obligation receipt o705
6. tp-commit, tp-commit --check, result.json (message = the answer for chat c3897f6; no_push)
