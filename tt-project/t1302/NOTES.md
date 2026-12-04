# Task 1302 notes (one file; read alone after a compact)

Times PST, 2026-12-04.

## Done
- Step 1: clean-up commit f08d45a1ebf12d3838515acd790ec42a60e6e1cf on branch ttp/t1302-two-pass-shapes-cleanup-stale-comment-re
  (parent 915bba64fe7a = origin/ltx-rt at 02:00). 3 files, +58 -49. Committed with SKIP=check-models-do-not-import-tests
  (that hook fails on an LTX line that is on ltx-rt already, models/tt_dit/tools/diffvae_bench.py:756; LTX is stopped).
  Four notes: (a) stale comment: done; (b) refine dropped by what the low-res stage decided (5th return value), not by
  re-reading the request: done; (c) FRAME_AXIS in latent_upscaler_minimax_h3.py: done at lines 84 and 88, the slice/expand
  at line 88 still positional (ponytail nit, left out); (d) two test leftovers: done.
- Step 2: host tests 683 passed, 3 skipped (173.75 s; $TTP_RUN_DIR/out/clip-2.log); ttp checks --target origin/ltx-rt:
  4 checks passed on f08d45a1ebf1; ponytail.json verdict pass on that head; ttp slop: no finding.
  Reproduce-first: new test fails on base pipeline file (assert [4, 3] == [4]), passes on the head.
- Rule line written before any clip: /home/smarton/fasth3/private/two-pass-shapes/RULE-MYSTIC10.txt
  sha256 c0f5612e0090f4a84877536dc0f62e0055307edf43ef16de2169c2dd241eed9a (RULE-SHAPES.txt untouched, 3448eefafb49...).
- Data folder /home/smarton/fasth3/data/t1302 (ledger #7263, ends 12-11): tree-f08d45a1ebf1, dit_cache and jit reflink copies
  of t1253's, cases.json, frames. Job scripts in tt-project/t1302 (tp-commit 708b2cb5bfdd): prep1302.sh, run1302.sh,
  chain1302.sh, blx04-submit.sh. Driver: t1253/drive_t1253.py unchanged (sha256 ffe141503d6e...).
- Housekeeping: ledger 6475 and 6541 renewed to 2026-12-10 00:00 PST (hand-off line SC-H).

## Device job
- Chain m10 started 02:26 (ttp detach chain1302, rc file $TTP_RUN_DIR of run 4727: chain1302.rc; chain files
  tt-project/t1302/m10.{state,log,results,ran,done}). blx04 job 615 submitted 02:26:48, place 1 behind job 614
  (ltx-host, preemptable 25 min, began 02:24:56). LINE note sent 02:26:48.
- Plan: ex4s-10-1344x768-f8-eu-s44-w, ...-eu-s44, ...-2p-s44-w, ...-2p-s44 (label v1tm025). Clips land in
  /home/smarton/fasth3/data/t1302/out/v1tm025/ (<name>.yuv, .aud.npy, .json, renders.jsonl, done|stopped).
- m10.done holds the chain's rc: 0 = plan kept. Exit 7 of a job = part kept, the chain submits one more (cap 2 jobs).

- Job 615 began 02:31:25 PST (job 614 ended early).
- post1302 started 02:31 (ttp detach post1302, rc file post1302.rc in run 4727's folder; ledger #7264 for the result
  files): waits for m10.done = 0, then measure1302.py stage-m10.json -> /home/smarton/fasth3/data/t1302/out/
  m10-rows.json, m10-block.txt (exports to two-pass-shapes/clips as mystic-10s-1344x768-{one,two}-pass-f8-s44.mp4 and
  the pair mp4, crops mystic-10s-1344x768-s44-{open,end,bottom,head}.png), first.py -> m10-first.txt, VBench (4 dims
  of RULE-MYSTIC10.txt) -> m10-vb-one.log, m10-vb-two.log (`VB {json}` lines). Exit 5 = chain failed (diagnose: last 20
  log lines and first error line of the job), 7 = measure failed (m10-measure.err).

## Next steps
1. When post1302.rc exists: tail tt-project/t1302/m10.results and grep the job's broker log
   (/var/log/tt-device-broker/*_615.log): both arms rendered without error (T1253 end: ... errors 0), the three
   two-pass lines (in m10-block.txt's log line), seconds per clip of the two timed renders.
2. Step 4: fetch origin/ltx-rt; if the tip is still 915bba64fe7a push the head, else
   git switch -c <branch>-land origin/ltx-rt + cherry-pick f08d45a1ebf1 (re-run checks and ponytail on a new head);
   ttp push --detach; ttp note "landed: <sha> ..."; tt-project/harness/bin/ttp task FastH3 superseded 1253 68ead95632ea.
3. Step 5: read m10-block.txt, m10-first.txt, the VB lines, look at the crops (Read the png files); verdict by
   RULE-SHAPES.txt (ii) a-e and (iv) and RULE-MYSTIC10.txt; append the Mystic 10 s rows at the end of TABLE-SHAPES.txt
   (existing rows untouched); a miss: labelled side-by-side pair about 1280 px wide as a proposal in the hand-off, no
   edit to a shape list; one note to sulphur (commit + row, under 4,000 chars, [Authored by AI]).
4. Hand-off: SC-P, SC-C, SC-T, SC-D, SC-M, SC-N, SC-X, SC-H lines; cells: cleanup, host-tests, device-job,
   mystic-10s-row, landed, note-sulphur; message = the deliverable for the user's chat. tp-commit --check clean.

## Run 4732 (after job 615), all done
- Job 615: began 02:31:25, ended 02:34:11, 167 s, exit 0, 4 clips, no error. One pass 16.88 s, two-pass 14.663 s a clip.
- Landed: ttp push pushed f08d45a1ebf1 to origin/ltx-rt at 03:07 (push marker state/pushes/t1302-20261204-110557-1106018.json);
  landed note sent. `ttp task FastH3 superseded 1253 68ead95632ea` refused: "not recorded: 68ead95632 is already in branch
  ttp/t1253-..., so it predates the work" (not forced; in the hand-off).
- Row: appended at 03:18 as lines 626-723 of /home/smarton/fasth3/private/two-pass-shapes/TABLE-SHAPES.txt (first 625 lines
  unchanged, sha256 40f0a271f430 for them; file now 61ccca248690). Verdict: runs two-pass, picture better, (ii) c not met by
  its letter (2 sound samples at full scale before export), so it does not hold the rule; off the list; proposal only.
  Script's flicker "worse" line does not stand (windows not still in both clips). Open: last two two-pass frames nearly still.
- New files: tools1302.py (t1253's look/still/move/crop on this pair), clips/...-pair-labelled-left-one-pass-right-two-pass.mp4,
  crops/...-run-*.png, sound/mystic-10s-1344x768-{one,two}-pass-f8-s44-raw-before-export-1s.wav.
- Note to sulphur: 5736208bc4debf6b (text in run 4732's out/note-sulphur.txt).
- Left: nothing but the hand-off (result.json in run 4732).
