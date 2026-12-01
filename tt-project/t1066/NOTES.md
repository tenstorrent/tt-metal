# t1066 notes

## State at 22:45 PST 11-30: done (read this first)
- Run 3908 ran `final1066.py` by hand (TTP_RESULT set): VBench 44 of 44, verdicts unchanged except fl8-sol3-v32 OPEN -> PASS.
  Result note 3 posted, o350 receipt filed, ANSWER.md and result-final.json committed (0be58981a38a), result.json written.
  Nothing is left to run. Markers final1066.noted and final1066.receipt exist: do not delete them and rerun (it would post twice).
- The answer text was brought up to the records before sending: low-res first forwards on frame jobs were built and timed by
  task #1072 (ltx-rt ad0eadcc6592: 9.34 to 7.29 s at 10 s), prompt-encode reuse is on ltx-rt (a851b7656b8b, 0.29 s). The five
  low-res cells stay "not runnable: no code path" for this task (retired by the coordinator 18:58 PST).
- Disk (coordinator update 22:00 PST): the 52 raw-frame files `out/8f79ff9811f4-{a,b,c,v32}/*.yuv` under
  /home/smarton/fasth3/data/t1066 are deleted (about 17 G; 5.2 G left) after both pre-delete checks (no open task's script
  names them, no symlink into them). Kept: the mp4 clips, latents (.lat.npy) and jsonl under out/, exports/ (lossless x264
  qp 0, one per scored clip), frames/ (the 12 start and last-frame PNGs RULE.txt cites, 21 MB), vb/, the tree snapshot.
  Raw frames again, if a measure must be rerun: `ffmpeg -i exports/<clip>.mp4 -f rawvideo -pix_fmt yuv420p <clip>.yuv`
  (bit-exact: the exports are lossless).
- Task #1072's score1072.py loads score1066.py and reads data/t1066/exports/ (fl8-dense-*.mp4): do not edit or remove either
  while it is open. blx04 change ledger: 6791 (data folder, ends 12-14, undo `rm -rf`), 6792 (result folder, kept for the user).

## State at 21:25 PST 11-30 (history)
- Everything is measured and judged except VBench on 21 of 44 clips (23 scored at 21:19 PST, 3-5 min a clip, one at a
  time on blx04: likely end 22:25-23:05 PST). The look (rule parts 8 and 9) is done, by AI on stills: look.json, commit 8d0d17b0937a.
- Posted: result note 1 (VAE overlap 32, 21:00 PST), result note 2 (8 forwards with Sol against 8 dense, about 21:05 PST),
  o350 progress (21:10 PST).
- Verdicts by RULE.txt (cuts/verdict.json): s8-sol3, s8-sol2, fl8-sol3, fl8-sol2 MISS (shimmer; VBench cannot change that);
  fl4-v32-10s and fl4-v32-4s PASS on 4 of 4 pairs (VBench in); fl8-sol3-v32 OPEN on VBench only.
- The task ends without a model run:
  - `tt-project/t1066/wait1066.sh` is the wait's probe: exit 0 once after1066 (the scoring pass, run 3876) has ended, or once
    23:30 PST 11-30 has passed (the coordinator's limit for VBench); exit 4 if after1066 failed.
  - `python3 -I tt-project/t1066/final1066.py` is the on_pass_cmd: reruns `judge` if a VBench log is newer than verdict.json,
    checks every number the answer states against verdict.json, writes ANSWER.md (the chat message) and result-final.json
    (the hand-off), posts result note 3 (VBench rows), files the o350 receipt, commits both files, writes $TTP_RESULT.
    Unscored clips at the deadline are named in the answer and the summary. Markers final1066.noted and final1066.receipt
    keep the note and the receipt from going out twice.
  - `python3 -I tt-project/t1066/final1066.py --dry <dir>` writes both files into <dir> and does nothing else.
- If a worker run is woken (the script printed `final1066: stop, a worker run must look: <why>`, exit 3): read the why.
  A verdict or number that changed: read cuts/TABLE.txt, correct the EXPECT table or the MESSAGE text in final1066.py, run
  it again by hand with TTP_RESULT=$TTP_RUN_DIR/result.json. A refused receipt: file it
  (`ttp obligation receipt o350 "<evidence>"`), then copy tt-project/t1066/result-final.json to $TTP_RUN_DIR/result.json.
  Then `tt-project/harness/bin/tp-commit --check`.
- More exact than result note 1: of the three overlap-32 clips with a longer total, two had one slow forward
  (fl4-v32-10s c4-s42 2.50 s against 1.86 s; fl4-v32-4s c4-s42 1.49 s against 0.67 s) and one a slow prompt encode
  (fl4-v32-10s c1-s42 0.70 s against 0.36 s). Host load1 was 42-50 in both jobs; the cause was not looked for.
- after1066's own closing note says 'the look ... is still open': that is its fixed text, written before the look was
  done. It runs detached and is not edited; result note 3 says so.

## State at 20:10 PST 11-30 (history)
- All 4 device jobs done and posted (785, 788, 792, 795). No device job is left to run.
- Scoring pass `after1066` (detached, run 3876) runs: measure started 20:02 PST (about 70 min), then bg, pairs, sheets, then it
  WAITS for the VBench list, judges and posts a `result:` note with the brief.
- VBench: the exabox tunnel is down (fasth3-exabox-conn diagnose: 'tunnel down ... the user's Mac keeps the tunnel'), so the
  list of 44 clips runs one clip at a time on blx04, about 3 h (to about 23:20 PST) unless the route returns (the list then
  hands its clips over by itself). Order: fl4-ctl-10s, fl4-ctl-4s, fl4-v32-10s, fl4-v32-4s, fl8-*, s8-*: the VAE arms' pairs first.
- `looks1066b` (detached, tt-project/t1066/looks1066.sh) waits for the sheets stage, then runs `looks` and `judge` on what is
  measured. Wake on: ttp detach --check tt-project/state/runs/3876/looks1066b.rc
- Scorer fixed and committed (5f6d88776e6b): gate notes carry rule numbers, VAE arms show the decode saving beside the clip
  means, each uncounted background pair says why. Rule 4 counts a pair only when both cameras move 0.5 px a frame or more
  (RULE.txt): the hedgehog clip moves 0.47 px, so expect few counted pairs; the bgstab rows are printed anyway.
- Test on one pair (not a verdict): fl8-sol3 against fl8-dense, hedgehog seed 42: band F window +14.8%, shimmer worst tenth
  +29.7% (over the one-clip limit of 25%: a rule 3 miss if the full pass repeats it).

## Next steps on the wake (history: all done by 21:10 PST except step 4, which final1066.py does)
1. Check tt-project/state/runs/3876/looks1066b.log and after1066.log: every stage rc=0 (rerun a failed one:
   tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1066/score1066.py <stage>).
2. The look (rule parts 8 and 9) by AI on /home/smarton/fasth3/private/streaming/cuts/sheets/arm_<stem>_look.png,
   arm_<stem>_fur.png, arm_<stem>_diffmap.png (v32 arms: tile borders) and <stem>-ca-s6_face.png, for s8-sol3, s8-sol2,
   fl8-sol3, fl8-sol2, fl4-v32-10s, fl4-v32-4s, fl8-sol3-v32. Write tt-project/t1066/look.json
   {stem: {"note": "...", "miss": "..." or null}}, rerun judge and brief, commit with tp-commit.
3. Post one `result:` note per arm from cuts/TABLE.txt (seconds saved, numbers, PASS/MISS/OPEN with the VBench count, setting).
   `ttp obligation progress o350 "<evidence>"`.
4. If VBench is not complete: hand off `waiting` on ttp detach --check tt-project/state/runs/3876/after1066.rc (wake_tier
   standard); then rerun judge, fill FINAL-DRAFT.md's quality part into result.json `message`, `ttp obligation receipt o350`,
   tp-commit --check, hand off done.
- Draft of the final message and the result.json fields: tt-project/t1066/FINAL-DRAFT.md (timing part final).

## Earlier notes

Times PST, 2026-11-30. Run folder of the first run: tt-project/state/runs/3876.

## State at 20:00 PST

- Rule: /home/smarton/fasth3/private/streaming/cuts/RULE.txt (19:02 PST, read-only, sha256 a804acaa...051c0a). Never rewritten.
- Windows: tt-project/t1066/windows.json, placed about 19:46 PST on the controls' frame-100 grids before any measure was computed.
- Low-res cells (lowres1-10s, lowres2-10s, lowres1-4s, lowres2-4s, sol8-lowres2-10s): not runnable: no code path
  (the pipeline skips low-res first forwards on any job with a start or last frame). Coordinator took this as the
  plan change at 19:01 PST. The build was sized in a note at 19:08 PST and is not built here.
- Jobs (blx04 broker, tree snapshot /home/smarton/fasth3/data/t1066/tree-8f79ff9811f4 of origin/ltx-rt 8f79ff9811f4,
  one model load each, 600 s cap, preemptable). Cap: 4 jobs = a, b, c, v32. `lofi` is not run (the cap).
  - a = job 785 (ended 0): s8-sol3 14.25 s, s8-dense 16.82 s (start frame, 10 s, rung 76800; serving pads to 75776).
    Its fl8 rows ran at rung 120320 (the driver's short ladder), not serving's 77824: kept apart as `@120320`,
    not used.
  - b = job 788 (ended 0, 19:44 PST): on serving's rung 77824: fl8-dense 17.46 s, fl8-sol3 14.86 s (saves 2.59 s),
    fl4-ctl-10s 9.29 s, fl4-ctl-4s 4.23 s (n=3; the alley clip packed to rung 36864 and compiled programs, 10.46 s,
    left out and named).
  - c = job 792 (ended 0, 19:51 PST): worker env H3_SOL_DENSE_STEPS=2 (ddssssss): s8-sol2 13.97 s (saves 2.85 s
    against s8-dense, 0.28 s against s8-sol3), fl8-sol2 14.62 s (saves 2.84 s against fl8-dense, 0.24 s against
    fl8-sol3).
  - v32 = job 795 (queued 19:53 PST, running 19:57 PST): pipeline built with H3_VAE_TILE_OVERLAP=32: fl4-v32-10s, fl4-v32-4s (both 4 s rungs warmed),
    fl8-sol3-v32. Same seeds, so the decode input should equal the control's (the table says on how many clips).
  - v32 measured (19:59 PST, from results.jsonl): video decode 1.28 -> 1.11 s on 10 s clips (saves 0.17 s) and
    0.60 -> 0.51 s on 4 s clips (saves 0.09 s), the same on every clip. The clip totals of fl4-v32-10s (9.40 s) and
    fl4-v32-4s (4.27 s) carry one-off slow forwards unrelated to the decode (c4-s42 10 s: forward 3 took 2.50 s
    against 1.86; c4-s42 4 s: forward 2 took 1.49 s against 0.67; c1-s42 10 s 9.58 s with normal forwards): report
    the decode stage's saving, name the stalls. fl8-sol3-v32 14.70-14.80 s against fl8-sol3 14.86 s.
  - 4 s alley clip on its own rung 36864 (warmed in v32): 3.93 s, forwards 0.62 s against 0.67 s on rung 38912.
  - Sibling #1065 (its hand-off): 10 s stream clip 9.06 s steady as served (audio traced), dense steps 2 saves
    0.52 s, 1 saves 0.95 s; 4 s clip 3.92 s, 2 saves 0.10 s, 1 saves 0.22 s. #1067: no useful overlap (at most
    about 0.1 s). Use them in the gap line; do not rerun them.
- Chain: `ttp detach` name chain1066b (rc and log in runs/3876), script chain1066.sh, labels "b c v32"; state in
  tt-project/t1066/chain1066.state (a relaunch adopts a submitted job); end marker tt-project/t1066/chain1066.done.
  After each job it posts the stage table as a `result:` note (table1066.py note).
- Audio decode is untraced in the driver: 0.39 s a clip against 0.06 s as served. Same in every arm; totals are
  about 0.33 s above serving's.
- Quality: after1066.sh (detached as after1066; the early pass early1066 was stopped at 19:53 PST after it proved
  export, lists and the whole-frame measure; the other stages are tested on two clips by test1066.sh, detached as
  test1066b, into /home/smarton/fasth3/data/t1066/tmp/testdest with T1066_DEST and T1066_ONLY):
  export (lossless) -> lists -> VBench through fasth3-score -> measure -> bg -> pairs -> sheets -> judge -> a
  `result:` note. Every stage holds while a t1065 or t1066 timing job runs and resumes from disk.
  Output: /home/smarton/fasth3/private/streaming/cuts/ (TABLE.txt, verdict.json, index.html, pairs/, sheets/, clips/).

## Next step (the wake after the wait)

1. `cat tt-project/t1066/chain1066.results`; `python3 -I tt-project/t1066/table1066.py full /home/smarton/fasth3/data/t1066/out/8f79ff9811f4`.
2. Check the after1066 log (runs/3876/after1066.log): every stage rc=0; if one failed, fix score1066.py and rerun
   that stage (`harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1066/score1066.py <stage>`).
3. The look (rule parts 8 and 9), by AI on stills: open cuts/sheets/*_look.png, *_face.png, *_fur.png, *_diffmap.png;
   write tt-project/t1066/look.json ({stem: {"note": "...", "miss": "..." or null}}); rerun `judge`.
4. Final `result:` note per arm (seconds saved, quality numbers, pass or miss with seed count, the setting sulphur
   sends), `ttp obligation receipt o350 "<evidence>"`, result.json with `message`, cells, cells_unrunnable, followups.
