# t900 notes (batch b900: #900 lead, #904, #905), written 19:58 PST, updated 20:25 PST 2026-11-27 by run 3278

Resume from here. Nothing below needs redoing.

## Heads
- Task branch `ttp/t900-10eros-max-sol-at-10-kept-on-10-s-clips-` (worktree t900) is still at **b662fa9ea97** (old ltx-rt
  d7b4928 + #871's two commits + C1 7c3a74883b1 + merge of #880 at 086ce4e + the switch). Every device job reads the
  built tree t900 and snapshots under `/home/smarton/fasth3/data/t900` (`prep900.sh`): do not move the branch while
  `chain900`, `chain900h` or `chain900s` runs.
- **Candidate landing head 6a23d8a3e78** (ref `refs/t900/candidate`, temp worktree `/tmp/t900_mergewt`): #880's branch
  as of 19:55 PST (08f0023c32c, holds origin/ltx-rt 006e48b30d3) + merge 0e06b5fea61 of #871's side ref
  `ttp/t871-rowmax-cut` (5911b3c5ec6 = main's #66705 b3470869ad5 + the row-max cut; same files as my old base
  f1316c9626c) + C1 **50b3f1753b3** (#904) + the switch **759e19bea8f** (#900; policy.py conflict with #880's
  `max_frames` resolved keeping both) + review fixes **56a5dbe6da4** (assert message names the k_chunk_size limit, #904)
  and **6a23d8a3e78** (docstrings: with `H3_SOL_POOLED=0` no query sees a partly filled last block, #900).
  94 host tests pass on it (`state/runs/3278/out/clip-6.log`).
- #871 (queued; #66705 on its branch, the row-max cut on the side ref until its device proof) and #880 (done, not
  landed) are **not on origin/ltx-rt** (006e48b30d3). The review of this branch waits for both.
- Final wake: if both have landed, cherry-pick 50b3f1753b3 56a5dbe6da4 759e19bea8f 6a23d8a3e78 onto origin/ltx-rt
  (drop C1's two if #904's gate or e2e fails); else rebuild the candidate on their current heads if they moved, and
  `git reset --hard` the task branch to it once no device job runs. Then host tests
  (`/tmp/t900_hosttests.sh <worktree> worktrees/t772 <the 4 test files of clip-6.log>`), `ttp slop --diff`,
  `ttp checks --target origin/ltx-rt`, `git worktree remove /tmp/t900_mergewt`, `git update-ref -d refs/t900/candidate`.

## Detached jobs of run 3278 (`state/runs/3278/<name>.rc` when ended)
- `chain900` (`chain900.sh`, state `chain900.state`, results `chain900.results`, end `chain900.done`):
  clips.1 = blx04 job 945 (text cell `f243_t2v` done, 13 rows); rep.1 = job 948 (blocks b1_ltx b2_base b3_c1 b4_c1
  done, b5_base partly); next clips.2 (image cell `f243_fl2v`), rep.2, then `rep900.py --gate` > `gate.txt` and, if it
  passes, the e2e set (`f243_t2v_c1`: sol22 text clips on c1 kernels).
- `chain900h` (`chain900h.sh`): head.1 = job 952, cell `f243_t2v_head` (the four arms' text clips on CODE merged with
  ltx-rt 006e48b = 34080d83c2f, speed only: #769's LoFi matmuls).
- `chain900h` ended 20:08 PST: job 952 completed, exit 0, cell `f243_t2v_head` done (13 rows).
- `chain900s` (`chain900s.sh`, `spec-x.txt`, `run900.sh x243`; launched 20:08 PST): seeds 2, 3, 4 of the text cell's
  four arms on base kernels, cell `f243_t2v_x` (17 clips, 2 jobs expected, at most 3). When the cell is done run900.sh
  links its mp4 and audio files into `out/f243_t2v`, so scoring, audio and the sheet see 5 seeds there. The chain then
  waits for `state/runs/3278/post900.rc` and runs a second `post900.sh` pass (log `chain900s.post.log`).
  Timing of seeds 2-4 stays in `f243_t2v_x/results.jsonl` (its own table in `time900.py`).
- `retry_when` of the hand-off: `bash tt-project/t900/wake900.sh` (chain900 ended, chain900s's device jobs ended,
  fast VBench lines of the scored seeds in or post900 ended; or the deadline 04:18 PST 11-28 passed: judge what is
  there). `on_pass_cmd`: `final900.sh` runs the audio, look and corner steps for every clip on disk (they skip what
  they have) and writes `/home/smarton/fasth3/data/t900/post/final.txt`.
- **VBench is limited to seeds 0 and 1** (`vblist900.py` reads `/home/smarton/fasth3/data/t900/vb/seeds.txt`, default
  `0 1`): the 4 shared places took about 25 min a fast line at host load 90 on 11-27 (3 lines in 80 min), and update
  1281 closed exabox to this task. Seeds 2-4 get audio, look and corner images, not VBench, unless a dimension is in
  doubt (then `echo "0 1 2 3 4" > .../vb/seeds.txt` and score `--local`). Motion lines (8 a cell) score after the fast
  ones in post900 and are read if they are in; say which are missing.
- The broker queue is shared with tasks 809, 884, 908 and 913 tonight: a t900 submit is refused while another t900
  job or two FastH3 jobs wait; the chains retry every 40 s (not a fault).
- `post900` (`post900.sh`): VBench through fasth3-score `--local --list`, audio through the served export, look
  images, tables in `/home/smarton/fasth3/data/t900/post/` (`vbsum.txt`, `time.txt`, `audio.log`), sheet
  `/home/smarton/fasth3/private/sol10-sheet/index.html`. It ends when chain900 is done and nothing is left to score; it
  does not wait for chain900h: rerun `time900.py` and `sheet900.py` at the wake.
- A failed device job: quote its last 20 log lines and first error line (`/var/log/tt-device-broker/*_<id>.log`).

## Results so far
- **#900 text cell (job 945, base kernels, 2 steady clips an arm, host load 48-86):** dense 1890 ms a step, clip
  16.88 s with quiet-host decode joining; sol22 1322 ms a sparse step (1.43x), 14.00 s; sol10 1240 ms (1.52x), 13.59 s;
  sol10np 1204 ms (1.57x, meets 1.55x = 1217 ms), 13.42 s. Sol arms run 3 dense + 5 sparse steps.
  `fasth3-reconcile` exits 1 for every arm on decode joining alone (loaded host): quote its lines.
- **#900 head cell (job 952, CODE merged with ltx-rt 006e48b = #769's LoFi matmuls, base kernels, 2 steady clips an
  arm):** dense 1776 ms a step, clip 15.97 s with quiet-host joining (measured 21.70: joining 3.32 and 8.23 s on a
  loaded host); sol22 1243 ms (1.43x), 13.31 s; sol10 1163 ms (1.53x), 12.88 s; sol10np 1129 ms (1.57x), 12.71 s.
  Against sol22: sol10 -0.43 s, sol10np -0.59 s a clip. Same ratios as on the old base.
- **#900 audio, text cell, seeds 0 and 1, after sulphur's served export (no speech in these clips; lift at its 15 dB
  bound on every clip):** dense -24.4 LUFS; sol22 -26.5 (-2.0 LU); sol10 -26.8 (-2.4 LU); sol10np -26.7 (-2.2 LU).
  Top-to-floor 11.4 dB dense against 9.4 / 9.6 / 8.9. So every Sol arm, the shipped tau too, is about 2 LU under
  dense at 10 s. **#880 found the same** (its record: the 3-dense-step preset is 2.2 and 1.8 LU under dense at 10 s
  with fewer sound events, `/home/smarton/fasth3/data/t880/audio/f243/audio863.json`), which is why its default
  stops at 158 frames, and it already filed the follow-up "10Eros-Max Sol at 10 s and longer: find the schedule whose
  served audio stays level with dense" (dense steps 4 and 5). By memory 1202 a served output still quieter is a
  blocker: the 10 s audio verdict likely fails for every Sol arm until that schedule exists; the 10% arms add
  0.2-0.4 LU to sol22's gap. `audio900.py` keeps `crest_db` and `events` per clip for the dynamics check
  (task 863's rule in `tt-project/t863/export863.py`: level = within 1 LU of dense, and range and crest not below
  dense by more than dense's seed-to-seed spread). Seeds 2-4 firm this up.
- **#900 first pass, text cell (2 seeds):** PSNR against dense: sol22 25.19 dB (PCC 0.981), sol10 22.19 (0.961),
  sol10np 22.18 (0.961). A first pass only.
- **#904 (4 of 6 blocks):** C1 saves 0.138 (s1l0), 0.279 (s1l48), 0.135 (s5l24) ms a call, output md5 identical.
- **#905 step 1:** base kernels against 874's model: s1l0 15.904 vs 16.43 (-3.2%), s1l48 12.006 vs 12.52 (-4.1%),
  s5l24 11.758 vs 11.50 (+2.2%). Task 874's model was fitted on main's kernels with the row-max cut (= `base`), not
  on ltx-rt as landed, which is 1.5-1.7 ms a call slower (#871's unlanded gain).
- **#905 step 2 (`b2model905.py`, `/home/smarton/fasth3/data/t900/b2/b2model905.json`):** a 2-region greedy (g2)
  models +4.92 / 0 / +0.14 ms on the 3 masks, mean +0.75 and median +0.21 over 874's 10 masks. Under the 10eros-max
  preset step 1 is dense, so only step-5-like masks count: about 0.2 ms x 250 calls = 0.05 s a clip. Planned
  outcome: numbers as a proposal plus a `continue:` follow-up (capture masks at steps 2-4 first, then build g2);
  B2 is not built in this run.

- **#900 look, text cell seeds 0 and 1 (viewed 20:15 PST):** `png/f243_t2v_s{0,1}_crop.jpg` (2x crops, frames 97 and
  229): the four arms differ in content (other sampling paths) but none shows artifacts or tile seams.
  `png/f243_t2v_s{0,1}_corner.jpg` (`corner900.py`: last frame's bottom-right 448x256 at 2x): nothing wrong in
  `sol10np`'s corner. Still to view: strips and full frames, seeds 2-4, the image cell.
- **#900 VBench so far:** dense n=2: subject 0.9582 (sd 0.0142), background 0.9666 (sd 0.0150), imaging 0.7079
  (sd 0.0071). Rule (#707/#807): within spread if |gap| <= dense's seed sd; lower only if beyond it and over 2 x the
  gap's standard error.

## Review (ponytail lane, done): no block
- Warn 1 fixed by 6a23d8a3e78 (docstrings); follow-up: let the routing keep a partly filled block when pooled is
  off (kernel must gather it). Look at the last frames' bottom-right corner of `sol10np` in the sheet.
- Warn 2 fixed by 56a5dbe6da4 (message only; a host-side check needs a C++ build: name it in the hand-off).
- self_check: the new tests on base 2d7af5001f1: 6 failed, 49 passed; on b662fa9ea97 55 pass; candidate 94 pass.

## Final wake, in order (one run; keep it cheap)
1. Read `/home/smarton/fasth3/data/t900/post/final.txt` (speed tables per cell, reconcile lines, replay table, gate,
   #904's e2e pair, VBench, audio). View the sheet's images not yet viewed (above).
2. #900 verdict per arm: video = VBench not worse than dense (rule above) + the look; audio = its own quality after
   the served export (loudness against dense within 1 LU, range, crest, events, clipping; no speech in these
   prompts: say so), 5 seeds text + 2 image. Expected: speed passes for sol10np (1.57x), misses narrowly for sol10
   (1.52-1.53x); audio about 2 LU under dense for every Sol arm, sol22 too, as #880 found, so the 10 s audio verdict
   fails until #880's follow-up schedule exists (memory 1202: served output still quieter is a blocker); a failing
   cell is reported with its numbers, never dropped. `gap:` to 3.7 s: on the head sol10np 12.71 s (9.0 s over),
   sol10 12.88, sol22 13.31, dense 15.97; open cuts: 3 dense steps cost 1.67 s against all-sparse; #904 C1 about
   0.03-0.07 s at 250 sparse calls; #905 B2 0.05 s modelled under the preset; decode + encoder + set-up 1.7 s.
   Quality cells are on the old base (d7b4928 + #871 + #880 at 086ce4e); the head cell gives speed on ltx-rt 006e48b.
3. #904: `gate.txt`, final replay table (60 replays an arm), e2e pair (sol22 on base against c1 kernels: video and
   audio identical?), `fasth3-reconcile bucket "member tables" 0.77 50 <saving x 50> "#904 C1"` (expect exit 1: C1 was
   sized to cut 0.2-0.4 ms of the 0.77 ms bucket; no earlier A/B of this stage on record). Lands if gate and e2e pass.
   The op has no device-free tests (all of test_sparse_ring_sdpa.py take the device fixture): say so.
4. #905: measured against model (base arm) from the final replay; stop-check reading and proposal as written above;
   member `done` with a `continue:` follow-up (capture masks at steps 3-4 of the preset first, then build g2: two
   kept-block counts a unit from the reader, greedy on the balance core, 37k inner passes a device). The user decides
   the row; it is not closed. ab-check: #873's swap off against on +0.651 ms a call on s5l24.
5. Branch move (Heads above), host tests, `ttp slop --diff origin/ltx-rt..HEAD`, `ttp checks --target origin/ltx-rt`,
   tp-commit of `tt-project/t900/*` (chain logs and state too), `tp-commit --check`,
   `rm -rf /home/smarton/fasth3/data/t900/posttest`, `ttp obligation receipt o93 "<evidence>"`.
6. result.json: `members` for #900, #904, #905 (commits on the final head), `cells`, `tried`, `metrics`,
   `self_check`, `followups`: the 10% preset as env settings behind `H3_SOL_ATTN`
   (`H3_SOL_PRESET=10eros-max H3_SOL_TAU=1.97 [H3_SOL_POOLED=0]`; default-on change named: `policy.SOL_PRESETS` entry,
   `SOL_DEFAULT_ON` length limit, off switch `H3_SOL_ATTN=0`), blocked on #880's 10 s audio follow-up (do not file
   it twice: cite it); routing keeps a partly filled last block when pooled is off; host-side `TT_FATAL` for
   k_chunk_size >= 2048 rows beside `sparse_ring_sdpa_device_operation.cpp:149` (needs a C++ build); #905's
   `continue:`; image-cell seeds 2-4 if that cell is in doubt. `context_gaps`: the dense-steps preset lived only on
   #880's unlanded branch; #880 had already found Sol's 10 s audio 2 LU under dense; #905's spec called #873's
   11.612 ms "the current kernel" though it is main's kernels with the row-max cut (ltx-rt as landed is 1.5-1.7 ms
   slower); blx04's host load (48-90) during timing and the slow shared VBench places with exabox closed; ltx-rt
   and #871/#880 moving mid-task. Say #871 and #880 are unlanded if so: the review waits for them.

## Added 20:26 PST (before the waiting hand-off of run 3278)
- Strips of seeds 0 and 1 (text cell) viewed: the four arms keep the same composition, no artifacts, seams or flicker.
- `final900.sh` is the hand-off's `on_pass_cmd` (600 s limit): its audio, frame and corner steps run on by themselves
  and it waits at most 420 s for them. If `post/final.txt` says "CPU STEPS STILL RUNNING", rerun `final900.sh` once
  `/home/smarton/fasth3/data/t900/post/cpu.done` exists.
- The waiting hand-off carries no `members` and no `followups` (members are held while the lead waits; the list of
  follow-ups is in "Final wake" above): the final wake's result.json carries both.

## Added (run 3341, after the first waiting hand-off was refused)
- `final900.sh` is NOT an `on_pass_cmd` any more (an on_pass_cmd must itself write a done hand-off; this task needs a
  judging run). The wake runs it first: `bash tt-project/t900/final900.sh` (seconds to minutes), then reads
  `/home/smarton/fasth3/data/t900/post/final.txt`. The detached jobs' files stay under `state/runs/3278/`.

## Final state (run 3353, 2026-11-27 23:15 PST): handed off done
- User msg 1371 ('Ship, don't study.'): no image cell, no seeds 2-4 (blx04 job 986 cancelled while queued), chain900 and
  chain900s stopped, #904 and #905 stopped as paused by the user.
- Task branch head eb7fc2a756b = #929's head 2ddd6135864 + f4f9edf3554 (the switch) + ed45609521a (docstrings) +
  eb7fc2a756b (a test that the setting reaches the transformer). 72 host tests pass; `ttp checks --target
  origin/ltx-rt` passed on it (state/runs/3353/checks.log). Its review can land only after #930 lands #929.
- Old heads kept as local tags: archive/t900-measured-head (b662fa9ea97, the tree every device job read) and
  archive/t900-candidate-with-904-c1 (6a23d8a3e78, holds #904's C1 commits 50b3f1753b3 and 56a5dbe6da4).
- Read-out: /home/smarton/fasth3/data/t900/post/final.txt; sheet /home/smarton/fasth3/private/sol10-sheet/index.html.
