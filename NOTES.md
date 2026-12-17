# Task 2019 notes (HyperFlow 8 with ErosMax's matmul and pin settings)

State 16:05 PST 12-16: rule written (tt-project/t2019/RULE.md). Kit copied from task 2010 into tt-project/t2019/
(drive2019.py, run2019-box.sh, stage2019-box.sh, fasth3_ab.py): NOT yet adapted, nothing staged or sent.

Next step: adapt drive2019.py (start picture + export from t1971/drive1971.py lines 495-560, scenes ex4 and home,
PROMPT_KEYFRAMES=1, arms by T2019_LABEL), run2019-box.sh (W=tree-4f60c90b109a, no H3_VAE_TILE_OVERLAP, arms A B C C2),
stage to /mnt/raid/smarton/fasth3-c21u08/t2019, device-lint, send J1 (A + B) then J2 (C + C2 + A timing) through
templates/broker-box/send.sh under ttp detach. Then readers (t1971 kit: flk, pic, sound, judge) -> ROWS notes -> verdict.

Inputs: ex4 picture /home/smarton/fasth3/data/t1444/frames/ex4-first.png, prompt cases.json key ex4.video_prompt in
/home/smarton/fasth3/data/t1586/cases.json; home picture and prompt /home/smarton/fasth3/data/t1912/in/{home.png,prompt.txt}.

## State 16:55 PST 12-16 (run 8159)

- J1 = broker job 334 on yyz2-c21u08: done, rc 0, 383 s, arms A and B, 6 clips each (ex4, home x seeds 42-44).
  Box folder `/mnt/raid/smarton/fasth3-c21u08/t2019/out/j1/{A,B}` (160 MB). Copy to blx04
  `/home/smarton/fasth3/data/t2019/out/j1/` runs detached as `t2019-pull1` (slow link, about 10 min);
  rc file `$TTP_RUN_DIR/t2019-pull1.rc`. After the copy: remove `out/j1` clips from the box (own folder only).
- J2 (tag j2) sent 16:52 PST: `A:ex4,home:42,43,44:3:noexport C:ex4,home:42,43,44 C2:ex4,home:42,43,44`,
  detached as `t2019-j2` (rc file `$TTP_RUN_DIR/t2019-j2.rc`). After it: rsync `out/j2` the same way.
- Reader kit (written by a subagent, tested on synthetic clips only): `tt-project/t2019/post2019.sh`.
  `post2019.sh --first B` = flicker and background only; `post2019.sh B` = whole chain; later `post2019.sh C C2`.
  Writes `/home/smarton/fasth3/data/t2019/read/{FIRST,TABLE}-<arm>.txt`, `rows-<arm>.json`; look material under
  `/home/smarton/fasth3/private/t2019-hyperflow-matmul/<arm>/`. VBench rows: `VBENCH="file ..." post2019.sh B`.
  Look and speech verdicts go in `read/look-<arm>.tsv` (`scene<TAB>seed<TAB>look|speech<TAB>pass|miss<TAB>note`).
- Next: seconds from rows.jsonl; `post2019.sh --first B` once pull1 is done; `ROWS` note; device-backend VBench
  through `fasth3-score --device --list`; verdict; then the code change for the arm that holds.
- Not yet done: `ttp machines change add blx04 ...` for `/home/smarton/fasth3/data/t2019`; delete
  `/home/smarton/fasth3/data/t2019/tmp-synth/`.

## State 17:02 PST 12-16 (run 8159)

- J2 = broker job 344 on yyz2-c21u08 (send tag `j2b`, runner label `j2`; the first send `t2019-j2` failed at staging, nothing ran).
  rc file of the send: `tt-project/state/runs/8159/t2019-j2b.rc`.
- J1's copy runs detached as `t2019-pull1b` (rc file `tt-project/state/runs/8159/t2019-pull1b.rc`); arm A's folder is here
  (`/home/smarton/fasth3/data/t2019/out/j1/A`, 6 clips + rows.jsonl), arm B's is on its way.
- The chain `tt-project/t2019/chain2019.sh` runs detached as `t2019-chain` (log and rc in the run folder): after J1's copy it
  reads arm B (`post2019.sh B`), scores A and B on the VBench device backend, waits for J2, sends it once more as `j2r` if it
  ran out of time, copies `out/j2`, reads C and C2, scores them, makes the tables again and removes the copied folders from
  the box. State: `/home/smarton/fasth3/data/t2019/chain/`. Wake check:
  `tt-project/harness/bin/ttp detach --check tt-project/state/runs/8159/t2019-chain.rc`.
- Next step for the wake: read `read/FIRST-B.txt`, `TABLE-<arm>.txt` (flicker and background first), view the sheets and 2x
  crops in `/home/smarton/fasth3/private/t2019-hyperflow-matmul/<arm>/`, write `read/look-<arm>.tsv`, run
  `post2019.sh <arm>` again for the verdict, post the rows; then the code change for the best arm that holds (B, else C2,
  else C), its test and its device proof. No push.

## Seconds so far (J1 = job 334; its QUIET row says clean: no, host load 6-11 during the clips)

- Arm A, clips n >= 3: 2.27-2.29 s a forward, denoising 18.35-18.44 s, clip 19.86-20.27 s (1350 MHz). Not a clean row:
  quote [task 2010](job 325, clean): A 2.195 s a forward, clip 19.02 s; B 1.716 s, clip 15.21 s; 3.81 s a clip.
- A clean seconds row of the landed default comes with the device proof on the head (default against the off key in one
  job, `BROKER_BOX_QUIET=1`).

## Plan of the code change (read 17:05 PST, nothing written yet)

- Today: `transformer_block_minimax_h3.py:107` `pruned = adaln_curve and pruned_speed_defaults` drives all three:
  `resolve_agmm_mode(..., pruned=pruned)` (balanced pins, `agmm_config.py:104`), `lofi_default` (FF up and to_qkv at
  LoFi, line 115) and `sdpa_matmul_fidelity=LoFi if pruned` (line 177). Env keys win over each.
  The pipeline passes `pruned_speed_defaults` in `_build_transformer` (`pipeline_minimax_h3.py:2243`, table
  `PRUNED_SPEED_DEFAULTS_OFF` in `policy.py:139`).
- HyperFlow is known before the transformer is built: `pipeline_minimax_h3_turbo.py:129` sets `self.hyperflow` (None for
  LightX2V) ahead of `super().__init__`. Flash is `MiniMaxH3FlashPipeline(MiniMaxH3Pipeline)`, a class of its own: a hook
  on the Turbo class leaves Flash, LightX2V (hyperflow None), full H3 and the pruned checkpoints as they are.
- Change: a small record of the passing arm in `policy.py` (balanced pins / FF up LoFi / SDPA LoFi, each a field; arm B
  keeps to_qkv at HiFi2), an off key `MINIMAX_H3_HYPERFLOW_MM_DEFAULTS=0`, a pipeline hook the Turbo class answers when
  `self.hyperflow` is set, passed through `MiniMaxH3Transformer3DModel` to the blocks beside `pruned_speed_defaults`.
  The env keys still win. Test in `models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py` (and `..._agmm_pins.py`).
- The settings are fixed at model build, so the default cannot be limited to the judged cell (10 s, 1344x768, start
  picture): before the landing one more short job per arm for the other served cells (5 s text, 5 s first+last, portrait).

## State 17:10 PST 12-16 (run 8159, 8 compactions: this run hands off `waiting`)
- Seconds of J1 (job 334, both arms in one job, same noise, 4 timed clips an arm, QUIET row `clean: no`: clean_clips 3 of 10,
  host load 5.9-11.1, so not a clean seconds row; posted as a ROWS note at 17:05 PST):
  A 2.279 s a forward (sd 0.007), first forward 2.415, denoising 18.39 s, clip 20.05 s (19.86-20.27);
  B 1.816 s a forward (sd 0.003), first forward 1.946, denoising 14.67 s, clip 16.34 s (16.18-16.52);
  saved 0.463 s a forward, 3.71 s a clip (clean row on record: task 2010's job 325, text clips, 3.81 s a clip).
  Reconcile, last clip (home, seed 44): A 2.415 + 7 x 2.279 = 18.37 (section 18.358) + encoder 0.012 + vae_encode 0.003
  + audio 0.057 + vae 1.393 + 0.046 outside = 19.869; B 1.946 + 7 x 1.816 = 14.66 (14.661) + 0.012 + 0.004 + 0.057 + 1.392
  + 0.053 outside = 16.179. Export 0.22-0.23 s, outside the wall. Gap for B: 8.3 s to 8.0 s, 12.6 s to 3.7 s.
  `python tt-project/t2019/secs2019.py B` prints this again from the rows.
- Copies: `t2019-pull1` and `t2019-pull1b` both ran at once (the first was not dead) and cut each other and every other ssh
  of mine to the box; both ended rc 0 at 17:08 PST, `out/j1` is complete here (A 6, B 6 clips). Rule: one ssh or rsync to
  the box at a time; none while the chain copies. Pid 291037's rsync is task 1971's: not mine.
- J2 (broker job 344, send tag `j2b`): its send ended rc 0 at about 17:08 PST; the chain reads the box's `rc/j2` and sends
  `j2r` once if it is 7, then copies `out/j2` and reads C and C2. /mnt/raid free was 206230 MiB at 17:03 PST (floor 205824
  in the job guard): the chain's `unbox` removes `out/j1` and `out/j2` from the box once the copy compares equal.
- The chain (`t2019-chain`, log and rc in the run folder 8159) said at 17:08 PST "J1 here: A 6, B 6 clips" and reads arm B.
- Ledger entry of the folders on blx04: change #11230 (7 days). Obligation o1092: progress recorded 17:04 PST, next before
  19:04 PST (the chain reports with `ttp progress report result`); the receipt only with the checked deliverable.
- Updates 16:10-17:08 PST (orders o1093, o1095, o1097, o1099 and the blx04 reason line) are for other tasks: acked, nothing
  changed here. No job of this task went to blx04.
- Budget: about $26.5 of $45 spent at 17:10 PST.
- Wake check: `tt-project/t2019/wake2019.sh` (0 once the chain's rc file exists, or after 18:45 PST).

### Next step for the wake
1. `cat /home/smarton/fasth3/data/t2019/chain/*.log | tail`, the chain's log, `read/FIRST-<arm>.txt`, `read/TABLE-<arm>.txt`
   (flicker and background first; B against C2 names LoFi attention, C2 against C the pins, C against A the feed-forward).
   A reader step that failed on real clips: fix it in the kit, `FORCE=1 bash tt-project/t2019/post2019.sh <arm>`.
2. Post `ttp note "ROWS ..."`; look at the sheets, 2x crops and diff videos under
   /home/smarton/fasth3/private/t2019-hyperflow-matmul/<arm>/, write `read/look-<arm>.tsv`, run post2019.sh again;
   a VBench line within 0.002 of its bar gets a CPU row (`fasth3-score`, no switch of my own).
3. `ttp note "VERDICT ..."` per cell; then the short job for the other served cells (5 s text, 5 s first+last, portrait)
   for the arm that holds, the code change of the plan above, its test, the device proof with `BROKER_BOX_QUIET=1`.
   All arms miss: land nothing, rows and pairs to the user, say what B missed, no further arm.

## First stage of arm B (read 17:11 PST, posted as a ROWS note; table /home/smarton/fasth3/data/t2019/read/FIRST-B.txt)
- ex4: flicker on the common mask A 0.4471 0.4643 0.5438, B 0.3874 0.5726 0.5955, bar 0.0516: MISS s43 (2.10 x bar), s44
  (1.00 x bar); background ratio 0.986 1.063 1.107, limits 0.653 to 1.250: pass.
- home: flicker A 1.2743 0.4306 0.3819, B 1.3855 0.4425 0.3747, bar 0.5018: pass; background ratio 1.291 1.217 1.106,
  limits 0.404 to 1.250: MISS s42 (1.03 x the limit).
- By the rule arm B misses both scenes at the first stage. Not yet known: which setting (C and C2 unread), whether arm A
  repeats bit for bit between jobs (compare the `sha` of j2/A's rows with j1/A's), the look, VBench, picture and sound lines.
- The reader ran on real clips without an error up to the first table (pairs 6 of 6, flicker 30 s, background 13-21 s a clip).

## Result (run 8213, 12-17): every arm misses, nothing lands
- Arm A repeats bit for bit between job 334 and job 344 (ex4 s42, ex4 s43, home s42: picture and audio sha equal).
- Verdicts by RULE.md (tables `/home/smarton/fasth3/data/t2019/read/TABLE-{B,C,C2}.txt`): B, C and C2 each MISS on
  ex4 and on home. First stage: C and C2 hold flicker and background, B misses both (LoFi attention: B against C2).
  - C2: ex4 detail f24 s42 -3.5, s43 -4.5 (1.6, 2.0 x bar 2.2), hair share f24 1.4, 2.0 x; home detail f8 on 3 seeds
    (-1.6 -1.6 -1.8), hair f8 1.3-2.0 x; home imaging_quality 0.7124 against bar 0.7145 (A 0.7171).
  - C: ex4 luma f0 on 3 seeds (+0.11 +0.17 +0.13, bar 0.10), detail f24 on 3 seeds (-3.6 -2.6 -2.6); home hair f8 on
    3 seeds (1.1-2.1 x), imaging_quality 0.7116.
  - B: ex4 flicker s43 2.10 x bar, home background s42 1.291 (limit 1.25), detail f0 4.5-6.3 x bar, detail f24
    2.7-3.0 x, home loudness -1.18 -1.22 LU, imaging_quality 0.7113.
- Seconds: job 334 A 2.2775 s a forward, B 1.8152: 0.462 x 8 = 3.70 s a clip (clip rows 21.00 with one slow-encoder
  clip, 20.05 without it, against 16.43). Job 344: A 2.2754 / 20.352 s, C 2.2269 / 19.741 s (0.39 s by forwards),
  C2 2.1818 / 19.338 s (0.75 s by forwards). Host load 4-13: not clean rows.
- Fix in the kit: `judge2019.py` read the score logs' `VB {json}` first line as a CSV header, so VBench stayed
  "pending"; one line changed (`"{" not in head`).
- Look: stills only (sheets f0/8/24/120 of all seeds, eight 2x crops, one worst frame): no seam or artifact; fine
  texture softer than A at 2x on B and C, a little on C2. No clip played, no sound heard: `speech` stays pending in
  the tables; the measured sound lines are there. `read/look-<arm>.tsv` written.
- Not run: CPU rescoring of the ex4 VBench lines within 0.002 of their bars (no verdict depends on it).
- No code change, no default, no job for the other served cells, no further arm (update of 15:52 PST).
- ROWS and VERDICT notes posted; o1092 progress recorded; box hours booked (jobs 334, 344, 350, 355); ledger #11230.
