# t1586 notes (warm seconds HyperFlow 8-step / LightX2V, two trees, switch)

## State 2026-12-09 00:20 EST
- Coordinator update 00:13 EST: runs on blx04 (not exabox). One FastH3 job in the broker at a time; third in line after
  tasks 1577 and 1584. Submit nothing until `test -x tt-project/harness/bin/fasth3-blx04-turn`. Jobs <= 600 s,
  preemptable, own copy of blx04-submit.sh (names only changed). At most 6 jobs.
- Step 1 done: old rows in /home/smarton/fasth3/private/h3-warm-seconds/TABLE.txt (all from blx04).
  Add Console row: TT Console LightX2V 16-17 s per 10 s start-picture clip by its own job timestamps (relayed, 20:57 PST 12-08).
- Trees: 48f9f6a47a13 is an ancestor of tip 632e733c6260 (14 commits); HyperFlow 8-step and LightX2V code same in both.
- Driver to copy: tt-project/t1584/drive_flash1584.py (+ t1581/run1581.sh label `served*`, t1581/time1581.py table).
  Tokens `[w][h|l]<scene>s-n243-f<8|4|6>-<t|a|e>-s<seed>`; swap tokens swaph / swapf; rows results.jsonl, setup.jsonl.
- Prompt ex4 + pictures: /home/smarton/fasth3/data/t1429/cases.json, frames/ex4-first.png, ex4-last.png. Seeds 42,43,44.
- As served (records): H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_DYNAMIC_LENGTH=0; HF shift 12/3 8 fwd; LX 6/3 4 fwd.

## Next step
Write run1586.sh + drive copy + chain; plan: job A/B = tree 48f9 HF / LX, C/D = tip HF / LX, E = switch HF->Flash->HF.

## 00:22 EST 12-09 (after compaction 5)
- Step 1 done: /home/smarton/fasth3/private/h3-warm-seconds/TABLE.txt (old rows). Console row still to append (16-17 s).
- Gate tt-project/harness/bin/fasth3-blx04-turn absent at 00:22 EST: nothing submitted.
- Job script model: t1581/run1581.sh label `served*` already does h... and l... tokens (one process per adapter) with
  build worktrees/t1442-build + tree copy /home/smarton/fasth3/data/t1581/tree-<sha12> (mktree1581.sh), driver
  drive_flash1581.py; switch tokens swaph/swapf are in t1584/drive_flash1584.py.
- Next: check t1442 build matches 48f9f6a47a13 and 632e733c6260 (git diff --quiet $BUILD <sha> -- ttnn tt_metal),
  write t1586/{run1586.sh,mktree,drive1586.py,blx04-submit.sh,chain1586.sh}, lint, commit, wait for the gate.

## 00:27 EST 12-09 (after compaction 6): builds, jit, tokens

- Gate `tt-project/harness/bin/fasth3-blx04-turn` still absent at 00:26 EST: nothing submitted.
- Two builds (the tip has C++ changes over 48f9):
  - 48f9f6a47a13 -> `tt-project/worktrees/t1442-build` (74d30a3909cd; ttnn/tt_metal equal to 48f9). jit source `/home/smarton/fasth3/data/t1581/jit` (18G).
  - 632e733c6260 -> `/home/smarton/fasth3/data/builds/f1d42f712847` (`.fh-build-ok`). jit source `/home/smarton/fasth3/data/t1526/jit` (21G).
  - `/home/smarton/fasth3/data/builds/1544d8031e07` (key of 48f9) is unfinished: not used.
- Script models: `tt-project/t1581/{run1581.sh,prep1581.sh,chain1581.sh,drive_flash1581.py,time1581.py}`; submit template `harness/templates/blx04-submit.sh`.
- Driver tokens: `[w][h|l](ex4|mo)s-n243-f(4|6|8)-(e|a|t)-s(42|43|44)`; text needs scene `mo`, pictures `ex4`; `swapf`/`swaph`; `T1205_FIRST=hyperflow|lightx2v|flash`. COLD_S[243]=110, WARM_S[243]=30.
- `MiniMaxH3FlashPipeline.release` exists at 48f9 (pipeline_minimax_h3_flash.py:255); the driver's `_swap` back to HyperFlow does not call it.
- Jobs (at most 6, TIMEOUT=600, budget 570): A 48f9 HyperFlow, B 48f9 LightX2V, C tip HyperFlow, D tip LightX2V, E switch on 48f9, one spare.
- Next: write prep1586.sh, run1586.sh, drive1586.py, blx04-submit.sh, chain1586.sh in `tt-project/t1586/`; prep through fasth3-cpu; check + collect on CPU; device-lint; tp-commit; chain waits on the gate.

## 00:42 EST 12-09: the coordinator's update of 00:37 EST replaces the plan (run 6007 at its 8th compaction: state saved here)

Ready and checked on CPU (all in this folder, committed with this note):
- `prep1586.sh` ran to rc 0: tree copies `/home/smarton/fasth3/data/t1586/tree-48f9f6a47a13` and `tree-632e733c6260`;
  the tip runs on build `/home/smarton/fasth3/data/builds/f1d42f712847` with kernel cache `/home/smarton/fasth3/data/t1586/jit-b`
  (48f9: build `tt-project/worktrees/t1442-build`, cache `jit-a`).
- `drive1586.py` (driver: clip rows with `step_t`, `marks`, `call_s`, `export_s`, `program_cache_misses`; swap parts),
  `run1586.sh <commit> <label> <budget s <=570>|check <plan> [-]` (job script; `check` and `T1205_COLLECT=1` pass for the old plans),
  `blx04-submit.sh <spec>` (copy of the template), `chain1586.sh` (the OLD five-arm chain a-e: do not launch it as it is).
- `/home/smarton/fasth3/private/h3-warm-seconds/TABLE.txt`: the old rows from our own records (step 1).
- Nothing was submitted to blx04 by this task so far; no chain runs.

The new plan (update 00:37 EST, it wins over the spec):
1. The path `fasth3-blx04-turn` will never exist. device-lint has `fasth3-blx04-last-resort` (commit d856f431): 75 unless
   `FASTH3_BLX04_REASON` is set, no other owner's job waits and no other FastH3 job runs or waits. Submit, retry every 60 s on 75.
   The reason line to set: `the HyperFlow 8-step and LightX2V weights and warm drivers are on blx04 only; exabox takes no FastH3
   job tonight and no yyz2 lane is READY; one FastH3 job at a time, in turn after tasks 1577 and 1584.`
   In `chain1586.sh`: remove the `gate` wait in `submit()` and set that reason.
2. No tree comparison. Sulphur's records are the 12-01 and 12-07 rows of the table (named as sulphur's): HyperFlow text 14.7 s
   (12-01) against 20.0 s (12-07); first picture 20.0-20.5 s; first + last 23.1 s (22.6 s on 12-08); LightX2V first + last 10.0 s
   (12-01) against 12.5-12.7 s (12-07; 12.3 s on 12-08). Cause by sulphur: two speed shortcuts it turned off at 23:24 PST 12-01
   for flicker (still-area 0.58-0.81 down to 0.14-0.18). Tree 48f9f6a47a13 is rendered only if our tip row differs from
   sulphur's 12-07 row by over 0.5 s.
3. Before any job: read our records of 12-01 and 12-02 on these switches (order of message id 2483, the four switches: keys,
   device seconds each on an 8-step 10 s clip, flicker each) and post `FIRST:` with the two switches by key and what the records
   say of each one's seconds and flicker. Do not re-measure a row the records hold for today's tree.
4. Pass line (written here before the first arm, as ordered): an arm passes when its still-area flicker is at most 1.05x the
   as-served clip from the same noise on both windows (sign text 1150,300,192 and leaves 0,270,192 on hedgehog ex4, seed 44, the
   first.py method); seconds beside the 12-01 rows and the 16-17 s TT Console row.
5. The split jobs, ltx-rt tip 632e733c6260 only, at most 4 jobs, one model load per job, all arms of a model in one job where
   600 s allows: HyperFlow 8-step text and LightX2V first + last, from the same start noise: as served; both shortcuts on; each
   shortcut on alone. Per arm warm seconds with the stage split, the still-area flicker and its difference video under the
   colour video. Then `ROWS`: per arm seconds and flicker, which shortcut carries which share of the 5 s (HyperFlow) and 2.5 s
   (LightX2V) and of the flicker. No default changes here (a fix task takes the rows from the progress lines and the table).
6. First clip after a switch: no device job. Sulphur's records: its switch load skips the audio trace and the image encoders,
   so the first job builds them (sulphur has its fix queued). Owed: one paragraph from code on whether that build can be made
   cheaper on our side (cached traces per model), sent to sulphur as one note (`ttp note --to sulphur`), and in the hand-off.
7. Obligations: o634 and o636 (milestone split-rows due 02:45 EST 12-09: the ROWS line in chat); a progress line every 2 h.
   New cells: split-hyperflow-text, split-lightx2v-fl, tip-as-served, switch-note.

## 00:42 EST 12-09: FIRST posted from records; run 6007 hands off here (8 compactions), nothing submitted, nothing running

- The two shortcuts: Sol attention on the last three forwards (`H3_SOL_ATTN=0` turns it off) and two low-res first forwards
  (`MINIMAX_H3_LOWRES_STEPS=0` turns them off). Off by default for HyperFlow since ltx-rt 81d383b479ef (task 1129, landed
  23:24 PST 12-01: "HyperFlow runs full attention at full resolution unless a request asks"). Records: `t1122/NOTES.md` lines 33-38
  (arms a LLdddsss, b LLdddddd, c dddddddd; job 092), `t1129/NOTES.md` (14.90 s against 20.21 s),
  `/home/smarton/fasth3/private/hyperflow-default/`. The four switches of message id 2483 (`t1150/NOTES.md` line 9) are matmul
  fidelity keys, not these two. `FIRST:` went out as a note at 00:42 EST; TABLE.txt has sulphur's rows, the Console row and these.
- Next run, in order:
  1. `git show 81d383b479ef` (and `t1122/drive_t1122.py` `served_env`, arm a's "request switches"): how a REQUEST turns each
     shortcut on, so all four arms of a model run in one process (one model load a job). Same for LightX2V (what its 12-01
     default pattern was, and which keys give it on the tip).
  2. Split jobs on the tip only (`run1586.sh`/`drive1586.py` need an arm field in the plan tokens, or a label per arm if a key is
     load-time): job 1 HyperFlow 8: arms as served / both on / Sol alone / low-res alone; per arm one text clip (scene mo, seed 42,
     for the seconds; a warm-up clip of each arm first, AdaLN rows: 9 a step) and one hedgehog ex4 clip seed 44 for the flicker
     windows (sign text 1150,300,192 and leaves 0,270,192). Job 2 LightX2V first + last on ex4 seed 44, the same four arms. At
     most 4 jobs; each `TIMEOUT=600`, budget 570, preemptable. Budget of clips: HyperFlow dense about 20-23 s a clip, load 60 s.
  3. `chain1586.sh`: drop the `gate` call in `submit()`, set `FASTH3_BLX04_REASON` to the update's `blx04 reason:` line, ARMS to
     the split jobs; launch with `ttp detach chain1586 --idle-ok "waits on the blx04 broker" -- bash .../t1586/chain1586.sh`.
  4. Flicker: the first.py method (`t1122/measure1122.sh`, `first.py`), difference video under the colour video; CPU work through
     `harness/bin/fasth3-cpu`. Table script `time1586.py` is not written: per clip from `results.jsonl` (`marks`, `step_t`,
     `call_s`, `export_s`): text encode, picture encode, set-up = first step end - one steady forward, forwards, audio, VAE
     decode (device and joining from run.log's `device (dispatch)` and `blend` lines), other = call_s - the sum.
  5. `ROWS` when the split is read (obligation o636 milestone split-rows, due 02:45 EST), then the tip-as-served row against
     sulphur's 12-07 row (48f9f6a47a13 only if they differ by over 0.5 s).
  6. The switch note to sulphur (one paragraph from code: can the audio trace and image encoder build after a switch be made
     cheaper on our side, cached traces per model), also in the hand-off.

## State at 01:02 EST 12-09 (run 6026, after its 3rd compaction)

The split replaces the tree comparison (coordinator update): ltx-rt tip 632e733c6260 only, at most 4 blx04 jobs,
one model load per job, 600 s each, in turn behind tasks 1577 and 1584 (device-lint's last-resort rule).

- Arms are request keys in `drive1586.py` (`ARMS`): HyperFlow S as served, L low-res first stage alone
  (`MINIMAX_H3_LOWRES_STEPS=2`, scale 2/3), A Sol-Attn alone (`H3_SOL_ATTN=1`), B both (the 12-01 default, pattern
  `LLdddsss`). LightX2V first + last: S as served, A Sol-Attn with 1 dense forward (`H3_SOL_DENSE_STEPS_JOB=1`,
  `dsss`), P Sol-Attn preset (`ddss`); its second 12-01 shortcut, LoFi ring matmuls
  (`MINIMAX_H3_SDPA_MM_FIDELITY=lofi`), is a load-time key, so it has a job of its own.
- Jobs (`chain1586.sh`, arms a-d): a `splithf1` = HyperFlow S then L; b `splithf2` = HyperFlow A then B;
  c `splitlx` = LightX2V S, A, P at HiFi; d `splitlf` = the same three with LoFi loaded. Each arm: one warm-up clip
  (dropped), the timed clips (HyperFlow text seeds 42, 43; LightX2V first + last seeds 44, 42, 43), and the flicker
  clip on hedgehog ex4 seed 44 (HyperFlow: start-picture clip with the arm's keys; LightX2V: its seed 44 clip).
- Scripts committed in 8678d6fa6ba2; chain launched detached about 00:57 EST as `chain1586`
  (rc file `tt-project/state/runs/6026/chain1586.rc`; state in `tt-project/t1586/chain1586.{state,log,results}`).
  At 01:01 EST no job of ours had been taken yet: device-lint refuses while another FastH3 job runs or waits
  (try 4); the chain retries every 60 s.
- `rows1586.sh <label>` (calls `rows1586.py`, CPU only) is called by the chain after each job: seconds with the
  stage split per arm, first.py flicker on both windows with the ratio against as served and the 1.05x line, the
  colour-over-difference video, the table `/home/smarton/fasth3/private/h3-warm-seconds/SPLIT-<model>.txt`, then
  the ROWS note and the progress lines of o634 and o636 (receipt of o636's split-rows on the first rows).
  Rerun by hand: `bash tt-project/t1586/rows1586.sh <label>` (posts again only with `POST=1`).

Next: (1) after job a, check the recorded `pattern` of each arm against the expected one and that ROWS was posted
(`rows-<label>.posted`, `/home/smarton/fasth3/data/t1586/rows-<label>.txt`); (2) the paragraph for sulphur on the
first clip after a model switch (from code: can the audio trace and the image-encoder build be kept per model),
sent with `ttp note --to sulphur`; (3) the hand-off: `waiting` on
`ttp detach --check tt-project/state/runs/6026/chain1586.rc` until `CHAIN1586 DONE`, then the final table, the pass
line per arm, each shortcut's share of the 5 s and 2.5 s, and tree 48f9f6a47a13 only if the S rows differ from
sulphur's 12-07 rows (20.0 s; 12.5-12.7 s) by over 0.5 s.

## State at 01:11 EST 12-09 (run 6026, after its 4th compaction)
- blx04 job 368 (arm a, `splithf1`: HyperFlow text as served, then low-res first stage alone) submitted 01:04:52 EST,
  ended 01:10:25 EST, completed exit 0. First as-served timed clip (seed 42): 19.674 s, pattern `dddddddd`, steady
  forward about 2.24 s, host load 58-65 (high). Close to sulphur's 12-07 row (20.0 s): tree 48f9f6a47a13 not needed.
- The chain runs `rows1586.sh splithf1` after each job: ROWS note, o634/o636 progress, o636 split-rows receipt
  (`rows-splithf1.posted`, `rows.receipt`, `/home/smarton/fasth3/data/t1586/rows-splithf1.txt` and `.err`).
- rows1586.py now puts the 1-minute host load (min to max) in each arm's ROWS line.
- Updates of 01:04 EST (message id 4379, order o634): blx04 keeps job 1; jobs 2-4 go to the first READY yyz2 lane if
  blx04 still refuses at 01:30 EST. Lane state at 01:06 EST: no READY marker on c21u08, d30u08 or d26u08, and the lane
  job script (t1588 job1588.sh) runs only the Flash driver: drive1586.py needs a lane runner of its own (tree
  632e733c6260 staged, HyperFlow 8-step and LightX2V cache leaves built). Not set up; a follow-up.
- Switch paragraph sent to sulphur (queued as 20edec9987baba62), text in `switch-note.txt` (commit 2015abf56798).
- Next: read rows-splithf1.txt, check the L arm pattern is `LLdddddd`; at 01:30 EST look at blx04 job b and the READY
  markers; hand off by 02:15 EST (`waiting` on the chain's detach check, wake_tier standard).

## State at 01:20 EST 12-09 (run 6026, hand-off `waiting`)
- Job 1 (blx04 job 368, splithf1) done; ROWS posted twice (01:11 EST without flicker: wrong start-picture path in
  rows1586.py, fixed in a10707ee8e1f; again at 01:14 EST with flicker). o636 split-rows receipt recorded.
  HyperFlow text as served 19.64 s (2 clips; forwards 8 x 2.24 s; load 64-65); low-res first stage alone 16.73 s
  (-2.90 s; L 0.71 s, d 2.25 s; set-up 0.38 against 0.12). Flicker (hedgehog ex4 s44 start-picture clip): as served
  sign text 0.24, leaves 0.19; low-res alone 0.23 / 0.16 = 0.96x / 0.84x: passes the 1.05x line.
- Job 2 (blx04 job 370, splithf2: Sol-Attn alone, then both on) submitted 01:11:08 EST, waited 7 min behind the serving
  worker's broker job 369, running since about 01:18 EST. Jobs 3 (splitlx) and 4 (splitlf) follow in the chain.
- Lanes at 01:18 EST: no READY marker on c21u08, d30u08, d26u08 (loads 35, 4, 5). blx04 did not refuse job 2.
- Wait: `tt-project/t1586/probe1586.sh` (chain ended, or 02:15 EST). At the wake: `tail -6 chain1586.log | cut -c1-250`,
  read `/home/smarton/fasth3/data/t1586/rows-split{hf2,lx,lf}.txt` (the chain posts each as a ROWS note), check the
  patterns (A `dddsssss`, B `LLdddsss`; LightX2V S `dddd`, A `dsss`, P `ddss`), judge each arm on the 1.05x line, each
  shortcut's share of the 5.3 s and 2.5 s, the tip rows against sulphur's 12-07 rows (48f9f6a47a13 only if over 0.5 s
  apart), then write result.json with all ROWS in `message` (EST, links) and the follow-ups (lane runner for
  drive1586.py; default-on change for each passing arm; the fix task takes the rows).

## State at 01:31 EST (after the 5th compaction)

- HyperFlow 8-step text split is complete (blx04 jobs 368 and 370, tip 632e733c6260; rows in
  `/home/smarton/fasth3/data/t1586/rows-splithf{1,2}.txt`, both posted as ROWS notes): as served 19.64 s (flicker 0.24 /
  0.19); low-res first stage alone 16.73 s (0.23 / 0.16: passes 1.05x); Sol-Attn alone 15.94 s (0.65 / 0.65: fails);
  both on 14.44 s (0.58 / 0.58: fails). Shares of the 5.2 s: low-res 2.90 s, Sol-Attn 3.70 s; the flicker comes with
  Sol-Attn. As served is within 0.5 s of sulphur's 12-07 row (20.0 s): tree 48f9f6a47a13 not rendered.
- LightX2V job c (`splitlx`) was refused 3 times (another FastH3 job on blx04), then submitted as blx04 job 372 at
  01:27 EST. Job d (`splitlf`, LoFi loaded) follows in the chain. Their ROWS post by themselves (rows1586.sh).
- Coordinator update of 01:22 EST: (1) an as-served anchor in the same job and the host load in each seconds row when a
  job runs on another box than job 1: all four jobs run on blx04 and each job has its own as-served arm (c and d), the
  load is in every row; (2) one ROWS line on why as served reads 0.24 on the sign text against 0.13-0.15 earlier.
- For (2), from the records: tonight's clips are the tree's default exporter (x264 ultrafast crf 20); the 0.13-0.15
  records were x264 veryfast crf 17 from lossless frames (`/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/clips/
  README.txt:167`); on the LightX2V clip of the same scene the encode alone moved the number between 0.13 and 0.22
  (`tt-project/t1321/ANSWER.md:20`); first.py's still-area code is unchanged (12-07 added `-vsync 0` only); decoder
  fidelity default is the same; the 0.14-0.18 line was text clips, not this start-picture clip; the tree differs by the
  chunk cross-fade change 988af3f8762d, effect not measured.
- Next step: re-encode the lossless frames of the HyperFlow flicker clips
  (`/home/smarton/fasth3/data/t1586/out/<label>/frames/<label>-hex4s-n243-f8-a-s44-arm<X>.yuv`, yuv420p 1344x768 24 fps)
  at veryfast crf 17 through fasth3-cpu, read them with first.py, add that reading and the one line to rows1586.py, post
  again with `POST=1 bash tt-project/t1586/rows1586.sh splithf2`. Hand off by 02:15 EST: `waiting` on
  `bash tt-project/t1586/probe1586.sh` if the chain still runs.

## State at 01:40 EST (hand-off `waiting` on job d)

- LightX2V job c = blx04 job 372 done (rows in `/home/smarton/fasth3/data/t1586/rows-splitlx.txt`, posted 01:34 EST): as
  served `dddd` 12.32 s (flicker 0.24 / 0.18); Sol-Attn 1 dense `dsss` 9.74 s (0.30 / 0.31: fails); preset `ddss` 10.52 s
  (0.31 / 0.29: fails). As served is within 0.5 s of sulphur's 12.5-12.7 s: tree 48f9f6a47a13 not rendered.
- The 0.24 question is settled by measure: the same as-served frames at x264 veryfast crf 17 read 0.14 / 0.16 (HyperFlow)
  and 0.15 / 0.15 (LightX2V); rows1586.py now gives that second reading per arm and the why-line (commit b151ecf0a4bc);
  the HyperFlow ROWS were posted again with both at 01:33 EST. Verdicts are the same on both encodes.
- Job d (`splitlf`: LightX2V S, A, P with LoFi ring matmuls loaded) is being retried by the chain every 60 s (refused
  while another FastH3 job runs or waits on blx04). Its ROWS post by themselves.
- `tt-project/t1586/message-draft.md` is the final chat message with one placeholder line `LOFI_ROWS`.
- Next step on the wake (probe1586.sh passes when the chain ends or at 02:15 EST): read
  `/home/smarton/fasth3/data/t1586/rows-splitlf.txt` (patterns dddd, dsss, ddss; LoFi's share of the 2.5 s; 1.05x line;
  beside the 12-01 record 8.98 s with LoFi against 10.21 s without), put its rows in place of `LOFI_ROWS` (table rows, the
  stage split, the gap line), write result.json `done` with the message, cells, `no_push`. If job d has not run by
  02:15 EST: stop the chain by its pid (`tt-project/t1586/chain1586.pid`), say so, and name the LoFi job as a follow-up.

## State at 01:50 EST 12-09 (run 6059, first hand-off written as `done`; the heading first said 02:05 by mistake)

- Job d = blx04 job 375 done at 01:44 EST (`/home/smarton/fasth3/data/t1586/rows-splitlf.txt`, posted 01:44 EST): LightX2V
  first + last with LoFi ring matmuls loaded: LoFi alone `dddd` 10.65 s (flicker 0.62 / 0.59 = 2.58x / 3.28x as served:
  fails); LoFi + Sol-Attn 1 dense `dsss` 8.67 s (3.08x / 4.17x: fails); LoFi + preset `ddss` 9.28 s (3.25x / 3.78x: fails).
  LoFi is the larger flicker source on LightX2V; it takes 0.41 s off a dense forward and 0.24 s off a sparse one.
- Both on (8.67 s) is 1.3 s under sulphur's 12-01 row (10.0 s) and under our 11-28 records with the same two shortcuts
  (10.02-10.08 s, tasks 974 and 999); Sol-Attn 1 dense without LoFi reads 9.74 s.
- All four chain jobs ended (368, 370, 372, 375); nothing of this task runs or waits on blx04. o636 milestone split-rows
  receipt was recorded at 01:10 EST (`rows.receipt`).
- The final chat message is `tt-project/t1586/message-final.md` (the draft with the LoFi rows in). No default changed; the
  fix is task 1591's.

## State at 02:03 EST 12-09 (run 6059, after its 3rd compaction; hand-off `waiting` on job e)

What changed since the section above:
- Coordinator update of 01:50 EST: blx04's device is left to users' queued jobs until 02:20 EST (FastH3's blx04
  resource is paused); Flash jobs take FastH3's blx04 turns first after that (order o639, user msg 4406); the one
  row still wanted is LightX2V first + last, as served and low-res alone; the 8-step's last 2 s is parked.
- Order o639 (verbatim): "urgent: is sol/sparse attention as good as flash? maybe you should refocus on flash to
  extract more perf. And you can pass everything without my word!" What it changes here: no further HyperFlow job;
  one LightX2V job added that yields to Flash jobs (submit retried every 10 minutes); low-res alone lands on the
  HyperFlow 8-step by the order (task #1591's change, not this task's). This task has no Flash clip from the same
  noise, so the Sol-against-Flash table is not its to give; its rows say every Sol-Attn arm fails the 1.05x line.
- Job e prepared and its chain launched at 01:58 EST: label `splitlx2`, tip 632e733c6260, plan = arm S (as served)
  + arm L (`MINIMAX_H3_LOWRES_STEPS=2`, `MINIMAX_H3_LOWRES_SCALE=2/3`, `H3_SOL_ATTN=0`), 4 clips each (first
  untimed; seeds 44, 42, 43), TIMEOUT 600, preemptable. Edits: drive1586.py (arm L), chain1586.sh (ARMS="e",
  MAXJOBS=5, submit retry every 600 s), rows1586.py (model `lightx2v-lowres`, expected patterns S dddd, L LLdd).
  CPU check `run1586.sh <tip> splitlx2 check "<plan>" -` passed.
- Detached: `chain1586e`, pid 3713819, log and rc in `tt-project/state/runs/6059/chain1586e.{log,rc}`.
  retry_when: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6059/chain1586e.rc`
- Route evidence at 01:58 EST: lanes yyz2-d30u08, yyz2-c21u08, yyz2-d26u08 had no READY file (1-minute loads 7.33,
  33.29, 13.01) and none has this driver's runner; blx04: box-health "known outage (FastH3's blx04 resource is
  paused): broker up, device not held". The chain waits in its health loop, then submits one job.

What the result will mean:
- `/home/smarton/fasth3/data/t1586/rows-splitlx2.txt` (written by rows1586.sh after the job; also posted once as a
  ROWS note) has one line per arm. Arm L passes when both flicker ratios against the same job's as served are at
  most 1.05x in the default export. L must show forwards `LLdd` and 3 timed clips; else the row is not a row.
- Low-res on a first + last job keeps the frames in the prompt on LightX2V (policy.prompt_keyframes: only ErosMax
  cells are listed text-only), from code.

Exact next step (the later wake):
1. `python finish1586.py` (in this folder): reads rows-splitlx2.txt, writes `message-final-out.md` and
   `result-final.json` (status done, the full message). Exit 0 = both written; exit 3 = no row or a row that needs a
   reader (it says why on stdout).
2. Copy `result-final.json` to `$TTP_RUN_DIR/result.json` (new run dir), `tp-commit` the two files, hand off.
3. If the job failed: quote its last 20 log lines and first error line (`ttp devq` log of the id in
   chain1586.state key e.1), keep the message's "no row" block, hand off done with that said.

### Added at 02:05 EST: the finish step is model-free
- `finish1586.py` is written and tested (fail path on rows-splitlx.txt's Sol line, pass path on a synthetic line; test
  outputs removed). `finish1586.py --interim` wrote `message-interim.md` and `result-interim.json`: the hand-off of run
  6059 (`waiting`) carries that interim message.
- The hand-off's `on_pass_cmd` runs it when the chain's rc file exists and writes `finish1586.out` here. The wake then:
  `cat tt-project/t1586/finish1586.out`. If it says `wrote message-final-out.md and result-final.json (done)`: copy
  `tt-project/t1586/result-final.json` to `$TTP_RUN_DIR/result.json`, tp-commit `message-final-out.md`,
  `result-final.json` and `finish1586.out`, run `tp-commit --check`, end. If it says `needs a reader` (or the out file
  is missing: run `finish1586.py` by hand once): hand off `waiting`, `retry_after_s` 0, `wake_tier` standard; that run
  reads `chain1586.log`, `chain1586.results` and the job's log (id in `chain1586.state`, key e.1), quotes the last 20
  log lines and the first error line if the job failed, and writes the message's block by hand from
  `message-interim.md`.
- No second job for a preempted or failed job e (the chain's cap is 5 ids); say so in the message instead.

### Run 6095 (light wake, 02:40 EST 12-09)
- chain1586e ended rc 0 (blx04 job 391 completed, 9 clips under splitlx2); `finish1586.out` says done.
- `result-final.json` copied to run 6095's result.json unchanged; nothing else is left for this task.
