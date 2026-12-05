# Task 1332: old Eros (h3-10eros, q7a) against TT Console's detail row

Times are PST (12-05). Run 4831.

## Read so far (no device job needed)

- NO2P (06:08): the two-pass keys do not run on old Eros's file. CPU host check on ltx-rt f08d45a1ebf1:
  `ValueError: MINIMAX_H3_REFINE_STEPS: no refine pass for a file with PDD heads or step endpoints`
  (pipeline_minimax_h3.py:3054). Log: /home/smarton/fasth3/private/blur-olderos/hostcheck.log.
  Cells fl-2p-4p3, fl-2p-3p1, fl-2p-card-sampler, web-2p-8p3 cannot run.
- Rule files (written before the reads they judge, chmod 444): /home/smarton/fasth3/private/blur-olderos/
  RULE-OLDEROS.txt (whole frame, 06:04; now the second view) and RULE-OLDEROS-FUR.txt (fur window, 06:31; the pass line).
- Fur window BOX=100,330,320,240, MARGIN=16, perframe.py sha256 21c036a2..., raw export, three-seed mean, frames 8/24/120:
  Console 2.39 / 2.45 / 2.31 (reproduced exactly); line 2.09 / 2.15 / 2.01.
  Task 1315's arms, raw: served 1.20/1.45/1.13; +1 forward from 0.279 1.47/1.67/1.09; from 0.444 1.44/1.59/1.08;
  from 0.631 1.34/1.49/1.08; card's 8 Euler 1.52/1.62/1.29; hifi matmuls 1.27/1.38/1.18; hifi + forward from 0.444
  1.74/1.79/1.22; hifi + 8 Euler 1.67/1.63/1.41. None reaches the line on the raw export.
  Rows: /home/smarton/fasth3/private/blur-olderos/fur/ (fur1332.sh).

## The new one-pass arms (coordinator update 06:35; written before the job)

Old Eros's file carries one head per interval of a 32-interval grid (PDD). The tree plans a run on integer nodes of that
grid only (comfy_h3.pdd_plan: the heads of the intervals a step crosses are summed with the step's sigma weights), so a
step can start only at a node. Video sigma of a node at shift 12 (audio follows its own shift; the job logs both):

| node | 0 | 8 | 12 | 16 | 24 | 28 | 30 | 31 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| video sigma | 0.999 | 0.972 | 0.951 | 0.922 | 0.799 | 0.631 | 0.444 | 0.279 | 0 |

Sigma 0.35 and 0.2 are not nodes: the nearest are 0.444 (node 30) and 0.279 (node 31, the last node above 0).

| arm (token) | cell | label | nodes | video sigmas | forwards | noise draws |
|---|---|---|---|---|---|---|
| served (sv; task 1315's clips) | fl-served | q7a | 0 8 16 24 32 | 0.999 0.972 0.922 0.799 0 | 4 | 1 |
| g31 | fl-regrid-4 | q7a | 0 12 24 31 32 | 0.999 0.951 0.799 0.279 0 | 4 | 1 |
| g30 | fl-regrid-4 | q7a | 0 12 24 30 32 | 0.999 0.951 0.799 0.444 0 | 4 | 1 |
| p3031 | fl-two-low | q7a | served, then 30 31 32 | ... 0, re-noise to 0.444, 0.279, 0 | 4 + 2 | 2 |
| p31 under q7ah | fl-p279-hifi | q7ah | served, then 31 32 | ... 0, re-noise to 0.279, 0 | 4 + 1 | 2 |

- g31 is the coordinator's example grid exactly. g30 stands for "about 0.35": 0.444 is the only node between 0.279 and 0.631.
- p3031 stands for "0.444 then 0.2": the second forward starts at 0.279, the lowest node.
- q7ah = the pruned-file speed defaults off: MINIMAX_H3_QKV_MM_FIDELITY, _FF_UP_MM_FIDELITY, _SDPA_MM_FIDELITY = hifi2 and
  MINIMAX_H3_AGMM_MODE=accurate (load switches, so its own job).
- How the driver does it (drive_t1332.py, no tree change): a hook on `_build_schedulers` re-plans the 4 forwards on the
  arm's nodes with the tree's own `pdd_plan` and sets `_pdd_active`; the refine arms use task 1315's hooks on
  `_refine_schedulers` / `_denoise_refine` with a node list (one extra noise draw at the tree's refine seed).
- Clips: case ex4 first+last-frame, 10 s (243 frames) 1344x768, seeds 44, 42, 43. Start noise must equal task 1315's:
  s44 66c38c4a09d8, s42 86f4a49fd5b0, s43 bf2f6280ec4b (the records' `noise_sha256`).
- Data: /home/smarton/fasth3/data/t1332 (prep1332.sh: reflink copies of task 1315's tree, caches, pictures).

## Jobs

Both submitted 06:56 PST through blx04's broker (blx04-submit.sh, preemptable, TIMEOUT 600; never 1200), each by its chain
(chain1332.sh with chainlib's chain_job; a relaunch of the same chain adopts the job from its .state file).

| chain | broker job | label | plan | max jobs | end marker |
|---|---|---|---|---|---|
| c1332q7a | 759 (first) | q7a | ex4fl-10-g31, -g30, -p3031 x seeds 44, 42, 43 (9 clips; each arm's first clip in a process is untimed) | 3 | tt-project/t1332/c1332q7a.done |
| c1332q7ah | 760 (first) | q7ah | ex4fl-10-p31 x seeds 44, 42, 43 (3 clips) | 2 | tt-project/t1332/c1332q7ah.done |

- Chain logs: tt-project/t1332/<chain>.log, .state, .results, .ran. Broker logs: /var/log/tt-device-broker/2026-12-05_1456*_759.log, _760.log.
- Clips: /home/smarton/fasth3/data/t1332/out/q7a and /out/q7ah as <label>-ex4fl-10-<arm>-s<seed>.{yuv,aud.npy,json} (the record is written last).
- 07:14 PST: both still queued behind other projects' jobs; nothing rendered.
- A failed job: quote the last 20 lines of its broker log and its first error line before naming a cause.

## CPU post step (detached; no device)

`post1332.sh loop` (ttp detach, name post1332 or post1332b; log and rc in the run folder of run 4831) makes a pass whenever a new
clip is complete and a last pass once both chains ended, then writes /home/smarton/fasth3/private/blur-olderos/log/post.done.
A pass (every step skips what is done; `post1332.sh pass` re-runs one by hand):
1. measure1332.py export (a copy of task 1315's measure script): raw and sharpened mp4 of each new clip -> blur-olderos/clips/
2. fur1332.sh: perframe.py rows, fur window -> blur-olderos/fur/, whole frame (`BOX= OUT=pf16`) -> blur-olderos/pf16/
3. head1332.py -> head.jsonl; measure1332.py rows -> rows.jsonl; measure1332.py pair against task 1315's served clip of the seed -> pairs.jsonl
4. sheet1332.py: crops/fur-new-s<seed>-f{8,24,120}.jpg (Console, served, g31, g30, p3031, h-p31), crops/fur-old-s<seed>-*.jpg
   (Console, served, p31, p30, p28, e8), crops/fur-hifi-s<seed>-*.jpg (Console, h-sv, h-p30, h-e8, served sharpened, e8 sharpened);
   first/first-s<seed>-<arm>.jpg (frames 0-11, served on top, arm below)
5. furtable1332.py -> TABLE-FUR.txt and rows-fur.json (the judged view; TABLE-OLDEROS.txt is the whole-frame view of 06:20)

Looks made so far (AI looks, no person; self-test sheets of seed 44 from task 1315's clips, blur-olderos/selftest/):
- fur window at frame 24, 2x: Console's crop shows single strands on the chest fur; served, +1 forward from 0.279, the card's
  8 Euler and hifi + forward from 0.444 show soft fur with no single strands; the served sharpened export has more contrast
  but still no single strands. Console's pose differs (arm reaching left) but the fur stays inside the window.
- frames 0-11, served on top and the forward from 0.279 below: same pose at frames 0-2, no jump on seed 44.

## Run 4855 (07:20-07:35 PST 12-05): web-served rows, wait probe

- Housekeeping update of 07:20 PST: nothing was uncommitted (`tp-commit --check` listed none).
- Cell `web-served`: no clip rendered. Rows are measured on the chat's own clips made through serving
  (`/home/smarton/chat-run/cbench.sh`: `oe` = h3-10eros start-picture web job, `oe4` = first+last frame at 4 steps,
  the stream shape), serving's own export, same tool call as the fur rows. Script `web1332.sh`; table
  `/home/smarton/fasth3/private/blur-olderos/TABLE-WEB.txt`; rows in `fur/oe*-s*.txt` and `pf16/oe*-s*.txt`.
  Fur window, frames 8 / 24 / 120, fur flicker (line 2.09 / 2.15 / 2.01; Console 2.39 / 2.45 / 2.31, 2.07):
  web job, start picture 1.03 / 1.08 / 1.38, flicker 4.94; first+last frame 4 steps 1.20 / 1.36 / 1.12, 1.41;
  stream clip 1.22 / 1.34 / 1.09, 1.38. Whole frame: web job 0.91 / 0.87 / 0.67, flicker 2.28 (Console 0.82);
  first+last 4 steps 0.94 / 0.95 / 0.82, 1.16. These match the chat's own summary.json and its fur row (1.03 / 1.08 / 1.38).
  Our own served arm `sv` (raw export) reads 1.20 / 1.45 / 1.13 in the fur window: it reproduces serving's first+last-frame clip.
  The start-picture web job is the worst old Eros row: lower detail at frames 8 and 24 and 2.4 times Console's fur flicker.
  No step count was read from a job record: task 1311 read 4 forwards for both from serving's code.
- Wait probe `tt-project/t1332/wait1332.sh`: passes when the post step and the progress reporter of run 4831 ended,
  or when a chain driver is gone without its `.done` marker (then: read the chain's log and the broker log first).
- 07:28 PST: jobs 759 and 760 still queued, 2nd and 3rd behind running 757 (FastH3 task 1321) and 758 (another
  project). `WAIT20:` note sent.

## Run 4869 (07:40-08:15 PST 12-05): the read of the new arms, the verdict

- Chains: `c1332q7a.done` 0, `c1332q7ah.done` 0. Broker job 759 (q7a: g31, g30, p3031, three seeds, 9 clips kept) ended 07:34 PST,
  job 760 (q7ah: p31, three seeds, 3 clips kept) 07:36 PST. Post step ended 07:52 PST (`log/post.done`).
  Table section 8: all 12 clips ran the planned sigmas, start noise the same as task 1315's, no warnings.
- Table: `/home/smarton/fasth3/private/blur-olderos/TABLE-FUR.txt` (fur rule, the judged view; section 3 the whole-frame view).
- **F1: no old Eros arm reaches the fur line 2.09 / 2.15 / 2.01 on the raw export.** Three-seed mean, frames 8 / 24 / 120, raw:
  sv 1.20 / 1.45 / 1.13; p31 1.47 / 1.67 / 1.09; e8 1.52 / 1.62 / 1.29; h-sv 1.27 / 1.38 / 1.18; h-e8 1.67 / 1.63 / 1.41;
  g31 1.56 / 1.91 / 1.17; g30 1.48 / 1.72 / 1.15; p3031 1.77 / 2.12 / 1.25; h-p31 1.72 / 1.85 / 1.18; Console 2.39 / 2.45 / 2.31.
  With the sharpen only (never a pass by itself): e8, h-e8, p3031. h-p31 with the sharpen reads 2.98 / 3.28 / 2.01 (table rounds 120 to short 0.00
  but prints miss: under 2.01 before rounding). g31 with the sharpen 2.66 / 3.25 / 1.88, served with the sharpen 1.96 / 2.37 / 1.84.
- Nearest arm: p3031 (served's 4 forwards, then re-noise to 0.444 and 0.279: 6 forwards). Short 0.32 / 0.03 / 0.76 raw; whole-picture flicker
  ratio 1.003 (F4 miss by 0.003), fur flicker 1.330 (under served's 1.407); luma -1.5 / -1.4 / -2.0 against served's -4.3 / -4.5 / -4.6;
  head row as served (D 13 | 0 | 0); 12.78 s denoise + decode, 4.78 s over the 8.0 s stream budget.
- The free arm: g31 (4 forwards on nodes 0 12 24 31 32, last step from sigma 0.279 instead of 0.799): 8.82 s against served's 8.83 s,
  fur +30% at frames 8 and 24, whole-picture flicker 0.915 of served, luma -2.0 / -2.2 / -3.4. But its motion differs from served
  (PSNR 24-26 dB) and on seed 44 the head sinks 24 px in frames 1-8 against served's 12: worse on the head row. Frame 120 unchanged (1.17).
- Why old Eros ends soft (the causes the order names, each with its arm): last-step sigma is a part (g31: +30% at 8 and 24, nothing at 120);
  more low-noise forwards add more (p3031) but not to the line; the card's own 8 Euler steps do not reach it either (e8 1.52 / 1.62 / 1.29);
  precision is not it (h-sv 1.27 / 1.38 / 1.18 against 1.20 / 1.45 / 1.13); the refine pass cannot run on this file (NO2P).
  Frame 120 reads 1.08-1.41 on every arm against Console's 2.31: the mid-clip softness is in the file, no step change moves it.
- AI looks (no person has watched a clip), `crops/fur-new-s{44,42,43}-f{8,24,120}.jpg`, all nine sheets:
  F3: Console's 2x crop shows single strands on the chest fur at all three frames on all three seeds. No old Eros arm does at any frame:
  served is smooth plush; g31, p3031 and h-p31 show a little more chest texture at frames 8 and 24 (clumps, not strands); at frame 120
  every old Eros arm is soft, eyes closed, and the arms are not told apart by eye.
  F5: the subject stays in the window on all sheets; on old Eros the hedgehog sits further right and smaller, so the window holds more
  smooth face and less chest fur than Console's: a part of the gap is content, not sharpness. Judged in place, not shifted.
  F6 (`first/first-s44-*-g31.jpg`, `-p3031.jpg`): no pose jump at frames 1-2 on either. p3031 follows served frame by frame; g31 opens the
  eyes about two frames later and the head sits lower (the head row above).
- Stop condition met: no further old Eros job. No VBench (no arm reached F1 raw). No note to sulphur (no arm passes every row).
- Choices left, for the coordinator to take to the chat as a proposal:
  1. ErosMax in old Eros's place: the chat's ErosMax stream clip reads 1.74 / 2.10 / 2.21 in the fur window (serving's sharpen on) and
     1.31 / 1.31 / 1.26 whole frame, flicker 1.117; old Eros's stream clip 1.22 / 1.34 / 1.09 and 0.94 / 0.93 / 0.79. Task 1328 has its arms.
  2. The export sharpen on old Eros as served: 1.96 / 2.37 / 1.84 (short 0.13 / 0 / 0.17), fur flicker 1.577 against 1.407 raw, whole-frame
     flicker 1.223 against 1.137: nearer, still under the line at 8 and 120, and more flicker.
  3. g31 with the sharpen: 2.66 / 3.25 / 1.88 (short 0.13 at 120), fur flicker 1.483, whole-frame flicker 1.127 (under served's raw 1.137),
     no time cost; open: the head row on seed 44 and that it changes the motion.
  4. p3031 with the sharpen for web jobs only (not streams): 3.00 / 3.65 / 2.04, +3.9 s a clip.

## Next step

None: the task ended with run 4869. Data and frames stay until 2026-12-12 (ledger entries 7375 and 7385).

## Hand-off (run 4869, 08:25 PST 12-05)
- result.json of run 4869: status done, 27-line message for the chat, receipt on o496 recorded. No arm passes; choices listed.
- Open, not settled here: serving's own old Eros clips read about -1 grey level against the start picture where our render of
  the served arm reads -4.3 to -4.6 (detail rows agree). Serving's checkout at 53b0d6c93 has a luma match (luma_fit) for test
  jobs only; cbench.sh does not ask for it. A follow-up (CPU-only read) is in the hand-off.
- The commit link in the 08:0x PST note does not resolve (feecad0b5b27 is on the local fasth3-opt branch only).
