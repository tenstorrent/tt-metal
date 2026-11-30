# t1048: slow-camera switch table (order o278, message id 1862)

no_push: renders, drivers and a table only. Nothing lands from this task.

## What runs
- Rule: `RULES.txt` (written 05:27 PST 11-30 before any clip was rendered, opened or scored; committed d5838c41fa9;
  sha256 5bc48068f48a85e11c28eec018bcf0754a8dae95ecc89722966ddda387f69284; never rewritten). Copy in the result folder.
- Arms: for each file (v1 Turbo `v1t`, Mystic 0.25 `v1tm025`) sampler (Euler, LCM by `MINIMAX_H3_SAMPLER=lcm`) x math
  (served, exact = the five fidelity switches) x attention (Sol = the tree default for this cell: 3 dense steps then 5
  sparse; dense = `H3_SOL_DENSE_JOB=1` for the request): 8 arms x 4 clips (cases 4 and 1 on wording s4, seeds 42, 43).
  The spec's cells are the four arms on Sol (the tree default); each also runs dense ("Sol off").
- Device: blx04 broker only, 600 s preemptable jobs, one model load a job. Labels in order: turbo-served (16 clips),
  turbo-exact (8 dense), turbo-exactsol (8 Sol), mystic-served, mystic-exact, mystic-exactsol.
  `run1048.sh <commit> <label>` is the job; `drive_t1048.py` the pytest driver (copied into the tree copy for the job);
  `chain1048.sh 044720054576` submits them with `chain_job` and resumes a label that ended with exit 7.
- After every job the chain runs `post1048.py numbers <file>` (CPU, `fasth3-cpu`, between jobs): copies clips to the
  result folder, measures them and the chat agent's reference clips with its shimmer.py and shimser.py, writes
  shimmer.jsonl, shimser.jsonl, times.json, judge.json, SWITCH.txt, index.html, and posts the file's rows as a note.
  After the last label: `post1048.py bgpairs`, `tt-project/t990/bgstab.py --pairs` (about 40 s a pair, 56 pairs), `page`.
- Raw data: /home/smarton/fasth3/data/t1048/ (ledger #6740). Result folder:
  /home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches/ (ledger #6741).
- Broker rank line `"1048": 2` in tt-project/harness/bin/fasth3-blx04-ranks.json (harness commit 17424ef2): REMOVE it at
  the final hand-off.

## State
- 05:45 PST 11-30: scripts written, input checks pass for all six labels, post script dry-run on made-up numbers.
  Chain launched as `ttp detach chain1048` (see chain1048.results for one line a job, chain1048.log for the detail).
- 05:43 PST 11-30: first job submitted, blx04 broker job 620 (turbo-served.1), behind jobs 616-619 of other tasks and
  projects (users and earlier jobs go first). Detached chain pid 1182086; its rc file:
  tt-project/state/runs/3796/chain1048.rc; job ids per try: chain1048.state. Plan note posted 05:46 PST.
- Hand-off of run 3796: waiting on the chain (probe: `tt-project/t1048/wait1048.sh`). No clip rendered yet.
- 06:02 PST 11-30: turbo-served.1 = blx04 job 620 ended exit 0 with 16 clips. The chain measures after each job.
- Update of message id 1875 (run 3805, about 06:10 PST): applied in `post1048.py` only.
  - Every arm is already written by the tree's default export = x264 ultrafast crf 20, no filter = serving's /v1
    path (`run1048.sh` unsets the LTX_EXPORT switches; the tree's `export_video_audio_yuv` default). No arm changed,
    nothing re-rendered.
  - SWITCH.txt line 1, each table header and index.html carry `export: /v1 path, x264 ultrafast crf 20, no sharpen`;
    the export is also read back from each measured file's own x264 settings line (judge.json `export_check`).
  - RULES.txt left as it is: clips of this task existed when the update arrived (job 620 ended 06:02 PST), and it
    already names the pipeline's own export (x264 ultrafast crf 20).
  - Extra rows, scoring only, kept out of the verdict: 'web export against /v1 export' = mysticw against mystic8e
    (same model, forwards, seeds) and turbow against turbo8e (also 6 against 8 forwards: said in the row). All 16
    clips are on disk with matching names and seeds; `numbers` copies and measures them like the other references.
  - Chili's clip seconds now come from its own job records (chat-run/ref/chili-jobs): records exist for seed 43 of
    cases 4 and 1 only; seed 42 of both has none, and the table's footnote names that.
  - The first-look note of job 620 was posted by the script as loaded before the change, so it has no export line;
    every later note and file has it.
  - Web rows now, without waiting for the chain: `webnote1048.sh` (detached in run 3805 as webnote1048, behind the
    chain's scoring by fasth3-cpu's one-process lock; web1048 of the same run is the same `numbers` call) measures
    the 8 web clips and posts one note 'result: web export against /v1 export ...'. Its log and rc:
    tt-project/state/runs/3805/webnote1048.{log,rc}. A rerun measures nothing twice.
- For the conclusion: the model card's v1.0 settings are quoted in
  /home/smarton/fasth3/private/dense-parity-v1t/card-workflow/CARD.txt ('The card's workflow settings ...': LCM/simple,
  8-12 steps, 10% VSA or 13% SLA sparsity on all blocks from 0.2, an upscale pass, shift 12 video / 3 audio).

## Next steps (the wake after `wait1048.sh` passes)
0. Check that the web note went out (`cat tt-project/state/runs/3805/webnote1048.rc` is 0 and its log has a WEB
   line); if not, run `tt-project/t1048/webnote1048.sh` once.
1. `cat tt-project/t1048/chain1048.results tt-project/t1048/chain1048.labels`; a label that did not end 0: quote the
   last 20 lines of its job log (`/home/smarton/fasth3/data/t1048/out/044720054576-<label>/batch/run.last.log`) and its
   first error line before naming a cause; rerun the label with `chain1048.sh 044720054576 "<label>" chain1048b`.
2. Read SWITCH.txt, judge.json (paths.bad must be empty; noise the same for all arms of a clip; `export_check`:
   ours.not_v1 empty and turbo8e, mystic8e, h3 all v1; the web rows measured on 4 clips each), the cross-check rows
   (a difference over 15% is named) and the reconcile gaps in times.json.
3. Write `conclusion.txt` in the result folder (which switch closes how much of the worst-tenth and spike-height gap
   for each file, its cost in render seconds, what is left; served defaults per cell; model card settings beside ours;
   like-for-like = Mystic 0.25 at 8 forwards), run `fasth3-cpu python -I post1048.py page`, check index.html plays.
4. `ttp note "result: ..."`, `ttp obligation receipt o278 "<evidence>"`, remove the ranks line (harness commit),
   result.json with the table in `message`, every cell named, `no_push`, the follow-up proposal if a switch helps.

## Run 3817 (08:00-08:50 PST 11-30): message id 1905, Turbo 6 forwards Sol against dense
- 8-forward chain ended 08:20 PST, fail=0, 64 clips, 56 background rows. Checks of the old step 0-2 done: web note rc 0,
  judge.json paths.bad empty, exports as expected.
- `conclusion.txt` written in the result folder (8-forward reading, the Mystic-8 answer, the proposal for the Mystic
  0.25 text 8-forward Sol cell, like-for-like and model card lines) and the page rebuilt; posted as a `result:` note
  at 08:42 PST. Reference labels in `post1048.py` name the attention: mystic8e and mysticw are Sol clips (sulphur's
  note 0a09bd55a413a236), turbo8e reads as dense. BUILD.md section 5 of the sister folder carries the dated answer.
  No note sent to sulphur.
- Turbo 6: rule `TURBO6-RULE.txt` (commit deaa6f6d5b5, before the job; never rewrite). Job = label turbo6-served,
  blx04 broker job 648 (submitted 08:24 PST, 600 s, preemptable), chain `chain1048t6` (detached in run 3817; log
  tt-project/state/runs/3817/chain1048t6.log and t1048/chain1048t6.log; one line a step in chain1048t6.results).
  After the job the chain runs `t6_1048.py score`, `pairs`, posts the `result:` note itself and writes
  `chain1048t6.scored`; then `web` (the web app's encode from the kept frames, 4 threads), background rows, VBench
  through `fasth3-score --list`, `page`; the end writes `chain1048t6.done`.
  Output: /home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches/turbo6-sol/ (TURBO6.txt, index.html,
  t6.json with cells t6-sol and t6-dense, clips/, pairs/, web/, bg-rows.jsonl, vb/).
- `t6_1048.py` was dry-run on the 8-forward Turbo clips before the marker `t6_1048.ready` was written (all four
  stages ran; scratch folder removed).
- `cells1048.py --out t1048/cells.json` builds the hand-off's `cells` record (8 spec cells as [Sol row, dense row],
  plus t6-sol and t6-dense once t6.json exists).

## Next steps (the wake after `wait1048.sh chain1048t6` passes)
1. `cat t1048/chain1048t6.results`; job failed: quote the last 20 lines of
   /home/smarton/fasth3/data/t1048/out/044720054576-turbo6-served/batch/run.last.log and its first error line; a
   preempted job (exit 7) is resumed by the chain itself.
2. Read turbo6-sol/TURBO6.txt: faults line (must be none), the rows, the rule's line, the web-way rows and their
   cross-check against turbow (mean 0.0097 / 0.0385 / 0.0336 / 11.38), seconds, reconcile and gap lines, background
   and VBench rows. Open one pair file and one frame of it. Check the `result:` note of the rows went out
   (`chain1048t6.scored` exists).
3. Add the Turbo-6 answer to `conclusion.txt` (by the rule; multiple of the seed spread 0.0065 / 0.0074; what dense
   costs a clip; what the tree does with serving's switches and with nothing set), rerun
   `harness/bin/fasth3-cpu $PY -I t1048/post1048.py page`.
4. `python -I t1048/cells1048.py --out t1048/cells.json`; result.json: `message` = the two tables and the answers,
   `cells` from cells.json, `no_push`, follow-up = the Mystic 0.25 ("text", 8) Sol cell proposal.
5. `ttp obligation receipt o278`, remove `"1048": 2` from harness/bin/fasth3-blx04-ranks.json (harness commit),
   `tp-commit` the task files, `tp-commit --check`.

## State at the end of run 3817 (about 09:10 PST 11-30)
- Turbo 6 pair: job 648 done, scored 08:55 PST, result note out (chain1048t6.scored). Answer appended to conclusion.txt.
  chain1048t6 goes on with web-way rows, background rows, VBench and the page, then writes chain1048t6.done.
- Exact-math split (coordinator update of 08:44 PST): rule SPLIT-RULE.txt (written 08:51 PST, before any split clip;
  copy in exact-split/RULE.txt). Arms turbo-split_{sdpa,vae,agmm,qkv,ffup} (one switch alone on the served math,
  Turbo 8 forwards Euler, Sol) through runsplit1048.sh (several arms a broker job; a cut job resumes), then the
  confirm arm mystic-subset (Mystic 0.25 dense with the pick in /home/smarton/fasth3/data/t1048/subset.pick).
  Chain: chain1048s.sh, launched detached 09:04 PST (ttp detach chain1048s; at most 3 jobs that ran, 600 s each).
  It scores with split1048.py (score, pairs, page), posts the result notes itself, writes chain1048s.split_scored,
  chain1048s.scored and at the end chain1048s.done (exit code). Results: chain1048s.results; folder
  /home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches/exact-split (SPLIT.txt, split.json, index.html).
- Wake probe: wait1048s.sh (passes on chain1048s.done).
- Next wake: read chain1048s.results and exact-split/SPLIT.txt (rows, shares, separation, pick, confirm arm, proposal,
  background, VBench), turbo6-sol/TURBO6.txt (web-way rows, background, VBench); look at one pair of each; write the
  split answer into conclusion.txt; rerun `fasth3-cpu $PY -I post1048.py page`; merge split.json's cells into
  cells.json (cells1048.py does not know them yet); final result.json with the full tables in `message` and the
  lines cells, conclusion, verdict, background, reconcile, gap, sources, model card, like-for-like; followups: the
  Mystic 0.25 ("text", 8) Sol cell proposal (dense: +2.7 s a 10 s clip, worst tenth 0.0495 -> 0.0375) and any proposal
  from the split; `ttp obligation receipt o278`; remove "1048": 2 from harness/bin/fasth3-blx04-ranks.json.
- Seconds to set beside the split's: approximations.md "~16% less denoise time per step" for LoFi attention, and the
  whole exact set: +8.3 s a clip on Sol (14.9 -> 23.2 s), +13.6 s on dense (17.0 -> 30.6 s).

## Run 3830 (10:00-10:30 PST 11-30)
- Turbo 6 pair checked complete: `turbo6-sol/TURBO6.txt` has the /v1 rows, the web-way rows, seconds, reconcile, gap,
  background (0 of 4 outside) and VBench.
- Cross-check finding, appended to TURBO6.txt as a dated addendum (rows unchanged): the chat agent's f302q Turbo clips
  (turbow 6 forwards, turbo8e 8 forwards) are dense clips, not Sol. Records: turbow web-way worst tenth 0.0385 = our dense
  0.0380 (our Sol 0.0565); device seconds turbow 12.4-12.8 s = our dense 12.77 s (Sol 11.34 s), turbowt on f301q
  10.8-11.1 s = Sol, turbo8e 15.6 s on f302q; serving sets the Sol env only for the Mystic modes
  (`/home/smarton/sulphur/ltx-server/ltx_server/h3.py` SOL_MODES), and tree 372c0cd8 has the Turbo Sol default up to
  6 s only; b8c2bb486491 (task #933, 11-28 06:08 PST) raised it to 10 s. Not checked: f302's own job log.
  `qbench_web.py`'s `"sol": "off"` field is a script label (KEEP_SOL), not evidence.
- Split chain: job 653 (exit 7 = cut at the 600 s limit, 12 clips), job 662 completed exit 0 at 10:16 PST, all 20
  split clips on disk; scoring started 10:17 PST. The confirm arm (third job) follows only if the rule picks.
- 10:25 PST: split scored (`exact-split/SPLIT.txt`, `split.json`): sdpa alone 0.0367 / 0.0347 (81% / 73% of the full
  gain, 4 of 4 lower, closes the gap on the worst tenth), qkv 0.0400 / 0.0367 (56%, 4 of 4, inside the seed spread),
  agmm 10%, vae 2%, ffup -50% (all inside). Pick: sdpa alone. Seconds from the changed parts: sdpa +5.96 s, ffup +1.37,
  qkv +0.88, agmm +0.37, vae +0.49 (sum 9.07 s; all five 9.15 s). The base row's 14.9 s carries 0.84 s of step jitter,
  so the table's clip-seconds column understates each switch.
- 10:26 PST: confirm arm submitted, blx04 job 668 (Mystic 0.25 dense, sdpa alone; third and last job), queued.
- `conclusion.txt` has the cross-check finding (10:22) and the split answer (10:28); `post1048.py page` rerun 10:28.
- `mergecells1048.py` rebuilds `cells.json` with the split cells (run:
  `python_env/bin/python -I -c "import sys; sys.path.insert(0,'tt-project/t1048'); import mergecells1048; mergecells1048.main()"`).

## Next wake (after `wait1048s.sh` passes)
1. `chain1048s.results`: the subset.1 line (job 668), "score with the confirm arm", "chain done". A failed job: quote
   its last 20 log lines and first error line.
2. `exact-split/SPLIT.txt`: the subset row (Mystic 0.25 dense + sdpa against 0.0375 / 0.0354 and the full row
   0.0260 / 0.0247 at 30.7 s; at Chili's level or not), background rows, VBench rows, the proposal line.
3. Add the confirm arm's reading to `conclusion.txt` (dated), rerun `post1048.py page` through `fasth3-cpu`.
4. Rerun `mergecells1048.py`; final `result.json` (message with the full tables: SWITCH.txt rows per file, Turbo 6
   pair, split rows, confirm arm, cross-check finding, proposals; lines export, conclusion, verdict, background,
   reconcile, gap, sources, model card, like-for-like).
5. `ttp obligation receipt o278`; remove `"1048": 2` from `harness/bin/fasth3-blx04-ranks.json` (temp-file rename,
   tp-commit); tp-commit NOTES.md and cells.json; `tp-commit --check`.
Follow-ups to name (proposals, no change here): Mystic 0.25 ("text", 8) cell dense over 6 s (+2.7 s a clip);
Turbo 10 s text Sol default back to 6 s or dense asked by serving (+1.43 s a clip at 6 forwards); one job for
sdpa=hifi2 alone (what full H3 runs; not rendered here, the three jobs are used).

## Run 3838 (11:25-12:15 PST 11-30): the split's confirm arm read, the QKV confirm queued
- The split is final (`exact-split/SPLIT.txt`, made 11:29 PST, with its 24 background rows and 24 VBench logs). Confirm
  arm (blx04 job 668): Mystic 0.25 dense + sdpa alone 0.0297 / 0.0282 against 0.0375 / 0.0354, 4 of 4 lower, 1.56 x
  the seed spread 0.0050, 67% of the full gain, +10.4 s a clip (27.2 s), 0.0062 above Chili: not at Chili's level.
- `conclusion.txt` addendum of 11:55 PST: the confirm arm, which row "the cheapest row at Chili's level" means, 9.15 s
  against 8.3 s, the status of each table. `post1048.py page` rerun after it (see the hand-off).
- Job 653 exit 7: the split job stops by its own budget before a label that does not fit (52 s left); job 662 resumed.
- The coordinator's update of 11:25 PST: the QKV confirm. Rule first: `CONFIRM-RULE.txt` (commit 1b56a5a11f5a, also
  in RULES.txt), never rewritten. Driver, specs, chain: commit 83f35558f4da. Cells: `turbo8-sol-qkv` (12 pairs, seeds
  42-44), `mystic025-8-dense-qkv` (16 pairs, seeds 42-45), add-on `turbo6-sol-qkv` (12 pairs at 6 forwards, same jobs).
- Chain `chain1048q` (detached from run 3838): 4 blx04 jobs, 600 s each, one at a time: `turbo-cq_base` (job 675, done
  11:53 PST, 24 clips), `turbo-cq_qkv` (job 678), `mystic-cq_base`, `mystic-cq_qkv`. Clips:
  `/home/smarton/fasth3/data/t1048/out/044720054576-{turbo,mystic}-cq_{base,qkv}/`. A job that started counts.
- `confirm1048.py` (score | pairs | page | measure) writes `qkv-confirm/` under the private folder: `CONFIRM.txt`,
  `confirm.json`, `index.html`, `clips/`, `pairs/`, `shimmer.jsonl`, `firstpass.jsonl`, `bg-rows.jsonl`, `vb/`.
  The chain scores once `confirm1048.ready` exists (touched after the dry run on stand-in clips passed).
- `premeasure1048q.sh` (detached as `pre1048q`): measures the clips on disk while later jobs run (the host is loaded:
  load average about 90, a clip takes minutes at nice 19). The chain's score reads its rows.
- `mergecells1048.py` now also merges `qkv-confirm/confirm.json` into `cells.json` (run it after the chain is done).

## Next wake (after `wait1048q.sh` passes: `chain1048q.done`, or 15:45 PST)
1. `chain1048q.results`: one line a job, "score:", "with the background rows:", "with VBench:", "chain done". A failed
   job: quote its last 20 log lines and first error line. If "score: none", read `chain1048q.log` for the Traceback,
   fix `confirm1048.py`, rerun `fasth3-cpu python -I confirm1048.py score` and `pairs` by hand.
2. `qkv-confirm/CONFIRM.txt`: per cell the verdict by the rule, seconds a clip, background, VBench, first pass,
   run-to-run; look at 2-3 side-by-sides (`pairs/`).
3. Add the reading to `conclusion.txt` (dated), rerun `post1048.py page`; run `mergecells1048.py`; tp-commit
   `cells.json` and this file.
4. Final `result.json`: tables, the four explanations asked at 11:25 PST (job 653, 9.15 s against 8.3 s, "the
   cheapest row", final or first look), cells, follow-ups. `ttp obligation receipt o278`. Remove `"1048": 2` from
   `harness/bin/fasth3-blx04-ranks.json` (temp-file rename, tp-commit). `tp-commit --check`.

### Added 12:10 PST 11-30 (run 3838, before the hand-off)

- `confirm1048.ready` is touched: the chain scores by itself after its last job. `score` was checked on stand-in clips
  (scratch `/home/smarton/fasth3/data/t1048/scratch-confirm/`, never a result); `pairs` was checked with the encode
  stubbed out (8 pairs, 12 background rows, 16 VBench rows) and its ffmpeg line on a half-second test pattern.
- Detached helpers of this run (all end with the chain): `pre1048q` (`premeasure1048q.sh`: measures the clips on disk and
  builds their side-by-sides every minute, so the chain's own score and pairs have little left), `prog1048q`
  (`progress1048q.sh`: o278 progress every 85 min with the chain's last result line), `dry1048q` (the stand-in dry run;
  ends after its pairs step).
- blx04 job 675 (Turbo control) completed 11:53 PST with 24 clips; job 678 (Turbo QKV arm) started 12:02 PST. The two
  Mystic jobs follow behind other projects' jobs.
- Chili reads 0.0328 / 0.0292 (worst tenth / spike height) over its 8 clips with cases 2 and 3 in (0.0235 / 0.0220 on
  cases 4 and 1 alone): the confirm tables compare with the 8-clip mean.

## Run 3848 (13:15 PST 11-30 on): the update of 13:06 PST (message id 1948): low-res row, QKV confirm, row 4

Order of the update: (1) low-resolution row, (2) QKV confirm table, (3) row 4 (forward counts). `no_push`.
Cells: lowres-896x512, lowres-1024x576, lowres-1056x608, face-seed6, qkv-confirm, turbo-8f, turbo-12f, turbo-16f, turbo-24f.

### 1. Low-resolution row: `/home/smarton/fasth3/private/fine-noise/lowres-upscale/` (ledger #6769)
- Rule `LOWRES-RULE.txt` (commit ddea7f6fc962, about 13:31 PST; its header says 13:35 PST), written before any clip.
- Jobs (blx04 broker, 600 s, preemptable, one model load each): 709 (13:39-13:49 PST, exit 0: 30 low-res Turbo clips),
  703 (the ten 1344x768 dense Turbo controls), 711 (13:50-13:59 PST, exit 0: 20 Mystic clips incl. its controls).
  Driver `drive_lr1048.py`, cases `cases-lr.json`, chain `chain1048l.sh`. Step cache off in every cell.
- Scoring `score1048l.py` (stages export, stills, crops, measure, sheets, face, facezoom, bgpairs, notes, page, cells);
  loop `measure1048l.sh` detached as `meas1048a` (2 scoring places); it sends the `result:` note of a cell once both
  hedgehog seeds of the cell and of its control are measured. The `notes` stage crashed once (`hmean` on Chili's
  seed-keyed figures): fixed 14:15 PST, the 12 plain-export notes went 14:16 PST.
- Device seconds, dense, default math: 896x512 0.58 s a forward (Turbo 8f clip 6.7 s, 6f 5.6 s, Mystic 6.7 s);
  1024x576 0.89 (9.3 / 7.4 / 9.2 s); 1056x608 0.92 (9.4 / 7.6 / 9.5 s); 1344x768 control 1.78 (16.3 / 12.9 / 16.3 s).
- Plain exports, hedgehog fur flicker / amount (mean of seeds 42, 43): Chili 2.06 / 3.15. Turbo 8f: control 3.06 / 5.11,
  896x512 2.08 / 3.72 (partly), 1024x576 2.21 / 4.06 (partly), 1056x608 2.38 / 4.25 (no). Turbo 6f: control 2.75 / 4.79,
  896x512 2.08 / 3.74 (partly), 1024x576 2.23 / 4.15 (no), 1056x608 2.43 / 4.30 (no). Mystic 8f: control 3.02 / 4.88,
  896x512 2.03 / 3.37 (partly), 1024x576 2.03 / 3.69 (partly), 1056x608 2.34 / 3.96 (partly). No cell ABSENT.
  Whole frame: the 1344x768 controls already read as Chili (1.87 / 3.58 against 1.97 / 3.55; tex_ratio 0.427 against 0.440).
- Face (seed 6, `face.txt`, sheets `face-*-s6.png`, `facezoom-*-s6.png`): Chili holds; Turbo 1344x768 holds at 8f and 6f;
  every low size is broken or worse (1056x608 8f worse, the rest broken); Mystic control worse, low sizes broken.
- Background: `bg1048l.sh` detached as `bg1048m`: bgstab pairs for 896x512 and 1056x608 against the control
  (`bg/rows.jsonl`), and `--one` for the 1024x576 clips (1344x756: bgstab cannot pair two frame sizes; `bg/one.jsonl`,
  read as own swim over the control's own swim).
- f32check.py: the chat agent's float32 summed-area tables add about 1% to whole-frame flicker (1.925 against 1.906): no issue.
- Learned upscaler: not run. The only one on blx04 is task 808's latent x2 upscaler (290 s for a 6 s clip on 8 threads).

### 2. QKV confirm: done 14:10 PST
`/home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches/qkv-confirm/CONFIRM.txt`; reading added to
`slow-camera-switches/conclusion.txt`; `cells.json` has the three cells (commit e03955520b65). Turbo 8f Sol: worst tenth
0.0564 -> 0.0468 (lower in 12 of 12, 123% of the seed spread), +0.78 s a clip. Mystic dense: 0.0447 -> 0.0411 (53%: no
change by the rule), +0.85 s. Turbo 6f Sol add-on: 0.0588 -> 0.0484 (184%), +0.74 s. Chili 0.0328. A proposal, no default.
Job 653 ended exit 7 = the split job stopped by its own time budget before a label that did not fit; job 662 resumed.

### 3. Row 4: `/home/smarton/fasth3/private/fine-noise/row4-forwards/` (ledger #6770)
- Rule `ROW4-RULE.txt` (commit 0b1acefa95c8, 14:03 PST; dated addition 6da629c306ba on its header time).
- Chain `chain1048r` (spec `spec-turbo-r4.txt`, label turbo-r4): job 718 (14:12-14:20 PST, exit 7 = stopped by its
  own time budget) made 7 of 8 clips; job 722 (round 2, submitted 14:24 PST) makes the 24-forward seed 43 clip.
- Exact math dense: 3.45 s a forward at 1344x768 (8f clip 30.4 s, 12f 44.3 s, 16f 58.7 s, 24f 86.1 s).
- Export (`T1048_ROW=r4 score1048l.py export`), windows (`row4-forwards/windows.json`: seed 42 x 330 y 510, seed 43
  x 300 y 492, the controls' windows, checked on `stills/check-*.png`), measure loop `measure1048r4.sh` detached as
  `meas1048r4` (one scoring place; reference rows copied from the low-res row's measures.jsonl, same files and windows).
- Table: `row4_1048.py sheet|table|notes` -> `ROW4.txt`, `index.html`, `sheets/fur-s42.png`, `fur-s43.png`.
- Left when 722 ends: export again, look at the 24f seed 43 still (`stills`), add its window, rerun `measure1048r4.sh`,
  then `row4_1048.py sheet`, `table`, `notes`; write `conclusion.txt` there.

### State at 14:50 PST 11-30 (run 3848)
- All device work of this run is over: jobs 703, 709, 711 (low-res row), 718 and 722 (row 4; 722 ended 14:41 PST, exit 0).
- Row 4 is complete: 8 clips measured, `ROW4.txt` + `index.html` + `conclusion.txt` + both fur sheets rebuilt 14:48 PST,
  the four `result:` notes sent. Answer by ROW4-RULE.txt: tex_ratio, fur flicker and fur amount do not fall with forwards
  (mean of two seeds at 8/12/16/24 forwards: 0.399/0.393/0.398/0.405; 2.93/3.23/3.06/3.10; 5.01/5.49/5.22/5.34;
  Chili's fur 2.06 / 3.15, full H3's tex_ratio 0.138). 24f clip 86.0 s (24 x 3.476).
- Low-res row: every hedgehog cell is measured with and without grain; no cell is ABSENT. `conclusion.txt` (14:46 PST),
  `face.txt`, `bg.txt` (outside in 0 of 45 rows; writer `bgtxt1048.py`) and `notrun.txt` are in place. `meas1048a` still
  measures owl and alley rows (171 of about 227 at 14:48 PST); after it ends: `score1048l.py page` once more.
- Frame-cadence side check (`cadence1048.py`, `cadence_series1048.py`, `cadence_frames1048.py`; results in
  `lowres-upscale/cadence/`): on the hedgehog prompt ("3D animated commercial") the frame-to-frame change of pixel-size
  detail has a 3-frame rhythm: Chili strong (weakest / strongest phase 0.58 and 0.75 on the two slow-camera seeds), ours
  weak (0.87, 0.88, in the lossless frames too), full H3 none (0.98); none on owl, alley or the 768x768 hedgehog clip.
  Not the VAE (4 frames a latent, 17 a chunk) and not x264 (no B-frames in Chili's file). It lowers Chili's mean
  whole-frame change by about 8-13% on those clips: a small part of the fur gap, not its cause.
- Left for the hand-off: the final page, `ttp obligation receipt o278`, the rank line `"1048": 2` out of
  `harness/bin/fasth3-blx04-ranks.json`, `tp-commit --check`, result.json (`no_push`).

### State at 14:58 PST 11-30 (run 3848)
- Coordinator update of 14:53 PST acted on: tt-buddy told at 14:54 PST (reply 3cd8b286323161f4 to its note
  342342f96a6008bd) that jobs 703, 709, 711 have their clips and task 1048 has no device job left; the QKV confirm
  `result:` note re-sent at 14:55 PST (table of 14:10 PST, why job 653 ended exit 7).
- `ratio1048.py lr|r4`: fur and whole-frame flicker / amount and their ratio per no-grain clip. Finding (in
  `lowres-upscale/conclusion.txt`, additions of 14:50 and 14:57 PST): the gap to Chili is in the hedgehog fur only and
  only in the 1-3 px band; owl feathers and the alley clip read at or below Chili; flicker per unit of detail in the fur
  is no higher than Chili's (0.57-0.63 against 0.65-0.66; full H3 0.34); our fur holds 1.6 times Chili's pixel-size detail.
- `edge1048.py` (writes `lowres-upscale/edge-measures.jsonl`): bandnoise in the 96x96 shelf-edge window, hedgehog
  seed 42: ours changes a third to a sixth as much as Chili's there; 896x512 is a fifth to a third worse than 1344x768.
- bandnoise against shimmer: different sizes of detail (1-3 px against 2.5-16 px as a share); the upscale moves the
  fur flicker 1.5 times coarser (3-7 px band 1.84 -> 2.03, 1.51 -> 1.71), it does not remove it.
- Left: `score1048l.py page` after `meas1048a` ends (owl and alley grain rows only), the o278 receipt, the rank line,
  result.json.

### State at 15:13 PST 11-30 (run 3848): everything measured, hand-off being written
- `meas1048a` ended 15:02 PST, rc 0: `lowres-upscale/measures.jsonl` has all 227 rows; all 24 cell notes sent.
- Web-app sharpen and Sol add-on (CPU only, existing clips; `websol1048.py check|measure|sharp|table`,
  `websol_idx1048.py`): rule `lowres-upscale/WEBSOL-RULE.txt` written 15:05 PST before the measure (dated additions
  15:05, 15:07, 15:08 PST), table `lowres-upscale/websol.txt`, rows `websol-measures.jsonl`, sharpened encodes of the
  controls' lossless frames and a page of same-frame pairs in `lowres-upscale/websol/`, crops
  `sheets/websol-windows.png`. Finding: the web app's luma unsharp 1.0 about doubles the hedgehog fur's 1-3 px
  flicker / amount on the same frames and encoder (Turbo 8 forwards 3.06 / 5.11 -> 5.84 / 9.78; Turbo 6 forwards
  2.75 / 4.79 -> 5.26 / 9.15; Mystic 0.25 3.02 / 4.88 -> 5.73 / 9.43; Chili 2.06 / 3.15): 1.3-1.5 times Chili without
  it, 2.6-2.8 times with it. Sol does not add by the rule (+0.32 / +0.14 at /v1, +0.71 / +0.37 at the web export, line
  0.37). Shelf edge: no row of ours above Chili's; still not found. A proposal only; the sharpen is serving's setting.
  Chili's job records name no export or sharpen setting (only resolution 768P, 9 steps, prompt_enhancement false).
- `lowres-upscale/conclusion.txt` has the addition of 15:09 PST; `notrun.txt` too; page rebuilt 15:12 PST
  (`LOWRES.txt` 446 lines, `index.html` 135 clips); `result:` note for the sharpen sent 15:13 PST.
- Nothing is left to run. No device job, no detached process of this task is alive.

## State at 15:51 PST 11-30 (run 3862: hand-off only, by the coordinator's update of 15:44 PST)

- No device job, render or measurement in this run. Records read only.
- Nothing of this task runs: no process names t1048, every detached job of run 3848 has its rc file, the broker lists no job of ours.
- Jobs 703 and 718 (exit 7): both logs end `1 passed` and the driver's own line
  `rc=0 passed=1 ... done=no stopped=out of time before <label>: N s left, needs about M s` (703: 13 s left, 21 s needed;
  718: 44 s left, 99 s needed). Exit 7 is the driver's "not all clips yet" stop. Jobs 709 and 722 rendered the rest.
  Job 703's clips all came out 1344x768 (RELABEL-j703.txt in the turbo-lr output folder): kept as the 1344x768 controls.
- Chat folder check (harness flag on run 3848, `/home/smarton/chat-run/tn/%s.png`): no command or script of this task
  created or changed a file there. The path is in two commands that open fur.png, up-fur.png, enc-edge.png and edge.png
  for reading; lr-fur.png, lr-grid.png, lrchili.png, lr896.png appear only in a directory listing. finenoise.py is
  called without --png and look.py with an output path under our own folders.
- Sulphur told of the web-app sharpen finding, information only: note 9b0632f3ba964655 (15:49 PST).
- The rank line "1048" is no longer in harness/bin/fasth3-blx04-ranks.json (found already gone in this run).
- Left: nothing. The hand-off (result.json of run 3862) carries the rows not relayed before.

- 15:58 PST 11-30 (run 3862): `lowres-upscale/notrun.txt` got a dated correction line (15:52 PST): its third item
  ("the Turbo 6-forward background number of the earlier switch table: not run") is wrong as written; that check is in
  `turbo6-sol/TURBO6.txt` line 56 (own / dense swim 0.991, 1.078, 1.028, 1.027; 0 of 4 outside; /v1 export).
  Run 3848's outside-folder record (`state/runs/3848/outside.json`, 73 entries, high=false): 24 writes, all under
  `/home/smarton/fasth3/private/fine-noise/`, `/home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches`
  or `/tmp` (t1048-spec, websol_patch, websol_idx_1048.py), plus three scan artifacts that are not files (`//`, `/==`,
  `/home/smarton/chat-run/tn/%s.png`: the last is an `Image.open` read pattern inside inline Python). None of the 38
  scripts of this task names `chat-run/tn`. The hand-off is in `state/runs/3862/result.json`.
