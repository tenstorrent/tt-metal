# t1110: does the fp32 torch reference with the Mystic 0.25 weights repaint the background?

Case: LTX ex4 (hedgehog), start frame only, video-half prompt, Mystic 0.25 (`/home/sulphur/models/v1/v1tm025.safetensors`),
8 forwards all dense. Tree: ltx-rt tip 2c54fa19e0ee (copy: `/home/smarton/fasth3/data/t1110/tree-2c54fa19e0ee`).
No push: a measure and a look. Serves o379 (progress lines only; no receipt: coordinator, 22:10 PST 12-01).

**DONE 23:00 PST 12-01 (run 4104). Answer: the reference repaints. Nothing of this task runs. Read `TABLE.txt` first.**

## Where things are
- Rule, written 15:19 PST 12-01 before any new clip was opened, never rewritten:
  `/home/smarton/fasth3/private/fine-noise/repaint-reference/RULE.txt`. Beside it: `CHART.txt` (the length chart),
  `ROWS.tsv` (hand-written rows: stills read by the rule), `bgkept.jsonl`, `clips/`, `strips/`; `TABLE.txt` is not written yet.
- Data (at most 10 G; 8.2 G at 17:13 PST): `/home/smarton/fasth3/data/t1110/` (`dev/` Mystic device job 008, `dev-turbo/`
  the Turbo job, `in/`, `time/`, `test/`, `ref-<cell>/` Mystic reference, `ref-turbo-<cell>/` Turbo reference,
  `devfwd-<cell>/` per-forward comparison, `jit/` kernel-cache copy: remove after the last device job).
- Ledger entries on blx04: #6877 (data folder), #6878 (result folder). Scratch `/tmp/t1110.NjBGfR`: remove at the final hand-off.
- Exabox: nothing ran. A 2 KB check script sits at `/data/smarton/fasth3/t1110/check1/job.sh` (never queued).

## Scripts (this folder)
- Device: `drive_t1110.py`, `run1110.sh`, `blx04-submit.sh`, `chain1110.sh <commit> <label>` (one 600 s preemptable broker
  job a step, `cells.<label>` picks the cells; label `turbo` renders with `/home/sulphur/models/v1/v1t.safetensors` into
  `dev-turbo/`; cells ending `-fwd` read the rows back after every forward). `seq1110.sh <commit>`: chain `turbo`, its
  post step, chain `ctl2` (the picked cell twice with per-forward rows), then `devfwd1110.sh`.
- `post1110.sh [cell...]` (`T1110_ARM=turbo` for the Turbo job): crf 17 export, strip, bgkept line per ok cell, one fasth3-cpu turn.
- `ref1110.py` (`time, encode, run, decode, mp4, x0, cmp`): the fp32 torch reference. `refrun1110.sh <cell>`
  (`T1110_REF_ARM=turbo` for Turbo): encode, forwards 1-8 one step each (checkpoint per block `blk_f<k>.pt`, per forward
  `fwd<k>.pt`; a rerun resumes), after forward 1 its clean-clip prediction decoded as a preview clip and strip, then the
  final clip (`ref.done`), then the device's final rows through the torch VAE (`all.done`). `refturbo1110.sh <cell> <rc file>`
  waits for the Mystic reference's end, then runs Turbo's.
- `devfwd1110.sh [cell]`: device forward-1 prediction through the torch VAE, tables `cmp-dev-ref.jsonl` (device against
  the reference per forward: only the forwards the reference has when it runs; rerun at the end for all 8) and
  `cmp-dev-dev2.jsonl` (two device renders of one cell). Early-forward predictions amplify small row differences by
  sigma/dsigma (about 85 at forward 1): a low PCC there may be bf16 noise, not another picture.
- `chart1110.py ROWS.tsv bgkept.jsonl` prints the table; `pairs1110.py` (same arguments) Mystic beside Turbo a cell.
  `refpre1110.sh <cell> <rc file>`: only forward 1 and its preview (`T1110_LAST=1` of `refrun1110.sh`). `wake1110.sh A|B|P|C <epoch>`: the waits' probe. `bgkept.py`, `strip1110.sh`.
- All CPU work through `tt-project/harness/bin/fasth3-cpu` (one process a task: steps take turns with the reference's forwards).

## State (PST, 12-01)
- 15:48 job 008 (Mystic control, 13 cells, all dense: the driver asserts `H3_SOL_ATTN=0` is the only `H3_SOL_` switch, no
  `Sol-Attn` line in `dev/run.last.log`, 8 forwards a cell). Chart sent by notify. Half size, seed 42: 8 s and 10 s read
  unclear on stills; **10s-448x256-s44 repaints** (0.231 / 0.219 / 0.201, sign replaced by plant shelves from 25% on).
- Reference hours measured (4 threads): 10 s 448x256 about 43 s a block live = 36 min a forward, 4.8 h; 8 s 448x256 3.2 h;
  10 s 672x384 12.7 h; 10 s 896x512 and 4 s 1344x768 about 28 h; 10 s 1344x768 about 4.6 days.
- 16:58 Mystic reference started at 10s-448x256-s44: detached `ref1110` (log, rc: `tt-project/state/runs/4046/ref1110.{log,rc}`).
  Expected: preview strip about 18:00, 8 forwards about 22:25, `ref.done` about 22:45, `all.done` about 23:05.
- 17:05 coordinator update (relayer message id 2244): half size on blx04 is tonight's route; Turbo device control at the
  same cells (job limit +2); Turbo's reference on exabox if a check passes, else on blx04 after Mystic's.
- 17:14 detached `dev1110` (`seq1110.sh`; log, rc in `tt-project/state/runs/4046/`): the Turbo chain's submit is refused by
  FastH3's two-waiting-jobs gate (task #1109's and task #1108's jobs wait, task #1112's chain goes first); it retries
  every 60 s. Note `missing-entry` filed at 17:24. Chain log `chain1110-turbo.log`, post log `post1110-turbo.log`.
- 17:16 exabox dropped for tonight: bh-glx-120-a07u02 IDLE+DRAIN, bh-glx-120-a07u08 DOWN+DRAIN, `fh-submit` refused the
  check batch (rc 4), no Slurm job. Detached `refturbo1110` runs Turbo's reference on blx04 after Mystic's (to about
  04:30 PST 12-02). If the Mystic reference is relaunched after a failure, stop `refturbo1110` first.
- 17:22 notify (route, cell, start, expected end) queued; o379 progress recorded 17:24.
- Earlier: the data folder passed its cap (12.0 G) and was cut back; six cells' raw frames are gone (their clips stay).

- 17:37-18:19 job 031 (Turbo control, `cells.turbo`, 9 cells, plain Turbo `v1t.safetensors`): completed, exit 0, dense
  (0 `Sol-Attn` lines in `dev-turbo/run.last.log`, 8 forwards a cell, equal steady step times); noise, cond and prompt files
  byte-identical to job 008's (cmp). Strips read by RULE.txt, rows in `ROWS.tsv`, pairs table (`pairs1110.py`) in `CHART.txt`.
  **Plain Turbo repaints at the picked cell too** (0.249 / 0.229 / 0.197) and on seed 44 at every size tried. The models part
  on seed 42: 10s-896x512 (Mystic kept / repainted 0.352, Turbo kept / kept 0.813: the clear one), 10s-672x384 (Turbo keeps
  0.648, Mystic unclear 0.232), 6s-448x256 (Turbo keeps 0.592, Mystic unclear 0.267).
- 18:00 the reference's forward-1 preview strip: repainted / repainted (sign gone from 25% on, plant shelves; 0.399 / 0.410 /
  0.330), the same change as the device clip: an early read that fp32 torch repaints too. Row added to `ROWS.tsv`.
- Reference pace: forward 1 ended 17:39, forward 2 18:36, forward 3 at 49 s a block (about 41 min a forward). Expected:
  forward 8 about 22:30, `ref.done` about 22:55, `all.done` about 23:15.
- 18:47 coordinator update: send the preview now (done: `ttp notify` normal, queued to the run's end, and a short high one at
  18:48); task #1112's layer test at 10 s 1344x768: the attention half of the Mystic add-on repaints both seeds, the MLP half
  alone keeps both; task budget raised to $75.
- 18:50 queue reordered (run 4063): `refturbo1110` of run 4046 stopped while it was still waiting (rc 137: ours, not a
  failure). New detached jobs, both in `tt-project/state/runs/4063/`: `refpre1110` (`refpre1110.sh 10s-896x512`: waits for
  the Mystic reference, then only forward 1 of the Mystic reference at 10s-896x512 seed 42 with its preview clip, strip and
  bgkept line, `T1110_LAST=1`; about 3.5 h for the forward (scaled, not measured) plus about 80 min of decode: about 04:15
  PST 12-02; output `ref-10s-896x512/`, `last1.done`) and `refturbo1110` (waits for `refpre1110.rc`, then Turbo's reference
  at 10s-448x256-s44: about 09:45 PST 12-02). If the coordinator wants Turbo's reference first or dropped: `ttp detach --stop
  <rc path>` and relaunch with the other job's `.rc` as the second argument.
- The ctl2 device job (the picked cell twice with rows after every forward) never ran: `chain1110-ctl2.rc` 137 is run 4046's
  own stop. Optional now. To run it: check the broker shows no ctl2 job of ours, append a line `ctl2.1<TAB>refused` to
  `chain1110-ctl2.state`, `ttp occupancy blx04 --step test`, then `ttp detach chain1110-ctl2 --idle-ok "waits on the blx04
  broker" -- bash tt-project/t1110/chain1110.sh 2c54fa19e0ee ctl2`, then `devfwd1110.sh 10s-448x256-s44`. It is the third
  of the task's 5 allowed device jobs (008 and 031 ran).
- Data folder 8.9 G at 18:50 (`jit/` 6.8 G). The 896x512 forward keeps a block checkpoint of about 0.8 G while it runs.

- 22:03 the host rebooted (planned power cycle). It killed the reference at forward 8 block 29/50 and the two queued
  jobs of run 4063 (`refpre1110`, `refturbo1110`). Forwards 1-7 and forward 8's block checkpoint (after block 20) were on disk.
- 22:06 run 4095 relaunched only the Mystic reference: detached `ref1110` (log, rc: `tt-project/state/runs/4095/ref1110.{log,rc}`),
  resumed after block 20 at about 39 s a block. Expected: forward 8 ends about 22:27, `ref.done` about 22:47, `all.done` about 23:07.
- Not relaunched after the reboot, by the coordinator's 21:20 PST decision ("its Turbo reference is decided after the Mystic
  table") and the ship-don't-study rule: `refpre1110` (forward 1 at 10s-896x512, about 5 h) and `refturbo1110` (Turbo's
  reference, about 5 h). Both go into the table's "not run" list and the hand-off's follow-ups. Steps P and C below are
  therefore open proposals, not planned work.
- New in run 4095: `fin1110.py` (PCC of two sets of final rows: whole latent, top 45% band, under it, per still),
  `sheet1110.py` (strips stacked into one sheet), `fin1110.sh [cell]` (one fasth3-cpu turn: `final-pcc.jsonl` in the result
  folder and `strips/sheet-<cell>.png`), `wake1110.sh R <epoch>` (passes at `ref.done`; `B` now reads run 4095's rc).
  `table1110.py` prints TABLE.txt from `ROWS.tsv`, `bgkept.jsonl`, `table-answer.txt` (hand-written at step B),
  `table-head.txt`, `table-notes.txt` and `final-pcc.jsonl`.
  Scratch: none left (the old `/tmp/t1110.NjBGfR` went with the reboot; run 4095's was removed at its hand-off, 22:15 PST).
- 22:15 run 4095 handed off waiting on `wake1110.sh R` (the reference clip, `ref.done`). `table-notes.txt` says the picked
  cell took 5.4 h: put the measured time there at step B (start 16:58 PST, about 13 min lost to the reboot).
- 22:23 run 4097 (woken by the coordinator's 22:10 PST update): the Mystic reference is finished (forward 8, decode), the
  strips read, the table written, one notify, then done. **Turbo's reference is cut** (coordinator, 21:45 PST: message id
  2312's reference run of the authors' code needs cores 16-23): never start `refturbo1110` or `refpre1110` again; the cell
  goes into `cells_unrunnable`. **No receipt on o379** (the order stays open until the fix is served and the user has
  looked); progress lines only. `data/t1110/jit/` removed at 22:26 PST (no device job of ours is left; the broker's queue
  read none of ours). `table-notes.txt` carries the cut. Steps P and C below are dropped.

- 22:46 the reference clip was in (`ref.done`: forward 8, the torch VAE decode, the crf 17 export, strip, bgkept).
- 22:47-23:00 run 4104 (step B): strip read by RULE.txt beside the device strip: **repainted at 50% and at 100%**, the
  Greenfield sign gone from the 25% still on, plant shelves in its place; kept_50 / kept_100 / kept_min 0.247 / 0.206 /
  0.171. The device clip beside it: repainted / repainted, 0.231 / 0.219 / 0.201. By the rule: REFERENCE REPAINTS, so the
  weights or the recipe, not our port, at 10 s 448x256 seed 44. Row added to `ROWS.tsv`.
  The device-rows-through-torch-VAE decode (the step after `ref.done`, about 20 min) was **stopped by this run at 22:50
  PST**, 4 minutes in (`ttp detach --stop tt-project/state/runs/4095/ref1110.rc`, ended 137): it could not change the
  answer and it held cores 16-23, which message id 2312's reference run needs. So there is no `all.done`, no
  `dev-latents-torchvae-...` strip and no such row; `ref-10s-448x256-s44/decode-dev.log` is the stopped step's log.
  `fin1110.sh` ran at 22:50 PST: `final-pcc.jsonl` (device Mystic final rows against the reference's: PCC 0.909 whole,
  0.871 in the top 45% band; the reference's forward-1 prediction against its own final rows 0.862; the device's plain
  Turbo rows against the Mystic reference 0.891) and `strips/sheet-10s-448x256-s44.png` (4 strips).
  `TABLE.txt` written 22:55 PST from `table-answer.txt`, `table-head.txt`, `table-notes.txt`. One notify (normal) with the
  answer and the sheet path; o379 progress at 22:58 PST, no receipt. Scratch `/tmp/t1110.wHSLUi` removed.
  Left on disk for a later task: the reference's rows after every forward (`ref-10s-448x256-s44/fwd1..8.pt`, `final.pt`,
  `x0_f1.pt`, `start.pt`) and the device's final rows (`dev/10s-448x256-s44.rows.pt`). Not found by this task: which
  forward opens the 0.909 gap between device and reference (it needs a device job that saves the rows of every forward).
- **Task #1128, run 4105 (22:55-23:05 PST 12-01), the `length-chart` cell.** The chart existed since 17:05 PST (run 4046,
  sent by notify at 17:08 PST) but the final hand-off of run 4104 did not list the cell. No clip was rendered, no device
  job, no scoring. Checked: all 27 clips and strips of `ROWS.tsv` are on disk; `chart1110.py` and `pairs1110.py` give the
  chart's 26 older rows and its pairs table again, identical; an independent look at 4 strips (8 s 1344x768 seeds 42 and 44,
  6 s 1344x768 seed 44, the sheet) agrees with the recorded reads. `CHART.txt` rewritten at 22:57 PST (temp file renamed
  over it): a length-by-seed grid at 1344x768 on top (4, 6, 8 s from job 008; 10 s from task #1109's job 035, rows in
  `../repaint-ltx-rt/TABLE.txt`), the reference's final row (row 27), the 'queued' lines replaced by what was cut, the
  wrong count 'most seed-42 cells' made 'all 5 Mystic seed-42 cells under 896x512 read unclear', limits named (all dense,
  no as-served row). `RULE.txt`, `ROWS.tsv`, `bgkept.jsonl`, `TABLE.txt` untouched. o379 progress, no receipt.

## Next steps
None: the task is done. The list below is the plan as it stood; B ran in run 4104 without its torch-VAE row, P and C were
cut (coordinator, 21:45 and 22:10 PST 12-01). Do not start `refturbo1110` or `refpre1110`.
A. Done in run 4063 (18:39-18:55 PST).
B. At `ref-10s-448x256-s44/ref.done` (`wake1110.sh R`; the device-rows-through-torch-VAE strip follows at `all.done`,
   about 20 min later: write its row when it is there, `bash tt-project/t1110/fin1110.sh` after `all.done`): read `strips/ref-fp32torch-mystic025-exact-10s-448x256-s44.png` and
   `strips/dev-latents-torchvae-mystic025-dense-10s-448x256-s44.png` beside `strips/dev-mystic025-dense-10s-448x256-s44.png`;
   add their rows to `ROWS.tsv`; if cheap, PCC of the device's final rows (`dev/10s-448x256-s44.rows.pt`) against the
   reference's `final.pt` over the whole latent and the top 45% band (a few lines with `ref1110.py`'s helpers, through
   fasth3-cpu); write `TABLE.txt` (tree sha, model, where it ran, attention, length, size, forwards, kept_50/100/min, stills,
   strip, `export:` line), the answer by RULE.txt, what the half size could hide (both models repaint on seed 44 at half
   size, so the cell says nothing about Mystic against Turbo; a port fault that needs many rows, 72,576 video rows at 10 s
   1344x768 against 8,064 here, would not show; the '31 k against 3.5 k' of an earlier note was the 4 s count), what was not run (full size 4.6 days, the 28 h cell, ctl2); `ttp notify` (normal, under
   2000 characters, the rest in the sheet) with the sheet path; `ttp obligation progress o379` (no receipt: coordinator 22:10 PST). Then clean up, `tp-commit --check`, done.
P. At `refpre1110.rc` (`wake1110.sh P`, about 04:15 PST 12-02): read
   `strips/ref-fp32torch-mystic025-exact-10s-896x512-prediction-f1.png` beside `strips/dev-mystic025-dense-10s-896x512.png`
   (kept / repainted) and `strips/dev-turbo-dense-10s-896x512.png` (kept / kept): does the fp32 Mystic prediction lose the
   sign by 100% like the device's Mystic clip, or keep it like Turbo's? An early read of one forward; say how well the
   forward-1 preview matched the final clip at the picked cell (step B). A failed decode (memory): `x0_f1.pt` stays, say so.
   Add its row, rewrite `TABLE.txt`, notify. Then wait on `wake1110.sh C`.
C. At `ref-turbo-10s-448x256-s44/all.done` (`wake1110.sh C`): add Turbo's reference row; remove
   `data/t1110/jit/` (at step B's end already when P and C stay not run); data folder under 10 G; `tp-commit --check`; result.json `done`.
