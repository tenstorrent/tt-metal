# t1110: does the fp32 torch reference with the Mystic 0.25 weights repaint the background?

Case: LTX ex4 (hedgehog), start frame only, video-half prompt, Mystic 0.25 (`/home/sulphur/models/v1/v1tm025.safetensors`),
8 forwards all dense. Tree: ltx-rt tip 2c54fa19e0ee (copy: `/home/smarton/fasth3/data/t1110/tree-2c54fa19e0ee`).
No push: a measure and a look. Serves o379 (progress every 2 h; receipt once the answer is checked).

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
- `chart1110.py ROWS.tsv bgkept.jsonl` prints the table. `wake1110.sh A|B|C <epoch>`: the waits' probe. `bgkept.py`, `strip1110.sh`.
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

## Next steps
A. When `bash tt-project/t1110/wake1110.sh A` passes: read the Turbo strips (`strips/dev-turbo-dense-<cell>.png`) by RULE.txt
   beside the Mystic ones; dense from `dev-turbo/run.last.log`; check `dev-turbo/10s-448x256-s44.noise.pt` equals
   `dev/10s-448x256-s44.noise.pt`; add Turbo rows to `ROWS.tsv`, rewrite `CHART.txt`; `ttp notify` (normal) with them. Does a
   half-size cell show Mystic repainted and Turbo kept? If Turbo repaints at the picked cell too, say so at once and
   name the smallest cell that separates them with its hours (no run of days without a new go). Read the reference's
   forward-1 preview (`strips/ref-fp32torch-mystic025-exact-10s-448x256-s44-prediction-f1.png`) as an early read.
   `ttp obligation progress o379`. A failed job: its last 20 log lines and first error line.
B. At `ref-10s-448x256-s44/all.done` (`wake1110.sh B`): read `strips/ref-fp32torch-mystic025-exact-10s-448x256-s44.png` and
   `strips/dev-latents-torchvae-mystic025-dense-10s-448x256-s44.png`; rerun `devfwd1110.sh` if the ctl2 job ran; write
   `TABLE.txt` (tree sha, model, where it ran, attention, length, size, forwards, kept_50/100/min, stills, strip, `export:`
   line), the answer by RULE.txt, what the half size could hide, what was not run; `ttp notify` (normal) with the sheet
   path; `ttp obligation receipt o379`.
C. At `ref-turbo-10s-448x256-s44/all.done` (`wake1110.sh C`): add Turbo's reference row; remove `/tmp/t1110.NjBGfR` and
   `data/t1110/jit/`; data folder under 10 G; `tp-commit --check`; result.json `done`.
