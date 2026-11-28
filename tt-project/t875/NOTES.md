# t875 notes (low-res first steps, 5 seeds)

Times PST. Data: `/home/smarton/fasth3/data/t875` (R). Sheet: `/home/smarton/fasth3/private/lowres-5seed-sheet/index.html`.
Code under test: origin/ltx-rt 98bac7b10f3e (snapshot `R/tree`, built tree `tt-project/worktrees/t764`).
All clips: blx04, dense attention as sulphur serves, 1344x768, the fox prompt, seeds 0-4, 10Eros-Max v1.0.
(#832's rows were on exabox with Sol on: say so beside any comparison.)

## Running since 18:00 PST 11-27 (run 3275, all detached; relaunch of run 3243's four jobs)

First try (run 3243): broker jobs 909 and 911 (set eros) failed, exit 2, at test collection, before opening the
device: `import fasth3_ab` in the driver failed (`ModuleNotFoundError`), because the tree's pytest.ini runs
`--import-mode=importlib` and a test's own folder is then not on `sys.path`. No clip was made. Fix: the driver adds
its folder to `sys.path` before the import; `prep875.sh` rerun; `pytest --collect-only` in the job's environment
(`R/tmp/collect.sh`, CPU only) collects 1 test. The first chain's state is in `chain875.state.try1`; the old chain
was stopped by its process group and the three post loops had ended on its `chain.done` with nothing to do.
Second try: eros.1 = broker job 926, submitted 18:02 PST, queued 5th (behind quad's 921 and FastH3 922-925). This is the
driver's first real device run: if `R/fail-eros` appears, read `R/out/batch-eros/run.last.log` first.
Wake probe (run 3275's hand-off): `look-eros243f4` and `ready-eros243f4` both there, or `fail-eros`,
`fail-look-eros243f4`, `fail-score-eros243f4`, or 23:30 PST. One wake then gives look, VBench and audio together.

| job | what | ends |
|---|---|---|
| `chain875` (`chain875.sh`) | blx04 broker jobs, one set a job, resubmitted until the set is done: eros (4 forwards, then 8), hyperflow, base, lx158, lx243 | writes `R/chain.done`; `R/fail-<set>` after 2 failed jobs of a set |
| `post875-look` | per finished cell: images, audio raw and after sulphur's export, timing table, reconcile, index.html | `R/look-<cell>` or `R/fail-look-<cell>` |
| `post875-score-urgent` | eros243f4, default and first-2 arm, on blx04's scoring places, three passes | `R/ready-eros243f4` or `R/fail-score-eros243f4` |
| `post875-score-rest` | every other clip through fasth3-score (exabox CPUs; nodes busy until about 22:15-22:45 PST, the job waits in the queue) | `R/ready-<cell>` (`ready-eros243f4k3` for the first-3 arm) or `R/fail-score-<cell>` |

Broker jobs: `tt-project/t875/chain875.jobs` and `chain875.log` (909 and 911: the failed first try). Job logs `R/out/batch-<set>/run.last.log`.
Exabox scoring jobs: rows in `tt-project/exabox/JOBS.md` (copy id, node, start, end into a note and the hand-off).
Cells: eros243f4, eros243f8, hyperflow243, base243, lightx2v158, lightx2v243. Per cell in R: `out/<cell>/` (clips,
`results.jsonl`, `done`), `table-`, `reconcile-`, `audio-`, `vbsum-<cell>.txt`.

## Next steps, in order

1. `R/look-eros243f4` exists: look at `img/eros243f4_s{0..4}_crop.png` (full size), `_half.jpg`, `_overview.jpg` on the
   sheet (top row default, then first 2, then first 3): marks on the subject, green flares, tile seams, softness.
   Read `R/table-eros243f4.txt`, `reconcile-`, `audio-eros243f4.txt`. Write the look into `verdicts.json`
   (`{"eros243f4": {"verdict": "...", "look": "..."}}`), `python3 tt-project/t875/sheet875.py html`.
   A clear artifact fails the cell at once: note it with `ttp note` then.
2. `R/ready-eros243f4` exists: read `R/vbsum-eros243f4.txt`; the verdict on 10Eros-Max 10 s, 4 forwards, first 2 at
   896x512 goes out with `ttp note` BEFORE any other cell (msg 1254: it is turned on by default once it holds).
3. The other cells as their `ready-` markers appear, order HyperFlow, standard H3, LightX2V, eros 8 forwards: same look,
   verdict, sheet. Standard H3 lagging on blx04: it can go to exabox after 22:15 PST (bh-glx-120-a07u02, a06u08 only).
4. Report `REPORT.md`: verdict table, timed rows (per-forward x forwards + set-up + stages = clip, residue named),
   gap to NVIDIA's 3.7 s, model cards (reuse `tt-project/t832/REPORT.md` lines 119-124, `SOURCES.md`), audio figures,
   job ids. Timing caveat: the look and the scoring ran on the host while later cells were timed; the table gives
   decode device time and joining apart and each clip's load.
5. Hand-off: `message` = the deliverable; `no_push`; `tp-commit --check` clean.

A script fix: edit, `bash tt-project/t875/prep875.sh` only for the driver (run875.sh refuses a stale copy), remove the
`fail-` marker, relaunch the loop with `ttp detach` from R (`--results` globs are relative to it).

## Wake 18:29-18:40 PST 11-27 (run 3294): nothing to judge yet

Job 926 was still queued, 4th at 18:35 PST (922 of t893 running, 923-925 ahead), so it starts by about 19:08 PST.
All four detached jobs of run 3275 are alive (`ttp detach --check` 1). The 18:20 update's file
(`test_t875_drive.py`) was already committed at 18:00 PST (675aba37cef).
`blx04-submit.sh` was changed at 18:32 PST by the harness's correction #1295 work (the FastH3 queue check now runs
inside the lock, `harness/bin/fasth3-blx04-locked-run`), not by this task; committed as it stood so the root is clean.
If 926 does not finish the 4-forward cell, eros.2 is refused while any FastH3 job runs or waits on blx04 (the chain
retries each minute for 4 h). `FH_URGENT_TASK=t875` in the chain's environment would let it in with one FastH3 job
waiting; not set, because the spec puts this task behind priority-1 jobs.
Budget: about $43 of $50 spent after this run. The urgent cell's verdict wake fits; the other four cells need more.

## Wake 19:13 PST 27 Nov (run 3308)
- Job 926 (`run875.sh eros`, exit 7 after 519 s) did not fail: pytest `1 passed in 508.95s`; exit 7 is run875.sh's out-of-time stop
  with clips left in the set, the chain resubmits and resumes. The broker lists it as "failed 7". Nothing fixed.
- eros243f4 complete: 15 clips (f4_k0, f4_k2s23, f4_k3s23 x seeds 0-4). Table `R/table-eros243f4.txt`:
  clip 9.48 / 6.94 / 5.70 s; forward 1889 ms full-res, 629 ms at 896x512; reconcile: forwards + set-up -2.32 s / -3.57 s,
  the other -0.2 s is decode joining (default seed 1 at 0.99 s, host load 57).
  Gap to 3.7 s: 5.8 / 3.2 / 2.0 s over. blx04, dense attention.
- Audio after sulphur's export: first 2 -0.8 LU against default (level 3 of 5 seeds), first 3 -1.4 LU (2 of 5); no clipping;
  raw near silent in all 15 clips, default included.
- Look written to `R/verdicts.json` (overview all seeds, full-size crops seeds 0, 3, 4): passes; lens-flare dots on the
  fox's face in arm rows (seeds 0, 3, 4) and default rows (seeds 0, 1).
- VBench not in: urgent scoring on blx04's 4 places, about 17 min a clip pass. Wait on `R/ready-eros243f4`
  (or `R/fail-score-eros243f4`), then read `R/vbsum-eros243f4.txt`, set the final verdict in `R/verdicts.json`,
  `python3 tt-project/t875/sheet875.py html`, `ttp note` the verdict.
- eros.2 (8 forwards, 16 result lines so far) waits: blx04-submit.sh refuses while another FastH3 job is queued.
- Sol on the low-res steps (estimate, no job): the low-res forwards lie inside the Sol preset's 3 dense first steps: 0 s.
  Stacked, Sol saves about 0.46 s on forward 4 only (6.94 -> about 6.5 s; 5.70 -> about 5.2 s).
- Task budget is used up after this run; the VBench wake needs about $3, the other cells about $15.

## Wake 20:16 PST 11-27 (run 3330)

- Chain: after 45 refused submits (rank admission on blx04) job 960 (eros.2, the 8-forward arms) went in at 20:21 PST.
- Urgent cell VBench was 5 of 30 passes at 20:22 PST (default clips' fast pass: 475-1952 s a clip; all 4 blx04
  places busy, six or seven lists share them, a clip waits about 10 min for a place). At that pace the cell
  would end 02:30-06:00 PST.
- Fix: the cell's motion and dynamic passes (default and first-2 arm, 20 lines, same tags and log files as the
  local loop: `R/vb/eros243f4_<arm>_s<seed>.motion.log`, `.dynamic.log`) go to exabox CPUs:
  `R/vb-eros243f4.slowx.list`, detached as `score875x` (run 3330, `FASTH3_SCORE_EXABOX_WAIT=10800`).
  The exabox driver holds each log's lock, so the local loop skips those clips. Because of that the local
  loop can touch `R/ready-eros243f4` BEFORE the exabox scores are in: never trust the marker, count the
  `VB ` logs (30 for default + first 2; the first-3 arm's 5 logs come from exabox job 242377).
  The fast pass of the first-2 arm stays on blx04 (it is next in the local loop).
- Exabox at 20:23 PST: bh-glx-120-a06u08 held by our device job 242420 (t871, 30 min); our scoring jobs
  242372 (t880), 242377 (t875 first-3 arm), 242400, 242401 wait on it (reason Dependency). Likely the
  urgent cell's slow passes start about 22:30 PST and end about 23:00 PST.
- Sol answer, basis checked: #793 (blx04, 10 s 10Eros-Max): a full-res forward is 1886 ms dense, 1428 ms
  Sol = 458 ms saved a forward (this task's dense forward: 1889 ms). With 4 forwards and the preset's 3
  dense first steps only forward 4 runs Sol: 0.46 s a clip, with or without low-res. The low-res forwards
  (1-2 or 1-3) are inside the dense steps: Sol on them saves 0 s within the preset. Breaking the preset
  (Sol on the low-res forwards too) would save at most about 0.15 s a low-res forward (629 ms / 1.32),
  0.3 s for 2 and 0.46 s for 3, unmeasured, and it gives up the audio level the dense steps protect.
- Next: when 30 logs have a `VB ` line: `harness/bin/fasth3-cpu python3 tt-project/t875/vbsum875.py eros243f4`,
  read `R/vbsum-eros243f4.txt`, set the verdict in `tt-project/t875/verdicts.json` (the sheet reads this
  one; copy to `R/verdicts.json`), `python3 tt-project/t875/sheet875.py html`, `ttp note` the verdict at
  once, hand off with the default-on follow-up if it passes. Task budget: about one standard wake is left;
  the other cells (HyperFlow, standard H3, LightX2V, 8 forwards) go to a `continue:` follow-up that reads R.
- 20:28-20:36 PST: score875x's submit is refused each try: `fh-submit.sh --mode cpu` picks the fallback node
  bh-glx-110-a10u02 (partition bh_110a_quad9, depth 1) over bh-glx-120-a06u08 (depth 5: our device job
  242420 plus 4 pending scoring jobs), and sbatch answers "Batch job submission failed: Unspecified error".
  No scoring job has ever run on that node (`tt-project/exabox/JOBS.md`). The driver keeps trying; a try
  lands on a06u08 once a device job of ours is pending there (cap 1: "this one queues there") or a06u08's
  queue is down to 1. Not fixed here (shared submit script, other tasks edit it today): follow-up in the
  hand-off. Until the job is in, the 20 logs stay locked by the driver, so the local loop skips them.

## Wake 23:37 PST 11-27 (run 3369, after the 23:15 PST host reboot; last run of this task's budget)

- The reboot ended score875x, the blx04 chain (job 960 was in) and the post loops. Nothing was relaunched: budget.
- `vbsum875.py eros243f4` at 23:50 PST, 5 seeds each: default subject 0.9438, background 0.9528, imaging 0.7004;
  first 2 low-res subject 0.9514 (+0.0076, worst seed -0.0056), background 0.9593 (+0.0064, worst -0.0168),
  imaging 0.7206 (+0.0202, worst +0.0147): not lower than the default on any mean.
  motion_smoothness and dynamic_degree: no score for either arm (the exabox driver never got a job in).
  First-3 arm: no VBench log on blx04 (exabox job 242377's result was not copied back; check JOBS.md).
- Verdict state: first 2 low-res passes the look, loudness (-0.8 LU after the export) and 3 of 5 VBench
  dimensions; 2 dimensions open. First 3: look and loudness (-1.4 LU) pass, VBench open. No default-on offered.
- Next (continue follow-up): `fasth3-score --list R/vb-eros243f4.slowx.list` detached (resumes), the first-3
  arm's list, then vbsum, verdicts.json, sheet875.py html, ttp note.

## Wake 01:14 PST 11-28 (run 3392, task 951 continues #875: the 10Eros-Max 10 s 4-forward verdict only)

- State found: 10 of the cell's 35 VBench logs had a `VB ` line (the fast pass of default and first 2). The 20
  motion/dynamic logs and the first-3 arm's 5 logs were empty files left by the drivers the reboot ended.
- Exabox is not usable for scoring now: bh-glx-120-a06u08 left partition bh_wan_machines (it sits in
  bh_rev_c_sp4_A2A9), so `fh-submit.sh --mode cpu` answers "no usable node now" and the lists of t914 and t932
  fell back to blx04 after 900 s. Our dead job 242377 (first-3 arm, 5 clips, pending with BadConstraints) was
  cancelled at 01:26 PST and logged in alloc.log; JOBS.md has the row. Pending jobs 242372 (t880) and
  242400/242401 (t902) are other tasks' and were left.
- 01:26 PST: the 25 missing passes restarted on blx04's 4 scoring places, as two detached jobs of
  `tt-project/t875/score951.sh` (run 3392, both --resumable):
  - `score951b`: dynamic_degree of default and first 2 (R/vb-eros243f4.dynamic.list, 10 passes);
  - `score951a`: motion_smoothness of default and first 2 (R/vb-eros243f4.motion.list, 10 passes), then the
    first-3 arm (R/vb-eros243f4k3.list, 5 clips, all dimensions).
  Logs: tt-project/state/runs/3392/score951{a,b}.log. Four other lists (t914 53 clips, t932 20, t927 7, t908 3)
  share the 4 places, so each of ours gets about 2/3 of a place.
- Order 1423 (01:14 PST) changes nothing here: notes only, no push, no device job.
- Next, when the 30 logs `R/vb/eros243f4_f4_k[02]*.log` have a `VB ` line (first-2 verdict):
  `tt-project/harness/bin/fasth3-cpu python3 tt-project/t875/vbsum875.py eros243f4`, read
  R/vbsum-eros243f4.txt, set the first-2 verdict in tt-project/t875/verdicts.json (copy to R/verdicts.json),
  `fasth3-cpu python3 tt-project/t875/sheet875.py html`, `ttp note` the verdict at once with the default-on
  change (LOWRES_DEFAULTS line `(EROS_MAX_BETA7_FIX1, 72, 48, 84, 4): (2, "2/3")`). Then the same for the
  first-3 arm once its 5 logs `R/vb/eros243f4_f4_k3s23_s*.log` are in.

## Wake 08:18 PST 11-28 (run 3483, task 951, after the 07:59 PST host reboot)

- State found: 27 of the cell's 35 VBench logs had a `VB ` line. score951a (run 3392) ended rc 1 at 07:10 PST:
  task 975's clean-up had deleted the VBench environment at 07:08 PST (rebuilt 07:16 PST by task 914), so its
  last 6 rows failed at once ("taskset: failed to execute .../vbench_env/bin/python.fasth3-score"). score951b
  died with the 07:59 PST reboot during first 2's seed-3 dynamic pass.
- The 8 passes left restarted 08:33 PST on blx04's scoring places (run 3483, both --resumable, `--local`):
  - `score951ra`: R/vb-eros243f4.rest-a.list = first 2 seed 4 motion, first 2 seed 4 dynamic, first 3 seeds 0-1;
  - `score951rb`: R/vb-eros243f4.rest-b.list = first 2 seed 3 dynamic, first 3 seeds 2-4.
  The first-2 rows come first in both, so that verdict is in first (about 09:20 PST), first 3 about 10:30 PST.
- `note951` (detached, tt-project/t875/note951.sh): once the 30 logs of default and first 2 are in, it writes
  R/vbsum-eros243f4.txt and posts the first-2 line with `ttp note` (text also in R/first2-note.txt).
- Partial table at 08:35 PST (first 2 against default): subject +0.0076, background +0.0064, imaging +0.0202
  (5 seeds each), motion -0.0006 on 4 seeds (default's seed sd 0.0008), dynamic 1.0 = default on 3 seeds.
  Not lower on any mean so far.
- Exabox not used: no usable node for scoring (a06u08 left bh_wan_machines; a07u02/a07u08 are others', msg 1388).
- Next, at the wake (30 logs in): read R/vbsum-eros243f4.txt, confirm the first-2 verdict, set it in
  tt-project/t875/verdicts.json (copy to R/verdicts.json), `fasth3-cpu python3 tt-project/t875/sheet875.py html`,
  `ttp note` it, name the default-on change for task 884. First 3 the same once
  R/vb/eros243f4_f4_k3s23_s[0-4].log have their `VB ` line (wait on score951ra/rb in run 3483).

## Wake 09:25 PST 11-28 (run 3497, task 951): first 2 passes, first 3 still scoring

- First 2 low-res (10Eros-Max 10 s, 4 forwards, first 2 forwards at 896x512, `f4_k2s23`): **passes**. All 30 VBench
  logs of the default and first 2 are in (R/vbsum-eros243f4.txt). Against the default on the same 5 seeds: subject
  +0.0076 (worst seed -0.0056), background +0.0064 (worst -0.0168), imaging +0.0202 (worst +0.0147), motion -0.0005
  (worst -0.0015; the default's own seed-to-seed sd is 0.0008, so level), dynamic 1.0 on every clip of both.
  vbsum875.py calls a mean "lower" under -0.01; none is. Look passed (sheet), loudness after sulphur's export
  -0.8 LU (under the 2 LU line), no clipping. Clip 9.48 s -> 6.94 s; gap to 3.7 s: 3.2 s.
- Recorded: tt-project/t875/verdicts.json (copied to R/verdicts.json), sheet rebuilt 09:33 PST
  (/home/smarton/fasth3/private/lowres-5seed-sheet/index.html), `ttp note` 09:35 PST.
- Default-on change (a landing task's, not this one's: no_push here): origin/ltx-rt head 9956b802b07 already has
  `LOWRES_DEFAULTS` with 10Eros-Max 6 s and HyperFlow 6 s and 10 s, and the warm-up that runs each cell once. Add
  one line: `(EROS_MAX_BETA7_FIX1, 72, 48, 84, 4): (2, "2/3"),  # 10 s`. Off: `MINIMAX_H3_LOWRES_STEPS=0`.
- First 3 low-res (`f4_k3s23`, 5.70 s, gap 2.0 s; look passed, loudness -1.4 LU): 0 of 5 VBench logs in at
  09:31 PST; score951ra (seeds 0, 1) and score951rb (seeds 2, 3, 4) of run 3483 are on it, about 32 min a clip,
  so about 11:00 PST. Watcher `note951k3` (run 3497, tt-project/t875/note951k3.sh) posts its line with `ttp note`
  the moment the 5 logs are in and writes R/first3-note.txt.
- Next, at the wake: `bash tt-project/t875/note951k3.sh tt-project/state/runs/3483` (prints the posted note, or
  makes it if the watcher died), read the `f4_k3s23` line of R/vbsum-eros243f4.txt, set the first-3 verdict in
  verdicts.json (copy to R), `fasth3-cpu python3 tt-project/t875/sheet875.py html`, `ttp note`, hand off done.
  If first 3 passes too, name it as the faster default for the same cell (`(3, "2/3")`, 5.70 s) and say that its
  loudness gap is the larger one (-1.4 LU); if it is lower on a mean, it stays off with its numbers.

## Wake 11:32 PST 11-28 (run 3528, task 951): background first look (msg 1532), first 3 at 2 of 5

- Update 11:15 PST (user msg 1532: "maybe we need to stop doing the low res first step as well."; no low-res
  or Sol default reaches serving before its background-stability row): report first 3 as planned, add the
  background look for both arms, name the clip folders, prepare no default-on for first 3. This replaces the
  09:25 section's "name it as the faster default". Watcher `note951k3` stopped (its note named a default) and
  note951k3.sh retired; final951.py does the last step.
- Clips for the background-stability task (990; its tool /home/smarton/fasth3/private/background-stability/TOOL
  did not exist yet at 11:35 PST): R/out/eros243f4/ with `f4_k0_s{0..4}.mp4` (full resolution, the default),
  `f4_k2s23_s{0..4}.mp4` (first 2 low-res), `f4_k3s23_s{0..4}.mp4` (first 3). Same seeds, 1344x768, 243 frames.
  They are text jobs (the fox prompt: "... pine forest behind ... the camera tracks back slowly"), so camera
  motion over a static background, but not start-frame or reference mode.
- First look, bg951.py (run through fasth3-cpu, rc 0): forest left and right of the fox, Farneback flow on
  textured pixels, one affine camera fit a frame pair, what is left = background motion that is not the camera's.
  R/bg951-eros243f4.txt, full-size px a frame, mean of the frame pairs, 5 seeds:
  | arm | camera | left, median | left, p90 | p90 by seed 0-4 |
  |---|---|---|---|---|
  | f4_k0 (full res) | 1.088 | 0.245 | 1.269 | 0.918 1.448 1.179 1.745 1.054 |
  | f4_k2s23 (first 2) | 0.851 | 0.186 | 0.875 | 0.468 0.847 1.006 1.148 0.906 |
  | f4_k3s23 (first 3) | 0.828 | 0.186 | 0.967 | 0.518 0.975 1.028 1.232 1.082 |
  First 2 is under the default on 5 of 5 seeds, first 3 on 4 of 5 (seed 4 +0.028). The low-res arms' camera
  moves a little less. x-t images (sheet img/eros243f4_s{seed}_xt.png: tree-top band, time downwards, default on
  top, then first 2, first 3), seeds 1, 3, 4 viewed: tree lines parallel in all arms, the forest sways with the
  camera as one piece, no swimming, no more sway than the default. A first look only: #990's measure decides.
  In verdicts.json ("look") and on the sheet.
- First 3 VBench at 11:33 PST: seeds 0 and 2 in (a clip takes 64-102 min on the 4 places today), seed 1
  (score951ra) and seed 3 (score951rb) scoring, seed 4 queued behind seed 3; all 5 likely 13:00 PST,
  conservative 13:45 PST. Not sent to exabox: no landing waits on it (msgs 1371, 1532). On the 2 seeds, against
  the default on the same seeds: subject -0.0020, background -0.0043, imaging +0.0217, motion -0.0012 (default's
  seed sd 0.0008), dynamic equal: no mean under the -0.01 line so far.
- Next, model-free: retry_when `bash tt-project/t875/wait951.sh` (0 once the 5 logs are in or both jobs ended),
  then on_pass_cmd `python3 tt-project/t875/final951.py`: vbsum, the first-3 sentence into verdicts.json (both
  copies), sheet, commit, `ttp note` once (R/first3-note.txt), the done hand-off. Exit 1 = a row is missing: read
  the logs R/vb/eros243f4_f4_k3s23_s*.log and run 3483's score951ra/rb logs. Tried in a fake tree with stub
  commands: a row missing (exit 1), pass twice (one note), lower on a mean (stays off).

## Wake 14:16 PST 11-28 (run 3546, task 951): first 3 holds on VBench, stays off; task ends

- All 5 first-3 VBench logs in (score951ra/rb of run 3483 ended rc 0). `f4_k3s23` against the default on the same
  5 seeds: subject +0.0026 (worst seed -0.0145), background +0.0004 (worst -0.0154), imaging +0.0205 (worst
  +0.0131), motion -0.0010 (worst -0.0018; the default's seed sd is 0.0008, so a little outside it, far inside the
  0.01 rule), dynamic equal. Not lower on any mean. Look passed before, loudness -1.4 LU.
- Background: task 990 scored these same clips on its measure (cells990.py `lowres-v1t-10s-4` and
  `lowres-v1t-10s-4-first3`; sheet /home/smarton/fasth3/private/background-stability/index.html of 13:21 PST,
  provisional until its final table): background motion against full resolution 0.97x with first 2 (pairs 0.85,
  1.33, 0.81, 0.87) and 0.81x with first 3 (0.87, 0.80, 0.81, 0.75), "stable like dense" for both; seed 3 is not
  counted (camera still in the full-resolution clip). bg951.py agrees on the means (0.875 and 0.967 against 1.269
  px a frame, p90), not on seed 1 of first 2 (under the default there, 1.33x on 990's own-mask measure).
- State: first 2 is on by default on ltx-rt since f75018c4f31 (`(EROS_MAX_V1_TURBO, 72, 48, 84, 4): (2, "2/3")`,
  task 985; text jobs only: a request with condition rows runs at full resolution); blx04 served 372c0cd84cd at
  13:57 PST, which does not have it. First 3 is not turned on and nothing is prepared: no new low-res cell until
  the user says low-res continues (msg 1532). Its change would be that row's `(2, "2/3")` -> `(3, "2/3")`.
- final951.py run by hand (its line now cites 990's rows): verdicts.json (ecca8de69c3), sheet rebuilt 14:18 PST,
  `ttp note` sent once (R/first3-note.txt). Nothing left running; no device job.
