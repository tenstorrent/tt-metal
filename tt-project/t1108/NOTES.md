# t1108 notes (repainted background on tt-metal main; re-pointed 15:17 PST 12-01)

Question now: on case ex4 (hedgehog), start frame only, 10 s, 1344x768, does the background get repainted when the clip
is rendered from tt-metal main? Arms: Mystic 0.25 (m025), 10Eros-Max Turbo (v1t), HyperFlow (hf), LightX2V (lx); seeds
42, 43, 44. Output folder: /home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/ (RULE.txt written first, never
rewritten; clips/, strips/, TABLE.txt). Data: /home/smarton/fasth3/data/t1108/ (out/<sha12>-<label>/, jit/, dit_cache/ links).

## State at 15:45 PST 12-01
- main tip ef845e9eb28a370e7f7c19f3cba6dd46803dddc5 built clean in worktrees/t1108-main (build1108.done = 0).
- main's own pipeline reads only the diffusers shards, so the two pruned files (v1tm025, v1t: folded AdaLN table, no
  time embedder) go through the driver-side re-pack repack1108.py, the same path for both. CPU dry run of both passed
  ($TTP_RUN_DIR of run 4032, dry1108.log: HEADERS_OK, AdaLN output error about 0.13% of the whole, DRY_ALL_DONE).
- HyperFlow and LightX2V run as they are through main's MiniMaxH3TurboPipeline (settings of #1060).
- Chain `chain1108` launched 15:42 PST (ttp detach, run 4032): first job m025.1 = blx04 job 007, behind a quad job and
  sulphur's yield job. Cap: 5 started jobs in all (chain1108.jobs). Order and picking rule: head of chain1108.sh.
- The first Mystic job compiles kernels cold and is expected to be cut (exit 7); the next one continues.

## State at 15:56 PST 12-01 (run 4040, woken by the 15:32 PST update)
- Job 007 (m025.1, submitted 15:42 PST) left queued: no sweep job of #1109 in the queue or run today at 15:55 PST; 007
  sits behind quad's 005 and sulphur's 006, so it starts after the 20-minute mark (16:02 PST) anyway. t1110's job 008
  is behind it. Said in the 15:56 PST note.
- The relayer's served-API cells (15:18-15:22 PST, /home/smarton/chat-run/drift2/, read only) are in table1108.py as
  existing cells; bgkept.relayer.jsonl is our own bgkept.py run on those six files (kept_min Mystic 0.38 / 0.59 / 0.25,
  Turbo 0.56 / 0.56 / 0.86: the relayer's line). Their export is the served crf 17; Sol off by their rows.
- For the look: the relayer's strips of those six (drift2/*.strip.jpg, mystic8d-sheet.jpg, today-sheet.jpg) show what
  'repainted' and 'kept' look like on the served tree; read one pair beside our own strips.

## State at 16:15 PST 12-01 (run 4042, woken by the 15:55 PST update)
- chain1108.sh now holds the sweep-first gate: after a job of ours ended, the next is submitted only once a job of
  task #1109 (command matching t1109|run1109) is queued, running or newly ended on blx04; after 30 minutes with none it
  submits and says so in a note. The chain was stopped and relaunched under run 4042 (it adopted job 007). Job 007 (m025.1) started 16:08 PST; its first job compiles kernels cold.
- post1108.sh sends each arm's measure and strip paths to the user by `ttp notify` as its clips land
  (post1108.<label>.notified exists once sent; if missing after a post, send it by hand). The rule's word (kept or
  repainted on main) needs the look: a wake sends it by a second notify, Mystic first.
- wait1108.sh modes: `arm <label> <epoch>`, `pair <epoch>`, `end <epoch>`. After a look write the clip count into
  looked.<label> (the third field of post1108.<label>.posted), or the arm probe passes again.
- same1108.py (detached as same1108, run 4042; output same1108.json): the 332 tensors Turbo and Mystic share, through
  the re-pack, identical or not. Its result goes into TABLE-notes.txt (table1108.py appends that file as it is).
- Disk (point 4 of the update): nothing re-packed or converted is written (the transformer is converted in memory,
  create_cache=False); the data folder holds raw frames (about 376 MB a clip) and the JIT cache only.
- Relayer strips read at 16:14 PST for comparison (drift2/, seed 42): Mystic at 50% the Greenfield sign is half
  hidden behind new plant shelves, at 75% and 100% the sign is gone and the wall is plant shelves (repainted); Turbo
  keeps the sign and wall to 100% (kept).

## State at 16:25 PST 12-01 (run 4042, after job 007)
- Job 007 (m025.1) ended 16:18 PST, status failed exit 1, no clip. Cause from its log (last lines: pytest summary
  `1 failed ... in 555.90s`; first error line 2873 `E Failed: Timeout (>555.0s) from pytest-timeout`): the first clip
  compiled every kernel cold (encoder 66 s, VAE encode 64 s, denoise 69 s of which the 7 later forwards 2.25 s each,
  VAE decode 44 s) and was in the audio decode (vocoder) at 85 s when pytest's timeout fired; load 213.5 s + about
  14 s before the clip. The JIT cache grew from 0.5 G to 2.7 G, so the next job starts warm up to the vocoder.
- Fixes (driver side only): run1108.sh maps a cut by pytest's timeout (one failed test, 'Failed: Timeout ... from
  pytest-timeout', no error) to exit 7 = out of time; chain1108.sh treats a failed job listed in chain1108.cut (007,
  read by this run) like exit 7 and counts the gate's 30 minutes from the end of our last job; a sweep job submitted
  after our last job also passes the gate. device-lint passes on the edited job script.
- Chain relaunched 16:23 PST as detached job chain1108b of run 4042 (rc path in chain1108.rcfile, read by
  wait1108.sh); it replayed m025.1 and waits at the gate for m025.2: a task #1109 job on blx04, or 16:48 PST.
  Jobs started: 1 of 5.
- same1108.json (16:19 PST): 534 file tensors, 332 shared, 202 fused; 638 re-packed, 336 from shared tensors only, all
  336 identical for both files, 302 differ. In TABLE-notes.txt.

## State at 17:50 PST 12-01 (run 4055, after job 017)
- Job 017 (m025.2, submitted 16:40 PST, ended 17:42 PST) completed: 3 clips (seeds 42, 43, 44), load 208 s, first clip 73.6 s, warm 24.5 s.
- Mystic 0.25 on main: REPAINTED on 3 of 3 seeds by RULE.txt. bgkept kept_min 0.199 / 0.197 / 0.200 (served ltx-rt
  cells 0.38 / 0.59 / 0.25); the AI look at the 0/50/100% stills agrees (looks.json; seed 43 still kept at 50%).
  Notified 17:45 PST (normal), looked.m025 = 3, interim TABLE.txt written, obligation progress recorded.
- Like for like checked against task #1109's ltx-rt records (job 016): same start noise sha (seeds 42, 44), same step
  grid and prompt. In TABLE-notes.txt with the stage times (warm clip 20.77 s, forward 2.254 s) and the gap line.
- New: pairs1108.sh <m025|v1t> (served ltx-rt clip left, main right; called by post1108.sh after each arm; hf and lx
  have no served clip). The three m025 pairs and the served copies are in the deliverable folder.
- Chain chain1108b (pid 3046143, run 4042) is alive and retries the Turbo submit (v1t.1) once a minute: FastH3's own
  gate refuses while two FastH3 jobs wait on blx04 (030 quad, 031 task #1110, 032 task #1109 queued at 17:45 PST).
  Jobs started: 2 of 5; 3 left for Turbo, HyperFlow, LightX2V, no retry margin.
- Open: Turbo is the control for the re-pack. Turbo kept on main = the Mystic LoRA at 0.25 repaints, on main too;
  Turbo repainted on main while the served Turbo cells are kept (0.56 / 0.56 / 0.86) = the re-pack or main itself
  is suspect, and the Mystic answer does not stand as it is.

## Files
- run1108.sh (job), drive_t1108.py (pytest driver, copied into the main worktree for a job and removed), repack1108.py,
  chain1108.sh, blx04-submit.sh, spec-<label>.txt, post1108.sh + post1108.py (export crf 17, bgkept, strips, sheets, note).
- chain1108.results (one line a job, PST), chain1108.state, chain1108.jobs, chain1108.done (exit code at the end),
  post1108.<label>.posted, bgkept.<label>.jsonl, bgkept.relayer.jsonl, post1108.<label>.log.

## Next step (a standard wake: it looks at stills)
1. `cat tt-project/t1108/chain1108.results`; a failed job: read $R/out/<sha12>-<label>/batch/run.last.log (last 20
   lines and first error) before anything else. To go on after a fix: relaunch the same chain command (it adopts).
2. For each posted arm: Read strips/look/main-<label>-ex4-s<seed>.jpg (0/50/100%), apply RULE.txt, set the bgkept
   numbers (bgkept.<label>.jsonl) beside the look. Say the look is by an AI on stills.
3. `ttp notify` (normal) per arm as it is read, Mystic first: kept_min per seed, strip paths, kept or repainted on
   main by RULE.txt; write looks.json (clip -> read, note) and looked.<label>.
4. TABLE.txt: one row per arm and seed (tree sha, model, forwards, attention mode = main's own all-dense attention,
   NEW, kept_50 / kept_100 / kept_min, stills read, strip path), an `export:` line, that Turbo and Mystic went through
   the same re-pack, how the seed is set and how the frame conditions, what could not run and why.
5. `ttp obligation progress o379` then `receipt`; tp-commit; remove /tmp/t1108.dNOvO5 and /tmp/t1108_*.py; result.json.

## State at 18:54 PST 12-01 (run 4064): Turbo read, the control FAILS

- Turbo on main (job 036, 3 clips): stills repainted 3 of 3 (looks.json), kept_min 0.46 / 0.50 / 0.44 (measure says kept:
  'stills and measure disagree', the stills decide). `looked.v1t` = 3.
- Like-for-like ltx-rt side: task #1109's same-driver rows, copied read-only to `clips/ltxrt-box-<arm>-ex4-s<seed>.mp4`
  (s000 = Turbo as served, job 042; s025 = Mystic 0.25, job 035; both all dense, same start-noise sha on 42/43/44).
  Our bgkept run on them: `bgkept.ltxrt-box.jsonl` (Turbo 0.59 / 0.58 / 0.85, Mystic 0.39 / 0.26 / 0.20). Turbo stills read
  by this task: kept 3 of 3. So the same Turbo request keeps on ltx-rt and repaints on main through the re-pack.
- Meaning: main's Mystic and Turbo rows do not answer the question; re-pack first suspect, main's tree second.
  `table1108.py` prints a CAUTION under the arm verdicts and the same-driver block; `TABLE-notes.txt` has the Turbo
  control, the reconcile (17:55 PST update) and the 11 differences as checked / not checked.
- New: `pairs1108box.sh <m025|v1t>` (same-driver ltx-rt left, main right; six pairs made), strips of the ltxrt-box and
  ltxrt-served Turbo clips under strips/ and strips/look/.
- Start-frame conditioning compared by code read (encode + noise-augment to t = 0.999 same in both trees, apart from
  ltx-rt's optional low-res stage). Nothing else of the 15 differing pipeline files was read.
- Sent: `ttp notify` (normal) with the Turbo result (cut to 2,000 chars by the harness; full text in
  `state/runs/4064/notify-v1t.txt`), the full answer in result.json `message`.
- Queue at 18:53 PST: Quad's job 044 running (25 min cap, since 18:45 PST), hf.1 = job 045 next. lx.1 would be the 5th
  and last started job (no retry left for either arm).
- Follow-up filed in the hand-off (not run here: outside the 5 jobs): the re-packed Turbo weights on ltx-rt, to split
  re-pack from tree.

Next step: as before from (1): `tail chain1108.results`; for hf then lx: read `strips/look/main-<label>-ex4-s<seed>.jpg`,
RULE.txt beside `bgkept.<label>.jsonl`, looks.json, `looked.<label>`, notify (under 2,000 chars), table1108.py. The hf and
lx rows have no ltx-rt clip of the same request: say so; they answer only 'does main's tree with main's own loader keep
this background'. At the chain's end: final TABLE.txt, check it, then `ttp obligation receipt o379 "<TABLE.txt path, the
four arms' words>"` (task rules: this task is a required owner of o379; the receipt is owed once the deliverable exists
and is checked). Remove /tmp/t1108.dNOvO5 and /tmp/t1108_*.py, tp-commit, result.json `done`.

## State at 19:28 PST 12-01 (run 4069): rows void, HyperFlow seed 42 kept, last job to LightX2V

- 19:00 PST update done: `table1108.py` marks main's Mystic and Turbo rows VOID (set `VOID`), prints the reason, and lists
  task #1109's ltx-rt adapter rows (labels hf, lx; read from its index.jsonl and bgkept.jsonl) once on record.
  TABLE-notes.txt: the decision, 'why the re-pack differs: not known' (only the AdaLN step table error was measured).
  No job, no repair, no follow-up for the re-pack.
- HyperFlow on main, job 045: one clip (seed 42), kept (kept_min 0.85; stills kept, looks.json; `looked.hf` = 1).
  Load 381 s (HyperFlow weights converted, 325 s, not cached) + first clip 85 s: the time guard stopped before seed 43.
  Notify sent (normal), text in /tmp/t1108_notify_hf.txt until the scratch is removed.
- Last job re-pointed: the chain had queued hf.2 as job 049 (one more clip at best). Stopped the chain with
  `ttp detach --stop chain1108b`, cancelled 049 in the queue (never started: not in chain1108.jobs), added rule 0 to
  `chain1108.sh` (`chain1108.prefer` = lx), removed the hf.2 lines from chain1108.state, relaunched as detached job
  `chain1108c` of run 4069 (`chain1108.rcfile` points at its rc file). lx.1 = job 053, queued 19:27 PST behind jobs 050,
  051 (task #1109) and 052 (task #1112). It is the 5th started job: after it the chain says 'job cap reached' and ends.
- LightX2V: 4 forwards, steps=5, shifts 6.0 / 3.0; the transformer leaf is task #1060's (symlink in dit_cache); if it
  misses, the load is about 380 s and 1 to 3 clips fit.

Next step (standard wake, reads stills): `tail chain1108.results`; job 053's log if it failed (last 20 lines, first error);
read `strips/look/main-lx-ex4-s<seed>.jpg` beside `bgkept.lx.jsonl` by RULE.txt; looks.json; `echo <n> > looked.lx`;
notify (normal, under 2,000 chars); `python3 table1108.py ef845e9eb28a370e7f7c19f3cba6dd46803dddc5`; check TABLE.txt
(#1109's hf/lx rows on ltx-rt beside ours; its lx default is dsss, like for like only with its all-dense clips);
`ttp obligation receipt o379`; delete /home/smarton/fasth3/data/t1108/repack (re-packed files) and what else is not
needed; remove /tmp/t1108.dNOvO5 and /tmp/t1108_*; tp-commit; result.json `done`, `no_push`, with a follow-up
'continue: HyperFlow seeds 43 and 44 on main' (and LightX2V seeds if any are missing).

## State at 19:57 PST 12-01 (run 4076): LightX2V read (kept 3 of 3), one more job for HyperFlow seeds 43 and 44

- Job 053 (LightX2V): 3 clips, kept on 3 of 3 (kept_min 0.626 / 0.797 / 0.822; stills kept; looks.json; `looked.lx` = 3).
  Notify (normal) queued, text in state/runs/4076/notify-lx-final.txt. It called the table final: that was before the
  19:45 PST update reached this run (19:58 PST). A low notify with the correction is queued too.
- `table1108.py`: the block 'Main beside ltx-rt, the adapters' (main's clip beside task #1109's all-dense ltx-rt clip of
  the same seed: kept_min, noise sha, step grid, pair file); the head comes from `TABLE-head.txt` (hand-written answer).
  A bug fixed there (an inner loop overwrote `sha`). `pairs1108box.sh hf|lx` builds the adapter pairs.
- The 19:45 PST update: job cap 6, one more job for HyperFlow on main, seeds 43 and 44. `chain1108.sh`: CAP=6 and
  `NOGATE=1` (submit at once). `drive_t1108.py`: a later clip of a job needs the recorded warm clip time + 20 s, or
  10 + 2.25 x forwards + 20 s when none is on record (48 s for HyperFlow), so seed 44 is not refused on a guess.
  Relaunched as detached job `chain1108d` of run 4076 (`chain1108.rcfile`): hf.2 = blx04 job 057, queued 19:55 PST
  behind job 055 (another project) and job 056 (task #1115). It is started job 6 of 6: nothing follows it.
- Risk: the HyperFlow load is cold (381 s in job 045; other tasks' leaves were written by ltx-rt trees and are not
  used, so the row stays main's own loader). 15 s start + 381 s load + 62-85 s first clip + 21-27 s warm clip against
  the 540 s deadline: both clips fit only if the load is no slower than in job 045. One clip: report it, no further job.
- Deleted the 10 lossless .yuv files of the exported clips (data folder 3.3 G). Milestone receipt on o379 filed
  (main-vs-ltx-rt) at 19:50 PST; it leaves the obligation open.
- TABLE-head.txt says NOT FINAL and point 3 says seeds 43 and 44 are queued: rewrite both after job 057.

Next step (standard wake, reads stills): `tail chain1108.results`; if job 057 failed or gave fewer than 2 clips, its
log's last 20 lines and first error line (`tt-device-mcp logs -j 057`); read `strips/look/main-hf-ex4-s43.jpg` and
`-s44.jpg` beside `bgkept.hf.jsonl` by RULE.txt; add `main-hf-ex4-s43` / `-s44` to looks.json; `echo <n> > looked.hf`;
`bash pairs1108box.sh hf`; TABLE-head.txt (final; the HyperFlow arm verdict if 2 or more seeds) and the Jobs paragraph
of TABLE-notes.txt (job 057: load time, clips); `python3 table1108.py ef845e9eb28a370e7f7c19f3cba6dd46803dddc5` and
check main's HyperFlow rows sit beside task #1109's (same seeds), each with its strip and pair; notify (normal, under
2,000 chars, PST); `ttp obligation progress o379`; delete the new .yuv files; tp-commit and `tp-commit --check`;
result.json `done`, `no_push`, cells hyperflow-main-s43 / -s44 as run or as not run with the reason. No further job.

## State at 20:50 PST 12-01 (run 4082): FINAL. HyperFlow seeds 43 and 44 kept; table final; nothing queued

- Job 057 (HyperFlow, 20:24-20:32 PST): both clips, load 377 s (cold), first clip 59.9 s, warm clip 23.6 s, exit 0.
  kept_min 0.840 / 0.857 (seeds 43 / 44); stills kept on both (looks.json; `looked.hf` = 3). HyperFlow on main: kept 3 of 3.
- Main beside ltx-rt (task #1109's clips, same seed, noise, grid, all dense): HyperFlow 0.852 / 0.840 / 0.857 against
  0.846 / 0.833 / 0.847; with LightX2V's two pairs the trees agree within 0.02 on 5 of 5 pairs.
- TABLE-head.txt is the final answer; TABLE.txt regenerated; pairs for hf seeds 43 and 44 built.
- Deleted: the two new .yuv files and main's kernel cache (data folder 0.5 G). No job of this task is queued or running.
- Left: the worktree tt-project/worktrees/t1108-main (main ef845e9eb28a with its build), for the harness to prune.

Nothing is left to do for this task.
