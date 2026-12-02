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
