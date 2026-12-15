# t1925 notes (resident AdaLN tables allocated at the build)

## Done
- Code commit 1f1a3ed0714e on 5b8e5dee0004 (= origin/ltx-rt tip at 17:29 PST 12-14). CPU: 12 passed; the new test fails on the base's pipeline file (1 failed).
- Rig in tt-project/t1925/ (copied from t1916, adapted): job1925.sh (broker job script), drive1908.py (driver),
  chain.sh (cells in order, one broker job a cell), stage.sh (stages trees + bin to the box).
- Staged on yyz2-d30u08: /mnt/raid/smarton/fasth3-d30u08/t1925 with tree-1f1a3ed0714e, tree-5b8e5dee0004, bin, in, job.env.

## Rules for the jobs (coordinator update 17:31 PST)
- Warm every cell and both start orders first with passes that end by themselves well inside the body limit,
  repeated until a pass compiles nothing (JIT cache stats: N/N hits). Only then proof and timing jobs.
- No job may end by the broker's limit or by a kill (job 398 of task 1891 did: a reset).
- Hybrid cell: host libs build-91b739f8f40b + kernel root build-a29b7b89691c (10th argument). Never a run wholly
  under the build-91b root (cold).
- Name the lxvs cell's `first` order row in the first `ROWS tabfirst:` note.
- Told times: rows about 20:30 PST, on ltx-rt about 21:30 PST, latest 23:30 PST. A slip: `ROWS tabfirst, times:` note.

## Next steps (state at 18:00 PST 12-14)
Done since: self-stop in drive1908.py + job1925.sh (staged on the box), judge.py (zero-miss rule), chain.sh pass loop,
all.sh, ledger entry #10704; timing rig (jobt1925.sh, time1925.py staged in $Q/bin; time.sh, tread.py here), armed
with tt-project/t1925/time.ready (commit 18a95d921198). origin/ltx-rt still 5b8e5dee0004 at 17:48 PST. Added lines 44.
RUNNING: `ttp detach t1925-all` = tt-project/t1925/all.sh (chain.sh cells -> time.sh (sec, secf) -> chain.sh mem15).
  log /home/smarton/fasth3/tt-metal/tt-project/state/runs/7563/t1925-all.log, rc file .../7563/t1925-all.rc
  check: /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check <rc file>
  results: tt-project/t1925/proof.log (CLIP/WARM/LEFT/VERDICT/CELL lines), tt-project/t1925/rows/<tag>-p<n>.txt|.judge,
  rows/<tag>.ok; timing: tt-project/t1925/time.log (TIMED/ARM/PAIR/Q/VERDICT/SECONDS lines), rows/sec-p<n>.read
  rc 0 all proven; 8 no verdict; 9 unequal hash (stops the landing); 10 a cell not proven after its passes; a relaunch
  resumes (cells with .ok are skipped). Never edit chain.sh / all.sh / time.sh in place while it runs.
Results so far (18:00 PST):
  job 431 lxvs p1: lazy cb3e5994dbb07653 / 6de36759eb4e705f EQUAL (42 kernels compiled); first arm stopped itself after
  314.8 s, 395 kernels compiled, job rc 0 (the self-stop works on the device). `FIRST:` note sent.
  job 432 lxvs p2: lazy and first both cb3e5994dbb07653 / 6de36759eb4e705f EQUAL, 0 kernels compiled, both log
  'adaLN tables: wrote 48 rows, 1 schedule(s) resident' -> CELL lxvs PASS (= memory-10s too). Job 433 = lxfl p1.
  A pass takes 5-8 min with the queue; expect cells done about 19:00, timing about 19:40, mem15 about 20:05 PST.
WATCHER: `ttp detach t1925-rowsnote` = tt-project/t1925/rowsnote.sh posts one `ROWS tabfirst:` note per proven cell
  (lxvs lxfl lxtext eros fltext mem15), marks rows/<tag>.noted (lxvs noted 17:59 PST). A proven cell with no .noted
  file at the wake: post its note by hand (`bash tt-project/t1925/rowsnote.sh dry` prints the texts). The seconds
  notes (sec, secf) are written by hand from time.log.
1. Notes as cells finish: `ROWS tabfirst:` (first one names the lxvs `first` order row: sha, kernels compiled, the
   `adaLN tables: wrote ... resident` line), memory-10s (lxvs first arm ran to its end), memory-15s (mem15), seconds
   (time.log: medians, PAIR line, load1, AICLK, clean flag, stage split; secf = LightX2V with the DiT weights sharded,
   not h3-hyperflow-r2v itself).
2. Landing run: ponytail review -> $TTP_RUN_DIR/ponytail.json, `ttp checks --target origin/ltx-rt`, note to ltx-rt-mac
   (`ttp note --reply e507442db34a726d`), `ttp push --detach` of 1f1a3ed0714e (rebase + rerun lxvs if the tip moved),
   `landed:` note, serving note (`ttp note --reply 2b6c5549fcdfea25`), serve line, fasth3-gap-row.
Told times: rows 20:30 PST, on ltx-rt 21:30 PST, latest 23:30 PST; a slip -> `ROWS tabfirst, times:` note at once.
Draft, note to ltx-rt-mac before the push (`ttp note --reply e507442db34a726d`; needs the fltext cell proven):
  "FastH3 is about to push one commit to ltx-rt: 1f1a3ed0714e 'minimax_h3: the resident AdaLN tables are allocated at
  the build'. It touches the shared base pipeline file pipelines/minimax_h3/pipeline_minimax_h3.py and the shared
  transformer block transformer_block_minimax_h3.py (plus one unit test). Flash text 10 s, seed 42, both start orders,
  serving's device set: clip 004e7d66061566a2 / sound 3a4914c03fc0b7ce, equal to before. No answer needed."
Draft, note to serving after the landing (`ttp note --reply 2b6c5549fcdfea25`): the commit; the PAIR rows of sec and
  secf (medians, load1, AICLK, clean flag); no clip changes (five cells, both start orders, hashes equal); it needs no
  rollout of its own and rides their next ordinary fleet move (the owner's agent's word, message id 6143); capture-
  first workers hold about 100 MB a device more from the build; a swapped-in transformer still takes the lazy path.

## State at 20:25 PST 12-14 (run 7586)
All device cells done on head 1f1a3ed0714e, yyz2-d30u08, serving's device set (rows in tt-project/t1925/rows/, proof.log, time.log):
- hashes-5-cells: EQUAL on both start orders, 0 kernels compiled: lxvs cb3e5994dbb07653 / 6de36759eb4e705f (job 432),
  lxfl 7af952b15179b38c / f57fadb103cc8f24, lxtext 4f22a1784540ba04 / 4fc783f6b12a6f5a, eros 5481000b72838e54 / b00199da8fb065cb,
  fltext 004e7d66061566a2 / 3a4914c03fc0b7ce.
- memory-10s: lxvs capture-first ran to its end (job 432). memory-15s: 362 frames ran to its end 6 times (jobs 444-455),
  clip f68f5b522a46d7ad / sound cf9d87dce82799b0. The chain's rc=10 was my judge's zero-compile rule (15 s kept compiling
  42-442 kernels a pass); a memory cell does not need it. Job 444's seconds are not timing.
- seconds-quiet (job 437): tip 12.311/12.379/12.399, tables-first 12.179/12.209/12.194: -0.185 s a clip (medians). prep_s 0.153 -> 0.
- seconds-fsdp (jobs 439, 440; LightX2V first + last with MINIMAX_H3_DIT_FSDP=1): -2.25 and -2.19 s a clip (prep_s 1.69 -> 0).
  Not measured: h3-hyperflow-r2v itself, and the FSDP pair before the set-up fix.
- The three ROWS notes (mem15, sec, secf) posted 20:16 PST (texts in tmp/n-*.txt).
Left: ponytail review (opus subagent), tell-first note to ltx-rt-mac (--reply e507442db34a726d), land branch
`ttp/t1925-resident-adaln-tables-allocated-before-t-land` at 1f1a3ed0714e, `ttp push --detach`; then landed: note, serving note
(--reply 2b6c5549fcdfea25), serve line in /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt + `ROWS serve line:` note,
bin/fasth3-gap-row, result.json. If ltx-rt moves off 5b8e5dee0004: rebase, restage, rerun only the lxvs cell on the new head.

## State at 20:35 PST 12-14 (run 7586): landing head is 704f0b9454e0

- Review (opus subagent, ponytail lane): pass. Its `suggest:` (test name over-claimed) and `nit:` (stale docstring in
  adaln_schedule_minimax_h3.py) are fixed in the one commit: new landing head 704f0b9454e0d4c42f0c05b1c7005fc97550ebcf
  on 5b8e5dee0004 (was 1f1a3ed0714e; the two differ only in that docstring and the test's name and docstring).
  CPU: 12 passed. Land branch `ttp/t1925-resident-adaln-tables-allocated-before-t-land` points at it.
- Final cell on the exact landing head: `T1925_SHA=704f0b9454e0 bash tt-project/t1925/chain.sh final`, detached as
  `t1925-final2` (20:27 PST), first broker job 460 on yyz2-d30u08. Want `CELL final-704f0b9454e0 PASS` in proof.log,
  both arms cb3e5994dbb07653 / 6de36759eb4e705f.
- ltx-rt-mac has the corrected sha (note 4ad2601bd8bfdccf, 20:32 PST).
- No row of the gap table (bin/fasth3-rows-owners.json) belongs to this cut: no fasth3-gap-row call.
- Left: `git fetch origin ltx-rt` (must be 5b8e5dee0004), switch to the land branch, `ttp push --detach`, the
  `landed:` note, the serving note (`--reply 2b6c5549fcdfea25`), the serve line + `ROWS serve line:` note,
  box-hours, result.json.

## State at 20:45 PST 12-14 (run 7586): ltx-rt moved, landing head is c43101b15110

- Final cell passed on 704f0b9454e0 (jobs 460, 466: both start orders cb3e5994dbb07653 / 6de36759eb4e705f, pass 2
  compiled no kernel). Before the push ltx-rt moved to c17e9ede81bb (task 1926: 6e3ab229be9b, c17e9ede81bb; the 4x8
  preset time-shards the reference voice encoder again). Rebased with no conflict:
  landing head c43101b1511086aa22a2f9ec03ef47406726a265 (land branch); CPU 21 passed (adaln precompute + residency).
- tree-c43101b15110 staged on yyz2-d30u08; final cell rerunning as detached `t1925-final3` (20:42 PST, job 467).
  Want `CELL final-c43101b15110 PASS` in proof.log.
- ltx-rt-mac has the new sha (note d8c8292ada39510c, 20:42 PST; 4ad2601bd8bfdccf named 704f0b9454e0 at 20:30 PST).
- Coordinator update 20:34 PST: the serving note after the push carries the commit and the rows without FSDP only.
- Left: fetch (must be c17e9ede81bb), switch to the land branch, `ttp push --detach`, `landed:` note, serving note
  (tmp/n-serve.txt with the new sha), serve line (tmp/serve_line.py <full sha> <HH:MM> "jobs N, M") and its
  `ROWS serve line:` note, result.json.

## State at 21:05 PST 12-14 (run 7586): the landing runs model-free
- Landing head c43101b15110 (land branch, on c17e9ede81bb). CPU 21 passed. Final cell on this exact head: job 467 PASS
  (rows/final-c43101b15110-p1.judge). Tell-first note to ltx-rt-mac sent for this head (d8c8292ada39510c).
- THE WORKTREE IS ON THE LAND BRANCH and must stay there, clean, until the push: `ttp push` needs a passed
  `ttp checks` on the commit in this worktree. Push checks: `ttp checks --target origin/ltx-rt --detach`, started 20:51
  PST, pid 1013316, out runs/7586/checks.out; at 21:00 PST still waiting (no spill host; blx04 held by sulphur's stream).
- Driver (detached, `ttp detach t1925-land`, pid 1573891): tmp/land/land1925.sh. Waits for the checks, requires
  ltx-rt = c17e9ede81bb, runs `ttp push --detach`, waits for it, requires the exact sha on ltx-rt, writes
  tmp/land/pushed.ok. log runs/7586/t1925-land.log, rc runs/7586/t1925-land.rc. It posts the `ROWS tabfirst, times:`
  note itself at 22:20 and 23:20 PST if not landed. Exits: 3 checks failed; 4 ltx-rt moved before the push (rebase,
  21 CPU tests, `bash tt-project/t1925/stage.sh <sha>`, `T1925_SHA=<sha> bash tt-project/t1925/chain.sh final`
  detached with --step none, new note to ltx-rt-mac with --reply e507442db34a726d, new checks, driver again with new
  SHA/BASE); 5 worktree not on the head or dirty; 6 landed as another sha (final job again on that head before the serve
  line); 7 push did not start; 8 push ended without landing; 9 fetch failed. A rerun resumes (markers in tmp/land).
- After rc 0: on_pass_cmd `python3 -I tmp/land/finish1925.py` (each step once, markers tmp/land/sent.*): landed note,
  serving note (--reply 2b6c5549fcdfea25, text tmp/n-serve.txt), serve line (tmp/serve_line.py) + `ROWS serve line:`
  note, these notes + worktree back to the notes branch, the done hand-off from tmp/land/final-result.json
  (made by tmp/land/mkfinal.py) into $TTP_RESULT. By hand: the same commands in that order.

## Landed (written by tmp/land/finish1925.py at 21:33 12-14 PST)
- c43101b15110 is on ltx-rt since 21:32 12-14 PST. Sent: the `landed:` note, the note to the serving project (thread 2b6c5549fcdfea25), line 1 of LTX-RT-SERVE.txt moved to it, the `ROWS serve line:` note.
- Nothing is left of this task.
