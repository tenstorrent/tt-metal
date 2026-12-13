# Task 1777 notes (ErosMax first+last stream: 2 small + 2 full)

State at 11:08 PST 12-13 (run 7031):
- Rule: RULE-1777.txt, committed c24eeaac0678 before any clip. Never rewritten.
- Scripts committed 8fbe1f6c7593 (all edited for the 2+2 arm; bash -n and ttp killscan clean). same1777.py checks hashes.
- RATE note sent about 11:03 PST. Order 5392 (11:06 PST): 2+2 goes on, same lines, pairs to the agent; acked.
- Staged on yyz2-d30u08 (stage1777.sh, base t1725/tree-3dba04a274bc, 0 files sent, hashes equal). Ledger entry 9979
  for my files there (in/t1777, bin/job1777.sh, tasks/t1777.env, t1777/). Tree tree-3dba04a274bc is ledger entry 9974.
- The one device job: chain1777 detached 11:05 PST (12 tokens, tag t1777-em-b1777-1-190503), job started 11:05:37 PST.
  Log tt-project/state/runs/7031/chain1777.log, /home/smarton/fasth3/data/stream-2p2/chain/<tag>.log; rc file
  tt-project/state/runs/7031/chain1777.rc (a later run: read CHAIN_END in the chain log instead).

## State at 11:13 PST 12-13 (run 7031): the device job is done, the reads run detached

- Device job t1777-em-b1777-1-190503: 237 s, rc 0, 12 rows, CHAIN_END rc=0, twin equal by bytes. same1777.py: SAME_END
  rc=0 (as served and 3+2 equal task 1771's by latent, frames and noise; 2+2 draws equal 3+2's).
- Seconds (/home/smarton/fasth3/data/stream-2p2/SECONDS.md, residue 0.000), seeds 42/43/44:
  2+2 8.07 / 7.73 / 8.38, mean 8.06 s (load1 55.7 / 53.2 / 51.6): 2 x 0.66 small + 2 x 1.88 full = 5.09 s of forwards,
  upscale 0.31-0.39, between 0.28-0.39, encodes 0.50-0.66, decodes 1.56-1.72, rest 0.06-0.08.
  3+2 8.50 / 8.55 / 8.49, mean 8.51 s (load 50-64; 8.37 s in task 1771 at load 16). As served 9.27 / 9.29 / 9.22, mean 9.26 s
  (load 85-115). The host was loaded by another party's work: host parts of 2+2 are 0.1-0.4 s over task 1771's calm
  ones (upscale 0.28, between 0.26, encodes 0.46, decodes 1.56, rest 0.07 = 2.63 s; with them 2+2 is about 7.72 s).
- FIRST note sent 11:10 PST. READ-1777.txt (how the rule is read) and verdict1777.py committed b22dded8ce83 before
  any clip was measured.
- Detached 11:11 PST in run 7031: fin1777 (reuse, pack done; fetch of 534 MB takes about 30 min; then unpack, measure,
  score on the device backend), eq1777 (waits for fin/measure.done), post1777 (POST_WAIT=1), tail1777 (restarts
  fin/eq/post after a busy lock). Wait check:
  `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7031/tail1777.rc`.

## Calm-host timing job (coordinator's steer of 11:15 PST 12-13, acked 11:16 PST)

- Why: the first job's seconds were taken at load 50-115 (the box read load1 6.6 at 11:15 PST, after the job), so
  they cannot say whether 2 + 2 is under 8.0 s. One timing-only job: the first job's 12 tokens again under label
  em-c1777 (as served, 3+2, 2+2; a warm-up each, seeds 44, 42, 43; one model load, body 570 s), sent when the box's
  load1 is under 20 with the lane lock free (at most 15 min of waiting without the lock, then anyway with the load
  stated). No quality read: only latent hashes against the first job.
- Scripts: calm1777.sh (waits for fin/fetch.done first, so the quality rows are not delayed), calmsame1777.py,
  secs1777.py <label>. Detached 11:19 PST in run 7031 as calm1777. Log: runs/7031/calm1777.log (CALM_END rc=),
  /home/smarton/fasth3/data/stream-2p2/calm/{wait.txt,load-before-submit.txt,chain.log,SAME.txt},
  /home/smarton/fasth3/data/stream-2p2/SECONDS-calm.md. Its files on the box are under t1777/ (ledger 9979).
- In the ROWS note it is a line of its own: seconds per seed and mean per arm with the host load, the measured gap to
  8.0 s, and 'reconcile: per-step x steps + stages = whole clip, residue named' for 2 + 2. It changes no line of the
  verdict. Task 1778 (brightness constant) waits for this box: never hold the lock while waiting.
- Obligation o831: `ttp obligation progress o831 "<evidence>"` at least every 2 h; `ttp obligation receipt o831` once
  the ROWS note and the pairs are delivered and checked.
- Wait check for both: `ttp detach --check <runs/7031>/tail1777.rc <runs/7031>/calm1777.rc`.

Next step (exact), once tail1777.rc and calm1777.rc are there:
1. `tail -n 2 /home/smarton/fasth3/data/stream-2p2/{fin/fin.log,eq/eq.log,post/post.log}` (FIN_END, EQ_END, POST_END rc=0).
2. `python3 tt-project/t1777/verdict1777.py > /home/smarton/fasth3/data/stream-2p2/VERDICT.md` (last line VERDICT_END);
   read /home/smarton/fasth3/data/stream-2p2/measures/em-b1777/TABLE.md (VBench device rows; a 2+2 line within 0.002 of
   its bar gets a CPU score through fasth3-score), eq/EQ.md, the pairs and sheets under
   /home/smarton/fasth3/private/eros-mystic-levers/ (pair-em-b1777-s*.mp4, pair-32v22-1777-s*.mp4, sheet-1777-s*.png):
   look at one sheet.
3. `ttp note "ROWS stream 2+2: holds|does not hold ..."` (per-seed figures beside as served and 3+2, stage split, gap to
   8.0 s, open cuts). If it holds: `ttp note --to sulphur` (at most 1000 chars, shell length guard, ends
   "[Authored by AI]": keys = 3+2's with MINIMAX_H3_LOWRES_STEPS=2; seconds; "a split recipe for first+last and stream
   clips is served only on the owner's agent's word after the serving project's one-box proof and the agent's look at its
   clips"), then `ttp note "SENT stream 2+2: <note id>"`. If not: send nothing, name the figure and seed.
3b. Calm job: `tail -n 3 runs/7031/calm1777.log`, SECONDS-calm.md and calm/SAME.txt (CALMSAME_END rc=0) into the ROWS note;
   box-hours row is added by the chain.
4. Box cleanup (after both the fetch and the calm job are done) under `ttp lock --cpu yyz2-d30u08`: rm my files (ledger 9979's undo), `ttp machines change close 9979`;
   tree-3dba04a274bc and ledger 9974 only if no other tasks/*.env names it and no process uses it, else extend 9974.
5. `tp-commit --check`; result.json (cells s42, s43, s44; no_push; message = the whole answer).

Plan:
1. `ttp note "RATE: stream 2+2 ..."`, then `stage1777.sh yyz2-d30u08 tree-3dba04a274bc` and a ledger entry for my files.
2. One device job: `ttp detach chain1777 --idle-ok "waits on the yyz2-d30u08 lock" -- tt-project/t1777/chain1777.sh
   yyz2-d30u08 em-b1777 <12 tokens: f4-eu, f3r2-2p, f2r2-2p, each s44-w,s44,s42,s43>`.
3. After CHAIN_END rc=0: same1777.py (hashes against task 1771's results.jsonl), secs1777.py > SECONDS.md, FIRST note.
4. fin1777.sh (reuse, pack, fetch, unpack, measure, score --device), eq1777.sh, POST_WAIT=1 post1777.sh, tail1777.sh.
5. Verdict by RULE-1777.txt, ROWS note, note to sulphur only if it holds, box cleanup, result.json.

Data: /home/smarton/fasth3/data/stream-2p2/. Task 1771's: /home/smarton/fasth3/data/stream-3p2/.

## State at 11:20 PST (run 7031, after the 6th compaction)
- calm1777 alive: fetch done 11:17:11 PST, box load1 3.63 and lane lock free at 11:17:14 PST, the timing job
  (label em-c1777) was sent then (log runs/7031/calm1777.log, calm/chain.log, calm/load-before-submit.txt).
- fin1777: measure done 11:18:14 PST, score (device backend) started 11:18:14 PST. eq1777, post1777, tail1777 wait on it.
- Next: when calm1777.rc and tail1777.rc exist: CALM_END rc=0, calm/SAME.txt (CALMSAME_END rc=0), SECONDS-calm.md;
  verdict1777.py > VERDICT.md; ROWS note (calm line of its own); sulphur note only if it holds; box cleanup
  (ledger 9979; tree 9974 only if no other tasks/*.env names it); obligation o831 receipt; result.json.

## State at 11:26 PST (after the calm-host job; verdict in)

- Verdict by RULE-1777.txt: **holds** (`/home/smarton/fasth3/data/stream-2p2/VERDICT.md`, `VERDICT_END holds`). Every rule figure
  of 2 + 2 on seeds 42, 43, 44 is better than as served, except background swim on seed 42, within the as-served spread
  (0.091 against 0.085, spread 0.024). Against 3 + 2: flicker and pulse level or better; 2 + 2 gives back a little luma
  (largest offset 0.12-0.35 grey levels more, last-frame offset 0.16-0.45 more), PSNR 0.0/-0.3/-0.2 dB, sharpness f24 0.01-0.05 lower.
- Calm-host timing job (coordinator's steer of 11:14 PST): t1777-em-c1777-1-191714, 11:17:18-11:20:18 PST, 183 s, rc 0, 9 latent
  hashes equal the first job's (`calm/SAME.txt`). `SECONDS-calm.md`: 2 + 2 7.77 / 7.77 / 7.79 s (seeds 42/43/44), mean 7.77 s,
  gap to 8.0 s -0.23 s; 3 + 2 mean 8.45 s; as served mean 9.25 s; load1 9.5-14.9 per row, 3.63 before the submit.
  Reconcile 2 + 2 seed 42: 2 x 0.656 + 2 x 1.891 + upscale 0.31 + between 0.27 + encodes 0.48 + decodes 1.56 + rest 0.06 = 7.77, residue 0.000.
- First job (host load 50-115): `SECONDS.md`: 2 + 2 8.07 / 7.73 / 8.38, mean 8.06 s; 3 + 2 mean 8.51 s; as served mean 9.26 s.
- Pairs and sheets exist under /home/smarton/fasth3/private/eros-mystic-levers/: pair-em-b1777-s42/43/44.mp4 (as served | 2 + 2),
  pair-32v22-1777-s42/43/44.mp4 (3 + 2 | 2 + 2), sheet-1777-s42/43/44.png.
- Box cleanup done (about 11:22 PST): in/t1777, t1777, both job folders, bin/job1777.sh, tasks/t1777.env removed; ledger 9979 closed.
  Tree `tree-3dba04a274bc` kept and ledger 9974 left open (ends 12-16 10:37 PST): task 1778's spec reads from it. Follow-up: remove
  the tree and close 9974 once task 1778 is finished.
- Box-hours: the calm job's row was added twice (chain's own and one by hand); corrected with a -183 row.
- Obligation o831: progress recorded once (11:19 PST); receipt still owed.
- Coordinator update 11:23 PST (message id 5401): head line 'luma lines are read on raw clips; the serving host corrects them for
  users (its host step lifts ErosMax turbo clips that start from a picture: the serving project's note ef44cc1f011300cf, data)'
  goes on the table and at the top of `ROWS stream 2+2:`; ack `ttp note "update: raw-clip head line added"`. Agent's word:
  '2 small + 2 full: taken, the calm-host timing and the 12:30 PST rows decide.'
- Still running at 11:25 PST: fin1777's score step (device VBench rows, started 11:18:14 PST; `fin/score.out` 0 bytes).
  rc file: tt-project/state/runs/7031/fin1777.rc; log /home/smarton/fasth3/data/stream-2p2/fin/fin.log (`FIN_END rc=<n>`).
- Next: head line into VERDICT.md and TABLE.md, ack; `ROWS stream 2+2: holds ...` note (text saved in the run dir as rows.txt);
  note to sulphur (at most 1000 characters) and `SENT stream 2+2: <id>`; o831 receipt; result.json (cells s42, s43, s44; no_push).
  If the score step is not in: hand off with VBench named as not yet read, or `waiting` on the rc file.

## State at 11:38 PST (waiting hand-off of run 7031: only the CPU VBench rows of the 2 + 2 clips are out)

Done since 11:26 PST:
- `ROWS stream 2+2: holds ...` sent 11:32 PST (raw-clip head line on top, per-seed figures, device VBench rows, look,
  calm-host line with reconcile, first-job seconds, open cuts, pair, sheet and table paths). Text as sent:
  tt-project/state/runs/7031/rows.txt.
- Keys to the serving project: note 341f48e3ad5c39ed (997 characters), then `SENT stream 2+2: 341f48e3ad5c39ed ...`.
- Device VBench first read, all 9 rows in (measures/em-b1777/fin/score.out; TABLE.md line D). 2 + 2 minus as served,
  seeds 44 / 42 / 43: subject -0.0001/-0.0006/-0.0002, background +0.0011/+0.0019/+0.0009, imaging +0.0005/+0.0019/+0.0030.
  The subject line is within 0.002 of its bar, so the spec's CPU scoring of the three 2 + 2 clips was started at
  11:26 PST: detached as `cpu1777` (run folder 7031: cpu1777.log, cpu1777.rc when it ends), list
  /home/smarton/fasth3/data/stream-2p2/measures/vbench.cpu-arm.list, logs measures/em-b1777/frames/vb/cpu-arm-s{44,42,43}.log,
  through fasth3-score on yyz2-c31u02. At 11:37 PST still running (logs empty).
- Receipt filed on obligation o831 at about 11:34 PST.
- `tt-project/t1777/final1777.py`: reads the CPU rows, writes /home/smarton/fasth3/data/stream-2p2/cpu/cpu-note.txt and
  result-final.json (the whole final hand-off with the CPU sentence in), and with `--send` sends the
  `ROWS stream 2+2 CPU:` note once (marker cpu-note.sent). Exit 1 while a CPU row is out.

Exact next step (a light wake):
1. `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7031/cpu1777.rc` is 0: the rows are in.
2. If /home/smarton/fasth3/data/stream-2p2/cpu/cpu-note.sent is missing: `python3 tt-project/t1777/final1777.py --send`.
   Never send the ROWS note of 11:32 PST again.
3. Copy /home/smarton/fasth3/data/stream-2p2/cpu/result-final.json to the new run's result.json (read its CPU sentence
   first: a first-pass miss it names stays in, reported and not dropped; the verdict word by the rule stays `holds`).
4. If the scoring failed (check exits 4): quote the last 20 lines of cpu1777.log and its first error line, start the
   list once more detached (`ttp detach cpu1777b --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list <the list>`),
   or hand off done with the CPU rows named as out: the verdict by the rule does not depend on them.
Nothing of this task runs on yyz2-d30u08; the staged tree there is kept for task 1778 (ledger entry 9974 open).

## State at 11:39 PST (run 7037: the waiting hand-off written again)

The hand-off of run 7031 was not taken: its on_pass_cmd wrote no hand-off to $TTP_RESULT. `final1777.py` now does:
with TTP_RESULT set (the daemon's wait step) it writes the done hand-off there and exits 0, with the CPU sentence in
when the three rows are in, or with the rows named as out and a `continue:` follow-up when the scoring ended without
them. By hand (no TTP_RESULT) it still exits 1 while a row is out. Dry test on a temp copy passed (both cases, no
note sent). The detached scoring `cpu1777` is the one of run 7031 (rc file tt-project/state/runs/7031/cpu1777.rc):
not started again. If a model run wakes after all: steps 1-4 of the section above, result.json to its own run folder.

## State at 11:48 PST (run 7039: woken by a task_update with no new text; the same wait written again)

No new order: both updates in the spec (calm-host timing job, raw-clip head line) were done and acked at 11:14 and
11:26 PST. The detached CPU scoring `cpu1777` (rc file tt-project/state/runs/7031/cpu1777.rc) still runs on
yyz2-c31u02 at 11:47 PST (started 11:26 PST; the three log files are empty until it ends). Not started again.
One line of `final1777.py` changed: the context gap now says the agent's '12:30 PST rows' are this task's rows
(the coordinator's chat reply named them); nothing else. Hand-off of run 7039: `waiting` on the same probe with the
same on_pass_cmd; steps 1-4 of 'State at 11:38 PST' still hold for a model run that wakes after all.
