# task #1117 notes (FastH3): the prompt clause test on ex4

Times are PST (America/Los_Angeles).

## What this task is now

The spec's cell list (Sol rows and other missing cells of task #1109) was replaced by the coordinator's update of
19:58 PST 12-01 (order o379). None of task #1109's nine missing cells is rendered. The work is the prompt clause
test: does the last sentence of the ex4 prompt cause the background repaint?

cells: clause-turbo-s51, clause-turbo-s53, clause-turbo-s54, clause-turbo-rest, clause-mystic-s42, clause-mystic-s44,
clause-mystic-s43, table

No push (a measure and a look; nothing lands, nothing changes in serving). No speed measurement, no VBench, no LTX.

## The two prompts (cases file /home/smarton/fasth3/data/t1117/cases.json)

- `ex4`: serving's text, 1215 characters, sha256 f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085.
- `ex4nc`: 1115 characters, sha256 9c05b2fabf1edc47cc799063a430afbe5514fb426caedb660917c32644005f67. The edit drops
  the words "that highlights the lush potted green plants on the metal shelving in the softly blurred background"
  (99 characters) and the one space before them, so the text reads "... cinematic Pixar-style lighting, while the
  characters ..." and not "lighting , while". Nothing else differs. Say this in the report.

## Jobs (blx04 broker, 600 s, preemptable, through chain1117.sh and blx04-submit.sh: device-lint, ttp lock)

- Job 058 (the Sol label s025sol, before the update): pulled at 20:02 PST before it started (`tt-device-mcp kill 058`,
  status killed). My driver sweep1117 was stopped by its pid. Leftovers: `dropped-sol/`.
- Job 059 = label `s025nc`: Mystic 0.25 file (v1tm025.safetensors), seeds 42, 44, 43. Submitted 20:06 PST.
- Job 060 = label `s000nc`: Turbo file (v1t.safetensors), seeds 51, 53, 54, then 45, 46, 47, 48 as far as the job
  reaches (optional plan). Seeds 49, 50 and 52 are not in the plan: seven clips' lossless frames (0.38 G each) beside
  the 6.9 G kernel cache are what the 10 G data cap holds. Report them as not run with that reason.
- Both: case ex4nc, start frame only, 10 s, 1344x768, 8 forwards Euler, all dense (H3_SOL_ATTN=0 at load and
  H3_SOL_DENSE_JOB=1 on each request; the driver asserts every step ran dense and records `pattern_ran`),
  ltx-rt 2c54fa19e0ee, build 637749d9365e, the same start noise per seed as task #1109's rows.
- Job cap: 2 jobs plus 1 retry over the task (`CAP=3` over `chain1117-*.ran`), 2 a label.
- The chains run detached in run 4077: `state/runs/4077/chain1117-s025nc.{log,rc}` and `chain1117-s000nc.{log,rc}`.
  After a job, the chain runs `post1117.py <label>` (crf 17 export to `clips/`, a strip to `strips/`, a row in
  `clips/index.jsonl`, frames deleted) and writes `chain1117-<label>.done` with its end code: 0 ok; 1 job failed;
  11 box held 8 h; 12 no job; 13 input check; 16 label cap; 17 task cap; 99 device fault.

## Scripts here (copies of task #1109's with these changes)

- `drive_t1117.py`: one line differs from `t1109/drive_t1109.py`: the case is read from `T1117_CASE` (default ex4).
- `run1117.sh`: labels `s000nc` and `s025nc` set `T1117_CASE=ex4nc` and their plans; data folder t1117.
- `chain1117.sh`, `post1117.py`, `prep1117.sh`, `blx04-submit.sh`: the t1117 folder and the caps above.
- `probe1117.sh`: the `retry_when`. Exit 0 when a label is over and not read, or its chain is gone, or both are read.
- `read1117.sh sheets|bgkept <label>`, `read1117.sh final`: the read steps below.
- `table1117.py`: task #1109's table with the no-clause rows and a "Prompt clause" block in CHECKS that pairs each
  with the full-prompt row of the same model and seed.
- `table-head.txt`: a copy of task #1109's head, NOT yet edited (see step 6).

## On wake: the steps, per label as it ends

1. `cat t1117/chain1117-<label>.done t1117/chain1117-<label>.results`; `tail t1117/chain1117-<label>.log`. A failed
   job: quote the last 20 lines of `/home/smarton/fasth3/data/t1117/out/<label>/run.log` and its first error line.
2. Check each clip's record `/home/smarton/fasth3/data/t1117/out/<label>/<name>.json`: `pattern_ran` dddddddd,
   `case` ex4nc, `prompt_chars` 1115, `prompt_sha256` 9c05b2fabf1e, and `noise_sha256` equal to the full-prompt row of
   the same seed in `clips/index.jsonl` (s000r-f8-d-s51 and so on; s025-f8-d-s42 and so on).
3. `bash t1117/read1117.sh sheets <label>`: sheets in `strips/sheets/<name>.jpg` (full prompt above, no clause below).
4. RULE.txt first: read `/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt/RULE.txt`, look at the stills of each
   clip (0 / 25 / 50 / 75 / 100%) and append a dated batch to `strips/READS.txt`, one line a clip:
   `<name>: KEPT|REPAINTED|PARTLY | <what the stills show> | <note>`. Only then:
5. `bash t1117/read1117.sh bgkept <label>` (bgkept.py with python -I from another folder; rows go to bgkept.jsonl).
   Then one `ttp notify` (normal) for that job: how many of N repaint with and without the clause, kept_50 / kept_100
   / kept_min per seed, strip paths, one line on whether the picture changed otherwise; every look is by an AI on
   stills.
6. When both are read: edit `table-head.txt` (title and STATE line for task #1117; ANSWER point 8 becomes the clause
   result, k of N on Turbo and on Mystic 0.25, a lead for the prompt writer and never a model change; both prompts'
   length and sha256 and the exact edit under HOW THE CLIPS WERE MADE, and the like-for-like line; NOT RUN: the nine
   cells of task #1109 with the update's reasons, Turbo seeds 49, 50, 52, and what a job did not reach), then
   `bash t1117/read1117.sh final` (keeps task #1109's table as TABLE-task1109-final.txt, writes TABLE.txt and the two
   clause sheets). Read TABLE.txt once.
7. `ttp obligation receipt o379 "<evidence>"`; remove `/home/smarton/fasth3/data/t1117/jit` and `tmp/*` (ledger entry
   #6906 covers the folder until 12-15); `tp-commit` the changed files; `tp-commit --check`; result.json with
   `message` (the chat answer) and `no_push`.

Full-prompt rows to compare with (task #1109's TABLE.txt): Turbo seeds 51, 53, 54 REPAINTED (kept_min 0.21 / 0.20 /
0.20); Turbo seeds 45-50 and 52 KEPT (0.50 to 0.84); Mystic 0.25 seeds 42 and 44 REPAINTED (0.39, 0.20); seed 43 KEPT
by stills (measure 0.26, a disputed row: the camera tilts).

## Not run (the nine missing cells of task #1109), with the update's reasons

- mystic8-dense and turbo8-dense: answered under other labels (same-box Mystic 0.25 job 035; plain Turbo jobs 042, 051).
- sweep-8fwd: is the 0.05 / 0.10 / 0.15 sweep (jobs 033, 016, 032).
- mystic8-sol, turbo8-sol, sol-at-chosen, sol-025-and-0: dropped by the chat's 15:26 PST message; no strength chosen.
- sweep-4fwd and sweep-rest: not rendered unless the chat asks (coordinator decision 17:55 PST).

## Run log

- Run 4077 (started 19:48 PST 12-01): first-line notify sent 19:56 PST; prep, the Sol label queued (job 058), then the
  20:01 PST update: job 058 pulled, the clause scripts written, jobs 059 and 060 queued 20:06-20:07 PST behind jobs
  055 (another project's, running), 056 and 057. Handed off waiting on the probe.
- Run 4084 (woke 20:36 PST 12-01 on the probe): FINISHED, nothing left to do. Job 059 (Mystic 0.25, seeds 42, 44, 43:
  3 clips kept 20:35 PST) and job 060 (Turbo, seeds 51, 53, 54, 45, 46, 47, 48: 7 clips kept 20:39 PST; seeds 49, 50,
  52 not rendered, the 10 G data cap held seven clips) both ended 0; no retry used, never 1200. All 10 records:
  pattern_ran dddddddd, case ex4nc, prompt 1115 characters sha256 9c05b2fabf1e, start noise equal to the full-prompt
  row of the seed. Stills read first (READS.txt batches of 20:37 PST and after), then bgkept: all 10 KEPT, stills and
  measure agree.
  Result: without the clause 0 of 7 Turbo clips and 0 of 3 Mystic 0.25 clips repaint (full prompt: 3 of 7 and 2 of
  3). The 5 repainted seeds (Turbo 51, 53, 54; Mystic 42, 44) all turn KEPT; the 5 kept seeds stay KEPT.
  Two normal notifies sent (one a job). table-head.txt edited, `read1117.sh final` run: TABLE.txt FINAL (63 rows,
  written 20:42 PST), TABLE-task1109-final.txt kept, sheet-clause-turbo.jpg and sheet-clause-mystic.jpg written.
  Receipt on o379 filed. `/home/smarton/fasth3/data/t1117/jit` and `tmp/*` removed (folder now 262 M; ledger entry
  #6906 stays open until 12-15 for the records in `out/`). Handed off done, no_push.
