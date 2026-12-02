# Task #1112 notes (Mystic repaint: attention-only against MLP-only tensor pick)

Times are PST (America/Los_Angeles). Results folder: `/home/smarton/fasth3/private/fine-noise/repaint-layers/`
(RULE.txt written 16:13 PST 12-01 before any clip; never rewrite it, only dated lines at the end). Data folder:
`/home/smarton/fasth3/data/t1112/` (REMOVED at 19:45 PST 12-01, ledger #6886 closed; the jobs' small records are under `jobs/` and `cand/` of the results folder).

## State at the hand-off of run 4075 (19:47 PST 12-01): FINAL, the task is done, no next step

- Ladder 1.0 (`c100`) = blx04 job 052: ended 19:39 PST, exit 0, export done (`post-c100.done` 0).
  `valid1112.py attn mlp cand c050 c100` exit 0 (fused 82, proof match, dense, 0 Sol lines; frames crc32 3b3549c2 /
  a5f1a713, all five labels differ on both seeds). Stills read first (reads.txt, 19:41 PST), measure after (19:42 PST).
  Seed 42: REPAINTED (the big sign gone by the 75% still, shelves of potted plants), 0.222 / 0.256 / 0.221; look
  'cannot tell', leaning Mystic-like. Seed 44: REPAINTED (sign gone from the 25% still on), 0.363 / 0.276 / 0.276;
  look Mystic-like (weak). **1.0 REPAINTS 2 of 2 seeds**, stills and measure agree.
- **Ladder answer: no strength (0.25, 0.5, 1.0) of the author's MLP-only file shows the Mystic look with the background
  kept on both seeds.** The repaint comes before the look. Not a fix candidate on this case; nothing proposed for serving.
- **Layer verdict (RULE point 6): the attention half of the served fuse repaints (arm A 2 of 2), the MLP half holds
  (arm B 2 of 2) but reads Turbo-like.**
- Pairs for 1.0 built for the user's own look, not as a proposal: `pairs/pair-mystic025-left-cand-mlpfile100-right-ex4-s42.mp4`,
  `-s44.mp4` (beside the 0.25 pairs). `ttp notify` (normal) for 1.0 queued 19:43 PST (sent when the run ends).
- Task #1110 (fp32 torch reference): no answer at 19:42 PST (queued, asleep; no TABLE.txt in `repaint-reference/`).
- TABLE.txt, README.txt final (19:45 PST). `ttp obligation receipt o379` recorded.
- Clean-up: the data folder removed (11 G; lossless frames, tree copy, kernel cache copy), ledger #6886 closed. Kept in
  the results folder: `jobs/out/<label>/` (pick.json, renders.jsonl, setup.jsonl, run.log, the .ok marks), `jobs/in/`,
  `cand/fuse-proof-025|050|100.json`, `cand/dryload-025.json`. `valid1112.py` falls back to `jobs/` when the data folder
  is gone (checked: the same output, exit 0). `post1112.py`, `run1112.sh` and the chain need the data folder again
  (`prep1112.sh`) for any new render. All detached jobs of run 4065 ended (chain rc 0, heartbeat rc 0).
- Not done: see README.txt 'What was not done' (no clip in motion, no VBench/PSNR/audio, one case and two seeds, the
  optional double-strength clip of arm B's pick, no split of the attention half, no 0.75 or under 0.25).

## State at the hand-off of run 4072 (19:30 PST 12-01)

- Ladder 0.5 (`c050`) = blx04 job 046: ended 19:24 PST, exit 0, export done (`post-c050.done` 0).
  `valid1112.py attn mlp cand c050` exit 0 (fused 82, proof match, dense, 0 Sol lines; frames crc32 df3ec2c1 / 7c713bdc).
  Stills read first (reads.txt, 19:26 PST), measure after. Seed 42: stills REPAINTED (a shelf with a row of potted
  plants over the sign's lower line from the 25% still on), measure 0.578 / 0.611 / 0.546 'kept' -> disputed, the
  stills read is the verdict; look 'cannot tell', leaning Turbo-like. Seed 44: REPAINTED (sign gone from the 25% still
  on), measure 0.413 / 0.395 / 0.395; look Turbo-like characters on a Mystic-kind background.
  **0.5 REPAINTS 2 of 2 seeds and is not Mystic-like.** No pair for 0.5 (a pair is for a passing strength).
  `ttp notify` (normal) for 0.5 queued at 19:27 PST (sent when the run ends); `ttp obligation progress o379` recorded.
- Ladder 1.0 (`c100`) = **blx04 job 052**, submitted 19:24 PST by the same chain (`chain1112l`, still running, detached
  from run 4065); at 19:29 PST third in line behind task #1109's jobs 050 and 051.
- Task #1110 (fp32 torch reference): no answer at 19:29 PST; asleep until about 04:15 PST 12-02.
- TABLE.txt (0.5 rows, 1.0 rows empty) and README.txt rewritten 19:27-19:30 PST.

### Next steps (a wake after `post-c100.done` exists; `retry_when` is `probe1112.sh c100 <run 4065's chain rc>`)

1. `cat tt-project/t1112/post-c100.done` and `python_env/bin/python -I tt-project/t1112/valid1112.py attn mlp cand c050 c100`.
   A failed job: its last 20 log lines and first error line before any cause.
2. Read `strips/cand-mlpfile100-ex4-i2v-10s-f8-dense-s42.jpg` and `-s44.jpg` beside the ends' strips
   (`repaint-ltx-rt/strips/s025-f8-d-s4N.jpg`, `s000-f8-d-s4N.jpg`); for the look, 3-way crops of frames 121 and 242
   (Mystic 0.25 | candidate | Turbo, `crop=1000:640:172:128`, hstack, through fasth3-cpu into a `mktemp -d` folder,
   removed after). Write the read and the look to reads.txt BEFORE `bash tt-project/t1112/measure1112.sh <the two clips>`;
   then the rows to bgkept.jsonl with `source` and `measured`.
3. `ttp notify --severity normal` for 1.0; fill the 1.0 rows of TABLE.txt.
4. Name the lowest strength with the Mystic look and the background kept on both seeds (0.25 and 0.5 fail), or say
   none does. A pair only for a passing strength: `PAIR_STRENGTH=100 bash tt-project/t1112/pair1112.sh 42 44`.
5. `ttp task FastH3 show 1110` once more; final TABLE.txt, README.txt, this file; `ttp obligation receipt o379`;
   tp-commit; hand off `done` (`no_push`) with the chat `message`.

## State at the hand-off of run 4065 (19:05 PST 12-01)

- Candidate at 0.25 (the author's MLP-only file fused in memory) = blx04 job 043: ended 18:45 PST, exit 0.
  Stills read first, measure after. Seed 42: KEPT, kept_50 0.669 / kept_100 0.682 / kept_min 0.547, Turbo-like.
  Seed 44: stills REPAINTED (sign gone from the 50% still on, a rack of potted plants on the wall), measure 0.425 /
  0.411 / 0.407 'kept, near the line' -> disputed, the stills read is the verdict; look 'cannot tell'.
  **The candidate at 0.25 FAILS RULE 6's first look** (repaints 1 of 2, not Mystic-like). `valid1112.py attn mlp cand`
  exit 0. Pairs built: `pairs/pair-mystic025-left-cand-mlpfile025-right-ex4-s42.mp4`, `-s44.mp4`.
  `ttp notify` (normal) for the candidate sent at 18:59 PST.
- The Turbo end of this box exists: task #1109's `repaint-ltx-rt/clips/s000-f8-d-s42.mp4`, `-s44.mp4` (blx04 job 042,
  the same commit, start-noise hashes, 243 frames, 8 forwards, dense). Read first, then measured here: seed 42 0.636 /
  0.613 / 0.591 KEPT, seed 44 0.868 / 0.860 / 0.854 KEPT. Rows in bgkept.jsonl and TABLE.txt.
- Coordinator update of 18:47 PST (wins over the spec): the same file at 0.5 and at 1.0, seeds 42 and 44, same cell
  and driver; report each strength as it ends (`ttp notify`, normal); then name the lowest strength with the Mystic
  look and the background kept on both seeds, or say none does; a pair for that strength; budget $80.
  Optional (arm B's pick at double strength): not run, no room in a 600 s job.
- Ladder labels: `c050` (0.5), `c100` (1.0). One job a strength (one weight build + 2 seeds is about 233 s; two
  builds do not fit 600 s). New in this run: the `c050`/`c100` cases in run1112.sh, the labels in
  drive_t1112_cand.py, post1112.py (clips `cand-mlpfile050-...`, `cand-mlpfile100-...`), valid1112.py, pair1112.sh
  (`PAIR_STRENGTH=050|100`); `fuseproof1112_ladder.sh` (CPU proofs, both 'DRY1112 match true', done 19:00 PST:
  `/home/smarton/fasth3/data/t1112/c050/fuse-proof.json`, `c100/fuse-proof.json`); `measure1112.sh <clip.mp4>...`
  (bgkept through fasth3-cpu from a scratch folder it removes).
- Chain: `chain1112l` = `env T1112_MAXJOBS=6 bash tt-project/t1112/chain1112.sh 2c54fa19e0ee... c050 c100`, detached
  from run 4065 (`tt-project/state/runs/4065/chain1112l.log`, `.rc`), heartbeat `beat1112l`. It submitted
  **blx04 job 046 (c050)** at 18:57 PST; c100 follows after c050's export in the same chain.
- TABLE.txt and README.txt rewritten at 19:00-19:03 PST (candidate rows, this box's Turbo rows, ladder rows empty).

### Next steps (a wake after `post-c050.done` exists; `retry_when` is `probe1112.sh c050 <chain rc>`)

1. `cat tt-project/t1112/post-c050.done` (0 = exported) and `python_env/bin/python -I tt-project/t1112/valid1112.py attn mlp cand c050`.
   A failed job: quote its last 20 log lines and first error line (`tt-device-mcp logs -j <id>`), fix, relaunch the
   chain for the missing label only after `chain1112.done` exists (never edit in place a script the chain reads).
2. Read `strips/cand-mlpfile050-ex4-i2v-10s-f8-dense-s42.jpg` and `-s44.jpg` and write the read (RULE point 1) and the
   look line (beside the Mystic 0.25 end's strip of that seed, `repaint-ltx-rt/strips/s025-f8-d-s4N.jpg`, and the
   Turbo end's) to reads.txt BEFORE `bash tt-project/t1112/measure1112.sh <the two clips>`; then the rows to
   bgkept.jsonl with `source` and `measured`.
3. `ttp notify --severity normal` for that strength: kept_50 / kept_100 / kept_min for both seeds, the stills read,
   strip paths, Mystic-like or Turbo-like.
4. The same for c100 once `post-c100.done` exists (if not yet: hand off `waiting` on `probe1112.sh c100 <chain rc>`).
5. Name the lowest strength (0.25 fails; 0.5; 1.0) with the Mystic look and the background kept on both seeds, or say
   none does. For it: `PAIR_STRENGTH=050|100 bash tt-project/t1112/pair1112.sh 42 44` (through fasth3-cpu inside).
6. `ttp task FastH3 show 1110`: if the fp32 reference has an answer, say first what it means for this test.
7. Final TABLE.txt, README.txt, this file; `ttp obligation receipt o379 "<evidence>"`; tp-commit; hand off `done`
   (`no_push`), the chat `message` with the verdict, the paths and what was not done.

## State at the hand-off of run 4061 (18:40 PST 12-01)

- Arm B (MLP-only) = blx04 job 034: ended 18:30 PST, exit 0, both seeds kept. `valid1112.py attn mlp` exit 0.
  **Arm B HOLDS, 2 of 2 seeds** (stills read first, measure after; they agree): seed 42 kept_50 0.691 / kept_100
  0.608 / kept_min 0.608, seed 44 0.856 / 0.830 / 0.819; both read Turbo-like (the MLP half alone carries little of
  the Mystic look on this case). `ttp notify` (normal) for arm B sent at 18:34 PST.
- **Verdict by RULE 6: A REPAINTS and B HOLDS: the attention half does it.** So the candidate was ordered.
- The Mystic 0.25 end now exists on this box: task #1109's `s025-f8-d-s42/-s44.mp4` (blx04 job 035, the same commit,
  start-noise hashes, 243 frames, dense, export; `/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt/clips/`).
  Read REPAINTED on both seeds, then measured: kept_min 0.394 (near the line) and 0.200. Their crc32 (32f58b10,
  954bd116) differ from both arms': RULE 4's same-box comparison is closed for 0.25. No Turbo (s000) clip on blx04.
  They are rows of TABLE.txt ('end: Mystic 0.25, this box') and the left side of the pair.
- The candidate = blx04 job 043: `run1112.sh ... cand check` ok, chain `chain1112c` (pid 114656, rc file
  `tt-project/state/runs/4061/chain1112c.rc`) submitted it at 18:33 PST, place 3 (behind 036 of task #1108, 042 of
  task #1109). It is the task's 3rd started job (`chain1112.ran`; cap 4 = 3 plus one retry).
- `pair1112.sh <seed>...` builds the pair (this box's Mystic 0.25 end left, the candidate right, labelled, 1280x394,
  crf 17, no sound) into `pairs/`; dry-run on 1 s with arm B's clip as the right side: ok.
- `beat1112c` (pid 161468) notes progress every 100 minutes while the chain waits.
- TABLE.txt is rewritten (arm B's rows, this box's ends, the verdict; the candidate's rows empty). README.txt is not
  written yet.

### Next steps (a wake after `post-cand.done` exists)

1. `python3 tt-project/t1112/valid1112.py attn mlp cand` (`proof_match` true, 82 fused, dense, crc32 differ).
2. Read `strips/cand-mlpfile025-ex4-i2v-10s-f8-dense-s4{2,4}.jpg` by RULE 1 into `reads.txt` BEFORE the measure
   (`fasth3-cpu python_env/bin/python -I tt-project/t1112/bgkept.py <clips>` from a `mktemp -d`); rows to
   `bgkept.jsonl`; the look line against the Mystic 0.25 end of this box and arm B.
3. `bash tt-project/t1112/pair1112.sh 42 44`; `ttp notify --severity normal` the candidate's result with the pair's path.
4. The candidate passes only if KEPT on every seed AND Mystic-like (RULE 6); else report what failed. Say it is not
   arm B (other MLP deltas, blocks 10-49, Mystic's audio layers).
5. Task #1110's reference: say first what it means if it has an answer. Final TABLE.txt, README.txt,
   `ttp obligation receipt o379`, `tp-commit`, scratch removed, hand off `done` (a proposal; nothing changes in serving).
   No clip for the candidate and a preempt or kill: the one retry (4th job) is left; else stop and report the log.

## State at the hand-off of run 4051 (17:55 PST 12-01)

- Arm A (attention-only) = blx04 job 029: submitted 17:33 PST 12-01 (30 refused tries since 16:49 PST: two FastH3
  jobs waited ahead), place 3 then, ended 17:46 PST, exit 0, both seeds kept; export and strips at 17:46 PST.
  **Arm A REPAINTS, 2 of 2 seeds** (stills and measure agree): seed 42 kept_50 0.586 / kept_100 0.369 / kept_min 0.369
  (near the line), seed 44 0.216 / 0.231 / 0.216; both read Mystic-like. Valid by RULE 4 as far as it can be checked
  yet (`python3 tt-project/t1112/valid1112.py attn`: picks are Mystic's, the other kind Turbo's, 100 of 100 differ, no
  Sol line; the driver's `attention_log` is empty in dense mode because the pipeline logs no attention line when no
  schedule is asked for: the proof of dense is the driver's assert and the log holding no 'attention: Sol-Attn').
  Written: `reads.txt` (the reads, before the measure), `bgkept.jsonl`, `TABLE.txt` (arm B's rows empty) in the
  results folder. `ttp notify` (normal) for arm A sent at 17:50 PST (it reaches the user when the run ends; it says
  arm B waits at the gate, which was true then).
- Arm B (MLP-only) = blx04 job 034: 2 refused tries at the gate (17:47 and 17:48 PST: "two FastH3 jobs already wait
  on blx04"), submitted 17:50 PST by the same chain once the wider gate was live, place 4 (behind 031 of task #1110,
  032 and 033 of task #1109; quad's job 030 running). The 17:39 PST update asked for arm B's submit to follow arm A's
  submit; job 029 had started before that could be built, so no second submitter was added (it could only race the
  chain). Arm B was submitted once.
- The ends: no Mystic 0.25 or Turbo clip of this case exists on blx04 at this export yet (task #1109 has only 0.10).
  The ends used are the relayer's served-API clips from box f302 (`/home/smarton/chat-run/drift2/{mystic8d,turbo8}-
  ex4-i2v-10s_<seed>.mp4`, 245 frames, 'sol off' in its rows.jsonl / rows-t.jsonl); strips of them were cut by task
  #1109 (`/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt/strips/relayer/`). My reads: Turbo KEPT on both
  seeds, Mystic REPAINTED on both, so both seeds count. If task #1109 renders s025 / s000 on blx04 before the final
  table, add them as rows (step 2 below) and compare crc32.
- Task #1110's fp32 torch reference: no answer at 17:50 PST (its ROWS.tsv holds device rows only).
- The 17:10 PST update said the attention job was already queued at 16:55 PST; it was not. Corrected in a note at 17:26 PST.
- The candidate's driver and its CPU proof are done (the section "The fix candidate" below); its job is not submitted
  (RULE 6: only if A repaints and B holds). A repaints, so it now hangs on arm B alone.

## State at the hand-off of run 4045 (16:50 PST 12-01)

- key-set-check: done by run 4043, exact (`keyset.json` in the results folder: 534 keys in both files, 202 differ =
  100 attention + 100 MLP + 2 audio; it holds the sha256 of each differing tensor in both files).
- Weights: whole-tensor pick in memory at load (`drive_t1112.py`), no file written, the converted weights never cached
  (`create_cache` off for the transformer; `cache-attn` / `cache-mlp` hold only links to the other components).
- Chain launched 16:48 PST 12-01: `ttp detach chain1112 --idle-ok "waits on the blx04 broker" -- bash
  tt-project/t1112/chain1112.sh 2c54fa19e0ee180289df918657bcdc39161b0286 attn mlp` (run 4045; pid 2868373).
  Files: `chain1112.state` (chainlib), `chain1112.log`, `chain1112.results` (one line per event), `chain1112.jobs`
  (`<label> <job id>`), `chain1112.ran`, `chain1112.done` (the chain's exit code once it ended), `post-<label>.done`
  (the export's exit code), `post-<label>.log`, `gate.passed`.
- The sweep-first gate: passed 16:47 PST, task #1109's job 016 (label s010) was in the blx04 queue since 16:39 PST.
  `fasth3-blx04-locked-run` refuses our submit while two FastH3 jobs wait; the chain retries every 60 s.
- (Changed 17:22 PST 12-01, run 4051, on the 17:10 PST update.) No sweep gate between our own jobs any more:
  `run1112.sh ... check` passes at once after the first job, so the chain submits arm B the moment arm A's job ended.
  Arm B cannot wait in the queue behind arm A: the shared check `fasth3-blx04-locked-run` refuses a second job of one
  task ("a t1112 job is already running or queued on blx04"), and it is not ours to edit or bypass. No second chain.
- `beat1112.sh` (detached in run 4045, `beat1112.rc` there) posts a progress note and `ttp obligation progress o379`
  every 100 minutes while the chain waits; it ends with the chain. After a relaunch of the chain (the label `cand`)
  start it again. `probe1112.sh <label> <chain's .rc file>` is the wait's `retry_when`.
- 16:52 PST 12-01: the blx04 broker held the device after quad's job 010 ended preempted (hold 018: 'device
  unverified: gate/post-job', chip 31 heartbeat). The broker's own check clears it; the chain keeps asking.
- Job cap: 4 started jobs over the whole task (3 + one retry), counted in `chain1112.ran`. 600 s each, preemptable.

## What the chain does

One job a label (`run1112.sh <commit> <label>`, both seeds in it). Exit 0: next label. Seed 42 kept only: that is the
label's result (no job for seed 44 alone; say so in the table). No clip and a preempt or kill: the task's one retry.
No clip otherwise: the chain stops (`chain1112.done` = 1): read `data/t1112/out/<label>/run.last.log` and the broker log
(`/var/log/tt-device-broker/*_<id>.log`), quote the last 20 lines and the first error line before naming a cause.
After each label's job `post1112.sh <label>` writes the crf 17 export to `clips/` and the strip to `strips/` in the
results folder. It runs no measure.

## Like-for-like, checked in run 4045

Loading the arms through the Turbo file path sets no per-file default apart from Mystic 0.25's for this request:
step cache off for start-frame jobs on both digests (`MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS` lists only the non-Turbo
file), sampler Euler (`SAMPLER_LCM_DEFAULT` empty), attention dense by `H3_SOL_ATTN=0`, the low-res first pass off by
`MINIMAX_H3_LOWRES_STEPS=0` (as `t1109/run1109.sh`). The driver asserts 8 forwards, no two-pass branch, and logs the
attention mode of every forward (`renders.jsonl`: `attention_log`).

## Next steps, in order (a wake after `post-mlp.done` exists)

1. Arm B's validity (RULE 4): `python3 tt-project/t1112/valid1112.py attn mlp` (exit 0: picks, other kind, dense, and
   the frames' crc32 differ between the arms seed by seed).
2. If task #1109 has rendered s025 (the served Mystic 0.25 file) or s000 (Turbo) on blx04 by then
   (`/home/smarton/fasth3/data/t1109/out/<label>/`, its results folder `.../fine-noise/repaint-ltx-rt/`): add them to
   the table as ends of this box and compare their crc32 with the arms' (they must differ).
3. Read arm B's two strips (`strips/mlp-only-ex4-i2v-10s-f8-dense-s4{2,4}.jpg`) by RULE 1 and add the dated lines to
   `reads.txt` BEFORE the measure: from a `mktemp -d`, `tt-project/harness/bin/fasth3-cpu
   /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1112/bgkept.py <clip>...`; add the rows to
   `bgkept.jsonl` and a dated line to `reads.txt`. Then the look line (RULE 3).
4. `ttp notify --severity normal` arm B's result at once (numbers, strip path, the ends beside).
5. Verdict by RULE 6 (arm A REPAINTS 2 of 2). Only if B HOLDS: the candidate, fused in memory in its job (no 40 G
   file; see "The fix candidate" below): `bash tt-project/t1112/run1112.sh 2c54fa19e0ee180289df918657bcdc39161b0286
   cand check` must print `T1112 check ok`, then `ttp detach chain1112c --idle-ok "waits on the blx04 broker" -- bash
   tt-project/t1112/chain1112.sh 2c54fa19e0ee180289df918657bcdc39161b0286 cand` (only after `chain1112.done` exists:
   the two chains share their state files) and start `beat1112.sh` again. After the job: `valid1112.py attn mlp cand`
   (`proof_match` true); read, measure, notify as above; then the pair under `pairs/` (the Mystic 0.25 end left, the
   candidate right, labelled, about 1280 px wide). Say that the candidate is not arm B: other MLP deltas, blocks
   10-49 only, Mystic's audio layers. If B also REPAINTS: the layer kind is not the lever; say so and stop.
6. If task #1110's fp32 torch reference has an answer: say first what it means for this test.
7. TABLE.txt (fill arm B's rows; keep the `export:` and `like-for-like:` lines), README.txt (what was not done; the
   look is by an AI on stills), `ttp obligation receipt o379`, `tp-commit --check`. Scratch: a new `mktemp -d` per
   run, removed at its hand-off.

## The fix candidate (run 4051, 17:20-17:45 PST 12-01)

The 16:55 PST update: build it in memory at load, no fused file. `drive_t1112_cand.py` (label `cand` in `run1112.sh`)
is `drive_t1112.py` with one change: when the pipeline reads the Turbo file, every target of the author's MLP-only file
`/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5-ref2va.safetensors` gets `W = bf16(W.float() + 0.25 * (B @ A))`,
`t1049/fuse_det.py`'s key rule and arithmetic (B @ A on one torch thread; the per-element steps on the job's threads).
- What the file holds (`cand/fuse-proof.json`, `fuseproof1112.py`, 270 s on one thread): 82 targets, rank 16, fp32:
  80 MLP tensors on blocks 10-49 only, and the two audio layers. It is not the MLP half of the served Mystic file:
  none of its 80 fused MLP tensors equals the served file's (keyset.json), blocks 0-9 are untouched, and its two fused
  audio tensors equal the served file's bit for bit (so this arithmetic is the served fuse's). So the candidate differs
  from arm B in three ways: other MLP deltas, 40 blocks instead of 50, Mystic's audio layers instead of Turbo's.
- Proof on the CPU: `fuseproof1112.sh` writes the record (sha256 of all 82 fused tensors, picks = first, middle, last
  MLP target and the 2 audio ones); `fuseproof1112.sh dry` runs the driver's own `fuse_state` on those 5 and matched
  all 5 (17:36 PST); `dryload1112_cand.sh` runs the driver's whole `_load_picked` on the CPU (17:38 PST,
  `cand/dryload.json`: 82 fused, 82 differ from Turbo, the 5 picks match the proof, 3 attention tensors and the picks
  before the fuse are Turbo's bytes; read and fuse 67 s at 4 threads). The device job compares the same 5 as handed to the loader and stops before the build on a
  miss that is more than rounding.
- Time: task #1109's job 016 (same in-memory fuse of 202 tensors, uncached build, 2 clips) took about 4.5 minutes in
  all (weights build 141.5 s, a clip 16.7 s), so a candidate job fits 600 s with room.

## Run 4043 (attempt 1, died on an API connection loss) and the served files

Run 4043's flagged "probable writes" on `/home/sulphur/models/v1/v1t.safetensors` and `v1tm025.safetensors` were reads:
both files are unchanged (stat 16:40 PST 12-01: 40,222,982,712 bytes, mtime 11-26 00:33 PST; 40,222,982,784 bytes,
mtime 11-29 00:26 PST). Its real writes were RULE.txt and keyset.json in the results folder and the prep output in
the data folder.
