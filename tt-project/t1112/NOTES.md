# Task #1112 notes (Mystic repaint: attention-only against MLP-only tensor pick)

Times are PST (America/Los_Angeles). Results folder: `/home/smarton/fasth3/private/fine-noise/repaint-layers/`
(RULE.txt written 16:13 PST 12-01 before any clip; never rewrite it, only dated lines at the end). Data folder:
`/home/smarton/fasth3/data/t1112/` (8 G at 16:47 PST 12-01; ledger #6886).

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
