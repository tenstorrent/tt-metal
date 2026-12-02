# Task #1112 notes (Mystic repaint: attention-only against MLP-only tensor pick)

Times are PST (America/Los_Angeles). Results folder: `/home/smarton/fasth3/private/fine-noise/repaint-layers/`
(RULE.txt written 16:13 PST 12-01 before any clip; never rewrite it, only dated lines at the end). Data folder:
`/home/smarton/fasth3/data/t1112/` (8 G at 16:47 PST 12-01; ledger #6886).

## State at the hand-off of run 4051 (17:50 PST 12-01)

- Arm A (attention-only) is blx04 job 029: submitted 17:33 PST 12-01 (30 refused tries since 16:49 PST: two FastH3
  jobs waited ahead until task #1109's job 016 started), place 3 then, started 17:42 PST.
- Arm B follows from the same chain when 029 ends: the chain retries at the gate once a minute by itself (the gate
  lets two FastH3 jobs wait; 031 of task #1110 and 032 of task #1109 waited at 17:44 PST). The 17:39 PST update asked
  for arm B's submit to follow arm A's submit; job 029 had started before that could be built, so no second submitter
  was added (it could only race the chain). If a later relaunch needs one: `chain_job` adopts a `mlp.N<TAB>job<TAB><id>`
  line in `chain1112.state`, and stops the chain (rc 14, no duplicate) on a `pending` line.
- The 17:10 PST update said the attention job was already queued at 16:55 PST; it was not (the 16:55 PST note said
  the chain was asking). Corrected in a note at 17:26 PST.
- The candidate's driver and its CPU proof are done (the section "The fix candidate" below); its job is not submitted
  (RULE 6: only if A repaints and B holds).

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

## Next steps, in order (a wake after `post-attn.done` exists)

1. Arm validity (RULE 4): `out/<label>/pick.json` `handed_picked` sha256 = keyset.json's Mystic value and differs from
   Turbo's; `handed_other_kind` = Turbo's; `renders.jsonl` `attention_log` dense on all 8 forwards; the frames' crc32
   differ between the arms and from the ends.
2. The ends on this box: task #1109's labels s025 (the served Mystic 0.25 file) and s000 (the served Turbo file),
   seeds 42 / 44, under `/home/smarton/fasth3/data/t1109/out/<label>/` and its results folder
   `/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt/`. Same export for sure: `post1112.sh --raw
   end-mystic025-ex4-i2v-10s-f8-dense-s42=<its .yuv> ...` exports its lossless frames with this task's recipe (check the
   yuv is 243 frames of 1344x768; compare its post script's ffmpeg options). If #1109 has not rendered them: the
   relayer's served-API clips `/home/smarton/chat-run/drift2/{mystic8d,turbo8}-ex4-i2v-10s_<seed>.mp4` (another box, the
   served export; name both in the table).
3. Per clip: read the strip by RULE 1 and write the read down (a dated line in `reads.txt` in the results folder) BEFORE
   `fasth3-cpu python -I tt-project/t1112/bgkept.py <clip>` (from another directory). Then the look line (RULE 3).
4. `ttp notify --severity normal` each arm's result the moment it exists (numbers, strip path, the ends beside).
5. Verdict by RULE 6. Only if A repaints and B holds: the candidate, fused in memory in its job (no 40 G file; see
   "The fix candidate" below): `bash tt-project/t1112/run1112.sh 2c54fa19e0ee180289df918657bcdc39161b0286 cand check`
   must print `T1112 check ok`, then `ttp detach chain1112c --idle-ok "waits on the blx04 broker" -- bash
   tt-project/t1112/chain1112.sh 2c54fa19e0ee180289df918657bcdc39161b0286 cand` (only after `chain1112.done` exists:
   the two chains share their state files) and start `beat1112.sh` again. After the job: `out/cand/pick.json`
   `proof_match` true (5 tensors against `cand/fuse-proof.json`), `renders.jsonl` dense on 8 forwards; then the pair
   under `pairs/` (the Mystic 0.25 end left, the candidate right, labelled, about 1280 px wide).
6. If task #1110's fp32 torch reference has an answer: say first what it means for this test.
7. TABLE.txt (the `export:` and `like-for-like:` lines, attention mode per row, ends labelled with source and box),
   README.txt (what was not done; the look is by an AI on stills), `ttp obligation receipt o379`, `tp-commit --check`. Scratch: a new
   `mktemp -d` per run, removed at its hand-off (run 4045 removed its own).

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
