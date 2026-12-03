# Task 1188 notes: Sulphur 3 at 50 steps, ComfyUI CPU reference and one device twin

All times PST (logs print UTC; PST = UTC - 8 h). Run 4370 (`tt-project/state/runs/4370`).

## State at 20:50 PST 2026-12-02

- Rule: `/home/smarton/fasth3/private/sulphur3/cpu-full/RULE.txt`, sha256
  `c53690256893392a88456bc520b4dd5ed3ef900f07fad19b957861ad0cedf2aa` (`RULE.sha256` beside it), read-only.
  Its header says "Written 2026-12-02 20:30 PST"; the file's true write time is 20:26:10 PST, before the reference
  started (20:27:02 PST) and before any frame existed. The file is not edited.
- Sizing check (step 0): 483 GB MemAvailable at the start (240 needed), no other fp32 CPU reference of ours then.
  After two forwards: 242.3 s and 246.4 s, projected 3.54 h for the run (limit 6 h): it goes on.
  `/home/smarton/fasth3/data/t1188/ref/ex4-s44-f22/sizing.json`. Paper sizing (task 1177's SIZING.md): about 4 h,
  about 136 GB, 273-299 s a forward.
- CPU reference: detached job `ref1188` (python pid 2672088), `ref1188.sh` -> `ref1188.py` through `fasth3-cpu`.
  Log `tt-project/state/runs/4370/ref1188.log`, rc file `tt-project/state/runs/4370/ref1188.rc`, outputs
  `/home/smarton/fasth3/data/t1188/ref/ex4-s44-f22/` (run.log, noise, sigmas, fwd-N.npy, later latent-video.npy,
  latent-audio.npy, frames/, audio.wav, done.json). End marker in the log: `REF1188 ok`.
  A rerun of `ref1188.sh` replays every kept forward (`fwd-N.npy`) and the kept conditioning: resumable.
- Memory floor (coordinator update of 20:40 PST): detached job `floor1188` (`floor1188.sh 2672088 <run dir>`) reads
  MemAvailable every 20 s; under 60 GB it ends the reference with SIGTERM, writes `tt-project/t1188/floor.stopped`
  and a task note. If that file exists: rerun `ref1188.sh` (under `ttp detach ref1188b`) once MemAvailable is back
  over 240 GB, and say so in the hand-off.
- Device twin: chain `chain1188-twin` (`chain1188.sh twin`, spec `spec-twin.txt`), blx04 broker job 345 submitted
  20:48:31 PST (job 1 of at most 2; 600 s, preemptable). Chain log `tt-project/t1188/twin.log`, state `twin.state`,
  exit code in `twin.done` when it ends. Job output `/home/smarton/fasth3/data/t1188/out/s3.d/` (setup.jsonl,
  renders.jsonl, `s3.d-ex4r-r-f49-t-s44.{json,lat.npy,kf.npy,yuv,aud.npy}`, run.log). Broker log
  `/var/log/tt-device-broker/*_345.log`.
  Tree: ltx-rt b6a77fd244e6 (`COMMIT.run`), build e73131f2687c (`COMMIT.build`, worktree t1140-land).
  Every change of ours off = variant d: the seven load switches in `run1188.sh` (label s3.d); the driver sets
  `H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0` at the request only (their off values) and nothing else.
- Watcher `watch1188` reports the wait's progress model-free (o426), ends when `ref1188.rc` and `twin.done` exist.
- Ledger: entry 7098 on blx04 (the data folder), until the task ends.

## State at 21:09 PST 2026-12-02 (hand-off of run 4370: waiting)

- Reference: forward 10 of 49 at 21:08 PST (2473 s in; 220-257 s a forward), MemAvailable 282 GB (another task's
  base-H3 CPU pair has started; the floor guard has not fired, no `floor.stopped`). Expected end between 23:45 PST
  and 00:15 PST.
- The wait's probe is `wake1188.sh` (exit 0 once `after1188` ended, the twin chain failed or the floor stopped the
  reference). `result.json` of run 4370 is written: waiting.
- Twin: blx04 job 345 still queued at 21:04 PST, third in the box's line (behind jobs 343 and 344 of tasks 1186 and
  1191, job 340 of another project running). 0 box-minutes used so far. `twin.done` not there yet.
- `post1188.py` (from task 1166's post script, set to this task's rule) is written and passes its own check:
  `python -I post1188.py --test /home/smarton/fasth3/data/t1188/tmp/posttest` (a made-up R and T; the job-log lines
  fail there by design). It writes TABLE.txt, numbers.json, clips/, diff/, crops/, sheet/ in the output folder and
  prints the rule's number lines. It reads `vbench.txt` in the output folder when that exists.
- `after1188.sh`, detached as `after1188` (log and rc in `tt-project/state/runs/4370/`): waits model-free for
  `ref1188.rc` and `twin.done`, then runs `post1188.py` through `fasth3-cpu` (log
  `/home/smarton/fasth3/data/t1188/tmp/post/post1188.log`) and scores both exports with VBench's three fast
  dimensions (`fasth3-score --local --list /home/smarton/fasth3/data/t1188/vb/list.txt`, logs `vb/R.log`, `vb/T.log`,
  `vb/list.log`). Exit 0: post ran. 3: the reference did not end clean. 4: 8 h ran out. 5: post1188.py failed.
- The twin's driver keeps no final audio latent (video rows only): the rule's audio-latent PCC cannot be taken; the
  waveform cosine is. Audio is reported, never deciding. Say so in TABLE.txt (the script does) and the conclusion.
- `fasth3-cpu` lets one process a task run at a time: anything started through it waits until the reference ends.

## Next steps (the wake after `after1188` ends)

1. `cat tt-project/state/runs/4370/after1188.log`. Exit 3: read `ref1188.log` and `tt-project/t1188/floor.stopped`;
   a floor stop is rerun with `ref1188.sh` under `ttp detach ref1188b` once MemAvailable is over 240 GB (kept
   forwards are replayed), then `after1188.sh` again with the new rc. Twin chain exit not 0: quote the job's last 20
   log lines and its first error line before any cause; at most 2 jobs and 15 box-minutes in all.
2. Read TABLE.txt: the twin's validity list must be all `ok` (else no comparison by the rule; fix and rerun only if
   a job is left). Record the jobs' box time from `tt-device-mcp status`.
3. Open the stills and crops (`crops/frame-f0.png`, `frame-f8.png`, `frame-f21.png`, `W1..W3-f*.png`) myself; write
   one line on what I see (rule lines d and i). Stills first, number second.
4. VBench: read the `VB` lines of `vb/R.log` and `vb/T.log` (or the reason the wrapper refused 22 frames), write one
   line into `/home/smarton/fasth3/private/sulphur3/cpu-full/vbench.txt`, rerun `post1188.py` (about 20 s).
5. Write CONCLUSION.txt (one of the rule's four words; an AI read stills and crops, nobody watched motion, nobody
   listened; what was not checked: one picture, one seed, 22 frames at 448x256, MiniMax H3's own sources not
   re-read, the audio latent; RULE.txt's header time against its true write time; the CPU run's forward time and peak
   memory beside the paper sizing). Rerun `post1188.py` once more so the sheet carries the conclusion.
6. `ttp notify --severity low` once with the pair's paths; `ttp obligation receipt o426`.
7. Hand-off hygiene: remove my copy of the Sulphur 3 leaf
   (`/home/smarton/fasth3/data/t1188/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln`), the tree
   copy, `jit-tip` and `tmp` contents by literal paths (LEAVES.txt); `tp-commit --check`; result.json with
   `no_push`.

## State at 22:25 PST 2026-12-02 (hand-off of run 4394: waiting)

- The memory floor stopped the reference at 22:15:42 PST (`floor.stopped`): MemAvailable 57 GB. 23 of 49 forwards
  are kept (`fwd-0..22.npy`); forward 24 was about 4 min in and is lost. First run: 6257 s to forward 23,
  220-351 s a forward (slower once two other CPU runs shared cores 16-23), 115.5 GB peak, 78 GB steady.
- Cause, from the logs: task 1196's CPU read (`tt-project/t1196/fwd1196.py`, pid 3941512) started at 22:13:29 PST
  with 277 GB available and took about 220 GB while loading (130 GB after), beside the base-H3 pair of t1194
  (pid 466815, 135 GB) and this reference. Its start check is 220 GB and does not count its own load peak. Told to
  the coordinator by `ttp note` at 22:22 PST (ask: a further 1196 CPU read waits for this reference or for 300 GB).
- Resume, model-free: `resume1188.sh`, detached in run 4394 under the job name `ref1188` (log
  `tt-project/state/runs/4394/ref1188.log`, rc `.../4394/ref1188.rc`). It waits for 240 GB on three reads 20 s
  apart, starts `ref1188.sh` (replays the kept forwards), keeps the 60 GB floor itself, starts again after a floor
  stop (at most 6 starts, 10 h), reports the forward count every 60 min (ttp progress, o426). At 22:21 PST it was
  waiting: MemAvailable 233-246 GB with both other runs loaded, so it most likely starts when 1196's read ends.
- `after1188.sh` runs again, detached in run 4394 (`.../4394/after1188.log`, `.rc`), on that job's rc and log.
- The wait's probe is now `wake1188b.sh` (exit 0 once after1188 of run 4394 ended, or after 5 h without a start, at 03:20 PST 12-03: task #1196's CPU read, which holds the memory, has its likely end at 02:13 PST).
  `wake1188.sh` is the old one (it wakes on `floor.stopped`, which stays as the record): do not use it.
- Twin: blx04 job 345 completed, exit 0, 127 s of box time (2.1 box-minutes; job 1 of at most 2). Log
  `/var/log/tt-device-broker/2026-12-03_044831_345.log`: line 29 `load_switches=` with the seven switches, line 30
  `request_switches='H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0'`, line 120 `four off True`, HiFi4 on ff1, qkv and sdpa.
  Outputs in `/home/smarton/fasth3/data/t1188/out/s3.d/` (lat, kf, yuv, aud, json). No frame opened yet.
- Next steps: as the list above, with run dir 4394 in place of 4370. The CPU run's wall time for the sizing line is
  the sum of the starts (first run 6257 s to forward 23, plus the lost part-forward, plus the resumed run's log).

## State at 23:12 PST 2026-12-02 (hand-off of run 4406: waiting, nothing changed in the plan)

- Run 4406 was woken while the wait's probe still said not yet (`wake1188b.sh` exit 1); it started nothing and
  changed no script. The coordinator's update on the start rule (start at 240 GB without waiting for the base-H3
  pair, keep the 60 GB floor) was already in force and is acked by `ttp note`.
- Reference: `resume1188.sh` started it again at 22:40:31 PST 12-02 on 361 GB available (start 1 of at most 6);
  the 23 kept forwards were replayed in 26 s. At 23:06:35 PST: 29 of 49 forwards kept, 213-295 s a forward since the
  restart, 75.6 GB steady, 112.8 GB peak in this start (115.5 GB in the first), 280 GB available.
  Likely end of the reference about 00:40 PST 12-03, `after1188` (table, VBench lines) about 00:50 PST;
  conservative 01:30 PST without another floor stop; the driver gives up at 08:20 PST.
- Twin record read (numbers only, no frame opened): `out/s3.d/s3.d-ex4r-r-f49-t-s44.json` shows 49 forwards,
  pattern all `d`, `sigmas_ref.max_abs_diff` 0.0, noise `result: replaced` (R's video, audio and start-frame
  latent), `four_off: true`, HiFi4 on ff1, qkv and sdpa, step cache 0, 0 low-resolution and 0 sparse forwards.
- Wall time for the sizing line so far: first run 6257 s to forward 23 (plus about 240 s of the lost forward),
  second start from 22:40:31 PST.
- Next steps: the list above (1-7), run dir 4394 for the logs; the hand-off goes to the waking run's own run dir.

## State at 00:12 PST 2026-12-03 (hand-off of run 4419: waiting, nothing changed in the plan)

- Run 4419 was woken at 00:08 PST while the probe still said not yet. Cause, from `tt-project/state/logs/daemon.log`:
  `task 1188 wake gate: wake (event: its probe's answer changed since the gate's last skip)`: `wake1188b.sh` printed
  the forward count, so its line changed with every forward. The wait's probe is now `wake1188c.sh` (same test, a
  constant waiting line). Do not use `wake1188.sh` or `wake1188b.sh`.
- Reference: 40 of 49 forwards kept at 00:05:51 PST (5120 s into the second start); the last four forwards took
  373-513 s (other CPU runs share cores 16-23), 75.6 GB steady, 112.8 GB peak, 270-277 GB available, no second
  floor stop. Likely end of the reference about 01:05 PST, `after1188` (table, VBench lines) about 01:20 PST;
  conservative 01:50 PST.
- The coordinator's 23:47 PST state entry for the urgent LightX2V orders says CPU chains run on (#1194, #1188):
  nothing of this task was paused. No device job is left to submit (job 345 is done).
- Next steps: the list above (1-7), run dir 4394 for the logs.

## State at 01:30 PST 2026-12-03 (run 4433: done)

- `after1188` (run 4394) ended rc 0 at 01:08:30 PST: reference rc 0, twin chain 0, post ok, VBench lines R 1, T 1.
- Conclusion: **does not** reproduce the authors' code as the same clip (rule line i), written to
  `/home/smarton/fasth3/private/sulphur3/cpu-full/CONCLUSION.txt`. Same scene, sharpness, levels and VBench; the store
  sign, rabbit and price sign match at frames 0, 8, 21; the hedgehog differs (R: dark half-closed eyes, arms drawn
  in; T: blue wide-open eyes, arms spread). Rule lines: a holds (latent PCC 0.99664), e holds, b fails (frames PCC
  0.9783, frame 21 at 25.4 dB), c fails by a hair in W1 (0.054, 0.051, 0.046 against 0.05), d fails, i holds.
- `regions1188.py` (new, reported and never deciding) wrote `REGIONS.txt` and `crops/hedgehog-all-frames.png`:
  inside a box around the hedgehog 24.1 dB / PCC 0.9370, the frame without it 37.4 dB / PCC 0.9968, the store sign
  41-42 dB in every frame; frame 0 37.5 dB, frame 1 31.9 dB, frames 2-16 29-30.5 dB, frames 17-21 down to 25.4 dB.
- `vbench.txt` written (R 0.98730 / 0.99419 / 0.75637, T 0.98678 / 0.99337 / 0.77138), `post1188.py` rerun: TABLE.txt
  and the sheet carry VBench and the conclusion. RULE.txt unchanged (sha256 c53690256893...).
- Cause not found: the twin kept only its final latent. The reference kept each forward's input and output
  (`ref/ex4-s44-f22/x-in-N-video.npy`, `x0-N-video.npy`, N = 0..48, with the audio rows beside them), so a device job
  that runs each forward from ComfyUI's input can tell growing number differences from a fault in one forward.
  Not run here: Sulphur 3 device jobs wait on `/home/smarton/fasth3/private/urgent-2698-answered` (user msg 2698).
  Device plan used: 1 job of 2 (job 345), 2.1 of 15 box-minutes. Handed off as a follow-up.
- `ttp notify` (low) with the pair's paths queued once; `ttp obligation progress o426` recorded.
- Removed at hand-off (looked at first, literal paths): the Sulphur 3 leaf copy
  `/home/smarton/fasth3/data/t1188/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln` (39 G on disk),
  `/home/smarton/fasth3/data/t1188/tree-b6a77fd244e6`, `/home/smarton/fasth3/data/t1188/jit-tip`, and under
  `/home/smarton/fasth3/data/t1188/tmp`: `generated`, `posttest`, `.benchmarks`, `torchinductor_smarton`. Task 1187's
  leaf is untouched. Kept: `out/`, `ref/`, `frames/`, `vb/`, `tmp/post/` (logs), the links and the 237 M VAE encoder
  leaf copy under `dit_cache/`; the data folder is 323 M. A rerun of the twin needs `prep1188.sh` again.
