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

## Next steps

1. Twin: when `twin.done` exists, read `out/s3.d/s3.d-ex4r-r-f49-t-s44.json`: `warnings` empty, 49 forwards, noise
   `replaced` with the reference's hashes, sigma difference at most 1e-6, `four_off` true; and the `load_switches`
   line of the broker log. A failed job: its last 20 log lines and first error line before any cause.
2. Reference: when `ref1188.rc` exists and the log has `REF1188 ok`: `post1188.py` (through `fasth3-cpu`) makes the
   twin's lossless frames from the yuv, both exports (x264 veryfast crf 17, no sharpen), measures M1-M5 of the rule,
   crops and stills into `/home/smarton/fasth3/private/sulphur3/cpu-full/`.
3. Open stills and crops, apply the rule, write TABLE.txt and CONCLUSION.txt there, `ttp notify --severity low` once
   with the pair's paths, `ttp obligation receipt o426`.
4. Hand-off hygiene: remove my copy of the Sulphur 3 leaf
   (`/home/smarton/fasth3/data/t1188/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln`), the tree
   copy, `jit-tip` and `tmp` contents by literal paths; `tp-commit --check`; result.json.
