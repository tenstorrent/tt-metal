# Task #1239 notes (Sulphur 3 at 50 steps: the tip's seven-off against job 142 and tt-metal main)

Checkpoint 08:22 PST 12-03 (run 4522). Read this first at a wake; do not redo steps 0 to 2.

Checkpoint 09:20 PST 12-03 (run 4551): nothing redone. Record step for task #1187 re-checked (git patch-id of
d97529680f5c and 51a4e808fa4c equal, 6c3c26de748f; superseded since 07:28 PST). No Sulphur 3 transformer leaf that
matches arm A exists under `/home/smarton/fasth3/data` (only ErosMax and Mystic leaves, and task #1200's Sulphur 3 +
HyperFlow leaf built by tt-metal main), so the first job still rebuilds it. `go1239` unchanged, try 50 at 09:17 PST:
/home 348 GiB free against 372 GiB (368 at 08:24, 356 at 08:56 PST). 0 of 3 jobs used. Coordinator (08:28 PST digest):
keep the chain retrying, change no line and no gate; hand off the K, S, A, P, C, X lines as soon as arm A's read is in.
The retry_when is now `bash tt-project/t1239/probe1239a.sh` (passes once `c1239a.done` exists, or go1239 ended); arm M
may still be running at that wake: hand off arm A's read first, wait on `probe1239.sh go1239` for arm M.

## Where things are
- Output folder: `/home/smarton/fasth3/private/sulphur3/tip-vs-main/` (RULE-TVM.txt, never rewrite it;
  TABLE-TVM.txt, TABLE-TVM.notes.txt, INPUTS-TVM.txt, look/, measure/, windows/, pairs/; clips/ comes with the arms).
- Data folder: `/home/smarton/fasth3/data/t1239/` (tree copy of ltx-rt b6a77fd244e6, caches as links and reflinks,
  out/, tmp/). The Sulphur 3 transformer leaf (62-63 G) is built there by the first job and removed at the task's end.
- Scripts here: stop1239.py (measures: `stop1239.py numbers look pairs`), event1239.py, run1239.sh (job script),
  drive_t1239.py (pytest driver), post1239.py (export), blx04-submit.sh (submit, with the disk gate),
  chain1239.sh (one arm), go1239.sh (arm A, then arm M), probe1239.sh (retry_when).

## Done (steps 0 to 2, from existing clips and records; no device job)
- Stop check by the number: job 331 (the tip's seven-off) is outside the band on B2 only (leaves 0.209 against 0.20 and
  main's 0.12 + 0.05); cut at 114 like main, sign text 0.131 like main, 26.24 dB to main (job 142: 25.81 dB).
- By the look: the leaves gap is one event at frames 32 to 53 (the raised hand enters the window's corner). Content
  that moves, not flicker. With that corner left out: main 0.115, job 142 0.112, job 331 0.131.
- Inputs compare, job 142 against job 331: only the tree differs. S1 = 07d96d4d2f21 (float32 start-frame encode),
  S2 = the compiled code of the weekly merge of main (no off switch).
- Inputs compare, seven-off against main (S3): both seven-off jobs ran MINIMAX_H3_DYNAMIC_LENGTH=0, accurate, HiFi4;
  main's job 163 ran dynamic length, balanced, HiFi2, bfloat16 start-frame encode. Seven-off is not main's
  configuration. Task #1200's records (base H3 + HyperFlow): the tip set like main is main bit for bit (job 422).

## Running: detached step `go1239` (started 08:18 PST, pid 1197252)
- `ttp detach go1239 --resumable --idle-ok "waits on the blx04 broker" -- bash tt-project/t1239/go1239.sh`
- Log and rc: `tt-project/state/runs/4522/go1239.log`, `go1239.rc`. Chain files here: `c1239a.*` (arm A), `c1239m.*` (arm M).
- It runs chain A (label s3.de, plan ex4s-10-f49-de-s44, at most 2 jobs), then chain M (s3.lm, ex4s-10-f49-lm-s44) with
  the jobs left of 3. Chain M is skipped if chain A never got a job in.
- The submit waits on disk room: blx04-submit.sh exits 75 while the leaf is not built and /home has under 372 GiB free
  (306 GiB at 08:18 PST, 368 GiB at 08:21 PST: the figure moves with other tasks' files). chain_job retries every 60 s, 360 times (about 6 h), then chain A ends rc 11.
- Probes: `bash tt-project/t1239/probe1239a.sh` (0 once arm A's chain ended) and `bash tt-project/t1239/probe1239.sh go1239`
  (0 once the whole step ended).

## What each result means
- Arm A (seven-off + H3_VAE_ENCODER_BF16=1): the record's latent hash (out/s3.de/, results rows).
  = f2e63b265b9bcc0c (job 142's): S1 is the whole difference between jobs 142 and 331; the merge is cleared.
  = 87d34a190b5f5576 (job 331's): the switch changed nothing; S1 cleared if the log shows bfloat16 and the bf16 leaf.
  a third hash: S2 (or both) moved the render; judge by the band and the 38 dB line of RULE-TVM.txt.
- Arm M (the tip set like main): exported frames against main's clip
  (`/home/smarton/fasth3/private/sulphur3/clips/s3h-ex4s-10-f49-e-s44.mp4`). Equal, or 50 dB or more before the cut:
  the tip is main once set like main; the seven-off renders differ from main by their settings. Otherwise the band.
- An arm counts only if its log shows the start noise hashes (video 3cf73970d8b8d41b, audio 2661cf4b2d127018) and the
  switch applied (A: vae_encoder_dtype bfloat16 and the bfloat16 leaf; M: 'denoise path: dynamic length').

## Next step at the wake
1. `bash tt-project/t1239/probe1239a.sh`; read `t1239/c1239a.done`, `go1239.done`, `c1239a.log`, `c1239m.log`, `*.ran`.
2. If jobs ran: `tt-device-mcp status -j <id>`; a failed job: quote its last 20 log lines and first error line.
   Clips are exported by the chain (post1239.py) to `O/clips/` with `index.jsonl` rows (arms A, M).
3. Measures through `harness/bin/fasth3-cpu`, python `-I` from `/home/smarton/fasth3/data/t1239/tmp`:
   `stop1239.py numbers look pairs`; `/home/smarton/chat-run/dark.py` at frames 0, 8, 24, 120; arm M also an exact
   frame compare with main's clip (max abs difference). Add the arms' rows and reads to TABLE-TVM.txt / the notes file.
4. Remove the transformer leaf (`/home/smarton/fasth3/data/t1239/dit_cache/minimax-h3/comfy_pruned_s3_*_resident_adaln`)
   and close the ledger entry; `ttp obligation progress o426`; hand off `done` with the final K line.
5. If the disk room never came (chain A rc 11, no job id): report the arms as not run, cells flip-encode and
   flip-other unrunnable, with the follow-up in the hand-off; the K line from existing clips stands.
