# Task 1472: one stream clip of arm R through serving's export; prompt reuse; clip-start luma

Order: user msg 3815 ('any way to use the regular erosmax for streams?'), obligation o569. no_push: renders, rows and
one note to sulphur only. Times PST.

## Step 1 (reads; run 5392, 12-07 18:40)
- sulphur's answer: note dca8b31c929b3470. Stream boxes run ltx-server release 4b06e1466c68 on H3 tree 3170ed33b257.
  Stream export = ToneHold + `hqdn3d=0.0001:0.0001:6:4.5` + luma unsharp + x264 (veryfast crf 17 yuv420p, bframes=0,
  mbtree=0, colour tags); frame 0 is not pinned on streams (`pins_start(stream)` is false).
- The note said unsharp 0.25 and no ToneHold for R; the release's code (`ltx_server/h3.py`) gives a one-pass ErosMax
  clip unsharp 0.5 plus ToneHold (0.25 is the two-pass stream value). So two export arms: E50 and E25, each with ToneHold.
- Diff 3170ed33b257..74d30a3909cd does not change R's request when its keys are sent; S needs
  `MINIMAX_H3_PROMPT_KEYFRAMES=1` sent on 74d30a3909cd.
- Prompt reuse in our tree (`_encode_request_prompt`): reuse 0 never touches the store; reuse 1: call 1 of a key
  encodes, call 2 encodes and keeps a host copy, call 3 on uploads the copy. The key holds the task, the prompt text
  and each keyframe's size and pixels, so a stream (new start picture every clip) never reaches call 3. The spec's
  "second call reuses" is off by one: the job renders reuse 1 three times (R1a, R1b, R1c).

## Step 2 (rule first; 18:45)
Block "STREAM EXPORT, PROMPT REUSE, CLIP-START LUMA" appended to
`/home/smarton/fasth3/private/fast-vs-full/RULE-headturn.txt` (sha256 in `RULE-headturn.t1472.sha256` beside it).
Lines XD, XL, XK on E50 and E25; reuse pair P0-P3 on the sha256 of the final latents; stages V, M, D, X for the
frame-0 luma. No line is rewritten after a frame of this job is opened.

## Step 3 (the one blx04 job)
- Scripts here are copies of task 1460's with names changed: `run1472.sh`, `chain1472.sh`, `seq1472.sh`,
  `probe1472.sh`, `blx04-submit.sh` (template copy), `drive_t1472.py` (adds the token tail -pa/-pb/-pc = reuse 1 calls
  1-3, the per-clip `MINIMAX_H3_PROMPT_REUSE`, the whole final latent `<name>.lat.npy`, the encoded keyframe rows
  `<name>.key.npy`, the 'prompt encode' log lines, a warning when the noise is not task 1460's clip 1).
- Plan `plan-stream.txt`: S (f4-eu), R0 (f3-eu), R1a, R1b, R1c; label srv; tree copy
  `/home/smarton/fasth3/data/t1422/tree-74d30a3909cd`; file v1t.
- Data: `/home/smarton/fasth3/data/t1472` (ledger entry 8084); clips and records in `out/srv/`.
- Chain: `ttp detach chain1472 ... seq1472.sh stream srv <plan> - 2`; state `stream.state`, log `stream.log`,
  marker `seq-stream.done`. Job id: see `stream.log` / `stream.state`.
- Probe: `bash tt-project/t1472/probe1472.sh stream` (exit 0 once `seq-stream.done` exists).

## Next step (step 4, CPU only, after the job)
1. Read `out/srv/renders.jsonl` and each `<name>.json`: warnings, noise sha256, latent sha256, render_s and stage split.
   A clip the job did not keep: say so; the chain already ran one more job for the rest (cap 2).
2. Reuse pair: `latent_sha256_full` of R0, R1a, R1b, R1c (and task 1460's R c1 46b87b7e4c75bdc7, S c1
   fcb65bf7c26453f8 as cross-process controls); `prompt_log` of R1c must hold "prompt encode reused".
3. Exports of S and R0 from the .yuv: raw, E25, E50 (port ToneHold exactly from
   `git -C /home/smarton/sulphur/ltx-server show 4b06e1466c68:ltx_server/h3.py`), all through `fasth3-cpu`.
4. Crops and difference videos opened first, then rows XD, XL, XK (perframe.py, MARGIN=16), listed lines (series.py,
   grain1448.py), stages V, M, D, X with `.lat.npy` and `.key.npy`, seconds against 8.0 s.
5. Delete the .yuv files once rows are written; `du -sh /home/smarton/fasth3/data/t1472`.
6. Step 5: notes `ROWS stream export R` (at most 3 parts, each under 1,100 characters), then
   `ttp note --reply dca8b31c929b3470 "... [Authored by AI]"`.
