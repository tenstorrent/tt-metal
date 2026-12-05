# Task 1313: brightness match on the dim LightX2V reference clips (CPU read)

Order: message id 3131 (00:58 PST 12-05), part (4). No device job, no tree change, no push.

## Step 1: how sulphur's match works (read from github/main aca13af82 of ltx-server, read only)

Two methods, both in `ltx_server/h3.py`, both on the luma plane only (chroma untouched), both run in serving's
post-process on the decoded yuv420p frames before the encode, both only for a job that starts from a picture:

- ToneHold (182c889d5, 12-03; modes h3-10eros and the Eros v1 turbo modes): a constant lift of every frame's luma by
  (picture's mean luma - frame 0's mean luma, every 4th pixel) minus the drift over the next 16 frames (mean step of the
  pixels that change by 8 or less), clamped to +-12 grey levels, rounded, held to the clip's end. Offset only.
- Luma match (5d106defd, 12-04; modes of LightX2V and HyperFlow that start from a picture, h3-fast-r2v is in the mode
  set but a reference job has no start picture): least-squares fit of frame 0's luma to the start picture's luma at
  every 4th pixel, y = a x + b, slope clamped to 0.80..1.0, |b| <= 63.75, offset refit for the clamped slope; every
  frame's luma then goes through x' = (x - b) / a (256-entry table, clipped to 0..255). Fitted once, on frame 0.

Neither can run on a reference job as shipped: both need a start picture that frame 0 shows.

Serving's lengths (h3.py frames_for_length): 4 s = 107 frames, 5 s = 124, 6 s = 158, 7 s = 175, 10 s = 243.
141 frames is not a length the web offers.

## Step 2: the run

`tt-project/t1313/match1313.py` (run through `fasth3-cpu tt-project/t1313/match1313.sh run|sheets|table`), detached as
`match1313` in run 4797. Output in `/home/smarton/fasth3/private/lx-ref-dark/match/`: rows.jsonl, rows-match.txt,
sheet-*.jpg, detail-*-f79.jpg, clips/ (stream-recipe exports of l44's main rows and a44), TABLE-MATCH.txt.

Sources (lossless yuv420p 1344x768): see CLIPS in match1313.py.
Jobs of run 4797 (02:10 PST 12-05): `match1313` (rows, about 17 s a variant, 69 variants), then `post1313` (sheets and
table, queued behind it on the task's fasth3-cpu lock). Done when
`tt-project/harness/bin/ttp detach --check tt-project/state/runs/4797/post1313.rc` passes and the logs end with
`ROWS DONE`, `SHEETS DONE`, `TABLE DONE`. A killed run resumes: `fasth3-cpu tt-project/t1313/match1313.sh run`
skips the rows already in rows.jsonl.

Next step after the jobs: look at sheet-{l44,pin,cpu158,l45}-{1,2,3}.jpg, detail-*-f79.jpg, sheet-{m44,a45,m45}.jpg
(Read tool), write TABLE-MATCH.txt = the answer and definitions on top of rows-match.txt, finish these notes,
tp-commit the task folder, write result.json (`message` = the whole answer for the user's chat, no_push).

Rows of l44 (device job 477, 158 frames, as served) read at 02:15 PST (L / H / C on the RULE export; white = share of
luma at 235 or over on the stream export; flicker of still pixels):
- as rendered: 78.7 / 168.0 / 9.9, white 0.00%, flicker 0.516
- offset to the 124-frame clip (+31.4): 109.7 / 199.0 / 9.9, white 1.15%
- gain about black (1.498): 108.6 / 243.8 / 9.9, white 6.15%, flicker 0.776; with the same gain on chroma C 14.5
- power curve (exponent 0.637): 110.1 / 189.6 / 9.9, white 0.00%, flicker 0.576; with chroma gain 1.76 C 17.4
- ToneHold with the first reference picture: lift +12 (its cap): 90.7 / 180.0 / 9.9
- luma match with the first reference picture: slope 0.743 clamped to 0.80, offset -24.5: 128.2 / 240.8 / 9.9, white 5.96%

## Added 02:20 PST: two more variants, job `more1313`

- `a-gammac`: the power curve toward the reference pictures' mean luma (124.56) plus a chroma gain to the pictures'
  chroma level (20.2). `s-gammac`: the same, fitted on frame 0 alone and lift only (what a streamed job could run,
  like sulphur's StartFix, which fits once on the first run of frames).
- Detached `more1313` in run 4797 (queued on the task's fasth3-cpu lock behind `match1313` and `post1313`):
  `run && sheets && table`. It adds 14 rows (7 clips x 2) and writes sheet-<clip>-4.jpg and detail-<clip>-f79-more.jpg.
  Done when `tt-project/harness/bin/ttp detach --check tt-project/state/runs/4797/more1313.rc` passes and
  more1313.log shows `ROWS DONE`, `SHEETS DONE`, `TABLE DONE`.
- `/home/smarton/fasth3/private/lx-ref-dark/match/.defs.txt` holds the "how it was read" part of TABLE-MATCH.txt:
  TABLE-MATCH.txt = answer and recommendation + .defs.txt + rows-match.txt, then .defs.txt is removed.

Rows read at 02:21 PST (L / H / C on the RULE export; white and flicker on the stream export):
- pin (job 574, 158): as rendered 79.8 / 170.8 / 10.2; gain 1.471: 108.8 / 244.0, white 6.25%, flicker 0.531 -> 0.803;
  curve 0.647: 110.0 / 191.2, white 0.00%, 0.575; ToneHold +12: 91.8; luma match (slope 0.721 clamped 0.80): 128.3 /
  243.2, white 6.32%.
- cpu158: as rendered 84.0 / 160.8 / 11.3, flicker 0.721; offset +31.7: 115.9 / 192.8, white 0.95%; gain 1.507:
  117.0 / 226.6, white 4.36%, flicker 1.083; curve 0.640: 115.2 / 183.8, white 0.00%, 0.753; with chroma gain 1.69
  C 19.1; ToneHold: +7 at frame 0, +12 from frame 16: 95.0; luma match (slope 1.002 clamped 1.00, offset -7.2): 91.0,
  the clip stays dim, because frame 0 of the CPU clip is bright (118.0) and the fit is on frame 0.
- l45 (job 582, 158, seed 45): curve 0.638: 110.7 / 182.0 / 11.6, white 0.00%; with chroma gain 1.49 C 17.1.

Earlier sheets of the same clips (task 1292, `private/lx-ref-dark/bracket/*-sheet.jpg`), looked at by an AI at
02:25 PST: the dim clips (l44, a45, l45) show a darker store (grey walls, dark shelves), the holding clips (a44, m45)
a bright store with light walls. The dim clip is a darker scene, not the bright scene under-exposed.
