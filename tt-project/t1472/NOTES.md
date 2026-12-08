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
  marker `seq-stream.done`. Detached as pid 4166216 of run 5392 (`state/runs/5392/chain1472.log`, `.rc`).
- **blx04 broker job 749** (submitted 18:53 PST 12-07; 3rd in line at 18:57 PST behind 746, 747, 748; expected end
  about 19:30-19:50 PST). The first submit was refused (scripts had lost their executable bit in the `sed` copy; fixed in
  commit d1a501d12f7c); the chain retried by itself. `stream.state`, `stream.log`, `spec-stream.txt`, `stream.refused` are
  written by the chain and not committed while it runs: commit them with tp-commit once `seq-stream.done` exists.
- Box choice (coordinator update 18:50 PST): the job may move to yyz2-d35u08 once task 1467 posts the note
  `ROWS lane beanfield broker`. Not out at 18:57 PST and 749 was 3rd in line, so it stays on blx04 (same box as task
  1460's clip 1, which the noise check and the latent controls use). If a wake finds 749 still queued, that note out
  and blx04's line long: `tt-device-mcp kill`/the chain's own stop for 749 only, then the job line of task 1467's note.
- Probe: `bash tt-project/t1472/probe1472.sh stream` (exit 0 once `seq-stream.done` exists).

## Step 4 (CPU only; run 5403, 12-07 19:15-20:05 PST): done but for three decodes
- Job 749 ended exit 0 at 19:11 PST; five clips kept (S, R0, R1a, R1b, R1c); `out/srv/renders.jsonl`.
- Rows file: `/home/smarton/fasth3/private/fast-vs-full/headturn/stream-export/ROWS-stream-export.txt`
  (clips, difference videos, look sheets and logs beside it; `post.done` there). Scripts: `post1472.sh` (exports,
  perframe, series, grain, luma, looks), `fine1472.sh` + `fine1472.py` (XD and XK at 4 decimals, `log/fine.txt`),
  `stage1472.sh` + `stage1472.py` (stages of the clip-start luma with the authors' VAE on the CPU).
- (a) by the lines written first R does NOT hold beside S through serving's export: XL holds (R at most 0.4 grey
  level further from the picture); XK holds in whole frame, cheek, mouth (R 2-11 % under S) and misses in the still
  wall window (R 0.071 against S 0.059 grey level on e50, 20 % above; 5 % on raw); XD misses (mouth 0.90-0.93 at
  frames 8-48 on every arm, raw and lossless too; cheek 0.947 0.942 0.910 at frames 24, 48, 120 on e50, raw holds).
  R goes ahead as an A/B arm with the numbers told (message id 3135). VBench not run.
- (b) `MINIMAX_H3_PROMPT_REUSE=1` changes no pixel: latents and frames of R0, R1a, R1b, R1c bit-identical; it saves
  about 0.4 s from the third identical call on and cannot fire on a stream (the key holds the keyframes' pixels).
- Seconds: R 7.93-7.95 s warm, S 9.75-10.08 s (task 1460); R 0.06 s under the 8.0 s line, 4.24 s over 3.7 s.
- (c) so far: X (export) not the cause; the device's keyframe encode not the cause; D (device decode) for R not the
  cause: device frame 0 minus the authors' decode of the same latents -0.20 grey level (-0.17 to -0.24 over frames
  0-16), and the authors' decode of R's latents is -5.93 against the picture. Latent 0 of R against the CPU-encoded
  picture: mean -0.032, rms 0.164, cosine 0.989 (task 1224's base H3: rms 0.079, cosine 0.997). Open: V (the VAE's
  own round trip of the still), S's D, and the latent-0 swap.
- The lossless .yuv files are deleted (19:54 PST); `du -xsh /home/smarton/fasth3/data/t1472` = 270M at 20:00 PST.

## Step 5 (notes): sent
- Four `ROWS stream export R` notes (texts in `notes/n1.txt` .. `n4.txt`; n4 corrects n1's wall flicker cell).
- Sulphur: reply `notes/reply.txt` = note 7c081e15e863f2a9; correction `notes/reply2.txt` (wall flicker row; the
  clip-start offset is not its export and not the device's decode) queued as 8145c760453efdbc.
- `ttp obligation progress o569` recorded at 20:02 PST; the receipt is due when (c) closes.

## Running: CPU job stage1472b (detached from run 5403, started 19:58 PST 12-07)
- Units `still m:S:c0 y:R:c0`, one `fasth3-cpu` call each (about 24 minutes a 7-latent decode at 4 threads):
  `still` = the authors' VAE encode + decode of the start picture alone (stage V); `m:S:c0` = the authors' decode of
  S's latents 0-6 (S's stage D and M); `y:R:c0` = R's latents with latent 0 swapped for the CPU-encoded picture.
- Outputs: `/home/smarton/fasth3/data/t1472/stage/{still.enc,still.dec,m.S.c0,y.R.c0}.npz`, rows appended as a
  whole block per unit to `stage/stage1472.txt` (read the last block: `tail -c 4000`), `stage/stage.done` at the end.
- Log and rc: `tt-project/state/runs/5403/stage1472b.log`, `stage1472b.rc`. Probe:
  `tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5403/stage1472b.rc`.
- The first job `stage1472` (all 13 units) was stopped by its own pids after `m:R:c0` to put these three first; its
  rc 143 is that stop. Units not run and named as such: y:S:c0, k:R:c0, m:R:c1, m:S:c1, m:R:c6, m:S:c6.

## Coordinator updates 20:15 and 20:17 PST 12-07 (run 5434)
- 20:15: sulphur declined R (its note ce6facea19c3955e: R 8.5-8.7 s against 4.9-5.6 s for the live fast recipe on its
  stream boxes; the camera moved on 2 of 3 still-camera seeds; stream sharpen stays 0.25). R is no longer recommended
  by us; the rows stand as measured. Four steps ordered: (1) still-camera read from records, (2) one note to sulphur,
  (3) sizing of what fits between the fast recipe and 8.0 s, (4) a proposal for ONE blx04 job, **not submitted**.
- 20:17: move stage1472b to yyz2-d26u02's host CPU, or leave it if the move takes longer than what is left. The route
  (127.0.0.1:2254) refused at 20:18, 20:19, 20:22 and 20:28 PST (Quad's status 20:24 PST: box did not answer ssh):
  the job stays on blx04; said in a `ttp note`. No Beanfield folder made, no ledger entry opened.
- Rule first: block "STILL-CAMERA READ FROM RECORDS AND THE ONE PROPOSED JOB" appended to
  `/home/smarton/fasth3/private/fast-vs-full/RULE-headturn.txt` at 20:29 PST (sha256 in
  `RULE-headturn.t1472b.sha256`): SC-cam, SC-bg, SC-kept, what "swims" means, how the candidate is picked, the pass
  lines of the proposed job.
- (2) done: `notes/reply3.txt` = note 283cbc94cd4025e7 (reply to ce6facea19c3955e): its still scenes and request
  shape, its measure for a moved camera, seconds by stage of R and the live recipe.
- (3) done, in the rows file (block "ADDED 20:35 PST"): blx04 parts model from task 1448's `srv-*.json`
  (clip = 2.22 + 0.78 + (small-1) x 0.64 + 2.30 + (full-1) x 1.88): F 6.58, Y 7.18, B 7.22, X 7.82, R 7.84, A 8.46
  (over). Stream-box figures are estimates (two models, ranges B 5.2-6.2, Y 5.4-7.3, X 5.8-7.6, A 6.3-8.1). By the
  rule's part (2): A fails the seconds; B, Y, L fail a line F holds; X (2 small + 2 full) holds every line F holds and
  none F misses. No split repairs F's misses (head dip, colour climb, face mouth and grain).
- (4) written, in the rows file (block "PROPOSAL: ONE blx04 JOB"): X, F, S on task 1277's locked-off alley as a
  first + last request and on the face scene, seeds 44, 42, 43, 21 clips, one 600 s preemptable job. Not submitted.
- (1) running: detached CPU job **still1472** (`still1472.sh` + `stillrows1472.py`; started 20:30 PST): bgstab
  (`tt-project/t990/bgstab.py`) on 24 hedgehog pairs (S dense against R, F, X, Y, A, B, L; F dense against R; seeds
  44, 42, 43) and 5 face pairs, from task 1448's raw exports. Output folder
  `/home/smarton/fasth3/private/fast-vs-full/headturn/stream-export/still/`: `bgstab-{hedgehog,face}.jsonl`,
  `viz/`, `ROWS-still.txt`, `rows-still.json`, markers `hedgehog.done`, `face.done`, `still.done`.
  Log and rc: `tt-project/state/runs/5434/still1472.log`, `still1472.rc`. It shares the task's fasth3-cpu lock with
  stage1472b, so its two bgstab calls run between that job's units.

## Next step (the wake after stage1472b and still1472)
Probe: `ttp detach --check .../runs/5403/stage1472b.rc && ttp detach --check .../runs/5434/still1472.rc`.
1. An rc not 0: quote the log's last 20 lines and first error line, fix, rerun the failed unit through `ttp detach`
   (stage units from inside `/home/smarton/fasth3/data/t1472/stage`; `still1472.sh` resumes from its markers).
2. (c): read the last block of `stage/stage1472.txt`: lines `(V)`, `(M)`, `(D)`, `(total)` for R and S and the
   `y:R:c0` row. Rule (block "STREAM EXPORT, PROMPT REUSE, CLIP-START LUMA" of RULE-headturn.txt): a stage is the
   cause when it carries at least half of the frame-0 offset of both arms; 1.0 grey level or more is named as a part;
   under 0.5 counts as none. Beside them: task 1224 (V -0.87 on the hedgehog still, whole offset 2.07 CPU / 2.50
   device) and task 1231 (ComfyUI's own ErosMax run about 5.5 levels dark from frame 0). Write (c) and NOT KNOWN in
   the rows file (replace nothing: add a dated block).
3. Still read: `still/ROWS-still.txt` (the script grades SC-cam and SC-bg and prints a verdict line per arm). Add
   SC-kept from task 1448's kept-background rows (all 0.754-0.762, line 0.73). Write a block "STILL-CAMERA READ" in the
   rows file: does R, F or X move the camera or background against S and R against F; why our earlier rows did not
   show sulphur's finding (one still scene only, pinned at both ends by pictures, only the kept share read, no
   camera measure; sulphur's scenes and seeds unknown); settle part (2)(ii) for X and say so in the proposal block
   (a dated line under it). A narrow miss: look at the pair's picture in `still/viz/` before the verdict.
4. One `ROWS stream export R` note with (c), the still read and `timeout 60 du -xsh /home/smarton/fasth3/data/t1472`;
   a note to sulphur only if (c) or the still read changes what it should do (ends `[Authored by AI]`).
5. `ttp progress report result --key start-luma`, `ttp obligation receipt o569 "<evidence>"`, NOTES.md, tp-commit,
   `tp-commit --check`, result.json `done` with `message` = the whole chat answer ((a), (b), (c), the four steps of
   the 20:15 update, the lines gap / reconcile / background, rows, paths, sulphur note ids 7c081e15e863f2a9,
   8145c760453efdbc, 283cbc94cd4025e7) and the proposal as a `followups` entry. Do not submit the proposed job.

## Wait of run 5434 (written 20:42 PST 12-07)
Hand-off `waiting` on both detached CPU reads. Probe: `tt-project/t1472/wait1472.sh` (exit 1 with one fixed
line while they run, exit 0 once both ended or one failed). The wake does the "Next step" section above.

## Run 5467 (21:40-21:55 PST 12-07): CURRENT STATE, read this first
The host rebooted at 21:36 PST and cut stage1472b (during y:R:c0) and still1472 (after the hedgehog part, 5 of 14 face
pairs). Their old .rc files and markers are not read any more.
Done this run:
- Rows file, three dated blocks (21:4x and 21:50 PST): "(c) WHERE THE CLIP-START OFFSET COMES FROM" (stage level closed:
  the model's latents carry R -5.08 / S -4.73 of -6.13 / -5.78; V -0.85; D -0.20; export and keyframe encode none),
  "STILL-CAMERA READ" (hedgehog first+last: R/S holds 3 of 3; R/F narrow miss 2 of 3), "WHAT SERVING'S API CAN SEND
  TODAY" (F, L, A, one pass of 4; not R, X, B, Y), "PROPOSAL, RE-AIMED" (F, A, L, S on task 1277's alley as
  first+last; NOT submitted).
- One note with (c), the still read, the restart and its end time; `ttp progress report result --key start-luma`.
- `answer-draft.txt` here: the whole chat answer with two places left to fill.
Running: `rest1472.sh`, detached from run 5467 at 21:48 PST (log and rc: tt-project/state/runs/5467/rest1472.{log,rc};
end marker /home/smarton/fasth3/data/t1472/stage/rest1472.end with the rc of each part): unit y:R:c0 (about 23 min),
then the 9 face pairs (1.5-6 min each), then stillrows. Likely end 22:45 PST, conservative 23:10 PST.
Probe: `/home/smarton/fasth3/tt-metal/tt-project/t1472/wait1472b.sh` (exit 0 on the end marker, or when the driver is
gone without one: then rerun `ttp detach rest1472 -- bash .../rest1472.sh`, it resumes).
Next step (the wake), in about 5 tool calls:
1. `head -c 300 .../stage/rest1472.end; tail -c 2500 .../stage/stage1472.txt` (the (Y) rows of R: frame 0, 8, 16 against
   the picture) and `tail -c 3000 .../still/ROWS-still.txt` (the face section). An rc not 0: the log's last 20 lines and
   first error line go in the hand-off; say not known for that part, do not rerun twice.
2. One dated block in the rows file (replace nothing): the (Y) rows and what they say about latent 0; the face rows
   graded by the 20:29 PST rule block (R/S has no seed 43: no R clip of fafl seed 43; own ratios of 1.9 and 5.5 at seed
   44 suggest the mask does not hold on a head turn: say so rather than grade if the rows of 42 and 43 look the same).
3. One `ROWS stream export R` note (under 1,100 characters) with those rows and `timeout 60 du -xsh /home/smarton/fasth3/data/t1472`.
4. `ttp obligation receipt o569 "<rows file path and blocks>"`, NOTES.md, tp-commit, `tp-commit --check`.
5. result.json `done`, `no_push`, `cells` (export-R, export-S, reuse-pair, start-luma, sulphur-note), `message` =
   answer-draft.txt below its rule line with the <<...>> places filled, `followups`: the re-aimed proposal for the
   coordinator to read (not submitted). No new note to sulphur unless a row needs its input.

## Run 5484 (22:17-22:40 PST 12-07): DONE, hand-off written
- `rest1472.sh` ended 22:18 PST (`rest1472.end`: y=0 face=0 rows=0). Units never run stay named: y:S:c0, k:R:c0,
  m:R:c1, m:S:c1, m:R:c6, m:S:c6.
- Rows file `/home/smarton/fasth3/private/fast-vs-full/headturn/stream-export/ROWS-stream-export.txt`: block
  "ADDED 22:25 PST 12-07" appended (nothing rewritten): (c) the latent-0 swap of R (frame 0 -6.13 = D -0.20 + V -0.85 +
  latent 0 -3.30 + latents 1-6 -1.78, residue 0; frames 8, 16 lifted 0.52, 0.28; holding latent 0 = a step of about
  2 grey levels, no repair), the face pairs (no still-camera seed, listed not graded) and the disk line; then the block
  "STILL-CAMERA DIFFERENCE VIDEO" (`still/diff-ex4fl-s43-S-R-F-x8.mp4`, hedgehog seed 43, S | R | F, x8; frames 23, 119,
  199 looked at: camera still in all three, wall sign text faint in S and R alike, fainter in F: agrees with the numbers).
- `ttp note` "ROWS stream export R ..." sent 22:30 PST; `ttp obligation receipt o569` recorded 22:31 PST.
- Answer: `answer-final.txt` = result.json `message` (corrects the draft: frame 0 is not pinned on streams; sharpen
  0.5 and 0.25 both read; sulphur's decline of R in the verdict). `answer-draft.txt` marked superseded.
- Not done, on purpose: no device job submitted (the proposal is a follow-up for the coordinator to read), no new
  note to sulphur (no row needs its input), no Beanfield folder ever made (nothing to remove, no ledger entry),
  no VBench. Ledger entry #8084 (data folder /home/smarton/fasth3/data/t1472, 391M) stays open until 12-14.
- Nothing of this task runs: no detached job, no broker job.
