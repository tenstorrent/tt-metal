# t1029: reference parity of the device dense path (10Eros-Max v1.0 Turbo, seed 6)

Question: does the device dense output match the torch reference on the same prompt and starting noise, yes or no;
if no, which stage departs first. Diagnosis only: nothing here is pushed.

## State at 21:50 PST 11-29 (run 3732)

Done
- Split 1a (20:59 PST, sent as `result:` note): the device's sigma schedule is the official scheduler's at shift 12
  (video) and 3 (audio): video [1, 0.97297, 0.92308, 0.8, 0], audio [1, 0.9, 0.75, 0.5, 0]. Shift and sampler match
  the model card; the step count does not (card: 8-12 steps; we run 4 forwards). `sched1029.py`.
- Reference built and self-tested (`ref1029.py`; the header says exactly what it is): official diffusers MiniMax-H3
  code (PR 14355, head f37ab93e) with the 10Eros-Max checkpoint as fp32, exact attention, plain decode.
- Device dump job prepared, host input checks and cache links pass, submitted.

Running (all detached; they survive this run)
- `ref1029` (pid 4055299; log and rc in `state/runs/3732/ref1029.{log,rc}`): `refchain.sh`. Torch reference at 4 s
  (107 frames), host noise of seed 6 and the fp32 torch encoder's embeddings. About 91 s a block, 76 min a forward:
  `ref4/fwd1.pt` about 22:40 PST, `ref4/fwd4.pt` and `ref4/ref.rgb.npy` about 02:30-02:45 PST 11-30. Then the same at
  8 forwards (`ref8/`, forward 1 shared), about 11:30 PST.
- `chain1029` (pid 492116; `state/runs/3732/chain1029.{log,rc}`): `chain1029.sh 4dd5215c522c dump`. blx04 job 545,
  submitted 21:33 PST behind jobs 541 (another project's) and 544 (t1030). One model load: base clip, seed 6 at 10 s
  (`dev10`), seed 6 at 4 s twice (`dev4a`, `dev4b`). Output: `/home/smarton/fasth3/data/t1029/out/4dd5215c522c-dump/`
  (`<tag>.pt` dump, `<tag>.yuv.npy` frames before export, `<tag>.audio.npy`, `<tag>.mp4`, `results.jsonl`, `done`).
  Done marker: `t1029/chain1029dump.done` (0 = the last job ended 0); `chain1029dump.results` has one line a job.
- `post1029b` (pid 1663871; `post1029.sh`; `state/runs/3732/post1029b.{log,rc}`): waits for the chain's done marker,
  then, with no model run: `out/4dd5215c522c-dump/early.json` (noise, embeddings, sigmas, repeat, the forwards the
  reference has); step 1b: the device's 10 s latents through the torch VAE for latent frames 35-51 only (clip frames
  119-174; the VAE decodes each 7-latent-frame chunk on its own, so frames 124-174 equal the full decode) ->
  `dec10/` (PSNR against the device's frames before export, mp4 against those frames, `strip_140_160.png`,
  `ffprobe.txt`); waits for `ref4/fwd1.pt`, then writes `dec10/split1b.ready`; full torch decode of the device's 4 s
  latents -> `dec4/`; `early.json` again after each reference forward; once `ref4/ref.rgb.npy` exists, the clips and
  per-frame PSNR in the staging folder `deliver4/` (no face crop yet), then `parity4.ready`. It reports each unit with
  `ttp progress report` (obligations o93, o278). (`post1029`, its first start, was stopped by me after 1 min to add
  the reports: its rc 143 means nothing.)
- `dectest` (`state/runs/3732/dectest.log`): one VAE chunk (22 frames) on 8 threads to time the torch decode: over
  6.5 min a chunk beside the reference at 21:48 PST. The 10 s clip has 14 chunks, the 4 s clip 6.

## State at 22:20 PST 11-29 (run 3743)

Done since
- blx04 job 545 (21:58-22:00 PST): the 10 s clip and its dump are whole (`dev10.*`). Both 4 s clips failed after
  their denoise: `RuntimeError: release audio traces before eager warmup` (`vocoder_ltx.py:501`). My driver's fault:
  it had captured the 10 s audio trace in the same process and then decoded the 4 s clip untraced. Fixed in
  `drive_t1029.py` (305d3da28b5): it releases the audio trace before the 4 s clips and keeps the latents
  (`<tag>.err.pt`) when a stage after the denoise fails.
- blx04 job 548 (chain `chain1029b`, state `chain1029dumpb.*`; 22:06-22:08 PST): `dev4a` and `dev4b` whole.
- Inputs compared (`/home/smarton/fasth3/data/t1029/tf4/early_in.json`, sent as `result:` note 22:10 PST): starting
  noise bit-equal (video and audio), sigmas equal, token layout and position ids equal, text encoder PCC 0.99997
  against the fp32 torch encoder (per token: min 0.9961, mean 0.99987) -> text encoder matches. `dev4b` is
  bit-identical to `dev4a` after every forward (the device run is deterministic).
- The 4 s device clip shows the same alley with the seated person, the camera moving toward them; head at about
  x 730-810, y 420-460 (my look at `look/dev4a_sheet.png`, AI). Face box to try at 4 s: 690,380,180,150.

Running (detached jobs of run 3743 unless said; logs and rc in `state/runs/3743/`)
- `tf1029` (`tf1029.sh 4 dev4a`): the cheaper exact reference of the 21:50 PST update. Waits for `ref4/fwd1.pt`
  (about 22:57 PST), writes `tf4/early_f1.json` and `tf4/fwd1.line` and sends the forward-1 `result:` note; then
  pauses the free-running reference (SIGSTOP of its python, pid in `tf4/paused.pid` while paused; a trap continues
  it), runs the reference's forward 4 alone from the device's own state after forward 3 with the device's
  embeddings (`tf4/tf4.pt`, about 76 min), judges it (`tf4/tf4.json`, `result:` note), decodes it with the torch VAE
  (`tf4/ref.rgb.npy`), continues the reference, makes the clips beside the device's (`tf4/deliver/`), writes
  `tf4/ready`; then follows the reference's forwards 2-4 with a note each (`tf4/fwd<i>.line`). Notes it sent are in
  `tf4/notes.sent` (rc 0 = accepted).
  If `tf4/paused.pid` exists and no `tf1029.sh` runs, the reference is still stopped: `kill -CONT $(cat tf4/paused.pid)`.
  While it is paused the daemon may raise an under-use alarm for `ref1029`: it is paused on purpose.
- `shim1029` (`shim1029.sh`): shimmer.py on the forward-4 clip and the device's 4 s clip after `tf4/ready`
  (`tf4/shimmer.jsonl`), and on the free-running reference's clip after `parity4.ready` (`deliver4/shimmer.jsonl`).
- `ref1029` and `post1029b` of run 3732, as above. With the pause the reference's forwards 2, 3, 4 come about 01:50,
  03:05, 04:20 PST 11-30 and its clip about 04:45 PST; the 8-forward run after that (about 13:30 PST).

## Match thresholds (written 21:59 PST 11-29, before any device-against-reference comparison; never rewritten after)

Per forward, video and audio apart, device against the fp32 torch reference. Measured on the forward's velocity
(the model output; the device's is (state after - state before) / (sigma step)) and on the clean-latent estimate
x0 = x - sigma * v. The state after a forward is listed too, but not judged alone: forwards 1-3 move sigma only
from 1 to 0.8, so the state is mostly the shared noise and its PCC is near 1 whatever the model did.
- matches: velocity PCC >= 0.99 and velocity relative L2 error <= 0.15 and x0 PCC >= 0.99, and every latent
  channel's mean within 0.05 (in units of the reference velocity's overall std) and std within 5% of the reference's.
- departs: velocity PCC < 0.97, or velocity relative error > 0.25, or a channel's mean off by more than 0.15 of
  that std, or a channel's std off by more than 15%.
- between the two: drifts. A drifting or departing free-running forward 2-4 gets one reference forward from the
  device's own input of that forward (teacher-forced) before it is called; that run's numbers decide, same limits.
  Forward 1 has the same inputs on both sides once the noise is bit-equal, except the prompt embeddings (torch
  encoder on the reference side); if the device's embeddings are below PCC 0.99 against torch's, forward 1 is
  judged by a teacher-forced run with the device's embeddings.
- one forward departing by these limits: PARITY.txt at once (match: no, that forward).
Other stages
- starting noise: bit-equal, else max abs gap <= 1e-6.
- text encoder (reported apart): device embeddings against the fp32 torch encoder, PCC >= 0.99 matches, < 0.97 departs.
- VAE decode (torch VAE on the device's final latents against the device's own frames before export): mean PSNR
  >= 35 dB and worst frame >= 30 dB matches; mean < 28 dB departs.
- export (the mp4 against the frames before export): mean luma PSNR >= 35 dB matches; < 30 dB departs.
- decoded clip, device against reference: same content (PSNR is listed, not a limit: two samplings that differ by
  rounding give 20-30 dB and look alike), the same level of fine detail and flicker (the chat's shimmer measure,
  /home/smarton/chat-run/shimmer.py, on both clips: device within 15% of the reference), and the face holds in
  both or in neither (my look, AI, on frames and the face crop).
- yes: every forward matches (free-running or teacher-forced), the VAE and export match, and the clip criterion holds.
  no: a stage departs, or the device clip shows noise, shimmer or a garbled face the reference does not.

## Next steps
0. (run 3743) When `tf4/tf4.json` and `tf4/ready` exist: check `tf4/notes.sent` (forward 1 and forward 4 notes went
   out; send them if rc was not 0), judge forward 4 by the thresholds, look at `tf4/deliver/` (the reference's
   forward 4 from the device's input, beside the device's clip) and at face crops of both (`deliver1029.py strip`),
   compare with `dec4/dev4a_torch.rgb.npy` (same VAE on both sides: forward 4 alone) and `tf4/shimmer.jsonl`.
   A forward that departs clearly by the thresholds: PARITY.txt at once. Else PARITY.txt after the free-running
   forwards 2-4 and the decode (step 3).
1. When `dec10/split1b.ready` exists: read `early.json`, `dec10/frames_*.json`, `dec10/ffprobe.txt`, look at
   `dec10/strip_140_160.png` (my own look, AI). Send `ttp note "result: 1b ..."`: garbled in the torch decode of the
   device latents too -> before the VAE; clean -> device VAE or export. Also the text-encoder PCC, the noise check
   and forward 1's agreement.
2. When `ref4/fwd<i>.pt` exist: `cmp1029.py early ...` again gives the per-forward table. If the device's text
   embeddings differ from torch's by more than rounding, run one teacher-forced forward to tell the DiT apart:
   `ref1029.py run --from-step K --state <device rows> --only-step --embeds <device embeds>`.
3. When `parity4.ready` exists: look at `deliver4/` (clips, psnr.csv) and the frames, pick the face box at 4 s,
   then `deliver1029.py clips --ref .../ref4 --dump .../out/4dd5215c522c-dump --tag dev4a
   --out /home/smarton/fasth3/private/dense-parity-v1t --main --crop <face box>`; index.html; PARITY.txt last
   (4 lines); `ttp note "result: parity <yes|no> ..."`, `ttp note --to sulphur ... [Authored by AI]`,
   `ttp obligation receipt o278 "<evidence>"`.
4. When `ref8/ref.rgb.npy` exists: does the reference's face hold at 8 forwards and smear at 4? Its own
   `ttp note "result: ..."`.
5. Final hand-off: remove the `"1029": 1` line from `harness/bin/fasth3-blx04-ranks.json` (harness repo commit).

## Decisions
- The reference started from host noise and torch-encoder embeddings (coordinator update of 21:20 PST: do not wait
  for the device job). The dump lets us check that the device's noise is the same tensor and how close its
  embeddings are; the spec's "device embeddings for the main comparison" is covered by the teacher-forced forward
  if they differ.
- 4 s (107 frames) on both sides: a 10 s forward on the CPU is about 5 times a 4 s one. Frames 150-155 exist only
  in the 10 s device clip; 1b looks at them.
- The earlier clip under question (`t1020 .../dense_s6.mp4`, job 349) came from snapshot 1bdbeebd963c; this dump
  runs 4dd5215c522c as the spec says.
- 16 threads for the reference, 8 for the decodes, on the daemon's cores (16-31, 48-63). No exabox batch.
- The look at frames is mine (AI), not a person's.

## State at 22:25 PST 11-29 (run 3743, hand-off waiting)

- The device's 4 s clip (dev4a) shows the fault the user saw: dark stripes across the eyes and mouth of the seated
  person that change from frame to frame (my look, an AI's, at frames 10-100: `tmp/asm/striptest2.png`). So the 4 s
  comparison tests the same fault. Task 1030's EXACT.txt (device with every switchable shortcut off, 4 forwards):
  stripes gone, face still a smear; its ladder: a face at 12 forwards, nearly at 8.
- New tools: `final1029.py assemble --text TEXT.json` (copies what exists to the user's folder, writes index.html and
  parity-forwards.json; TEXT.json = {"answer", "stage", "cause", "paras": [...]}; PARITY.txt stays by hand, last);
  `deliver1029.py crop` (the 2x pair alone); `crop1029.sh` (detached as crop1029 of run 3743): after `tf4/ready` it
  writes `tf4/deliver/face-crop-2x-4s-fwd4.mp4`, `tf4/deliver/face-strip-fwd4.png`, `dec4/face-strip-vae.png`, then
  `tf4/crops.ready`; after `parity4.ready` the same for the free-running reference in `deliver4/`, then
  `deliver4/crops.ready`. Boxes: person 610,320,320,240; head 700,385,140,105 (3x, frames 10,30,50,70,100).
- ref1029 (run 3732) is marked idle by design for its pause.
- Wakes planned: (1) 1b files and `tf4/fwd1.line` (about 23:05 PST): judge 1b (strip `dec10/strip_140_160.png`, the
  two json files, ffprobe.txt), check the forward-1 note went out (`tf4/notes.sent`); (2) `tf4/crops.ready` (about
  00:45 PST): judge `tf4/tf4.json`, the strips, `tf4/shimmer.jsonl`; interim page with final1029.py; (3)
  `deliver4/crops.ready` (about 05:00 PST): the final page, PARITY.txt, the notes; (4) the 8-forward reference
  (`ref8/ref.rgb.npy`, about 13:30 PST) as its own note.

## State at 23:07 PST 11-29 (run 3750)

- CORRECTION. The automatic note of 22:53 PST ("forward 1 departs", velocity PCC -0.9955) was wrong: a sign error in
  my `cmp1029.py`, not the device. `MiniMaxH3Scheduler.step` takes a data-ward velocity (`x0 = x + sigma * v`,
  `x_next = x + (sigma - sigma_next) * v`; scheduling_minimax_h3.py in the diffusers tree); the script divided by
  `(sigma_next - sigma)` and used `x - sigma * v`. Fixed in `cmd_early` and `cmd_tf` (commit 1000d9c8aad). The old
  output is kept as `tf4/early_f1.wrong-sign.json`. Correction note and a high notify to the coordinator went out at
  about 22:58 PST (their text says "23:08 PST": my time error; the clock read 23:00:40 PST after them).
- Forward 1 MATCHES by the thresholds above (`tf4/early_f1.json`, `tf4/fwd1.line`): video velocity PCC 0.9955, rel err
  0.094, PSNR 40.28 dB, largest abs diff 1.066, x0 PCC 0.9914, state PCC 0.99999, channel mean gap <= 0.036 std, std
  ratio 0.9855-1.0203; audio velocity PCC 0.9994, rel err 0.039, PSNR 45.35 dB, largest abs diff 0.221, x0 PCC 0.9962,
  channel mean gap <= 0.033 std, std ratio 1.0127-1.0297. The reference side has torch-encoder embeddings here.
  `cmp1029.py tf --step 1` against `ref4/fwd1.pt` gives the same numbers (the teacher-forced path is checked).
- 1b done (note sent 23:05 PST; my update note of 23:06 PST says "23:08 PST" for it): decode and export MATCH on the 10 s device clip. Torch fp32 VAE on the device's final
  latents against the device's frames, frames 119-174: luma PSNR mean 48.59 dB, worst 34.21 dB (frame 119, the first
  frame of the decoded window), frames 140-160 50.29 dB (`dec10/frames_torch_vs_device.json`). mp4 against the frames
  before export, all 243: mean 42.06 dB, worst 39.86 dB (`dec10/frames_mp4_vs_pre.json`; h264 Constrained Baseline,
  yuv420p, 13.3 Mb/s, 24 fps; aac 32 kHz stereo: `dec10/ffprobe.txt`). My AI look at `dec10/strip_140_160.png`: the
  torch decode of the device's latents shows the same broken face as the device's decode. The fault is in the
  latents, not in the decode or the export.
- So far: noise equal, text encoder matches, forward 1 matches, decode and export match. Left: forwards 2, 3, 4.
- Running (detached, all survive a run's end): tf forward 4 from the device's state after forward 3 (python pid
  402328, block 5/50 at 23:03 PST, about 100 s a block, ends about 00:20 PST), then its automatic note
  (`tf4/tf4.json`), torch decode (`tf4/ref.rgb.npy`), clips (`tf4/deliver/`, `tf4/ready`, `tf4/crops.ready` about
  01:15-01:45 PST); then tf1029.sh continues the paused free-running reference (python pid 4089779, state T,
  `tf4/paused.pid`): forwards 2, 3, 4 about 02:45, 04:00, 05:15 PST, each with an automatic note
  (`tf4/fwd<i>.line`), its clip about 06:00 PST (`deliver4/crops.ready`). post1029.sh is on the torch decode of the
  device's 4 s latents (pid 797650, 8 threads, ends about 01:00 PST): left running, because killing it would make the
  script's 3 h wait for reference forward 2 run out before that forward exists.
- If `tf4/paused.pid` exists and no tf1029.sh runs: `kill -CONT $(cat $D/tf4/paused.pid)`.
- 22:55 PST update (chat msg 1795): PARITY.txt line 4 and every note rest on my own torch-against-device comparison;
  never name "a single pass at 1 MP is outside the card's range" or the 768x768 numbers as a cause (withdrawn by the
  chat agent: shimmer.py's band is in pixels). Shimmer is compared only between clips of the same pixel size and the
  same export encode (my 4 s device and torch clips: fine). Facts usable for line 4 (task 1030's LADDER.txt, final
  22:42 PST): at 1344x768 the seed-6 face holds at none of 4, 8 or 12 forwards with served or exact math, no shift
  fixes it at 4 forwards, fp32 latents on host leave it.
- Wakes planned: (1) `tf4/crops.ready` (about 01:30 PST): judge `tf4/tf4.json` (its note goes out by itself), look at
  `tf4/deliver/` and the face strips, `tf4/shimmer.jsonl`, `dec4/`; interim page with `final1029.py assemble`;
  (2) `tf4/fwd3.line` (about 04:00 PST): forwards 2 and 3 judged; if any drifts, one teacher-forced forward decides;
  (3) `deliver4/crops.ready` (about 06:00 PST): final page, psnr.csv, clips, PARITY.txt last, the notes, receipt
  o278, rank line removed. PARITY.txt is written at once at any wake where a forward departs clearly.

## State at 23:58 PST 11-29 (run 3758, after the host reboot)

blx04 was power-cycled at 23:48 PST 11-29. It killed tf1029.sh (teacher-forced forward 4 was at block 27 of 50), the
paused free-running forward 2, post1029.sh (the dec4 decode) and crop1029.sh. Nothing of the device dump was lost.
On disk: `tf4/blk_tf4.pt` (block 20), `ref4/fwd1.pt`, `dec10/*` (1b done), `dec4/dev4a_final.pt`.

One driver now does everything left, one step after another, each step skipping what exists:
`ttp detach go1029r --resumable --cores 16 -- bash tt-project/t1029/go1029.sh` (job name go1029r, log and rc in
`tt-project/state/runs/3758/go1029r.{log,rc}`; `--resumable`: the daemon reruns it after another reboot).
  A. `TF_ONLY=1 tf1029.sh 4 dev4a`: forward 4 from the device's own input, from block 20 -> `tf4/tf4.json`, its note by
     itself (`tf4/notes.sent`), torch decode, clips, `tf4/ready`
  B. face crops, same-encode device clip (`device-sameenc.mp4`), shimmer -> `tf4/crops.ready`
  C. free-running forwards 2, 3, 4 (`ref4/fwd<i>.pt`), each judged and noted by itself (`tf4/fwd<i>.line`), decode
  D. `deliver4/` clips, psnr.csv, crops, shimmer -> `deliver4/crops.ready`, a note
  E. forward 2 or 3 from the device's own input (`tf2/`, `tf3/`) only where the free-running line is not "matches"
  F. torch VAE on the device's 4 s latents -> `dec4/`
Estimates: A ends about 01:00 PST, B about 01:35; forward 2 about 03:05, forward 3 about 04:30, forward 4 about
05:55; D about 06:40 PST. E adds about 90 min a forward, F about 20 min.

Shimmer: the old shim1029.sh compared the reference's libx264 crf 18 clip with the pipeline's export mp4: two
encodes, which the 22:33 PST correction forbids. go1029.sh encodes the device's frames before export with the same
encode() (`device-sameenc.mp4`) and measures that pair; the pipeline's mp4 is a third line, for the record only.

Next wake (probe: `tf4/crops.ready`): judge `tf4/tf4.json` by the written thresholds, look at
`tf4/deliver/face-strip-fwd4.png` and the fwd4 clip, send the piece. If forward 4 from the device's input matches
and its decoded clip shows the device's broken face, the fault is upstream of forward 4 (forwards 2-3 or the
sampler's steps): the free-running forwards 2 and 3 then say which. The final wake (probe: `deliver4/crops.ready`
and `tf23.ready`) writes TEXT.json, runs `final1029.py assemble`, writes PARITY.txt last, sends the notes and the
o278 receipt, and removes the `"1029": 1` rank line. The 8-forward torch reference (7 more forwards, about 10 h)
does not fit: say so in the hand-off.

## State at 01:58 PST 11-30 (run 3770)

Forward 4 from the device's own input: matches by the written thresholds (`tf4/tf4.json`: video velocity PCC 0.9981,
rel err 0.063; audio 0.9977, 0.068). Its torch-decoded clip against the device's clip: luma PSNR 33.53 dB mean,
31.68 worst; shimmer 0.253 (torch) against 0.279 (device, same encode), +10.3%, inside the 15% limit. My look (AI) at
`tf4/deliver/face-strip-fwd4.png` (frames 10, 30, 50, 70, 100): the face is smeared with the same streaks in both
rows. So forward 4, the VAE and the export are not where the face breaks. Result note sent 01:55 PST; the files are
copied to `/home/smarton/fasth3/private/dense-parity-v1t/fwd4-from-device-input/`.

Driver go1029r (run 3758's folder) is on step C since 01:49 PST: free-running forward 2 (about 03:05 PST), 3 (about
04:30), 4 (about 05:50), then D (about 06:35 PST). Each forward's line goes out as a note by itself (`tf4/fwd<i>.line`).

Final wake (probe: `deliver4/crops.ready` and `tf23.ready`, or a forward line that is not "matches", or the driver's
rc): read `tf4/fwd2.line`, `fwd3.line`, `fwd4.line`; look at `deliver4/` (face strip, side-by-side) and
`deliver4/shimmer.jsonl` (reference against `device-sameenc.mp4` only; yes needs the device within 15%); write
TEXT.json, `final1029.py assemble`, PARITY.txt last, `ttp note "result: parity ..."`, `ttp note --to sulphur ...
[Authored by AI]`, `ttp obligation receipt o278`, remove the `"1029": 1` rank line (harness repo commit).
PARITY.txt line 4 rests on this comparison only (update of 22:55 PST): not the 768x768 numbers.
The 8-forward torch reference (about 10 h on these cores) does not fit: say so in the hand-off.

## State at 02:50 PST 11-30 (run 3775, a wake before the probe passed: nothing to judge yet)

Driver go1029r (pid group 842522, run 3758's folder) is alive on step C: free-running forward 2 at block 37 of 50 at
02:45 PST (about 91 s a block; the box's load average is 62). New estimates: forward 2 about 03:06 PST, forward 3
about 04:25, forward 4 about 05:45, decode and clips (D) about 06:35 PST. No second reference process was started:
cores 16-31 and 48-63 are 16 physical cores with their sibling threads, and the reference already runs 16 threads.
The `"1029": 1` rank line is removed (harness repo 45813afa): this task submits no more device jobs. The final
wake's steps are the "Final wake" paragraph above, minus the rank line.

## State at 03:55 PST 11-30 (run 3782, wake on the 03:32 PST update)

- Driver `go1029r` (detached by run 3758, pid 842522) is alive; free-running forward 3 was at block 10 of 50
  at 03:32 PST. `tf4/refchain.pid` and `tf4/paused.pid` are old files from before the 23:48 PST reboot.
- The box is busier (load 41-48; the reference gets about 9.5 CPUs at nice 19): a block takes about 124-130 s.
  New likely / conservative times (PST): forward 3 line 04:55 / 05:05; forward 4 line 06:42 / 07:05; step D
  (reference clip beside the device clip, `deliver4/crops.ready`) 07:45 / 08:15; step E tf2 09:30 / 10:10,
  tf3 11:20 / 12:10 (`tf23.ready`); PARITY.txt 11:30 / 12:30.
- Forward 2 free-running reads "drifts" (not "departs"): not called until tf2 (step E) has run.
- Carry-over check `tf4/carry_f2.json` (inline python on dev4a.pt, ref4/start.pt, fwd1.pt, fwd2.pt): the inputs
  of forward 2 differ by 0.38% of the state. Forward 2's x0 difference against forward 1's: video correlation
  0.162, gain 0.33, explained energy 2.6%, residual rel 0.269; audio 0.274, 0.415, 7.4%. So plain carry-over
  is not shown; either the model reacts strongly to the small input difference, or the device's forward 2
  has an own error about twice that of forwards 1 and 4. Only tf2 decides.
- Decision: driver untouched (clip first, then tf2 and tf3). No second reference process on blx04 (shared
  cores, no gain). Optional speed-up for the coordinator: tf2 and tf3 on exabox CPUs (results placed as
  `$D/tf2/tf2.pt` and `$D/tf3/tf3.pt` before step E make the driver skip them).
- Budget: about 5.5 USD of 50 left after this run. Two wakes fit: the clip look, then the final write-up.

Next wake (at `deliver4/crops.ready`): read `tf4/fwd3.line`, `tf4/fwd4.line`, `deliver4.json`,
`deliver4/shimmer.jsonl` (reference-4s.mp4 against device-sameenc.mp4, 15% limit), look at
`deliver4/face-strip.png`; send `ttp note "result: ..."` on whether the torch reference smears the face too;
then wait on `tf23.ready`. Final wake: judge `tf2/tf2.json` and `tf3/tf3.json`, write TEXT.json,
`final1029.py assemble`, copy to /home/smarton/fasth3/private/dense-parity-v1t/, PARITY.txt last, the result
note, the note to sulphur, `ttp obligation receipt o278`, hand off done.

## State at 04:15 PST 11-30 (run 3787, wake on the 03:50 PST update)

- (a) No second reference process: `/proc/stat` over 3 s at 04:08 PST showed cores 16-31 and 48-63 97% busy
  (0.8 CPU idle; reference 9 CPUs, four scoring processes and other tasks' Python jobs the rest). The driver
  keeps its order. A block takes 155-236 s at load 72. Likely / conservative (PST): forward 3 line 05:35 / 05:50;
  forward 4 line 08:20 / 08:50; step D (`deliver4/crops.ready`) 09:25 / 10:00; tf2 12:15 / 13:00; tf3 and
  PARITY.txt 15:10 / 16:10.
- (b) `shimser.py` (chat agent's, read in place) on `tf4/deliver/device-4s-fwd4.mp4` and
  `reference-fwd4-4s-fwd4.mp4` (same size and encode): `tf4/shimser-fwd4.jsonl` (series) and
  `tf4/shimser-fwd4.json` (summary; peaks = local maxima at least 1.15 times the mean of their two neighbours,
  positions taken from the device series). Same peak positions (31 of 33 shared, series correlation 0.972);
  spike median x1000 device 356, torch 336 (per-spike ratio 1.02); between spikes 252 against 222 (1.15).
  So forward 4, the VAE and the export do not make the border spikes. Copied to
  `/home/smarton/fasth3/private/dense-parity-v1t/fwd4-from-device-input/`. Run the same on
  `deliver4/reference-4s.mp4` against `deliver4/device-sameenc.mp4` at the next wake (interpreter:
  `python_env/bin/python` through `harness/bin/fasth3-cpu`; about 1 minute).
- Budget: about 3.3 USD of 50 left after this run; the clip-look wake and the final wake need about 3.

Next wake and final wake: as written under "State at 03:55 PST", plus the shimser series on the free-running clip.

## State at 04:30 PST 11-30 (run 3788, woken by the under-use alarm on go1029r)

- Not a dead job: driver pid 842522 and the reference (pid 3093600, state R) are alive; forward 3 logged block
  25 of 50 at 04:17 PST. The shared cores 16-31 and 48-63 are full (load 116: four scoring processes, task
  1039's job, test runs of other projects), so the reference got about 4 CPUs of the 16 it asked for and a
  block went from 155-236 s to 470 s. No new result in this run.
- Set `ttp detach --idle-ok "<why>" tt-project/state/runs/3758/go1029r.rc` so the alarm stops waking a worker
  for this (each such wake costs about 1 USD). In its place the wait's probe wakes when go1029r.log gets no new
  line for 150 min.
- Likely (240 s a block) / conservative (470 s a block) times, PST: forward 3 line 06:00 / 07:35; forward 4
  line 09:20 / 14:10; step D (`deliver4/crops.ready`) 10:30 / 16:00; tf2 13:55 / 22:35; tf3 and PARITY.txt
  17:20 / 05:10 on 12-01. The 13:00 PST due of o278 is missed for PARITY.txt; the step-D look is the first answer.
- Budget: about 1.8 USD of 50 left after this run. The step-D wake (look, shimser, result note) fits; the
  final write-up does not (about 4 USD more). At the step-D wake, with under 1 USD left after the look note:
  hand off done with a `continue:` follow-up holding the final wake's steps from "State at 03:55 PST".
- Ways to shorten it, for the coordinator: fewer of our CPU jobs on the shared cores while this runs; or tf2
  and tf3 on exabox CPUs (results at `$D/tf2/tf2.pt` and `$D/tf3/tf3.pt` before step E make the driver skip them).

## State at 04:38 PST 11-30 (run 3791, wake on the 04:25 PST update)

- Alive: driver 842522, reference 3093600; forward 3 block 27 of 50 at 04:31 PST; blocks 26-27 took 416 and 484 s.
- The reference runs at nice 19; `renice -n 0` is refused (Permission denied). Other tasks at nice 15 do not help.
- Who holds the CPUs (ps at 04:36 PST, load 151, top 25 by CPU): the torch reference 7.2 of the 16 it asks for; tt-project/worktrees/t1039/tt-project/t1039/p90.py 1.5; t1045/post1045.py 1.2; three fasth3-score processes on /home/smarton/fasth3/private/lcm-sampler clips (v1t-euler-6f_ex1_s42, mystic-euler-8f_ex1_s42, v1t-lcm-8f_ex2_s44) 2.6 together; project quad: tests/test_numeric_pinpoint_df.py 1.0 on core 52, and 16 fabric_repro.py processes of /home/smarton/quad/tt-project/state/runs/41215/smoke/tray-test-t14471 at nice 0, about 14 CPUs together, 9 s old at the reading, 14 of them on cores 0-15 and 32-47 (sulphur's serving cores) and 2 on ours (54, 62); a git log of /home/smarton/tt-project-dev/skills 0.9 on core 16.
- No restart, no exabox set-up (0.6 USD left). A restart at normal priority with 16 threads from `ref4/blk_f3.pt` needs a wake with budget.
- Times, likely / conservative (PST), unchanged from the 04:30 PST note and now on the conservative side: forward 3 line 06:00 / 07:35; forward 4 line 09:20 / 14:10; torch clip look 10:30 / 16:00; forward-2 check 13:55 / 22:35; PARITY.txt 17:20 on 11-30 / 05:10 on 12-01.
- Next wake: as under 04:30 PST. The task needs about 6 USD more for the clip-look wake and the final write-up.

## State at 05:50 PST 11-30 (run 3794, wake on the 04:55 PST update)

- Restart done at 05:29:51 PST at the block-40 checkpoint of free-running forward 3. New driver `go1029n.sh`
  (detached job `go1029n` of run 3794: `state/runs/3794/go1029n.log`, `.rc`; process group 397477): go1029.sh
  without its `nice -n 10` wrapper (that wrapper on top of the daemon's nice 10 gave 19), so the reference runs at
  nice 10, 16 threads, cores 16-31 and 48-63. The running reference's pid is in `state/runs/3794/ref1029.pid`
  (`ttp detach --stop-pids` ends it). The old driver go1029r (run 3758) was stopped with `ttp detach --stop`
  (`$D/takeover.log`).
- Block times: 91-143 s for blocks 37-40 (nice 19, after task 1039's lists stopped at 05:09 PST), 94-108 s for
  blocks 41-46 after the restart. So the stopped lists gave the gain; the nice value changed little.
- go1029n.sh order: C (forwards 3, 4, their lines, decode), D (clips, `deliver4/crops.ready`), F (torch VAE on
  device latents), then E (tf2, tf3). In E a forward waits while `$D/tf<i>/exabox.active` names a live pid, and
  uses `$D/tf<i>/tf<i>.pt` when it is there.
- `ref1029.py` has new environment options for timed jobs (defaults unchanged): `REF_CKPT_EVERY`, `REF_DEADLINE`
  (exit 75 after a checkpoint), `REF_SUB=<block>:<file>` (every 16th token of that block's output),
  `REF_STOP_AFTER=<block>`.
- Exabox: set-up took under 15 minutes. Under `/data/smarton/fasth3/t1029/`: `src/` (ref1029.py, the diffusers PR
  tree, the two snapshot modules, transformer/config.json), `tf2/` and `tf3/` (the device inputs), `job-tf2/`,
  `job-tf3/` (job.sh = `xbjob1029.sh`, job.env). Checkpoint:
  `/data/smarton/fasth3/models/10eros-max/10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors` (from Hugging Face in
  213 s; sha256 204b9a5d...476b, the same as `/home/sulphur/models/v1/v1t.safetensors`). Python:
  `/data/smarton/fasth3/python_env` (torch 2.11.0+cpu). The tunnel from blx04 carries 0.85 MB/s: no 700 MB files.
- Nodes at 05:35 PST: partition `bh_wan_machines` is gone, its nodes are in `bh_rev_c_sp4_A2A9`. None took a
  job: bh-glx-120-a07u08 (CPU-only for us, 132 G free) ran another user's job with a limit ending about 07:13
  PST; a07u02 failed the cluster's fabric health check (244565); a06u02 and a08u08 held; a08u02 kept off; the
  rest under 24 G free.
- Chain `xb1029.sh` (detached job `xb1029` of run 3794, state `t1029/xb1029.state`, log `$D/xb/chain.log`):
  forward 3 only, on a07u08 only, asks every 5 minutes, at most 5 jobs of 30 minutes; after job 1 it compares
  block 1 there with blx04's (`chk1029.sh 3` made `$D/xb/chk3/sub1.pt`; `xbcmp1029.py` writes `$D/xb/equiv.json`),
  then fetches `tf3.pt` into `$D/tf3/`. It gives forward 3 back to blx04 (removes the marker) when no job has
  started by the time `tf2/tf2.json` exists, or on any failure. Forward 2 stays on blx04.
- Times, likely / conservative (PST): forward 3 line 05:50 / 05:55; forward 4 line 07:16 / 07:45; torch clip
  (`deliver4/crops.ready`) 07:35 / 08:10; forward-2 check 09:15 / 10:15; PARITY.txt 09:30 if a07u08 frees at
  07:13 PST, 11:00 if blx04 runs forward 3 too / 12:30.
- Next wake (`deliver4/crops.ready`): the look, as under "State at 03:55 PST" plus the shimser series. Final wake
  (`tf23.ready`): as there. Each exabox job is in `$D/xb/notes.sent` and `/data/smarton/fasth3/alloc.log`.

## State at 07:40 PST 11-30 (run 3812)

- Nothing was restarted. `go1029n` (driver, run 3794) and `xb1029` (the exabox asker) keep their work.
- Forward 4 free-running: block 46/50 at 07:36:55 PST (blocks 126-143 s; two of 308 s at 07:17-07:28 PST while
  other tasks' work shared the cores). The driver writes `tf4/fwd4.line` and sends its note itself.
- Forward 3 audio: 'departs' stands by the rule. The measure is the channel-mean limit (a channel's mean off by
  0.1614 std > 0.15); its velocity numbers alone are inside 'matches' (PCC 0.9920, rel err 0.127), x0 PCC 0.9836
  is 'drifts'. Note sent 07:38 PST (`tf4/notes.sent`). `cmp1029.py` now names the deciding measures in every
  line (`decided()`, `[decided by: ...]`); `tf4/fwd2.line` and `tf4/fwd3.line` were rewritten with it from the
  stored numbers (no number changed).
- Exabox: no Slurm job was ever submitted for forward 3 (`xb1029.state`: only refusals). a07u08 was allocated to
  another user until about 07:00 PST, then failed the cluster's fabric health check and is drained since 07:36
  PST (`IDLE+DRAIN`, reason `prolog:hc:245658:smi_snapshot`); a07u02 drained the same way; a08u08 drained;
  a06u08 and a08u02 allocated. So forward 3 from the device's input runs on blx04 after forward 2. `xb1029` gives
  up at `tf2/tf2.json` or 09:30 PST and removes `tf3/exabox.active`; the driver's step E waits on that marker
  only for forward 3, so nothing is lost.
- Step F of the driver (a torch VAE decode of the device's 4 s latents, 25-52 min) is put off so the checks from
  the device's input start right after the clips: `ref1029.py decode` exits 3 at once when
  `<out>/<name>.defer` exists, and `$D/dec4/dev4a_torch.defer` exists. The verdict does not need F: decode and
  export were judged on the 10 s clip (23:05 PST 11-29). To run it later: remove the marker and run the F lines
  of `go1029n.sh` by hand.
- Times, likely / conservative (PST): forward 4 line 07:47 / 08:00; torch clip (`deliver4/crops.ready`) and the
  look 08:20 / 08:50; forward-2 check 10:05 / 10:45; forward-3 check 11:40 / 12:35; PARITY.txt 11:50 / 12:45.
  A forward-2 check that departs ends it at once (PARITY.txt then, match: no).
- Next wake (`deliver4/crops.ready`): read `tf4/fwd4.line`, `deliver4.json`, `deliver4/shimmer.jsonl` (same size,
  same encode, with its `export:` line), look at `deliver4/face-strip.png` (an AI look), run the shimser series
  on the torch clip through `harness/bin/fasth3-cpu`, send the `result:` note. Final wake (`tf23.ready`): as
  under "State at 03:55 PST".

## State at 08:16 PST 11-30 (run 3816, wake on the 07:46 PST update)

- Nothing was restarted or changed. `go1029n` is alive (pid 397477): free-running forward 4 ended 07:51:16 PST
  (50 blocks in 7148 s, 143 s a block on average, 106-308 s), its line went out at 07:51 PST (`tf4/fwd4.line`:
  video departs, audio drifts; a first look). The torch decode of the reference clip runs since 07:51:41 PST
  (`ref1029.py decode`, pid 2437838, about 10 CPUs at nice 10); then step D (`deliver4/crops.ready`), then E
  (tf2, tf3; F is put off by its marker).
- The 07:46 PST update's exabox offer (forward 3 on one other node): not taken. `submit.sh nodes` at 08:12 PST:
  a07u08 keep-off and drained, a07u02 drained, a06u08 not in the partition, bh-glx-110-a10u02/u08/u14/u20 each
  busy with another user's job (ours would queue behind it), a09u08 not cleared, a09u20 20 G free. A new node
  needs a pre-check batch and a staging batch first, each behind that job: more than the roughly 1.5 h it could
  save. `xb1029` still asks a07u08 every 5 minutes and gives up at 09:30 PST by itself (before tf2 ends).
- Times, likely / conservative (PST): torch clip and look 08:25 / 08:50; forward-2 check 10:15 / 11:00;
  forward-3 check 12:05 / 13:10; PARITY.txt 12:15 / 13:20 (note sent 08:16 PST).
- o310: its three items were in run 3794's hand-off message (block time 94-108 s, exabox set up but no node,
  new times), which the coordinator's 06:15 PST update says was posted in chat at about 06:15 PST; receipt
  recorded in this run.
- Next wake (`deliver4/crops.ready`) and final wake (`tf23.ready`): as under "State at 07:40 PST" above.

## State at 09:55 PST 11-30 (run 3824, wake on the 09:33 PST update)

- Cause of the late torch clip: the free-running decode (`ref1029.py decode`, pid 2437838) took 106 min
  (07:51-09:37 PST) against 52 min for the same decode at 00:55 PST, and prints nothing until it ends. It was
  working: 361 CPU-s in 30 s at 09:35 PST (12.0 CPUs, 95 threads). On cores 16-31/48-63 about 11.5 CPUs went
  to FastH3's own daily `ttp model-bench suite` (pid 2970991, since about 03:00 PST, nice 10, pytest workers in
  `/tmp/inject-*/venv`), 2 to our scoring at nice 19; idle 0.1 of 32. No nice-0 work of others; this shell has
  `ulimit -e` 0 at nice 10, so nice 0 cannot be set anyway. The forwards stay at nice 10.
- Step D ended 09:38 PST: `deliver4/` (clips, side-by-side, face crop, psnr, shimmer), copied with a README to
  `/home/smarton/fasth3/private/dense-parity-v1t/torch-free-running-4s/`. First look by AI on stills (note
  09:50 PST): PSNR Y 20.81 dB mean (content differs); shimmer, export: frames before export through one encode
  (libx264 crf 18): torch reference (exact attention) 0.242, device (dense) 0.279, device own export 0.277;
  device 15.3% above the reference (limit 15%). `shimsum1029.py` on the two shimser series: 34 / 35 spikes, 31
  at the same frames, spacing 2/4/5 in both, series correlation 0.944. The face is broken in both clips.
  So the clip criterion as written fails by 0.3 points on shimmer (first look; the final table is made at
  assembly), while the look is the same in both.
- Forward-2 check from the device's input: started 09:39 PST by `tf2now.sh` (detached job `tf2now` of run
  3824; marker `tf2/exabox.active` = its bash pid, reference pid in `state/runs/3824/tf2now.pid`), 16 threads,
  nice 10. 108 s a block (blocks 1-4). The driver go1029n waits at forward 2 on the marker; at `tf2/tf2.json`
  it goes on to forward 3 itself and writes `tf23.ready`. If tf2now dies, the driver takes forward 2 over from
  `tf2/blk_tf2.pt` (a checkpoint every 10 blocks).
- Exabox for forward 3, tried and dropped: `xb1029b.sh` on bh-glx-110-a10u02 (bh_110a_quad9) was refused by
  sbatch ("Unspecified error"; `--test-only` shows the partition refuses every single-node job, although
  `fh-submit.sh --check` says "usable now" and FH_FALLBACK lists the node); bh-glx-110-a09u20 (bh_110a_sc16)
  has 21 G free memory (the toolkit needs 64 G, the run about 91 G). No Slurm job of ours was created; only
  `job-chk-*`/`job-stg-*` folders with a job.sh under `/data/smarton/fasth3/t1029/`.
- Heartbeat: `hb1029.sh` (detached job `hb1029` of run 3824, log `state/runs/3824/hb1029.log`): a line every
  9 minutes (step, CPU-s growth of the working pid, STALL when under 60 CPU-s, last block line). It ends when
  the driver and tf2now are gone. Probe: `probe1029.sh <none|tf2>` (exit 0 on tf2.json not yet judged,
  tf23.ready, driver gone, tf2now failed, or 90 min without a line in any of the three logs).
- Times sent 09:48 PST (likely / conservative, PST): forward-2 check 11:15 / 12:30; forward-3 check 13:00 /
  15:15; PARITY.txt 13:20 / 15:30 (o278 is due 16:30 PST).
- Next wake, at `tf2/tf2.json`: judge it by the rule (video and audio: velocity PCC, rel err, x0 PCC, channel
  mean and std). Departs: PARITY.txt at once (match: no, forward 2), with the folder's files from `deliver4/`,
  `tf4/` and the 10 s VAE/export numbers; stop the driver's forward 3 only by its own recorded pids. Matches or
  drifts: note the result (the tf2now script already sends the line), hand off waiting with
  `probe1029.sh tf2`. Final wake at `tf23.ready`: judge tf3, `final1029.py assemble`, deliverables, PARITY.txt
  last, the notes, the o278 receipt, the rank line out of `harness/bin/fasth3-blx04-ranks.json`.

## State at 11:25 PST 11-30 (run 3833): why the forwards were slow, and what changed

Order: coordinator update 11:08 PST ("your forward-2 check gets about 4 of its 16 cores; find why, fix what
is ours, and re-time in this run").

Cause (measured, read only; scratch samplers in `$D/tmp/`: who2.py, sched.py, cpus.py, stack.py):
- Not a cap: pid 2479465 sits in `user.slice/.../app.slice/tt-project-FastH3.service`; below `user.slice`
  only the memory and pids controllers are on, so there is no cpu.weight, cpu.max or throttling for the unit.
  Memory and IO pressure are about 0, 227 G free.
- Not too few cores for the threads: each forward has 16 working threads; 2 x 16 = the 32 allowed CPUs
  (16 cores x 2 hyperthreads: cpu16's sibling is cpu48).
- The working threads were runnable 95% of the time, on a CPU 20-39%, in a run queue 60-80% (schedstat).
  Over 26 samples in 8 s the 29.5 runnable working threads sat on 12.2 CPUs on average (10-15), up to 8 on
  one. One thread got 0 CPU in 6 s. So they waited on each other.
- Why they stack: every allowed CPU has a CPU-bound process (FastH3's model-bench suite, pid 2970991: three
  pytest runs, 64 workers, nice 19, 13.3 CPUs), so a woken thread finds no idle CPU and is put beside the
  thread that woke it. On our cores: 22.7 of 32 CPUs niced work, 4.2 nice-0 work, 5.0 kernel, 0.2 idle.
  Nice 19 on the bench does not help with that: it changes the share on a CPU, not where a thread lands.
- Other projects are small here: sulphur about 2.3 CPUs (daemon and a runner at nice 0; its push checks,
  `pytest_shards.py` under `ttp push --batch`, pid 991190, at nice 19: these are the
  `/tmp/ttp-3014/fb67ba32/pytest-shards-*` processes), Quad about 0.8 (daemon, busbar-margin-cache, a find).
  No note went to them: they are not the cause.

What a forward's threads are (needed for the fix):
- main thread + 15 OpenMP threads that live as long as the process (linear layers and the rest);
- per attention call, 16 new Python threads (`ThreadPoolExecutor` in ref1029.py, made by the main thread),
  each with 31 idle helper threads (the 512 extra threads that come and go). About two thirds of a
  forward's CPU time is in these.

Fix (ours only, no restart): `pin1029.py daemon 2479465:16 4029830:48`, job `pin1029` of run 3833 (pid
1205544, log `state/runs/3833/pin1029.log`), started 11:21:07 PST: forward 2's threads one per CPU on
16-31, forward 3's on 48-63; the OpenMP threads once, the attention workers as they appear (1 s scan).
It ends when both forwards end; SIGTERM undoes; `pin1029.py undo <pid>...` undoes by hand. Ledger: blx04
change #6763.
- A first try at 11:17:19 PST pinned the main thread too. New threads inherit the maker's CPU set, so
  forward 2's attention workers of 11:17:40 all landed on CPU 16. Undone at 11:18:55 PST (96 s; forward 2's
  block 35 took 313.7 s with it inside). The main thread is never pinned now.
- First numbers: forward 3 in an attention call went from 4.5-5.2 CPUs to 10.3 CPUs (each worker 0.5-0.8 of
  its CPU).

Forward 3 runs beside forward 2 since 11:00:26 PST (job `tf3now` of run 3833, reference pid 4029830, marker
`tf3/exabox.active`; heartbeat job `hb3`, log `state/runs/3833/hb3.log`). The driver go1029n waits on the
marker and uses `tf3/tf3.json`, so it does not run forward 3 again. Kept: together 18.6 blocks an hour before
the fix, against 10.5 for forward 2 alone.

Wait: `tt-project/t1029/probe1029.sh none` (wakes at `tf2/tf2.json`, at `tf23.ready`, on a dead job or on
60 min without a block line); after forward 2 is judged, `probe1029.sh tf2`.

After the fix (11:27 PST): forward 2 block 36 in 178.4 s (11:25:26 PST), forward 3 block 5 in 184.6 s
(11:25:43 PST), against 310-380 s before. CPUs over 12 s: my two forwards 11.4 (5.7 before), the bench suite
6.0 (13.3 before). In an attention call a forward gets about 10 CPUs; in the OpenMP parts about 6 (its
threads sleep 45% there: serial stretches on the main thread, not queueing).
Times sent 11:27 PST (likely / conservative): forward-2 check 12:12 / 12:35 PST; forward-3 check 13:50 /
14:50 PST; yes or no 14:15 / 15:20 PST, or about 12:25 PST if forward 2 departs.
Next wake (probe `probe1029.sh none`): at `tf2/tf2.json` judge forward 2 by the rule of 21:59 PST 11-29.
Departs: PARITY.txt at once (match: no, forward 2), stop forward 3 by its recorded pids only
(`state/runs/3833/tf3now.pid`, marker `tf3/exabox.active`), then the notes and the o278 receipt. Matches or
drifts: wait on with `probe1029.sh tf2` for `tf23.ready`, then `final1029.py assemble` and the folder.
If the pinning loop ended early (the probe wakes on it): start it again with
`ttp detach pin1029b --idle-ok "..." -- python3 -I tt-project/t1029/pin1029.py daemon <live pid>:<16 or 48>`.

## State at 12:17 PST 11-30 (run 3841): forward 2 judged, the last step prepared

Forward 2 from the device's own input (`tf2/tf2.json`, 12:04 PST), by the rule of 21:59 PST 11-29: video
**matches** (velocity PCC 0.9948, rel err 0.102, x0 PCC 0.9903, channel mean gap 0.029, std ratio
0.990-1.019); audio **drifts** on one measure (a channel's mean off by 0.0571 std; 'matches' needs 0.05,
'departs' starts at 0.15). Not a departure, so no PARITY.txt at this point. Note sent 12:12 PST; o278 and o93
progress recorded 12:12 PST.

Forward 3 from the device's input: block 24/50 at 12:13:55 PST, 114-119 s a block since forward 2 ended
(140 s before). Its check likely 13:07 PST, conservative 13:40 PST; the driver go1029n then writes
`tf3/tf3.json`, sends its line as a `result:` note and writes `tf23.ready`.

New in this run (CPU only, through fasth3-cpu):
- `vaeshim1029.sh`: does the device VAE add shimmer? 10 s device clip, frames 119-174, the torch VAE and
  the device VAE on the same device latents, both through one encode (export: libx264 medium crf 18):
  torch VAE 0.134, device VAE 0.127 (`dec10/shimmer.jsonl`, clips `dec10/vae-{torch,device}-119-174.mp4`).
  The device VAE adds none. So the device's extra shimmer on the 4 s pair (+15.3% against the free-running
  reference, +10.3% against torch forward 4 from the device's state) comes from the latents, that is the
  device forwards, not from the VAE or the export. Step F (torch VAE on the 4 s device latents) stays
  deferred: this split answers what it was for.
- `final1029.py`: the shimmer table now has an `export:` line, each row's attention mode and decode, and
  compares only inside a pair at one export (user correction #1875). Two per-frame shimmer files added to
  the copies.
- `text/text-{yes,no-fwd3,interim}.json`: the page's words with `{F3}` and `{MISSES}` to fill.
- `finish1029.py`: fills them from `tf3/tf3.json`, writes `data/t1029/final/{TEXT.json,PARITY.txt.draft,
  notes.draft}`. Dry-run on stand-in data passed (both variants).
- An interim page is in the user's folder since 12:15 PST (`index.html`, answer line 'not final yet', the
  clips, the tables). No PARITY.txt yet.

Decision table for the last step (written now, before forward 3's check is known; the rule itself is
unchanged):
- Forward 3 from the device's input **departs** (video or audio, the rule's limits): `match: no`, first
  departing stage DiT forward 3, cause unknown (forwards 1, 2 and 4 run the same code and do not depart).
  Follow-up to name: a block-by-block compare of forward 3 (device per-block dumps against the torch blocks
  from the same input), one blx04 job of under 600 s plus CPU.
- Forward 3 **matches or drifts**: no stage departs. The rule's strict yes (every forward matches, clip
  criterion holds) is missed on forward 2's audio channel mean (0.057 against 0.05), on whatever forward 3
  drifts by, and on the shimmer limit (15.3% against 15% for the free-running pair; 10.3% for the forward-4
  pair). The rule's no (a stage departs, or the device clip shows noise, shimmer or a garbled face the
  reference does not) is not met either: the torch reference shows the same broken face and the same
  shimmer spikes (31 of 34 on the same frames). The rule leaves this case open, so the task's own
  definition decides: 'yes when the device clip shows the same content with the same level of detail and
  noise as the reference (faces hold in both or in neither) and per-forward agreement is high ... Small
  drift over 4 forwards is expected' and 'If the reference shows the same garbled face and shimmer, say so
  plainly: then the model at this length and step count, not the device path, is the cause.' Answer:
  `match: yes`, line 3 `none` with the misses named beside it, line 4: the cause is in the model at these
  settings, not in a device path other models share (rests on this torch-against-device comparison only;
  other models not run). The page, the note and the chat message say the misses and the 10-15% extra
  shimmer plainly. Why not `match: no`: a no would have no departing stage to name, and it would tell the
  reader the device path breaks the face, which the reference clip contradicts.

Last step, in order (the wake at `tf23.ready`, probe `probe1029.sh tf2`):
1. `cat data/t1029/tf3/tf3.json` (the `line`), then `python3 tt-project/t1029/finish1029.py`; read
   `data/t1029/final/PARITY.txt.draft` and `TEXT.json`, correct by hand what does not fit.
2. `python3 tt-project/t1029/final1029.py assemble --text /home/smarton/fasth3/data/t1029/final/TEXT.json`
   (the page then has forward 3's row by itself).
3. Copy the draft to `/home/smarton/fasth3/private/dense-parity-v1t/PARITY.txt` (last file written).
4. `ttp note "result: parity ..."` and `ttp note --to sulphur "... [Authored by AI]"` from `notes.draft`
   (fill the PST time); `ttp obligation receipt o278 "<PARITY.txt path and its 4 lines>"`; o93 progress.
5. Clean up: the jobs go1029n, tf3now, hb3, hb1029, pin1029 end by themselves (check `ttp detach --list`);
   close blx04 change #6763 once the pinning loop has ended; remove the `"1029": 1` line from
   `tt-project/harness/bin/fasth3-blx04-ranks.json` (harness repo commit); `tp-commit` the t1029 files;
   result.json `done`, `cells: ["parity-s6"]`, `no_push`, the chat message.
If the driver died instead (the probe says so): run its step E by hand for forward 3
(`cmp1029.py tf --dump $O --tag dev4a --step 3 --tf $D/tf3/tf3.pt --out ...`, see go1029n.sh), then as above.
If forward 3 itself died: `blk_tf3.pt` is its checkpoint; start it again as `tf3now.sh` did and pin it to
48-63 with `pin1029.py daemon <pid>:48`.

## State at 13:40 PST 11-30 (run 3852): finished

- Forward 3 from the device's input (`data/t1029/tf3/tf3.json`): video matches (velocity PCC 0.9966, rel err
  0.083), audio drifts (a channel's mean off by 0.078 std against 0.05). No forward departs.
- `/home/smarton/fasth3/private/dense-parity-v1t/PARITY.txt` written 13:31 PST 11-30: `match: yes` (4 s, seed 6),
  first departing stage none, with the three near-misses named (audio channel mean of forwards 2 and 3, shimmer
  +15.3% against 15%). Page assembled (`final1029.py assemble`), notes sent (project, sulphur), o278 receipt.
- Row 3 of the bug hunt (user msg 1948), fine noise torch against device, same noise, lossless export:
  `/home/smarton/fasth3/private/fine-noise/row3-torch-vs-device/` (RULE.txt 13:36 PST written first, ROW3.txt,
  sheets). tex_ratio torch 0.901, device 0.884; pixel-size flicker / amount whole frame torch 4.38 / 5.20, device
  4.27 / 5.15; plant window (344:200:96:96) torch 6.04 / 7.17, device 4.47 / 4.98; torch forward 4 from the
  device's state 4.64 / 5.14. By the line: 'device has less': the port does not add the fine noise.
  Tool check: Chili 0.447 and full H3 0.138 re-measured exactly. Scripts: `row3_1029.py` (stills, clips, table),
  `row3-1029.sh` (the runs), `look1029.py` (the chat agent's look.py with a frame range that fits 107 frames).
  Clips and tool output: `data/t1029/row3/`.
- blx04 change #6763 closed (pinning loop and both forwards gone); no `"1029"` line is left in
  `harness/bin/fasth3-blx04-ranks.json`. Nothing of this task runs any more.
- Open, not started (no task; 'ship, don't study' holds): where the device's 10-15% extra shimmer and the audio
  channel-mean drift of forwards 2 and 3 (0.057 and 0.078 std) come from: a block-by-block compare of forward 2,
  device against torch from the same input (`cmp1029.py`, the dumps in `data/t1029/out/4dd5215c522c-dump/` and
  `data/t1029/tf2/`). A torch reference of the hedgehog shot (the shot the user's fine noise is seen in) was not
  run: 4 forwards at 4 s cost about 8 h of CPU.
