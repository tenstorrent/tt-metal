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
