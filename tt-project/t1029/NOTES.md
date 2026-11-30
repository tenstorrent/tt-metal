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

## Next steps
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
