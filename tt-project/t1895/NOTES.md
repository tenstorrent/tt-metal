# Task 1895: Flash arm A first + last, FastH3's part of ltx-rt-mac's acceptance protocol

Times in PST (host clock is UTC, PST = UTC - 8). Run 7405 started 07:37 PST 2026-12-14.
No verdict of ours: ltx-rt-mac judges. Nothing lands on ltx-rt (`no_push`).

## Fixed facts

- Protocol: ltx-rt-mac's note 5bcf94692d604a20 (07:04 PST 12-14). Replies go as `ttp note --reply 5bcf94692d604a20`.
- Retained source bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae; staged tree on yyz2-d30u08
  `/mnt/raid/smarton/fasth3-d30u08/t1847/tree-bd5ff4ccf50e`, build `build-a29b7b89691c`, venv `.../venv`.
- Arm A keys: H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=2 H3_SOL_DENSE_LAYERS=2 T1882_EDGE_LAST=2.
  Dense twin D: 6 forwards dense, same noise, same job.
- 1882's kit: tt-project/t1882/box/{drive1882.py (sha256 610210d7...), job1882.sh (bd8406e3...), r1882.sh},
  chain1882.sh, fetch1882.sh. Clip names `<label>-<scene>s-n243-f6-e-s<seed>-d0|d5` (d0 arm, d5 dense, `w` warm).
- Delivered encode: the tree's `export_video_audio_yuv` default = libx264 ultrafast crf 20 yuv420p + AAC stereo
  (no LTX_EXPORT key set by the job or by sulphur's deploy files). Lossless = `frames/<clip>.yuv` + `.audio.npy`.
- Calibration control: `t1882af-served-ex4s-n243-f6-e-s42-d5` on the box under
  `/mnt/raid/smarton/fasth3-d30u08/t1882/out/t1882af-served/` (frames_sha256 6cb321512a8f..., mp4 5017750 bytes).
- ex4 case = serving's ex4 first.jpg + last.jpg, 1215-char 'Generated video:' half (cases1882.json).
- No ffmpeg on yyz2-d30u08 or yyz2-d26u08: the analysis reads .yuv directly and mp4 through PyAV 17.1.0.

## Notes sent

- 07:40-07:44 PST: sulphur 14830a0d90278dd2 (asks two held-out first + last scenes; fallback at 09:00 PST: I
  propose ex3 and ex5 to ltx-rt-mac and sulphur and wait for one yes); reply to ltx-rt-mac 837092f27826e703;
  `EX4:`; `TIME a-fl acceptance:`; `TIME a-fl author refs:` (six renders 75-100 h, first pair about 12-16,
  all six about 12-18 PST; I do not shrink the protocol; ltx-rt-mac gets these hours with the calibration note).

## Design (decided)

- `acc1895.py` (this folder): flicker and pulse on the stored Y plane, masks joint / strict from the lossless
  pair, reused on the delivered encode; pass = mean A-D <= eps and aligned worst window A-D <= eps.
- `box/enc1895.py`: the tree's exporter on kept frames + sound (calibration: three encodes of the control).
- PCC/PSNR "as for dense": tt-project/t1792/clipcmp1792.py; calibration = three runs on identical bytes on
  blx04 through fasth3-cpu.
- Cohort rig: drive1895.py = drive1882.py with the scene regex widened; one scene per job, 5 clips
  (`w..s45-d0, s45-d5, s45-d0, s46-d5, s46-d0`), about 140 s; three jobs through the kit's send.sh.
- Author refs on yyz2-d26u08 in `~/fasth3-t1895` (survey in the run's summary: fl2va_bf16 fetch as
  tt-project/t1841/upd26-1841.sh:23-53, text state as tt-project/t1792/prep1792.sh:47-56 with 243 frames,
  noise via tt-project/t1446/noise1446.py --keyframes 2, launch as tt-project/t1870/CPU-REF-RUN.md:12-13).

## Rig (08:13 PST; built by `python3 -I tt-project/t1895/mk1895.py` from 1882's kit by asserted replacements)

- box/drive1895.py (799b55cc...) = drive1882.py + scene list `ex1..ex6|xa|xb` in the clip-token regex + one
  `# READY1895` mark line. A scene name must not start with w, h or l (the job script strips them).
- box/job1895.sh (32f231e8...) = job1882.sh with `P=$T/t1895`, tasks under t1895, drive1895.py, cases1895.json,
  one scene per job, pictures `$P/frames/<scene>-first.png` / `-last.png` (1344x768 RGB, made by serving's
  `cover_crop`, copied in tt-project/t1205/prep1205.sh:31-47, from the matrix's 1920x1088 jpgs; prompt = text
  after 'Generated video:').
- box/r1895.sh (59eed18f...) = r1882.sh with `K=$T/t1895` + `jobs/<name>.ident` (sha256 of kit files, pictures,
  cases, keys, tree COMMIT) + `jobs/<name>.libs` through box/libs1895.sh (sha256 of every file the job's
  processes map executable, after the warm clip). 1882 recorded no loaded-library hashes.
- box/watch.sh and box/tasks/nvsched-bd5ff4ccf50e-a29b7b89691c.env: unchanged copies.
- Still to write: prep1895.py (pictures + cases1895.json), chain1895.sh (kit send.sh run, no BROKER_BOX_QUIET,
  BROKER_BOX_STATE=/home/smarton/fasth3/data/t1895/broker, label `t1895<scene>-served`, gate = first token),
  fetch1895.sh, MANIFEST.json. Box job folder t1895/ needs job.env (copy of t1882's) before the first send.
- Weights hash list: tt-project/t1446/bean/SHA256SUMS.fl2va_bf16 (not yet re-checked on the box).

## State (08:07 PST)

- Calibration DONE (15:59:20-15:59:46 UTC on yyz2-d30u08 host CPUs, load 12.8-18; box folder
  `/mnt/raid/smarton/fasth3-d30u08/t1895/` with acc1895.py, enc1895.py, cal1895.sh, cal/; ledger entry #10467,
  undo `ssh yyz2-d30u08 rm -r /mnt/raid/smarton/fasth3-d30u08/t1895`, ends 2026-12-21).
  Three encodes of the control are byte-identical to the job's own mp4 (sha256 a69e9fab...), `single` output three
  times sha256 708fe2a3..., clipcmp1792 three times: 350 floats, spread 0. Everything deterministic: every epsilon 0.
  Outputs fetched to `/home/smarton/fasth3/data/flash-sol/a-fl-acceptance/cal/`.
- RULE frozen: `/home/smarton/fasth3/data/flash-sol/a-fl-acceptance/RULE.json` (chmod 444, never rewritten),
  sha256 bb774f6ca2124189afe378adb87fc7c3920637da624831a4ef58a1865ad08887; copy `tt-project/t1895/RULE.json`.
  It pins acc1895.py 9d52c7dc..., clipcmp1792.py 4b7aa55d..., enc1895.py 979b8504..., video.py f063b9bb...:
  do not edit acc1895.py or enc1895.py.
- Sent: reply to ltx-rt-mac efc5634f476216fe (FIRST a-fl acceptance: RULE sha256, epsilons 0, author-render hours,
  "No cohort job goes before the fixture manifest is frozen and its sha256 is with you"); plain `FIRST a-fl
  acceptance:` note.
- Open: sulphur has not answered 14830a0d90278dd2 (two held-out scenes). Fixtures not frozen. Manifest skeleton
  not written. Cohort rig (drive1895.py, job1895.sh, r1895.sh, cases1895.json, chain1895.sh, fetch1895.sh) not
  built. No cohort clip, no rows, no scorer list, no author rig.

## Exact next step

1. Write `MANIFEST.json` skeleton (data folder + copy here): cases ex4 + two held-out (pending), seeds 45/46,
   retained source, driver/job sha256, keys, weights sha256, per-job fields.
2. Build the rig from 1882's kit: driver regex (drive1882.py line 259) widened by the two scene names, job script
   with `P=$T/t1895`, per-scene T1205_FRAME/T1205_END, one scene per job, plan
   `w<sc>s-n243-f6-e-s45-d0,<sc>s-n243-f6-e-s45-d5,<sc>s-n243-f6-e-s45-d0,<sc>s-n243-f6-e-s46-d5,<sc>s-n243-f6-e-s46-d0`.
3. 09:00 PST with no answer from sulphur: propose ex3 + ex5 to ltx-rt-mac (`ttp note --reply 5bcf94692d604a20`)
   and to sulphur, wait for one yes. Then freeze the fixture manifest, send its sha256 to ltx-rt-mac, and only
   then send cohort jobs (device-lint, kit send.sh, behind 1891's and 1893's jobs).
4. Rows: `acc1895.py pair CASE D.yuv A.yuv D.mp4 A.mp4 OUT.json RULE.json` on the box's host CPUs
   (`ttp lock --cpu yyz2-d30u08`, nice 19); background-stability row; scorer list + `LIST a-fl cohort:` note.
5. Hand off by about 09:07 PST (75 % of the run) with result.json.
