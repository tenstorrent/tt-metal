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

## State (07:58 PST)

- Done: notes above, acc1895.py and enc1895.py written (not yet run).
- Not done: manifest skeleton, box folder + ledger entry, calibration, RULE file, FIRST note, cohort, rows,
  scorer list, author rig.

## Exact next step

1. `ssh yyz2-d30u08 mkdir /mnt/raid/smarton/fasth3-d30u08/t1895`; ledger entry; copy acc1895.py + enc1895.py.
2. Broker list empty of 1891/1893 timing jobs -> under `ttp lock --cpu yyz2-d30u08`, nice 19: three encodes of
   the control, `acc1895.py hash` on the four mp4s, `acc1895.py single` three times.
3. clipcmp1792 three times on blx04; write RULE.json + RULE.txt in
   /home/smarton/fasth3/data/flash-sol/a-fl-acceptance/, freeze, send sha256 (`FIRST a-fl acceptance:`).
