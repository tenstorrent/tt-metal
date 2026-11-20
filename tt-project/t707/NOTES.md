# t707: 10Eros H3 LoFi ring matmuls: VBench on 5 seeds, an audio check, then the default decision

Order o80, user #796. Base: #702's A/B (`tt-project/t702/NOTES.md`): flag `MINIMAX_H3_SDPA_MM_FIDELITY` (commit
f54355e39aa on ltx-rt ba46fbe2627, not pushed, default HiFi2). LoFi is 15.8% faster per step, and its clips are a
different sample from HiFi2's (PSNR 14-24 dB, audio PCC 0.14-0.70 on seeds 0-2), so quality is judged here on 5 seeds
with VBench, an audio metric and stills. No default changes in this task; no push (measurement and notes only).

## Design

- Seeds 3 and 4, both arms: `run707.sh <hifi2|lofi>` on blx06 through its broker (preemptable, -t 600, budget 540 s).
  It is run702.sh with `T702_SEEDS=3,4` and its own output folder `~/fasth3/data/t707/out_<arm>` (run702.sh wipes
  `data/t702/out_<arm>`, which holds seeds 0-2). Same staged tree (ledger #5604), driver `t702/test_t702_drive.py`
  with sulphur's audio trace guard, cases, caches and served env. `blx06-submit.sh` submits one job;
  `chain707.sh` runs hifi2 then lofi with `chain_job` (state `chain707.state`, results `chain707.results`, end
  marker `chain707.done`), checks 32 chips after each job and stops with exit 40 on a drop.
- After the jobs the chain runs `post707.sh` on blx06 (CPU): `t702/cmp702.py` with `T702_ROOT=data/t707` (PSNR/PCC,
  stills, mp4s of seeds 3-4 -> `data/t707/cmp/`), then `audio707.py` (seeds 0-4 -> `cmp/audio.txt`, `audio.json`,
  `cmp/listen/*.wav`). It fetches `cmp/` to blx04 and runs `T707_SUM=1 vb707.sh 0 1 2 3 4`.
- VBench: its own venv `~/fasth3/data/t707/vbench_env` on blx04 (`vbenv707.sh`, the recipe of
  `models/tt_dit/models/MiniMaxH3.md`; vbench 0.1.5, torch 2.14.1 on CPU, numpy 1.26.4), weights in
  `data/t707/vbench_cache`. `vb707.sh <seeds>` runs `t444/vb444.py` per clip (4 threads, 6 at a time, nice 19) on the
  mp4s in `data/t702/cmp/videos` (seeds 0-2) and `data/t707/cmp/videos` (seeds 3-4); results `data/t707/vb/*.log`.
  `vbsum707.py` writes `data/t707/vb/vbench.txt` and `vbench.json`.
- Verdict rule, fixed before any VBench or 5-seed audio figure was seen: per mode and dimension, the lofi-hifi2 gap
  (mean over 10 clips, paired by clip) is "within spread" when |gap| <= hifi2's seed-to-seed sd (within case,
  pooled); "lower"/"higher" when it is larger than that and than 2 standard errors of the paired gap.
- Audio: log-mel distance (80 mels, dB) of lofi against hifi2 at the same seed, beside hifi2 against hifi2 at another
  seed; and per-clip figures without a reference (level, peak, clipping, centroid, energy above 8 kHz, flatness,
  silence, L/R correlation) with the same rule.

## State

- 2026-11-20 05:33 PST: venv built (`vbench ok 2.14.1+cu130 1.26.4`). t707 folder staged on blx06, ledger #5621
  (ends 2026-11-27). audio707.py tried on seeds 0-2 there: it runs (mel distance lofi-vs-hifi2 0.25-0.57 of the
  seed-to-seed distance; L/R correlation 0.011 lower with lofi, to be read again on 5 seeds).
- 05:34 PST: launched from run 2749, both detached and resumable:
  `chain707` (log and rc in `tt-project/state/runs/2749/`) and `vb707a` (`vb707.sh 0 1 2`).

- 05:36 PST: the chain's first submit waits for the `blx06-device` lock (Quad task #13447's reset series holds it
  for each of its jobs); the broker queue then had 797 and 798 (sulphur yield guards), 799 (tray test) and 802
  (Quad) ahead. The first VBench clip passed the DINO and CLIP downloads and was in motion_smoothness after 2 min.
  Hand-off: waiting on `ttp detach --check` of `chain707.rc` and `vb707a.rc` (run 2749).

## Next step

Wait for `chain707.done` (0 = all done). Then read `chain707.results`, `data/t707/cmp/table.txt`, `cmp/audio.txt`,
`data/t707/vb/vbench.txt`, check each arm's log line `[t702] MINIMAX_H3_SDPA_MM_FIDELITY=... -> ...`, look at
stills in `data/t707/cmp/stills/` and write the verdict here and in the hand-off.
