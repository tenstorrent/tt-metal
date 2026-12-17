# Task 2021 (H3 two-pass step loop: overlap host and device work): worker notes

Times PST. Run 8221 started 18:07 12-16.

## State (18:25 PST 12-16)
- Push branch `ttp/t2021-h3-two-pass-step-loop-overlap-host-and-d` = origin/ltx-rt tip 82482c13efa1, no code yet.
- Measure branch `t2021-marks` (local only, never pushed): tip + task 1996's marks (738ced3ddd47, e7545e223b70) +
  db9c8dcfac1f (marks `[parts] {"tag": "handoff"}` and `{"tag": "refine_pre", "scale_noise_s"}`; `_StepParts(getattr(self, "mesh_device", None))`).
  Committed with `SKIP=check-models-do-not-import-tests` (the hook fails on models/tt_dit/tools/diffvae_bench.py:756, an LTX file not ours to touch).
- Tree of db9c8dcfac1f being copied to the lane: `ttp detach t2021-stage` (rc file in the run folder), to
  `/mnt/raid/smarton/fasth3-c21u08/tree-db9c8dcfac1f`, build `build-91b739f8f40b`.
- Order 6956 (18:09 PST): the picker first + last cell leaves the LCM device table (task 2032): my picker43-fl10 cell is
  measured on the tip's default path; no HyperFlow pins/precision arm here.

## Next steps
1. Root `tt-project/t2021/`: drive2021.py (imports drive1998 helpers), run2021-box.sh, stage2021-box.sh; tp-commit.
2. Stage job folder on the lane (`bash tt-project/t2021/stage2021-box.sh`), ledger entry (`ttp machines change add yyz2-c21u08 ...`).
3. Retime job: `BROKER_BOX_QUIET=1 send.sh run yyz2-c21u08 2021 retime-1 570 ... -- bash $L/t2021/job/run2021-box.sh 570 retime-1`
   (detached). Read: upload = preamble_s - m_index_end_s per stage, static_s, scale_noise_s, handoff_s - upscale, LCM ops_dev (mode 2).
   Under 0.1 s a clip in sum: stop, report rows, build nothing.
4. Else build the key on the push branch (one MINIMAX_H3_* key, on by default, off = today's loop), check web83-st10/fl10
   byte-equal + seconds (unset/on/off one job), tests, review, `ttp push`, landed note, sulphur note, recipes.

## Results
(none yet)
