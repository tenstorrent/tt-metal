# Task #1123 notes (10Eros-Max and Mystic on LightX2V at 4 forwards, then on HyperFlow at 8)

Times are PST. Output folder: `/home/smarton/fasth3/private/lightx2v-10eros/` (RULE.txt written 22:45 PST 12-01, before any
clip; never rewritten). Working data: `/home/smarton/fasth3/data/t1123/` (ledger #6925), deliverable ledger #6924.
Tree: ltx-rt `2c54fa19e0ee180289df918657bcdc39161b0286` (copy `data/t1123/tree-2c54fa19e0ee`), build
`637749d9365e50e6d6606036abca19e6577b39b5`.

## Labels (run1123.sh)

| label | weights | adapter | forwards | attention | low-res first steps |
| --- | --- | --- | --- | --- | --- |
| a1 | v1n (10Eros-Max non-Turbo) | LightX2V fl2v v1.3, merged in memory by the driver's rig | 4 | every forward dense (`H3_SOL_ATTN=0`) | none (`MINIMAX_H3_LOWRES_STEPS=0`) |
| a1s | same | same | 4 | as served for a judged file: Sol, preset lightx2v | tree default |
| a2, a2s | v1nm025 (Mystic 0.25 fused) | same | 4 | as a1, a1s | as a1, a1s |
| lx | base H3 | LightX2V fl2v v1.3 (the tree's own Turbo pipeline) | 4 | every forward dense | none |
| t8 | v1t (10Eros-Max Turbo) | none | 8 | every forward dense | none |
| a3, a4 | v1n, v1nm025 | HyperFlow v1.0 | 8 | dense | none: not built yet (see below) |
| a5 | base H3 + LightX2V 0.75 + Mystic 1.0 | | 12 res_multistep | | not built: the tree has no res_multistep sampler |

Shifts: a1, a2, lx run 6/3 with 5 scheduler points (4 forwards); t8 runs 12/3 with 9 points (8 forwards). Euler, no CFG.

## Findings so far

- The tree's Turbo pipeline skips its adapter merge when `H3_TRANSFORMER_FILE` is set (`_read_transformer_state` calls
  `_read_safetensors(self.transformer_subfolder)` only when `transformer_file is None`). So a1 and a2 run through a rig in
  the driver (`AdapterOnFile` in drive_t1123.py). Serving needs either that merge in tt-metal or a file with the adapter
  fused in beforehand.
- CPU merge check (check1123.py, `data/t1123/check/a1.json`): v1n converts to 635 tensors; LightX2V fl2v v1.3 merges 312 of
  312 targets, none missing, no shape mismatch, no time keys. Three merged tensors' sha16 (the device rig prints the same
  three): `token_refiner.refiner_blocks.0.attn.to_k.weight` 0216c0851338726d, `transformer_blocks.30.attn.to_k.weight`
  de44c82040f4e155, `transformer_blocks.9.ff.net.2.weight` ed9e60d0697ba7a9.
- The pruned comfy files (v1n, v1t, v1nm025) carry only `adaln_t_table` [1025, 8], no `time_embedder`. HyperFlow's two-time
  blend and its `time_embedder` / `endpoint_time_embedder` adapter keys have no target on them. a3 and a4 need either a
  hybrid (base H3 layout with the file's non-time weights swapped in, valid only if the file's table equals base H3's time
  path) or a tt-metal change. Not decided yet.

## Jobs (blx04 broker)

- 102: a1, submitted 23:06 PST 12-01 by detached chain `chain1123-a1b` (rc file
  `tt-project/state/runs/4099/chain1123-a1b.rc`). Plan ex4 start frame and text, seeds 42 and 43; optional ex1-ex3.
- lx: detached chain `chain1123-lx` (rc `tt-project/state/runs/4099/chain1123-lx.rc`), launched 23:10 PST 12-01.

Each chain writes `chain1123-<label>.{log,jobs,results,ran,post.log}` here, and after each job exports what the job kept
(post1123.py: x264 veryfast crf 17 from the lossless frames, strip, index row in `clips/index.jsonl`, then the frames are
deleted).

## Next step

1. When a job ends: `data/t1123/out/<label>/setup.jsonl` (rig: merged 312, the three shas above), `renders.jsonl`,
   `chain1123-<label>.results`, `chain1123-<label>.post.log`. A failed job: quote the last 20 log lines and first error line.
2. Regions: `crop1123.py pick <lx clip> <cell> regions.json` on the clean end's clip of each cell (cell = `ex<N>-<i|t>-s<seed>`),
   before the arm's clip is opened; then `crop1123.py cut` for lx, t8 and the arm; `pair1123.sh` for the side-by-side pairs.
3. First note to sulphur once a1's first clips exist; `ttp notify` each result.
4. Then a2, t8, a1s/a2s, a3/a4 decision, a5 (unrunnable unless a res_multistep sampler is a few lines).
