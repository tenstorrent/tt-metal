# task 1883: Flash 6-step text clips, still-area flicker on fair block sets (order of message id 5815, obligation o931)

State at 03:52 PST 12-14 (run 7340). no_push: a CPU read of clips at hand, notes and scripts only.

Done
- RULE.txt written and committed (223c74e58ea0) before any figure; copy in
  /home/smarton/fasth3/data/flash-drift/t1843/rows/flicker-fair/RULE.txt.
- fp32 and ours re-encoded on blx04 from their clips with no codec loss (enc1883.sh NAME yuv ...), three encodes each, in
  /home/smarton/fasth3/data/flash-drift/t1883/clips/ (PyAV 17.1.0, x264 core 165, 12 threads). The clips task 1792
  made on yyz2-c21u08 have the same settings string but 24 threads, and that alone moves the crf 23 own-block ratio
  from 1.19 (the row on record, reproduced: 0.043 / 0.051) to 1.11 here.
- RGB -> yuv420p of PyAV here equals yyz2-c21u08's: frame 30 of the fp32 PNG frames converted here against the fp32
  clip with no codec loss, 0 of 1548288 bytes differ (swcheck1883.py).
- bf16 control's 107 PNG frames: copy from yyz2-d30u08:/mnt/raid/smarton/fasth3-t1843/ref-text-s42-bf16/frames/ to
  /home/smarton/fasth3/data/flash-drift/t1883/bf16-frames/ (ttp detach copy1883; rc file in the run folder).

Next
1. `tt-project/t1883/run1883.sh enc` (needs the 107 frames), then `run1883.sh tables`: writes
   /home/smarton/fasth3/data/flash-drift/t1843/rows/flicker-fair/{lossless,crf20,crf23,crf23-24threads}.{txt,json}.
2. `python -I tt-project/t1883/table1883.py <that folder>` -> rows for rows/flicker-fair.txt (beside
   clip-bf16-vs-fp32.txt), with how each clip was made, the Console line and which number stands (RULE.txt item 4).
3. Header line in clip-bf16-vs-fp32.txt: the reference-block column is not comparable between different pictures.
4. `ttp note --reply 099500074bcf7011 "<at most 1000 characters>"`, `ttp note "ROWS flash flicker fair: ..."`,
   `ttp obligation receipt o931 "<table file>"`, result.json with `message` (five lines) and `cells`.

## State 04:07 PST 12-14 (after the tables)

Done:
- All three clips at three equal encodes (no codec loss = x264 qp 0, crf 20 ultrafast = our export, crf 23 defaults = the authors'
  export), one encoder on blx04 (PyAV 17.1.0, x264 core 165, 12 threads); bf16 from its 107 PNG frames (copied from yyz2-d30u08),
  fp32 and ours from task 1792's lossless clips. Clips: `/home/smarton/fasth3/data/flash-drift/t1883/clips/`.
- Tables: `/home/smarton/fasth3/data/flash-drift/t1843/rows/flicker-fair.txt` (sha256 3b0060fdba49c273...), per-encode rows and
  JSON in `.../rows/flicker-fair/`; copies of the text files in `tt-project/t1883/rows/`.
- Result (RULE item 4): with no codec loss ours reads 1.05 x fp32 on blocks still in both (0.446 / 0.468) and 1.09 x on each
  clip's own stillest (0.413 / 0.449); the bf16 control 1.01 x and 1.02 x. That stands. At crf 23: 1.04-1.11 x encoded here,
  1.10-1.19 x on task 1792's 24-thread encode (the row on record, 0.043 against 0.051, is reproduced: top of the crf 23 range;
  the bf16 control reads 0.83-0.85 x at crf 23, so crf 23 alone moves a ratio by about 15 %). At our export's own encode
  (ultrafast crf 20): ours 1.12-1.26 x, bf16 1.01-1.03 x. Not standing: 3.814 x and 1.248 x (reference-block pick; 3.814 also
  mixed encodes). Console LightX2V own stillest at crf 23: 0.183 against ours 0.048: at or under Console: yes.
- Update of 03:53 PST (provenance): the clip's tree is ltx-rt 46dfa072d6a5 (Python overlay by git archive) on build
  a29b7b89691c (compiled at 3dba04a274bc); 721c4cfd08d2 was a wrong label from `tt-project/t1843/NOTES.md` line 702 (task 1843's
  own job tree, committed four hours after the clip); corrected there. Noise hashes: one noise in two layouts (f03b6144 = tree
  rows [32256, 96]; 205fdba9 = the same values unpacked to [1, 24, 32, 48, 84]; `tt-project/t1446/noise1446.py` checks the round
  trip bit for bit).
- Header lines added (numbers kept; copies from before in `/home/smarton/fasth3/data/flash-drift/t1883/*.before`):
  `/home/smarton/fasth3/data/flash-drift/t1843/rows/clip-bf16-vs-fp32.txt`, `/home/smarton/fasth3/data/flash-authors-ref/rows/text-clip-dense.txt`.

Next (in order): reply note(s) on thread 099500074bcf7011, the `ROWS flash flicker fair` note, `ttp obligation receipt o931`,
`tp-commit --check`, result.json.
