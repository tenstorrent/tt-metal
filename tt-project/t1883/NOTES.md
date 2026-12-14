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
