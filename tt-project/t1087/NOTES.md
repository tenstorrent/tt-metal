# t1087: tonight's stream clips encoded again with the served stream recipe (user message 2086, shimmer first)

State at 02:50 PST 12-01: finished.

- Output: /home/smarton/fasth3/private/streaming/crf17/ (dense-steps, cuts, lowres-frames; 111 clips and 88 pairs,
  all 199 from lossless frames, none without a lossless source). EXPORT.txt there has the recipe, the exact ffmpeg
  lines, each file's sources and the checks; checks.json the numbers; each folder's export.jsonl every file's own line.
- Script: export1087.py (run, check, flicker, report, plan), always through harness/bin/fasth3-cpu with
  /home/smarton/fasth3/tt-metal/python_env/bin/python -I. A rerun of `run <folder>` skips what exists.
- Recipe read from /home/smarton/sulphur/ltx-server ltx_server/h3.py (X264_ARGS lines 753-760, AAC_ARGS 768,
  VIDEO_FILTER 193): x264 veryfast crf 17, yuv420p, bt709 label, 24 fps, no sharpen, AAC 192k stereo at 32 kHz.
- Checks: new against old, PSNR to the lossless frames 43.7-43.8 dB against 43.0-43.1 dB; the error an encode adds
  from frame to frame is 16-17% lower (1.25 against 1.48 luma levels on the hedgehog clip, 1.42 against 1.71 on the
  alley clip). A modest gain: shimmer still seen in the crf17 clips is in the frames, not the export.
- Overlap 64: the model's own value (MiniMax's VAE config vae_tile_overlap_min 64 with tile 256); ours came with the
  bring-up commit 9c96923d1bb7 and was never changed.
