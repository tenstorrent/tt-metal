# Task 1304: mp4 tail frames, mbtree on against off in serving's encode; end slow-down against the authors' clip

State (2026-12-04 04:50 PST): finished. CPU only, nothing rendered, no device job, no times taken.

- Rows and the exact ffmpeg commands: /home/smarton/fasth3/private/two-pass-shapes/TAIL-ENCODE.txt (new file;
  TAIL-FRAMES.txt, RULE-SHAPES.txt and TABLE-SHAPES.txt unchanged).
- Data: /home/smarton/fasth3/data/t1304/ (machine change 7268, ends 2026-12-11): enc/*.mp4 (6 clips x 2 arms),
  enc_rows.jsonl (steps and PSNR of every frame), src_steps.json, end_ratio.jsonl, rows.txt, note.txt.
- Note to sulphur, sent once as the reply to its note 91cf8c15d0dff950: a4ce0b9218f63709 (filed in its inbox;
  not yet read at 04:50 PST). Do not send it again. `ttp note --status a4ce0b9218f63709` shows where it stands.
- Machine change 6551 renewed to 2026-12-10 00:00 PST.

How the files were made (python_env/bin/python has numpy; the system python3 does not):
1. `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1304/enc_rows.py <data> <data>/enc_rows.jsonl <label=file.yuv:1344x768> ...`
2. `python_env/bin/python -I tt-project/t1304/src_steps.py <data>/enc_rows.jsonl <data>/src_steps.json`
3. `python_env/bin/python -I tt-project/t1304/end_ratio.py /home/smarton/fasth3/data/t1303/yuv_steps.jsonl <data>/end_ratio.jsonl <label=clip.mkv:1344x768> ...`
4. `python_env/bin/python -I tt-project/t1304/rows.py <data> /home/smarton/fasth3/data/t1303/ref_steps.jsonl > <data>/rows.txt`

Result in short (six clips, 10 s 1344x768, ex4 scene):
- mbtree on: frames 241 and 242 get 4% to 76% of the clip's mean P-frame bytes; mbtree off 50% to 100%.
- Last-frame luma PSNR 43.08-44.97 dB on, 45.22-46.61 dB off (+1.64 to +2.14 dB on each clip).
- Quiet-ending start-picture clips (1, 2, 4): last two steps 0.021-0.110 on, 0.141-0.257 off, 0.37-0.45 lossless.
- File size with mbtree off: +21% to +50%.
- End slow-down of lossless frames: ours 0.47 one pass, 0.62 two-pass (medians); authors' code on CPU 0.32
  (LightX2V 4) and 0.38 (HyperFlow 8), device twins 0.34 and 0.35 (39 frames, one scene, one seed).
