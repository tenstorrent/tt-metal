# Task 1783: ErosMax split recipe (2 small + 2 full) with a voice reference

State at 13:05 PST 12-13 (run 7052):
- Step 1 done: note `FIRST: split + voice:` sent about 13:00 PST. Lifting the check in `_first_pass` alone is not
  enough: the small stage builds a plain first+last layout (pipeline_minimax_h3.py `_denoise_lowres`), passes no
  block list to `_denoise`, and `_call_ref2va` makes no small copies of the start/last pictures.
- Step 2 design (in work): `_call_ref2va` makes the small stage's layout, block list and small picture rows when
  the recipe's keys ask and every reference is a sound or an anchored picture; `_denoise_and_decode` hands them
  to `_first_pass` and `_denoise_lowres`. A free reference picture or video keeps one pass with the log line.
- Next: code + CPU test in test_lowres_steps_minimax_h3.py; rule file under /home/smarton/fasth3/data/split-voice/
  before any clip; one device job on yyz2-d30u08 (arms A 2+2 voice, B 2+2 plain, C one pass voice; seeds 42-44).
- Task 1777's driver, pictures and noise: /home/smarton/fasth3/data/stream-2p2/.
