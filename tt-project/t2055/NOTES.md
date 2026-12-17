# Task 2055: ErosMax fast 3 + 1 and 3 + 2 against 8 + 3 on the serve-line tree (speed-against-quality table)

Order: message id 7046 (21:59 PST 12-16). Obligation o1126. no_push: measurement, drivers, clips and notes only.
Pass lines: tt-project/t2055/PASS-LINES.md (committed before any clip; commit time in the State list).

## Fixed facts
- Tree: the serve line of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt at my start (22:06 PST 12-16):
  0f426385c2fe2381ed95a535656dd03b070dac67 (moved 19:13 PST 12-16 by task 2029). Build key 91b739f8f40b
  (/home/smarton/fasth3/data/builds/91b739f8f40b on blx04; build-91b739f8f40b on the yyz2-c21u08 lane).
- Request: task 2040's (first + last pictures home.png, the long prompt, 10 s, 1344x768, seeds 42-44). The order says
  'the same start-picture case': task 2040's case is first + last pictures, and the fast keys send PROMPT_KEYFRAMES=1.
- Keys (K = MINIMAX_H3_; tt-project/t1971/SERVED-RECIPES.md, serving's h3.py read only):
  web default: K SAMPLER=lcm, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, LOWRES_STEPS=8, REFINE_STEPS=3, PROMPT_KEYFRAMES=1
  fast 3 + 1:  K SAMPLER=euler, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, LOWRES_STEPS=3, REFINE_STEPS=1, PROMPT_KEYFRAMES=1
  fast 3 + 2:  the fast keys with REFINE_STEPS=2.
- Kit: task 2040's driver and readers copied with names changed (2040 -> 2055); only the job list and the submit differ.

## State (append only)
- 22:11 PST 12-16: pass lines and look rule written and committed (72637aba0cbb, 22:11:14 PST); no clip exists, no job sent.
