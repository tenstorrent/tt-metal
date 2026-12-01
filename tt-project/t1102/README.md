# t1102: the two-pass recipe as one opt-in request (H3 pipeline, ltx-rt)

State at 09:30 PST 2026-12-01: finished.

- Code: tt-metal commit 3c029caa2783 on ltx-rt (landed 09:24 PST 12-01, fast-forward from ad0eadcc6592).
- Device: blx04 job 933 (09:01-09:06 PST, one job, on that head). Driver `drive_t1102.py`, job script `run1102.sh`,
  submit `blx04-submit.sh`, chain `chain1102.sh`.
- Measures: `cpu1102.sh` runs `m1102.py` through `harness/bin/fasth3-cpu`; `halo1102.py` cuts the alley crops.
- Result folder: `/home/smarton/fasth3/private/fine-noise/two-pass-request/` (`TABLE.txt`, `RULE.txt`, `clips/`,
  `pairs/`, `stills/`, `records/`). Data: `/home/smarton/fasth3/data/t1102/` (ledger #6841, ends 12-15).

Request settings (environment, read at request time; leave them out for today's path):
`MINIMAX_H3_SAMPLER=lcm`, `MINIMAX_H3_LOWRES_STEPS=N`, `MINIMAX_H3_LOWRES_SCALE` (2/3 for 1344x768, 5/8 for 1024x768),
`MINIMAX_H3_REFINE_STEPS=M`, the call's `num_inference_steps = N + 1`; optional `MINIMAX_H3_REFINE_DENOISE` (0.3) and
`MINIMAX_H3_LOWRES_UPSCALE` (`bicubic` or `trilinear`).

Result: default path bit-identical to the base commit; hedgehog seed 42 the same as the driver's (0.011 / 0.004);
alley seed 6 a miss (0.192 / 0.218 against the driver's 0.168 / 0.194, and a ghost outline on stills that the
driver's bicubic clip has too and the learned-upscaler clip has not). One request 14.23 s against 15.00 s for the
driver's two calls. Open: the user's look at the pairs; nothing is on by default.
