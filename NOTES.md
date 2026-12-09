# Task 1633 notes (Flash linear pins: balanced AGMM pins, fused ff2 pin)

Base: ltx-rt tip e6b750851e27. Build key a29b7b89691c (staged on yyz2-d30u08 as build-a29b7b89691c).
Chain state and fetched clips: /home/smarton/fasth3/data/t1633 (untracked).

## Done (06:05 EST 12-09)
- Read the pin code. On the bucketed path (Flash, MINIMAX_H3_DYNAMIC_LENGTH=0), 9216 rows a device (text rung 73,728):
  - accurate (the tip's default): to_qkv table block (4, 6, 16), ff1 (4, 3, 16), to_out (6, 8, 8), fp32 dest acc on.
  - balanced (MINIMAX_H3_AGMM_MODE=balanced): to_qkv class pin M8 K7 N12, ff1 class pin M8 K6 N16, both subblock 4x2,
    grid 12x9, 6 workers a link, transposed grid, fp32 dest acc OFF; to_out unchanged.
  Checked on CPU with /tmp/t1633-pins-check.py against build a29b7b89691c.
- ff2 (plan row 5): Flash's ff2 already runs the fused matmul + reduce-scatter op (linear.py:821,
  get_fused_mmrs_config); the v2.3 rule pick at M 9216 / 9728, K 3584, N 5376 is 12x8, M6 K4 N8, subblock 2x2, the
  same as _PINNED_BLOCKINGS of mmrs_config.py. The "fused ff2 pin" equals what the tip runs: 0 s. A swept blocking
  could give at most about 5% of 95-100 ms = 5 ms a forward = 0.03 s a clip, under the 0.1 s landing line. No code
  change, no A/B; the step-1 job logs `T1633 pins mmrs ff2 ...` as the device proof.
- tt-project/t1633/drive_flash1633.py: task 1620's driver plus the pin logger (T1633 pins lines, `pins` in records).

## Next
1. Adapt job1633.sh / chain1633.sh to yyz2-d30u08 (own folder $T/t1633), stage tree-e6b750851e27, write the rule
   file, launch `ttp detach chain1633 ... chain1633.sh a` (text, base 230 s + balanced 340 s in one locked job).
2. FIRST note from sec1633.py + fasth3_ab.py table.
3. If balanced saves 0.1 s or more: stage e (first + last), picture rows, ROWS note, landing.
