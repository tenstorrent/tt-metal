# Task 1856: no table rebuild cost on a changed prompt or voice length (split recipe)

## Design (decided 23:20 PST 12-13)
- The tip rebuilds the RoPE tables in `_device_metadata` whenever the shape key changes; the key holds
  `layout.digest()`, so every new prompt token count or voice length rebuilds.
- Kept tables (task 1850's mechanism) hit only on an exact repeat of the shape: rare in a stream.
  One table per rung with only the count updated is impossible: the prompt length shifts every media
  row and is added to every media row's time coordinate.
- Chosen: keep nothing; make the host build exact and fast. Run the trig once per distinct coordinate
  per axis (t, h, w) and gather the rows. In the prepared table columns [2F*a, 2F*(a+1)) depend only on
  axis a; columns [6F, 128) are 1 (cos) / 0 (sin).
- Composes with task 1850 (repeat shape: upload kept host tables; new shape: fast build).

## Numbers
- Box split from task 1850's job 025 (yyz2-c21u08, 23:10-23:16 PST, load 33, 1350 MHz, 77824 rows):
  `_device_metadata` 0.0665 s, of it from_torch 0.0086 + 0.0068 s; host trig about 0.051 s.
  Index tables under 0.001 s each: RoPE is the whole cost.
- blx04 CPU (scratch/rope_fast.py, 4 threads, nice 19): reference 0.076-0.108 s; fast 0.032-0.055 s
  first version; bit-equal at 40, 41, 333 tokens and at rung 36864. index_select [N,40] 0.0002 s,
  cat to [N,128] 0.0084 s.
- Estimate: about 0.04-0.05 s saved per changed clip (stop bar 0.03 s).

## Next step
1. CPU test in models/tt_dit/tests/unit/test_minimax_h3_shape_cache.py (fails on 721c4cfd08d2), helper
   in pipeline_minimax_h3.py used by `_device_metadata`; one code commit.
2. Device job, both arms in one job: yyz2-c21u08 or yyz2-d35u02 first (update 23:22 PST; tt-buddy's
   beanfield-pick), d30u08 only if both queues exceed about 10 min. Kit patterns: tt-project/t1833/,
   worktrees/t1850/tt-project/t1850/. Send with `ttp detach <name> --step none --idle-ok ...`.
3. ttp checks, ponytail lane (opus), land branch from origin/ltx-rt, `ttp push --detach`.
