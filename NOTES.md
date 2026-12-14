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

## State at 23:33 PST 12-13 (run 7242, after compaction 4)

Done:
- Code: `_rope_tables` helper in pipeline_minimax_h3.py (trig once per distinct coordinate per axis, rows
  gathered, constants concatenated); `_device_metadata` calls it. Keeps nothing on host or device, no off key.
- Test: `test_a_new_prompt_length_builds_its_rotary_tables_from_the_distinct_coordinates` in
  test_prompt_reuse_minimax_h3.py (that file runs in the push check). On the base it fails:
  `scratch/cputest.sh models/tt_dit/tests/models/minimax_h3/test_prompt_reuse_minimax_h3.py -k rotary`
  -> 2 failed (assert sum(trig_rows) < padded_len // 10). With the change: 87 passed, 5 skipped over
  test_prompt_reuse, test_trace_release, test_minimax_h3_shape_cache, test_packing.
- blx04 CPU timings (4 threads, nice 19, load about 33; min of 5), bit-equal True everywhere:
  F=16, 79872 rows: per-row 0.049-0.058 s -> 0.023-0.038 s; 36864 rows: 0.020 -> 0.007 s.
  F=20, 79872 rows: per-row 0.093-0.102 s -> 0.042-0.047 s; 36864 rows: 0.016 -> 0.006 s.
- What is left in the helper is the write of two fresh 40 MB tables (page faults; THP madvise):
  fresh `torch.ones(N,128)` 0.009 s (4 threads) / 0.018 s (1 thread) each, a warm fill 0.0002-0.0014 s,
  the trig on distinct coordinates 0.003-0.005 s. Variants (cat, embedding_bag, assign) all sit at 0.024-0.050 s.
  A reused host buffer would remove it but is state (and unsafe beside task 1850's kept host tables):
  not built. The device A/B decides by the stop rule (under 0.03 s saved on changed clips: no push).
- Box preference (coordinator update 23:22 PST): yyz2-c21u08 or yyz2-d35u02 first; yyz2-d30u08 only when
  both have a queue over about 10 min. Picker: python3 /home/smarton/tt-buddy-work/tt-project/harness/bin/beanfield-pick

Next step, exactly:
1. Build the two-arm job under tt-project/t1856/ from task 1850's kit
   (tt-project/worktrees/t1850/tt-project/t1850/: job1850.sh, run1850.sh, send1850.sh, patch1850.py, rows1850.py)
   and task 1833's split-recipe driver (tt-project/t1833/drive1833.py): arms tip 721c4cfd08d2 and my code commit,
   kinds steady / new prompt / new voice / new pictures, 3 measured clips each, first clip of each arm dropped.
2. device-lint, send detached (`ttp detach <name> --step none --idle-ok ...`), hand off waiting.
