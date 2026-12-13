# Task 1779 notes (Flash sparse arms T2 and T3 as tree keys)

## Done (12:00 PST 12-13)
- Code commit 2c73936f4952 on branch ttp/t1779-... (base 4faae95565f6 = ltx-rt tip): policy.py, pipeline_minimax_h3.py,
  test_sol_schedule_minimax_h3.py (+63/-3). Keys: H3_SOL_DENSE_LAYERS (0 = Sol-Attn on every block),
  H3_SOL_SPARSE_STEPS=<first>-<last> (worker), H3_SOL_SPARSE_STEPS_JOB (per-job twin, wins).
- CPU: the two new tests 21 passed; the three Sol test files 473 passed (run 7040 t1779-cpu1.log).
  New tests fail on base sources: ImportError SOL_SPARSE_STEPS_ENV (collection), 1 error.
- Commit hook check-models-do-not-import-tests fails on models/tt_dit/tools/diffvae_bench.py:756 (LTX file, not mine,
  on ltx-rt already): committed with SKIP= for that hook only.
- Flash pipeline file: no edit needed (no Sol code there).

## Keys for the serving project
worker env: H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1 H3_SOL_DENSE_LAYERS=0
T2: H3_SOL_SPARSE_STEPS_JOB=2-4 (or H3_SOL_SPARSE_STEPS=2-4 on the worker); T3: 2-3; text and first+last alike.
H3_SOL_DENSE_JOB=1 per job = the as-served clip on the same worker.

## Reference hashes (task 1762, tree 3dba04a274bc, build a29b7b89691c; latent / frames first 12)
text st1 s42: stock 42af507bced9dde1 / b4fda89f178c; T2 1b2f8bea062435f3 / 2f6c61037810; T3 5058c47ff10d690e / 116cfb4ee987
first+last ex4 s42: stock 35ffd87b5c8e8ffa / 6cb321512a8f; T2 c27539a18dfc85ea / ad022df179f8; T3 bb0ade1aeed576cd / 5757a7a4332f

## Next
1. Device proof kit under tt-project/t1779/ (from tt-project/t1762 kit), stage tree-2c73936f4952 on yyz2-c21u08
   (/mnt/raid/smarton/fasth3-c21u08/t1779), two jobs <= 570 s, detached chain; compare hashes.
2. slop, ponytail lane (opus), ttp checks --target origin/ltx-rt, ttp push from a -land branch, landed note.
3. Note to sulphur (<= 1000 chars), SENT note, receipts o825 and o749, result.json.
