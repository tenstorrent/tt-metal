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

## State at 12:12 PST 12-13 (run 7040, after the 5th compaction)
- Code commit 2c73936f4952 (63 added lines; policy.py, pipeline_minimax_h3.py, test_sol_schedule_minimax_h3.py). CPU tests pass; `ttp slop` clean. ltx-rt tip is still 4faae95565f6, so the land branch can point at 2c73936f4952 itself.
- Device proof kit in tt-project/t1779/ (commit e827436d95b5). Chain `chain1779.sh` runs detached (`ttp detach chain1779`, log/rc in the run folder 7040; its own log /home/smarton/fasth3/data/flash-keys/chain/chain.log; DONE-LINE, STOPPED, RCS there). It stages `$T/t1779` on yyz2-c21u08 (ledger entry 9991), runs job k (keyed: T2, T3, all dense) then job s (keys unset), fetches records to /home/smarton/fasth3/data/flash-keys/out/{t1779k-served,t1779s-served}/.
- `ttp checks --detach` started on e827436d95b5 (result: `ttp checks --result <run dir 7040>`).
- Next: compare latent_sha256/frames_sha256 of the six clips with task 1762's (table in this file's reference section / the hand-off summary), `ROWS flash keys:` note, then `git switch -c <branch>-land 2c73936f4952`... (land branch = only the code commit), `ttp push --detach --land`, `landed:` note, reply to sulphur (`ttp note --reply 02f143447c069f64`), `SENT flash arm:` note, obligation receipts o825 and o749, close ledger entry 9991 only when the folder is removed (leave it: sulphur may ask for the clips; expires 3 d).
- Reference hashes (task 1762): text st1 s42 stock 42af507bced9dde1/b4fda89f178c, T2 1b2f8bea062435f3/2f6c61037810, T3 5058c47ff10d690e/116cfb4ee987; first+last ex4 s42 stock 35ffd87b5c8e8ffa/6cb321512a8f, T2 c27539a18dfc85ea/ad022df179f8, T3 bb0ade1aeed576cd/5757a7a4332f.
