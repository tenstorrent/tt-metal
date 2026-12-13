# t1779 state at 12:24 PST 12-13 (newest; older sections below are history)
- FINAL code commit N = 46dfa072d6a5 (single commit on ltx-rt base 4faae95565f6; land branch
  ttp/t1779-flash-sparse-arms-t2-and-t3-as-tree-keys-land points at it). It replaces 2c73936f4952: the opus review
  blocked the commit message (a bad H3_SOL_DENSE_LAYERS is not refused early) and noted an empty per-job key was
  refused; now empty = unset (fix commit 43ab3e0ded47 on the task branch, same tree as N for the 3 code files).
  CPU: whole test_sol_schedule_minimax_h3.py 284 passed (run t1779-cpu2). 66 added lines.
- First chain (name chain1779) was stopped by me before staging (rc 143); nothing ran on the device.
- Kit now points at N (chain1779.sh CM=46dfa072d6a5, tasks/served-*-46dfa072d6a5-a29b7b89691c.env).
- Next: relaunch from /home/smarton/fasth3/data/flash-keys as `ttp detach chain1779b --idle-ok ... --results
  'out/*/results.jsonl' -- bash <worktree>/tt-project/t1779/chain1779.sh`; when done compare hashes with task 1762's
  (table in the summary / older section), ROWS note, `ttp slop`, `ttp push --detach` from the -land branch, landed note,
  reply to sulphur (`ttp note --reply 02f143447c069f64`), SENT note, obligation receipts o825 o749, ledger #9991,
  result.json.
- Coordinator update 12:18 PST (order o843, message 5416): name the next Flash arm on top of T2 (one or two cuts
  closest to 8.0 s without LoFi cuts, estimated seconds), one line on whether the ErosMax split applies to Flash, start
  the first today. For this task: put it in the hand-off message from T2's stage split and as a follow-up.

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

## State at 12:36 PST 12-13 (run 7040, after the 7th compaction)

Device proof done on yyz2-c21u08, tree 46dfa072d6a5 (the land commit N), build a29b7b89691c. All equal.
- keyed job t1779k1-202353 (195 s, rc 0): T2, T3 and dense-by-H3_SOL_DENSE_JOB, text st1 and first+last ex4, seed 42:
  six clips equal task 1762's by latent, frame and audio hash. `python3 tt-project/t1779/rows1779.py` prints them.
  Seconds (load1): text T2 11.61 (10.9), T3 12.22 (9.2), dense 13.76 (8.4); first+last T2 13.12 (7.6), T3 13.43 (7.0), dense 14.80 (6.7).
- keys-unset job t1779s1-202719 (138 s, rc 0): text 42af507bced9dde1 / b4fda89f178c / 98d021dfb6, 14.00 s (load1 11.7);
  first+last 35ffd87b5c8e8ffa / 6cb321512a8f / 5faee5abc7, 15.18 s (load1 8.9). Both equal stock.
  (rows1779.py does not print these two rows; read from out/t1779s-served/results.jsonl.)
- The first timed clip after each warm-up pays a text encode (0.20 s text, 0.38-0.39 s first+last): that is the
  0.05-0.3 s over task 1762's ranges on T2 and on keys-unset. Forwards per step equal task 1762's.
- `ttp checks` passed on 6ffbcdec2384 (4 checks). slop clean. Ponytail (opus): one block (commit message), fixed in N.

Next steps, in order:
1. `ttp note "ROWS flash keys: equal ..."`.
2. Push N from branch `ttp/t1779-flash-sparse-arms-t2-and-t3-as-tree-keys-land` with `ttp push --detach`; then `ttp note "landed: <sha> ..."`.
3. `ttp note --reply 02f143447c069f64 "<text>"` to sulphur (commit, keys, Python only + 3 files), then `ttp note "SENT flash arm: <id>"`.
4. Obligation receipts o825 and o749; ledger entry 9991; result.json (with the o843 answer and its follow-up).

## State at 12:45 PST 12-13: landed and sent

- Landed: 46dfa072d6a5 is the tip of ltx-rt (pushed 12:39 PST with `ttp push --detach` from the -land branch, after
  `ttp checks` passed on it). Notes: `landed:`, `ROWS flash keys: equal`, `SENT flash arm:` are written.
- Sent to sulphur as replies to its note 02f143447c069f64: 45edefa79701841a (commit, keys, Python only + files) and
  ad636d4646d0275c (proof terms, rows to know, T3 fallback). Drafts: scratch/reply1.txt, scratch/reply2.txt.
- Obligation receipts o825 and o749 recorded.
- Box: ledger entry 9991 was closed by mistake before the removal ran (the box lock was held by task 1781). New entry
  9997 records the folder /mnt/raid/smarton/fasth3-c21u08/t1779. `tt-project/t1779/clean1779.sh` runs detached
  (`t1779-clean`): it removes the folder once the lock lets a CPU-only command in and closes 9997.
  Check: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7040/t1779-clean.rc`.
- Order o843 (next Flash arm on top of T2): the coordinator started task 1781 for it; no follow-up from this task.
- Nothing left but the hand-off (result.json).

## 12:49 PST: closed
- Box clean-up ran at 12:45 PST: /mnt/raid/smarton/fasth3-c21u08/t1779 removed, ledger entry 9997 closed.
- Hand-off written (run 7040, status done). Nothing left to do.
