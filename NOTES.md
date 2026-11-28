# Task 925 worker notes (find the 0.7-1.0 s missing to 3.7 s)

All task files: `/home/smarton/fasth3/tt-metal/tt-project/t925/` (project branch fasth3-opt, tp-commit only).
Data: `/home/smarton/fasth3/data/t925/` (ledger entry #6513). First run folder: `tt-project/state/runs/3334/`.

## State at 21:40 PST 11-27

Done from logs (no device): `LOGTABLE.md` (cells log_table, residue_job927, first_step_extra).
- Parts outside the steps and the video decode: 0.42-0.45 s a clip at 8 and at 4 forwards (text encode 0.20-0.25,
  set-up before step 1 0.085-0.10, audio 0.056-0.06, other 0.03-0.05, denoise end to decode 0.013);
  +0.21-0.22 s with the low-res switch.
- Job 927's 2.5-3.5 s residue: all video-decode host joining (`blend` 2.28 / 3.44 s) under host memory pressure.
- First step: equal to a steady step once the preamble is taken off; "2329 against 1706 ms" is dense against sparse.

Cut 1 built: commit 58f6b2dceec (prompt reuse, `MINIMAX_H3_PROMPT_REUSE`, default on).
- Unit test `models/tt_dit/tests/unit/test_minimax_h3_prompt_reuse.py`: 6 passed on the head; on the base
  pipeline file 2 failed (the two reuse tests), 4 passed.
- Committed with `SKIP=check-models-do-not-import-tests` (the hook flags untouched base file
  `models/tt_dit/tools/diffvae_bench.py:756`).
- Ponytail review (opus subagent): no block findings.
- `ttp checks --target origin/ltx-rt` on 58f6b2dceec: the 4 project checks passed (215 passed, 1 skipped); my
  extra command failed at import only because it ran with the checks' python (no numpy). At the end rerun it as
  `ttp checks --target origin/ltx-rt --detach -- '<env line below> /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest ...'`.
- Not yet proven on a device: the reuse set below does that.

CPU test environment:
`G=/home/smarton/fasth3/tt-metal B=$G/tt-project/worktrees/t764; source $G/python_env/bin/activate;
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$PWD:$B/ttnn:$B/tools
PYTHONDONTWRITEBYTECODE=1 TTP_NO_DEVICE=1; ttp clip -- python3 -m pytest --rootdir=. --confcutdir=. -q
-p no:cacheprovider models/tt_dit/tests/unit/test_minimax_h3_prompt_reuse.py`

## Device jobs (blx04 broker; at most 3 jobs, 30 box-minutes, stated by note)

- `chain925` (detached from run 3334, `chain925.rc` there): set `time` = cells c8, c4, switch, more; up to 2 jobs.
  At 21:36 PST its submit was still refused (rank 3 behind t875/t927/t916): it retries by itself.
- `chain925c` (detached, `chain925c.rc`): waits for `chain925.rc` = 0, then runs set `reuse` (1 job, tree at
  58f6b2dceec): 6 clips with the encoder on every clip, then 5 with reuse on (first request, keep, 3 hits).
- Job ids: `tt-project/t925/chain925.jobs`; log `chain925.log`; a failed set writes
  `/home/smarton/fasth3/data/t925/fail-<set>`; job log `/home/smarton/fasth3/data/t925/out/batch-<set>/run.log`.
- Results: `/home/smarton/fasth3/data/t925/out/<cell>/results.jsonl` (+ `done`).

## Next steps (one wake, once `chain925c.rc` exists)

1. `python3 tt-project/t925/table925.py clips|timeline|parts <out/<cell>/results.jsonl>`; fix `parts` against a
   real timeline (it was written before data existed). `table925.py reuse out/reuse/results.jsonl`.
2. Write `tt-project/t925/PARTS.md`: each part at 8 and 4 forwards, the cut, the saving, NVIDIA's behaviour
   (`NVIDIA.md` has the cites), reconcile lines, each bucket beside earlier A/Bs (`fasth3-reconcile bucket`;
   the probe syncs are the overhead bucket).
3. Judge cut 1: hits bit-identical (digest), cache misses 0, net saving on a hit; keep default on, or switch
   off / shelve. If kept: `bin/fasth3-gap-row`.
4. Rows into `tt-project/t879/GAP.md` (line 216's row), rebuild with `tt-project/t879/md2html.py`, tp-commit.
5. Rerun the checks if the head changed, obligation receipts o172 and o93, final `result.json` with `message`.
A failed job: quote its last 20 log lines and first error line before naming a cause.
