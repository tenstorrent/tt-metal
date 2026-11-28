# Task #933 notes (checkpoint 00:18 PST 11-28)

## Done
- Step 1: answers (a)-(f) sent to sulphur, note 1887fc6c015133ef (text: `tt-project/t933/note1-to-sulphur.txt`).
  Status note f0445e5b55a56fd3 (text: `note2-to-sulphur.txt`): preset tested, not landed; warm-up findings.
- Preset landing e2e on 2ddd6135864: PASS (blx04 job 011), `/home/smarton/fasth3/data/t933/e2e-preset/RESULT.md`.
  `ttp push` of that head was REFUSED by the size rule (681 lines over 400: needs a `why this size:` line and a
  passed ponytail lane). Not worked around; refusal text sent by `ttp note`. Task 929 or re-review 930 lands it.
  origin/ltx-rt was 006e48b30d3 at 00:09 PST (no `SOL_DEFAULT_ON` in its policy.py).
- e192f46cf2d: the 10Eros-Max Sol preset covers the Mystic file (`v1tm`), and ref2va by `H3_SOL_ATTN=1`.
- 6e6a17662e5: (B) the default covers clips up to 10 s. CPU tests 66 passed on the head; 4 rows fail with the base
  policy file. Ponytail lane: pass (`state/runs/3362/ponytail.json`); `ttp checks --target origin/ltx-rt` passed.
  Neither is landed: both stack on the preset, so a push adds 681+28 lines until the preset is on origin/ltx-rt.
- Ledger: #6533 (data folder), #6534 (sheet folder `/home/smarton/fasth3/private/sol-one-worker`).

## Running
- `ttp detach chain933q` (run 3362), launched 23:58 PST: `tt-project/t933/chain933.sh q preset:2ddd6135864f
  t2va:e192f46cf2dc default10:6e6a17662e51 ref2va:e192f46cf2dc`, one broker job per plan (600 s, preemptable).
  preset done (job 011). t2va = job 014 (queued 00:09 PST), then default10, then ref2va.
  - job ids: `tt-project/t933/chain933q.state`; outcome lines: `chain933q.results`; end: `chain933q.done`
  - results: `/home/smarton/fasth3/data/t933/out/<plan>/results.jsonl`, clips (.mp4, .npy) in `clips/`, log
    `batch/run.log`; a plan that ran out of its 570 s writes `stopped`, else `done`
  - wait probe: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/3362/chain933q.rc`

## Next
1. From the project root: `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t933/table933.py
   /home/smarton/fasth3/data/t933/out/<plan>` for t2va, default10, ref2va. A failed job: last 20 log lines and the
   first error line before any cause. A request that compiled, captured or failed after warm-up gets the smallest
   fix with a unit test, in its own commit. A plan that wrote `stopped`: one more job for the rest.
2. Sheets: `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t933/sheet933.py preset t2va
   default10 ref2va` (writes `/home/smarton/fasth3/private/sol-one-worker/index.html`; default10: loudness after
   sulphur's served export, the default beside dense). The default10 path of sheet933.py is untested until then.
3. `git fetch origin ltx-rt`. Once `SOL_DEFAULT_ON` is in its policy.py: `ttp note --reply cecc2efb62755ce4` with
   the landed commit, what sulphur sets, the off switch; then land e192f46cf2d, then 6e6a17662e5 (`ttp push
   --detach` each; a refusal: `ttp note` its text, hand off with the head), a note to sulphur after each with the
   commit and the warm-up and switch recipe; `tt-project/harness/bin/fasth3-gap-row` for (B).
4. `ttp obligation progress o93 "<evidence>"` at least every 2 h (last 00:09 PST).
