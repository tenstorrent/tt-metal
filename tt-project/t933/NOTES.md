# Task #933 notes (checkpoint 00:06 PST 11-28)

## Done
- Step 1: answers (a)-(f) sent to sulphur, note 1887fc6c015133ef (text: `tt-project/t933/note1-to-sulphur.txt`).
- e192f46cf2d: the 10Eros-Max Sol preset covers the Mystic file (`v1tm`), and ref2va by `H3_SOL_ATTN=1`.
- 6e6a17662e5: (B) the default covers clips up to 10 s. CPU tests 66 passed on the head; 4 rows fail with the base
  policy file. Ponytail review: no findings. Neither is landed.
- Jobs 008 and 009 failed on my driver's order, not on the code: the audio decoder keeps one trace per length, and a
  length's first decode must be untraced while no audio trace is live. The driver now runs the warm gens untraced,
  captures each warmed length's audio trace once, then the requests (as `pipeline.warmup` does).
- #929's preset head 2ddd6135864 is NOT on origin/ltx-rt yet (tip 006e48b30d3 at 23:50 PST); the coordinator's
  23:43 PST update makes its landing my first device step.
- Ledger: #6533 (data folder), #6534 (sheet folder `/home/smarton/fasth3/private/sol-one-worker`).

## Running
- `ttp detach chain933q` (run 3362), launched 23:58 PST: `tt-project/t933/chain933.sh q preset:2ddd6135864f
  t2va:e192f46cf2dc default10:6e6a17662e51 ref2va:e192f46cf2dc`, one broker job per plan (600 s, preemptable).
  - job ids: `tt-project/t933/chain933q.state`; outcome lines: `chain933q.results`; end: `chain933q.done`
  - results: `/home/smarton/fasth3/data/t933/out/<plan>/results.jsonl`, clips (.mp4, .npy) in `clips/`, log
    `batch/run.log`; a plan that ran out of its 570 s writes `stopped`, else `done`

## Next
1. Preset: from the project root `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I
   tt-project/t933/table933.py /home/smarton/fasth3/data/t933/out/preset --result
   /home/smarton/fasth3/data/t933/e2e-preset/RESULT.md 2ddd6135864`; `ttp note` the verdict. PASS: `git fetch origin
   ltx-rt`; if `SOL_DEFAULT_ON` is not in its policy.py: `git branch -f t933-aside HEAD; git reset --hard 2ddd6135864;
   ttp push --detach`; after it lands `git reset --hard t933-aside`; `ttp note --reply cecc2efb62755ce4 ...`.
2. `table933.py` on `out/t2va`, `out/default10`, `out/ref2va`; a request that compiled, captured or failed after
   warm-up gets the smallest fix with a unit test, in its own commit.
3. Sheets: `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t933/sheet933.py preset t2va
   default10 ref2va` (writes `/home/smarton/fasth3/private/sol-one-worker/index.html`; default10: loudness after
   sulphur's served export, the default beside dense).
4. Land e192f46cf2d, then 6e6a17662e5 (`ttp push --detach` each), a note to sulphur after each with the commit and
   the warm-up and switch recipe; `tt-project/harness/bin/fasth3-gap-row` for (B).
