# t1409 notes (12-06 08:05 PST)

Read STATE.md first. This file holds what a resumed run needs beyond it.

- Sulphur note: sent 08:33 PST as bc30b22aadccd0fe (2,999 characters, VBench means in it); text t1409/sulphur-note.txt.
  No second note is owed.
- Figures: rows/orbit.txt, rows/faces.txt, rows/faces-look.txt, rows/motion.txt under
  /home/smarton/fasth3/private/mystic-h4x/; hedgehog rows /home/smarton/fasth3/private/mystic-twopass/rows/judge.txt.
- Exabox job 1: Slurm 259813, bh-glx-110-a08u14 (bh_110a_sc16, CPU only), 12-06 07:29:24-07:52:10 PST, rc 0,
  3 clips (O8). Job 2 (text scores): Slurm 259845, same node, 12-06 08:05:57-08:31:37 PST,
  rc 0, 18 rows. Nothing of ours runs on exabox now.
- CPU tests: the command with the checks plugins (STATE of run 5077; `ttp clip`, exact ids in
  test_lowres_steps_minimax_h3.py). Commit and push need SKIP=check-models-do-not-import-tests (that hook fails
  on ltx-rt itself, in an LTX file this task does not touch).
- finish1409.py/.sh and draft-prompt-default.patch are obsolete (superseded by 3a5a9adc668d): do not use.
- Hand-off while waiting: wake_tier standard, no next_step, no on_pass_cmd (the daemon refused that form).
- Head-test verdict: t1409/judge-hdt.py (read only; exit 0 pass, 1 fail, 3 a record missing).
- Wait probe that works from the project root: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check
  /home/smarton/fasth3/tt-metal/tt-project/state/runs/5082/hdt1409.rc` (absolute paths; `harness/bin/ttp` alone broke run 5082's wait).
- New test on the base commit (run 5086, 12-06 08:37 PST): tree = `git archive 71afe9c2c8b1` of models, tests,
  tt_py_test_utils_common, conftest.py, pytest.ini, ttnn/ttnn/comparison.py in a temp folder, the test file taken from
  3a5a9adc668d, run as h3-host-tests.sh does (`FASTH3_TREE_COMPARISON`, `PYTHONPATH=harness/checks:harness/checks/subproc`,
  `python -m pytest -q -p no:cacheprovider --noconftest -p fasth3_ltx_unit_fixtures
  models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py::test_only_the_listed_frame_jobs_send_their_prompt_as_text_alone_by_default`):
  `1 failed, 57 passed`, the failing row `[job52-True]` with `AssertionError: assert ['fl2va'] == ['t2va']`
  (log state/runs/5086/out/clip-3.log). On 3a5a9adc668d the same test passes (ttp checks, 5 reruns). Goes in self_check.
- Run 5086 handed off waiting 08:42 PST on hdt1409 (sulphur's hold on blx04, set 07:20 PST, expires 13:20 PST at most;
  the chain retries its submit every 60 s, up to 1000 tries).
- Run 5092 (12-06 09:30 PST): review task 1410 passed 3a5a9adc668d with two small notes; the commit was amended to
  74d30a3909cd (flicker figures x1.05 window and x1.17 whole frame in comment and message; test row's trailing
  comment removed). The base-commit failing result above still stands for the new head: the test row is the same
  line without its comment. First head test (job 326) passed on 3a5a9adc668d: H4x and H4u crc32 b0de2b74, latent
  65f2acbb26b678a5, t2va 0 pictures, 7 forwards; H14u crc32 5b046453, fl2va 1 picture, 4 forwards. Its records are
  in out/hd-3a5a9adc668d. The new head's test is chain hdt2 (detached hdt1409b, job 329), rc
  state/runs/5092/hdt1409b.rc; hd.commit names 74d30a3909cd.

Run 5092 end (12-06 09:45 PST): head test on the final head passed (blx04 job 329, exit 0, 132 s; same hashes as job
326); `ttp push` landed 74d30a3909cd on ltx-rt at 09:44 PST; landed note and o497 receipt done. Task finished.
