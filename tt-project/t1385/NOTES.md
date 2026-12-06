# Task #1385 notes (state at 01:45 PST 12-06, run 5034; earlier states are in this file's git history)

## Landed on ltx-rt
- Key `MINIMAX_H3_PROMPT_KEYFRAMES` (0 text alone, 1 frames in the prompt, unset = the table `PROMPT_TEXT_ONLY`): 3170ed33b257.
- ErosMax (v1t) 8 + 3 start picture: 2e9396fa9340, D1 3c7abf8888f2, N1 ace3f96ccd6042e5bdab165965aacd243c065c8e (1344x768 only, every length).
- Mystic (v1tm025) 8 + 3 start picture at 1344x768: D2 ef206bbfd4a5.
- ErosMax first+last 3 + 1 at 10 s 1344x768: D3 4357e651603ed59f4ca6ff6b0b06889b5209ca1d.
- Notes to sulphur so far: 3ec73887bb21cca3, 71e601b08c1469ed, 78474bc2ae21f1f6 (N1), 6d59e4e6a3b46772 (D3).

## In flight: head 4179135b06b9cabac839b0e9d3d9e554b7ff13e2 (task branch, three commits on 4357e651603e)
- K dc555e2584fb: each table entry carries the sampler its rows were made with (8 + 3 cells LCM, first+last cells Euler);
  an unset sampler counts as Euler. Answers the failed review of the earlier head (4 + 3 measured with LCM only).
- c 0e6792c7c708: ErosMax first+last one pass of 4 forwards (Euler) at 10 s 1344x768 (task 1380's st4 rows).
- e 4179135b06b9: ErosMax start frame 4 + 3 (LCM) at 10 s 1344x768 (task 1380's `ROWS motion ero4`, M3 holds; ordered
  by the coordinator's 01:23 PST update).
- CPU: 320 passed (both test files). Fail-on-base: K 4 failed (job4, job5, job14, job25: `assert ['t2va'] == ['fl2va']`),
  c 2 failed on K's policy (job21, job22: `assert ['fl2va'] == ['t2va']`), e 1 failed on c's policy (job11).
- slop clean, 71 added lines, checks10 rc 0 on the head, ponytail pass (nit: policy.py:240 comment wording, older than
  this change; not checked by the reviewer: the low-res scale, which the table does not read. Rows were made at 2/3).
- Head test: chain c2, blx04 job 246 (600 s, preemptable). Required clips: ex4-10-st4u-s42, ex4-10-st4one-s42,
  ex4-10-e4u-s42, ex4-10-e4one-s42, ex4-10-st31u-s42, ex4-10-unset-s43; optional ex4-10-one-s43, ex4-5-unset-s42,
  ex4-10p-unset-s42. Expected hashes in spot1385.py EXPECT["c2"]. Job cap of chain1385.sh: 18 over the task, 17 used.

## At the wake (land1385c ended; its rc in run 5034's land1385c.rc, its log land-c.out)
- rc 0: landed and posted. Check `evidence/landed-c.txt` (the three shas), `evidence/posted-c.txt` (7 keys: landed-k,
  landed-c, landed-e, sulphur-k, sulphur-c, sulphur-e, o497-c), the note ids in `evidence/post-sulphur-*.out`. Then
  tp-commit the evidence (c2.*, land-c.out, evidence/*) and write the final hand-off `done`.
- rc 3: the head test did not pass. Read land-c.out, `c2.results`, `out/c2/SPOT.txt`, the job's log (last 20 lines and
  first error line before naming a cause). A preempt leaves a resume to the chain (at most 1 more job under the cap).
- rc 4: a gate missed (ltx-rt moved: rebase the three commits, new c2.head and c.base, checks, review, head test).
- rc 5: the push ended without landing: `ttp push --result $(cat evidence/push-c.marker)`.
- rc 6: landed, a post failed ("not sent" = the dedupe of notes naming the same ids): send the missing one by hand with
  one more note id named, add its key to evidence/posted-c.txt.
- Follow-ups for the final hand-off: the low-res scale (and upscaler) in the table's job key; a CPU test row for a held
  start-picture request (`MINIMAX_H3_FIRST_LATENT_HOLD=1`) under the text-only default; the policy.py:240 comment nit.
