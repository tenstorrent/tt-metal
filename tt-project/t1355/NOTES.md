# Task 1355: trace the learned upscaler of the two-pass recipe (order o497)

State at 11:50 PST 2026-12-05 (run 4901). Times are PST.

## Result
- The upscaler trace (commit a7c3172462d0 on tree dca74c60578d = ltx-rt 91179de6a19a + 2 commits) measured
  NO gain on blx04 jobs 011 and 018 (label srv = serving's ErosMax v1t load, 10 s 1344x768, arms as blocks,
  first clip of each block dropped, decode overlap 64 in every arm):
  - `_learned_upscale` eager -> traced: 3 small + 1 full Euler fl 0.3222 -> 0.3368 s; 4 + 1 fl 0.3125 -> 0.3247 s;
    8 + 3 start picture 0.3026 -> 0.3095 s (job 755 of task 1329: 0.300 s eager).
  - clip eager -> traced: 6.8085 -> 6.8705 s; 7.7342 -> 7.7195 s; 14.3505 -> 14.4405 s.
  - output bit-identical (latent sha256 / frame crc32 / sound sha256) on 3 recipes x seeds 44 and 42.
  The trace is rejected. It is kept only as local tag `archive/t1355-upscaler-trace` (= dca74c60578d).
- Step 2 lands alone: branch head 23ef9097eb554ea7e2930d8ae8275c3fe81a0f41 = ltx-rt tip 91179de6a19a + one
  commit ("minimax_h3: no refine noise is drawn for a request whose first pass does not run"; 3 files,
  64 added lines). H3 host tests 682 passed, 3 skipped. Review: pass (run 4901 ponytail.json).
- Stage split of the eager 3 + 1 Euler clip (6.8087 against the clip's 6.8085 s): 0.7167 before the first
  forward (text 0.3870, keyframes 0.2455, rest 0.084) + 0.8027 first small step + 2 x 0.6299 + 2.3500 refine
  stage (upscale 0.3222, forward 2.0067, rest 0.021) + 1.6795 after the last forward (sound decode 0.3847,
  video decode 1.2783, rest 0.017).
- Sent: `FIRST:` note; reply to sulphur c7be17e6a3625f4c (3 + 1 Euler eager seconds, the trace does not land).

## In flight (all detached from run 4901)
- chain `chain1355l` (files l.log, l.state, l.done, l.results here): blx04 job 030, label `land`, plan
  plans/land.plan (7 clips: 3 recipes x seeds 44 and 42 on tree 23ef9097eb55), submitted 11:24 PST.
- `ttp checks --detach` of 23ef9097eb55 (state/runs/4901/checks.out).
- `land1355` = land1355.sh 23ef9097eb55... state/runs/4901: waits for the chain and the checks, runs
  proof1355.py (land hashes against out/srv, evidence/land-proof.json), `ttp push --detach`, then the
  `landed:` note, the note to sulphur, the o497 receipt, removes /home/smarton/fasth3/data/t1355 (ledger 7417),
  writes final.json and commits evidence/. Log: state/runs/4901/land1355.log, rc land1355.rc.
- The waiting hand-off's on_pass_cmd is onpass1355.sh: it records final.json as the hand-off when
  land1355.rc is 0.

## Next step (only if land1355.sh did not end with 0)
Read state/runs/4901/land1355.log. Exit 3: the job or its proof failed: read l.log, quote the job's last 20
log lines and first error line; a hash that differs means the landing head changes output: do not push.
Exit 4: the push did not land: `ttp push --result $(cat evidence/land1355.marker)`. Exit 6: ltx-rt changed
the H3 pipeline since 91179de6a19a: rebase the one commit, rerun the H3 host tests and `ttp checks
--target origin/ltx-rt`, say which head the e2e ran on, push. Exit 7: read state/runs/4901/checks.out.
After a landing by hand: `ttp note "landed: <sha> ..."`, `finish1355.py note` to sulphur, the o497 receipt,
`finish1355.py final` for the hand-off (its chat `message`).

## Run 4915 (12:25 PST 12-05): at the review, nothing in flight
- land1355.sh ended with 4 twice: `ttp push --detach` wants `--land`, and `ttp push --land` refuses a head
  with no passed harness review ("Commit, run `ttp checks` and hand off; the review lands the change").
  So the worker does not push to ltx-rt: the hand-off is `done` and the review lands 23ef9097eb55.
  land1355.sh and onpass1355.sh are no longer used.
- Done by hand: branch published with `ttp push --own` (origin/ttp/t1355-trace-the-learned-upscaler-of-the-two-pa
  = 23ef9097eb55, ltx-rt tip 91179de6a19a + 1 commit); note to sulphur bbea449515cf7f8e (no action, 0 s saved,
  no switch, nothing to warm); o497 receipt; /home/smarton/fasth3/data/t1355 removed, blx04 ledger 7417 closed;
  renders/setup jsonl of both jobs saved in evidence/.
- Base-commit test (evidence/base-test.txt): the two changed tests of test_lowres_steps_minimax_h3.py with the
  pipeline file of 91179de6a19a: 3 failed, 1 passed; on the head: 4 passed.
- No `landed:` note was posted: the landing is the review's. After it lands nothing is left for this task.
