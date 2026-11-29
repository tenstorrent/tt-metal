# t999 notes (run 3574, 18:45 PST 11-28)

Landing head: 732132b2e0156989c38cd6fcc136a80a7d42e7c6 on branch `ttp/t999-lightx2v-image-jobs-cut-the-host-side-im-land`
(one code commit on origin/ltx-rt 73929e4fc67; same patch as the reviewed 31716b321cf). The worktree stays on that
branch, clean, until the push ended: `land999.sh` pushes from it.

Done on that head: `ttp checks --target origin/ltx-rt` passed (run 3574 checks.out; its rerun of the added test was
skipped by the collector, run by hand 5 of 5), lean review pass (run 3574 ponytail.json, one note: the eviction test).

Running, both detached from run 3574:
- chain999 (round r2): blx04 broker job 245, `tt-project/t999/run999.sh <sha>`; state `tt-project/t999/chain999.state`,
  results `chain999.results`, end marker `chain999.done` (0 = every cell done), read-out `/home/smarton/fasth3/data/t999/post.txt`.
- land999 (`tt-project/t999/land999.sh`): waits for the chain, runs `proof999.py` (same digest in both arms, 3 cells x
  3 seeds), then `ttp push --detach`, the `landed:` note, the note to sulphur, the o93 record, copies the records to
  `tt-project/t999/evidence/`, removes `/home/smarton/fasth3/data/t999` (ledger 6605) and writes `tt-project/t999/final.json`.
  Log: `tt-project/state/runs/3574/land999.log`. Exit 3: proof not complete; 4: push ended without landing (hand off
  needs_review with the exact head); 5: head over 0.10 s slower than base in a cell; 6: ltx-rt changed the vision tower.
- `done999.sh <run dir>` (the on_pass_cmd) hands in final.json once land999 exited 0.

If a run wakes: read `land999.log`. Landed: nothing left but the hand-off (final.json). Not landed: judge by the exit
code above; a failed device job needs its last 20 log lines and first error line (`tt-device-mcp logs <id>`).
Job 240 (round 1) failed in 0.4 s on my script's guard: spec.txt passed an 11-character sha (fixed: full sha).

Expected saving (task 974's timers): 0.065 s on a first-and-last-frame job, 0.034 s on a start-frame job. The rest of
the extra image set-up is device work (vision tower 0.08 s, keyframe VAE encode 0.12 s) or needs a redesign.
