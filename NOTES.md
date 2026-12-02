# Task 1125 NOTES (08:50 PST 12-02, end of run 4186)

Full state, the table of what is rendered and where, and the landing steps left: `tt-project/t1125/STATE.md` (project
root, top sections). This branch holds notes only. The code is on branch `ttp/t1125-land`, worktree
`/home/smarton/fasth3/data/t1125/land`: two commits on ltx-rt 07d96d4d2f21, (a) 9d86674d8c1c (v1t full attention; also
branch `ttp/t1125-land-a`, worktree `/home/smarton/fasth3/data/t1125/land-a`) and (b) 946933ca6e94 (v1t built with the
four speed defaults off). Not landed: CPU tests, checks, ponytail lane and slop pass; only the default-path device run
(blx04 job 187) and the two pushes are left.

## Do not touch while r2chain runs
No rebase, checkout or reset of this worktree: r2chain.sh reads the converter from it.

## Detached jobs
| name | run | what | done when |
|---|---|---|---|
| land2 | 4177 | chain watching blx04 job 187, re-planned by `t1125/replan.txt` to `946933ca6e94 v1t.L ex4i-10-f8-t-s44` + optional `alley-10-f8-t-s6` | state/runs/4177/land2.rc |
| after187 | 4186 | `t1125/after187.sh`: re-arms the re-plan for a retry job; after land2.rc prints records, block0, latent PCC against job 165, method.py rows, face crops | state/runs/4186/after187.rc |
| r2chain | 4134 | ComfyUI CPU reference, text scene c4 (about 10:30 PST) | r2chain.rc |
Stopped in run 4186 (coordinator update of 07:40 PST: no further v1t job): `land3`, `o2483`.

## Next step, in order
1. When `state/runs/4186/after187.rc` exists: read `state/runs/4186/after187.log` and judge the device run
   (STATE.md "The two landing commits": block0 HiFi2 and no pins, 0 sparse forwards, no switch set, static flicker not
   above job 165's 0.36/0.27). If the chain submitted another job on its own (a preempt), wait for it the same way.
2. Land (a) from `land-a`, then (b) from `land`: `ttp push --detach`, `ttp note "landed: <sha> ..."`, one note to
   sulphur per landing (text plan in STATE.md).
3. The shas into DIFF.txt and TABLE.txt; obligation receipts; final hand-off with the chat message, the cells and the
   self_check line.
