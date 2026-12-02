# Task 1125 NOTES (08:50 PST 12-02, end of run 4186)

## Run 4196 (08:58 PST 12-02): job 187 judged, the push started
- blx04 job 187 (default path on landing head 946933ca6e94, no switch set): PASS by the criteria written before it ran. 0 sparse forwards on both clips, `switches {}`, block0 `ff1_mm` HiFi2 and `ff1_pins` false (the driver could not read `qkv_mm` and `agmm`; `sdpa_mm` printed None), steady forward 2.25 to 2.30 s. Hedgehog f8 seed 44: static text 0.35, leaves 0.25, still 0.36 (job 165: 0.36 / 0.27 / 0.39); sharp f0 1.02, f24 0.96, f120 0.97; luma f0 -6.4. Final latent against job 165: PCC 0.99152, not bit-equal, cause not found (not a criterion). Log: `tt-project/state/runs/4186/after187.log`.
- Push: `ttp push --detach` from `/home/smarton/fasth3/data/t1125/land` at 08:51 PST, both commits in one push, each its own commit (the harness refused (a) alone: no checks pass recorded on 9d86674d8c in its worktree, and `--land` needs a passed review). Marker `tt-project/state/pushes/t1125-20261202-165130-2747068.json`.
- After the push: `tt-project/t1125/settle1125.sh` (the hand-off's `on_pass_cmd`): landed notes, one note to sulphur per commit, shas into DIFF.txt and TABLE.txt, the final hand-off from `settle1125.result.tmpl.json`. Its markers: `/home/smarton/fasth3/data/t1125/settle/`. If it exits 1, its last line says why; fix that and run it again (it skips what is done).
- Still running, unread: r2chain (run 4134), the ComfyUI text-scene reference; `tt-project/state/runs/4134/r2chain.rc`. The final hand-off carries a follow-up that reads it.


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
