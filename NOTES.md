# Task 1125 NOTES (07:37 PST 12-02, end of run 4177)

Full state, the table of what is rendered and where, and the landing steps left: `tt-project/t1125/STATE.md` (project
root, top section). This branch holds notes only. The code change is on branch `ttp/t1125-land`, worktree
`/home/smarton/fasth3/data/t1125/land`, head 4141754e7513 (ltx-rt 07d96d4d2f21 + one commit). Not landed.

## Do not touch while r2chain runs
No rebase, checkout or reset of this worktree: r2chain.sh reads the converter from it.

## Detached jobs
| name | run | what | done when |
|---|---|---|---|
| land2 | 4177 | chain watching blx04 job 187, re-planned in place (replan.txt) to `v1t.b`: alley f8 e s6, optional ex4i f4 e s44 and alley f4 e s6 | land2.rc |
| o2483 | 4177 | after land2.rc: post1125.py v1t.b, method.py on the hedgehog 4-forward pair, face crops on the alley pairs -> `/home/smarton/fasth3/private/turbo-sampler/pairs/o2483/`; log o2483.log | o2483.rc |
| r2chain | 4134 | ComfyUI CPU reference, text scene c4 (about 10:30 PST) | r2chain.rc |

## Next step, in order
1. Now, not waiting on the job: fix the ponytail finding on `ttp/t1125-land` (STATE.md "The landing commit"), amend,
   CPU tests, tree copy, submit the default-path device run on the new head (chain name `land3`, label `v1t.L`, plan
   `ex4i-10-f8-t-s44`, `T1125_SHA=<new head>`), `ttp checks --target origin/ltx-rt --worktree <land> --detach`,
   ponytail lane again.
2. o2483.rc: read `state/runs/4177/o2483.log`; notify each pair (both paths, method.py numbers for the hedgehog
   4-forward pair, the face crops at frames 150-154 for the alley pairs and what they show, forward seconds and
   switches from the `[o2483] record` lines; say nobody watched motion). A pair that shows the gain: tell sulphur.
   If job 187 kept only part: one more chain for the missing tokens (`chain1125.sh ob v1t.b <tokens> - 2`,
   T1125_SHA=3159993419c835d11bfd3161d1c3a7cc22552e8c).
3. Land (checks, ponytail pass, slop, device run read, `ttp push --detach`, `landed:` note, note to sulphur).
4. Deliverables: DIFF.txt sections, TABLE.txt, pairs, the four-column sheet, obligation receipts.
