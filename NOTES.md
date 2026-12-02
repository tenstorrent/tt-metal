# Task 1125 NOTES (08:15 PST 12-02, end of run 4186)

Full state, the table of what is rendered and where, and the landing steps left: `tt-project/t1125/STATE.md` (project
root, top section). This branch holds notes only. The code change is on branch `ttp/t1125-land`, worktree
`/home/smarton/fasth3/data/t1125/land`, head 7d7e9f1d56b6 (ltx-rt 07d96d4d2f21 + one commit). Not landed: checks,
ponytail lane and slop pass on it; only its default-path device run and the push are left.

## Do not touch while r2chain runs
No rebase, checkout or reset of this worktree: r2chain.sh reads the converter from it.

## Detached jobs
| name | run | what | done when |
|---|---|---|---|
| land2 | 4177 | chain watching blx04 job 187 (arm B of order 2483: alley f8 e s6, optional ex4i f4 e s44, alley f4 e s6) | state/runs/4177/land2.rc |
| o2483 | 4177 | after land2.rc: exports, method.py on the hedgehog 4-forward pair, face crops on the alley pairs -> `/home/smarton/fasth3/private/turbo-sampler/pairs/o2483/`; log o2483.log | state/runs/4177/o2483.rc |
| land3 | 4186 | `t1125/land3.sh`: after land2.rc, the arm B clips job 187 did not keep (chain ob, o2483b.log), then the default-path run on the landing head (chain land3, label v1t.L) | state/runs/4186/land3.rc |
| r2chain | 4134 | ComfyUI CPU reference, text scene c4 (about 10:30 PST) | r2chain.rc |

## Next step, in order
1. When `state/runs/4177/o2483.rc` exists: read `state/runs/4177/o2483.log`; notify each new pair (both paths,
   method.py numbers for the hedgehog 4-forward pair, the face crops at frames 150-154 for the alley pairs and what
   they show, steady forward seconds and switches from the `[o2483] record` lines; say an AI read stills and nobody
   watched motion). A pair that shows the gain: tell sulphur. Pairs that land3's chain `ob` renders later come with
   `t1125/o2483b.log`.
2. When `state/runs/4186/land3.rc` exists: read `/home/smarton/fasth3/data/t1125/out/v1t.L/` (STATE.md "The landing
   commit"), then land: ponytail record for 7d7e9f1d56b6 in the run folder, `ttp push --detach` from the land worktree,
   `landed:` note, note to sulphur.
3. Add the new pairs and the landing sha to DIFF.txt and TABLE.txt; obligation receipts; final hand-off with the chat
   message, the cells and the self_check line.
