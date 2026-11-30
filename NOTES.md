# t1039: LCM sampler (order msg 1829, obligation o302, due 2026-11-30 10:00 PST)

Times in PST. Branch `ttp/t1039-lcm-sampler-for-10eros-max-v1-turbo-and-`. Result folder
`/home/smarton/fasth3/private/lcm-sampler/` (LCM.txt holds the tables), raw data `/home/smarton/fasth3/data/t1039/`.

## State at 04:35 PST 11-30 (run folder `tt-project/state/runs/3783`)
- comfy-check: **yes**. Rule written first: `tt-project/t1039/RULES.txt` (never rewrite it).
- All four cells **keep Euler** (floor25 miss): v1t-8f 0.490/0.441, 7 of 12; v1t-6f 0.324/0.322, 2 of 4; mystic-8f
  0.434/0.460, 2 of 4; mystic-6f 0.395/0.359, 3 of 4 (gain 0.036 against 0.108). LCM.txt lines 1-6 are final.
  Result notes sent (v1t 03:04-03:22 PST, Mystic 04:13 PST). Looks of all pairs done by the AI on stills.
- Updates 03:32 and 04:06 PST: the sampler lands now as an opt-in switch only, Euler in every cell, no default changed.
  - Landing head `0447200545762321ce1fbd139bd5cc2b919c175c` (one commit on origin/ltx-rt 14ba7cfd9dda, 198 added
    lines under models/), branch `...-land`, checked out in its own worktree `tt-project/worktrees/t1039-land`.
    `ttp checks` and `ttp push --detach` run from that worktree; remove it (`git worktree remove`) after the push ends.
  - Lean lane on that head: pass (`runs/3783/ponytail.json`).
  - Device run on that head: blx04 job 607 (chain `chainsw`, label `v1tswitch`: case 1 seed 42 at 8 forwards, switch
    unset and `=lcm`); its check lands in `lcm-sampler/switch_044720054576.json` and `tt-project/t1039/chain1039s.results`
    (`Switch check: pass` wanted: unset ran Euler = the measured Euler clip, lcm = the measured LCM clip).
  - After the landing: `ttp note "landed: <sha> ..."`, then the note to sulphur (switch name, Euler unchanged, numbers
    both ways, pairs page, no default changed).
- Held: the 8-forward default for the v1t file, `2c43806c270c` on local branch `ttp/t1039-held-v1t-8f-default` (never
  pushed; patch `tt-project/t1039/commit2-v1t-8f-default.patch`; job 594 evidence in `chain1039d.results`). It lands
  only on the user's word: rebase onto the landed switch commit, a fresh default-path run, the lean lane.
- Update 04:06 PST (f), message id 1848: shimmer facts on our clips. `tt-project/t1039/p90.py run` (detached as `p90`)
  writes `lcm-sampler/{shimmer,shimser,luma}.jsonl` and `P90.txt`; a `result:` note when they exist, with the
  still-camera caveat; P90.txt and the per-case luma go into LCM.txt and the page. RULES.txt is not rewritten.
- `judgem` (detached): Mystic logo and rule with the checked boxes (`lcm-sampler/logo/boxes.json`).
- `table1039` (detached from run 3771) still scores VBench through `fasth3-score`; it gates nothing after the floor25
  miss and ends with a rule and page rerun.

## Code on the branch (not on ltx-rt)
- `8c6b0079adf1` LCM sampler behind `MINIMAX_H3_SAMPLER=euler|lcm`, Euler by default (`policy.SAMPLER_LCM_DEFAULT` empty).
- `fd5c6682578` the lean review's two fixes: the noise seed wraps at 2**64; LCM with step endpoints (HyperFlow) raises.
- `92511d28a96` the seed as one helper, `MiniMaxH3Scheduler.lcm_noise_generator(seed)`, with its test.
  Host suite on it: 270 passed, 1 skipped. The endpoints refusal has no test of its own.
- The landing head is these three squashed into one commit on origin/ltx-rt (same tree under models/).

## Probes
- `ttp detach --check tt-project/state/runs/3783/{p90,judgem,chainsw}.rc`
- `ttp checks --result tt-project/state/runs/3783`
