# Task 1334 notes (Mystic 0.25 two passes against TT Console's fur-window detail row)

State at 07:45 PST 2026-12-05 (run 4857): finished, hand-off written. No tree change (`no_push`).

- Rule files (each written before the clips it judges were read; never rewritten, only dated additions) in
  `/home/smarton/fasth3/private/blur-mystic/`: `RULE-MYSTIC.txt` (06:07 PST, whole frame, the second view),
  `RULE-MYSTIC-ADD-1.txt` (06:31 PST, the pass verdict: fur window BOX=100,330,320,240, MARGIN 16, raw export,
  three-seed mean at frames 8 / 24 / 120 at or above 2.09 / 2.15 / 2.01; sharpen-only = miss; strands look;
  flicker; pose jump at frames 1-2; luma, head row, sound), `RULE-MYSTIC-ADD-2.txt` (07:25 PST, the Chili read).
- Step 0 (kept frames): only seed 44 of blx04 job 615 under `/home/smarton/fasth3/data/t1302/out/v1tm025/`;
  `/home/smarton/fasth3/data/t1312` does not exist.
- Device job: blx04 job 750 (600 s, preemptable), completed exit 0, 14 clips kept under
  `/home/smarton/fasth3/data/t1334/out/v1tm025` (ledger #7379, ends 2026-12-12): C = start picture 8+3 (served),
  A = 8+4, F = first+last 4+3, D = one pass 8 Euler for seeds 42, 43 (seed 44's is job 615's). Seed 44's C clip is
  job 615's clip again (crc32 30d86deb).
- Rows: `TABLE.txt` (sections 1-11 and VERDICT ARITHMETIC), `rows.jsonl`, `pairs.jsonl`, sheets in `sheets/`,
  playable pairs in `pairs/`, background rows in `bg/`. Chili read: `chili/CHILI.txt`, `chili/common.jsonl`,
  `chili/sheets/`, tool outputs `chili/{pf-fur,pf-m16,pf-m0,first,bd}/` (scripts `chili1334.sh`, `chili1334.py`).

Verdicts (fur line 2.09 / 2.15 / 2.01 on the raw export, 3-seed mean f8 / f24 / f120):

| arm | raw | sharpened | verdict | s per clip |
| --- | --- | --- | --- | --- |
| C 8+3 (served) | 1.06 / 1.46 / 2.06 | 1.71 / 2.38 / 3.51 | not at all (f8 misses even sharpened) | 13.96 |
| A 8+4 | 1.11 / 1.55 / 2.31 | 1.79 / 2.54 / 4.03 | not at all | 15.91 |
| F first+last 4+3 | 1.41 / 1.66 / 1.49 | 2.36 / 2.82 / 2.48 | with the sharpen only = miss | 11.77 |
| D one pass 8 | 0.88 / 1.00 / 1.32 | 1.38 / 1.60 / 2.15 | reference, not an arm | 16.58 |
| Console | 2.39 / 2.45 / 2.31 | | the line's source | |

The look (AI, 2x crops, three seeds) agrees: Console shows single strands, no arm of ours does. No note to
sulphur was due (no arm passes without the sharpen). Recommendation: ship nothing from this task.

Chili read (07:20 PST Update): chat's rows reproduced exactly. Start-picture 8+3 flickers more than Chili on
3 of 3 seeds (ratio 1.71 / 1.55 / 1.61); one pass 8 on 2 of 3 by the judged figure but not by the common still
set (rough: differs by view); two passes widen the gap; first+last 4+3 reads below Chili (0.74 / 0.41 / 0.44).

Faults found and fixed: `post1334.sh` `table()` used `$BASHPID` in a redirect (expands in the forked child), so
its `mv` failed; fixed with a local temp name. The run that was already going kept the old function, so the table
was re-run by hand (`python -I t1334/table1334.py > TABLE.txt.new && mv`).

VBench: the list (`vb/list.txt`, 12 clips) ran through `fasth3-score --list` under a 45 min limit; blx04's four
places were held by other tasks and its exabox job (258305) waited in Slurm's queue. Rows scored are the `VB`
lines of `vb/*.log`; the list resumes where it stopped if started again. No verdict uses VBench. 3 of 12 were
scored at the hand-off (07:55 PST); `vbtable1334.sh` (detached) rewrites `TABLE.txt` when the list ends.

Data on blx04: the kernel cache `/home/smarton/fasth3/data/t1334/jit` (hard links to task 1324's cache files
plus job 750's new kernels) was deleted at 07:50 PST (ledger #7403); the folder is 5.6 G, the kept lossless
frames (ledger #7379, to 2026-12-12). A later job of this task's scripts links its cache again: delete
`/home/smarton/fasth3/data/t1334/jit.linked` first so `prep1334.sh` does it.

For order o497 (07:38 PST Update): only the first+last 4+3 arm touches it. Its measured split and the gap to
8.0 s are in the hand-off (11.77 s a clip; steps 9.53, decode 1.29, picture encode 0.37, sound 0.36). No job
was added for it.
