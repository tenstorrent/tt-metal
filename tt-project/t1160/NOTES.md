# Task #1160 notes (LightX2V against HyperFlow at frame 120, 1344x768, base H3: clip length or picture size)

Times are PST (host clock is UTC, PST = UTC-8). Written 12:30 PST 2026-12-02, run 4241.

## Done
- Step 0: the notes fix in `/home/smarton/fasth3/private/hyperflow-8fwd/DIFF.txt` (dated correction, lines 228-234).
- Step 1: the rule, written 11:47 PST before any clip existed and not to be rewritten:
  `/home/smarton/fasth3/private/hyperflow-8fwd/RULE-SIZE-LENGTH.txt`
  (sha256 3782fab73cdebb4e5fb6ca26b81beb36dbe43de7d501d7725c9a47c525d9535d). Later changes only as dated lines at its end.
- Step 2: four chains on blx04, ltx-rt head 4e1ea29b1714 (build in worktrees/t1140-land, build commit e73131f2687c),
  tree defaults, case ex4 start frame, seed 44. One job a chain, 600 s, preemptable:
  - hf124 (HyperFlow 8 forwards, 124 frames): blx04 job 253, in the line since 11:52 PST
  - lx124 (LightX2V 4 forwards, 124 frames): blx04 job 254, since 11:54 PST
  - hf243 (HyperFlow 8 forwards, 10 s): blx04 job 256, since 11:55 PST
  - lx243 (LightX2V 4 forwards, 10 s): not in the line yet. First the 3-jobs-a-task limit, then the submit hold
    `tt-project/state/holds/blx04-brokerfix-1202.hold` (coordinator update 12:10 PST: our submits get exit 75 until
    14:00 PST while the broker fix installs in sulphur's 13:00-14:00 PST window). The chain retries every 60 s.
  Chain files here: `<name>.log`, `<name>.state`, `<name>.ran` (job ids that count), `<name>.results`, `<name>.done`.
  Records and frames: `/home/smarton/fasth3/data/t1160/out/<label>/<label>-ex4s-n<frames>-f<8|4>-a-s44.{json,yuv}`.

## Running while no worker is here: after1160.sh (detached as t1160-after, pid in after1160.pid)
It judges nothing. It
1. waits for the four chains; a chain whose job ended before our run script printed a line (dropped from the line by
   the broker restart) is started again, at most twice a chain, and that job is taken out of `<name>.ran` (it is no
   job of the task's 6); it notes each such drop;
2. writes a progress line (job ids, states, paths) as a note and on obligations o413 and o440 about every 90 min;
3. reads each kept pair with post1160.py into `/home/smarton/fasth3/private/hyperflow-8fwd/size-length/`
   (clips, look, diff, stills, crops, diffstills, sheets, pairs, numbers.json, rows.txt, index.html);
4. submits the tt-metal main pair at 10 s (chains mhf243, mlx243) only where the rule gives 10 s whatever the crops
   say: all four chains ended 0 in 4 jobs, both pairs like for like, and the 124-frame pair's R120 under 1.25;
5. writes `after1160.done` with one line. Its log: `after1160.log`; the reads' log: `after1160.post.log`.

## What the result means
The rule file decides. R120 = LightX2V / HyperFlow whole-frame sharpness at frame 120 on the lossless row; 1.25 or more
needs the crops to agree before it is called a gap. Gap at 10 s only: clip length. Gap at both: picture size.
The post1160.py test ran on task #1151's older clips only (script test): none of its numbers are results.

## Next step at the wake
1. `cat after1160.done after1160.log`; each chain's `.done` and `.results`. A failed job: quote the last 20 lines of its
   broker log (`/var/log/tt-device-broker/*_<id>.log`) and its first error line.
2. Check `numbers.json`: `pair.same` and `void` of both pairs (same commit, start picture, seed, start noise).
3. Open the sheets, crops and difference stills at frames 24 and 120 myself before quoting a number; decide by the rule.
4. If the script did not submit the main pair, launch it for the case the rule names (10 s if both or neither):
   `T1160_RUN=runm1160.sh T1160_TREE="tt-metal main" T1160_SHA=ef845e9eb28a370e7f7c19f3cba6dd46803dddc5 ttp detach mhf243 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1160/chain1160.sh mhf243 mhf n243 -`
   and the same with `mlx243 mlx n243` (124 frames: `mhf124 mhf n124`, `mlx124 mlx n124`). Then
   `fasth3-cpu $PY -I -B post1160.py <result folder> pair-main-10s=<mhf record>,<mlx record>` from
   `/home/smarton/fasth3/data/t1160/tmp`. At most 6 jobs in all.
5. Append the rows to `/home/smarton/fasth3/private/hyperflow-8fwd/TABLE.txt` as a new section; write one line on the crops.
6. Receipts: `ttp obligation receipt o413 "<evidence>"`, `ttp obligation receipt o440 "<evidence>"`.
7. Clean up: the `.yuv` frames, `/home/smarton/fasth3/data/t1160/jit`, `jit-main`, `dit_cache*`, `tmp`;
   ledger entries 6978 (data folder) and 6979 (result files); `tp-commit --check`.
