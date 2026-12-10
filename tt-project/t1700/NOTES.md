# Task 1700 notes (state at 09:35 EST 2026-12-10, run 6579)

## Done
- Step 0: stop line not hit (arm C - stock: imaging quality -0.0028/-0.0056/-0.0058, motion smoothness
  -0.0008/-0.0009/-0.0005 on seeds 44/42/43). Spend of tasks 1491+1686+1692+1694+1693 = $182.71 (re-read 1693 at hand-off).
- Commit 1 (cf2f2deacd47): pure renamed copy of task 1693's toolkit.
- Commit 2 (this one): the arm list. New arms lofi-456 (E, key 4,5,6) and lofi-3456 (F, key 3,4,5,6); block letters
  E and F; stages e1 (scene 1 `mos-n243-f6-t`, seeds 44 42 43: fl1700a-stock, fl1700a-lofi-456, fl1700a-lofi-3456,
  then the stock gate against task 1693's stock, latent + frames + audio) and e2 (second scene `sc1s-n243-f6-t` of the
  lane's cases file, coordinator update 08:49 EST: fl1700d-stock, -lofi-56, -lofi-456, -lofi-3456, seeds
  SEEDS1700B default "44 42"; a data read, no rule table; a job that ends with clips missing does not fail the chain);
  seconds plan default `A C E F A C E F`; look folder default /home/smarton/fasth3/private/flash-look-1210b;
  bgsheet1700.py touches the shared sheet only with --sheet. RULE.md is final with this commit: never edit it.
- Checks: selftest1700.py all ok; dry1700.sh chain all ok; bash -n and ttp killscan clean; the CPU job-body dry run
  reached 41 ok, 0 miss before its 280 s timeout (cases C D E G not reached).

## Launched 09:30-09:32 EST (run 6579; commit 2 is df7771699a71)
- yyz2-c21u08: detach `t1700-pic2` = `chain1700.sh e1 pic e2 pic` (2 device jobs), LOCKMAX1700=7200.
  The first try (`t1700-pic`) ended CHAIN_FAIL in 2 s before any box was touched: both chains started together and
  raced on the local tree copy (chain1700.sh:296-300, `rm -rf` + `git archive | tar -x` with no lock). The copy that
  stayed, /home/smarton/fasth3/data/t1700/stage/tree-d9649bb06011, was compared with `git archive | tar --compare`:
  no content difference, 14910 files. Start chains one after the other, not together.
- yyz2-d30u08: detach `t1700-sec` = `chain1700.sh s1` (1 device job; blocks A C E F A C E F). 1 job spare of 4.
- Both wait for the lane lock at the `_stage` step (c21u08 held by ttproject task 11540, d30u08 by tt-buddy task 4670).
- Logs: tt-project/state/runs/6579/t1700-pic2.log, t1700-sec.log; chain folders /home/smarton/fasth3/data/t1700/chain/<box>.
- Ended? `ttp detach --check tt-project/state/runs/6579/t1700-pic2.rc` (and `…/t1700-sec.rc`).
- Change ledger: #9086 (yyz2-c21u08), #9087 (yyz2-d30u08), #9088 (yyz2-c31u02, the rows folder); the look folder's
  entry is still to add when it is built.
- Spend at hand-off of run 6579: about $25 of $50. Keep the next runs lean (no wide subagent edits).

## Next steps (after the chains end)
1. Read $D/chain/<box>/ logs (D=/home/smarton/fasth3/data/t1700): CHAIN_DONE or CHAIN_FAIL; post/STOCK-EQ.txt must say
   equal before e1's rows count. A stage "not done after 1 jobs": send it again once with the spare job.
2. By-eye read FIRST (coordinator update C): a fresh subagent plays the pair videos (dense frame sequence over the whole
   clip plus the difference video) before any numbers table is opened; the rows say how it was made.
3. Picture rows per arm and seed from post/RULE-<arm>-vs-fl1700a-stock.txt (quote only RULE tables: the QUAL tables
   carry task 1634's HOLD/MISS words, qual1700.sh:386-571, which must not reach my rows; update B). `FIRST:` note.
4. Second scene: `bgsheet1700.py` block (still share and ratio_own of C, E, F against fl1700d-stock), `BACKGROUND:` note.
5. VBench: `ttp detach t1700-vb --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list FILE`
   (F not scored if E misses the picture rule on 2+ seeds); vbrows1700.py.
6. Seconds: sec1700.py on the blocks job (steady clips, host load per block, dense forwards' ms); gap to 8.0 s; reconcile.
7. look1700.py -> /home/smarton/fasth3/private/flash-look-1210b; `ttp machines change add` for it; `ROWS` note.
8. Update B: trim dead parts (stagebuild1700.sh, LightX2V/HyperFlow branches in drive_flash1700.py, 1634 path in
   rows1700.sh/qual1700.sh) if under 15 min, else list them. `ttp obligation receipt o569`. result.json with `message`.
