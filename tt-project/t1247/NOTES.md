# Task 1247 notes (final state, run 4571, 11:20 PST 2026-12-03)

Finished. Nothing is left to do in this task; no job of ours runs or waits on blx04. A further task on this line
(1205 -> 1226 -> 1244 -> 1247) needs a new go decision by the coordinator.

## Result
- Arm P (a tone reference per scene, chosen by what the frame shows): not rendered. The CPU go check said NO GO: no
  chooser form separates the two ex6 scenes (margins: c1-32 -0.290, c1-16 -0.368, c2-32 -0.413, c2-16 -0.524; +0.10
  needed). So the per-scene pick is none (RULE.txt).
- Arm G (reset when far as a guard, `mrlev085`): the one rendered chain. blx04 job 471, 10:33-10:38 PST 12-03, exit 0,
  tree ltx-rt 51a4e808fa4c, clips lxhc-ex6_mrlev085-k2..k8 (seeds 45-51), clip 1 = lxhc-ex6_a-k1 of task 1226.
  The guard reset on 7 of 7 hops (guard-1247.txt). Pass line of RULE.txt d met: no clip visibly soft beside the
  as-served chain's by the look (LOOK.txt; an AI read stills, nobody watched the motion), ex4 unchanged (cited from
  task 1244). Not a remedy: mountains scene D 0.42 -> 0.60 (S2 1.43 MISS), S3 MISS; clip 8 / clip 1 = 2.13.
- Nothing is proposed for serving. Note to sulphur, data only: 94db6e8490c476a3 (note-sulphur.txt, sent 11:15 PST).
- Report: /home/smarton/fasth3/private/lx-chain-runaway/REPORT.md, section N3 (text: SECTION-1247.md here). The report as
  it stood before: REPORT-1244-0852.md beside it.

## Files
- Here: RULE.txt (e8c888e961e4, never changed), labels.txt, labels-g.txt, cpu1247.{py,json,txt}, drive_t1247.py,
  fold1247.py (commands: table, guard, sheets, pair, early), rows.json, rows-1247.txt, guard-1247.txt, LOOK.txt,
  SECTION-1247.md, note-sulphur.txt, chain1247.* (the chain's record: one job, 471).
- Report folder /home/smarton/fasth3/private/lx-chain-runaway/t1247/: the texts above, pairs/
  t1247-ex6-chainpair-as-served-vs-reset-when-far.mp4 (B left, G right), sheets/ (the stills that were read).
  Ledger entry #7204.
- Data: /home/smarton/fasth3/data/t1247 (0.9 G: client mp4s, pngs, json, npy; ledger entry #7203). It stood at 11 G for
  about 10 minutes after the chain (yuv dumps and the task's own jit cache, since deleted): over the spec's 5 G.
- Read only, never deleted: /home/smarton/fasth3/data/t1226/out/lxhc (chains B and C).

## Limits
One chain, one start picture, one seed list, 4 clips a scene. Chooser result on 20 kept frames. Guard thresholds (5
levels, 0.9..1.1) not tuned. The chain says nothing about a hop where the guard lets a match run. No VBench run was
ordered or made. Device use: 1 job of the 4 allowed.
