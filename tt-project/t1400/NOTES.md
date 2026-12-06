# Task 1400 notes for the next run (same text as STATE.md at 01:55 PST)

- Rule: /home/smarton/fasth3/private/blur-textonly/motion2/RULE-MOTION2.txt, sha256 c1afe0c0...9d60 (01:35 PST, before any clip).
  Addition 1 (RULE-MOTION2-ADDITION1.txt, sha256 2411230e...f898, 01:55 PST, still before any clip): the look also says
  "repainted or cut" a clip; a miss of line (b) with more such clips in the tree request is "not decided", never a hold.
- Scenes: s1 = ex6 (woman and yak, camera orbit, the case's own prompt); s2 = ex5w (store picture of ex5, this task's
  prompt tt-project/t1400/prompt-ex5w.txt: the customer walks out to the right).
- blx04 jobs: 247 (s1, chain m2s1) and 248 (s2, chain m2s2), submitted 01:39:41 PST, 600 s limit, preemptable.
  Chain files: tt-project/t1400/m2s1.* and m2s2.* (.done = ended, exit code inside; .results = the lines).
- Detached in run 5039: chain1400s1, chain1400s2 (the chains) and after1400s1, after1400s2 (after1400.sh: waits for the
  chain, WAIT20 note, post1400.sh, note "ROWS motion2-early <scene>", two VBench lists a scene on exabox, table again).
  Markers in the result folder R=/home/smarton/fasth3/private/blur-textonly/motion2: post-<scene>.done, vb-<scene>.done.
- Clips: /home/smarton/fasth3/data/t1400/out/<scene>/<scene>-<case>-10-<tree|text>-s<seed>.{json,yuv}; exports R/clips.
- Rows: R/ROWS-<scene>.txt (measure1400.py table <scene>), numbers R/table-<scene>.json, pairs R/pairs, sheets R/look.

## Left to do (a model run)
1. Per scene, once post-<scene>.done exists: view R/look/<scene>-s42.jpg, -s43.jpg, -s44.jpg (and frames of the pairs when
   a sheet is unclear), write R/look-<scene>.json: {"tree-s42": {"asked_motion": true|false, "repaint": true|false,
   "note": "..."}, ..., "text-s44": {...}, "note": "other asked actions"}, then
   python_env/bin/python -I -B tt-project/t1400/measure1400.py table <scene> > R/ROWS-<scene>.txt and post the note
   "ROWS motion2 <scene>" (frame-difference rows, look, detail, flicker, luma, seconds, pairs; no TT Console clip).
2. Once vb-<scene>.done exists (6 scores): table again, note "ROWS motion2-vbench <scene>", verdict by the rule.
3. Holds: ttp note --reply 225e7f3275c94fe1 "<rows> [Authored by AI]" a scene, then note "ROWS sulphur-note motion2 <scene>".
   Misses or not decided: no note to sulphur, rows and pair paths to the coordinator.
4. ttp obligation progress o497 / receipt o497; tp-commit --check; result.json with the chat message.
