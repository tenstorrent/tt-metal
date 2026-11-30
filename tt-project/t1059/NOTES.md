# t1059 notes (bug hunt row 1: HyperFlow 8 steps and LightX2V from ltx-rt, fine-noise measures)

State at 13:52 PST 11-30 (run 3849):
- Tree: ltx-rt 8f79ff9811f4b75d5310d3cafb52e41ce23fdb2c. Python from the snapshot /home/smarton/fasth3/data/t1059/tree-8f79ff9811f4,
  binaries from worktrees/t889 (ttnn and tt_metal equal to that head; run1059.sh checks it). No build was needed.
- Rule written first: RULE.txt (commit a9ec2dfe19cd). Never rewrite it. Fur window is 128x128 (the size that
  reproduces the reference numbers), not the rule text's 96x96; thresholds unchanged.
- References re-measured with the chat agent's tools: exact match (meas/refs-*.jsonl in the data folder):
  Chili tex_ratio 0.447, fur 2.13 / 3.27, whole frame 1.90 / 3.47; our Mystic 8 dense 0.470, 3.62 / 5.68, 2.26 / 3.94.
- Chain: `chain1059.sh <sha> chain1059 hf-default hf-exact lx-default lx-exact` (detached as chain1059 from run 3849):
  one 600 s broker job a label, at most 4 jobs. Lines in chain1059.results; end in chain1059.done.
  Clips: /home/smarton/fasth3/data/t1059/out/8f79ff9811f4-<label>/ (<name>.mp4 = the /v1 export, lossless/, crf17/,
  frames/, noise/, results.jsonl, setup.jsonl). After each job post1059.sh makes meas/stills/<name>-f100.png and the
  whole-frame measures meas/<name>.<export>.{tex,band-whole}.json, and copies the start noise to
  /home/smarton/fasth3/private/fine-noise/noise/.

Next steps:
1. Per clip: read meas/stills/<name>-f100.png, pick the fur window (128x128) and the shelf-edge window (96x96 corner)
   BEFORE reading any measure of it; write them to windows.json; never move them.
2. `fasth3-cpu bash score1059.sh` (fur-window bandnoise on the three exports, look.py sheets, table).
3. Per cell: `ttp note "result: <cell> tex_ratio T; bandnoise fur F / A, whole frame F / A; sheet <path>; clips <paths>"`;
   fur F <= 2.13 at lossless on seed 42: a note starting `result: ABSENT` at once.
4. ROW1.txt, index.html, sheets and clips in /home/smarton/fasth3/private/fine-noise/row1-ltx-rt/.
5. `ttp obligation progress o278 "<evidence>"` every 2 h; `ttp obligation receipt o278 "<evidence>"` once ROW1 is checked.
6. result.json: cells hyperflow-default, hyperflow-dense-exact, lightx2v-default, lightx2v-dense-exact; no_push.

## State at 13:57 PST 11-30
- Job 710 (hf-default) ended clean in 255 s with 6 clips: the two cells' clips (hf-served-default s42, s43) and the
  bisect arms hf-served-dense and hf-served-sol for both seeds. Defaults resolved at run time: 8 forwards = 2 low-res
  dense (latent 32x56) + 3 dense + 3 Sol-Attn sparse (record dense_steps DDDDDSSS, first two with first_stage true),
  Euler, step cache default '', shifts 12 / 3, the file's 9-point grid. The denoise is bucketed but NOT traced
  (trace_denoise false: the 4x8 preset traces none; LTX_TRACED is read by no H3 code). ROW1-tail.txt says so.
- Job 712 (hf-exact) queued at 13:55 PST behind #1048's job 711. lx-default and lx-exact follow from the chain.
- post1059.sh runs after each job by itself (stills, tex and whole-frame measures in /home/smarton/fasth3/data/t1059/meas).
- Windows go in windows.json, placed on meas/stills/<name>-f100.png BEFORE any measure file of that clip is opened.
  Placed so far: see windows.json. Then `fasth3-cpu python_env/bin/python -I score1059.py` (rerun skips what exists),
  a `ttp note "result: ..."` per cell, `ttp obligation progress o278`, then ROW1-head.txt, `python -I row1059.py`,
  the receipt and result.json.

## State at 14:15 PST 11-30
- HyperFlow is done: jobs 710 and 712 clean, all eight clips scored (meas/table.json), both cells noted (14:02 and
  14:08 PST; hyperflow-default with `result: ABSENT`, seed 42 fur F 1.90), sheets looked at, ROW1-head.txt written
  (HyperFlow answer, LightX2V marked as not in), ROW1.txt + index.html + tables.txt built by `python -I row1059.py` in
  /home/smarton/fasth3/private/fine-noise/row1-ltx-rt/ (8 videos, 46 links checked).
- LightX2V: lx-default is blx04 job 719 (submitted 14:04 PST, first in the queue at 14:12 PST behind #1048's job 718);
  the chain (`chain1059`, log and rc in tt-project/state/runs/3849/) submits lx-exact after it. chain1059.results
  gets one line a job; post1059.sh writes meas/post-lx-default.done and meas/post-lx-exact.done.
- Next, once state/runs/3849/chain1059.rc exists:
  1. chain1059.results: both lx lines `status=completed exit=0`. A failed job: its last 20 log lines and first error
     line before any cause.
  2. out/8f79ff9811f4-lx-default/results.jsonl and setup.jsonl: 4 forwards, dense flags by forward, sigmas, Sol
     schedule, ring LoFi, step cache, noise sha equal in both arms; correct ROW1-tail.txt's LightX2V "ran" and
     "differences" lines to what the records say.
  3. View meas/stills/lx-*-f100.png, add each clip's fur (128x128 corner) and edge (96x96 corner) windows to
     windows.json BEFORE opening any measure of it; commit windows.json.
  4. `fasth3-cpu python_env/bin/python -I tt-project/t1059/score1059.py`; view sheets lx-s42-fur/edge, lx-s43-fur/edge.
  5. `ttp note "$(python -I cellnote.py lx-served-default)"`, the same for lx-exact-dense, a bisect note for
     lx-served-dense; `ttp obligation progress o278`.
  6. ROW1-head.txt: replace the "so far" parts with the final answer for both models and the direction line of
     RULE.txt; `python -I row1059.py`; check the page; `ttp obligation receipt o278`.
  7. Fix the stale "traced" comments in run1059.sh line 13 and drive_t1059.py line 7 (temp file + rename, chain ended).
  8. tp-commit, `tp-commit --check`, result.json (cells, no_push, message with the table).

## State at 15:10 PST 11-30: finished
- All four jobs clean (blx04 710, 712, 719, 723; no more device jobs: the cap of 4 is used). All 14 clips scored at
  three exports (meas/table.json); four cells and the LightX2V bisect arm noted; obligation o278 receipt recorded.
- By the rule (fur F, lossless): hyperflow-default 'weaker, seeds differ' (1.90, 2.85); hyperflow-dense-exact
  'unclear' (2.88 on the line, 2.85; the AI look does not see it); lightx2v-default 'unclear' (2.91, 2.92: 'yes' by
  0.04, the AI look does not see it); lightx2v-dense-exact 'weaker' (2.65, 2.77). References: Chili 2.13, our Mystic 8
  dense 3.62, line 2.875. No clip reaches Mystic's level at either export; dense + exact takes 5 to 9% off LightX2V's
  fur F and nothing off HyperFlow's.
- Final ROW1.txt (= ROW1-head.txt + tables + ROW1-tail.txt), index.html (14 videos), sheets, clips, stills, measures:
  /home/smarton/fasth3/private/fine-noise/row1-ltx-rt/. Rebuild: `python_env/bin/python -I tt-project/t1059/row1059.py`.
- The stale "traced" comments in run1059.sh and drive_t1059.py are corrected (the bucketed denoise is not traced).
- Nothing lands on ltx-rt (no_push). Open question left for the tt-metal main row (task #1060): both models still read
  over Chili; main from the same start noise says whether that is the models or the tree.
