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
