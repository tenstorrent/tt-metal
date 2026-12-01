# t1064: Chili's pipeline (what Chili runs between prompt and file)

no_push: measures, emulation, tables only. Nothing lands.

Deliverable folder: /home/smarton/fasth3/private/fine-noise/chili-pipeline/ (RULE.txt, CHILI.txt, index.html, sheets/, clips/)
Scratch: /home/smarton/fasth3/data/t1064/ (series/, enc/, maps/, look/, arms/)
Run pattern: `PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; timeout 280 tt-project/harness/bin/fasth3-cpu $PY -I tt-project/t1064/<script> ...`

## State at 17:20 PST 2026-11-30 (run 3869, after the host reboot of about 16:42 PST)

Step 1 (chili-rhythm): done and judged. Answer C by RULE.txt (written before any measure).
- rhythm.jsonl (8 clips), spectrum.jsonl (8 clips) in the deliverable folder.
- Chili adds no frames: weak-phase blend residual 0.96 / 0.92, 0 duplicates, AM3 0.997; owl and alley have no rhythm
  (W3 0.996, 0.982). Encoder not the cause (ours encoded with Chili's x264 settings: W3 0.856 -> 0.853, 0.814 -> 0.810).
- The rhythm is stepped motion in the model's frames (Chili seed 42: 1.35, 0.99, 0.27 px per frame by phase; ours
  0.38, 0.36, 0.29), fixed phase all clip, not locked to the 17-frame decode chunks.
- Fur gap: none of it (Chili's strongest-phase fur F 2.39 / 2.10, at or below 2.4).
- What differs: fur 1-3 px detail amount A 5.82 / 5.25 (ours) against 3.27 / 3.02 (Chili); Chili's hedgehog clips hold
  about half our power above 0.3 cycles per pixel on the whole frame, a fifth in the fur, soft roll-off.
- Same-seed clips are different compositions (AI look on stills: Chili frames closer).
- `result:` note sent 17:18 PST; `ttp obligation progress o349` sent 17:18 PST.

Left: look.py ghost sheet; step 2 (emulate arms, emulate1064.py); step 3 (items table, note to sulphur); step 4
decision; CHILI.txt, index.html; ledger entries; `ttp obligation receipt o349`; result.json.
