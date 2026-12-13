# t1789 notes (sheet + first + last with a character in neither picture)

Run dir of run 1: tt-project/state/runs/7073. No push (measurement, tables, notes only).

## Done (14:48 PST 12-13)
- Step 1: fix line in /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md (the paragraph after the Answer table);
  copy /tmp/t1789-fixline.txt; noted as `TABLE lightx2v fix line`. Answer: none is known.
- Step 2: blind spot yes for all three models (the same ex4 sheet, first and last files in task 1786 (ErosMax),
  /home/smarton/fasth3/data/t1543/lxr-rfl (LightX2V) and /home/smarton/fasth3/data/t1524/hfr-rfl (HyperFlow);
  both sheet characters are in both pictures). Noted as `BLIND SPOT`. So three device jobs.

## Decided
- Novel character: the ginger cat with a cream chest of our own clip
  /home/smarton/fasth3/data/flash-still/out/t1762fl-served/t1762fl-served-st3s-n243-f6-t-s42.mp4 (task 1762);
  every 30th frame at /tmp/t1789cat/f01..f09.jpg; the cat is about 100 x 90 px near x 585-700, y 595-690.
- Why it can tell: task 1786's video cell twin, told only "A cat", drew brown / grey / grey-brown tabbies.
  The prompt names "the cat" with no colour; the same text for the cell and its twin.
- Sheet in ex4's form: 1344x768, black bars x 0..143 and 1215..1343, rows y 0..285, 289..485, 489..767,
  mid-row panels split at x 389, 567, 969; panel background grey 210.
- refs = [sheet, first (anchor first), last (anchor last)] -> the sheet is <Picture 1> in the cell.
- Same noise: the tip draws condition noise first (2 blocks twin, 3 blocks cell), so the same seed is not the same
  noise. Hook draw_request_latents in the drivers: in ref mode draw the twin's stream (first, last blocks, video,
  audio) from manual_seed(seed) and the sheet's block from manual_seed(seed + 3000003); record sha256 of the video
  and audio noise in both modes.
- Drivers: ErosMax from tt-project/t1786 (drive1786.py, job1786.sh, send1786.sh, read1786.py); LightX2V and
  HyperFlow from tt-project/t1785 (drive1785.py: new arm, hook at line 637; job1785.sh).

## Next step
Build the sheet and the prompt (inputs under /home/smarton/fasth3/data/ref-cells-erosmax/in-novel), then
RULE-sheet-novel.txt beside /home/smarton/fasth3/data/ref-cells-erosmax/RULE.txt (sha256 noted) before any clip,
then the drivers, then the ErosMax job under `ttp lock yyz2-d30u08`.

## 14:55 PST: sheet, prompt and rule done (4th compaction)
- Sheet built: /home/smarton/fasth3/data/ref-cells-erosmax/in-novel/sheet.png by tt-project/t1789/sheet1789.py
  (cat frames /tmp/t1789cat/f01..f09.jpg = every 30th frame of task 1762's clip
  /home/smarton/fasth3/data/flash-still/out/t1762fl-served/t1762fl-served-st3s-n243-f6-t-s42.mp4; /tmp/t1789-garden0.png =
  frame 0 of /home/smarton/fasth3/data/t1524/hfr-rfl/frames.yuv). Character: a ginger tabby cat with white paws.
- in-novel/ holds sheet.png, first.png, last.png (task 1786's), prompt.txt (one text for cell and twin).
- Rule written before any clip: tt-project/t1789/RULE-sheet-novel.txt = /home/smarton/fasth3/data/ref-cells-erosmax/RULE-sheet-novel.txt,
  sha256 8f296ba3b20e6f7ac40893872e66b7e0d08186df0d081260e25ea8ae385cfd61.
- Next: (1) note the sheet and rule sha; (2) check the order of prepared visual refs (sheet first?) in origin/ltx-rt
  references.py for the same-noise hook; (3) drive1789.py (from t1786/drive1786.py: cell `novel`, prompt.txt, hook on
  pm.draw_request_latents, noise sha256 per row), job1789.sh, send1789.sh, read script; (4) ErosMax job detached under
  `ttp lock yyz2-d30u08`; (5) patched t1785 driver (arm `sht`) for LightX2V and HyperFlow; (6) reads, tables, ROWS/PATHS notes.
