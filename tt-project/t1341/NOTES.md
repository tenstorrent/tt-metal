# t1341: ErosMax 768x768 4 s two passes, still-pixel luma mark re-read at the last frame

Done 07:03 PST 2026-12-05. CPU only, nothing rendered, no device job.

## Decision
ErosMax 768x768 4 s stays on FastH3's two-pass shapes list
(`/home/smarton/fasth3/private/two-pass-shapes/TABLE-SHAPES.txt`, not changed). No note to sulphur.

Why: with the still set picked at frame 106 (rule written first, 06:58 PST, in
`/home/smarton/fasth3/private/two-pass-shapes/three-seeds-same-export/RULE-LUMA-PERFRAME.txt`), the set common to
both arms is 1.9%, 0.9% and 3.6% of the frame (seeds 42, 44, 43), under the rule's 5% on 3 of 3 seeds, on both
exports. The rule says: 2 of 3 too few, the mark cannot be read on still pixels at that frame and the shape stays.

## Rows (stored levels 16-235; + = two passes further from the picture)
| cell | table reading (printed) | per-frame reading | one pass offset | two passes offset | set share |
|---|---|---|---|---|---|
| s42-plain | +14.01 (+14.0) | +43.71 | +4.37 | +48.08 | 1.9% |
| s44-plain | +4.10 (+4.1) | +33.50 | +12.51 | +46.01 | 0.9% |
| s43-plain | +10.12 (+10.1) | +27.13 | +17.50 | +44.63 | 3.6% |
| s42-sharp | +13.95 (+14.0) | +43.95 | +4.95 | +48.90 | 1.9% |
| s44-sharp | +3.94 (+4.0) | +32.09 | +11.54 | +43.62 | 1.0% |
| s43-sharp | +9.85 (+9.8) | +27.13 | +17.96 | +45.09 | 3.6% |

Table means: plain +9.41, same export +9.25. Per-frame mean: none, no seed counts.

## Side figures (decide nothing)
- Only 2% to 10% of the table's still set (picked at frames 8 and 24) is still at frame 106.
- Whole frame at 106 (one pass / two passes): s42 -11.3 / +6.7, s44 -14.3 / -0.9, s43 -13.6 / -4.6: one pass is
  darker than the picture, two passes are closer.
- AI look at the sheet: at frame 106 neither arm shows the start picture's scene (sign gone, plants and a window
  instead); the set is specks plus a top-left patch where the clips show a window and the picture a green sign.

## Files
- script: `tt-project/t1341/perframe1341.py`, table writer `tt-project/t1341/table1341.py`
- in `/home/smarton/fasth3/private/two-pass-shapes/three-seeds-same-export/`: `RULE-LUMA-PERFRAME.txt`,
  `TABLE-LUMA-PERFRAME-1341.txt`, `rows-perframe-1341.json`, `perframe-1341.log`,
  `sheet-perframe-sq768x768-4s-s42-sharp-f106.png`

## Not checked
No person watched the clips or the sheet; no VBench; only this shape; exported clips read, not lossless frames.
