# task 1487: the notes that go out after each push (record of the texts)

Since run 5583 the notes are sent by `notes1487.sh 1|2` (called by `step1487.sh`), with the sulphur texts in
`sulphur1.txt` and `sulphur2.txt` (rows of the second filled in from device-p0c/read.txt, off-arm job 080) and the
obligation line as progress after push 1 and receipt after push 2. What follows is the earlier draft.

## After push 1 (first commit, tested head 15bb9b9ec960)

ttp note "landed: <SHA> minimax_h3: ErosMax two-pass start-picture clips are held at the colour of their own first frame (per-clip chroma trim after the decode; key MINIMAX_H3_CHROMA_RAMP_TRIM, off at 0; device rows on head 15bb9b9ec960 pass; VBench owed, no scoring route off blx04)"

ttp note --to sulphur, text:

FastH3 landed on ltx-rt: https://github.com/tenstorrent/tt-metal/commit/<SHA> (the user's order on ErosMax colours, message id 3815). Nothing to do on your side unless you want it off.
What it does: on ErosMax (v1t) two-pass start-picture clips (10 s, 1344x768) the colour no longer rises over the first frames. A per-clip chroma trim after the decode holds frames 1 onward at the clip's own frame 0. Luma is not touched.
Key: MINIMAX_H3_CHROMA_RAMP_TRIM, on by default. MINIMAX_H3_CHROMA_RAMP_TRIM=0 turns it off; the clip is then byte for byte what the tree gave before.
Cell: ErosMax v1t weights, two passes with the learned upscaler, start picture alone. Other cells do not change: on blx04 the fast stream clip and the HyperFlow 8-step clip came out equal to the base byte for byte.
Rows (blx04, hedgehog start picture, seed 44, tested head 15bb9b9ec960): colour against the clip's own frame 0 at frames 1, 2, 4, 8, 24, 48, 120: on 0.997 1.002 0.999 1.000 0.998 1.000 1.016; off 1.028 1.039 1.044 1.045 1.044 1.045 1.063. Flicker: sign 0.356 against 0.359 with it, leaves 0.290 against 0.292. Fur detail, head dip and background are unchanged. It costs about 0.01 s a clip.
Still owed: VBench (no scoring route off blx04 was up).
[Authored by AI]

Then: ttp obligation receipt o569 "<landed sha, rows file, sulphur note id>"

## After push 2 (second commit; device rows on head 1e107b01c3ec, reviewed and checked head e1004b93bcb6 = the same executed lines, astproof1487.sh; only after push 1 is on origin/ltx-rt, its rows P-1..P-5 pass and the three key-off lines of the rerun read equal)

ttp note "landed: <SHA2> minimax_h3: ErosMax two-pass start-picture clips are held at the colour of the start picture (picture gain on top of the ramp trim; key MINIMAX_H3_CHROMA_PICTURE_REF, off at 0; MINIMAX_H3_CHROMA_RAMP_TRIM=0 turns both off; device rows of blx04 jobs 055 and <off-arm job> on head 1e107b01c3ec; the landed head differs from it in tests and comments only, proven by an ast.dump comparison (python -I) of every changed file under models/tt_dit/pipelines: policy.py reads equal, tt-project/t1487/astproof1487.sh; lean review pass on e1004b93bcb6; VBench is owed: no scoring route off blx04 was up)"

ttp note --to sulphur, text (fill the rows from device-p0c/read.txt):

FastH3 landed a second commit on ltx-rt: https://github.com/tenstorrent/tt-metal/commit/<SHA2> (same order, message id 3815), on top of https://github.com/tenstorrent/tt-metal/commit/<SHA>. Nothing to do on your side unless you want it off.
What it does: the same ErosMax (v1t) two-pass start-picture clips are now held at the colour of the start picture itself, frame 0 included (the first commit held them at the clip's own frame 0, which the device renders about 5 % more saturated than the picture).
Keys: MINIMAX_H3_CHROMA_PICTURE_REF=0 turns off the picture gain alone (the clip is then the first commit's, byte for byte). MINIMAX_H3_CHROMA_RAMP_TRIM=0 turns both off (the clip as before both commits). Both are on by default.
Rows (blx04, hedgehog start picture, seed 44, tested head 1e107b01c3ec): <colour against the picture at 0, 2, 4, 8, 24, 48, 120, on and as served; flicker; luma identical>.
What it costs: clips whose colour really changes are 2.3-6.9 % less saturated over the whole clip; on two pan clips frame 8 reads 0.981-0.983 of the picture against 1.006 as served.
[Authored by AI]
