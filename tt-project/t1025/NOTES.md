# t1025: Mystic Turbo 0.25 on a t2va pipeline, the blind drink-can look (dense against Sol, 8 and 4 steps)

Orders o225 (msg 1613) and o93. Push branch ltx-rt. Times PST. Run 3715 from 18:59 PST 11-29.

## The rule and the procedure, written before any clip of this task exists (run 3715, 19:10 PST 11-29)

Nothing below is rewritten after a result. A later correction may only be stricter and is added as its own dated line.

Cells (5), each 4 pairs = the drink-can request (sulphur bench case ex2) at seeds 4243, 4249, 4255, 4261, 1344x768,
file v1tm025 (0.25 fuse), a t2va pipeline, arm `dense` (H3_SOL_ATTN=0) against arm `default` (no Sol switch set):
t2va-mystic-i2v-10s-8, t2va-mystic-t2v-10s-8, t2va-mystic-i2v-6s-8, t2va-mystic-i2v-10s-4, t2va-mystic-t2v-10s-4
(the spec's t2va-i2v-10s-8, t2va-t2v-10s-8, t2va-i2v-6s-8, t2va-i2v-10s-4, t2va-t2v-10s-4).

Pass or miss per cell: task 997's rule of 'Run 3659' (tt-project/t997/NOTES.md), unchanged:
- The look is blind: a reader who has not seen the key marks, per pair, which of A and B is visibly worse at viewing
  size (soft texture or print, a doubled, missing or smeared object, artifacts), or neither. Then the key is applied:
  d = pairs where the default is worse, e = pairs where dense is worse.
- A cell fails if d - e >= 4, or any pair shows tile seams or grid artifacts in the default, or imaging quality
  (VBench) is lower than dense beyond its spread, or the background rule fails (mean ratio over the line on 5 or more
  counted pairs with a mean difference over 0.1 px a frame).
- A cell passes if d - e <= 1 and none of the above.
- d - e of 2 or 3: by kind, as #997 fixed it (root commit 042afa0f434): the cell fails if any counted default-worse
  pair is a smeared or blurred label or print, a doubled, missing or extra object, or a deformed face or hand,
  whatever the reader's `plain` field says; it passes with the note only if every such pair is texture (fur, spines,
  fabric) that only differs.
- The fine-detail ratio, PSNR, PCC and the audio cosine are a first pass beside it, never a verdict; a first-pass miss
  is reported, never dropped.
- Here a cell has 4 pairs, all of them can pairs, and this look is the only look (in #997 the can marks were counted
  with a 20-pair first look). The thresholds are not scaled: d - e <= 1 passes and the default-worse pair is named.
- Background with 4 pairs a cell (stricter than #997, never looser): the 5-pair minimum cannot be met in one cell,
  so a cell also fails if its own counted pairs (2 or more) have a mean ratio_own over the tool's line with a mean
  difference over 0.1 px a frame. Reported per cell and pooled per job kind (image, text). Tool:
  /home/smarton/fasth3/private/background-stability/TOOL (t990/bgstab.py), its own counting.
- A cell that misses comes out of the t2va default (`SOL_DEFAULT_ON_T2VA`, policy.py), one cell a commit; a passing
  cell gets no code change.

The blind procedure, as #997 committed it (root commits 042afa0f434, 4fa597e2533; tools can20.py, tally20.py, copied
here as can1025.py and tally1025.py with only the cells and folders changed):
- Pictures: one full-size window of 672x576 px, the same for both arms of a pair, at 62%, 75%, 87% and 97% of the
  clip, A beside B in an order drawn per pair by a seeded draw (seed string "t1025 can <pair>"), 2 pictures a pair,
  nothing scaled. The key (which side is which arm) goes to `can-key.json` in the post folder, apart from the
  pictures; the readers never get it.
- Window: start-frame cells x 672-1344, y 192-768. An overview at quarter size with the window drawn checks the can is
  inside; a pair's window may move, the same for both arms. Text cells have no shared first image: the window is placed
  per pair by this run on an overview of both arms so that it holds the can in both arms at the four frames; a pair
  with no can, or whose can does not fit one window in both arms, is left out and named. Placing a window uses the
  quarter-size overview only; this run does not compare the arms on it.
- Readers: two per pair, new subagents given only the pictures' folder and the pair names: reader 1 on the run's
  model, reader 2 on opus. #997's prompt. Marks per pair: worse A, B or neither, kind, plain (seen without a
  side-by-side or not), note, seams.
- Counting, per reader: a pair is default-worse (d) if that reader's mark says so; dense-worse (e) if it says dense is
  worse. Then the rule above per reader. The stricter of the two readers' verdicts stands, never the looser.
- Seams or grid artifacts marked in the default by either reader: this run opens that pair's pictures itself before
  the verdict; confirmed = the cell fails.
- Every look here is by AI readers on stills and full-size crops. No person has played the clips; the playable
  side-by-side pairs go to the sheet folder for the user.

Also reported per cell, not part of the look: VBench (fasth3-score only), background ratio, the audio's own quality,
clip times dense and default, PSNR/PCC/audio cosine against dense.
