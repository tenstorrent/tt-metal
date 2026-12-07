# Task #1449 notes (ErosMax colour gain over the first frames)

Rule: /home/smarton/fasth3/private/erosmax-colour/RULE.txt (never rewritten; dated addenda only).
Scripts: tt-project/t1449/ (this worktree; the chain runs from here). Data: /home/smarton/fasth3/data/t1449
(rows/, out/<label>/, tree-<sha>/; recorded as machine change #7928). Measure: tt-project/t1449/sat1449.py.

## State (13:20 PST 12-07)
- Steps 1, 2 done. Step 3 (cause): CPU splits 1 and 2 posted; device job A = broker job 652 (chain `ja`, label v1t),
  submitted 13:19 PST. Its post step writes rows/dev-v1t.{txt,jsonl}.
- Nothing changed in the pipeline yet (no code commit).

## Findings so far (chroma magnitude / the picture's TV-range copy, frame minus a 16 px border)
- Offset at frame 0 in every ErosMax arm, one pass too: 1.03-1.05 (HSV S reads about 1.10 on the same frames).
  The authors' code on CPU reads the same level. TT Console's LightX2V sits at 1.00.
- Rise after frame 0 only in two-pass clips: frame 0 1.05 -> 1.09-1.12 by frame 4-16, mostly on U. Not in the small
  pass (its decode `sl` is flat), not the sampler (LCM and Euler alike), not the first-latent hold, not the small size.
  Refine denoise 0.5 removes it but misses C2, C3, C4 (#1431's rows). 12 small forwards make it larger.
- In served clips the ramp over frames 1-10 is serving's frame-0 pin fading out over this level.

## Job A (label v1t, hedgehog seed 44, 10 s 1344x768)
2x = as served 8+3 LCM with extra decodes: u (hand-off latent), pm/ps/pw/pk (final latent matched to the small
pass's latent: mean / mean+std / low band / mean + frame-0 offset); then 2q bicubic, 2c/2g denoise 0.2/0.4,
f8r1/f8r2 1 and 2 refines, 2z/2y pre-refine match, 2x seeds 42 and 43, plain 2p.

## Next
1. When job 652 ends: read rows/dev-v1t.txt, latent statistics from <name>.{small,up,lat}.npy, the renoise record
   in <name>.json; post `ROWS erosmax-colour cause`; pick the fix (pre-refine or post-refine match of the latent
   to the small pass's per channel and latent frame; the two-pass path only).
2. Job B: fast first+last recipe (ex4fl-10-f3r1-2n-s44 with extras, 2w/2v); job C: label v1to (speed defaults off).
3. Fix in models/tt_dit/pipelines/minimax_h3/, CPU test, `ttp checks`, device test under label v1th
   (prep1449.sh <sha>; HEAD.sha beside the scripts), rows, landing, reply to sulphur (note e60ec25e985b0916).
