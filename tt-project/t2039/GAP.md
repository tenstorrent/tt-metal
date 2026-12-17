# t2039: web default (ErosMax 8 small + 3 full, LCM, device step) toward 8.0 s — gap from records only

No device job, render, timing run or profile was started. Seconds are blx04 rows (same box); none from lane yyz2-c21u08 is set beside them.

## Gap line
Clip 13.456 s against 8.0 s: gap 5.456 s. Every cut with a measured row that kept its lines is worth under 0.3 s together; every cut that is big enough (≥0.88 s) missed a quality line. Floor if every lever that can still pass held: about 12.6-13.0 s; gap left about 4.6-5.0 s (estimates; see section 4).

## 1. Stage split (t1998 ROWS-beyond-list "as served": 13.456 s, sd 0.020, n=6; today's t2034 job 13.463 s)
| bucket | s |
|---|---|
| text encode | 0.341 |
| picture encode | 0.295 |
| 8 small forwards (steady 0.641 each) | 5.350 |
| 3 full forwards (2.355, 1.921, 1.904) | 6.180 |
| denoise residue | 0.016 |
| audio | 0.057 |
| decode (device) | 1.196 |
| export / rest | 0.022 |
| sum | 13.457 |
Reconcile: 0.341+0.295+5.350+6.180+0.016+0.057+1.196+0.022 = 13.457 vs clip 13.456 (0.001 s). Full forward 1 is 0.44 s above steady (2.355 vs ~1.91): the hand-off / upscale / set-up sits inside it; records have no separate bucket for it (named residue, assumption on its content).

## 2. Cuts already tried on this clip or recipe (seconds saved a clip; verdict; line missed)
| cut | task | saved s | verdict | line |
|---|---|---|---|---|
| LCM device step | landed | ≈0.77 | in the 13.46 | none |
| a4828ebf596f, 30858a50f7c5 | landed | ≈0.10, 0.035 | in the 13.46 | none |
| Sol on the 3 full forwards (sol3) | 1998 | 1.29 | MISS | still-quarter flicker 11-13x the 0.009 bar |
| Sol on 3 full + to_qkv lofi (sol3qkv) | 1998 | 1.43 | MISS | background swims; motion_smoothness VB 0.9932 vs bar 0.9933 |
| Sol 1 dense + 2 sparse full (sol12) | 2034 | 0.88 | MISS | detail and hair share miss on all three seeds |
| to_qkv lofi (qkv) | 1998 | 0.18 | VB lines pass, background ratio 1.07-1.15 (limit 1.25); below the 0.3 s bar, not made default | none missed |
| first pass at half size 672x384 (small05) | 1998 | 2.37 | MISS | dynamic_degree 0.667 vs 1.0; detail |
| step overlap retime (commit 61c59f0d9df1) | 2021 | 0.05-0.20 | in build, not landed | not yet read on this clip |
| text-encode reuse | corrections 2073/2074 | 0 | never hits on real streams | n/a |
Sources: t1998/ROWS-beyond-list.md, t2034/NOTES.md, t2021/STATE.md, t1971/SERVED-RECIPES.md.

## 3. Untried levers (estimate a clip, how, risk, shortest spike)
| lever | est. s | how | risk | shortest spike |
|---|---|---|---|---|
| Sol on one full forward alone (the last one) | ≈0.42 | sparse vs dense per forward 1.474 vs 1.904 on forwards 2-3 (t1998 sol3 rows) | miss mode already shown: sol3/sol12 fail flicker or hair, and the last forward carried background ratio 1.216 (t1180) | none: no new arm, the mode is shown |
| Sol on small forwards | unknown (no record; assumption: at 896x512 the token count is ~0.44 of full, so the gain per forward is below 0.2 s) | H3_SOL_* keys on the small stage | untested; small forwards set the layout the full stage refines | 1 arm, 1 job, only if the user wants it |
| per-axis small03 (≈0.3 MP first pass like the card) | 1.7-2.1 (t1997 estimate) | needs a per-axis low-res size in the tree; unrunnable today | small05 already lost dynamic degree, so likely MISS | tree change first (CPU build + test), then 1 arm |
| bf8 weights / matmul | 0.4-0.7 (t1997 estimate) | needs an env switch, per-Linear dtype/fidelity entry and a bf8 weight cache; unrunnable today | numerics; qkv lofi alone already moves background ratio to 1.15 | tree change first, then 1 arm |
| fewer small forwards | ≈0.66 each (steady 0.641 + share) | 7+3 or 6+3 | the card says 8-12 steps (assumption: card quote in t1998/NOTES.md, primary card not re-read); below 8 leaves the card's range | 1 arm per count |
| decode 1.196 s | no lever measured | none in records | n/a | none |
| host gaps / first-forward set-up 0.44 s | ≤0.44 | warm the hand-off, overlap with the step (2021 build) | small | read 2021's web job when it runs |
| precision / matmul settings not run (hifi4→hifi2 elsewhere, AGMM modes) | unknown | no record | unknown | none ranked |

## 4. Floor and the fast forms
Best case if the open cuts all held: overlap 0.2 + one-forward Sol 0.42 + qkv 0.18 + per-axis small03 1.9 + bf8 0.55 ≈ 3.3 s → ≈10.1 s. That counts per-axis small03 and bf8, which cannot run and may miss; without them (what can still pass) the floor is ≈12.6-13.0 s. Gap to 8.0 s stays 2.1 s even in the best case.
Served forms near 8.0 s:
- ErosMax fast 3 small + 1 full (Euler): 6.2-6.4 s, under 8.0 s; quality status: not clean (aliasing finding of tasks 1936/1923). No clean post-a4828ebf596f seconds on record.
- 3 + 2 split: 8.2-8.6 s (tasks 1954/1962/1965; was 8.45), near 8.0 s.
- picker's 4 + 3: about 11 s (estimate, no measured row read); not near.
So the Fast checkbox maps to 3+1, not to the 8+3 default.

## 5. Model card vs what we run
Card (quoted in t1998/NOTES.md; assumption, primary card not re-read here): LCM/simple, 8-12 steps, 10% VSA or 13% SLA sparsity on all blocks, start at 0.2, ≈0.3 MP first pass. We run 8+3 LCM, Sol on none, first pass 0.38 MP (896x512; 2/3 scale). Differences: sparsity (an arm, tried: sol3/sol12 miss), first-pass size (small05 tried; small03 unrunnable), Sol block set and start (the card applies to all blocks, we tried full forwards only; "all blocks" means Sol on small forwards too, untried).

## 6. Recommendation
- No further Sol arm on this clip: the only one ≥0.3 s whose miss mode is not shown would be Sol on small forwards, and it is under 0.3 s by estimate. The Sol line on this clip is a proposal to the user to stop, with these numbers: 0.88-1.43 s each, all missed flicker, hair or swim.
- Batched job worth one slot: none now. The two ≥0.3 s levers (per-axis small03, bf8) need a tree change first (CPU build and test), then one batched job (≤600 s, seeds 42-44, same noise) with arms small03 and bf8.
- To reach 8.0 s with the web default recipe is not possible on records; the form that sits under 8.0 s is fast 3+1, whose quality status is open.

Assumptions (uncited): per-lever estimates of task 1997 and the card quote are from our own notes, not re-read from the primary card or papers; Sol small-forward token-count reasoning is mine.
