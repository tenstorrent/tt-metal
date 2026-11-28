# t975 — FastH3 data folder clean-up (o176)

## Why
The device-job submit wrapper's disk check (limit 800 G on /home/smarton/fasth3/data)
refused task 960's 12-shape landing job at 06:10 PST 11-28.

## Before
- du -s /home/smarton/fasth3/data: **813,248,656 KB ≈ 813 GB** (2026-11-28 ~07:15 PST)

## Deleted (rebuildable artifacts; each task's status checked with `ttp task FastH3 show <id>`, all done/failed when deleted)
| Path | Size (KB du) | Task status |
|---|---|---|
| t648/dit_cache | 166,927,244 (159 GiB) | t648 done |
| t772/jit (kernel-cache copies) | 53,788,688 (50.1 GiB) | t772 failed |
| t932/dit_cache | 41,463,189 (38.6 GiB) | t932 done |
| t809/dit_cache | 41,463,177 (38.6 GiB) | t809 failed(review) |
| t808/jit | 37,345,308 (34.8 GiB) | t808 done |
| t809/jit | 31,128,350 (29 GiB) | t809 failed(review) |
| t792/jit | 30,248,628 (28.2 GiB) | t792 done |
| t764/jit_before | 29,823,987 (27.9 GiB) | t764 done |
| t794/jit | 29,900,767 (27.9 GiB) | t794 done |
| t767/jit_base + jit_prof + jit_imp0 + jit_imp2 + jit_s2nc + jit_nostep | ~2,794,000 (2.6 GiB) | t767 failed |
| t769/jit | 7,727,588 (7.2 GiB) | t769 done |
| t707/vbench_env | 6,808,195 (6.3 GiB) | t707 done (a second venv copy; fasth3-score's V=... is the live path checked) |
| t774/tree (built device tree) | 7,317,921 (6.8 GiB) | t774 done |
| t773/dump | 5,409,566 (5 GiB) | t773 done |

The shared kernel cache (~/.cache/tt-metal-cache, 334 GB) was NOT touched (it holds the live ltx-rt cache).

## After
- du -s /home/smarton/fasth3/data: **414,157,980 KB ≈ 395 GB**

## Notes
- t648/dit_cache held pre-warmed dit tensor caches for the old turbo and eros models, unused since ~11-14 (sulphur's serving cache lives in /home/sulphur, not this folder).
- t772/jit, t808/jit, t792/jit, t764/jit_before/after, t794/jit, t767/jit_* and t769/jit are copies of the tt-metal kernel cache (tt-metal-cache*), rebuilt automatically on first run.
- t932/dit_cache, t809/dit_cache: dit tensor caches for the current model; rebuildable.
- Weights in data/ltx25 kept: ltx25/diffusion-models copy is byte-identical to /home/smarton/models/ltx-2.5; ltx25/text_encoders has a different header (possibly fp16 vs bf16 variant); both kept since "model files" are on the never-delete list.

## Large items left (coordinator decision candidates, not deleted)
- t648/out_*, t648/killed637_* (small, ≤50 MB each)
- t772/basetree (525 MB), t772/t772b (525 MB) — old worktree copies, task t772 failed
- t972 (62.5 GiB, running), t914/out 16 GiB (t914 queued), t962 (running→done)
- ~/.cache/tt-metal-cache — the shared kernel cache, 334 GB, never touched here
