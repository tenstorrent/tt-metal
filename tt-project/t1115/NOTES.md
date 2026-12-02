# t1115 notes (H3 ref2va: a reference picture as the clip's first or last frame)

State at 21:08 PST 12-01 (end of run 4088): finished. The worktree's NOTES.md of the first hours is under tag `archive/t1115-pre-rebase`.

## Done
- Landed: `3159993419c835d11bfd3161d1c3a7cc22552e8c` on origin/ltx-rt, pushed 20:30 PST (62f41ece11eb + 4c054eb16579 design A +
  3159993419c8 review fix round; 121 added lines). Argument: `MiniMaxH3Reference(image=..., anchor="first"|"last")` beside the
  plain reference pictures. Notes sent: `landed:`, sulphur 1858ed438173b300, user verdict notify.
- Review (opus): block on d1dbd1ba29ba (5 findings), all fixed, re-review pass. `ttp checks --target origin/ltx-rt`: 4 passed on the
  land head (run 4071 checks1115.log). `ttp slop` on this task's range (62f41ece11eb~1..3159993419c8): magic 0, no new duplicate. The hand-off check scans from
  2c54fa19e0ee and counts magic +1: the `2` in `_temporal_position_grid(2, ...)[1]` (packing.py:309) of the i2v first_hold commit
  4d6c36168b41, left as is and answered in the hand-off; the longest function `_denoise` is 501 lines before and after. Unit tests by exact id: `bash tt-project/t1115/cputest1115.sh <tree> <ids>`;
  the 3 new ones fail on base 2c54fa19e0ee (TypeError: unexpected keyword argument 'anchor').
- Mystic (blx04 jobs 054 and 056): 22 clips, strips and rows in /home/smarton/fasth3/private/ref-anchor/ (rows.jsonl, clips/, strips/);
  TABLE.txt: Mystic 8 and 4 steps pass on ex2 and ex6 (16 of 16 anchored clips), the dense-job clip and the design-B clip pass
  too (B equals A, C not needed).
- Turbo (job 062, 15 clips) and LightX2V (job 066, 10 clips), both on the landed tree, chain `chain1115tl` rc 0. All stills judged
  in run 4088 (judged.json, 38 entries; frames 0 to 8 of lx-ex6-f4-a1-s43 and -a2-s43 read one by one for P2). TABLE.txt: all 9
  cells pass: Turbo 6 steps ex2 and ex6, Turbo 4 steps ex2, LightX2V 4 steps ex2 and ex6, Mystic 8 and 4 steps ex2 and ex6.
  Turbo frame 0 NCC 0.996-0.998 (26.3-28.2 dB), last 0.997-0.998 (27.7-29.1 dB); LightX2V frame 0 0.998-0.999 (31.0-32.0 dB),
  last 0.998-0.999 (30.4-32.3 dB).
- Attention each anchored job ran with (rows.jsonl `pattern_ran`): Mystic Sol as its worker sets it; Turbo dense (the anchored job's
  kind `media-reference` has no SOL_DEFAULT_ON_REF entry; its reference-only clip at 4 steps ran ddds); LightX2V ddss, its
  `lightx2v-ref` preset: its weights have no SOL_DEFAULT_ON_REF entry, so `_is_sol_dense_step` does not read the job kind there.
- Sent in run 4088: user verdict notify (queued until the run ends), sulphur note 3cb9414aa1aca558, full receipt on o399.
- Device jobs used: 054, 056, 062, 066 (of 8 + 2 retries).

## Not checked
VBench, motion smoothness, audio, other lengths and sizes, Turbo at 4 steps on ex6, LightX2V at other step counts, audio or video
references together with an anchored picture. Looks were read by an AI on stills. Serving's request path is sulphur's step.

## Next
Nothing is left for this task.
