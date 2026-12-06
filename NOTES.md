# task 1388 notes (times PST) - checkpoint of run 5033, 01:40 12-06

Order in force: coordinator update of 01:06 12-06 (items 1-6) plus the 01:30 update (rows go to sulphur as a reply).

## Done
- Code LANDED 12-05: 8f7435b42188 on origin/ltx-rt (refine pass for files with PDD heads; off unless asked).
- Two-pass arms A B D F G and text-only C: closed (rows posted; nothing to sulphur beyond note 4a479f16b76345ae).
- Cut arm job 227: h3t (nodes 0 10 21 32, 7.58 s) misses i ii iii; h3a misses i iii v; h3b misses i (visible jump).
- Item 1: h3t went to sulphur as an OPTION, note 0f00342a64326405; `ROWS sulphur-note olderos-h3t` posted.
  Sulphur answered (its note 0621b12c0013ccf3): no A/B for now, it decides on the 10-seed rows.
- RULE-2P.txt: block "Addition of 01:20 PST 12-06" appended before any render (sha256 06f7fbbd...); "At most this one job."

## Running (detached; rc files in tt-project/state/runs/5033/)
- chain c1388ten -> blx04 job 245 (queued 01:24; 600 s preemptable; plan svr s45-51, h3t s45-51, h3c s42-44
  (nodes 0 8 24 32), h3o s42-44 (h3t + H3_VAE_TILE_OVERLAP=32); optional h3tt s42-44). Marker tt-project/t1388/c1388ten.done.
- post1388ten (rc post1388ten.rc): waits for the marker, keeps h3t's 3-seed tables as *-3seeds, links sv-s45..51 to
  svr's files, runs post1388.sh passes (h3t on 42-51; h3c, h3o, h3tt on 42-44), SEAM-h3o.txt, bgstab h3o against h3t.
  Ends with twopass/log/post-ten.done. THE WAKE WAITS ON THIS.
- vbh3t (rc vbh3t.rc): dynamic_degree of h3t s42-44 (exabox job 259514). Scores: twopass/vb/q7a-ex4fl-10-h3t-s4x-raw.dd.log.
- vbten1388 (rc vbten1388.rc): waits for post-ten.done, then dynamic_degree lists of sv/h3t s45-51 and h3c s42-44.

## Next (on the wake; capped reads only)
1. `tail -2 tt-project/t1388/c1388ten.results`; `tail -30 tt-project/state/runs/5033/post1388ten.log | cut -c1-250`.
   A failed job: its last 20 log lines and first error line before any cause.
2. G=/home/smarton/fasth3/private/blur-olderos/twopass: `grep -n -E '^\(|six|misses|pose' $G/TABLE-h3t.txt | cut -c1-240 | head -60`;
   per-seed rows from verdict-h3t.json (keys six, b, a1, a2, c1, c2, f, d, e1_as8, seconds, i).
3. Look at the frame sheets (first/) of seeds over the pose line; write $G/look-h3t.json and look-h3c.json
   ({"pose_seen": [seeds], "h": bool, "notes": [..]}); rerun the table:
   `T1388_ARM=h3t T1388_SEEDS="42 .. 51" T1388_SEC_SEEDS="45 .. 51" T1388_SVR_SEEDS="45 .. 51" T1388_JOB="blx04 job 245" fasth3-cpu python -I tt-project/t1388/measure1388.py table`.
4. Post `ROWS olderos-h3t-10seeds` (six conditions over 10 seeds, count over the pose line, fur flicker / fur detail,
   Console's row (3 seeds), export named, clip time against 8.0 s with the gap, reconcile line; h3c's rows and why
   x = 24; h3o's seam row; h3tt if rendered). Then the same rows to sulphur: `ttp note --reply 0621b12c0013ccf3`,
   ending [Authored by AI]; then `ROWS sulphur-note olderos-h3t-10seeds`.
5. End condition (item 5): h3t misses line i on 3+ of 10 seeds with a jump the look sees, or still-window flicker
   over 1.10 of served on the 10-seed mean: say so, one withdrawing line to sulphur, end the arm.
6. Motion: `grep -h '^VB ' $G/vb/q7a-ex4fl-10-h3t-s4[234]-raw.dd*.log | cut -c1-200` (served's are 0.0 on 42-44);
   post `ROWS olderos-h3t-motion`; the 10-seed clips' scores when vbten1388.rc exists.
7. Item 4, only if the rows confirm h3t or h3c: one commit on a branch from origin/ltx-rt adding (10, 1344, 768, 3)
   to VAE_TILE_OVERLAP_32[EROS_MAX_BETA7_FIX1] in models/tt_dit/pipelines/minimax_h3/policy.py + its test
   (test_policy_minimax_h3.py about lines 714-758) with the seam row; size check, `ttp checks --target origin/ltx-rt`,
   ponytail, `ttp push`, `ttp note "landed: <sha> ..."`, note to sulphur. Worktree back on the task branch after.
8. Final hand-off: rework MESSAGE.md (h3t option, 10-seed rows, h3c), result.json done (field notes: HANDOFF-DRAFT.md).
