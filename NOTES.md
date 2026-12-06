# task 1388 notes (times PST)

## Done
- Code LANDED: 8f7435b42188 on origin/ltx-rt (12-05 about 21:40). Sulphur note for it: ff434fb0edb51947 (about 22:29),
  posted as `ROWS sulphur-note 8f7435b42188`.
- Job 179 (12-05): arms a31 (A), b41 (B), tx (C), sv (served), seeds 42/43/44. A and B miss the rule: closed, no
  note, no 10-seed job (Update 21:55). C misses only line d (head fur frame 24, -0.04).
- Job 209 (22:27-22:30): arms a31t (D = A + text-only key), f24 (F = 3 small on nodes 0 8 16, learned upscale, last
  stage nodes 24 -> 32, sigma 0.799, by keys alone), f24t (G = F + text-only key). 9 clips, no warnings, noise equal
  to job 179's by hash. Seconds (2 timed clips, host load about 100): D 6.34, F 6.49, G 6.16; served 9.33 (job 179).
- RULE-2P.txt: dated addition 22:08 for D, F, G before any clip (sha256 cc0e15c7...).
- VBench fast dimensions (served, A, B, C; 3 clips each): none more than 0.01 under served
  (imaging sv 0.7742, a31 0.7806, b41 0.7809, tx 0.7750; motion_smoothness all 0.9944-0.9946).
- Scripts: tt-project/t1388/vb1388.sh (dd lists of at most 3 clips, Update 22:19), post1388.sh, measure1388.py.

- Arms D/F/G rows: note `ROWS olderos-2p-arms2` posted 22:48 (text in state/runs/5010/note-arms2.txt). Six
  conditions: D misses i ii iii; F and G miss i ii iii iv. NO arm qualifies: no 10-seed job, no recipe note
  (cell best-arm-10seeds unrunnable). look-{a31t,f24,f24t}.json written (AI look), tables rerun with them.

## Running (detached, run dir state/runs/5010)
- post2 (pid 429607): post1388.sh loop for a31t f24 f24t; writes twopass/log/rows-q3b.done after the full pass
  (tables, pairs, crops), then starts scoring (vb1388.sh, key a31t_f24_f24t-42_43_44), then log/post-q3b.done.
- vbc (pid 337741): dd lists cmotion-dd0 (sv s42-44; exabox job 259327) and cmotion-dd1 (tx s42-44; blx04's 4 places,
  about 19 min a clip). Scores land in twopass/vb/q7a-ex4fl-10-{sv,tx}-s4x-raw.dd.r2.log; log/vb-cmotion.done at the end.
- vbm (pid 595574): copies a score from .dd.r2.log into .dd.log. Old 36-row driver (pid 1012472): not mine to stop.

## Next
1. Arm C motion: when twopass/log/vb-cmotion.done exists, read the 6 dd scores (capped: grep -h '^VB '
   twopass/vb/q7a-ex4fl-10-{sv,tx}-s4?-raw.dd*.log | cut -c1-300), post `ROWS olderos-textonly-motion` with all 6.
   tx mean not lower than sv's by more than 0.10: send NOTE-TEXTONLY-DRAFT.txt line 7 (fill <SV>, <TX>) with
   `ttp note --reply 225e7f3275c94fe1`, then `ROWS sulphur-note olderos-textonly` with its id. Lower by one clip
   with the prompted action seen on the pair: `ROWS motion-one-clip olderos-textonly` and still send. Two or
   more clips lower: no note, rows to the coordinator. Rerun TABLE-tx.txt.
2. New arms' VBench (line g): post2 writes log/post-q3b.done (and state/runs/5010/post2.rc) after scoring and a
   last pass; read the (g) lines of TABLE-{a31t,f24,f24t}.txt, fill HANDOFF-DRAFT.md's <FILL>.
3. Hand-off: HANDOFF-DRAFT.md -> result.json (message, cells, spend, follow-ups); obligation receipts o496, o497;
   tp-commit --check. Ledger #7481 open until 2026-12-20.
