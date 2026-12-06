# task 1388 notes (times PST)

## Done
- Code LANDED: 8f7435b42188 on origin/ltx-rt (12-05 about 21:40). Sulphur note ff434fb0edb51947 (about 22:29).
- Jobs 179 and 209: arms A, B, C, D, F, G on seeds 42/43/44. No two-pass arm meets the six conditions (pose jump on
  seed 44 in all of them): they rest (23:00 addition): no 10-seed job, no recipe note. Rows notes: olderos-2p-arms2,
  olderos-2p-pairs2 (posted).
- Arm C (tx, text-only, one pass): dynamic_degree 6 of 6 at 23:40 12-05: served 0.0/1.0/1.0, tx 1.0/1.0/1.0.
  `ROWS olderos-textonly-motion` posted; shape note to sulphur sent: 4a479f16b76345ae (reply to 225e7f3275c94fe1);
  `ROWS sulphur-note olderos-textonly` posted. TABLE-tx.txt rerun: (g) holds; misses only line d.
- `ROWS olderos-cuts` posted 23:34 12-05 (text: /tmp/t1388-cuts-note.txt). The one unmeasured cut that qualifies:
  one pass at full size with 3 forwards (estimate 7.63 s).
- RULE-2P.txt: addition of 23:35 12-05 for the cut arm, before any clip (sha256 5f58fa9f93cb...; copy before it:
  /home/smarton/fasth3/data/t1388/RULE-2P.before-cut.txt).
- Scripts for the cut arm (tt-project/t1388/, tp-committed): drive_t1388.py (arms svr h3t h3a h3b), measure1388.py
  (ONE3 arms: svr identity and seconds rows), post1388.sh (POST_NO_SCORES=1 starts no VBench).

## Running (detached, run dir state/runs/5022)
- c1388cut (pid 1460249): chain of ONE job, blx04 broker job 227 (submitted 23:36 12-05, 600 s, preemptable; 5th in
  the queue at 23:42). Plan: svr, h3t, h3a, h3b x seeds 42 43 44 (12 clips). Ends: tt-project/t1388/c1388cut.done.
  NO second job whatever it keeps (rule: at most this one job).
- postcut (pid 2012053): post1388.sh loop for h3t h3a h3b (no scoring); after c1388cut.done a last pass, then
  twopass/log/post-cut.done and state/runs/5022/postcut.rc. Tables: twopass/TABLE-h3{t,a,b}.txt, verdict-h3*.json.
- Run 5010's post2 (pid 429607), vbc (337741), vbm (595574): new arms' VBench (exabox jobs 259413, 259416, 259420,
  259421) -> twopass/log/post-q3b.done.

## Next (wake when postcut.rc exists)
1. Job 227: `tt-device-mcp status -j 227 | head -4`; `ls /home/smarton/fasth3/data/t1388/out/q7a | grep -c 'svr\|-h3'`
   (12 if whole). Failed or short: last 20 lines + first error line of /var/log/tt-device-broker/2026-12-06_073616_227.log.
2. Per arm a in h3t h3a h3b (capped): `sed -n '9,18p' TABLE-$a.txt` (svr identity, nodes), then
   `grep -n -A14 '^Seconds per' TABLE-$a.txt`, `grep -n -A9 '^Six conditions' TABLE-$a.txt`, `grep -n -A4 '^(j)' ...`,
   (d) rows with the as-served row and the order's frames 6/12/24 block (`grep -n -A9 "order's frames"`), (c) flicker
   rows (export named), bgstab rows, brightness frame 0, last frame.
3. Post `ROWS olderos-cut-arm`: TT Console row 2.39 / 2.45 / 2.31, BOX=100,330,320,240 MARGIN=16, as-served row under
   each raw row, export beside each flicker row, six conditions per arm, `gap:`, `reconcile:`, `background:` lines.
   An arm that meets all six: named to the coordinator with its request key (h3t: num_inference_steps 4 alone; h3a,
   h3b need a tree change), AI look at its sheets, VBench for it (post1388.sh pass without POST_NO_SCORES),
   follow-up for the hand-over. No note to sulphur, no 10-seed job, no default change.
4. New arms' VBench: after log/post-q3b.done read the (g) lines of TABLE-{a31t,f24,f24t}.txt; fill HANDOFF-DRAFT.md.
5. Hand-off: result.json in the run dir (message for the chat, cells, spend, follow-ups: 0.17 s decode overlap for
   the 3-forward and two-pass requests; text-only tree default), receipts o496, o497, tp-commit --check.
