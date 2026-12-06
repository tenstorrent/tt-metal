# Task #1385 notes (state at 21:20 PST 12-05, run 4993)

## Landed
- Piece 1, the key `MINIMAX_H3_PROMPT_KEYFRAMES` (0 text-only, 1 frames in the prompt, unset = per-job default): ltx-rt 3170ed33b257.
- Piece 2, text-only default for ErosMax v1t start picture 10 s 1344x768 8+3: ltx-rt 2e9396fa9340 (about 20:25 PST). Note to sulphur 3ec73887bb21cca3.

## Open: the wider default (coordinator updates of 20:37 and 20:51 PST 12-05)
Text-only by default per model and recipe at every start-picture length and size. Gate: `RULE-WIDER-2026-12-05.txt`
(never rewrite; dated additions only). Recipes E1 ErosMax 8+3, E2 ErosMax 4+3, E3 first+last 3+1 Euler, E4 first+last
one pass 4 Euler, M1 Mystic 8+3 LCM.

Two candidate heads, both one commit on origin/ltx-rt 2e9396fa9340, in worktree `tt-project/worktrees/t1385`:
- C  = cbfd1b181c0697501755c3c9daf9992f8ab06487 (task branch and `t1385-full`): E1-E4 + M1. CPU 111 passed. Message /tmp/t1385-msg-wider.txt.
- C' = 306431f78be2f24da158e7f611895aebe371b2eb (`t1385-reduced`): E1 wider + M1 only. CPU 110 passed. Message /tmp/t1385-msg-reduced.txt.

Head tests on blx04 (chains detached from run 4993; files `{w2,w3,x2,x3}.{log,results,state,done}` here; clips under
/home/smarton/fasth3/data/t1385/out/<label>):
- w2 (v1t on C): job 180. w3 (v1tm025 on C): job 181. x2 (v1t on C'): job 182. x3 (v1tm025 on C'): submitted by its chain once the task has under 3 jobs in line.
- Probe: `tt-project/t1385/wait-wider.sh <epoch>`.

## Next step, at the wake
1. `cd /home/smarton/fasth3/tt-metal && tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1385/spot1385.py w2 | cut -c1-520`,
   the same for w3, x2, x3. Read LINE (holds or MISSES per spot shape), HEAD (hash checks), warnings, fall-backs to one pass.
   x labels: 10 s clips against the expected hashes, 5 s and portrait unset clips must EQUAL the w label's text-only clips;
   x2's e4u clip must run fl2va and differ from 93342498.
2. Post `ROWS spot-pairs <model>` and, in the same run, one note per start-picture recipe whose motion row is in to sulphur:
   `ttp note --reply 225e7f3275c94fe1 "<text> [Authored by AI]"` (model, mode, step count and two-pass keys, key value 0,
   spot rows of both arms, each rule line, shapes not measured, pair files). Put the note id in the ROWS line.
3. Motion rows: Mystic posted when `/home/smarton/fasth3/private/blur-textonly/mystic/motion-note.posted` exists
   (note-motion.txt there reads 0.00 on all six clips, line holds). ErosMax E2-E4: task 1380 posts `ROWS motion <shape>`
   after `/home/smarton/fasth3/private/blur-textonly/shapes.dd.done` (its wake: that file or 22:10 PST); dd logs in
   `.../{ero4,st31,st4}/vb/*.dd.log`. Line -0.10; one-clip miss goes ahead and is reported (`ROWS motion-one-clip <recipe>`); two or more: not pushed.
4. Choose the head: all rows in and holding -> C. E2-E4 motion out, Mystic posted -> C' now, E2-E4 later as a commit
   tree-identical to C (`git checkout t1385-full -- .`; C's device test then covers it by tree hash). Mystic not ready or
   its spot pair misses -> an ErosMax-only head (new build, new head test). ErosMax spot pair misses -> no push, rows posted.
5. On the chosen head: point the task branch at it, `ttp slop --diff`, `ttp checks --target origin/ltx-rt`, ponytail review
   (opus subagent, skill tt-ponytail-review) -> `$TTP_RUN_DIR/ponytail.json` pass, `ttp push --detach`,
   `ttp note "landed: <sha> ..."`, one note to sulphur per commit as a reply to 1261d57c3d748af4 naming every shape,
   the off switch (key = 1), rows, shapes measured and not, Mystic's two missed lines (B and F).
6. `ttp obligation progress o497` every 2 h; `ttp obligation receipt o497` when all is landed and checked.

## Expected hashes (crc32 / latent_sha256)
ErosMax 10 s 1344x768 8+3: unset or zero s43 59241e14/1f62b68aeae61fb1; one s43 8bcb13ab/3c55131015720f8d.
ErosMax text arm s42: e4u 93342498/9752fa7027b812fd; st31u 532f0538/d7f1e3afc05b332f; st4u c0bed629/1119efda2649a6c3.
Mystic 8+3 s43: tree 9fa0b903/c6da4fddaeca9a62; text 43354526/3f92cfd66036bc9d.

## State at 21:45 PST 12-05 (run 5006)

- The first head-test jobs (blx04 180 w2, 181 w3, 182 x2, 184 x3) ended failed, exit 6, in 83-108 s with no clip: a
  driver bug (the weights check and the matmul-settings check did not know the labels w2, w3, x2, x3). Fixed, tp-commit
  b61b7f39d464. First error lines and log tails: `tt-project/t1385/diag/job{180,181,182,184}.txt`.
- Relaunched from run 5006 with the same chain names and plans (5th argument 3 = up to two more jobs each; the task's
  cap is 14): detach names `chain1385{w2,w3,x2,x3}r`, rc files in `tt-project/state/runs/5006/`. Jobs: 190 (x2),
  191 (w2), 192 (w3); x3 follows when one ends. Probe: `tt-project/t1385/wait-wider.sh <epoch>` (reads run 5006).
- `ttp checks --target origin/ltx-rt --detach` runs on C from run 5006 (`tt-project/state/runs/5006/checks.rc`,
  `checks.out`). The ponytail review of C: `tt-project/t1385/ponytail-cbfd1b181c06.json` (copy it to the landing run's
  `$TTP_RUN_DIR/ponytail.json` only if the landing head is C; C' needs its own review).
- Motion rows at 21:35 PST: Mystic posted and holds (`/home/smarton/fasth3/private/blur-textonly/mystic/note-motion.txt`);
  ErosMax ero4, st31, st4 still being scored (`.../shapes.dd.done` not there yet).
- The note to sulphur for 2e9396fa9340 is 3ec73887bb21cca3 (given in the 21:36 PST note).
- Next steps: as in the list above, from step 1.

## State at 22:25 PST 12-05 (run 5006): the landing stack after the coordinator's 22:06 PST decisions

- ltx-rt moved to 8f7435b42188 (21:58 PST). The earlier heads f4984e219a90 and 9039ff49a1e4 are dropped (jobs 194 and
  196 cancelled while queued; they never ran).
- Decisions (22:06 PST): ErosMax 8+3 start picture goes text-only at every length and size now; Mystic 0.25 8+3 start
  picture only at 1344x768 (every length; 10 s and 5 s measured); E2-E4 (4+3, first+last) get their own later commit
  when task 1380's `ROWS motion ero4|st31|st4` notes are in.
- Landing stack on branch `t1385-land`, on 8f7435b42188: D1 = 3c7abf8888f273fa3784d6d89c8d2170dc716d82 (ErosMax),
  D2 = ef206bbfd4a500b25f7a7a35c7465c88fd794a3f (Mystic; table `PROMPT_TEXT_ONLY_AT` keyed by size). 76 added lines.
  CPU tests: 29 passed. Review of ef206bbfd4a5: pass, 0 findings (`tt-project/t1385/ponytail-ef206bbfd4a5.json`; the
  landing run needs it as `$TTP_RUN_DIR/ponytail.json`). Review of 9039ff49a1e4 kept for its note on the sizes whose
  low-res pass cannot run (`ponytail-9039ff49a1e4.json`).
- Head test of ef206bbfd4a5: labels z2 (ErosMax, blx04 job 198) and z3 (Mystic, job 199); `z2.head`/`z3.head` under
  `/home/smarton/fasth3/data/t1385/` name the head; detach names `chain1385z2b` and `chain1385z3b` (rc files in
  `tt-project/state/runs/5006/`). Read with
  `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1385/spot1385.py z2`
  (and `z3`): every clip must EQUAL its expected hash (z3: 5 s unset = text-only, 10 s 768x1344 unset = frames in prompt).
- `ttp checks --target origin/ltx-rt` on ef206bbfd4a5: detach `checks5` from the worktree (checks4 ran in the project
  root by mistake and did not run).
- Portrait look (coordinator's item 3): `tt-project/t1385/portraitlook1385.py`, sheets under
  `/home/smarton/fasth3/private/blur-textonly/portrait/` (ledger entry #7486), `ROWS portrait-look` posted 22:18 PST.
- Next: when both chains ended and every hash equals: `ttp push --detach` from the worktree (if ltx-rt moved: rebase,
  new head files, re-test), a `landed:` note per commit, one note to sulphur per commit (reply to 1261d57c3d748af4),
  `ttp obligation progress o497`, result.json. E2-E4: a `followups` entry unless their motion rows are in and hold.

## State at 22:40 PST 12-05 (run 5006): head test passed, push queued

- Head ef206bbfd4a5 (D2 on D1 3c7abf8888f2 on ltx-rt 8f7435b42188). blx04 job 198 (z2, ErosMax): 5 of 5 HEAD lines
  EQUALS; job 199 (z3, Mystic): 4 of 4 EQUALS (`/home/smarton/fasth3/data/t1385/out/z{2,3}/SPOT.txt`, copied to
  `evidence/` by the after-push job). `ttp checks` passed on the head (run 5006 checks5). Review: pass, 0 findings.
- `ttp push --detach` at 22:26 PST: marker `tt-project/state/pushes/t1385-20261206-062623-273370.json`.
- Detached `after1385` (run 5006): `afterpush1385.sh` waits for the push, then posts the two `landed:` notes, the two
  notes to sulphur (`notes/sulphur-d1.txt`, `notes/sulphur-d2.txt`, replies to 1261d57c3d748af4), o497 progress, and
  writes `evidence/landed.txt` and `evidence/posted.txt` (one key per post done; a rerun posts only what is missing).
- Left for a later commit (D3): E2 `(("first",), 4, 4, 3)`, E3 `(("first", "last"), 3, 3, 1)`, E4
  `(("first", "last"), 0, 4, 0)` in `PROMPT_TEXT_ONLY[EROS_MAX_V1_TURBO]` (rows and tests are on branch `t1385-full`,
  commit cbfd1b181c06), once task 1380's `ROWS motion ero4|st31|st4` are posted and hold by G2 of
  RULE-WIDER-2026-12-05.txt. At 22:30 PST the three TABLE.txt files under
  `/home/smarton/fasth3/private/blur-textonly/{ero4,st31,st4}/` had 1 to 3 of 6 dynamic_degree scores each.

## State at 22:50 PST 12-05 (run 5006): D1 + D2 landed; the readable portrait pair is in line

- Landed 22:31 PST 12-05 with the tested shas: D1 3c7abf8888f2 (ErosMax 8+3 start picture text-only at every length
  and size), D2 ef206bbfd4a5 (Mystic v1tm025 8+3 start picture text-only at 1344x768); ltx-rt tip ef206bbfd4a5.
  `landed:` notes, notes to sulphur 880d7989373164c1 (ErosMax, with the portrait correction) and 954e6dc12372768f
  (Mystic), `ROWS sulphur-note portrait-correction` and o497 progress are posted (`evidence/posted.txt`).
- Coordinator update of 22:28 PST (step 3): a readable portrait pair per model. Rule: the addition of 22:38 PST in
  `RULE-WIDER-2026-12-05.txt` (picture case ex1, the owl; windows; lines a, b, c). Windows sheet:
  `/home/smarton/fasth3/private/blur-textonly/portrait/pair2-windows.png`.
- Jobs: chains `chain1385v2` (label v2, ErosMax v1t, job 213) and `chain1385v3` (label v3, Mystic v1tm025, job 214),
  submitted 22:39 PST, each `ex1-10p-zero-s42,ex1-10p-one-s42,ex1-10p-zero-s43,ex1-10p-one-s43` on tree-ef206bbfd4a5.
  Probe: `tt-project/t1385/wait-pair2.sh` (exit 0 once both rc files exist in run 5006's folder).
- Next step, exactly:
  1. `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1385/pair2_1385.py`
     (writes `pair2-TABLE.txt` and `pair2-v2-strips.png`, `pair2-v3-strips.png` under
     `/home/smarton/fasth3/private/blur-textonly/portrait/`, and `evidence/pair2-TABLE.txt`). A job that failed: quote
     its last 20 log lines and first error line (`out/<label>/run.log`) before naming a cause.
  2. Look at the two strips sheets (an AI look): per clip repainted or kept (line a).
  3. Post `ROWS portrait-pair2` (per clip repainted or kept, K with its window, W per still window with the export
     named, seconds a clip, picture and windows, sheet paths, "no TT Console row exists for this picture").
  4. By the lines: ErosMax holds: nothing. ErosMax misses: one small commit moving its 8+3 row to
     `PROMPT_TEXT_ONLY_AT` with (1344, 768). Mystic holds: one small commit moving its row into `PROMPT_TEXT_ONLY`
     (every size). Mystic misses: nothing. Both arms repainted on a seed: no commit, say so with the sheet.
     A commit: CPU tests by exact id, `ttp checks --target origin/ltx-rt`, slop, size check, ponytail on the exact
     head, device test on the exact head (new labels need drive_t1385.py, run1385.sh and chain1385.sh entries first),
     `ttp push --detach`, `landed:` note, note to sulphur (`ttp note --reply 1261d57c3d748af4`).
  5. D3 (ErosMax 4+3 start picture, first+last 3+1 and one pass 4) still waits for task 1380's `ROWS motion`.
- Job count: 15 of the cap of 18 in chain1385.sh after jobs 213 and 214.
- For the final hand-off's `followups` (not filed yet, the task is still open): (1) D3 if it did not fit; (2) a CPU test
  row for a held start-picture request (`MINIMAX_H3_FIRST_LATENT_HOLD=1`) under the text-only default; (3) optionally
  the low-res scale in the table's job key; (4) the default-on entry for whatever pair 2 changes.
