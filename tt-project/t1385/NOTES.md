# Task 1385: per-request key for a text-only prompt on H3 frame requests

State of 20:15 PST 2026-12-05 (run 4977). Times PST.

## Piece 1 (the key): LANDED
- Commit 3170ed33b25739852fdc01e2ad2d18bf046d89a6 on origin/ltx-rt (19:53 PST), `landed:` note posted.
- Key `MINIMAX_H3_PROMPT_KEYFRAMES`: 0 = text-only prompt, 1 = frames in the prompt, unset = frames in the prompt
  (piece 2: text-only for the listed cell only). Read per request in the pipeline `__call__`.
- Device test, blx04 job 157 (head 3170ed33b257), cell = ErosMax v1t, ex4 start picture, 10 s 1344x768, 8 small + 3 full:
  unset-s43 8bcb13ab/3c55131015720f8d (cold), unset-s44 a1b1961e/7c84733e30954915 14.456 s,
  unset-s42 ecad9bf0/91b112e038af43a6 14.480 s, zero-s43 59241e14/1f62b68aeae61fb1 15.608 s (first text-only),
  zero-s44 6d72ec85/c1dbfe1f22ca0615 14.219 s, zero-s42 ec926b4f/c5de0d1a4bd345af 14.187 s, one-s43 = unset-s43.
  Before 14.47 s, after 14.20 s.
- Notes to sulphur: 1abafec173d8d733 (the commit) and 307405f2f38c4677 (reply to its d7d2c6c25edb459b, with the Mystic rows).
- Evidence copies in the run folder: out/ponytail-p1.json, out/checks-p1.json, out/checks-p1.log.

## Piece 2 (text-only by default for the cell): READY, NOT PUSHED
- Head 2e9396fa93401a5417cbdcd59b87b8f5cd665f2c (push branch and local branch `t1385-p2`), parent 3170ed33b257.
  89 added lines. Ponytail review pass, `ttp checks` 4 passed, CPU test file 100 passed, slop clean.
  Base failing proof: 1 failed, 9 passed (tree /tmp/t1385-p2base, test
  `test_only_the_listed_start_frame_job_sends_its_prompt_as_text_alone_by_default`).
- Neighbour shapes on the landed head, blx04 job 166 (key unset): fl-s43 1de86237/5d4763b2a68c66f4 (fl2va, 2 pictures),
  s6-s43 05363d28/ba20fbc16736102f (fl2va, 1 picture, 14.417 s), r2-s43 822f2c40/73401b11328ee783 (fl2va, 13.512 s).
- Chain k2b (detached `chain1385c`, label p2, blx04 job 171 submitted 20:09 PST): plan unset-s43, fl-s43, s6-s43,
  r2-s43, one-s43, unset-s44, unset-s42, optional zero-s43. Done check:
  `ttp detach --check tt-project/state/runs/4977/chain1385c.rc`. Rows: /home/smarton/fasth3/data/t1385/out/p2/renders.jsonl.
  Expected: unset-s43 = 59241e14/1f62b68aeae61fb1 as `t2va` with 0 pictures; unset-s44 = 6d72ec85/c1dbfe1f22ca0615;
  unset-s42 = ec926b4f/c5de0d1a4bd345af; one-s43 = 8bcb13ab/3c55131015720f8d (`fl2va`); zero-s43 = 59241e14;
  fl, s6, r2 = job 166's hashes with `fl2va`.

## Gate for piece 2
- Task 1380's rule file /home/smarton/fasth3/private/blur-textonly/RULE-TEXTONLY.txt, addition of 19:08 PST (M1):
  (a) dynamic_degree of text-only not lower by more than 0.10 on the three-seed mean; (b) the look finds the prompted action.
- 20:09 PST: (b) holds 3 of 3; (a) open: t10/vb/srv-ex4-10-text-s43.dd.log and srv-ex4-10-tree-s44.dd.log empty
  (exabox job 259214 running); the other four scores are 0.0.
- Coordinator, 20:02 PST: hand off `waiting` until a note starting `ROWS motion` exists in task 1380's newest run
  folder, or 90 minutes; the Mystic cell gets no default. Probe: tt-project/t1385/wait-rows.sh (deadline 21:42 PST).

## Next step
1. Read task 1380's `ROWS motion` note and the two dd logs; read k2b's rows against the expected hashes.
2. Rows hold and origin/ltx-rt still 3170ed33b257: size check, `ttp push`, `ttp note "landed: <sha> ..."`, the second
   note to sulphur (cell, key values, off switch `MINIMAX_H3_PROMPT_KEYFRAMES=1`, warm remark, rows, pairs path
   /home/smarton/fasth3/private/blur-textonly/t10/pairs), `ttp obligation receipt o497`.
   ltx-rt moved: rebase, redo review, checks and the device test (1 spare job in the cap of 4).
3. Rows miss or the coordinator says no: hand off piece 1 done with a follow-up for piece 2; reset the push branch to
   3170ed33b257 and restore ponytail.json and checks.* from the out/*-p1.* copies.
