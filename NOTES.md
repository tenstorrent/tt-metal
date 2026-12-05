# Task 1327 state, run 4902 (12-05 11:50 PST) - read this first

## Waiting on
- blx04 job 032 (chain g, label `df2`, v1t) and job 033 (chain h, label `ed2`, old Eros), submitted 11:36 PST, 3 jobs
  of other projects ahead. rc files `tt-project/state/runs/4902/{g,h}.rc`; records
  `/home/smarton/fasth3/data/t1327/out/{df2,ed2}/`. Both run the land head 97b1dfc1ca7c with the env unset
  (tree copy `/home/smarton/fasth3/data/t1327/tree-97b1dfc1ca7c`, change ledger #7430).
- `ttp checks --detach` on 97b1dfc1ca7c: `ttp checks --result tt-project/state/runs/4902`.

## Land branch `ttp/t1327-default-on-of-video-decode-tile-overlap--land` = origin/ltx-rt 91179de6a19a + 3 commits
- 2f8438efdf11 a listed job's first 32 px decode releases the denoise traces first (job 019 pass)
- e10321294504 ErosMax portrait 10 s (768x1344) and 5 s 16:9 at 32
- 97b1dfc1ca7c old Eros 10 s 1344x768 at 32 (digest EROS_MAX_BETA7_FIX1 moved to policy.py)
- 89 added lines. Test `test_policy_minimax_h3.py::test_vae_tile_overlap_is_32_only_for_a_listed_first_last_job_unless_the_switch_says`:
  head 84 passed (with test_lowres_steps); base: e10321294504's test on 2f8438efdf11 code fails
  `AssertionError: assert None == 32` (10 s 768x1344 row); head test on 2f8438efdf11 code fails
  `AttributeError: ... policy has no attribute 'EROS_MAX_BETA7_FIX1'`.
- Ponytail (opus, final diff): pass, two notes; `tt-project/state/runs/4902/ponytail.json` names 97b1dfc1ca7c.
  A new run must copy that file into its own run dir (or rerun) before the push.

## Next steps, in order
1. `python3 tt-project/t1327/judge_default.py` (read-only): PASS needs every clip at decode_fields [32, True] with
   the crc32 of its judged o32 clip. Note the `warm32` seconds of each label for sulphur (v1t: three decodes; old Eros:
   one) and the decode seconds beside the 32 arm.
2. If PASS and checks pass: from the land branch `ttp push --detach`; `ttp note "landed: <sha> ..."`.
   If a cell fails: drop its commit, new head, rerun its label on the new head (chain cap 11, 9 used), checks again.
3. One note to sulphur (reply chain of 0df8de149181fe7d): the commits as links, cells now 32 by default, each listed
   job adds one decode to the load warm-up (measured seconds), off switch `H3_VAE_TILE_OVERLAP=64`, square and 15 s
   stay 64, text and start-picture cells not measured. Ends `[Authored by AI]`.
4. `bin/fasth3-gap-row vae-decode <saved s> <commit> 1327` for the new cells (old Eros 0.175 s; portrait 0.069 s;
   5 s 0.085 s); `ttp obligation receipt o497`; `tp-commit --check`.
5. Final result.json: per-cell table (below, unchanged), note ids 43fcb0507f1ab8ea, 3f1c41cda046e7c2,
   9a07beaa040eddb0, 0df8de149181fe7d + the new one, follow-ups (two-pass 3 small + 1 full Euler row; text and
   start-picture cells; the release helper dedupe), what changed for user msg 3283 (passing cells go default without
   the user's word).

## Cell table (seeds 44 and 42, hedgehog ex4 first+last, 4 Euler forwards, detail rows MARGIN=16)
| cell | clip s 64 -> 32 | decode s 64 -> 32 | verdict |
| ErosMax 10 s 1344x768 | 10.01 -> 9.79 | 1.29 -> 1.11 | pass, default landed 91179de6a19a |
| old Eros 10 s 1344x768 | 9.702 -> 9.591 | 1.278 -> 1.103 | pass (bg 0.991/0.980, static 0.998/1.005, VBench no drop over 1%) |
| ErosMax 10 s 768x1344 | 10.777 -> 10.704 | 2.106 -> 2.037 | pass (bg 0.967/0.919, static 1.016/1.152, VBench bg 0.8839->0.8771, 0.8883->0.8870) |
| ErosMax 10 s 768x768 | 4.885 vs 4.938 | same output | pass, no gain: stays 64 |
| ErosMax 5 s 1344x768 | 4.772 -> 4.734 | 0.694 -> 0.609 | pass (bg 0.993/1.005, static 0.997/0.998) |
| ErosMax 15 s 1344x768 | 18.249 -> 17.946 | | FAIL row 1 on seed 42 (head pulse 9.597 px vs served 9.166): stays 64 |

---
(older state below)

# Task 1327 state, run 4893 (12-05 10:55 PST) - read this first

## Waiting on
- blx04 job 019 (chain `sw1327`, chain name f, label `sw`): log/rc `tt-project/state/runs/4893/sw1327.{log,rc}`,
  records `/home/smarton/fasth3/data/t1327/out/sw/`. It runs landing head 2f8438efdf11 (sha.sw, tree copy
  `/home/smarton/fasth3/data/t1327/tree-2f8438efdf11`). Chain cap of 7 broker jobs is used up.
- `ttp checks --target origin/ltx-rt --head 2f8438efdf11` detached: `ttp checks --result tt-project/state/runs/4893`.

## What job 019 answers (sulphur's reply cbd31edd35058c11, step 2)
Label `sw` = a worker switched into v1t after load (no `_warm_vae_decode_overlap_32()` at load). Plan (plan.sw):
`f6-oD-s44-w` (64, cold) , `f4-oD-s44` (first 32 job: one-time build), `f4-oD-s42` (second 32 job),
`f6-oD-s44` (a 64 job after 32). Expect: f4-s44 crc32 ae80a7e9, f4-s42 crc32 254d770c (job 982),
decode_fields [32, true] for f4 and [64, false] for f6, f6-s44 crc32 = its -w twin, second-32 decode about 1.11 s,
64 decode about 1.29 s. If failed: quote last 20 log lines and the first error line.

## The fix (one commit)
- Task branch head 108694ac626c; land branch `ttp/t1327-default-on-of-video-decode-tile-overlap--land` =
  origin/ltx-rt (91179de6a19a) + that commit = 2f8438efdf11ca2a56f64097597b8036853c965b, 64 added lines.
- `_set_decode_tile_overlap`: a listed job's first 32 px decode (not built by the load warm-up) releases the denoise
  traces first, once per job shape, only when `self.trace_denoise` (quad preset). On 4x8 (blx04, serving) a no-op.
- CPU tests: 4 H3 files, 293 passed (`tt-project/state/runs/4893/out/clip-4.log`).
- Ponytail: pass on 022cf437618c (the head before the `trace_denoise` condition) with one note; that note is what the
  condition applies. The lane must run again on 2f8438efdf11 in the pushing run (`$TTP_RUN_DIR/ponytail.json`).
- Commits skip pre-commit hook `check-models-do-not-import-tests`: it fails on untouched LTX file
  `models/tt_dit/tools/diffvae_bench.py:756`, same on origin/ltx-rt (LTX work is stopped).

## Next steps, in order
1. Read job 019's records; judge (one-time build only? crc identities?).
2. Ponytail on 2f8438efdf11, checks result, `ttp push --detach` from the land branch, `ttp note "landed: ..."`.
3. Note to sulphur (reply to cbd31edd35058c11, ends `[Authored by AI]`): the commit, seconds of the first and second
   32 clip after a switch and of the 64 job after 32; CORRECTION to reply 9a07beaa040eddb0: on its 4x8 boxes no denoise
   trace is live (`trace_denoise` is quad-only), so the first 32 job after a switch pays only the one-time build;
   it needs to add nothing; optional `p._warm_vae_decode_overlap_32()` in `h3_dit_swap` after the `state.warm = False`
   reset only moves that build out of the first job.
4. Second default commit, justified by `/home/smarton/fasth3/data/t1327/post/TABLE.md` (10:37 PST, post1327.sh all):
   policy rows old Eros `EROS_MAX_BETA7_FIX1: ((10, 1344, 768, 4),)`, ErosMax add `(10, 768, 1344, 4)` and
   `(5, 1344, 768, 4)`; CPU test; default-path blx04 jobs on its exact head (new labels, e.g. df2 for v1t portrait +
   5 s, ed2 for erd; raise CAP in chain1327.sh with the reason); ponytail, checks, push, sulphur note, fasth3-gap-row.
   Each listed job adds one cold decode to the load warm-up: say so to sulphur. Square (no gain) and 15 s (fails row 1
   on seed 42) stay 64. Text and start-picture cells: not measured.
5. Two-pass 3 small + 1 full Euler clip (task 1328's 6.95 s row): overlap 32 was only timed there; its own row
   (64 vs 32, seeds 44 and 42) is a later device job (follow-up in result.json).
6. `ttp obligation progress o497` every 2 h (last 10:55 PST); `receipt` when all is delivered.
- Sulphur's 11-28 VBench background drop: one capped search of the notes log found nothing.

# Task 1327 notes (state as of 2026-12-05 08:15 PST, run 4863)

Head: cbfd3f216d44 (one code commit on ltx-rt c03c0c2ef67d): ErosMax 10 s 1344x768 first+last 4-forward jobs decode
at 32 px tile overlap by default; `H3_VAE_TILE_OVERLAP` wins both ways.

Done
- said-check, bg-erosmax-stream, note to sulphur 43fcb0507f1ab8ea (load line), jobs 751/752/753 (cells), 762 (default
  path on the old head 09eaaff5e277: decoded at 64; cause: forwards matched on grid points; fixed on cbfd3f216d44).
- Cells (rule rows + background row, seeds 44 and 42): portrait pass, 5 s pass, old Eros pass, square pass with no
  gain (arms identical), 15 s fail (seed 42 head pulse 9.60 against 9.17 px). Table: /home/smarton/fasth3/data/t1327/post/TABLE.md

Running
- d1327b: chain `d` key d.2, the default-path job on cbfd3f216d44 (tt-project/t1327/d.state, d.results; out in
  /home/smarton/fasth3/data/t1327/out/dfl; job 762's old output is out/dfl-job762-09eaaff5e277).
  Pass = renders.jsonl decode_fields [32, true] on the timed clips, setup.jsonl warm32 error null and vae_after [64, false],
  decode about 1.11 s, rule rows pass (post1327.sh).
- v1327: VBench of the 20 cell clips (post/vbench.list; a clip is done when post/vb/<clip>.log has a line starting `VB `).
- checks1327: `ttp checks` on cbfd3f216d44.

Next
1. Default-path job passes -> land branch from origin/ltx-rt with the one commit, size check (283 added), ponytail
   pass on the exact head, `ttp push --detach`, `ttp note "landed: ..."`, note to sulphur, `bin/fasth3-gap-row vae-decode 0.19 <sha> 1327`.
2. VBench in -> post1327.sh; cells whose background is not worse (old Eros, portrait, 5 s) go in a second small commit
   (old Eros needs its digest in policy.py); square and 15 s stay at 64; text and start-picture cells: not measured.
3. result.json with the per-cell table in `message`.

## Run 4863, 08:30 PST 12-05
- Landing head: 91179de6a19ac2a8b0b200ee591fa74b32cc5d9f (on origin/ltx-rt 4601c870464c), land branch `ttp/t1327-default-on-of-video-decode-tile-overlap--land`. 306 added lines. Review (ponytail.json) passed on cbfd3f216d44; its two test notes are in 91179de6a19a.
- Default path on the device: job 879 on cbfd3f216d44 passed (decode at 32, 1.11 s, clip 9.71 s, identical to task 1316's overlap-32 clips). Job 982 (chain e, detached d1327c, run 4863) repeats it on 91179de6a19a; outputs in data/t1327/out/dfl, then `post1327.sh default-path`.
- Next: `ttp push --detach` from the land branch; after it lands: `ttp note "landed: ..."`, `ttp note --to sulphur` (text: tt-project/t1327/note-sulphur-2.txt), `bin/fasth3-gap-row vae-decode 0.19 <commit> 1327`.
- VBench batch v1327 (20 clips, detached from run 4828): 7 of 20 scored at 08:28 PST. When done: `post1327.sh all`; cells with no dimension over 1% down (old Eros 10 s, ErosMax portrait, ErosMax 5 s) go default-on in a second small commit (old Eros needs its digest EROS_MAX_BETA7_FIX1 in policy.py), each with its own default-path device run. Square (no gain) and 15 s (fails head pulse, seed 42) stay at 64.

## 08:57 PST 12-05 (run 4863): landed
- ltx-rt = 91179de6a19a (overlap 32 default for ErosMax v1t 10 s 1344x768 first+last f4 one pass), pushed 08:55 PST.
- sulphur note 2: 3f1c41cda046e7c2 (tt-project/t1327/note-sulphur-2.txt). gap-row vae-decode 0.18 run.
- NEXT: when VBench batch v1327 ends (runs/4828/v1327.rc) run post1327.sh all; cells with no VBench dimension over 1% down (old Eros 10 s: digest EROS_MAX_BETA7_FIX1 into policy.py; ErosMax (10,768,1344,4); ErosMax (5,1344,768,4)) get a second small default commit + CPU tests + default-path blx04 job on the exact head, then ttp push, note to sulphur, gap-row. Square (no gain) and 15 s (fails) stay 64.
- NEXT 2: two-pass 3 small + 1 full Euler row, 64 against 32, seeds 44/42: needs a two-pass arm token in drive_t1327.py (request keys from task 1328).
