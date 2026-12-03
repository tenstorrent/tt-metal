# Task #1187 notes (Sulphur 3 at 50 steps: which speed defaults move the hedgehog cut)

Rewritten 23:20 PST 2026-12-02 at the hand-off of run 4412 (first written in run 4344); the resume section added
04:42 PST 12-03 (run 4476). Times are PST.

## Verdict so far (run 4384): NO default change

- RULE.txt (sha256 `027d3b83...`, never rewritten) asks A, B, C and D. A misses: the four off (b, job 330) cuts at
  104, the seven off on the same tip (d, job 331) at 114. C misses on a number: d's leaves window 0.209 against
  main's 0.12 (job 142's seven-off was 0.115). Seed 42: no cut in any arm, no still window (camera push-in), so it
  confirms nothing; the rule's "another start-frame case" was not rendered (A and C had missed; job budget).
- So no landing of a default, no arm t, no note to sulphur: a proposal with the pairs. `default-change.patch` stays
  unused.
- Lines 1 and 5 are read (stills and zoom crops, both seeds): before the cut all arms show the same scene; after it
  every arm shows a different second scene (main, d142 and d differ too); no seams, blocks or boiling anywhere.
- Of the seven switches only matmul fidelity acts on this request: the step cache has no default on a 50-step
  Sulphur 3 start-frame request, the AdaLN precompute does not fit 49 steps in 128 rows (job 341 log), the VAE
  decoder switch is decode-only. So arms bs/bp/bv were replaced by bh/bq/bf/bx (below).
- Interim `CONCLUSION.txt` and `TABLE.txt` are in the output folder (`tt-project/t1187/table1187.py` rebuilds
  TABLE.txt from the seed tables, `vb/*.log` and `bg/rows.jsonl`; root commit 081d665dbe8b).

## Landed (follow-up 10434, the Update of this task)

- ltx-rt `51a4e808fa4c` (landed 21:51 PST 12-02): one comment sentence in policy.py and three duplicate
  `v1t` rows in `test_sol_schedule_minimax_h3.py` removed; no behaviour change, no device job. Task-branch commit
  d97529680f5c, land branch `ttp/t1187-land` (worktree `/home/smarton/fasth3/data/t1187/land`). File's tests 263
  passed; `ttp checks --target origin/ltx-rt` 4 checks passed on 51a4e808fa4c; ponytail lane (opus): no findings;
  slop clean. The pre-existing hook failure `check-models-do-not-import-tests` (diffvae_bench.py:756, LTX code on
  ltx-rt) was skipped by name with `SKIP=`. `landed:` note posted 21:51 PST.

## Paused 23:16 PST 12-02 (run 4412) for the user's urgent order, message id 2698

- The Update orders: no new blx04 job, stage 2 stopped, own queued jobs withdrawn, nothing deleted, wait on
  `test -e /home/smarton/fasth3/private/urgent-2698-answered || exit 1`.
- Done: `ttp detach --stop stage2-1187` at 23:16 PST (it held no running job); blx04 job 364 (arm bf, queued 23:08
  PST, never started) cancelled through the broker at 23:16 PST. `update:` note posted. No job of ours in the line.
- Stage 2 so far (`tt-project/state/runs/4384/stage2-1187.log`):
  - job 355 (arm bh, both seeds, 470.7 s): measured 22:28 PST. bh has arm d's latents on both seeds
    (`87d34a190b5f5576`, `a99f3c155daf1e0b`): ONE CLIP with the seven off, cut at frame 114. So the step cache,
    AdaLN and VAE switches change nothing here; the three matmul fidelities at HiFi4 are the whole difference.
  - job 359 (arm bq: b with only QKV at HiFi4, seed 44, 232.4 s): rendered and exported
    (`clips/s3-ex4s-10-f49-bq-s44.mp4`, 2.40 s a forward), NOT measured yet.
  - arms bf (FF up at HiFi4) and bx (SDPA at HiFi4): not rendered.
- Box budget: jobs 330, 331, 332, 341, 355, 359 = 6 of 8 jobs, 35.0 of 60 box-minutes. bf and bx are the last two.

## Resumed 04:39 PST 12-03 (run 4476): the order is answered, stage 2b runs

- The probe passed 04:37 PST (`/home/smarton/fasth3/private/urgent-2698-answered` exists). Before the launch, read
  only: blx04 broker up and not held, no live stream, the Sulphur 3 leaf and `out/s3.{b,bh,bq,d}` still there.
- `stage2b-1187` launched detached 04:39 PST (log `tt-project/state/runs/4476/stage2b-1187.log`, rc beside it).
  Chain c1187bf took up cancelled job 364 as "no try" and submits again once the job then running (414, another
  project's) ends; t1200's job 417 is ahead in the line. Step 0 below is done: go on from step 1 when
  `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4476/stage2b-1187.rc` passes.

## Run 4495, 05:55-06:1x PST 12-03: yield for message id 2779, job 424 ended, measure and score run

- The spec's newest Update (yield blx04 to the LCM order, message id 2779): until
  `/home/smarton/fasth3/private/urgent-2779-rows-out` exists, no new blx04 job. Job 424 (arm bx) was already
  running, so it finished (rule 1); nothing of ours was queued; no chain can submit more. `update:` note posted.
- All eight jobs are used: 330, 331, 332, 341, 355, 359, 419 (bf, 229.2 s), 424 (bx, 306.5 s) = 8 of 8 jobs,
  43.9 of 60 box-minutes. Job 364 was cancelled in the line and never ran. NO further blx04 job in this task.
- Index rows checked (seed 44, start noise `3cf73970d8b8d41b`/`2661cf4b2d127018` on every arm):
  bq job 359 QKV HiFi4 only, latent `a548f46891572aec`, 2.40 s a forward;
  bf job 419 FF up HiFi4 only, latent `569b5837a756a761`, 2.45 s a forward;
  bx job 424 SDPA HiFi4 only, latent `8e57b96f9f58d7c6`, 3.29 s a forward.
- The weight leaf `.../t1187/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln` (39 G) is REMOVED
  (06:00 PST). No raw frames exist under the data folder (`out/s3*` holds logs and small records, 115 M).
- `stage2b-1187` (pid 3278918) went on to the measure at 05:57 PST, then the score (bq, bf, bx; about 4 minutes a
  clip) and `STAGE2 done:`. Step 1 below is done; step 5's leaf is done.

## Next steps, in order

0. Once the probe passes (a light wake): from the project root
   `ttp detach stage2b-1187 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/tt-metal/tt-project/t1187/stage2b-1187.sh`
   (root commit 286cac2a07db; it refuses while the order is unanswered; chain c1187bf takes up cancelled job 364 as
   "no try" and submits again; then c1187bx, the measure over bh, bq, bf, bx and the score; last line
   `STAGE2 done: ...`). Hand off `waiting` on the `retry_when` it prints, `wake_tier` standard.
1. Read `stage2b-1187.log`, `tt-project/t1187/c1187b{q,f,x}.{results,done,ran}`; a failed chain: quote the job
   log's last 20 lines and first error line. Check each new clip's row in `clips/index.jsonl`: start noise
   `3cf73970d8b8d41b`/`2661cf4b2d127018` (seed 44); `applied` shows the arm's build.
2. Read the rewritten `TABLE-s44.txt`, the new stills, crops and pairs; name the smallest set (which of QKV, FF up,
   SDPA at HiFi4 gives the cut at 114; none alone: say so, the set is all three or a pair not rendered). The verdict
   stays "no change" whatever they show (C missed; the rule is not rewritten): the smallest set goes in the proposal.
3. `python3 -I tt-project/t1187/table1187.py` (from another folder); rewrite `CONCLUSION.txt` as final (drop INTERIM).
4. Receipts: `ttp obligation receipt o425 ... --milestone s3-cut-seeds`, progress or receipt for o426.
5. Cleanup: remove the leaf `/home/smarton/fasth3/data/t1187/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln`
   and raw frames (literal paths, after looking), close ledger #7072/#7073 as fits, `tp-commit --check`.
6. result.json `done` with `message` (posted to the user's chat): the conclusion, a table per seed, the landed commit
   of follow-up 10434 (linked), "no note to sulphur: no default landed", paths. Follow-ups: the proposal (matmul
   fidelity at HiFi4 for Sulphur 3 at full steps) and why the tip's seven-off differs from job 142's and main in the
   leaves window (candidates 07d96d4d2f21 float32 start-frame encode, 0a817e50a13a main merge).

## Not to forget

- Scope: plain Sulphur 3 at 50 steps only; no ErosMax/Mystic clip; no timing run (seconds a forward are copied from
  the job records: d 3.54, b 2.30, a 1.82); blx04 only, 600 s jobs, never 1200; at most 8 jobs and 60 box-minutes.
- An AI reads numbers, stills and crops; nobody watches motion unless the user plays the pairs. Say so.
- Not checked: no tt-metal main clip for seed 42; a LightX2V merge over `s3.safetensors` is not rendered; whether
  sulphur serves a Sulphur 3 build was not established; the card gives no steps, sampler or shift.
- Every arm is rendered on ltx-rt `b6a77fd244e6`; the tree moved since jobs 142/156 (`b6a097564b9a`).
- Empty wakes: one `ttp note` line and hand the wait back; no upstream note (task #1185 has it).
