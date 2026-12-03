# Task #1187 notes (Sulphur 3 at 50 steps: which speed defaults move the hedgehog cut)

Rewritten 22:00 PST 2026-12-02 at the hand-off of run 4384 (first written in run 4344). Times are PST.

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

## Running: `stage2-1187` (detached from run 4384; log and rc in `tt-project/state/runs/4384/`)

`tt-project/t1187/stage2-1187.sh` (root commit 2e658841f37f):
1. chain `c1187bh`: label `s3.bh` (the four off with QKV/FF up/SDPA at HiFi4; step cache, AdaLN, VAE left on), plan
   `ex4s-10-f49-bh-s44,ex4s-10-f49-bh-s42`, job 355 (submitted 21:42 PST, 4th in line at 21:50), at most 2 jobs.
   Expected latents if matmul fidelity is the whole difference: seed 44 `87d34a190b5f5576`, seed 42
   `a99f3c155daf1e0b` (arm d's).
2. `after1187.sh measure c1187bh`; if bh's cut on seed 44 is within 3 frames of d's: chains `c1187bq`, `c1187bf`,
   `c1187bx` (b with only QKV / FF up / SDPA at HiFi4, one seed-44 clip each), measure again.
3. `after1187.sh score <chains>`; last line `STAGE2 done: ...`.
Box budget before job 355: jobs 330, 331, 332, 341 = 4 of 8 jobs, 23.3 of 60 box-minutes.
Wait: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4384/stage2-1187.rc`.

## Next steps, in order

1. Read `stage2-1187.log`, `tt-project/t1187/c1187b{h,q,f,x}.{results,done,ran}`; a failed chain: quote the job
   log's last 20 lines and first error line. Check each new clip's row in `clips/index.jsonl`: start noise
   `3cf73970d8b8d41b`/`2661cf4b2d127018` (seed 44), `8373e3a61427c5c3`/`349daab088c9b032` (seed 42); `applied` shows
   the arm's build; bh's latent against d's.
2. Read the rewritten `TABLE-s44.txt`, `TABLE-s42.txt`, the new stills, crops and pairs; name the smallest set
   (which of QKV, FF up, SDPA at HiFi4 gives the cut at 114). The verdict stays "no change" whatever they show
   (C missed; the rule is not rewritten): the smallest set goes in the proposal.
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
