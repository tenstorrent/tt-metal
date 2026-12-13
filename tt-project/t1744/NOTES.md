# Task 1744: kept H3 audio encoder, device check in serving's order

State (2026-12-13 00:27 PST): nothing sent to a box yet, no device used.

Plan
- Box: yyz2-d30u08 (coordinator update 00:23 PST; not d35u02's line, no blx04 job). Folder there:
  /mnt/raid/smarton/fasth3-d30u08/t1744. Build there: build-a29b7b89691c with cache/jit (the build tasks 1709 and
  1725 ran trees a23a4f6660ac and a03c58046a92 on). Tree: t1744/tree-f262f850d736, hard links from
  t1725/tree-a03c58046a92 plus the files changed up to f262f850d736.
- Driver: drive1744.py = copy of tt-project/t1735/drive1735e.py with a keep switch (T1744_KEEP=default|off, set on
  the class before the build) and no forced keep_audio_encoder=True.
- Job: job1744.sh = copy of /home/smarton/fasth3/data/t1709/job/job1709.sh, model lx|eros, both arms (A default,
  B off) as two processes in one body of at most 570 s. ErosMax env from tt-project/t1735/job1735d.sh.
- Per process: warm-up first (traces captured before the audio encoder loads), then va, vb, va (seed 42).
- Pass: clips equal by bytes between arms (mp4 and sound), 1 'load-cache MiniMaxH3AudioEncoder' line in A, 3 in B.
- Results: /home/smarton/fasth3/data/t1744/.

Next step: write drive1744.py, job1744.sh, the chain; stage on the box; start the chain detached.

## State 2026-12-13 00:36 PST (run 6847)

Done:
- Box: yyz2-d30u08 (coordinator update 00:23 PST), folder `/mnt/raid/smarton/fasth3-d30u08/t1744`.
- Tree f262f850d736 (ltx-rt tip) = hard links of `t1725/tree-a03c58046a92` + 4 changed files + COMMIT; build a29b7b89691c.
- `patch1744.py` makes `drive1744.py` from `../t1735/drive1735e.py`: `T1744_KEEP=default|off|on` sets the class
  attribute before the build; rows carry `keep_arm` and `audio_encoder_kept` (the pipeline's `_audio_encoder_kept`).
- `job1744.sh <tag> <budget> <lx|eros> [warm] [plan]` (box side): arm a (default) then arm b (off), each its own
  process; skips a finished arm; prints load-cache counts, sha256 and `BYTES <m>: E of N files equal`.
- `send1744.sh` (host side, under `ttp lock yyz2-d30u08`), `chain1744.sh` (lx then eros, resends on 7/75/255).
- Warm-up kind: `T1717_WARM=77824:anc,79872:anc` (both rungs bound and traced WITHOUT sound, so the sound rung's
  trace exists before the audio encoder is first loaded), then plan `va-s42,vb-s42,va-s42`.
  Fallback if `anc` cannot bind at 79872: warm `77824:anc`, plan `wanc-s42,va-s42,vb-s42,va-s42` (args 4 and 5).

Next:
1. Stage on the box, ledger entries, one line to Quad, then
   `ttp detach chain1744 --idle-ok "waits on the yyz2-d30u08 lock" -- bash tt-project/t1744/chain1744.sh`.
2. Wait on `grep -q 'CHAIN END' /home/smarton/fasth3/data/t1744/chain.log`.
3. Judge: job logs in `/home/smarton/fasth3/data/t1744/jobs/<m>-<n>.log` (BYTES 6 of 6, load-cache counts A 1,
   B one per clip), rows in `/home/smarton/fasth3/data/t1744/out/<m>-<arm>/results.jsonl`
   (`audio_encoder_kept` true in a, false in b; `total_s` and host load per clip).
4. Note `ROWS kept-encoder check: PASS|DIFFERS ...`; on a pass of both: line 1 of
   `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` to f262f850d736a5d96a7d83b9b98b5c227199890a and one
   note to sulphur; then result.json (cells lx-pair, eros-pair, serve-line; no_push).

## State 2026-12-13 00:40 PST (run 6847): chain running

- Staged on yyz2-d30u08 00:38 PST: `t1744/tree-f262f850d736` (cp -al of `t1725/tree-a03c58046a92`, 4 files + COMMIT
  copied), `drive1744.py`, `job1744.sh`; 7 files sha-equal with the host (`/home/smarton/fasth3/data/t1744/stage/`).
- Ledger: change #9860 (yyz2-d30u08), #9861 (blx04 data folder). Quad told (note bb203bbb8ac12eb7).
- Chain: `ttp detach chain1744` from run 6847, started 00:38:43 PST; log `/home/smarton/fasth3/data/t1744/chain.log`,
  rc file `tt-project/state/runs/6847/chain1744.rc`. At 00:39 PST job lx-1 waited on the box lock behind a Quad job.
  If the chain died with the run (no process, no `CHAIN END` line): start it again the same way; it resumes
  (`chain.state` holds finished models, a finished arm is skipped on the box).
- Judge: `python3 tt-project/t1744/judge1744.py` (rows per arm and `VERDICT <m>: PASS|DIFFERS`), plus the job logs
  `/home/smarton/fasth3/data/t1744/jobs/<m>-<n>.log` (the box's own BYTES line and load-cache counts).
- Box hours: send1744.sh adds each job's seconds itself.
- If lx fails at the warm-up because `anc` cannot bind at 79872: send by hand with the fallback
  `bash tt-project/t1744/send1744.sh lx-<n> 540 lx 77824:anc wanc-s42,va-s42,vb-s42,va-s42` (detached), same for eros,
  and say in the rows "one clip without an audio reference first" (judge expects 6 files: the wanc clip adds 2,
  so read its VERDICT line by hand then).

## RESULT 2026-12-13 01:20 PST (run 6884)

ROWS kept-encoder check: PASS. Tree f262f850d736 (ltx-rt tip when staged; ancestor of the current tip b81e9c0ca24f) on yyz2-d30u08,
build a29b7b89691c, serving's order (warm-up of both rungs 77824/79872 first with no sound, traces captured, then soundtrack 1, soundtrack 2, soundtrack 1 at seed 42,
10 s 1344x768, ref2v). Arm A default (encoder kept), arm B keep_audio_encoder=False, same noise, one job per model, two processes.
- LightX2V ref2v 4 forwards (job lx-3, 248 s, load1 16.62): 6 of 6 files (3 clips picture, 3 soundtracks) equal by bytes. Encoder loads in log: A 1, B 2 (soundtrack 1 and 2; the repeat of soundtrack 1 reuses the voice in both arms).
  Seconds per clip A: 13.785 / 13.175 / 12.511; B: 14.353 / 13.528 / 12.464.
- ErosMax v1t with references 6 forwards (job eros-1, 312 s, load1 9.15; weight cache built untimed in arm A): 6 of 6 equal by bytes. Encoder loads A 1, B 2.
  Seconds per clip A: 15.169 / 14.137 / 13.324; B: 15.323 / 14.503 / 13.393.
- Note: spec said one load per audio-reference clip in arm B; B shows 2 loads for 3 clips because the third clip repeats soundtrack 1 (voice_new False) and the voice is cached in both arms; the kept arm loads once.
- Serve line already names b81e9c0ca24f (later than the tested tip, and it holds f262f850d736), so it was not moved. Note sent to sulphur.
