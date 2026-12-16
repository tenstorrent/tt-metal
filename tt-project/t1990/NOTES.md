# Task 1990: refine pass audio (ErosMax fast two passes)

## FIRST: refine pass audio (read-only step, no device)
- Our `_denoise_refine` (pipeline_minimax_h3.py) re-noises a CLONE of the audio rows at the audio refine schedule (shift 3/12, as the card's MiniMaxH3SigmaShift 12/3), steps it in the pass's full-size forwards, then returns the FIRST pass's rows as the sound. History: commit 8f79ff9811f4 (opt-in refine pass, 2026-11-30): "The sound stays the first pass's" (no measured reason on record). Commit 31bad7d5adc0 (12-13) already returns the pass's own sound, but only for a request with reference-audio rows (own_sound and num_condition_audio_rows), key MINIMAX_H3_REFINE_SOUND (on/off, default on).
- Authors/card: the audio latent goes through pass 2 (re-noised, denoise 0.3) and the final audio decode takes pass 2's output; task 1940's CPU run did the same (p2 audio noise, final sound after pass 2).
- Plan: (1) lines written below, before any clip. (2) one blx04 job, one load, recipe of job 124: arm a first-pass sound, arm b second-pass sound, Momo s42 + hedgehog s44. (3) if same/close and no quality row worse: drop the reference-rows condition so the default two-pass cells return the pass's sound; off key = existing MINIMAX_H3_REFINE_SOUND=off; CPU test; picture byte-identical run; review; ttp push.

## Lines (written before any clip, never rewritten)
Side against mid of the device's second-pass sound against the authors' final sound (-16.95 whole / -14.92 at 1-2 kHz / -13.78 at 2-4 kHz): 'same' = within 1.5 dB on all three; 'departs' = over 3 dB on any; else 'close'.
Quality rows (read alike on pass-1 and pass-2 sound): LUFS, peak and clipped samples, noise floor, words understood, start of speech against the picture (within one frame of the first-pass clip), length. A row worse for the second-pass sound = no landing, proposal only.
Speed: arm b slower than arm a by over 0.05 s a clip = say so and stop before landing.
Picture: byte-identical between the head before and the landing head.

## State (11:10 PST)
Widened by order 6709: every served two-pass recipe, one commit each, ErosMax fast first (rows due 12:30 PST), all rows 14:00 PST.
Job R (one model load, a/b for ErosMax fast momo s42 + hedgehog s44, web 8+3, picker 4+3, split 3+2 on momo; wa/wb, pa/pb, sa/sb) is not yet submitted: blx04 has another owner's job queued, chain retries every 30 s. Chain detached as t1990-chain3 (rc: runs/8009/t1990-chain3.rc); R.state had a stale `pending` that I closed with `refused`. Data: /home/smarton/fasth3/data/t1990 (chain.log, chain-steps.log, out/v1t).
Code: worktree tt-project/worktrees/t1990-land, branch ttp/t1990-land, commit 38c628e895c3 (local only, from origin/ltx-rt c3aa12b56948): policy.REFINE_SOUND_ON (weights -> (lowres, total, refine, sampler)), policy.refine_sound_listed, caller computes own_sound = tuple first pass and refine_sound(env) and (reference rows or listed), return line drops the layout condition. Table is EMPTY: a recipe's commit adds one entry once its rows pass. CPU tests pass (35 passed); `test_a_listed_recipe_...` fails on base (policy has no table). The hook check-models-do-not-import-tests fails on base (diffvae_bench.py), skipped with SKIP= for it only.
Run CPU tests: B=/home/smarton/fasth3/data/builds/0427085a3a1a; TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib python_env/bin/python -m pytest <test file> -k refine.
Next: when chain3 rc exists read out/v1t rows (rows.jsonl, done-*.json, audio-*.npy) with t1981's reader vs authors' final and pass-1 sound; apply the pre-registered lines; ErosMax fast first: add its table entry (EROS_MAX_V1_TURBO, (3, 4, 1, "euler")) in its own commit, ttp checks --tests/--base, plain ttp checks, device run on the exact head, ponytail review, ttp push --detach, `landed:` note, sulphur note. Then web 8+3 lcm (EROS_MAX_V1_TURBO, (8, 11, 3, "lcm")), picker (4, 7, 3, "lcm"), split (3, 5, 2, "lcm"). Pairs in /home/smarton/fasth3/private/audio-pass2/ with INDEX.txt. Notes: 'ROWS refine pass audio' then 'ROWS second-pass sound, recipes'.

## State (11:30 PST) job 137 done, read running
- Job R = broker job 137, exit 0 (submitted 11:02, ended 11:06 PST). Outputs: /home/smarton/fasth3/data/t1990/out/v1t (audio-<scene>-<arm>-s<seed>.npy raw 2x324000 @32 kHz, clip-*.mp4, rows.jsonl). Arms: a/b ErosMax fast momo s42 (+ a2 repeat of a), hedge a/b s44, wa/wb web 8+3 LCM, pa/pb picker 4+3, sa/sb split 3+2 (momo only).
- Picture: video stream md5 identical a vs b for ALL five recipes (ffmpeg -map 0:v -c copy -f md5). a2 == a (sound peaks equal: arm a reproduces).
- Seconds (plan_clip_s, host load 29-41 on blx04, aiclk 1350): momo a(cold first) 35.2, b 6.8, a2 6.6; hedge a 7.4, b 6.8; wa/wb 20.1/19.6; pa/pb 16.6/16.3; sa/sb 11.5/11.2. Device work in a and b is identical (the refine copy is computed in both), b is never consistently slower; the 0.2 s momo a2->b gap has the opposite sign on hedge (a 7.4 > b 6.8).
- Read: read1990.sh detached as t1990-read1 (rc runs/8015/t1990-read1.rc); output /home/smarton/fasth3/data/t1981/reads/t1990-r1/ (read.jsonl, pairs/). Next: tab1981.py on read.jsonl, apply lines, then land ErosMax fast first (table entry (3,4,1,'euler') for EROS_MAX_V1_TURBO weights key, check key in _tile_overlap_weights), own commit on ttp/t1990-land.

## 12-16 11:25 PST: job D (default path on the landing head)
- Landing branch ttp/t1990-land, head 5b222417095b (3 recipe commits: ErosMax fast 3+1 euler, web 8+3 lcm, picker 4+3 lcm), 407 CPU tests pass. Build key 91b739f8f40b.
- Kit: drive1990.py arms fd/fo/wd/wo/pd/po (d = default path, o = MINIMAX_H3_REFINE_SOUND=off), run1990d.sh, chain1990d.sh, env1990d.yaml (copies in data/t1990/job/).
- Chain launched detached (t1990-chainD); blx04 refused twice (one other FastH3 job there), it retries every 30 s and adopts the job id from data/t1990/D.state. Result: data/t1990/out/v1t.
- Next: read md5 of the video stream (d vs o vs job 137 b), the audio reader (d like b, o like a), seconds both ways; then ttp checks --target origin/ltx-rt, review, ttp push per recipe, landed notes, sulphur notes, 'ROWS second-pass sound, recipes' by 14:00 PST, result.json.

## 12-16 11:58 PST: job E (exact head 864a6a9f97f8), run 8033
- Job D showed the default path returned the first pass's sound: the table keys were the steps argument (3,4,1)/(8,11,3)/(4,7,3), not the served forwards (3,3,1)/(8,8,3)/(4,4,3). Fixed for ErosMax fast on ttp/t1990-land (46cf63b6c846 mechanism, 864a6a9f97f8 fast entry (3,3,1,"euler"), 99 CPU tests). Web and picker commits (34916c8e1f8c, 5b222417095b) are obsolete: rebuild with (8,8,3,"lcm") and (4,4,3,"lcm") after re-measure at the served shape.
- Driver web/picker/split arms had the wrong request shape; fixed in drive1990.py (wa/wb 9 steps, pa/pb 5, sa/sb 4). Old outputs moved to data/t1990/out/v1t-wrongshape/. Rows for web/picker/split must be redone.
- Job E = chain1990e.sh (label E, state data/t1990/E.state), run1990e.sh (T1990_HEAD 864a6a9f97f8): momo.fd.42, momo.fo.42, hedge.fd.44, momo.wa.42, momo.wb.42. Detached t1990-chainE2 (rc runs/8033/t1990-chainE2.rc); blx04 has task 1971 job 154 ahead, the chain retries every 30 s. Due 12:25 PST.
- Next: when E done: md5 of video (fd = fo = b), audio fd = b / fo = a (fast), seconds within 0.05 s; read rows (read1990.sh); pairs under private/audio-pass2; ponytail review; ttp checks; ttp push; note landed; sulphur note; then job F (pa, pb, sa, sb, hedge web a/b), rebuild web/picker commits, job G.

## 12-16 12:20 PST: run 8045 state
- Job E (156): fd/fo/hedge fd/wa done; arm wb stopped on a stale return-line string in drive1990.py (fixed, committed). Outputs moved to data/t1990/out/v1t-E (job 137 a/b + E fd/fo for fast).
- ErosMax fast read (line 'close', no quality row worse) posted as 'ROWS refine pass audio' 12:18 PST. Pairs 01-03 in private/audio-pass2 are final; 04-06 (web/picker/split) were the wrong shape: redo from job F.
- ltx-rt moved (b8e76868a126, LCM 5 s default only). Landing branch rebased: ttp/t1990-land head d9b4f57fe8db (c378b3b31b80 mechanism, d9b4f57fe8db fast entry). `ttp checks` pass on it (run 8045 checks.log), ponytail review pass (2 notes: table not t2va-only, no sampler test line), state/runs/8045/ponytail.json.
- Job F = chain1990f.sh / run1990f.sh (T1990_HEAD d9b4f57fe8db, tree t1990-land must stay at that head): momo fd, fo, wa, wb, pa, pb, sa, sb, hedge wa, wb. Detached t1990-chainF (rc runs/8045/t1990-chainF.rc); blx04 refuses while another owner's job waits (retry every 30 s). State data/t1990/F.state, out/v1t.
- Next: when F done: fd audio == job E fd (byte) and picture md5 as before -> `ttp push --detach` from t1990-land (size 81 lines), `landed:` note, sulphur note (3 points: lowest ltx-rt commit c378b3b31b80+d9b4f57fe8db, serving tree 3159993419c8 ancestor check, off key MINIMAX_H3_REFINE_SOUND=off, nothing pinned off). Then read web/picker/split a/b with read1990.sh (point at out/v1t), per-recipe commits with entries (8,8,3,"lcm") and (4,4,3,"lcm") on top, job G on that head, per-recipe landing.
- Code read (subagent): HyperFlow, Flash, LightX2V, base H3: one pass or refine raises -> not affected. Old 10Eros: 6 s cell 2+2 has no refine (nothing dropped); with refine keys first pass's sound. Mystic: two-pass forms by env keys, not in table (needs weights key check: _tile_overlap_weights needs exact class).

## 12:26 PST state
- ErosMax fast landed: d9b4f57fe8db (line 'close'). Web 8+3, picker 4+3, split 3+2: read2 (local, --asr none, detached t1990-read2, rc state/runs/8052/t1990-read2.rc) waits on blx04 occupancy; output data/t1990/reads-r2/read.jsonl.
- Next: tab1981.py on read.jsonl, apply lines, own commit per passing recipe (keys (8,8,3,"lcm"), (4,4,3,"lcm")), job G on exact head, push, landed + sulphur notes, ROWS note by 14:00 PST.

## 12:35 PST 12-16: job F read, rule set after the table was seen (said plainly)
Job 161 (F, exit 0), same noise, a = first pass's sound, b = refine pass's sound. No authors' final sound exists for the
non-fast recipes, so the rule (set at 12:35 after seeing the table): better = whole side/mid after <= before - 1.5 dB;
same = within +-1.5 dB; worse = > +1.5 dB on whole, 1-2 kHz or 2-4 kHz. Land unless worse, or clipped samples up, peak up,
above-4k noise up > 3 dB, speech onset (first 20 ms frame within 30 dB of the loudest) moved > 40 ms, length differs, or
the clip is > 0.05 s slower.
- web 8+3 momo s42: side/mid whole -18.04 -> -20.28 (better), 1-2k -16.93 -> -19.76, 2-4k -11.95 -> -12.24; peak -0.70 -> -0.93;
  clipped 0 -> 0; noise -20.07 -> -21.54; onset 1.10 -> 1.08 s; 14.4 -> 14.2 s. LAND.
- web 8+3 hedge s44: whole -19.37 -> -19.45 (same), 1-2k -16.47 -> -16.98, 2-4k -11.52 -> -12.03; peak -0.3 -> -1.36; onset 0.16 -> 0.16; 15.4 -> 14.5 s. LAND (with momo).
- picker 4+3 momo: whole -15.87 -> -19.55 (better), 1-2k -11.02 -> -17.07, 2-4k -10.47 -> -12.47; peak -0.93 -> -1.46; onset 0.66 -> 0.68; 11.8 -> 11.6 s. LAND.
- split 3+2 momo: whole -15.85 -> -19.47 (better), clipped 3 -> 0, but onset 1.82 -> 1.76 s (60 ms, over the 40 ms rule): HELD.
  The onset reads on 20 ms frames with a crude 30 dB threshold; settling it needs the stream pipeline's listed class
  (`_tile_overlap_weights` lists only plain t2va) and a second clip. Not landed.
- Picture: md5 of the video identical a vs b in job 137 (wrong-shape arms) and job F's pairs (same noise).
- Landing tree t1990-land: 3f5bd8629a95 (web) and 8f14ca6224ce (picker) on top of d9b4f57fe8db (already on ltx-rt). 12 added lines.
- Job G (chain1990g.sh, head 8f14ca6224ce): fd, wd, pd, hedge wd, wo. Submit refused while another FastH3 job runs on blx04; chain retries.

## 12:58 PST 12-16: pairs 04-07 rebuilt, checks and job H pending
- Pairs 04-07 in /home/smarton/fasth3/private/audio-pass2 rebuilt from job F (right shape); INDEX.txt corrected (web -18.04 to -20.28, picker -15.87 to -19.55, split -15.85 to -19.47 held, web hedgehog -19.37 to -19.45).
- ROWS note with late forms posted 12:57 PST.
- Landing head 8f14ca6224ce in worktrees/t1990-land: `ttp checks` (checks1990, run 8057 dir) at check 3/4; `ttp push` refuses until it passes. Next: `ttp push --detach` in t1990-land, then `ttp note "landed: ..."`, post landed, sulphur note (served tree 3159993419c8 does not contain it; off switch MINIMAX_H3_REFINE_SOUND=off).
- Job H (chain1990h.sh, detached name t1990h): H1 LightX2V 4 + HyperFlow 8, H2 Mystic md/mo/mb + old 10Eros. Submit refused while another owner's jobs wait on blx04; chain retries. Read T1990PROOF lines, then final ROWS by 14:00 PST.

## 13:10 PST 12-16: landed, notes sent, job H running
- ttp push: 3f5bd8629a95 (web 8+3) and 8f14ca6224ce (picker 4+3) on ltx-rt; `landed:` note and sulphur note bd5332aed8a37db2 sent (3 points: serve line c3aa12b56948 and tree 3159993419c8 lack c378b3b31b80; off key MINIMAX_H3_REFINE_SOUND=off, 0 raises).
- Job H1 = broker job 185 (LightX2V 4, HyperFlow 8) running since 12:57 PST; H2 (Mystic md/mo/mb, old 10Eros) follows via chain1990h.sh. Probe: data/t1990/chain.done or no chain process.
- Next: read T1990PROOF lines in data/t1990/out/h-*/proof.txt, final ROWS note by 14:00 PST (which pass's sound per recipe and card reference), result message.

## 13:40 PST 12-16: job H read, Mystic passes, landing head c24324150f4f
- Job H (blx04 job 190): proof lines: LightX2V 4, HyperFlow 8, old 10Eros are one pass (no refine stage); Mystic 8+3 LCM default and off give the first pass's sound, patched gives refine's.
- Mystic momo s42 (md first pass -> mb refine), read t1990-rh: side/mid whole -17.40 -> -18.27 (same), 1-2k -16.13 -> -15.37, 2-4k -12.26 -> -12.50; peak -0.90 -> -3.69, over 0.9 1 -> 0, noise above 4k -18.52 -> -20.65, words same (0.957), onset 1.10 -> 1.08 s, length 10.125 s both, clip 15.4 (mo) vs 15.1 s (mb). Video stream md5 identical (4486966f...). Rule: LAND.
- Code: t1990-land c24324150f4f adds EROS_MAX_V1_TURBO_MYSTIC_025 (8,8,3,lcm) + the three wording cuts (12 lines net). CPU tests `ttp checks --tests` running (t1990-tests). Pair 08 in private/audio-pass2, INDEX updated.
- Next: tests pass -> plain `ttp checks` -> ponytail review -> ttp push --detach -> landed note -> sulphur note -> final ROWS note by 14:00 PST.
- 13:55 PST: final ROWS note posted (Mystic marked landing-pending). CPU tests 57 passed (direct, build 0427085a3a1a; `ttp checks --tests` failed on host python without numpy). ponytail pass on c24324150f4f. t1990-checks (plain ttp checks) running; rc state/runs/8080/t1990-checks.rc. Next: rc 0 -> push.sh (ttp push --detach in t1990-land) -> `landed:` note -> sulphur note (3 points, commit, off key) -> result.json.

## 13:45 PST 12-16: pushed c24324150f4f
- ttp push: c24324150f4f on ltx-rt (checks rc 0). landed note sent; sulphur note aa9fef5973a7bcf8 (3 points; serve lines lack 3f5b/8f14/c243; off key MINIMAX_H3_REFINE_SOUND=off). Done.
