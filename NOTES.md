# t1886 H3 reference voice: encode at the voice's own length

Design (decided run 7353):
- The 604-hop zero pad (references.py pad_waveform_to_max_duration) exists so the device audio encoder has one
  shape (one set of programs). Rows past the voice were never masked, so the last ~15 rows differ (t1881).
- Fix: references.py only zero-pads to a whole hop (as the authors' VAE encode does) and calls encode_audio at
  the own length. MiniMaxH3AudioEncoder gets `pad_samples` (set by the pipeline to 604 hops): it pads on device
  to that one shape and re-zeroes every row past the voice's own length after each conv, with the tail mask the
  T-shard alignment pad already uses (`_zero_tail`, now also unsharded). Same device shape and ops as before on
  the 4x8: no new programs, no new trace.
- Authors' non-aligned treatment: vae_audio_authors.py:590-609 right-pads with zeros to a whole hop.

Steps: (1) code + tests, (2) CPU test fails on base cfce12888e58 / passes on head, (3) device rows via the
yyz2-d30u08 broker (before/after), (4) note to ltx-rt-mac (--reply 1179cf75653eeb40), push, landed note,
serve line, note to sulphur.

State log below.

## State at 04:18 PST 12-14 (run 7353, after the 3rd compaction)

Done:
- Code + tests: commit 7fb3b2075fbd (7 files, +79/-53) on base cfce12888e58. For the land branch cherry-pick only this commit.
  Commit with `SKIP=check-models-do-not-import-tests git commit` (the hook fails on models/tt_dit/tools/diffvae_bench.py:756,
  not ours); check `git log -1` after each commit.
- CPU parity (spec step 2): `ttp clip -- scratch/h3host.sh $PWD models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py
  -k encodes_a_voice_at_its_own_length` -> on base references.py (cfce12888e58): "1 failed, 190 deselected in 3.41s"
  (third row [-0.3632, 0.2638, -0.0017, 0.0971] against own-length [-0.3474, 0.2699, 0.0078, 0.1429]); on head: passes.
  Host files test_policy + test_flash + test_lowres_steps + test_transformer_switch + test_trace_release: 522 passed, 2 skipped.
- Notes posted: DUE (FIRST by 04:45 PST, ROWS about 06:30 PST), FIRST (04:18 PST).

Next:
1. Device check through the yyz2-d30u08 broker (kit tt-project/harness/templates/broker-box/send.sh; device-lint first;
   <=600 s, preemptable; BROKER_BOX_QUIET=1 for seconds rows). Before = cfce12888e58, after = 7fb3b2075fbd, same noise,
   one model load per job. Cells: Flash first+last+voice (t1870 hedgehog, 6 forwards, seeds 42-44), Flash reference voice
   6 forwards, LightX2V voice, ErosMax split voice. Device test test_encode_padded_on_device_gives_the_own_length_rows too.
   Drivers to reuse: tt-project/t1870, t1868, t1842, t1841.
2. Rows -> `ttp note "ROWS h3 voice encode: ..."`.
3. If no row is worse: note to ltx-rt-mac (`ttp note --reply 1179cf75653eeb40`), rebase, opus ponytail review, `ttp slop`,
   `ttp checks --target origin/ltx-rt`, land branch with only the code commit, `ttp push --detach`, then landed note,
   LTX-RT-SERVE.txt line 1, `ttp note --to sulphur`.

## Device step (state 04:30 PST, run 7353, 5 compactions)

Nothing sent to a device yet. Plan, box yyz2-d30u08 (lane folder T=/mnt/raid/smarton/fasth3-d30u08, broker only):
- before tree `$T/tree-cfce12888e58` (on the box), after tree `$T/tree-7fb3b2075fbd` (to stage: git archive of
  models tests tt_py_test_utils_common conftest.py pytest.ini + COMMIT, rsync --link-dest the before tree, via `ttp copy`).
  Both commits share build key 7521c0d87053 = `$T/build-a29b7b89691c`.
- kit on the box `$T/t1886` (job.env with TT_METAL_HOME, cwd, bin/), drivers in the root's `tt-project/t1886/` (tp-commit).
- cells, each before and after from the same seeds, one model load per job, body <= 570 s, `-t 600 --preemptable`,
  sent with `BROKER_BOX_QUIET=1 templates/broker-box/send.sh run yyz2-d30u08 1886 <tag> 570 "<what>" -- <cmd>` after
  `templates/device-lint.sh yyz2-d30u08 ...`:
  1. Flash reference voice, 6 forwards: copy of t1842/job1842.sh arm `c` (drive1842.py, seeds 42-44), tree as argument.
  2. Flash first + last + voice (hedgehog): copy of t1870/arm1870.sh arm `v6` (drive1870.py; SEEDS=[42] there, three
     seeds need a drive copy), kit from /home/smarton/fasth3/data/flash-fl-voice-packet/stage/t1870.
  3. LightX2V with a voice: t1749/job1749.sh `lx <arm> ref` (drive1749.py on the box at $T/t1749), arm lines per tree.
  4. ErosMax split with a voice: on-box `$T/bin/job1856.sh` + `$T/in/t1856/drive1856.py` (W hardcoded to the patched
     `$T/t1856/tree-bd5ff4ccf50e`, tokens `-at/-ah` are its patch arms): needs a copy pointed at the plain trees.
- rows: t1870/judge1870.sh + mkrows1870.py (PSNR, luma), snd1870.sh/.py (ECAPA; t1870 ran it on yyz2-c31u02, which this
  spec rules out: run it on d30u08 host CPUs under `ttp lock --cpu yyz2-d30u08` or blx04 through fasth3-cpu).
- chain detached: `ttp detach chain1886 --idle-ok "waits on the yyz2-d30u08 broker" -- ...`; hand off `waiting`.
- after the rows: ROWS note, note to ltx-rt-mac (`ttp note --reply 1179cf75653eeb40`), review, checks, push (land branch
  with only 7fb3b2075fbd), landed note, LTX-RT-SERVE.txt line 1, note to sulphur.

## State at 04:57 PST 12-14 (run 7353, after the coordinator update of 04:43 PST)

Update (ltx-rt-mac's design, note 4d92dbea565bc278; it wins over the spec): the tree change is Flash only.
- references.py `encode_references(..., audio_pad_to_max_duration=True)`; True = today's call (`pad_waveform_to_max_duration`).
- pipeline_minimax_h3.py class attribute `_reference_audio_pad_to_max_duration = True`, passed to the call;
  `MiniMaxH3FlashPipeline` overrides False (voice encoded at 800 * ceil(N / 800); empty and over-long checks).
- audio cache key `(audio, policy, reference_media_key(waveform))`; pictures unchanged.
- leave the fixed silent warm-up alone (head 7fb3b2075fbd changed it: revert); fix the helper's invariance comment.
- CPU tests through the real `encode_references` with a boundary-sensitive stub (204000, 203999, 204001, 165333,
  under one hop, 604 hops, empty, over-long; stereo order; cache base -> Flash -> base; default unchanged).
- my call kept: Flash gets the own-length rows through the one 604-hop device shape, pad rows zeroed after each conv
  (encoder `pad_samples`); show in a CPU test that this equals an 800 * L encode; tell ltx-rt-mac.
- notes to ltx-rt-mac: `ttp note --reply 4d92dbea565bc278 '<text>'`. Only the two Flash cells decide.

Done: kits in <root>/tt-project/t1886/ (flash1886.sh + drive1886fl.py, voice1886.sh, rows1886.sh + rows1886.py,
chain1886.sh), staged on the box under /mnt/raid/smarton/fasth3-d30u08/t1886 (ledger #10375); old-head after tree
/mnt/raid/smarton/fasth3-d30u08/tree-7fb3b2075fbd. Chain started 04:55 PST:
`ttp detach chain1886 ... chain1886.sh ref-before fl-before ref-after fl-after` (sent with BROKER_BOX_QUIET=1; the
drivers have no quiet marks, so seconds rows are "not clean": report them with load and chip clock).
State: <root>/tt-project/t1886/broker/{chain.log,<cell>-<side>-<try>.*}; rc file
<root>/tt-project/state/runs/7353/chain1886.rc.

Next: 1) rework the code to the design, host tests (scratch/h3host.sh), commit; 2) stage the reworked head as a new
after tree (flash1886.sh checks tree sums: add the mapping and its sums file, replace by rename), re-run
`chain1886.sh ref-after fl-after` after removing those .done/.rcseen files; 3) `bash <root>/tt-project/t1886/rows1886.sh ref`
and `fl` (ECAPA is a stub: no speechbrain here; files only on yyz2-c31u02, which this spec rules out); 4) ROWS note,
receipts from /home/smarton/fasth3/data/t1881, tell-first note to ltx-rt-mac; 5) review, slop, checks, -land branch
with the code commits only, `ttp push --detach`; 6) landed note, LTX-RT-SERVE.txt line 1, note to sulphur.

## State at 05:06 PST 12-14 (run 7353, 8 compactions: hand-off `waiting` on the chain)

Code: head 759b1ee379de "minimax_h3: only Flash encodes a reference voice at its own length" on top of
7fb3b2075fbd. The land branch takes these two code commits only (squash into one is fine). +159/-30 in models/.
- Base pipeline: unchanged call, voice host-padded to 604 hops (`audio_pad_to_max_duration=True` default).
- Flash: `_reference_audio_pad_to_max_duration = False` -> waveform padded to a whole hop only (800 * L); the device
  encoder still runs its one 604-hop shape (`pad_samples`), pads on device and zeroes the pad rows after each conv.
- Cache key `("audio", policy, reference_media_key(waveform))`.
Tests (host, `ttp clip -- scratch/h3host.sh $PWD <args>`):
- head: test_policy + test_flash + test_references + test_lowres_steps -> 491 passed, 1 skipped
  (before the `expect_error` fixture swap, same code); after it `-k encode_references` -> 11 passed.
- today's code (pipelines/minimax_h3 + models/audio_vae/minimax_h3 from cfce12888e58, head tests):
  `-k "encode_references_voice_rows or empty_or_too_long or once_per_pad_policy or adopt"` -> 10 failed, 5 passed.
- NOT run: test_audio_minimax_h3.py::test_encode_padded_on_device_gives_the_own_length_rows (the box venv's
  diffusers 0.38.0 has no AutoencoderKLMiniMaxH3Audio). The CPU proof of "604-hop shape with zeroed pad rows equals
  the 800 * L encode" is on the stand-in conv stack `_VoiceEncoder`, not the ttnn code. Say so to ltx-rt-mac.

Chain (detached 04:55 PST): `chain1886.sh ref-before fl-before ref-after fl-after`; log
tt-project/t1886/broker/chain.log: ref-before rc 0 (162 s), fl-before rc 0 (121 s), ref-after rc 0 (161 s), fl-after
pending at 05:04 PST. The two `after` jobs run tree-7fb3b2075fbd (v1): the same Flash voice rows as the final head,
but v1's warm-up differs and v1 also changed the base pipelines. They are an early read only.
Root kit committed with tp-commit: d69ec220bbf5 (fasth3-opt).

Next steps, in order:
1. Read the chain's rc and chain.log.
2. Stage the final head as a new after tree on the box: `cp -al $T/tree-cfce12888e58 $T/tree-759b1ee379de`, rsync
   the changed files (break the hard links: rsync without --inplace), write COMMIT, make
   `$Q/tree-759b1ee379de.changed.sha256`; in flash1886.sh map side `after` to it (replace by rename, refresh
   flash1886.sha256 if it lists the script); move `$Q/out/after` to `$Q/out/after-7fb3b2075fbd`; in
   tt-project/t1886/broker remove `ref-after.done`, `fl-after.done` and `*-after-*.rcseen`; then
   `ttp detach chain1886b --idle-ok "waits on the yyz2-d30u08 broker" -- bash <root>/tt-project/t1886/chain1886.sh ref-after fl-after`.
3. `bash <root>/tt-project/t1886/rows1886.sh ref` and `fl`. ECAPA is a stub: build
   /home/smarton/fasth3/data/t1886/ecapa/{venv,dl-ecapa} from the public HF repo speechbrain/spkrec-ecapa-voxceleb
   (through fasth3-cpu), then `STEPS=ecapa,table bash rows1886.sh <cell>`; if it cannot be built, report the
   likeness row as missing.
4. `ttp note "ROWS h3 voice encode: ..."` (promised for about 06:30 PST: it slips, say so).
5. Receipts for ltx-rt-mac from /home/smarton/fasth3/data/t1881 (loaded module file, dependency hashes, interpreter,
   command line; unavailable where not saved) + my source and test receipts; tell-first note
   `ttp note --reply 4d92dbea565bc278 '...'` (what, files, rows, when; Flash keeps the one 604-hop device shape and
   why; the gap above). One-line note already sent: 21376003217e838a.
6. Optional read: lx / eros before and after once with the attribute flipped in the job's driver only.
7. No Flash row worse: rebase on the ltx-rt tip, opus tt-ponytail-review subagent, `ttp slop --diff`,
   `ttp checks --target origin/ltx-rt`, line count, -land branch with the code commits, `ttp push --detach`; then
   `ttp note "landed: <sha> ..."`, line 1 of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt, `ttp note --to sulphur`.
   A row worse: no push, hand off with the rows.

## State at 05:32 PST 12-14 (run 7374, after its 3rd compaction)

Code head for the landing: 759b1ee379de (7fb3b2075fbd + 759b1ee379de on cfce12888e58, the ltx-rt tip; 7 files, +159/-30).
Nothing pushed yet.

Done:
- Four Flash jobs through the yyz2-d30u08 broker, rc 0: ref-before, fl-before (tree cfce12888e58), ref-after, fl-after
  (tree 759b1ee379de). Rows on the project host: `/home/smarton/fasth3/data/t1886/rows-{ref,fl}.json`, `ecapa.json`,
  sheets in `sheets/sheets-{ref,fl}/` (made with `scratch/sheet1886.py` on the box CPU).
- Rows, before / after. Cell ref (Flash reference voice, 6 forwards, sequence 78025 -> padded 79872 both sides):
  ECAPA span s42 0.6380/0.6247, s43 0.5559/0.5453, s44 0.4912/0.5625 (mean 0.5617/0.5775; line 0.68: below it on both
  sides). RMS dBFS -15.81/-15.81, -13.87/-14.22, -15.41/-15.59; clipped samples 93/68, 117/104, 57/57; noise floor
  -53.3/-51.0, -48.4/-50.8, -48.7/-48.5; speech share 0.783/0.779, 0.767/0.757, 0.747/0.767. PSNR-Y after vs before
  mean/min 29.26/22.99, 26.51/22.43, 28.59/23.93. Frame 0 minus first picture -1.52/-1.57, -1.46/-1.51, -1.53/-1.52;
  last frame minus last picture -0.72/-0.65, -0.58/-0.47, -0.48/-0.66. Seconds 15.90/15.98, 15.89/16.00, 15.90/15.96
  at host load 52/107, 42/108, 45/113: not a clean row.
- Cell fl (Flash first + last + voice hedgehog, 78205 -> 79872): ECAPA 0.0161/0.0568, 0.0265/0.0352, 0.0594/0.0592
  (voice not matched on either side). RMS -11.93/-11.95, -11.84/-11.97, -11.48/-11.67; clipped 125/142, 218/196,
  298/248; noise floor -51.5/-56.1, -54.7/-58.1, -58.4/-60.6. PSNR-Y mean/min 28.54/22.14, 31.40/23.78, 33.02/26.02.
  Frame 0 minus first -1.34/-1.32, -1.48/-1.53, -1.48/-1.54; last minus last picture -2.85/-2.98, -2.77/-2.75,
  -2.73/-2.79. Seconds 16.26/16.41, 15.90/16.02, 15.91/15.99 at load 10/45, 11/45, 10/38.
- Both cells: traces 1 at the first clip and 0 after, both sides; program cache misses equal at the first clip and 0 on
  every later clip, both sides; the script's defect list is empty.
- Frames looked at (sheet-s42 of both cells, pair-s43 ref, pair-s42 fl): frame 0 is the start picture and the last
  frame the last picture on both sides; the differences are other motion in the middle; no artifacts, seams, darkening.
- Update of 05:15 PST (user order 5857, the hang of 33060df8d39f): acked; no job of mine for it; the optional LightX2V
  and ErosMax reads are dropped to leave the broker free; my four Flash jobs ran clean on trees that hold 33060df8d39f.
- Root kit commits on fasth3-opt: 0539538d91b7, 5b7177bafd26, 74fee02a0269 (side ab: `drive1886ab.py`).

Running: `chain1886c` (detached; `chain1886.sh ref-ab`): one job, both pad policies in one process on the after tree,
for a clean seconds row. Rows land in `$Q/out/ab/ref/results.jsonl` on the box (fields `pad_to_max`, `encode_again`,
`clip`): clips 0-1 unread, 2-5 encode the voice again (padded, own, padded, own), 6-9 kept rows, clip 10 is seed 42 at
the tree default and must equal the after job's s42. Check: `ttp detach --check $TTP_RUN_DIR/chain1886c.rc`.

Left, in order: read the ab rows; `ttp note "ROWS h3 voice encode: ..."`; tell-first note to ltx-rt-mac
(`ttp note --reply 4d92dbea565bc278 '...'`: what, files, rows, receipts, push time); opus ponytail review on
`git diff origin/ltx-rt..759b1ee379de`; `ttp slop --diff`; `ttp checks --target origin/ltx-rt`; land branch from the
tip with the two code commits; `ttp push`; `landed:` note; line 1 of LTX-RT-SERVE.txt; `ttp note --to sulphur`;
result.json with `message`, `self_check`, note ids, `no_push`.

## State at 05:43 PST 12-14 (run 7374, after its 4th compaction)

- Code head a4018053b4f8 (7fb3b2075fbd + 759b1ee379de + the comment fix: the 204000-sample voice is 6.375 s at 32 kHz,
  never 4.25 s). That commit ran with `SKIP=check-models-do-not-import-tests`: the hook scans all of models/ and fails on
  `models/tt_dit/tools/diffvae_bench.py:756`, which is on the ltx-rt tip (LTX file, not mine, LTX work is stopped).
- One-process seconds job ref-ab-a (broker JOB 181, rc 0, 242 s, after tree, split on, t_factor 8): rows in
  `/home/smarton/fasth3/data/t1886/ab-ref-results.jsonl`. Steady, voice kept: padded 15.879 / 15.840 s, own length
  15.841 / 15.854 s; voice encoded again each clip: padded 15.952 / 16.006 s (encode 0.119 s), own 16.022 / 16.005 s
  (encode 0.118 / 0.116 s); first own-length clip 16.481 s with encode 0.125 s (no new program); trace capture only at
  clip 0; clip 10 byte-equal to the after job's s42. Seconds unchanged, no new program, no retrace.
- Ponytail review (opus, fresh context) on 759b1ee379de: Ship. Notes: (1) the 4.25 s comment (fixed, a4018053b4f8);
  (2) with the encoder not time-sharded (MINIMAX_H3_AUDIO_T_SHARD=0 or a WH preset) the silent warm-up builds no mask
  multiplies, so the first Flash voice after a load builds about 22 programs; (3) squash the code commits into one.
- Updates of 05:33 PST (acked): task 1891 owns the device hang (voice encoder split across chips, 2381a5e15bf); every
  row says whether the split was on (ON in all 5 jobs so far); a job that ends in a device timeout is not resent as it
  is (`FIRST voice hang:` note first, then the cell with the split off); at the landing rebase on the tip, rerun the CPU
  tests by exact id, and if the 4x8 preset changed, one before/after pair on the landing head.
- Running: `chain1886d` = job ref-ab0-a (broker JOB 182, sent 05:40 PST): the same one-process plan with
  MINIMAX_H3_AUDIO_T_SHARD=0 (root commits 74fee02a0269 drive1886ab.py, 634aaedfce7b side ab0). Rows land in
  `$Q/out/ab0/ref/results.jsonl` on yyz2-d30u08.
- Left, in order: read ab0; `ROWS h3 voice encode:` note; tell-first note `ttp note --reply 4d92dbea565bc278`; land
  branch from origin/ltx-rt with ONE squashed code commit; CPU tests by exact id; `ttp slop --diff`;
  `ttp checks --target origin/ltx-rt`; `ttp push --detach`; `landed:` note; serve file line 1; note to sulphur;
  result.json (message = the chat answer).

## State at 05:50 PST 12-14 (run 7374, after its 5th compaction)

- Worktree is on the LAND branch `ttp/t1886-h3-reference-voice-encode-at-the-voice-s-land`, head 5a1398f09180
  (= origin/ltx-rt cfce12888e58 + one code commit, +159/-30). `ttp checks --target origin/ltx-rt` passed on it
  (4 checks, `$TTP_RUN_DIR/checks1886.log`); the head will change with the added tests, so checks run again.
- Job ref-ab0 (split OFF, `MINIMAX_H3_AUDIO_T_SHARD=0`, broker JOB 182, rc 0): first own-length clip 16.978 s with
  encode 0.741 s (no compile cost); encoded again padded 16.539/16.589 s (encode 0.679/0.678), own 16.631/16.627 s
  (0.742/0.741): +0.06 s per new voice; kept voice 15.83-15.89 s both policies; seed-42 clip byte-equal to the
  split-on after clip. Data: /home/smarton/fasth3/data/t1886/ab0-ref-results.jsonl.
- 05:45 PST update (acked): bind the candidate to ltx-rt-mac's contract (its note 48d5642ba8048e7b) before the
  landing; reply with `ttp note --reply 48d5642ba8048e7b`. Wanted: F = 1 and shard boundaries, lengths
  1/799/800/801/max, stereo rows, posterior means + normalized packed rows with ranges, dtype, denominator,
  atol/rtol and the measured error; program/cache identities and mask lifetimes; full commit + module + bindings.
  Tests that land stay few: boundary lengths in the parametrize and the factor <= 1 `_zero_tail` mask test.
- Note ids so far: 21376003217e838a (one line), 2759250dd04c7014 (tell-first). Rows were posted 05:46 PST.
- Steps left: (1) add the two test additions, run by exact id with `$TTP_RUN_DIR/h3host.sh`; (2) device parity job
  of the audio encoder alone on yyz2-d30u08 (broker), F = 1 and F = 8, against the authors' model on CPU
  (`/home/smarton/fasth3/data/t1881/vae_audio_mod.py`); (3) receipt reply; (4) fetch, rebase if the tip moved,
  amend the one land commit, slop, checks, `ttp push --detach`; (5) landed note, LTX-RT-SERVE.txt line 1, note
  to sulphur; (6) result.json.

## State at 06:00 PST 12-14 (run 7374, after its 6th compaction)

- Land branch `ttp/t1886-h3-reference-voice-encode-at-the-voice-s-land`: ONE commit 0ef5cfaa8ead on origin/ltx-rt cfce12888e58 (+181/-30).
  It now also holds the two tests ltx-rt-mac's contract asks for (its note 48d5642ba8048e7b): the pad-policy test at
  lengths 1 / 799 / 800 / 801 / max, and `test_zero_tail_masks_an_encoder_that_is_not_t_sharded` (factor <= 1 mask).
  `ttp checks --target origin/ltx-rt` passed on 5a1398f09180 (before the amend): run it again on the final head.
- Device parity job for the contract: root kit c2dbdadde145 (`tt-project/t1886/drive1886par.py`, sides par / par0 in
  flash1886.sh, vae_audio_mod.py). Sent 06:00 PST: `chain1886p` = ref-par (split on). Next: ref-par0 (split off).
  Rows: box `/mnt/raid/smarton/fasth3-d30u08/t1886/out/{par,par0}/ref/par.jsonl` and par.pt.
- Then: reply to ltx-rt-mac (`ttp note --reply 48d5642ba8048e7b`, the receipt), fetch + rebase if the tip moved, slop,
  checks, `ttp push --detach`, landed note, LTX-RT-SERVE.txt line 1, note to sulphur, result.json.
- Push time told to ltx-rt-mac: about 07:00 PST. Past it: `ttp note "TIME voice encode: <new time>"`.

## State at 06:15 PST 12-14 (run 7374, after its 7th compaction)

Land head 0ef5cfaa8ead29bf1e51078c78cf12f53c338ca8 on ltx-rt cfce12888e58 (tip unchanged at 06:14 PST). Slop clean, `ttp checks --target origin/ltx-rt` passed on it.

Native parity of the voice encoder alone (jobs ref-par try b, split on F=8, 608 hops; ref-par0 try a, split off F=1, 604 hops; both rc 0 on yyz2-d30u08, tree 759b1ee379de, modules byte-equal to the land head). Rows: /home/smarton/fasth3/data/t1886/par/{par,par0}/par.jsonl, table by tt-project/t1886/parsum.py (root commit baf532d24e4a).
- A (device bf16, fixed shape) against the authors' CPU fp32 at own length, posterior mean, rel RMSE: 1 sample 0.35 %, 799 0.39 %, 800 0.32 %, 801 0.41 %, 204000 0.84 %, 483200 0.89 %, voice.wav 2.51 % (PCC 0.99969); last 16 rows <= 0.46 %.
- A equals the device encode at own length bit for bit at every length run (split off: all 7; split on: 204000, 483200, voice). Split on equals split off bit for bit, all 7.
- Program cache: split on 20 -> 170 at the first encode, then flat for every length; split off 20 -> 126, then flat. Masks 0 before, 12 at release, 0 after.
- voice.wav error sits in few rows: row 30 rmse 0.25, row 74 0.11, 6 of 255 rows over 0.05, median 0.016. Device bf16 error, the same before and after this change: a follow-up, not this task.

Next: (1) receipt reply `ttp note --reply 48d5642ba8048e7b`; (2) `ttp push --detach`; (3) after it lands: `landed:` note with the 40-char sha, line 1 of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt, `ttp note --to sulphur`; (4) result.json.

## Landed 06:22 PST 12-14 (run 7374)

- ltx-rt 0ef5cfaa8ead29bf1e51078c78cf12f53c338ca8 (`ttp push`, started 06:17 PST, pushed by 06:22 PST; marker tt-project/state/pushes/t1886-20261214-141719-1193097.json).
- After-push steps done by tt-project/t1886/afterpush.sh (stamps in /home/smarton/fasth3/data/t1886/afterpush): `landed:` note, line 1 of LTX-RT-SERVE.txt moved from cfce12888e58, note to sulphur 3481d6f9559fbc5e (no key changes).
- Receipt to ltx-rt-mac for its contract 48d5642ba8048e7b: note b4e32a3d0b1085fc. Tell-first: 2759250dd04c7014.
- Nothing left for this task. Follow-ups are in the hand-off (Flash likeness under 0.68; the device encoder's bf16 error on a real voice; the first + last cell on the landing head only if ltx-rt-mac asks).

## Acceptance after the landing, 06:35 PST 12-14 (run 7374)

- The coordinator's 06:20 PST update (ltx-rt-mac's note 598c0015b02746e2: bucket rows before the landing) arrived at 06:22 PST as the push ended. The receipt b4e32a3d0b1085fc had said "about 06:45 PST unless you object"; the push started 06:17 PST (my error on the time).
- Buckets from the saved parity tensors (tt-project/t1886/accept1886.py, root commit ef872a68ff22; rule in its header, 5 % per bucket, A bit-equal to B): pass, 0 of 68. Rows: /home/smarton/fasth3/data/t1886/par/accept.txt, accept.json.
- Notes: receipt to ltx-rt-mac d9c24235c22df42c (reply to 598c0015b02746e2), landing tell 9b7ac54d9991c832 (reply to e507442db34a726d), `ROWS voice encode acceptance:` posted.
- Left (follow-up in the hand-off): the F=8 shard-edge lengths (multiples of 76 hops) and B under 64 hops with the split on: two broker jobs, par0 then par.

## Task 1892, run 7390: the shard-edge lengths (plan, 06:50 PST 12-14)

State at the 3rd compaction: nothing changed yet, no job sent, nothing detached, no note sent.

Findings (reads only):
- origin/ltx-rt = 0ef5cfaa8ead. Box yyz2-d30u08: READY, no HOLD, no NOT-USABLE, broker idle at 06:48 PST (last job 200).
  `tree-0ef5cfaa8ead` is NOT staged yet (recipe: the lines "tree of the landed commit" above; hard-link copy of
  tree-759b1ee379de, the files that differ replaced by rsync without --inplace, COMMIT, `$Q/tree-0ef5cfaa8ead.changed.sha256`).
- B under 64 hops with the split on: the halo op (`neighbor_pad`, validate: padding <= rows on a chip in that dim) refuses
  a halo wider than a chip's rows on the host, a Python exception, no program sent. Rows a chip at the input of block k
  for H hops a chip: 800H, 400H, 100H, 25H, 5H (rates 2,4,4,5,5); the dilation-9 k=7 conv needs 27 rows, so 5H >= 27,
  H >= 6: own-length shapes of 48 hops and up are supported, 8..40 hops are refused. The F=8 job tries 56, 48, 40 and 1 hop last.
- Time: par0 job 195 took 201 s with 3 new B shapes: about 56 s fixed + 46-52 s a new B shape. F=1: every hop count is its
  own shape, so the 10 edges run as two jobs of 5 new shapes; F=8: shapes round up to 80 / 152 / 160 / 536 (4 new) + small B's.
- accept1886.py hardcodes sides par0/par and fits the affine map on case randn483200: every job's list holds 483200 and
  the script gets its sides as arguments.

Plan (kit under the root's tt-project/t1886, tp-commit):
1. drive1886par.py: lengths from env `T1886_LENGTHS` (unset = the old list), par.pt saved after the A loop and after each B,
   a deadline guard from `T1809_DEADLINE`, B's under 64 hops with the split on behind `T1886_SMALL_B=1`, run last, then one
   more A of 483200 to show the encoder still works.
2. flash1886.sh: sides edge0a, edge0b (split off) and edge (the preset's split) on tree-0ef5cfaa8ead, cell ref.
   Lengths (samples): edge0a 60000,60800,60801,61600,120800,121600,483200; edge0b 122400,424800,425600,426400,482400,483200;
   edge = all of them + 44800,38400,32000,800 for the small B's.
3. chain1892.sh (copy of chain1886.sh, send.sh with task 1892), `ttp detach ... --idle-ok "waits on the yyz2-d30u08 broker"`.
4. After: copy par.jsonl / par.pt per side to /home/smarton/fasth3/data/t1886/edge/<side>/, accept1886.py (sides as
   arguments, the same rule), rows to ltx-rt-mac (`ttp note --reply 598c0015b02746e2`), `ttp note "ROWS voice encode acceptance: ..."`.

## Task 1892, run 7390: state at the 4th compaction (about 07:00 PST 12-14)

Coordinator update of 06:42 PST: task 1891 turns the voice split off in the 4x8 preset, so the F=8 sides
set `MINIMAX_H3_AUDIO_T_SHARD=1` by its key and the rows say so; 1891's hang jobs go first on the broker;
rule fixed before the rows are read; a miss or unequal bytes: rows and hand-off only, no fix or revert on ltx-rt;
follow-ups 21657 / 21658 are not mine.

Done (root kit, uncommitted until tp-commit): `tt-project/t1886/drive1886par.py` (T1886_LENGTHS, T1886_SMALL_B,
deadline skip, save after each B, row A2), `flash1886.sh` (sides edge0a, edge0b, edge, edges on tree-0ef5cfaa8ead),
`accept1886.py` (sides as arguments `side:F`), new `chain1892.sh`, new `tree-0ef5cfaa8ead.changed.sha256`,
`flash1886.sha256` (driver line refreshed).
Sides: edge0a (split off; 60000,60800,60801,61600,120800,121600,483200), edge0b (split off;
122400,424800,425600,426400,482400,483200), edge (split on; all 12), edges (split on; 483200,44800,38400,32000,800
with T1886_SMALL_B=1: own length at 56, 48, 40 hops and 1 hop; from code 48 hops and up run, under that the halo op refuses on the host).

Box yyz2-d30u08: `/mnt/raid/smarton/fasth3-d30u08/tree-0ef5cfaa8ead.new` exists (hard-link copy of tree-759b1ee379de,
COMMIT = 0ef5cfaa8ead...). Not yet verified: the 2 changed files in it, the kit copies in `t1886/bin`, the hash checks, the `mv`
to `tree-0ef5cfaa8ead`. No job sent, no change-ledger entry yet.

Next: (1) flash1886.sh: SHARD=MINIMAX_H3_AUDIO_T_SHARD=1 for sides edge, edges; (2) finish the staging in short steps,
`sha256sum -c` of the three lists, `mv`; ledger entry; (3) tp-commit the six kit files; (4)
`ttp detach chain1892 --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1886/chain1892.sh edge0a edge0b edge edges`;
(5) after the jobs: par.jsonl / par.pt of `$Q/out/<side>/ref/` to `/home/smarton/fasth3/data/t1886/edge/<side>/`,
`accept1886.py /home/smarton/fasth3/data/t1886/edge edge0a:1 edge0b:1 edge:8 edges:8` through fasth3-cpu,
`ttp note --reply 598c0015b02746e2`, the `ROWS voice encode acceptance:` note, result.json with no_push.

## Task 1892, run 7390: jobs sent (06:52 PST 12-14)

- flash1886.sh: sides edge, edges set `MINIMAX_H3_AUDIO_T_SHARD=1` (the key reads "1 on, anything else off" at 0ef5cfaa8ead).
- Box: `/mnt/raid/smarton/fasth3-d30u08/tree-0ef5cfaa8ead` in place (COMMIT ok, 8 of 8 hashes ok; the old tree and
  `flash1886.sha256` verify too). Change ledger entry 10431 (undo: rm -rf of that tree; ends 12-21).
- Root kit committed with tp-commit: 370ff575a32c (six t1886 files), 8e1fff89b986 (`tt-project/t1892/collect.sh`).
- Task 1891's chain had ended (rc 0) and the broker was empty before the send.
- Chain: `ttp detach chain1892 ... chain1892.sh edge0a edge0b edge edges`; log and rc in
  `tt-project/state/runs/7390/chain1892.{log,rc}`; state in the root's `tt-project/t1892/broker`
  (`chain.log`, `<side>.done`, `ref-<side>-<try>.run.log`). First job: broker job 207 (edge0a), A rows at 0.74 s.
- Next (after the chain's rc file exists): `bash tt-project/t1892/collect.sh` in the root (copies par.jsonl / par.pt of each
  side to `/home/smarton/fasth3/data/t1886/edge/<side>/`, runs accept1886.py, writes `edge/accept.txt`); read the verdict
  line, the B rows of side edges (56 and 48 hops expected to run, 40 hops and 1 hop refused on the host, row A2 bit-equal),
  skipped / error rows; then `ttp note --reply 598c0015b02746e2 ...`, the `ROWS voice encode acceptance:` note,
  result.json with no_push. A job that ran to its time limit: `FIRST voice hang:` note, not sent again as is.

## Run 7399 (07:08 PST 12-14): the shard-edge rows, read and reported

- Chain done: broker jobs 207 (edge0a), 208 (edge0b), 209 (edge), 210 (edges) on yyz2-d30u08, all rc 0.
- `bash tt-project/t1892/collect.sh` (root) ran: rows in `/home/smarton/fasth3/data/t1886/edge/accept.txt`
  and `accept.json`, tensors in `edge/<side>/par.pt`.
- Verdict by the fixed rule: `tolerance 0.05 VERDICT MISS misses 0 of 178`. All buckets within 5 %
  (worst 3.98 % packed / 3.34 % mean, 152 hops, channel 0, last row). Fixed shape NOT bit-equal to
  own length at 60800 samples (76 hops) and 60801 samples (77 hops), at F=1 and F=8 alike: channel 1
  only, time rows 14/17/24 and 15/53/66, all 32 features, max abs 7.0e-4 (mean) and 7.4e-4 (logs),
  3e-5 of the reference RMS. A1 == A8 and B1 == B8 bit for bit (repeatable). Cause not known.
- Own length under 64 hops with the split on: 56 and 48 hops ran and are bit-equal; 40 hops and 1 hop
  refused by neighbor_pad on the host (error rows in edges/par.jsonl). A2 == A.
- Sent: receipt to ltx-rt-mac bb1fdd9745064f14 (reply to 598c0015b02746e2, text in
  `scratch/reply-598c.txt`); the `ROWS voice encode acceptance:` note.
- No fix, no revert (update point 4).

### Left in this run (coordinator update 07:12 PST)

- Binding of saved jobs ref-par-b (broker job 194) and ref-par0-a (195) from saved records only:
  (a) audio-VAE safetensors and config hashes, converted-device cache identity; (b) loaded encoder and
  author-module paths with hashes, dependencies, native build; (c) interpreter and command; (d) input
  and output tensor digests. One table, 'captured: <value and where>' or 'never captured', with
  `ttp note --reply 2bea81f47bbcae91` plus a `ROWS voice encode binding:` note. No render, no device job.
- Then result.json in runs/7399 (message for the chat, no_push), `tp-commit --check`.

### Binding of jobs 194 / 195: reads done, table written (run 7399, after the 3rd compaction, about 07:35 PST)

- All reads done, from saved records and read-only reads of our own files on yyz2-d30u08 (no render, no
  device job). Raw readings: `/home/smarton/fasth3/data/t1886/binding/box-readings.txt`; per-tensor digests
  `scratch/tensor-digests-194-195.txt` (sha256 a2e6d247..., made by `scratch/binding_digests.py`).
- The table, as five note texts: `scratch/binding-1.txt` (weights, cache), `-2` (modules, deps, build),
  `-3` (interpreter, command, saved files), `-4` and `-5` (tensor digests, summary). Each under 4,000
  characters, each ends with the AI tag.
- Outcome: captured = broker command, interpreter path and versions, module name and tree, build folder,
  cache path, the split of each job, the saved files. Never captured = weights and config hashes, cache
  content hash and its source weights, loaded `__file__` paths and hashes (encoder, author module), the
  author module's upstream source, driver and launcher hashes at job time, pytest argv, full environment,
  package list, native library hashes, tensor digests at job time.
- Exact next step: send each `scratch/binding-N.txt` with `ttp note --reply 2bea81f47bbcae91 "$(cat ...)"`
  (read the exit code, keep the ids here), then `ttp note "ROWS voice encode binding: ..."`, then
  `tp-commit --check` in the root and result.json in runs/7399 (`message` for the chat, `no_push`).

### Binding sent (run 7399, about 07:32 PST)

- Five replies to ltx-rt-mac's note 2bea81f47bbcae91, all rc 0: 78970d79b350ffc2 (1/5 weights, cache),
  ca9e94f85909e411 (2/5 modules, deps, build), 14f07fe703a066e8 (3/5 interpreter, command, saved files),
  62b28e1305fa24e1 (4/5 digests), 950ed03e60ebc6fd (5/5 digests, summary). `ROWS voice encode binding:`
  note filed (rc 0). `tp-commit --check`: none. Box hours of jobs 207-210 are in the day's file.
- Left: only the hand-off (result.json in runs/7399, `no_push`). Nothing of this task waits on a job.
- Open for the coordinator with ltx-rt-mac: the unequal bytes at 60800 / 60801 samples (cause not known).
