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
