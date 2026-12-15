# t1931: reference voice encoder, time split off against on (parity read, no_push)

Times PST (host clock UTC: PST = UTC - 8). Run 7622 started 00:03 PST 12-15. Rows promised to the chat by 02:30 PST.

## Do 1, the read (done, no device), code of ltx-rt c43101b15110

- Split: `MiniMaxH3Pipeline._build_audio_encoder` (pipelines/minimax_h3/pipeline_minimax_h3.py) builds
  `MiniMaxH3AudioEncoder` with `ParallelFactor(factor=8, mesh_axis=1)` when `audio_t_shard` is true (4x8 preset; key
  `MINIMAX_H3_AUDIO_T_SHARD` read once at the pipeline build), else factor 1. The 8 time parts run the DAC trunk, are
  gathered (`_all_gather_t`) before the causal attention block (`pre_block`), then `mean_proj`.
- Pad: the pipeline's `encode_references` (references.py) pads every window on the host with zeros to 604 hops
  (483,200 samples, 15.1 s; `_reference_audio_pad_to_max_duration = True`, the class default, never set False), keeps
  rows `[:ceil(samples/800)]`. The encoder is built with `pad_samples = 604*800`; with the split on the device length
  is rounded up to hop*8: 608 hops (4 hops of alignment pad, zeroed after each conv by `_zero_tail`, masks released
  after each encode). So the 8 parts are always 76 hops (1.9 s) each: no window length gives uneven parts. A shorter
  window changes only the content (more zeros), not a shape.
- Halo: `_t_neighbor_pad` (layers/audio_ops.py) sends halo rows between neighbour columns through the audio CCL
  manager's buffers (shape-keyed, persistent, rewritten at each use; a row wider than a fabric packet goes in pieces,
  5b8e5dee0004).
- Second encode in one job: kept rows `_reference_rows` are keyed by (pad flag, sha256 of the windowed waveform), not
  by the split: the same voice at the same window in one pipeline is not encoded again; another window is a new encode
  on the same encoder. An encoder built for the other split is evicted and rebuilt (`_prepare_audio_encoder`), CCL
  buffers stay. Keep policy: the same with split off and on on one galaxy (line 2512 differs only in a distributed
  environment); a kept encoder that is not loaded while denoise traces are active releases the traces first, with
  either split.
- By design: no difference between off and on at any window. Proof in the tree before this task: only
  `test_audio_encode_as_the_pipeline_builds_it` (torch.equal at the full 604-hop random waveform) and task 1926's one
  10 s clip. Not tested before: content shorter than 604 hops, repeated encodes, shorter after longer, a rebuild.

## Do 2, the job

- Files: `parity1931.py` (driver), `job1931.sh` (job script; from t1930/job1930.sh). On the box:
  `/mnt/raid/smarton/fasth3-d30u08/t1931/{bin,cwd,home,out/<tag>,job.env}` (ledger entry made before the folder).
- Encoder built as the pipeline builds it (as the tree test), windows cut and padded as the pipeline does. Voices:
  `male0` (255 hops, the 10 s job's voice: its 10.125 s window leaves it whole = the control), `long` = male0 +
  female0 + male1 + female6 cut at 604 hops. Windows (frames/24): 51 f 2.125 s 85 hops; 79 f 3.292 s 105333 samples
  (not a whole hop; 132 rows); 123 f 5.125 s 205 hops; 159 f 6.625 s 265 hops; 243 f 10.125 s 405 hops; 363 f = 604
  hops; and exactly 1.9 s (76 hops, one part) and 3.8 s (152 hops, two parts).
- Builds in one process: off, on, off2, on2. off/on run 15 pad-to-max cases (c01..c15, with repeats c02, c11, c12
  and shorter-after-longer c04, c11, c13) and 8 pad-to-hop cases (h01..h08); off2/on2 run 5 cases after a rebuild.
- Rows: `out/<tag>/rows.jsonl` (kind encode | split | repeat | rebuild | build | ...), npy per encode.
- Kernel root build-a29b7b89691c (4th argument), host libraries build-91b739f8f40b, tree t1925/tree-c43101b15110.
- Codes: 0 all builds done, 7 stopped on time (send again with the same tag; done builds are skipped), 6 failed.

## Result of job 485 (broker job 485, yyz2-d30u08, tag parity; 00:24:57 to 00:26:24 PST; RC 0, 87 s)

- Rows: `rows-parity.jsonl` (146 rows); table: `python3 tt-project/t1931/table1931.py tt-project/t1931/rows-parity.jsonl`.
- split off against on: 38 of 38 equal, max abs 0.0, same hashes. Windows 1.9, 2.125, 3.29 (105333 samples, not a
  whole hop), 3.8, 5.125, 6.625, 10.125 (control, male0, hash a7830e316d80304b) and 15.1 s.
- repeated encode (same voice twice and a third time, a shorter window after a longer one, both splits): 18 of 18 equal.
- encoder built again after the other split: 10 of 10 equal.
- pad to a whole hop against pad to 604 hops (not a split comparison; the pipeline always pads to 604): 0 of 14 equal,
  only the last 11-12 kept rows differ (max abs 1.56-2.55), the same numbers with off and on.
- times: encode median 0.692 s off, 0.133 s on; build 9.3-10.5 s; first encode 1.57 s off, 2.49 s on; 0 kernels
  compiled (1021/1021 hits); queue 249.8 s behind the broker's health gate; host load 32.0 at start, 42.2 at end.

## Re-aim (coordinator update 00:36 PST; the serving project's note 2e9756c7506b4bea)

- Its 2+2 = two passes, not two time windows: 2 LCM steps at 2/3 size, learned upscale, 2 full refine steps; one voice
  encode a job (243 frames, 405 audio latents, voice padded to 604 hops). Keys: MINIMAX_H3_SAMPLER=lcm
  MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2 MINIMAX_H3_LOWRES_STEPS=2
  (its model: ErosMax ref2va, not run here; serving pins MINIMAX_H3_AUDIO_T_SHARD=0, runs no 2+2 voice job today).
- Read (c43101b15110, done 00:44 PST): nothing on the low-res stage (`_denoise_lowres`), the hand-off
  (`lowres_handoff_rows`), the upscale (`_learned_upscale`), the refine (`_denoise_refine`) or `_denoise` reads
  `audio_t_shard`, `_audio_encoder_t_sharded`, the encoder's t_factor or the audio CCL manager. The split decides only
  the encoder build (2664-2677) and, in a distributed environment only, the keep policy (2512). The voice is encoded
  once (3246-3268); a repeated voice reuses kept rows (references.py 333-343); `small` holds only anchored pictures.
  With dynamic length on (the 4x8 default) the halo buffers are transient (allocated, zero-filled, freed at each
  encode). With MINIMAX_H3_DYNAMIC_LENGTH=0 (what task 1926's job and the serving-like jobs set) trace_audio is on and
  the halo buffers stay allocated; the audio decoder shares the same buffer cache (key: shape, dtype). So the only way
  left for a difference with equal rows: device memory state (kept buffers shift later allocations; an op that reads
  memory it did not write), or the 2+2 clip not being the same from run to run at all (LCM noise): hence a repeat arm.
- The earlier candidate (a second encode after a trace replay) does not fit: there is one encode a job.
- Job two (the update's): base LightX2V voice + first + last, seed 42, 243 frames, 1344x768, the 2+2 keys; arms off,
  on, off again (each its own python process: the key is read at the pipeline build); hashes of the rows of
  `encode_references`, the rows into and out of `lowres_handoff_rows`, `_learned_upscale`, the refine's result, frames
  and sound. Kit copied from the box: `kit/drive1926.py`, `kit/job1926.sh` (task 1926's proof kit, `$T/t1926/bin`).
  Hooks to wrap (no key exists): module globals `encode_references`, `lowres_handoff_rows`; `pipe._learned_upscale`,
  `pipe._denoise_refine`, `pipe._decode_video`, `pipe._decode_audio`. Upscaler file:
  `$T/models/upscaler/upscaler.safetensors` (key MINIMAX_H3_LOWRES_UPSCALER, read at the build). job1926.sh passes a
  fixed env: the 2+2 keys go in through `T1908_REQENV` or an edit. 1926's lazy arm took 140-153 s a job, all cached.
- Not sent: the encoder-only poison step in parity1931.py (builds offp, onp; fills the kept halo buffers with 512.0
  and encodes again). Written and compiled, never run.

## Job two (broker job 494, yyz2-d30u08, tag two; sent 00:54 PST 12-15; detached as t1931-two of run 7622)

- Files (commit 3bd571536ad1; on the box in `$T/t1931/bin`): `two1931.py` (kit/drive1926.py + host-tensor rows at
  the stage borders), `job1931b.sh` (kit/job1926.sh + the 2+2 keys, the upscaler file, finished arms kept on a
  resend, code 7 when an arm did not start or stopped itself), `cmp1931.py` (compare two arms).
- Arms off, on, off2 (off again; skipped by the script when the off and on clips are byte-equal), each its own python
  process. Steps: `T1908_STEPS=3` (2 forwards, both small with LOWRES_STEPS=2, then 2 refine steps = the serving
  shape; Turbo's `_build_schedulers` takes any count for the plain LightX2V LoRA file). If 3 fails: `T1931_STEPS=5`
  (line `STEPS=` in job1931b.sh reads it; pass it through `$T/t1931/job.env` or edit the default) and say so.
- Send line (same tag again on code 7; finished arms are kept):
  `ttp detach --step none t1931-two --idle-ok "waits on the yyz2-d30u08 broker" -- tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1931 two 570 "<what>" -- bash $T/t1931/bin/job1931b.sh $T/t1925/tree-c43101b15110 c43101b15110 $T/build-91b739f8f40b off,on,off2 voice serving lx 0 0 $T/build-a29b7b89691c`
  (T=/mnt/raid/smarton/fasth3-d30u08). Broker state: `broker/two.*` (`two.rec`: `RC <code> SECONDS <s>`).
- Read: `ssh yyz2-d30u08 "nice -n 19 $T/venv/bin/python $T/t1931/bin/cmp1931.py $T/t1931/out/two off on"`, then
  `off off2`; job log `$T/t1931/out/two/job.log`; copy `out/two/rows.jsonl` to `tt-project/t1931/rows-two.jsonl`.
  Row names: `enc.audio.in`, `enc.audio.out` (the one voice encode), `enc.out.*` (rows of `encode_references`, the
  low-res copies included), `lowres.in.*`/`lowres.out.*` (small stage), `handoff.in.*` (latent after the small
  stage), `upscale.*`, `handoff.out.*` (after the upscale), `refine.out.*`, `decv`/`deca`, clip rows (frames, sound).
  Check that `handoff.*` and `upscale.*` rows exist: if not, the stage was skipped (the log names the reason) and the
  job did not hit the 2+2 case.
- Risks: cold kernels at 896x512 and for the upscaler (an arm stops itself, code 7: send again); an arm over 430 s.

## State

- 00:27 PST: job 485 read, rows and broker state committed (57069037a147). 00:36 PST: ROWS notes sent (encoder rows).
- 00:44 PST: read for the re-aim done. 00:54 PST: job two sent (broker job 494). /dev/shm temp files deleted.
- Next (the wake): read job 494 as above; on code 7 send the same line again; then (a) are `enc.*` rows equal off
  against on, (b) if so the first name that differs, and whether off2 equals off. Note `ROWS voice split parity: ...`
  (under 900 characters; past 02:30 PST first `ROWS voice split parity, times: ...`). One reply to the serving
  project: `ttp note --to <serving project> --reply 2e9756c7506b4bea "..."` (check `ttp note --help` for the reply
  option), under 900 characters, ends `[Authored by AI]`: encoder rows bit-equal at 1.9-15.1 s windows incl. the
  10.12 s / 405-row case, on repeats and rebuilds; nothing on the low-res, upscale or refine path reads the split;
  the base LightX2V 2+2 result; the earlier "second encode" candidate withdrawn (one encode a job); the ErosMax
  path not run. Then result.json (cells control-10s, short-windows, uneven-length, repeated-encode, answer-sent;
  `message` = the chat answer with the table; no_push). If a fault shows: rows and cause only, the fix is a follow-up.
- Run 7635 (01:55 PST): the detached send of run 7622 ended rc 75 at 01:49 PST ("55 minutes and broker job 494 has
  not ended: probe and collect later"): not a job failure, the route was down. The Mac bridge route to every yyz2 box
  is down since about 01:04 PST (loopback forward 127.0.0.1:2251 refused; `ttp machines outage`, owner ttproject).
  Coordinator update 01:56 PST: no retry loop, no route of my own; one times note, then wait on
  `timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=8 yyz2-d30u08 true || exit 1`. Times note sent 02:00 PST.
  Job 494 is unread; `broker/two.job` is still there (no collect yet, no box-hours row yet).
- Run 7637 (02:01 PST): the hand-off with collect.sh as on_pass_cmd was refused (an on_pass_cmd must write a done
  hand-off itself); the wait now has only the ssh probe, and the wake runs `bash tt-project/t1931/collect.sh` itself.
- `collect.sh` (run by the wake, read-only, safe to run twice): `send.sh collect` for tag two,
  then the rc file, the job log's tail and `cmp1931.py` for off/on, off/off2, on/off2 into `collect-two.txt`, and
  `rows.jsonl` into `rows-two.jsonl`; commits them; exits 3 so the task wakes. On the wake read `collect-two.txt`
  first (if it is missing or its ssh failed, run the read lines of "Job two" by hand).
- Written outside the task folder: only `/mnt/raid/smarton/fasth3-d30u08/t1931` on the box (ledger #10764, ends 12-22).

## Run 7647 (04:11 PST 12-15): a watcher for the route windows (the coordinator's update of 04:10 PST)
- Route still down at 04:15 PST (the loopback forward refuses the connection).
- Watcher: `tt-project/t1931/watch1931.sh`, detached as t1931-watch of run 7647 at 04:17 PST (pid 1307607; log and
  rc in tt-project/state/runs/7647/; the rc path is also in `tt-project/t1931/watch.rcpath`). One ssh try about every
  60 s (BatchMode, ConnectTimeout 8, one connection at a time), until 14:16 PST. In a window: one connection runs
  fetch-two/remote.sh on the box (cmp1931.py for off-on, off-off2 and on-off2 into $O/cmp-*.txt, a short excerpt of
  each arm's own log into $O/excerpt-*.txt, then sha256 and size of each file); then one connection a file:
  `tail -c +N` onto fetch-two/<name>.part (a cut file is kept and continued), sha256 against the box, renamed when
  whole. Then the kit's collect (the box-hours row), DONE, tp-commit. Written on the box: only those cmp and
  excerpt files, in our own folder t1931/out/two.
- Files arrive in `tt-project/t1931/fetch-two/`: DONE (last), manifest.txt (rc file, broker status, ls of the out
  dir), rc-two.txt, job.log, rows.jsonl, cmp-*.txt, excerpt-*.txt, points-*.jsonl. GAVE-UP: the end time was reached.
- Wait: `bash tt-project/t1931/wait1931.sh` (no ssh; 0 with DONE or when the watcher ended without it; 1 while it tries).
- Next step on the wake: `bash tt-project/t1931/read1931.sh` (one screen: job code, log, the stage rows of each arm,
  equal rows of each pair and the first that differs). Then judge: job code (7 = an arm not started or stopped
  itself: one more job, only on a route that holds; say so in a ROWS note with times, send nothing into a window of
  minutes); `handoff.*` and `upscale.*` rows there; (a) enc.audio.* and enc.out.* equal off against on; (b) the first
  row that differs; off against off2 = run to run. Then the ROWS note, the reply to 2e9756c7506b4bea (under 900
  characters, ends [Authored by AI]) and result.json done with `message` = the chat answer.
- If the watcher ended without DONE: read its log, start it again the same way and write the new rc path into
  watch.rcpath. If the collect did not run (broker/two.job still there): step 1 of collect.sh, or
  `bin/fasth3-box-hours add yyz2-d30u08 1931 <seconds> <what>`.
- Dry run of the watcher against a local folder (WATCH1931_TEST=1 WATCH1931_T=<fake box> WATCH1931_F=<folder>):
  the resume from a cut file and the changed-file path both pass. read1931.sh tried on a made-up folder.

## Run 7647, the read of job two (broker job 494) - DONE

- The watcher caught a route window at 04:19 PST 12-15: 10 files whole and sha256-checked by 04:19:40 PST, the
  kit's collect ran (RC 0 SECONDS 206), its commit is d81d0d5ca0bf. Local copy: `fetch-two/`.
- Job 494 on yyz2-d30u08: 00:53-00:57 PST 12-15, 206 s, code 0. Base LightX2V, voice + first + last, seed 42,
  243 frames, 1344x768, the serving project's 2+2 keys. Arm off: t_factor 1; arm on: t_factor 8. Stage lines of
  both arms: "low-res first stage: 2 of 2 forwards at latent 32x56", "learned latent upscale to 84x48",
  "refine pass: 2 forwards from sigma 0.861". The 2+2 case was hit.
- Result: off against on 36 of 36 kept rows equal by sha256 (enc.audio 2, enc.out 2, lowres.in 3, main.in 6,
  main.out 6, handoff.in 2, upscale 2, handoff.out 1, lowres.out 2, refine.in 4, refine.out 2, deca 2, decv 2);
  frames sha bbea6cafdb1121f8 and sound sha 946adf7a6c3596c9 the same in both arms; 79 of 79 device points
  (points-off.jsonl against points-on.jsonl: name, shape, per-chip hash on 32 chips) equal. The job skipped the
  repeat arm off2 by its own rule (the off and on clips are byte-equal).
- Answer: (a) the rows of the one encode_references call are equal, low-res copies included; (b) the runs never
  differ. No fault in the tree found; no fix task. ErosMax, Mystic: not run (by order).
- Sent: the ROWS note, the reply to the serving project's note 2e9756c7506b4bea (our note 6cb9904ab77fd7a2).
- The clip wall seconds in the clip rows (44.8 s off, 54.0 s on) are first clips of cold processes under a host
  load of 29-32: not a timing.
- Nothing is left to do in this task.
