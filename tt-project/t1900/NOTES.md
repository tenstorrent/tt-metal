# Task 1900: ErosMax voice on the no-person scene, scene or model

no_push: test clips, scores and table rows only.

## State 08:35 PST 12-14 (run 7416)

Done: read-in. Nothing staged, sent or noted yet.

Served ErosMax reference recipe (from serving's ltx_server/h3.py, read only, and vr9's PERF lines):
- file v1t.safetensors (40,222,982,712 bytes, sha256 204b9a5de028...), task ref2va, refs = first picture, last picture, voice
- load keys: H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=<v1t> H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
  MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi
  MINIMAX_H3_SDPA_MM_FIDELITY=lofi MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
- per request: MINIMAX_H3_PROMPT_KEYFRAMES=1, one pass (MINIMAX_H3_LOWRES_STEPS=0), the tree's Euler step,
  8 dense forwards (num_inference_steps=9), prompt as written
- not in the tree's job (serving's host steps): frame-0 lock, -15 dB audio lift, export sharpen, ToneHold
- serving's plain twin in vr9 ran task t2va; ours is the same ref2va job without the voice

vr9 rows to set beside (no-person scene ex1): ErosMax male3 seed 42 = -0.084; LightX2V female0 seed 42 = 0.511 / 0.519.

Plan: one broker job on yyz2-d30u08 (two if it does not fit 570 s), tree over build-a29b7b89691c.
- ErosMax process, seed 42: ex1 + male3, ex1 plain, man's pictures + male3, man's pictures plain
- LightX2V process (h3-fast-r2v, 4 forwards), seed 42: ex1 + female0, woman's pictures + female0

Frames: tt-project/t1893/drive1893.py (driver), tt-project/t1893/box/r1893.sh and tt-project/t1896/arm1896.sh (box script),
tt-project/t1898/prep1898.py + tt-project/t1886/rows1886.py (scoring).

Next step: find male3.wav / female0.wav, write drive1900.py, box/r1900.sh and plans, stage, lint, send.

## State 08:45 PST 12-14 (after compaction 4)
Settled since 08:35:
- Tree on the box: `tree-721c4cfd08d2` over `build-a29b7b89691c` (3 commits before served 33060df8d39f; they touch only
  the Flash pipeline, 7 scheduler lines of Flash's low-res endpoint and tests: served code for ErosMax one pass and LightX2V).
- Voices: vr9's original files are gone (serving's runs/33347/vr/in holds only prompt.txt). Rebuilt from task 1898's 16 kHz
  copies `/home/smarton/fasth3/data/t1898/rows/snd/ref-{male3,female0}.npy` as 16 kHz mono wav (the originals were 32 kHz
  stereo): caveat in the rows and in context_gaps. Other speaker for scoring: the other vr9 voice.
- Scenes: (a) no person = serving's ex1 first.jpg/last.jpg + its fixture prompt (by `ltx_cases.prompt_for`, python -I);
  (b) man = box `$T/t1756/in-man/{first,last}.jpg,prompt.txt`; woman = box `$T/t1756/in-woman/...` (all three exist).
- Pipelines (as tt-project/t1886/orig/drive1749.py and drive1856.py, which made the earlier voice rows):
  ErosMax `pm.MiniMaxH3Pipeline.create_pipeline(weights_dir("transformer_ref","text_encoder","vae","audio_vae"),
  task="ref2va", vae_output_type="yuv420", warmup=False)` with the v1t load keys; LightX2V `pt.MiniMaxH3TurboPipeline`
  same parts, `lora_path=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors`,
  `lora_strength=1.0, dit_fsdp=False`, keys `MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0`, 4 forwards.
- Job shape: one job tag `e1` (570): ErosMax process (4 clips: ex1+male3, ex1 plain, man+male3, man plain; seed 42,
  8 forwards), then a LightX2V process if time is left (ex1+female0, woman+female0; seed 42); else a job `l1` for it.
  The driver keeps each mp4 under out/<model>/clips and skips a clip whose mp4 exists.
- Order o937 (task 1895's) changes nothing here (acked).
Not done yet: data folder + ledger, voices, kit, drive1900.py, box/r1900.sh, plans, stage script, plan note, the send.
Next: write the driver from tt-project/t1893/drive1893.py (run loop lines 150-311, without marks, quiet calls and
timing rows), r1900.sh from t1893/box/r1893.sh, stage as tt-project/t1896/stage1896.sh, then
`ttp detach --step none t1900-e1 --idle-ok "waits on the yyz2-d30u08 broker" -- <send.sh> run yyz2-d30u08 1900 e1 570 ...`.

## State 08:47 PST 12-14 (after compaction 5)

Settled since the last block (nothing written or sent yet beyond this file):
- LightX2V reference route confirmed in tt-project/t1886/orig/drive1749.py: `pt.MiniMaxH3TurboPipeline.create_pipeline(...,
  weights_dir=weights_dir("transformer_ref","text_encoder","vae","audio_vae"), task="ref2va", vae_output_type="yuv420",
  warmup=False, lora_path=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors,
  lora_strength=1.0, dit_fsdp=False)`, keys `MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0`, `num_inference_steps=5`.
- ErosMax parts confirmed in tt-project/t1886/orig/drive1856.py:640-643 (`pm.MiniMaxH3Pipeline.create_pipeline`, same
  parts, no adapter), `num_inference_steps=9`. Audio trace: copy drive1856's two lines
  (`pipeline._warming_audio_trace, pipeline.trace_audio = pipeline.trace_audio, False`) for both models.
- Cache leaves for both routes exist on the box ($T/cache/dit/minimax-h3/): keep `cache._publish_cache = _no_leaf`.
- Box tree tree-721c4cfd08d2 has every name the driver uses (events.DenoiseStep, last_seq_len, bucket_ladder,
  export_video_audio_yuv, decode_reference_audio, MiniMaxH3Reference, policy PROMPT_KEYFRAMES).
- job.sh codes: 0 done, 7 stopped on time (send again with a new tag), 75 nothing opened; 7 and 75 end 0 for the broker.
- Man and woman inputs are read in place on the box: $T/t1756/in-man and $T/t1756/in-woman (first.jpg, last.jpg, prompt.txt).

Design (decided):
- drive1900.py: env T1900_ROOT, T1900_MODEL, T1900_ADAPTER, T1900_PLAN, T1900_DEADLINE, T1900_FORWARDS, T1900_SHA,
  T1900_JOB; each clip exported right after its render to ROOT/clips/<tag>.mp4, an existing mp4 is skipped (resume);
  markers done / stopped / failed; rows to results.jsonl.
- box/r1900.sh <models in order>: one process per model, out dir $K/out/<model>, a model whose `done` exists is skipped;
  under 200 s left before a load: exit 7.
- Clip order ErosMax: ex1+male3, man+male3, ex1 plain, man plain. LightX2V: ex1+female0, woman+female0.

Next step: write drive1900.py, box/r1900.sh, plan-eros.json, plan-lx.json, stage1900.sh, rows1900.py; data folder and
ledger entries; `TIME eros voice scene:` note; stage; send tag e1 (budget 570) with `r1900.sh erosmax lightx2v`.

## State 08:53 PST 12-14 (after compaction 6)

Done:
- Driver, box script, plans, stage script committed (04d9191fe0e9). Data folder `/home/smarton/fasth3/data/t1900`
  (ledger #10492), box folder `/mnt/raid/smarton/fasth3-d30u08/t1900` (ledger #10493). Kit staged with
  `tt-project/t1900/stage1900.sh` (10 files, hashes checked on the box). No-device collect check passed for both models.
- Plan note posted (`TIME eros voice scene: ...`).
- Job e1 sent about 08:50 PST: broker job 252 on yyz2-d30u08, through
  `ttp detach --step none t1900-e1 --idle-ok ... -- templates/broker-box/send.sh run yyz2-d30u08 1900 e1 570 ... -- bash /mnt/raid/smarton/fasth3-d30u08/t1900/r1900.sh erosmax lightx2v`.
  Detach rc file: `tt-project/state/runs/7416/t1900-e1.rc`, log `.../t1900-e1.log`. Never resend a job that waits.
- Scoring script `tt-project/t1900/rows1900.py` written (prep / table; ECAPA step is task 1886's `rows1886.py ecapa`).

Next steps, in order:
1. `ttp detach --check tt-project/state/runs/7416/t1900-e1.rc`. On the box: `cat $Q/rc/e1`, `ls $Q/out/*/clips`,
   `tail $Q/jobs/e1-<model>.log` (Q=/mnt/raid/smarton/fasth3-d30u08/t1900).
   - code 7 (stopped on time) or LightX2V not run: send again with tag `e2`, same command, when the queue is short.
   - a failure: quote the last 20 log lines and the first error line; fix, `stage1900.sh`, send with a new tag.
2. Fetch to `/home/smarton/fasth3/data/t1900/clips`: `out/<model>/clips/*.mp4`, `*.npy`, and `out/<model>/results.jsonl`
   as `results-<model>.jsonl` (rows1900.py reads `results-*.jsonl` there for the sample rates).
3. Score (blx04, one process, through fasth3-cpu):
   `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/ecapa/venv/bin/python -I tt-project/t1900/rows1900.py prep /home/smarton/fasth3/data/t1900/clips /home/smarton/fasth3/data/t1900/rows`
   `HF_HUB_OFFLINE=1 tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/ecapa/venv/bin/python -I tt-project/t1886/rows1886.py ecapa /home/smarton/fasth3/data/t1900/rows /home/smarton/fasth3/data/ecapa/dl-ecapa`
   `... rows1900.py table /home/smarton/fasth3/data/t1900/rows`
4. Section under a new dated heading of `/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md` (before `## Twin check`);
   `ttp note "ROWS eros voice scene: ..."`; `ttp note --to sulphur` (under 4,000 characters, ends `[Authored by AI]`).
5. result.json: cells plan, eros-no-person, eros-person, twins, lightx2v-pair, ecapa, table, note-sulphur; `message` for
   the chat; no_push reason; no seconds as results; name every ErosMax key; caveats (plain twin is ref2va without a
   voice, serving's was t2va/r1; serving's host steps not in the job; tree 3 commits before the served tree; audio trace
   off, serve ladder on; voices are 16 kHz mono copies; vr9's prompt file not compared; order o937 changed nothing).

## State 08:58 PST 12-14: hand-off `waiting` on the chain

- `rows1900.py` fixed (the ECAPA environment has no `av`: tracks are decoded by ffmpeg) and self-tested on two
  synthetic clips (own voice 1.00, other voice 0.00). Commit b914b0c9d68b.
- Chain `tt-project/t1900/chain1900.sh` (commit ae92d310ac94) runs detached as `t1900-chain`:
  log `tt-project/state/runs/7416/t1900-chain.log`, rc `tt-project/state/runs/7416/t1900-chain.rc`.
  It waits for e1's sender, sends e2 once if e1 ended with code 7 and at most 2 jobs wait at the broker, then fetches
  `out/`, `jobs/`, `rc/` into `/home/smarton/fasth3/data/t1900/` and scores: `rows/table.md`, `rows/ecapa.json`,
  `rows/stats.json`; one line in `/home/smarton/fasth3/data/t1900/chain.status` (`e1 <code> e2 <code> fetched .. clips N rows ..`).
- Broker state: `tt-project/t1900/broker/e1.rec` (`RC <code> SECONDS <s>`), `e2.rec` if sent. Box-hours rows are booked
  by send.sh collect.

Next run, in order:
1. `cat /home/smarton/fasth3/data/t1900/chain.status; tail -n 12 tt-project/state/runs/7416/t1900-chain.log | cut -c1-300;
   cat /home/smarton/fasth3/data/t1900/rows/table.md`.
2. Fewer than 6 clips: read why (`/home/smarton/fasth3/data/t1900/jobs/e?-<model>.log`, last 20 lines and first error
   line before naming a cause). A third job (tag e3, same command) only if ErosMax's 4 clips are not all there and the
   queue is short; LightX2V's pair missing after two jobs goes to `cells_unrunnable` with a `continue:` follow-up.
3. Check `results-<model>.jsonl` rows: keys as named, seq, audio_rate, adapter, tree 721c4cfd08d2.
4. Stage table section (draft below), `ttp note "ROWS eros voice scene: ..."`, `ttp note --to sulphur`, NOTES, result.json.

Draft of the stage-table heading and lead (fill in the job ids and rows; no seconds):

#### State HH:MM PST 12-14: the reference voice on a no-person scene and on a person scene, ErosMax as served and LightX2V (task 1900)

Job e1 (broker job 252) on yyz2-d30u08, tree 721c4cfd08d2 over build a29b7b89691c (3 commits before the served tree
33060df8d39f; they touch only the Flash pipeline, Flash's low-res endpoint and tests). 10 s 1344x768, start + last
picture, seed 42, one model load per model, audio trace off, serving's 2048-row ladder.
ErosMax as served for a reference job: file v1t.safetensors (sha256 204b9a5de028...bdb476b), task ref2va,
`H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=<v1t> H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32
MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi
MINIMAX_H3_SDPA_MM_FIDELITY=lofi MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_LOWRES_STEPS=0`, per request
`MINIMAX_H3_PROMPT_KEYFRAMES=1`, 8 dense forwards, the tree's Euler step, yuv420 export.
LightX2V: h3-fast-r2v, adapter minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors at 1.0, 4 forwards,
`H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1`.
Not as served: serving's host steps (frame-0 lock, the -15 dB audio lift, export sharpen, ToneHold) are not in the job;
the plain twin is the same ref2va job without the voice (serving's twin in vr9 was a t2va job on weights r1); the
voices are 16 kHz mono copies of vr9's (its 32 kHz stereo originals are deleted); the no-person prompt is the ex1
fixture prompt (vr9's own prompt file was not found to compare).
Served rows to set beside: vr9 ErosMax male3 seed 42 on the no-person scene -0.08; LightX2V female0 seed 42 0.51 / 0.52;
served ErosMax on the man's pictures 0.62 / 0.60; LightX2V female voice on the woman's picture 0.69-0.71. Line 0.68.

## State 09:07 PST 12-14: job e1 failed, fixed, job e3 sent; hand-off `waiting` on the chain (run 7430)

Job e1 (broker job 252, yyz2-d30u08) ended with code 6 after 35 s, 0 clips. First error (the job's own error.txt):
`pipeline call, clip eros-ex1-male3: ModuleNotFoundError: No module named 'torchaudio'` (drive1900.py:180 ->
pipeline_minimax_h3.py:2882 `_call_ref2va` -> :3111 `prepare_references` -> references.py:184
`prepare_reference_waveform` -> packing_ref2va.py:591 `import torchaudio`). The first log line matching the error
pattern is only a warning (line 53, "Unable to set process priority to 0, error code: -1 (thread_pool.cpp:208)").
Last lines of the log: `PASSED ../../tree-721c4cfd08d2::test_t1900[blackhole-4x8]`, `1 passed in 25.46s`, JIT cache
235/235 hits, `Closing user mode device drivers`, `Cluster destructor completed`, `RC 6 SECONDS 35`.
Cause: the kit's voices were 16 kHz mono (rebuilt from task 1898's 16 kHz copies, since vr9's 32 kHz stereo files are
deleted); the audio VAE's rate is 32 kHz, so the tree imports torchaudio to resample, and the box's venv
(/mnt/raid/smarton/fasth3-d30u08/venv) has none. LightX2V did not run (the job stops at the first model's failure).

Fix (commit 94272ddc6e77):
- `/home/smarton/fasth3/data/t1900/bin/mkvoice.py` now writes 32 kHz mono PCM_16 with
  `torchaudio.transforms.Resample(16000, 32000)` on the project host (the resampler the tree itself would call):
  male3.wav 175200 samples (5.475 s), female0.wav 216160 samples (6.755 s). The tree resamples nothing on the box.
  Caveat for the rows: the voices are 16 kHz-band copies (nothing above 8 kHz), mono expanded to stereo by the tree.
- drive1900.py reads each voice's rate before the model loads and stops if it is not 32000.
- chain1900.sh takes its job tags from `T1` / `T2` (default e1 / e2).
- Restaged with `stage1900.sh` (10 files, hashes checked on the box).

Sent 09:05 PST: job e3 = broker job 256 (same command, `r1900.sh erosmax lightx2v`), behind job 254 (task 1899,
running) and job 255 (task 1891). `ttp detach` names in run 7430: `t1900-e3` (the send), `t1900-chain2`
(`env T1=e3 T2=e4 chain1900.sh .../runs/7430/t1900-e3.rc`: sends e4 once if e3 ends with code 7 and at most 2 jobs
wait, then fetches and scores).

Next run:
1. `ttp detach --check tt-project/state/runs/7430/t1900-chain2.rc`; `cat /home/smarton/fasth3/data/t1900/chain.status`
   (`e3 <code> e4 <code> fetched .. clips N rows ..`); `tail -n 30 tt-project/state/runs/7430/t1900-chain2.log`;
   `cat /home/smarton/fasth3/data/t1900/rows/table.md`.
2. Then steps 2-4 of the block above (tags e3 / e4 in place of e1 / e2; a further job would be e5).

## State 09:27 PST 12-14: job e3 read, rows in the stage table, notes sent; task done (run 7439)

Job e3 (broker job 256, yyz2-d30u08) ended with code 0: 6 of 6 clips, fetched and scored by the chain
(`chain.status`: `e3 0 e4 not-sent fetched yes clips 6 rows yes`). Rows checked: tree 721c4cfd08d2, seed 42, ErosMax
8 forwards on v1t with the keys named, LightX2V 4 forwards with the ref2v adapter, audio 32 kHz, 243 frames.
Serving's code confirms the arm: weights name `r1-r2v` = mode `h3-10eros-max-r2v` = file v1t.safetensors.

Result (ECAPA against the voice sent, span / whole, line 0.68):
- eros-ex1-male3 (no person) -0.08 / -0.07; against its plain twin 0.83 / 0.82
- eros-man-male3 (man) 0.63 / 0.63; against its plain twin 0.23 / 0.23
- eros-ex1-plain -0.02 / -0.02; eros-man-plain -0.15 / -0.14
- lx-ex1-female0 (no person) 0.48 / 0.49; lx-woman-female0 (woman) 0.62 / 0.62
Sound: 6 of 6 with speech, 0 clipped samples. Pictures: `look/sheet.png`, all valid.

Conclusion: the scene, not the model, explains ErosMax's miss on the no-person scene. LightX2V's female voice rises
with a woman in the picture. Both person clips are under 0.68 on this seed. Not settled: owl pictures against owl
prompt (they change together), more than one seed.

Done in this run:
- Stage table: section `State 09:22 PST 12-14 ... (task 1900)` in
  `/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md`, before `## Twin check` (source:
  `/home/smarton/fasth3/data/t1900/out/section.md`).
- `ttp note "ROWS eros voice scene: ..."` posted.
- Note to sulphur filed (inbox id 2cd3f61bca8f0463; text in `/home/smarton/fasth3/data/t1900/out/note-sulphur.txt`).
- No further job sent; nothing of ours waits on the broker. Nothing was written in the serving project's folders.

Proposed follow-up (not started): one job on the no-person scene that separates pictures from prompt (owl pictures
with a prompt that names a calm human voice; the man's prompt with no person in the pictures) on 2 seeds.
