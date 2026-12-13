# Task 1760: the card's ErosMax reference file after the hand-over (continues task 1756)

Run 6962, started 06:17 PST 2026-12-13. Folder on the box: task 1756's own, /mnt/raid/smarton/fasth3-d30u08/t1756
(ledger entry 9915), with new inputs `in-pier`, the process lists `procs/` and new labels under `out/`.

## Rule lines (written 06:25 PST 2026-12-13, before any clip of this task)

Task 1756's lines V, W, P-A, P-B1, P-B2, P-B3, P-C, P-D, P-E, S and Q hold unchanged (tt-project/t1756/NOTES.md).
Added for part A, dated 06:25 PST 2026-12-13:

- (P-B1m) beside the luma offset at frame 120: the mean over frames 100-140 of the luma offset from the start
  picture on the still pixels (the same mask and trim as `picture_offsets`), the card's file against v1t of the same
  seed and arm. The darkening "repeats" on a seed when the card's frame-120 offset is more than 2.0 grey levels under
  v1t's (line P-B1 as written) on at least one of that seed's clips; it is "a band, not one frame" when the 100-140
  mean is also more than 2.0 under. The whole-frame mean luma (no mask) at 120 and over 100-140 is given beside it.
- Part A's verdict word: "repeats" = 2 of 3 seeds or more with a frame-120 miss on the second picture.
- Windows of line P-A on the second picture (fixed before the clips, the man's picture's own): wl = 16,40,192,192
  (sky, upper left) and wr = 1120,470,192,192 (sea, right).

## Second picture (part A): the fisherman on the pier

- Source: the project's own generated clip tt-project/baselines/t19/conv_gen2.mp4 (sha256 b2db587eb3ee, 1920x1088,
  24 fps, 145 frames), the sibling of the man's source clip conv_gen0.mp4. No real person, no user data.
- first.jpg = frame 24 (1.0 s), last.jpg = frame 132 (5.5 s), the same times as the man's set, scaled to 768 high
  and centre-cropped to 1344x768 with ffmpeg lanczos. Set: /home/smarton/fasth3/private/voice-ref/set-pier.
- Why: of the pictures the project holds it is the one other clip with a person and clear camera motion (a push-in
  toward the man with the horizon and the pier moving through the frame), and the person is a man, so voice A (male,
  LibriSpeech speaker 61) fits. Weak points, said up front: the man is small and back-lit at the start and his mouth
  is hard to see, so the model may speak less clearly; the words line W tells.
- Prompt: the set's form with the same spoken line (prompt.txt there).
- Plan a file: wanc-s42, anc-s42/43/44 (no sound reference), va-s42/43/44 (voice A). 12 timed clips in all.

## Jobs
(see the log below)

## Update of 06:27 PST 12-13 (coordinator, message 5280) and what is done

- Step 1 done 06:31 PST: two replies on the serving project's note d50da307ffd32fd2: dfe78e5381040035 (where the
  file is, what comes when) and e3fca07b869b69ee (the owner's agent's three conditions, verbatim). Texts: tmp/reply-a.txt, tmp/reply-b.txt.
- Step 2 (added read): luma fit against the start picture on still pixels at frames 0, 8, 24, 120 by the method of
  /home/smarton/chat-run/dark.py (read only), copied into read1760.py mode `luma` with PyAV (no ffmpeg on the box):
  5x5 means, still = |f24 - f8| < 3 and |f120 - f24| < 6, x = the picture's luma in the clip's range
  (TV: 16 + 0.859 x picture, BT.601, cover-cropped), fit Y[frame] = gain * x + offset; the mean offset on the still
  pixels; the line's value at 30 (shadows) and 220 (highlights); whole-frame mean luma against the picture; the
  rule's two windows. First on task 1756's clips (woman, man), then pier. Note `ROWS card luma:` + the same to sulphur.
- Step 3: swap seconds beside the owner's agent's line of about 2 s.
- Taking the file is the serving project's decision; this task withdraws nothing.

## State (06:35 PST)

- Written: read1760.py. To write: job1760.sh (procs list), send1760.sh, stage1760.sh. Nothing staged, no job sent yet.
- Next: stage in-pier + scripts on the box, run `luma` on task 1756's clips under `ttp lock --cpu yyz2-d30u08`,
  queue part A's job under `ttp lock yyz2-d30u08` detached.

## State at 06:41 PST
- Part A's device job runs detached since 06:36 PST: `t1760a` (send1760.sh a 570 a.txt), rc file tt-project/state/runs/6962/t1760a.rc, log .../t1760a.log; rows come to /home/smarton/fasth3/data/voice-cardfile/out/pier-{v1t,card}/.
- Step 2's luma read on task 1756's clips waits behind it: `t1760luma1` (boxluma1760.sh woman-v1t woman-card man-v1t man-card), rows to /home/smarton/fasth3/data/voice-cardfile/read/luma-<label>.jsonl. read1760.py's `H.window` / `H.still_mask` calls are untested: check the log first.
- Update of 06:39 PST: the three ROWS notes go to the serving project as replies on its note 353ba845240ffd5c (`ttp note --reply`).
- Part B, what the serving switch does (hotswap.py h3_dit_swap, read only): sets H3_TRANSFORMER_FILE / H3_TRANSFORMER_LAYOUT / TT_DIT_CACHE_DIR in the env; p.transformer_file, p.transformer_layout = base._transformer_file_from_env(); p._adaln_t_table from the file's curve table (comfy_pruned); p._pdd = p._read_pdd_heads(); tr = p._build_transformer(); reads the cache leaf's tensorbins (ttnn.load_tensor(path, device=None)); p.release_traces(); old_tr.deallocate_weights() and its AdaLN/state tensors freed; ttnn.to_device per parameter into the new module; tr._mark_loaded(); p._transformer = tr; p._adaln_plan = None. No re-warm: the next clip of each length runs eagerly, the one after captures a trace. With build=True and no leaf: p._prepare_transformer().
- Part C, the served two-pass recipe (h3.py TWO_PASS_ENV, read only): MINIMAX_H3_SAMPLER=lcm, MINIMAX_H3_LOWRES_SCALE=2/3, MINIMAX_H3_LOWRES_UPSCALE=learned, MINIMAX_H3_REFINE_STEPS=3, MINIMAX_H3_LOWRES_STEPS=8, num_inference_steps=9, MINIMAX_H3_LOWRES_UPSCALER=<upscaler.safetensors>. Serving runs reference jobs one pass at 6 forwards (two_pass_job needs kind != ref2v); the tree at 3dba04a274bc ignores the default low-res table for ref2va (to check: whether an explicit MINIMAX_H3_LOWRES_STEPS=8 is taken in ref2va).
- Card read 06:39 PST (https://huggingface.co/TenStrip/10Eros-Max): "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2."; "Using an upscale pass like in the workflows is still optimal but single pass is better than the beta7 version."; "First pass MP resolution around 0.4-0.6 will produce better quality."; "The 8 step turbo covers 6-12 steps"; "No cache or spectrum if doing reference, they cause accuracy loss."; "with an option to reference audio for vocal timbres"; "Non-turbo full step audio will always be better than audio on turbo versions."; "12/3 shift, 8 step Euler/Simple or Er/SGM to start with on "8stepTurbo" versions". The card does not name the ref2va orthfix file, an upscaler, second-pass steps, a CFG value or a voice limit (gender, length).

## State at 06:48 PST
- Part A's device job `a`: rc 0, 320 s on the box (343 s with the send), ended about 06:42 PST. Clips in `$Q/out/pier-{v1t,card}`.
- Step 2's luma read on task 1756's clips (boxluma1760.sh): rc 0; rows in /home/smarton/fasth3/data/voice-cardfile/read/luma-{woman,man}-{v1t,card}.jsonl.
- New: post1760.sh / boxread1760.sh / spk1760.sh (task 1756's post chain with labels as arguments and read1760.py).
  Running detached since 06:47 PST: `t1760post-pier` (rc file in run 6962's folder): pier picture rows, sheets, bg, sound arrays, speaker measure.
- Next: luma table and `ROWS card luma:` (own note + reply on 353ba845240ffd5c); part B's driver drive1760b.py + procs/b.txt, one device job; `ROWS card moving:` when the pier read is back; part C.

## State at 06:55 PST

- `ROWS card luma:` sent 06:54 PST (own note; reply to the serving project filed as 149f4e5aac135b95). Table:
  /home/smarton/fasth3/data/voice-cardfile/table-luma.md (lumatable1760.py; rerun with `woman man pier`).
  Woman (still camera, 79-85% still): no darkening after frame 0 with either file; card 0.9-1.1 grey levels closer
  to the picture at frame 120 on all 9 clips. Man (moving camera): 6-10% still pixels, no valid fit; whole-frame
  card minus v1t at frame 120: anc -0.45/-2.05/-3.88, va +0.13/-0.50/-1.43, vb -0.13/-0.16/-2.06.
- t1760post-pier done rc 0 at 06:52 PST: pic-pier-*.jsonl, bg-pier.jsonl, measures.jsonl of both pier labels are
  under /home/smarton/fasth3/data/voice-cardfile/{read,out}.
- Update of 06:50 PST (order o729, message 5250) is task 1755's; only the box lock's order touches this task.
- Next: part A's rows (`ROWS card moving:` + reply on 353ba845240ffd5c), clips fetch and pairs for pier, then
  part B's driver drive1760b.py + procs/b.txt, one device job; then part C.
