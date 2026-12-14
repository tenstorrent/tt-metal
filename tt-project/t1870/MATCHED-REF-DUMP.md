# Task 1870: what job 259 saved of the non-voice state at forward 0, and the one dump job a matched reference needs

Written 10:55 PST 12-14 (run 7462), on the update of 10:27 PST. No device job was sent for this; no CPU reference was
started for it. Job 259 = task 1903's job a1 (arms D, sham, R, Z); job 265 = its job a3 (arms D, R); both on
yyz2-d30u08, tree 0ef5cfaa8ead29bf1e51078c78cf12f53c338ca8, build a29b7b89691c, one forward per arm at forward 0,
halted before any scheduler write.

Files read: `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/job259/a1/` (my copy of
`yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1896/out/a1/dump/`: meta.json, rows.json, voice / target-audio / audio
velocity arrays, index tables), `job259/a3/` (meta.json, h1896.out), and my device dump of the six-forward arm,
`/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/dev-v6/`. Not copied (on yyz2-d30u08 only, 27.9 MB each):
`D-in-v.npy`, `{D,sham,R,Z}-vel-v.npy`.

## 1. Item by item (ltx-rt-mac's sentence in note 842fbd535c14f4ab)

| item | saved bit-exactly? | where, with sha256 |
|---|---|---|
| prompt embeddings as the device consumed them | **no** | `prompt_embeds` ([1, 2293, 5120] bfloat16, encoded on the device) is in job 259's record only as `"<Tensor>"`: no array, no hash. `text_token_tags` not saved either. Job 259 holds only hashes of a device result after the refiner: refined text at source row 0, first device 538eea2a1440273c, last device 72dd57f2dcf19691. |
| first and last picture rows (endpoints) | yes, by a hash-equal copy | Job 259 saved hashes only: request video rows [74592, 96] float32 2a5edcbe2ef10d47; rows [0:2016] after the bfloat16 cast = what 32 of 32 devices consumed, 50c3ddae28dad3c4. `dev-v6/start-video.npy` has sha256 2a5edcbe2ef10d47 (the same bytes), and the cast of its rows [0:2016] hashes to 50c3ddae28dad3c4 (checked in this run). |
| target noise, video | yes | `D-in-v.npy` on yyz2-d30u08 (consumed, cast) eb6f20a7cd4459d8; the cast of `dev-v6/start-video.npy` rows [2016:] gives the same hash (checked). |
| target noise, audio | yes | `{D,sham,R,Z}-in-a.npy` 89be6bc6dea9f029; the cast of `dev-v6/start-audio.npy` rows [510:] gives the same hash; `D-voice-fed.npy` + those rows = request audio rows aab2366d4cab59ad (checked). |
| anchor noise | yes, as consumed | It is inside the endpoint rows above (anchor level 0.999). The draw alone is not a file of job 259; its digest in my six-forward record is d53b5df415da332cd106. |
| layout | yes | Layout record in meta.json (text [0, 2293), voice [2293, 2803), endpoints [2803, 4819), target audio [4819, 5629), target video [5629, 78205), padding to 79872); `idx-assembly_indices.npy` 314863ab, `idx-video_out_indices.npy` 5b9fbedc, `idx-audio_out_indices.npy` 4e04d496, `idx-logical_n.npy` (78205). |
| masks | yes, with one gap | Padding is given by logical_n 78205 of 79872 and the index tables. The position tables rope_cos / rope_sin ([1, 1, 9984, 128] float32) are hash only (8 distinct hashes, 4 devices each); a CPU reference computes its own from the layout. Of the two per-device variants of the AdaLN index tables, the one 28 of 32 devices hold is saved. |
| time levels | yes | t [0.0, 0.0, 0.999, 1.0], r [0.017344, 0.065945, 0.999, 1.0] (target video, target audio, endpoint rows, voice rows; time = 1 - sigma); the device tensor [1, 1, 4, 32] float32 is hash only (d1cb3a9d, one hash on 32 devices). |
| production casts | yes, as recorded flags | Consumed rows equal the bfloat16 cast of the fed rows bit for bit: endpoints, target video, target audio, voice (each arm); dtype of every forward argument. |
| source / model / config / output hashes | yes | Tree, loaded libraries, weight folder sums, model configs, inputs (prompt.txt 98462429, first.png ddf36130, last.png 049fa3e5, voice.wav e5c8efda); velocities: D video 99456fda28a4bca3, D audio 5fc4d189024899b2, R video 504238eaea8e069f, R audio 98b4e9b942c7c07a. |

Voice state (outside the sentence): the fed rows of D (cf84d917), sham, R (ccea2c1e) and Z (d5ebf1b7) are saved as
arrays; R's rows equal the voice rows of my constructed reference.

Jobs 259 and 265 agree on every hash they share (D and R velocities, video and audio; prefix hashes; request
hashes): on that box, tree and build the device forward is bit-reproducible from one job to the next. That is what
lets a later dump job be bound to job 259.

**Result: one item is missing, the prompt embeddings as the device consumed them. So no matched CPU forward-0
reference is built now, and no score of D or R against one is claimed.** The rows I have (video 6.22 %, audio 26.46 %
velocity error at forward 1 of the old constructed reference) stay what ltx-rt-mac calls them: not matched (endpoint
rows differ by 1.32 / 1.27 %, voice rows by 6.91 %, device prompt embeddings not dumped), so they give no score of an
encoder repair.

## 2. The dump job (for the coordinator to queue; I send none)

Update 15:30 PST 12-14: built as ltx-rt-mac's contract (note 9309bb51d2fda920) says, the coordinator's word "build
exactly this": `tt-project/t1870/drive1870p.py` with `arm1870p.sh <tag> D,R`, a ledger of its own
(`t1870/p/forwards-p.log`, cap 2; the old six-forward ledger is kept as it is), the prompt read back from all 32
devices and bound before forward 0, the inputs sealed before each ledger line, no placeholder for a failed read.
Where the points below differ from the contract, the contract and the driver hold. The job is sent by
`tt-project/t1870/send-p1.sh`.

One job through the broker on yyz2-d30u08, preemptable, at most 600 s (job 265 took 60 s; 180 s covers the added
reads). Task 1903's rig unchanged except for the points below: `tt-project/t1896/drive1896.py` with
`arm1896.sh <tag> D,R`, the same tree 0ef5cfaa8ead, build a29b7b89691c, weights, inputs, seed 42, switches and rows
folder as job 265 (`MINIMAX_H3_PROMPT_REUSE` as there). Arms D and R, one forward each at forward 0, no decode, halt
before the scheduler write, no trace.

1. Forward count. The rig's ledger stands at 6 of 6 and refuses another forward (`CAP = 6`, drive1896.py line 34;
   task 1903's frozen rule). The job needs 2 more: a new ledger and cap of its own, under whoever owns that rule.
   ltx-rt-mac's note says it authorizes no new execution.
2. Save in addition to what job 265 saved, in the `_denoise` hook (drive1896.py line 205 on), where
   `a["prompt_embeds"]` is at hand:
   - `prompt-embeds.npy`: `prompt_embeds` as passed to `_denoise`, read back from the device as float32 (every
     bfloat16 value is exact in float32), shape [1, 2293, 5120], about 47 MB; in meta.json its shape, dtype, sha256
     of the float32 bytes, and the sha256 per device for 32 of 32 devices (the pipeline assumes one copy stands for
     all: the dump proves or refutes it; if devices differ, save each distinct copy).
   - `text-token-tags.npy`: the tags `encode_prompt` returned ([2293]), and the text row count.
   - `video-rows.npy` [74592, 96] and `audio-rows.npy` [1320, 32], host float32 as passed to `_denoise`
     (today they are recoverable only through my six-forward dump).
   - `timestep.npy` ([1, 1, 4, 32] float32) and `rope-cos-<k>.npy` / `rope-sin-<k>.npy`, one per distinct hash
     (8 x 2 x 5 MB), so the reference's positions can be checked against the device's.
   - Optional: refined text rows [0:2293] of the prefix, one per distinct device hash (a check of the CPU refiner).
3. Record the link to job 259 in meta.json, each as equal / not equal: request video rows 2a5edcbe2ef10d47 and audio
   rows aab2366d4cab59ad; endpoint rows as consumed 50c3ddae28dad3c4; refined text first device 538eea2a1440273c,
   last 72dd57f2dcf19691; picture projection first c14de0c723850bd6, last 1c01b52b770e69fe; D velocity video
   99456fda28a4bca3 and audio 5fc4d189024899b2; R velocity video 504238eaea8e069f and audio 98b4e9b942c7c07a.
   Correction (ltx-rt-mac's contract, note 9309bb51d2fda920): equal hashes are a regression cross-check only, never
   proof that the saved prompt embeddings are the bytes job 259 consumed (job 259 did not save them). Only the new,
   fully bound pair is scored, whatever the cross-check says; every mismatch with job 259 is listed as it is.
4. Copy to blx04 after the job (`ttp copy -- rsync`, about 200 MB with the four velocity files):
   `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/job-dump/`.

## 3. What follows the dump (CPU only)

One constructed forward at forward 0 with the authors' code in float32, from exactly the dumped state: the device's
prompt embeddings, the endpoint and target rows as consumed (the bfloat16 values), the device's time levels and
layout, and the constructed voice rows (R's, ccea2c1e). Then relative RMS and cos of the saved device D and R
velocities against it, audio and video, with every hash named, as `ROWS voice matched ref:` and by
`ttp note --reply 842fbd535c14f4ab`. Every row is labelled "constructed reference", never "authors' run".

Box: yyz2-d26u08 holds the authors' code, the weights and my reference inputs
(`/mnt/raid/smarton/fasth3-yyz2-d26u08/t1870`); at 10:42 PST its load was 49 on 64 cores with 354 G of memory
available (yyz2-c31u02 42, yyz2-c21u08 37, yyz2-d30u08 35 and no render allowed there). The old reference took 256
to 339 s a block at forward 1 (50 blocks): one matched forward is about 4 to 5.5 hours on a box that loaded, less on
a freer one.

## 4. The old constructed reference

Forward 2 is left to finish (expected about 15:00 PST, conservative 17:00) and is its last forward: no forward 3
starts. It is not ended early, because the matched reference cannot start before the dump job has run; if the dump
arrives while forward 2 still runs, the matched forward goes first and forward 2 is ended (the state after forward 1
is saved).

## 5. The six-forward device arm (v6): how it was run

In ltx-rt-mac's wording (its note f0237005567ad9d4): the saved driver builds the pipeline with warmup=False, the
wrapper sets MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 and LTX_TRACED=1, and the outer driver runs one complete untimed
seed-41 clip before the measured seed 42. So the measured clip is not wholly cold, and it is no controlled early /
lazy pair. The delivered packet is not changed or resent for this.
