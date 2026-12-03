# Task #1216: HyperFlow 8 on base H3 in an 8-clip start-frame chain on blx04

Question: chained the way a live stream chains clips, does HyperFlow's detail run away clip over clip as LightX2V's
does (the chat agent's LightX2V row on the same chain: 1.40 2.02 2.61 3.31 3.84 4.52 4.67 5.24)?
No code lands from this task (renders, measures, notes only).

## Where things are
- Result folder: /home/smarton/fasth3/private/hyperflow-chain8/ (RULE.txt written 02:28 PST 12-03 before any clip,
  sha256 3cdc22c3e0a1...; STATE.txt rewritten after each job by state1216.sh; d-rows.txt/json; clips/).
- Data folder: /home/smarton/fasth3/data/t1216 (machine change 7147, undo `rm -rf` of it): tree copy of ltx-rt
  51a4e808fa4c, link folders to the converted weights, kernel cache copied from task #1203's, out/hfhc/ the clips.
- Chain: `ttp detach hfchain2` in run 4451 -> chain1216.sh hfc hfhc <plan k1..k8> - 6 (at most 6 jobs, cap 6; the
  first launch was `hfchain` in run 4447, ended with job 396's failure). State hfc.state, results hfc.results, job
  ids hfc.ran, log hfc.log; the detached log is state/runs/4451/hfchain2.log, its end marker hfchain2.rc.
- Jobs (box-minutes = runtime on the device):
  - 396: submitted 02:34 PST 12-03 (first submit try was refused: the copied submit script had lost its executable
    bit; fixed, the chain's own retry submitted it). Waited 1227 s in line, ran 20.8 s, failed (exit 6) before the
    model load. First error line of /var/log/tt-device-broker/2026-12-03_103419_396.log:
    `ValueError: bucket_ladder rungs (121620,) are not multiples of sp_factor * TILE = 256` (pipeline_minimax_h3.py:437,
    from create_pipeline). Cause: this task's own typo in drive_t1216.py's bucket list (121620 for task #1203's
    120320). Fixed 02:57 PST (commit 3b8ee6c52c2a); the 45 sizes checked: all multiples of 256, ascending. No clip.
    0.3 box-minutes.
  - 403: submitted 02:59 PST 12-03 as hfc.2. Waited 1899 s in line (behind task #1205's job 397 and another
    project's job 401), ran 331.9 s, completed (exit 0): `1 passed in 321.35s`, all 8 clips kept, post-job health
    gate healthy. Log /var/log/tt-device-broker/2026-12-03_105902_403.log; it shows `packed sequence 75666 -> bucket
    76800` and `hyperflow: 8 forwards, gate 0.25, both time embedders fused in float32`. 5.5 box-minutes.
- Final count: 2 of 6 jobs, 5.9 of 45 box-minutes. The chain ended 03:37 PST 12-03 (hfc.results). Nothing is queued.

## Settings (W)
- Leaf: the merged HyperFlow v1.0 leaf `transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0`
  (TP4_0_SP8_1_mesh4x8_bf16), task #1136's converted leaf, the file serving's cache holds for h3-hyperflow; reached
  through our own link folder. Adapter file /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors.
  Nothing was built.
- Tree: ltx-rt 51a4e808fa4c (the head task #1203 ran), build of worktrees/t1140-land.
- Request: start frame only (ex4 first.jpg, cover-cropped as serving does), 10 s (243 frames), 1344x768, 8 forwards
  (asked steps 9), seeds 44..51, ex4's prompt.
- Speed defaults, each named:
  - Sol-Attn: OFF (H3_SOL_ATTN=0, as serving's OFF_ENV sets for adapter modes; the card has it off by default).
  - LoFi ring matmuls: OFF with it (they run only under a Sol schedule).
  - Low-res first steps: OFF (MINIMAX_H3_LOWRES_STEPS=0, as serving sets).
  - Step cache: OFF (the tree's default: no table entry for this file; serving sets no switch for adapter modes).
  - Matmul fidelity switches (QKV, AGMM, FF-up, SDPA): unset, the tree's defaults (serving sets them only for
    10Eros-Max V1 modes).
  - Dynamic length: 0 (fixed 10 s shape); traced forward on (LTX_TRACED=1), as serving.
  - VAE encoder float32 (the driver fails at load otherwise); H3_VAE_ENCODER_BF16 unset.
- Card against serving: card 8 steps -> serving 8 forwards (same); card video shift 12, audio shift 3 -> serving
  12 and 3 (same); the gate and the 9-point sigma grid are read from the file's header and applied as written (the
  pipeline refuses another step count or shift; the gate value is in the job log's `hyperflow:` line); card Sol-Attn
  optional and off by default -> serving off (same). No difference found between the card and what serving runs.
- The file's header (read on the CPU 02:51 PST 12-03): hyperflow_gate = 0.25, hyperflow_sigmas = [1.0, 0.931506,
  0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0], video shift 12.0, audio shift 3.0, LoRA rank 256,
  base revision 83db0c0efe6e. The job log's `hyperflow:` line must show the same gate.

## How the chain is made
- Clip k (seed 43 + k) starts, for k > 1, from clip k-1's last frame as a stream client gets it: serving's frame-0
  pin on the lossless frames (h3.py pin_first_frame, 8-frame cosine hand-off), the served encode (x264 veryfast
  crf 17, yuv420p BT.601 limited, 24 fps) kept as <name>.served.mp4, and that file's last frame (242) decoded by
  ffmpeg to <name>.last.png (drive_t1216.py client_last_frame; about 5.5 s of host time per clip).
- Difference from the chat agent's chain (chat-run/chain8.sh): that one took frame 240 of the served file (which had
  245 frames with its stream's extra frames); ours takes the true last frame, 242, as the spec says. D at frame 240
  is in d-rows.txt beside it.
- CPU check of client_last_frame on task #1203's clip lxhc-...-k1: 243 frames in the mp4, the decoded last frame is
  the lossless last frame (luma rms 1.9 against 4.3 for frame 240).

## Measure
- dstat1216.py copies chat-run/chainstat.py's D (variance of the 4-neighbour Laplacian, ffmpeg grey 672x384, share
  of the first picture's). Check: it reads the chat's LightX2V clips 1, 4, 8 as 1.40, 3.31, 5.24 (the chat's figures).
- Flicker windows, stills and the difference-video page: look1216.py (tested on two of #1203's LightX2V clips, 18 s
  for two clips): `tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1216/look1216.py
  /home/smarton/fasth3/data/t1216/out/hfhc /home/smarton/fasth3/private/hyperflow-chain8` writes flicker.txt/.json,
  stills.png, crop-<window>.png, page/c<k>-diff.mp4 and index.html. Run it only while no job of the chain renders.
  measure1216.py (copy of #1203's, 4-clip joins) is not used.
- LightX2V reference look (look1216.py ... ref; the chat's chain clips 1, 4, 8, read only): stills-lightx2v.png and
  crop-<window>-lightx2v.png in the result folder. Read 02:48 PST 12-03: clip 1's sign text is as soft as the start
  picture's; clip 4's letters have hard edges and the scene has moved closer; clip 8's letters carry bright halos and
  the leaves are over-contrasted with crushed shadows. That is the look 'runs away the same way' must match.
- partial1216.sh (detached as hfpartial) rewrites STATE.txt at 02:55:30, 02:57:30 and 02:59:10 PST with the rows of
  the clips kept by then, while the chain's hook has not yet written d-rows.txt.

## Result (run 4462, 03:37-03:55 PST 12-03)
- Answer file: /home/smarton/fasth3/private/hyperflow-chain8/CONCLUSION.txt; page index.html beside it.
- D (served export, last frame, clips 1..8): 1.02 1.12 1.20 1.28 1.37 1.46 1.58 1.74; lossless 1.03 1.13 1.21 1.29
  1.39 1.48 1.59 1.76; LightX2V as served on the same chain 1.40 2.02 2.61 3.31 3.84 4.52 4.67 5.24.
- By RULE.txt over clips 1..4: 'holds level' (D_4/D_1 = 1.25, served and lossless). Slope +0.097 per clip against
  LightX2V's +0.55. Over 1..8 D rises at every step and D_8/D_1 = 1.70, past the rule's 1.5 line, but the look at
  clip 8 shows no halos, so over 1..8 number and look disagree and no verdict is claimed there (the rule's own clause).
- The look (stills.png, crop-sign-text.png, crop-leaves.png; read twice): clip 1 = the start picture; clip 4 text
  about as soft, no halos, a little darker; clip 8 letters slightly crisper with a pink edge, no bright halos, camera
  unmoved, clearly darker and more saturated. LightX2V's clips 4 and 8: hard edges, bright halos, crushed shadows.
- Flicker (flicker.txt, lossless frames 24..242, grey levels per frame): sign text 0.66 -> 0.80, leaves 0.56 -> 0.69.
  The centre window's rise from clip 4 (1.0 -> 3.3) is the rabbit moving through it, not flicker.
- Brightness columns of the 03:08 PST update (luma1216.py -> luma-rows.txt; task #1211's hf_stills.py formulas copied,
  the script itself not run because it writes into task #1211's folder; the copy reproduces task #1211's LightX2V rows
  exactly): mean luma at the clips' ends 121.4 116.5 113.6 110.2 106.8 103.4 100.7 98.0 from 127.0 (task #1215's
  front-door chain: 122 -> 98, the same); spread 51.4 -> 52.1 (LightX2V 53.8 -> 69.1); saturation 98.0 -> 132.4
  (LightX2V 99.3 -> 115.2); under 24: 3.1% -> 11.2% (LightX2V 4.1% -> 10.1%); over 232: 1.1% -> 0.2% (LightX2V
  1.7% -> 8.5%). A plain -29 grey offset on the start picture gives luma 98.3, saturation 120.8, under 24 10.1%
  (offset-sim.json): most of the saturation and near-black rise is the offset itself.
- Where the 29 grey go (hop1216.py -> hop-rows.txt): 16.5 at the start of each render (first rendered frame about
  2 grey under the picture given: gain 1.00, offset -2.3 falling to -1.7; task #1203's LightX2V clip k1: gain 1.015,
  offset -3.3); 10.4 in ffmpeg's default yuv -> RGB conversion of the grabbed last frame (1.3 per hop; 0.0 with
  `-vf scale=flags=accurate_rnd+full_chroma_int`; the x264 encode loses nothing: Y 122.77 lossless, 122.79 served);
  2.1 net inside the clips (clips 1 and 2 lose 2.0 and 1.3, clip 3 gains 0.7 back, clips 4..8 within 0.4). Not split: whether the 2 grey at a render's start is the start-frame encode, the model
  or the decode (needs the device or a CPU VAE round trip).
- The in-hand-0300 milestone of obligation o469 has no receipt from this task: a chat message cannot be checked from
  a worker run.

## Next step
- None for this task. Open questions are in the hand-off's follow-ups (the 2 grey step at a render's start; the
  frame grab's colour conversion in chain scripts).
