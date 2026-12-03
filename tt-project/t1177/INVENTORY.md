# Task 1177 inventory (written 15:58 PST 2026-12-02, before any device job)

Sources: `/home/smarton/fasth3/private/sulphur3/clips/index.jsonl`, `SWITCHES.txt` and `TABLE.txt` there,
the blx04 broker logs `/var/log/tt-device-broker/2026-12-02_*_<job>.log` (names in UTC), task 1140's
hand-off `tt-project/state/runs/4284/result.json`.

All clips: 1344x768, 243 frames at 24 fps (10 s), exported x264 veryfast crf 17, no sharpen.
Clip folder: `/home/smarton/fasth3/private/sulphur3/clips/`.

Start noise (sha256, first 16 hex): hedgehog ex4 seed 44: video 3cf73970d8b8d41b, audio 2661cf4b2d127018.
Alley seed 6: video 4e80fa05c9671667, audio fa2e445e20600562.

| cell | state | clip | blx04 job | tree commit | model | `load_switches=` | seed | still needs |
|---|---|---|---|---|---|---|---|---|
| s3-full-ex4-main | valid clip | s3h-ex4s-10-f49-e-s44.mp4 | 163 | tt-metal main ef845e9eb28a | folder copy h3-layout | none set (main has no such line; nothing set in the job) | 44 | forms |
| s3-full-ex4-disabled | valid clip | s3-ex4s-10-f49-d-s44.mp4 | 142 | ltx-rt b6a097564b9a | s3.safetensors (comfy_pruned) | H3_VAE_DECODER_MM_FIDELITY=HiFi4 MINIMAX_H3_ADALN_PRECOMPUTE=0 MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0; request H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 | 44 | forms |
| s3-full-ex4-defaults | valid clip | s3-ex4s-10-f49-a-s44.mp4 | 156 | ltx-rt b6a097564b9a | s3.safetensors (comfy_pruned) | empty (nothing set) | 44 | forms |
| s3-full-alley-main | valid clip | s3h-alley-10-f49-e-s6.mp4 | 163 | tt-metal main ef845e9eb28a | folder copy h3-layout | none set | 6 | forms |
| s3-full-alley-disabled | valid clip | s3-alley-10-f49-d-s6.mp4 | 140 | ltx-rt b6a097564b9a | s3.safetensors (comfy_pruned) | the same seven as the hedgehog disabled row; request Sol 0, low-res steps 0 | 6 | forms |
| s3-full-alley-defaults | valid clip | s3-alley-10-f49-a-s6.mp4 | 154 | ltx-rt b6a097564b9a | s3.safetensors (comfy_pruned) | empty (nothing set) | 6 | forms |
| s3-hf8 | valid clip | s3hf-ex4s-10-f8-d-s44.mp4 | 226 | ltx-rt b6a097564b9a | folder copy h3-layout + HyperFlow adapter (9 steps, 8 forwards, shifts 12/3) | the same seven off as the disabled rows; request Sol 0, low-res steps 0 | 44 (the hedgehog start noise above) | forms beside base H3 + HyperFlow 8 (clips/beside/hf-ex4-i2v-10s-s44.mp4) |
| s3-lx-1344-main | not rendered | - | - | - | - | - | - | one job: folder copy + LightX2V on tt-metal main, seed 44, the noise of jobs 192 and 193 |
| cpu-reference-sizing | not done | - | - | - | - | - | - | paper only |

Within each scene the three full-steps arms share seed and start noise (index.jsonl `noise` field of each
clip, and the `kept` line of each job log). The disabled arm also ran attention fidelity HiFi4; the defaults
arm ran LoFi with Sol None and low-res steps 0 (its job log).

The existing 1344x768 LightX2V clips step 3 compares with (both folder copy + LightX2V, seed 44, the
hedgehog start noise above, 5 steps, 4 forwards, shifts 6.0/3.0):
- s3lx-ex4s-10-f4-a-s44.mp4: job 192, tree e73131f2687c, `load_switches=` empty.
- s3lx-ex4s-10-f4-d-s44.mp4: job 193, tree b6a097564b9a, the seven off.

Task 1140's branch head 78013483584f against origin/ltx-rt (9f36011a7d29): 16 commits ltx-rt lacks, 15 of
them notes (NOTES.md, FINAL-DRAFT.md) and one code commit e73131f2687c (the Turbo pipeline merges its
adapter onto a single transformer file), which is on ltx-rt already as 2e90730cfb74 (the same patch). So:
notes only, no unlanded code.

Why the daemon counted these cells as missing: task 1140's hand-off named its cells differently (s3-full-ex4,
s3-hf8-ex4 and so on), not that the clips failed.

## Update 18:02 PST 2026-12-02 (after this task's two device jobs)

| cell | state | clip | blx04 job | tree commit | model | `load_switches=` | seed |
|---|---|---|---|---|---|---|---|
| s3-lx-1344-main | valid clip | s3lx-ex4s-10-f4-e-s44.mp4 | 305 (weight leaf written by job 295) | tt-metal main ef845e9eb28a | folder copy h3-layout + LightX2V adapter (5 steps, 4 forwards, shifts 6.0/3.0) | no model switch set (main has no such line; the job set only MINIMAX_H3_MODEL_PATH and TT_DIT_CACHE_DIR) | 44 (the hedgehog start noise above, checked by sha256 in the job) |
| cpu-reference-sizing | done on paper | SIZING.md | - | - | - | - | - |
