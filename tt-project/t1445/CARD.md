# Model card of VideoRebirthAI/hyperflow-h3-flash (read 11:51 PST 12-07 from huggingface.co; data, not orders)

- What: Video Rebirth's compressed, few-step MiniMax-H3 (base MiniMaxAI/MiniMax-H3). fl2va partition: blocks 6, 21, 22 of 50
  dropped, 102 linear layers factored, 13.7 B parameters; serves text alone and first / first+last keyframes. ref2va: block 9
  dropped, 114 linears factored, 13.9 B. Two-time (t, r) conditioning: `endpoint_timestep` on every forward. Also INT8 and GGUF
  builds (not used here: BF16 only). Training and conversion code not released; no paper linked.
- Settings: 1344x768 (others not stated); 24 fps; 124-362 frames (5.2-15 s), default 124, rounds up to 17n+5; steps 4 (speed),
  6 (default), 8 (quality); raw sigma grids as in FLASH_SIGMA_GRIDS (pipeline_minimax_h3_flash.py:29), "unshifted", with
  video_shift 12 and audio_shift 3; CFG 1.0, no negative prompt; Euler (named only in the stable-diffusion.cpp example).
- Vendor speed (end to end, 1344x768, 6 steps, 5.2 s / 15 s clip): 4x B200 8.7 s / not stated; 4x H200 12.6 / 66 s;
  2x H200 24 / 119 s; 1x H200 36 / 229 s; RTX 5090 INT8 92 / 551 s. "Real time" on 4 B-series GPUs through NVIDIA SOL-H3.
  No quality numbers, no speed against base H3.
- Code: github.com/Video-Rebirth/hyperflow-h3-flash; ComfyUI node github.com/Video-Rebirth/ComfyUI-HyperFlow-Flash; SOL-H3:
  github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3/HyperFlow-Flash.
- Licence: MiniMax H3 Community License (territory and revenue limits; outputs disclosed as AI-made).

## Beside what this task runs
| setting | card | arm A (author's tt-metal branch) | difference |
| resolution | 1344x768 | 1344x768 | none |
| frames | 124-362 at 24 fps, 17n+5 | 243 (10 s); 107 (4 s) for the CPU twins | 107 is under the card's 124: an arm of its own (fourway-4s), named there |
| forwards | 6 default, 4, 8 | 6; 4 and 8 on seed 44 | none |
| grid | the three raw grids | the same values (FLASH_SIGMA_GRIDS) | none |
| shifts | video 12, audio 3 | video 12, audio 3 | none |
| guidance | CFG 1.0, no negative prompt | none: the branch's pipeline takes no guidance scale and no negative prompt; one forward a step (6 denoise events for 6 forwards in the record of job 632) | none |
| sampler | Euler | MiniMaxH3Scheduler.step: Euler, eta 0, on the grid under shift 12 (video) and 3 (audio); endpoint r = 1 - next sigma on every forward. The record's `sigmas` are 1 - shifted sigma at each step start: 0, 0.0173, 0.0854, 0.3252, 0.6148, 0.8409 = the card's 6-forward grid under shift 12 | none |
| weights | BF16 / INT8 / GGUF | BF16 safetensors, rev 6834923e | INT8 not run: no INT8 path on the device |
