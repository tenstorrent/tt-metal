Sulphur 3 on H3: the full result (task #1140). Nobody watched motion: every reading below is from strips, crops, difference frames and contact sheets.

1. The file and the loader
- SulphurAI/Sulphur-3 `s3.safetensors` (40.2 GB) is at /home/smarton/models/sulphur-3/s3.safetensors; its sha256 (410bfffc7dd9...0a64) equals Hugging Face's.
- It is one transformer file in ComfyUI's pruned layout (532 tensors). VAE, text encoder and audio parts are base H3's.
- Our tree (tt-metal branch ltx-rt) loads it unchanged: H3_TRANSFORMER_FILE=<the file> and H3_TRANSFORMER_LAYOUT=comfy_pruned. A folder copy for tt-metal main and for the authors' pipeline is at /home/smarton/models/sulphur-3/h3-layout.

2. Low-step versions
- The repo has none. Its other files are quantized copies, LoRAs, a corrector, a ref2va build and experimental builds (details sent 02:45 PST).
- The two step adapters apply to it: LightX2V (4 forwards) merges 312 of 312 targets, HyperFlow (8 forwards) 316 of 316.

3. Clips (1344x768, 10 s; /home/smarton/fasth3/private/sulphur3/clips/, blx04 job in brackets)
- Full steps (49 forwards), street scene, seed 6: s3-alley-10-f49-d-s6 (140, the four speed defaults off), s3-alley-10-f49-a-s6 (154, tree defaults), s3h-alley-10-f49-e-s6 (163, tt-metal main).
- Full steps, hedgehog start frame, seed 44: s3-ex4s-10-f49-d-s44 (142), s3-ex4s-10-f49-a-s44 (156), s3h-ex4s-10-f49-e-s44 (163, main).
- Cut check: s3-ex4s-10-f49-d-s42 (175), s3-ex4s-10-f49-d-s43 (176), s3-ex4so-10-f49-d-s44 (176, prompt in base H3's official format).
- LightX2V, 4 forwards: s3lx-ex4s-10-f4-d-s44 (193), s3lx-ex4s-10-f4-a-s44 (192), s3lx-c4-10-f4-d-s42 (193, text only).
- HyperFlow, 8 forwards: s3hf-ex4s-10-f8-d-s44 (226), s3hf-c4-10-f8-d-s42 (226, text only).
- Page: /home/smarton/fasth3/private/sulphur3/pages/index.html. Table: /home/smarton/fasth3/private/sulphur3/TABLE.txt. Reference files: /home/smarton/fasth3/private/sulphur3/ref/.

4. What the method shows
- Full steps: clean and sharp from the first frame on both scenes; our tree and tt-metal main agree. On the hedgehog start frame it follows the picture (still windows 0.13 and 0.12 grey levels a frame; base H3 0.11 and 0.08; ErosMax 0.19 and 0.18) and keeps sharpness at 0.89 of the start picture or better (ErosMax 0.61, ErosMax + Mystic 0.56).
- One fault at full steps: with the free-prose prompt it cuts to another shot (frame 114 on seed 44, on main too; frame 131 on seed 43; no cut on seed 42). With the prompt in base H3's official one-shot format it holds the shot. So the cut is Sulphur 3's reading of the prompt, not our tree's.
- LightX2V 4: holds the scene, then dissolves into a closer shot at about frames 108-116, and brightens by 9 to 11 grey levels over the first 8 frames. The still windows read over 1.0 because of a slow push-in.
- HyperFlow 8: the best low-step result. No cut, the scene holds 10 s, still windows 0.18 and 0.18, luma +0.5 by frame 8. One thing changes: the green banner behind the animals cross-fades into a flower photo between frames 60 and 121.

5. Check against the authors' code (448x256, 124 frames, hedgehog start frame, the same start noise by sha256, every speed default off)
- Sulphur 3 + LightX2V by the authors' pipeline on CPU holds the scene for all 124 frames and does not brighten (+1.2 by frame 8).
- Our device, landed single-file path (blx04 job 238): the same clip, pose for pose. PSNR mean 29.0 dB (frames 0-8 33.6 dB); state PCC after forwards 1/2/3 0.99999 / 0.99996 / 0.99969; luma +1.0 by frame 8. That is closer than base H3's own twin (21.07 dB mean).
- {{TWIN2}}
- So at this size our pipeline reproduces the authors' code.

6. Landed
- ltx-rt commit 2e90730cfb744e99b283617919106848532a7542: LightX2V merges onto a single transformer file. Task #1155's e50d1a29a6a1 on top makes it one merge hook. sulphur is told.

7. Not checked
- The brightening of the 1344x768 LightX2V clips: there is no authors' reference at that size, so it is not shown to be a pipeline fault and not cleared.
- HyperFlow on a single transformer file: the tree refuses it; the HyperFlow clips ran on the folder copy.
- Nobody watched motion.
