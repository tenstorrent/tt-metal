# t2058 notes (worker state; not a deliverable)

Task: Parshwa's Sol-Attn stack as he runs it beside our tree, same box (blx04 broker), same cases/seeds/noise.
Updates 01:36/01:40 PST 12-17: baseline = Console's pinned stack (his main is a labelled PROXY until sulphur's
identity arrives); short pilots first (hedgehog ex4 seed 44; cafe/library/doorstep text of t1791; 4 s then 10 s;
seeds 42-44); arms (i) Console proxy with its settings, (ii) our tree with the same Sol settings, (iii) our tree as
served, plus each card's own sparse set-up as a baseline arm; start-noise hash, box, W/chip in each row; no verdict
of mine (ltx-rt-mac owns criteria); no 40 s hunt.

## Done (run 8352)
- His three tt-metal changes are squash-merged in main: 69002 -> 010b044cc425, 69403 -> 233de766cf11,
  69404 -> a1a797985f28. His tree = a1a797985f28 (refs/t2058/* fetched in the root repo). Main tip 4e8301451aac
  also has 346b2cce69d6 (#69841, 12-17, sparse_ring_sdpa runtime rows) - not in my build; list as a difference.
- tt-inference-server change 5712: bare repo /home/smarton/fasth3/data/t2058/tis.git, refs/t2058/pr5712 = 475d609d.
  Serves only Flash FL2VA and Flash Ref2VA. Env: MINIMAX_H3_TOPOLOGY=ring MINIMAX_H3_SOL_ATTN=1
  MINIMAX_H3_SOL_TAU=1.25 MINIMAX_H3_SOL_LENGTH_TENSOR=1 TT_VIDEO_EXPORT_PRESET=superfast MINIMAX_H3_VAE_OUTPUT=yuv420;
  Ref2VA adds MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE=0 MINIMAX_H3_DIT_FSDP=0. Cold boot 2812 s by its own comment.
- His code (models/tt_dit): bench tests/models/minimax_h3/test_bench_flash_minimax_h3.py::test_flash_bench[4x8]
  (Flash only; timed = pipeline() call, mp4 export outside), turbo e2e test_pipeline_turbo_minimax_h3.py
  (HyperFlow: MINIMAX_H3_TURBO_POINT=hyperflow NFE=8, seed 0, first frame only; Sol forces dynamic_length=False,
  trace_denoise=False). Sol defaults sol_attn.py: tau 1.0 (he runs 1.25), K chunk 256, every block and forward
  sparse, sink = all rows before video. 768x1344, 243 frames, 24 fps, Flash sigmas 7 (6 forwards).
- Build of his tree started 01:4x PST: `ttp detach build2058` (key 1494da6f215e ->
  /home/smarton/fasth3/data/builds/1494da6f215e); rc file state/runs/8352/build2058.rc. Our ltx-rt build:
  /home/smarton/fasth3/data/builds/91b739f8f40b (ltx-rt tip 0f426385c2fe).
- Records: our HyperFlow 8 dense text 19.09-20.31 s (t2010 job 220, t2056); Flash dense text 13.95, f+l 14.70
  (t2046 job 257); t2011 Flash sparse arms D 15.423 / N 12.441 / NE 13.940; t1791 (his older tree on a box now gone):
  dense text 14.28-14.51 s, sparse 11.43/12.78 s, flicker 4.2-20.6x.

## Next
1. Kit in this folder: blx04-submit.sh (template copy), driver for his tree (calls his pipeline classes unchanged,
   from outside his tree), driver for ours (pattern of t2056 drive2056.py), job + chain (chain_job).
2. Worktree of a1a797985f28 once the build is done; weights/caches on blx04 for his tree.
3. Pilot job (4 s) first, then 10 s tracker cases. FIRST / ROWS notes. Obligations o1128, o1129 progress every 2 h.

## State at 02:00 PST 12-17 (run 8352, after 6 compactions)
Updates acked: 7083 (one shared matched Sol A/B; Console baseline, his main = proxy until sulphur's identity arrives;
pilots at 4 s first; ltx-rt-mac owns criteria and verdict), 7085 (card's own sparse set-up as one more arm), o1127 (task
2056's; only the blx04 queue is shared).

### Paths
- his tree (unedited archive): /home/smarton/fasth3/data/t2058/tree-a1a797985f28; build key 1494da6f215e ->
  /home/smarton/fasth3/data/builds/1494da6f215e (detached `build2058`; rc tt-project/state/runs/8352/build2058.rc)
- ours: /home/smarton/fasth3/data/t2056/tree-0f426385c2fe, build /home/smarton/fasth3/data/builds/91b739f8f40b,
  cache /home/smarton/fasth3/data/t2003/dit_cache_ref
- his caches (own, cold): /home/smarton/fasth3/data/t2058/dit_his, /home/smarton/fasth3/data/t2058/jit_his
- weights: /home/smarton/models/minimax-h3, /home/smarton/fasth3/data/flash,
  /home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
- cases tt-project/t1762/cases1762t.json (st1 cafe, st2 library, st3 doorstep, ex4 hedgehog; field video_prompt);
  pictures /home/smarton/fasth3/data/exabox/stage-b03u08-1210T085607/ex4-first.png, ex4-last.png
- server change 5712: bare repo /home/smarton/fasth3/data/t2058/tis.git ref refs/t2058/pr5712 (475d609d)

### Facts
- frames 17n+5: 4 s = 107, 10 s = 243. Same seed + shapes + keyframe count => same start noise in both stacks
  (torch.Generator().manual_seed(seed); keyframe draws, then video, then audio). Driver hashes each randn.
- his tree: HyperFlow = turbo.MiniMaxH3HyperFlowPipeline (lora_path, steps 9), Flash = flash pipeline (steps 7,
  flash_path); Sol on via MINIMAX_H3_SOL_ATTN=1, adds dynamic_length=False, trace_denoise=False; `warmup: bool = True`
  kwarg exists (base create_pipeline :1237); no reuse stores; no dense steps/blocks concept (card set-up not expressible).
- he serves (5712, Flash FL2VA/Ref2VA only): MINIMAX_H3_TOPOLOGY=ring MINIMAX_H3_SOL_ATTN=1 MINIMAX_H3_SOL_TAU=1.25
  MINIMAX_H3_SOL_LENGTH_TENSOR=1; Ref2VA adds MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE=0 MINIMAX_H3_DIT_FSDP=0.
- ours: Sol env H3_SOL_ATTN, H3_SOL_TAU, H3_SOL_DENSE_STEPS, H3_SOL_DENSE_LAYERS, H3_SOL_DENSE_BLOCKS; hyperflow preset
  dense_steps=3 sinks=False (policy.py:97); sink has no env key. Served env: MINIMAX_H3_DYNAMIC_LENGTH=0
  MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60.
- card: HyperFlow authors' repo (t772/hyperflow_src/raw: dense_steps=2, dense_layers (0,1), tau 1.0, no sinks) -> ours
  H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=2. Flash card gives no sparse set-up -> card arm = dense.

### Arms (label: stack model env)
- hfs: his flash  MINIMAX_H3_SOL_ATTN=1 MINIMAX_H3_SOL_TAU=1.25 MINIMAX_H3_SOL_LENGTH_TENSOR=1 MINIMAX_H3_TOPOLOGY=ring
- hfd: his flash  (dense) MINIMAX_H3_TOPOLOGY=ring
- hhs / hhd: his hf, same two
- ofd: ours flash served; ofc: ours flash H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=0 H3_SOL_DENSE_LAYERS=0
- ohd: ours hf served; ohc: ours hf same console-sol env (sink differs: listed); ohk: ours hf card H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=2
### Plan per arm (tokens <case>-n<frames>-<kind>-s<seed>; kinds t text, i start picture, e first+last)
pilot: st1-n107-t-s41 (warm, untimed), st1/st2/st3-n107-t-s42..44, ex4-n107-i-s41 (warm), ex4-n107-i-s44
tracker: st1-n243-t-s41 (warm), st1-n243-t-s42..44, ex4-n243-e-s41 (warm), ex4-n243-e-s42..44

### Next
write drive2058.py (still an unedited t1791 copy at 02:00), job2058.sh, chain2058.sh, env2058.yaml, blx04-submit.sh;
device-lint; `ttp detach chain2058 --idle-ok "waits on the blx04 broker"`; hand off waiting on the chain.
