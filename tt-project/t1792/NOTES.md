# Task 1792: Flash as its card intends, and ours against the authors' CPU output

Run folder of the first run: tt-project/state/runs/7078. Times in PST (2026-12-13).

## Done (15:07-15:09 PST), both posted as notes

1. CARD: the model card (VideoRebirthAI/hyperflow-h3-flash, saved at /home/smarton/fasth3/data/t1446/card/README.md)
   and the authors' code (/home/smarton/fasth3/data/t1446/src-gh-flash/repo, commit dc67ea77de77) run DENSE attention on
   all 6 forwards: `--attention auto|sdpa|fa3`; fa3 is FlashAttention-3, a dense kernel on Hopper GPUs
   (pipeline.py:50, 165-175; transformer.py:360-367). No sparse scheme, tau or top-k anywhere in card, code or config.
   "Flash" is the few-step pruned model (47 of 50 blocks, 6 steps, no CFG, Euler, shift 12).
   Sparse attention is only in NVIDIA SOL-H3 (NVlabs/Sana 1006b6a219b4, copy under tt-project/state/runs/3048/src/sana/
   models/minimax_h3/HyperFlow-Flash): preset sol-engine = Sol-Attn tau 1.25, diag threshold, 64-token blocks,
   forwards 1-2 dense, blocks 0, 1, 48, 49 dense, text + keyframes + audio prefix exact, INT8 weights; its `official`
   preset is dense. The card links SOL-H3 for real time on 4 Blackwell GPUs.
   Served = dense on all 6 = the card's own attention. Keys T2 (sparse forwards 2-4, no dense edge blocks, bf16)
   differ from NVIDIA's recipe (sparse forwards 3-6, 4 edge blocks dense, INT8).
2. REF on record: only task 1517 (port with speed options off, seed 42, 4 s ex4 start picture, authors fp32 CPU):
   cosine 0.9942 / 0.9839 / 0.9798 / 0.9762 / 0.9671 / 0.9461 per forward. Nothing for text, first + last, served
   settings, sparse arms, or a final clip of our port. NVIDIA's recipe on our tree: task 1581 (2.52 s saved on the
   10 s first + last clip, flicker line missed on 3 of 3 seeds).

## Plan for step 3 (nothing staged yet at 15:25 PST)

- The authors ship no sparse path, so there is one reference per case: the authors' code, dense, fp32, on CPU.
  Our dense arm and our sparse arms are each compared with it.
- CPU rig: copy of tt-project/t1536/bean/job1536.sh + tt-project/t1446/preptrack1446.sh (text state and start noise made
  on the project host with fasth3-cpu, then the 6 forwards on the box). Box yyz2-c21u08: 64 CPUs, 479 GB free memory,
  60 GB free on /mnt/raid, uv at /usr/local/bin/uv, weights at /mnt/raid/smarton/fasth3-c21u08/models/{flash/fl2va_bf16,
  minimax-h3}. Rig folder: /mnt/raid/smarton/fasth3-t1792 (ledger entry needed when made).
- Cases, seed 42, 107 frames, 1344x768: text (one of cafe / library / doorstep) and first + last (hedgehog start + last
  pictures, plain prompt). ref1517.py takes --image, --last-image, --noise-dir, --lift-min-duration.
- Device: one or two jobs on yyz2-c21u08 under `ttp lock yyz2-c21u08` (layout of task 1779: T=/mnt/raid/smarton/
  fasth3-c21u08, tree 46dfa072d6a5, build a29b7b89691c), arms dense (H3_SOL_DENSE_JOB=1), T2
  (H3_SOL_SPARSE_STEPS_JOB=2-4) and NVIDIA's forwards (H3_SOL_SPARSE_STEPS_JOB=3-6), per-forward dumps as
  tt-project/t1517/drive_dump1517.py, compared with tt-project/t1517/cmp1517.py.
- Results: /home/smarton/fasth3/data/flash-authors-ref/, pages /home/smarton/fasth3/private/flash-authors-ref/.

## Next step

Find the cafe / library / doorstep prompt and the hedgehog start + last pictures (task 1762/1779 cases), write
prep1792.sh (noise + text state on the project host) and job1792.sh (the box), start the text render detached.

## Findings for the rig (15:17 PST)
- Obligation o879 (urgent, owed to the user): progress recorded once; `ttp obligation progress o879 "<evidence>"` each
  2 h, `ttp obligation receipt o879 "<evidence>"` once the rows exist and are checked.
- Cases (tt-project/worktrees/t1779/tt-project/t1779/cases1762t.json, read only): text = `st1` (cafe, video_prompt
  sha256 558b0278a1c3...); first + last = plain `ex4` prompt (sha256 f5588a0c87f7...), never the reference-sheet prompt
  of /home/smarton/fasth3/data/t1543/lxr-rfl/prompt.txt.
- Pictures: /home/smarton/fasth3/data/t1543/lxr-rfl/anchor-first.png (sha256 ddf36130f52a...) and anchor-last.png
  (049fa3e5ff86...), 1344x768. Check the box's own start / last pictures hash to these before the device job.
- Noise: tt-project/t1446/noise1446.py with a tree folder made at 46dfa072d6a5 (packing.py / conditioning.py changed
  since 4bf18ea1f153; draw_request_latents did not): --keyframes 0 (text), 2 (first + last), 107 frames, seed 42.
- Text states: on the project host with fasth3-cpu, `ref1517.py flash --text-only` (the box has no text encoder).
- Box yyz2-c21u08: 64 CPUs, 479 GB free memory, 60 GB free on /mnt/raid, uv present, weights in the device lane's
  folder /mnt/raid/smarton/fasth3-c21u08/models/{flash/fl2va_bf16,minimax-h3}. Device jobs there are not pinned:
  the render takes CPUs 8-31, 24 threads, nice 19. Task folder to make: /mnt/raid/smarton/fasth3-t1792 (ledger entry).
- Templates: tt-project/t1446/preptrack1446.sh (prep), tt-project/t1536/bean/{stage1536.sh,job1536.sh,guard1536.sh}.
- Next: prep1792.sh (detached), job1792.sh + send1792.sh, start the text render, device kit by a subagent.
