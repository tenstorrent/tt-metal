# t496 notes (run 1850, 2026-10-14 03:10-03:40 PDT)

## State
- origin/ltx-rt = f6547442b30 (unchanged since 10-08; #313 pushed it 10-10).
- origin/ttp/t48-ltx25-integrated = 1c5a2127400 = origin/ltx-rt + 17 commits, a clean fast-forward (0 behind).
- Branch ttp/t496-... fast-forwarded to 1c5a2127400 (code). Notes commits sit on top: push the CODE sha, not HEAD.
- ttp/ltx-rt-next (local 7af2b738b14, origin 49ffb24aa8b) = ltx-rt + 3 #313 notes commits, checked out in
  worktrees/t313. Updating origin ttp/ltx-rt-next to the new code head is not a fast-forward (needs force): do not.
  Push the code sha straight to ltx-rt instead: `git push origin 1c5a2127400:refs/heads/ltx-rt` (plain FF).
- Build: tmp/t496/build.sh detached as t496-build; log state/runs/1850/t496-build.log, rc .../t496-build.rc.

## Inventory: t48 commits not on origin/ltx-rt (oldest first)
| commit | task | review | class (evidence) | default |
|---|---|---|---|---|
| 63e54d98036 ltx25: load 2.5 conv VAE split file | #337 | #346 pass | LTX-2.5 only; 2.3 path untouched | on (2.5) |
| 09a77e41d58 conv3d depth-to-space in writer (VAE upsample) | #336 | NONE | bit-identical (g15blx02 job 995, md5 5 seeds) | on |
| 98dd8fa26d3 conv3d residual in epilogue | #339 | #341 pass | bit-identical (blx01 job 390, md5 5 seeds) | on |
| ba3636df5ee conv3d residual test exact | #345 | #353 pass | test only | - |
| 8bf9dfab414, 301f66f27ee, 24043bae1ba, 20b40f459a9 conv_out unpatchify fusion | #362 | #364 pass | bit-identical | on |
| d2c3d298f96 fused YUV output path default | #365 | NONE | bit-identical (blx01 job 477, md5 5 seeds) | on |
| dad2d7a90cc T_out_block 2 for 4 layers | #363 | #367 pass | bit-identical (same reduction order) | on |
| 90ed8257bac sweep-list entry | #370 | #371 pass | test only | - |
| ad29a34c459 VAE tail timing spans | #373 | NONE | timing only | under TT_DIT_STAGE_TIMING |
| 5cf825b01ea defer yuv host assembly (fused path) | #373 | NONE | bit-identical (mp4 md5, jobs 538/581) | on |
| 7f7497e0de2 yuv assembly on export worker, LTX_AUDIO_OVERLAP on | #373 | NONE | bit-identical (mp4 md5) | on |
| 4d68c9f6903, aa2846bd191 conv3d sweep entries + watchdog | #376 | #379 pass | test only | - |
| 1c5a2127400 conv3d TT_FATAL on CB-ring overrun blockings | #380 | #382 pass | guard only | on |

Unreviewed: 09a77e41d58 (#336), d2c3d298f96 (#365), ad29a34c459 5cf825b01ea 7f7497e0de2 (#373). All have device
md5-identical evidence. Every later reviewed commit sits on 09a77e41d58, so dropping it means non-trivial rebases.
Plan: get them reviewed (follow-up review task, or an independent subagent review in the next run), then push the
whole range as a fast-forward (keeps t48 == ltx-rt, see mechanism below).

Other streams (not yet inventoried in detail): #296 classification (ltx-rt already has those gains per #313 GAINS.md);
FastH3 Turbo branches (#421 9e681130b89, ttp/fasth3-hyperflow #284, t477/t479/t482 worktrees): memory #450 says Turbo
never lands on t48; check each for review + whether it touches LTX default paths before listing 'not pushed, needs X'.
Known non-neutral, stay default-off: LTX_QUANT=all_bf8_lofi (#444), precomputed AdaLN (#407/#421), SLA/VSA (#453/#479: leave out).

## Device smoke test plan (g15blx02 broker, one job)
- Weights (read-only, project precedent #305): HF_HOME=/home/sulphur/hf HF_HUB_OFFLINE=1,
  LTX_CHECKPOINT=/home/sulphur/hf/hub/models--Lightricks--LTX-2.3/snapshots/76730e634e70a28f4e8d51f5e29c08e40e2d8e74/ltx-2.3-22b-distilled-1.1.safetensors
  GEMMA_PATH=/home/sulphur/hf/hub/models--google--gemma-3-12b-it-qat-q4_0-unquantized/snapshots/68f7ee4fbd59087436ada77ed2d62f373fdd4482
  (g15blx02 has no HF login; smarton's cache has only the upscaler.)
- Script pattern: tt-project/t305/run305.sh (setsid pytest group, -k 4x8sp1tp0nl2_ring_is_fsdp0, RUN_VBENCH=0 RUN_CLIP=0,
  TT_DIT_CACHE_DIR unset, TT_METAL_CACHE in a t496 dir, LTX_OUT_DIR). Drive with chainlib chain_job, CHAIN_SSH empty.
  Lint with templates/device-lint.sh g15blx02. -t: #313 job 356 took 276 s on blx01 -> -t 420.
- Quality: #313's videos are on blx01 (down). Reference: #313 job 356 (f6547442b30, default prompt, seed 10) mp4 md5
  starts df83c3e0 (gen0 == gen1). All 17 commits claim bit-identity, so the same md5 is the pass; else compare frames
  against tmp/t313 stills in worktrees/t313/tmp/t313/vis and judge.
- CPU checks: the list in worktrees/t313/tmp/t313/cpu_tests.txt plus test_rgb_to_yuv_patch_input.py /
  test_yuv_d2h_timing.py only if they have no mesh_device fixture (check first).

## Mechanism recommendation (draft)
t48 is today an exact fast-forward of ltx-rt (17 ahead, 0 behind). If nothing else writes ltx-rt, set
delivery.fast_forward_also (or mirror_remotes origin:ltx-rt) so each reviewed t48 landing also FF-pushes ltx-rt,
gated on one standard e2e per push (user update 2026-10-14). Requires: every t48 landing reviewed BEFORE ttp push
(#336/#365/#373 landed unreviewed; #341 called this a process slip).
