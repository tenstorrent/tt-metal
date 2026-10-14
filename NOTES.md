# t498 notes (LTX-2.5 Aug-17 Gemma-4 text encoder)

State at 2026-10-14 03:33 PDT (run 1858, split for context size):

## Done
- Code (branch ttp/t498-ltx-2-5-switch-to-the-aug-17-gemma-4-tex, base origin/ltx-rt f6547442b30):
  - 94825eb729e gemma4 encoder: key the weight cache on the text-encoder file (`sources=[text_encoder_path]`;
    before this, the new file with the same basename silently reused the stale cache).
  - df0b2742038 ltx25: loud warning on the stale encoder (size 26263860594 or chat_template len 18683),
    LTX25_TEXT_ENCODER_PATH env selects the file.
  - CPU tests: models/tt_dit/tests/encoders/gemma4/test_ltx25_text_encoder_cpu.py (3 pass).
- Deleted the project-made stale cache g15blx02 ~/fasth3/data/g15/dit-ltx25/gemma4-12b-with-proj-ltx-2.5-bf16
  (25 GB, built from the stale file by t158). ~/fasth3 footprint now ~54 GB.

## Running
- blx01 download (setsid, pid 598943 / curl 598947), 20.3 of 26.26 GB at 10:32 UTC:
  /var/tmp/fasth3/models/ltx-2.5-te-0817/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors(.part)
  On finish: sha256.txt, dl.log ends DONE, dl.rc = exit code. Expected sha ef7243612fdae7a75cb4d5cee9433e81380675fb6c213bd98ae74a9cd16561d1.
- ttp checks --detach (run 1858 checks.rc).

## Boxes (03:30 PDT)
- blx01 broker HELD (1/32 chip dropped), blx03 HELD (health-gate), g15blx02 HELD (eth/fabric fault), t496 job 632 queued there.

## Next
1. Verify dl.rc == 0 and sha256.txt matches.
2. Copy the file to g15blx02 ~/fasth3/data/t498/ (throttled: rsync --bwlimit=100M, ionice -c3 on blx01 side;
   needs /home >= 150 GB free, it has ~1.1 TB).
3. Job script per arm (one arm per job, -t 600, unmeasured), pattern tt-project/t496/run496.sh:
   TT_METAL_HOME=worktrees/t313 build, PYTHONPATH=$WT:$T313/ttnn:$T313/tools, own TT_METAL_CACHE under
   tt-project/t498/jit, TT_DIT_CACHE_DIR unset, LTX_VERSION=2.5 LTX25_DIFFVAE=0 SEED=10 RUN_VBENCH=0 RUN_CLIP=0,
   test models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled[blackhole-bh_4x8sp1tp0_ring-True].
   Arm old: default (MLPerf stale file). Arm new: LTX25_TEXT_ENCODER_PATH=<copy>.
   Dump embeddings via a pytest plugin wrapping Gemma4TokenizerEncoderPair.encode (encoder_pair.py:401) -> torch.save.
   Lint with harness/templates/device-lint.sh g15blx02 ...; submit via chain_job (harness/templates/chain).
4. Compare embedding PCC, stills (ffmpeg -ss 3), timings; VBench 5 seeds only if in doubt.
5. If not worse: cherry-pick the 2 code commits onto origin/ltx-rt, standard e2e, ttp push --detach (ff-only).
6. Coordinator: recommend asking vtang to refresh the MLPerf LTX-2.5 snapshot (28dac7ac still has the stale encoder).
