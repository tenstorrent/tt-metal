# t1073 clip inventory notes (hedgehog, case 4 / c4 / ex4)

clips.json holds 162 distinct renders: 151 ours and 11 served refs. Byte copies and re-exports of the same frames are folded into `other_files`.
Each row's `path` is the best file inside private/. Lossless files that live outside private/ are listed in `other_files`, marked "outside".

## Folders: what they hold, where the settings are written
- fine-noise/row1-ltx-rt (#1059, ltx-rt 8f79ff9811f4): HyperFlow 8-step and LightX2V 4-step LoRAs on H3, 7 arms x 2 seeds. Exports: clips/crf17, lossless/ and clips/ (/v1). Settings: ROW1.txt:168-216; jobs in t1059/chain1059.results.
- fine-noise/row2-main (#1060, main a98a1131f38f): main-hf and main-lx, s42/s43, lossless/ plus /v1. clips/ltx-rt/ holds copies of row1; clips/ref/ holds a copy of the Mystic dense control. Settings: ROW2.txt:95-219.
- fine-noise/recipe-audit (#1062, job 743): Turbo exact 8f dense, arms ctl, hfsig and ropefile. In-folder files are /v1; the lossless files are in data/t1062/exports (kept until 12-14). Settings: RECIPE.txt:7-58.
- fine-noise/lowres-upscale (#1048, jobs 703/709/711): Turbo 6f/8f and Mystic 8f, rendered at 896x512, 1024x576, 1056x608 and 1344x768. Each was exported once with lanczos upscale at crf17 and has a -grain twin. websol/ holds unsharp re-exports of the 1344x768 renders. Settings: exports.jsonl, LOWRES.txt, websol.txt, WEBSOL-RULE.txt.
- fine-noise/row4-forwards (#1048, jobs 718/722): Turbo exact dense at 8, 12, 16 and 24 forwards, crf17. Settings: exports.jsonl:1-8, ROW4.txt:34-38.
- fine-noise/chili-pipeline (#1064): ctl-*, blend3, soft, rt-*, zoom* (each with grain) are CPU post-steps of job 743's ctl frames, with no model call. They are folded into the sc-turbo-euler-exact-dense rows. chili-s4x are Chili's own and are skipped.
- fine-noise/row3-torch-vs-device, size-matched, noise: no clips of their own. hedgehog.jsonl names the h3 ref; size-matched uses the lowres-upscale turbo 1344x768 clips.
- dense-parity-v1t/slow-camera-switches (#1048, ltx-rt 044720054576), all /v1:
  - clips/ (32): Turbo/Mystic x euler/lcm x served/exact x dense/Sol x s42/43. Settings: SWITCH.txt:3-7; t1048/run1048.sh.
  - exact-split/: one exactness switch at a time. Settings: SPLIT.txt:7-26.
  - qkv-confirm/: base vs QKV-hifi4 at s42-45. Settings: CONFIRM.txt:6-44. ADDENDUM-1063 added no renders.
  - turbo6-sol/: 6 forwards dense/Sol, with web/ re-encodes. Settings: TURBO6.txt.
  - refs/: served clips.
- dense-parity-v1t/ladder (#1030, jobs 547/549, ltx-rt 4dd5215c522c): the files are x264 medium crf20 copies; the lossless files are in data/t1030/out. Settings: LADDER.txt:2-7.
- dense-parity-v1t/shift (#1030/#1035, job 544): 4f and 8f shift arms. Settings: SHIFT.txt:2-9.
- dense-parity-v1t/card-workflow (#1033, job 550): two-pass with a 896x512 first pass. Settings: CARD.txt:2-6.
- dense-parity-v1t/refine-same-res (#1045, job 608): 6f/8f, euler/host-LCM, plus a 3-forward same-res refine. Settings: REFINE.txt:18-28.
- dense-parity-v1t/mystic-build (#1049, jobs 625/630/633): Mystic at strengths 0.15, 0.20 and 0.25. t1048/ holds copies. Settings: TABLE.txt:9-17.
- dense-parity-v1t/refine-switch (#1057, ltx-rt 8f79ff9811f4, jobs 632/634/647): the landed LCM + refine switch, Sol and dense. Settings: REFINE-SWITCH.txt:9-37,143-154.
- The rest of dense-parity-v1t (single-pass, exact, s6/s7/s15, alley, c1, root device/reference.mp4) is not hedgehog.

## Unsure rows
- ref-turbow-s42/43: following fact (a), these are Sol (6 forwards, served default). SWITCH.txt:54-55, TURBO6.txt:59-68 and t1048 NOTES.md:133-139 read them as dense.
- ref-turbo8e-*: the records read them as dense (SWITCH.txt:204; t1064 "Sol off"), but there is no device job log. Seed 42 has no row in rows-turbo8e-slo.jsonl.
- ref-turbo4-s42: forwards come only from the name; attention, sampler and job are unknown.
- All refs: sampler and commit are not recorded, and Mystic's served LoRA strength is not recorded. Every served row says `sol: off`, which is what was requested, not what ran. Wording is unknown because the rows hold no prompt text and only the "slo" series is named.
- card-ex4-*: the export is inferred (the record says only "served yuv export"; lossless was not set).
- rs-turbo-8p3-lcm-dense-s42: the results row says attention "off" for all 11 forwards; I took the notes' reading of all dense.
- Same frames, different calls, kept as separate rows:
  - The records say r4-turbo-exact-8f s42/43 (job 718) has frames bit-equal to sc-turbo-euler-exact-dense (job 628 / #1062 job 743).
  - The lowres turbo-6f-1344x768 unsharp1.0 files measure the same as the turbo6-sol dense web clips (websol.txt:6,8). Not confirmed.
- lowres turbo 1344x768 (job 703): each was rendered 2-3 times under wrong size names. The frames were bit-identical and one copy was kept (RELABEL-j703.txt).
- shift arms: `video_shift` in results.jsonl reads 12 for every arm (stale); the sigma lists in SHIFT.txt are the evidence.
- Exact math in #1048/#1062: setup shows `step_cache_env` null with `step_cache_serves` true, so it is unclear whether the step cache was on. Row 1's exact arm sets it off.
- ladder exact_ex4_8f_lcm: an LCM step the task wrote itself, not checked against ComfyUI.

## Seeds other than 42/43
- qkv-confirm only:
  - s44: turbo cqbase-sol, cqqkv-sol, cqbase-sol6, cqqkv-sol6; mystic cqbase-dense, cqqkv-dense.
  - s45: mystic cqbase-dense, cqqkv-dense.
- The refine passes use noise seed+1000 (1042/1043), and the LCM generator uses seed+1. Their request seeds stay 42/43.

## Hedgehog clips elsewhere under private/ (quick find only, not inventoried)
- lcm-sampler/: v1t-{euler,lcm}-{6f,8f}_ex4_s42..s44 and mystic-{euler,lcm}-{6f,8f}_ex4_s42..s44 (14 mp4), plus look/*.jpg.
- lowres-first2-v1t-10s-old-cases/: D_ex4_s42..s44 and T_ex4_s42..s44.
- sol-sheet, steps4-sheet, lowres-upscaler-sheet, lowres-rows-sheet, lowres-5seed-sheet, lowres-v1t-10s-20seeds, lowres-first2-v1t-10s(-look): none.
