# Landing inventory (task #1421), against origin/ltx-rt 74d30a3909cd

Classes: a = code is on ltx-rt under other shas; b = reviewed pass, code not on ltx-rt (land);
c = no review, failed review or rows that missed their rule (coordinator decides); d = held;
main = branch of a draft PR to tt-metal main (not for ltx-rt); notes = no code.

## Refs of the last 21 days whose head is not on origin/ltx-rt

| ref | head | code lines off ltx-rt | class | why |
|---|---|---|---|---|
| ttp/t630-draft-pr-2c-to-main-port-the-export-work | 4695df63524d | 356 | d | LTX (draft PR 65339); LTX stop, message id 978: not touched |
| ttp/t666-pr-3-65293-readiness-cut-the-experiment- | 66fcfa424d67 | 410 | d | LTX (draft PR 65293); LTX stop, message id 978: not touched |
| ttp/t689-pr-2b-d2s-own-draft-pr-from-main-for-ltx | fc5950ed20b5 | 298 | d | LTX (draft PR 66518); LTX stop, message id 978: not touched |
| ttp/t692-pr-2b-d2s-own-draft-pr-from-main-for-ltx | 21a218435514 | 305 | d | LTX (draft PR 66518); LTX stop, message id 978: not touched |
| ttp/t694-publish-reviewed-head-21a218435514-onto- | 21a218435514 | 305 | d | LTX (draft PR 66518); LTX stop, message id 978: not touched |
| ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre | 44ff323320e6 | 141045 | main | branch of draft PR 66680 to main; this task changes no PR |
| ttp/t717-draft-pr-to-tt-metal-main-h3-denoise-pre | 735eb910ff57 | 202 | main | branch of draft PR 66680 to main; this task changes no PR |
| ttp/t725-land-torch-thread-cap | 2aa2c934a839 | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t726-draft-pr-to-tt-metal-main-minimax-h3-cap | 1b93111a0417 | 34 | main | branch of draft PR 66703 to main; this task changes no PR |
| ttp/t730-minimax-h3-ring-sdpa-fidelity-flag | 57a777682a0b | 68 | main | branch of draft PR 66861 to main; this task changes no PR |
| archive/t737-notes | 542075bd3673 | 0 | notes | notes, drivers or marks only: no code to land |
| ttp/t745-continue-730-draft-pr-to-main-h3-ring-ma | 8d94229cba44 | 132561 | main | branch of draft PR 66861 to main; this task changes no PR |
| ttp/t752-continue-745-confirm-the-minimax-h3-sdpa | 57a777682a0b | 68 | main | branch of draft PR 66861 to main; this task changes no PR |
| ttp/t754-continue-745-confirm-the-minimax-h3-sdpa | fdee1aa99e3e | 76 | main | branch of draft PR 66861 to main; this task changes no PR |
| ttp/t756-pr-66861-fast-forward-its-branch-to-fix- | fdee1aa99e3e | 76 | main | branch of draft PR 66861 to main; this task changes no PR |
| ttp/t767-sparse-ring-sdpa-kernel-efficiency-user- | 43c58ec30684 | 113 | a | on ltx-rt as 5cb1f0c2f2ef (111 of 113 lines held; record of #767 already reads on ltx-rt) |
| ttp/t772-sol-land | 2de4abecc017 | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t772-sol-on-h3-as-served-user-971-975-dense-s | b3024f6026f4 | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t773-sol-mask-reuse-across-calls-and-steps-or | a4f6de01d8ea | 0 | notes | notes, drivers or marks only: no code to land |
| ttp/t791-h3-non-attention-step-time-beyond-769-o9 | 6fd88f06fc8b | 827 | c | row-parallel to_out: review #809 failed, no verdict; really off ltx-rt: bf45446d3774 (73 lines) and 8fc086b52ca4 (65 lines), the rest landed in other forms |
| archive/t792-overlap32-packing | 663e216688ca | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t809-land-791-to-out-rp | e3cdf8f2589c | 78 | c | landing try of #791; its review failed |
| ttp/t809-land-791-to-out-rp-r2 | 33316b3dd06c | 78 | c | landing try of #791; its review failed |
| ttp/t833-babysit-draft-pr-66703-review-825-s-two- | 1b93111a0417 | 34 | main | branch of draft PR 66703 to main; this task changes no PR |
| ttp/t834-babysit-draft-pr-66680-current-title-and | 80b3cbcb1f3e | 202 | main | branch of draft PR 66680 to main; this task changes no PR |
| ttp/t840-sparse-ring-attention-call-device-profil | 43c58ec30684 | 113 | a | study on #767's head; its code is on ltx-rt as 5cb1f0c2f2ef |
| archive/t847-sa1-notes | b827c30bccdd | 0 | notes | notes, drivers or marks only: no code to land |
| ttp/t857-land-769-s-matmul-gains-on-ltx-rt-balanc | f9ea9c0cda55 | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t858-10eros-max-non-attention-matmuls-user-97 | 8e6243ba5e24 | 846 | a | landed as 048cb852138d and 006e48b30d37 |
| ttp/t865-wip | 790e9c7bbd0d | 102 | a | work-in-progress draft; #865's reviewed form landed as 2bf2a954ea51 |
| ttp/t871-land-main-s-66705-faster-pooled-entry-bi | 19957a5968bc | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t871-rowmax-cut | 9d0f210cb201 | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t884-low-res-first-steps-on-by-default-where- | 4449c4257af4 | 115 | a | on ltx-rt under another sha |
| archive/t900-candidate-with-904-c1 | 6a23d8a3e789 | 317 | c | sparse-ring candidate, no review pass; really off ltx-rt: the kept-bits plan read (28 lines) and a 3-line assert, the rest landed (702f3483ef0a) |
| archive/t900-measured-head | b662fa9ea97e | 314 | c | sparse-ring candidate, no review pass; really off ltx-rt: the kept-bits plan read (28 lines) and a 3-line assert |
| ttp/t900-10eros-max-sol-at-10-kept-on-10-s-clips- | d4a76091299b | 0 | a | landed through #946 |
| ttp/t901-sparse-ring-attention-keep-each-layer-s- | 824b7a46bf0f | 489 | c | stopped study (ship-don't-study, message id 1371); really off ltx-rt: a99641907335 (309 lines) and 11b30934a98c (27 lines) |
| ttp/t903-h3-vae-readback-find-and-reuse-the-host- | ea0253eaaa5e | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t906-ref2va-refiner-setup | 2c7b7eb1d588 | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t908-hf-rebased | 6bf3c4b5ed03 | 78 | a | landed through #971 |
| ttp/t908-sol-default-hyperflow | 0d058e4ed4ca | 3 | a | landed through #971 |
| ttp/t908-sol-hyperflow-10s-text | ac57a6b78a3d | 74 | a | landed through #971 |
| ttp/t912-continue-per-step-marks-for-the-k-q-wait | c076546c5a26 | 236 | notes | notes, drivers or marks only: no code to land |
| ttp/t913-h3-vae-decode-same-output-cuts-matmul-bl | 6fdbdc48e5e3 | 70 | c | 368a2b431739 is not bit-identical (max diff 12, PSNR 57.8 dB); no pass |
| ttp/t916-lightx2v-full-h3-at-10-s-lofi-ring-atten | b797970ec7f1 | 88 | a | LightX2V LoFi ring default 54ca1fdc3976: a narrower form landed as c5ee48578d76 (11-29, LightX2V text jobs at 10 s) and ltx-rt withdrew every LoFi default on 12-02 (e1d48ddcc360, 8b988449e157): nothing to land, landing this head would undo that |
| ttp/t916-measure-tree | 3d02500fd168 | 0 | notes | notes, drivers or marks only: no code to land |
| ttp/t924-port-sol-h3-vae-s-decoder-to-the-4x8-bla | d7e8ba504161 | 749 | c | stopped study (message id 1371) |
| ttp/t925-find-the-0-7-1-0-s-missing-to-3-7-s-beyo | e3b45f9da457 | 124 | c | stopped study (message id 1371) |
| ttp/t926-sparse-ring-attention-plan-per-head-on-t | 97d36a86b4ab | 445 | c | stopped study (message id 1371) |
| archive/t932-0df39c0fb75 | 0df39c0fb755 | 60 | c | 6 s default landed (cc5324750d, 2a13c065d65); its 10 s text default failed the camera VBench gate |
| archive/t932-4625c3e968c | 4625c3e968cb | 0 | a | its one code commit is on ltx-rt (same patch); the 10 s text default is on the other archive/t932 refs |
| archive/t932-4d008de8e4b | 4d008de8e4bf | 61 | c | 6 s default landed (cc5324750d, 2a13c065d65); its 10 s text default failed the camera VBench gate |
| archive/t932-97f57a50f21 | 97f57a50f212 | 11 | c | 6 s default landed (cc5324750d, 2a13c065d65); its 10 s text default failed the camera VBench gate |
| archive/t932-df93981487e | df93981487e7 | 11 | c | 6 s default landed (cc5324750d, 2a13c065d65); its 10 s text default failed the camera VBench gate |
| archive/t932-ffa5ca165cd | ffa5ca165cdd | 11 | c | 6 s default landed (cc5324750d, 2a13c065d65); its 10 s text default failed the camera VBench gate |
| ttp/t933-10eros-max-sol-past-6-s-a-dense-step-sch | 6e6a17662e51 | 28 | a | on ltx-rt under another sha |
| ttp/t933-sol-l1-fix-on-720 | 226ac0b96ddf | 52 | a | on ltx-rt under another sha |
| ttp/t934-draft-pr-66703-one-last-tier-1-minimax-h | aee545deaf5a | 34476 | main | branch of draft PR 66703 to main; this task changes no PR |
| archive/t939-notes-head | 2b7d3a702ec1 | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t962-h3-warm-up-covers-the-default-on-low-res | 146a2cb87aec | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t962-h3-warm-up-covers-the-default-on-low-res-land | 41bf5c01dc20 | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t972-continue-lightx2v-reference-cells-h3-fas | ec0ca135edad | 27 | a | on ltx-rt under another sha |
| ttp/t972-continue-lightx2v-reference-cells-h3-fas-land10 | 05511bc3a4b4 | 0 | a | on ltx-rt under another sha |
| ttp/t973-continue-land-962-low-res-warm-up-device | 146a2cb87aec | 0 | a | every code commit is on ltx-rt (same patch) |
| archive/t974-draft-079cd686f16 | 079cd686f16b | 44 | a | on ltx-rt under another sha |
| ttp/t974-lightx2v-image-jobs-under-realtime-one-d | 283181bc9cbf | 0 | a | on ltx-rt under another sha |
| ttp/t977-continue-10eros-max-10-s-text-cell-runs- | ad4804c33efe | 198 | c | abandoned; the user dropped the cell (message id 1532) |
| ttp/t977-notes | 725067ae0759 | 198 | c | abandoned; the user dropped the cell (message id 1532) |
| ttp/t979-sol-mystic-rows23 | 84678d5361b1 | 0 | a | on ltx-rt under another sha |
| ttp/t979-sol-on-mystic-and-10eros-max-reference-j | ddbf1d1b3840 | 97 | a | on ltx-rt under another sha |
| ttp/t983-continue-50-step-h3-step-cache-10-s-verd | ee34d4af0031 | 0 | notes | notes, drivers or marks only: no code to land |
| ttp/t999-lightx2v-image-jobs-cut-the-host-side-im | e2686f090b6a | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t1003-lightx2v-image-jobs-lofi-ring-attention- | b797970ec7f1 | 88 | a | same head as ttp/t916: a narrower form landed as c5ee48578d76 (11-29, LightX2V text jobs at 10 s) and ltx-rt withdrew every LoFi default on 12-02 (e1d48ddcc360, 8b988449e157): nothing to land, landing this head would undo that |
| ttp/t1006-sol-on-the-full-resolution-step-after-th | 9583325e85f5 | 81 | a | on ltx-rt under another sha |
| ttp/t1007-sol-on-15-s-mystic-clips-rows-against-de | e8c556364e45 | 0 | notes | notes, drivers or marks only: no code to land |
| archive/t1013-eval-b8512e3204a | b8512e3204a0 | 19 | c | no cell holds on 20 seeds |
| archive/t1013-unlanded-defaults-6a9cb0b21cf | 6a9cb0b21cf0 | 19 | c | no cell holds on 20 seeds |
| ttp/t1039-held-v1t-8f-default | 2c43806c270c | 193 | c | held default, no pass; really off ltx-rt: the 15-line LCM default only (the sampler landed as 044720054576) |
| ttp/t1039-lcm-sampler-for-10eros-max-v1-turbo-and- | 90e2f2d0e469 | 202 | a | landed as 0447200545 |
| ttp/t1046-base-50-step-h3-step-cache-the-6-s-start | 18abdd84a358 | 0 | notes | notes, drivers or marks only: no code to land |
| ttp/t1046-base-50-step-h3-step-cache-the-6-s-start-land | 2c2dfb95ca8a | 0 | notes | notes, drivers or marks only: no code to land |
| ttp/t1070-ltx-rt-per-request-count-of-dense-forwar | 79748d74caee | 0 | notes | notes, drivers or marks only: no code to land |
| archive/t1072-notes-354d5a3ecb7 | 354d5a3ecb7a | 0 | notes | notes, drivers or marks only: no code to land |
| ttp/t1104-h3-two-pass-the-learned-latent-upscaler- | 67fd511e83eb | 23 | a | landed through #1106 as 1e65a37d3ef8 (and 2c54fa19e0) |
| ttp/t1106-h3-two-pass-the-device-latent-upscaler-a | 0e758fd8d32c | 0 | a | every code commit is on ltx-rt (same patch) |
| archive/t1115-pre-rebase | a875ced2fd8a | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t1124-hyperflow-at-8-forwards-rendered-correct | 5e76a2306c43 | 44 | notes | notes, drivers or marks only: no code to land |
| ttp/t1125-10eros-max-turbo-at-8-forwards-the-card- | ff677664bcbf | 0 | notes | notes, drivers or marks only: no code to land |
| ttp/t1131-lightx2v-on-ltx-rt-against-main-hedgehog | 66793f13caeb | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t1131-lightx2v-on-ltx-rt-against-main-hedgehog-clean | c40ae99126ee | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t1135-hyperflow-and-lightx2v-on-base-h3-does-o | 0f012df8da90 | 0 | notes | notes, drivers or marks only: no code to land |
| ttp/t1136-darkening-from-frame-0-on-lightx2v-4-and | 814a22463987 | 44 | a | on ltx-rt under another sha |
| ttp/t1140-sulphur-3-sulphurai-bring-up-on-h3-fetch | 78013483584f | 38 | a | code on ltx-rt; the rest of the branch is notes |
| ttp/t1143-full-steps-as-the-quality-baseline-mysti | 9eff7ca8a777 | 0 | notes | notes, drivers or marks only: no code to land |
| ttp/t1151-float32-h3-vae-encoder-on-the-landed-ltx | 09b524c19ea2 | 13 | a | on ltx-rt under another sha |
| ttp/t1165-erosmax-low-step-file-s-four-off-default | 4e9fa44c950b | 29 | a | on ltx-rt under another sha |
| ttp/t1180-erosmax-low-step-file-v1t-reference-jobs | 69af85929d50 | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t1187-sulphur-3-at-50-steps-which-speed-defaul | a21f0b7bbd02 | 165 | a | code on ltx-rt; the rest of the branch is drafts |
| ttp/t1189-land | 9974ce83830d | 390 | c | proposal; its rule part (a) missed |
| ttp/t1237-pr-66680-finish-bringing-main-into-its-b | 44ff323320e6 | 141045 | main | branch of draft PR 66680 to main; this task changes no PR |
| ttp/t1246-pr-66680-once-main-s-bh-quietbox-2-tt-di | 44ff323320e6 | 141045 | main | branch of draft PR 66680 to main; this task changes no PR |
| ttp/t1253-learned-latent-upscaler-5-s-clips-the-we | 8966e0fbc3a8 | 0 | notes | notes, drivers or marks only: no code to land |
| ttp/t1284-land-on-ltx-rt-the-8-bit-chunk-join-fade | 323246dd7e5e | 0 | a | every code commit is on ltx-rt (same patch) |
| ttp/t1290-fix-a-transformer-swapped-into-the-h3-pi | 788cec4042e4 | 178 | a | on ltx-rt under another sha |
| ttp/t1327-default-on-of-video-decode-tile-overlap- | ad1d36bf5d86 | 0 | a | its code commit 108694ac626c is on ltx-rt (same patch; landed as 91179de6a1, 97b1dfc1ca); the `=full` switch is on ttp/t1327-hold-full-forwards |
| ttp/t1327-hold-full-forwards | 08197d982817 | 58 | c | real change landed (91179de6a1, 97b1dfc1ca); the head left, switch MINIMAX_H3_FIRST_LATENT_HOLD=full (08197d982817), fails R1 on 5 seeds (#1369) |
| archive/t1355-upscaler-trace | dca74c60578d | 241 | c | a7c3172462d0 (177 lines), the learned upscaler as a trace: rejected by its own task, no gain measured (clip 6.81 to 6.87 s); its other commit landed as 5a0f0eada81f |
| ttp/t1355-trace-the-learned-upscaler-of-the-two-pa | 23ef9097eb55 | 0 | a | landed as 5a0f0eada81f; the archive tag is the copy before the landing |
| archive/t1356-lowres-keyframe-clean | 4aef98ddf01c | 49 | c | MINIMAX_H3_LOWRES_KEYFRAME_CLEAN (1d3c33f775a9, a6f25277db89): 3 of 10 seeds duck |
| ttp/t1356-head-dip-fix-candidate-in-code-feed-the- | 4aef98ddf01c | 49 | c | MINIMAX_H3_LOWRES_KEYFRAME_CLEAN (1d3c33f775a9, a6f25277db89): 3 of 10 seeds duck |
| archive/t1369-hold-full-forwards | 9c0abb1b68b5 | 73 | c | arm A 9c0abb1b68b5 fails R1 on 5 seeds; coordinator 16:34 PST 12-05: nothing of arm A goes to ltx-rt |
| ttp/t1369-continue-head-dip-hold-that-keeps-motion | 9c0abb1b68b5 | 73 | c | arm A 9c0abb1b68b5 fails R1 on 5 seeds; coordinator 16:34 PST 12-05: nothing of arm A goes to ltx-rt |
| archive/t1385-taskbranch-pre | cbfd1b181c06 | 66 | a | on ltx-rt; the archive tag is the copy before the rebase |
| archive/t1388-notes | c9a6bddb721d | 471 | a | landed as 8f7435b42188, 1b602d8126be, 71afe9c2c8b1; the 18 commits left are notes files |
| ttp/t1388-old-eros-10-s-first-last-frame-clips-two | c9a6bddb721d | 471 | a | landed as 8f7435b42188, 1b602d8126be, 71afe9c2c8b1; the 18 commits left are notes files |
| archive/t1405-lengths-narrowing | f1bfedcc79a4 | 14 | c | f1bfedcc79a4 (14 lines): ErosMax 8+3 text-only default narrowed to 5, 10, 15 s; held by the coordinator's decision of 05:15 PST 12-06, never reviewed |
| ttp/t1408-speed-up-the-landing-checks-under-5-0-mi | 0358f3c62f37 | 0 | notes | notes, drivers or marks only: no code to land |

tally: a 54, c 28, d 5, main 13, notes 17 (corrected 23:25 PST and again 23:41 PST 12-06, see the last two sections)

## Finished code tasks whose landing record does not read as on ltx-rt

| task | record | class | why |
|---|---|---|---|
| #647 | dropped | a | landed as 48aa8e0d444d; own head c06bef22682a is the earlier version of the same fix |
| #666 | branch not on ltx-rt | d | LTX (draft PR 65293); LTX stop, message id 978: not touched |
| #667 | branch not on ltx-rt | d | LTX (draft PR 60209); LTX stop, message id 978: not touched |
| #670 | no landing, no branch | d | LTX (draft PR 60209); LTX stop, message id 978: not touched |
| #672 | no landing, no branch | d | LTX (draft PR 65293); LTX stop, message id 978: not touched |
| #673 | no landing, no branch | d | LTX (draft PR 60209); LTX stop, message id 978: not touched |
| #674 | no landing, no branch | d | LTX (draft PR 65294); LTX stop, message id 978: not touched |
| #675 | no landing, no branch | d | LTX (draft PR 65295); LTX stop, message id 978: not touched |
| #676 | branch not on ltx-rt | d | LTX (draft PR 65339); LTX stop, message id 978: not touched |
| #680 | no landing, no branch | d | LTX (draft PR 65339); LTX stop, message id 978: not touched |
| #683 | no landing, no branch | d | LTX (draft PR 65294); LTX stop, message id 978: not touched |
| #686 | no landing, no branch | d | LTX (draft PR 65295); LTX stop, message id 978: not touched |
| #688 | no landing, no branch | d | LTX (draft PR 65295); LTX stop, message id 978: not touched |
| #689 | branch not on ltx-rt | d | LTX (draft PR 66518); LTX stop, message id 978: not touched |
| #692 | branch not on ltx-rt | d | LTX (draft PR 66518); LTX stop, message id 978: not touched |
| #694 | branch not on ltx-rt | d | LTX (draft PR 66518); LTX stop, message id 978: not touched |
| #701 | no landing, no branch | a | landed as 284b9abc0a3c (same patch as its head 80f95488283d) |
| #702 | no landing, no branch | a | landed as 3fc308b8b8e4 (same patch as its head f54355e39aa6) |
| #706 | no landing, no branch | a | 5da8a9af63ee is on ltx-rt; no landing was recorded |
| #708 | no landing, no branch | a | landed as 62b9774ca86f (the landed form of 151ba4c56f28) |
| #711 | branch not on ltx-rt | main | branch of draft PR 66680 to main; this task changes no PR |
| #712 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #714 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #717 | branch not on ltx-rt | main | branch of draft PR 66680 to main; this task changes no PR |
| #719 | branch not on ltx-rt | main | branch of draft PR 66680 to main; this task changes no PR |
| #720 | abandoned | a | abandoned record; code landed as 837397d5d01e (51 of its 56 lines) |
| #721 | no landing, no branch | c | FF-up LoFi flag shelved by its stop rule; no review pass |
| #722 | no landing, no branch | a | landed as 6d1c59388101 (same patch as 2aa2c934a839 of branch ttp/t725-land-torch-thread-cap) |
| #726 | branch not on ltx-rt | main | branch of draft PR 66703 to main; this task changes no PR |
| #729 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #732 | no landing, no branch | c | to_qkv LoFi flag shelved by its stop rule; no review pass |
| #735 | branch not on ltx-rt | main | branch of draft PR 66680 to main; this task changes no PR |
| #737 | abandoned | notes | notes, drivers or marks only: no code to land |
| #752 | no commits | main | branch of draft PR 66861 to main; this task changes no PR |
| #754 | branch not on ltx-rt | main | branch of draft PR 66861 to main; this task changes no PR |
| #756 | branch not on ltx-rt | main | branch of draft PR 66861 to main; this task changes no PR |
| #757 | branch not on ltx-rt | main | branch of draft PR 66680 to main; this task changes no PR |
| #768 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #769 | dropped | a | landed as 048cb852138d and 006e48b30d37; the rest of its stack was cut by review #852 |
| #773 | branch not on ltx-rt | notes | notes, drivers or marks only: no code to land |
| #791 | branch not on ltx-rt | c | row-parallel to_out: review #809 failed, no verdict |
| #797 | branch not on ltx-rt | main | branch of draft PR 66680 to main; this task changes no PR |
| #798 | branch not on ltx-rt | main | branch of draft PR 66703 to main; this task changes no PR |
| #806 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #808 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #820 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #822 | no landing, no branch | a | its commits 08faf0b67c0, d6365b59f89 and 6c2990900b6 are on ltx-rt |
| #833 | branch not on ltx-rt | main | branch of draft PR 66703 to main; this task changes no PR |
| #834 | no commits | main | branch of draft PR 66680 to main; this task changes no PR |
| #837 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #840 | abandoned (record names 5cb1f0c2f2ef) | a | study with no code of its own; #767's code it sat on is on ltx-rt as 5cb1f0c2f2ef |
| #842 | branch not on ltx-rt | main | branch of draft PR 66703 to main; this task changes no PR |
| #847 | abandoned | notes | notes, drivers or marks only: no code to land |
| #858 | branch not on ltx-rt | a | landed as 048cb852138d and 006e48b30d37 |
| #891 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #892 | no commits | notes | notes, drivers or marks only: no code to land |
| #895 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #912 | branch not on ltx-rt | notes | notes, drivers or marks only: no code to land |
| #913 | branch not on ltx-rt | c | 368a2b431739 is not bit-identical (max diff 12, PSNR 57.8 dB); no pass |
| #917 | branch not on ltx-rt | main | branch of draft PR 66680 to main; this task changes no PR |
| #932 | dropped | c | 6 s default landed (cc5324750d, 2a13c065d65); its 10 s text default failed the camera VBench gate |
| #934 | branch not on ltx-rt | main | branch of draft PR 66703 to main; this task changes no PR |
| #963 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #977 | dropped | c | abandoned; the user dropped the cell (message id 1532) |
| #993 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #994 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #1005 | branch not on ltx-rt | main | branch of draft PR 66680 to main; this task changes no PR |
| #1008 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #1013 | no landing, no branch | c | no cell holds on 20 seeds |
| #1014 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #1018 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #1022 | dropped | d | landed part is 4dd5215c52; the head left, bd77b126e2a7 (Sol on the last forward, 10Eros-Max v1.0 low-step 10 s text), is held by message id 1701 |
| #1044 | abandoned | notes | notes, drivers or marks only: no code to land |
| #1046 | branch not on ltx-rt | notes | notes, drivers or marks only: no code to land |
| #1071 | no landing, no branch | a | duplicate of #1070's prompt-encode reuse (9e567e88e474, a851b7656b8b), which is on ltx-rt |
| #1091 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #1104 | dropped | a | landed through #1106 as 1e65a37d3ef8 (and 2c54fa19e0) |
| #1124 | branch not on ltx-rt | notes | notes, drivers or marks only: no code to land |
| #1135 | branch not on ltx-rt | notes | notes, drivers or marks only: no code to land |
| #1159 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #1161 | no landing, no branch | c | review round 2 failed |
| #1181 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #1189 | no landing, no branch | c | proposal; its rule part (a) missed |
| #1196 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #1202 | no landing, no branch | c | landing copy of #1189 (9974ce83830d, 390 lines); rule part (a) missed |
| #1204 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #1221 | branch not on ltx-rt | main | branch of draft PR 66861 to main; this task changes no PR |
| #1224 | abandoned | notes | notes, drivers or marks only: no code to land |
| #1227 | no landing, no branch | notes | notes, drivers or marks only: no code to land |
| #1237 | branch not on ltx-rt | main | branch of draft PR 66680 to main; this task changes no PR |
| #1242 | branch not on ltx-rt | main | branch of draft PR 66680 to main; this task changes no PR |
| #1246 | no commits | main | branch of draft PR 66680 to main; this task changes no PR |
| #1257 | abandoned | notes | notes, drivers or marks only: no code to land |
| #1327 | dropped | c | real change landed (91179de6a1, 97b1dfc1ca); the head left, switch MINIMAX_H3_FIRST_LATENT_HOLD=full (08197d982817), fails R1 on 5 seeds (#1369) |
| #1356 | abandoned | c | MINIMAX_H3_LOWRES_KEYFRAME_CLEAN (1d3c33f775a9, a6f25277db89): 3 of 10 seeds duck |
| #1369 | abandoned | c | arm A 9c0abb1b68b5 fails R1 on 5 seeds; coordinator 16:34 PST 12-05: nothing of arm A goes to ltx-rt |
| #1408 | branch not on ltx-rt | notes | notes, drivers or marks only: no code to land |

tally: a 13, c 13, d 16, main 21, notes 34 (corrected 23:41 PST 12-06: #840 left class c)

## Records fixed in this task (12-06, 22:50 to 23:10 PST)

The table above is the snapshot of 22:47 PST. Each task below then got a `ttp task FastH3 superseded`
record and `ttp landed --task <id>` now reads "is on origin/ltx-rt". Rows of the snapshot that named
f7838db0744 or 2aa2c934a83 as landed commits were wrong (neither is on ltx-rt) and are corrected above.

| task | recorded head | on ltx-rt as | what stays off ltx-rt |
|---|---|---|---|
| #647 | c06bef22682a | 48aa8e0d444d | nothing (landed reworked) |
| #769 | 920286a01ad8 | 006e48b30d37 (and 048cb852138d) | the part review #852 cut |
| #1104 | 67fd511e83eb | 1e65a37d3ef8 (and 2c54fa19e0) | nothing |
| #1327 | 08197d982817 | 97b1dfc1ca (and 91179de6a1) | switch MINIMAX_H3_FIRST_LATENT_HOLD=full (class c: fails R1 on 5 seeds, #1369) |
| #1022 | bd77b126e2a7 | 4dd5215c522c | Sol on the last forward (class d, message id 1701) |
| #932 | 2a13c065d651 | cc5324750d | the 10 s text default 0df39c0fb755 (class c: failed the camera VBench gate) |
| #706 | 5da8a9af63ee | 5da8a9af63ee | nothing |
| #701 | 80f95488283d | 284b9abc0a3c | nothing |
| #702 | f54355e39aa6 | 3fc308b8b8e4 | nothing |
| #708 | 62b9774ca86f | 62b9774ca86f | nothing |
| #720 | c792a2c68dee | 837397d5d01e | nothing (its abandon record is cleared) |
| #722 | 2aa2c934a839 | 6d1c59388101 | nothing |
| #822 | 006e48b30d37 | 6c2990900b6 | nothing |
| #858 | 8e6243ba5e24 | 006e48b30d37 | the part review #852 cut |
| #1071 | a798f72908fa | 9e567e88e474 | its own duplicate implementation (review passed with nothing pushed) |

Left as they are: #840 reads abandoned and its record names 5cb1f0c2f2ef, the form its code landed in
(through #767); #977 and #1369 read abandoned, and their code is not on ltx-rt.
Class b (reviewed pass, code not on ltx-rt): none, so nothing was landed and no device job ran.

## Corrections after the self-check (23:25 PST 12-06)

Each class a row was checked again with `scratch/holds.py <head> origin/ltx-rt`. Four rows of the first table changed class:

- `ttp/t916-lightx2v-full-h3-at-10-s-lofi-ring-atten` (b797970ec7f1), c to a: it is the same head as `ttp/t1003-...`, which the
  table already had as a. A narrower form landed as c5ee48578d76 on 11-29; on 12-02 ltx-rt withdrew the LoFi defaults on
  purpose (e1d48ddcc360 "LightX2V runs full attention at HiFi2 unless a request asks", 8b988449e157 "drop the LoFi and
  one-dense-step default tables"). Nothing to land. It is not an item for the coordinator's decision.
- `ttp/t916-measure-tree` (3d02500fd168), c to notes: no code commit off ltx-rt.
- `archive/t932-4625c3e968c` and `ttp/t1327-default-on-of-video-decode-tile-overlap-`, c to a: their code commits are on
  ltx-rt with the same patch. The parts of #932 and #1327 that stay off are on their other refs (rows unchanged).

Class a heads that the tip does not hold by line count, and why each is still a: 0d058e4ed4ca and ac57a6b78a3d (#908: on
ltx-rt as c4776d4f357a and 38401be12e31, landed through #971); 079cd686f16b (#974's draft: the reviewed form landed as
ee7659400135 and was withdrawn on 12-02 by 8b988449e157); 814a22463987 (#1136: landed as 07d96d4d2f21); a21f0b7bbd02
(#1187: only two draft notes files are off); cbfd1b181c06 (#1385's version before its rebase; the narrower reviewed form
landed); c9a6bddb721d (#1388: only notes files at the repo root are off).

## Second correction (23:41 PST 12-06), from the commit-by-commit check (scratch/percommit.py)

- ttp/t767 and ttp/t840 (head 43c58ec30684) are class a: the code is on ltx-rt as 5cb1f0c2f2ef (11-28).
- ttp/t865-wip (790e9c7bbd0d) is class a: a draft of the AdaLN schedule rows that landed as 2bf2a954ea51.
- Line counts of four class c rows were too high: the table counts every line of the head, most of which landed in
  other forms. Really off ltx-rt: #791 138 lines (bf45446d3774, 8fc086b52ca4), #900 31 lines, #901 336 lines
  (a99641907335, 11b30934a98c), #1039 15 lines.
- The first correction note carries the time 23:25 PST; it was posted at 23:21 PST.

## The coordinator's decisions on class c (23:35 PST 12-06)

- Nothing of class c lands: each item failed its own rule or review, showed no gain, or is study work paused by
  message id 1371.
- The one exception named was task #1405 part B (f1bfedcc79a4, 14 lines), to be taken through if the reason for its
  hold of 05:15 PST 12-06 no longer stood. It still stands (note ROWS part-b, 23:39 PST, scratch/note-part-b.txt):
  the hold was the coordinator's own decision on the same rows (text alone misses the leaves-flicker line at 4, 6
  and 8 s by about 0.014 grey levels, has 7 to 22% less fur flicker, same background), no clip was rendered since,
  and serving sets the prompt key itself on every H3 job, so the tree default changes nothing served. Not committed,
  not pushed; the coordinator decides.
