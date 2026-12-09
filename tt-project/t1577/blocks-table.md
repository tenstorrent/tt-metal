# t1577: device against CPU, per block (forward 0)

- CPU dump: `/home/smarton/fasth3/data/t1577/f32-f0/blocks`; device dump: `/home/smarton/fasth3/data/t1577/dev/flashorefp/blocks`
- Complete run on both sides.
- Block outputs present: device 0-46 (47); CPU, authors' numbers, 0-5, 7-20, 23-49 (47); compared: device 0-46 (47)
- Block numbers: device block i = authors' block kept[i]; the authors' run drops blocks [6, 21, 22]
- Rows: 34892 logical = 1272 text + 1008 condition video + 356 audio + 32256 video targets (video target count from entry.assembly args); device rows past 34892 are padding and dropped. 'video' = condition + target rows, 'cond' = condition rows alone.
- Timestep slots, CPU -> device: {0: 0, 1: 1, 2: 2}
- relL2 = ||dev - cpu|| / ||cpu||, all values cast to float32, sums in float64.
- CPU layout 'position_ids' has no device counterpart in the dump
- CPU layout 'endpoint_timestep' has no device counterpart in the dump
- inner file mod: CPU only, device blocks 0-46
- inner file attn: CPU only, device blocks 0-46
- inner file n1: CPU only, device blocks 1
- inner file ares: CPU only, device blocks 1
- inner file n2: CPU only, device blocks 1

| item | video relL2 | video PCC | audio relL2 | audio PCC | text relL2 | cond relL2 | all relL2 | all PCC | note |
|---|---|---|---|---|---|---|---|---|---|
| entry temb vs block-in temb | - | - | - | - | - | - | 5.579e-05 | 1.000000 | cpu slots 0..2 = dev slots [0, 1, 2]; relL2 per slot ['4.688e-05', '4.331e-05', '7.119e-05']; dev width 32 vs cpu 16, max /dev pad columns/ 0 |
| entry inputs.timestep vs block-in temb | - | - | - | - | - | - | 5.579e-05 | 1.000000 | cpu slots 0..2 = dev slots [0, 1, 2]; relL2 per slot ['4.688e-05', '4.331e-05', '7.119e-05']; dev width 32 vs cpu 16, max /dev pad columns/ 0 |
| entry inputs.adaln_indices | - | - | - | - | - | - | - | - | integer rows, fraction equal after row map and slot map: video 1.000000, audio 1.000000, text 1.000000, cond 1.000000, all 1.000000 |
| entry inputs.timestep_indices | - | - | - | - | - | - | - | - | integer rows, fraction equal after row map and slot map: video 1.000000, audio 1.000000, text 1.000000, cond 1.000000, all 1.000000 |
| entry logical_n | - | - | - | - | - | - | - | - | dev 34892, cpu rows 34892: same |
| rope-cos.pt vs block-in rotary[0] | 0.00000 | 1.000000 | 0.00000 | 1.000000 | 0.00000 | 0.00000 | 0.00000 | 1.000000 | device column order: interleaved (cos[..., perm]); dev width 128 vs cpu 96, max /pad columns - 1/ 0 |
| rope-sin.pt vs block-in rotary[1] | 0.00000 | 1.000000 | 0.00000 | 1.000000 | 0.00000 | 0.00000 | 0.00000 | 1.000000 | device column order: interleaved (cos[..., perm]); dev width 128 vs cpu 96, max /pad columns - 0/ 0 |
| entry ref_prompt (prompt rows) | - | - | - | - | 0.00000 | - | - | - | device's own record: {"used": true, "rows": 1272, "device_rel_to_ref": 0.708523154258728, "upload_rel_to_ref": 0.0010877466993406415}; text column = that file's 'rows' against the CPU's encoder_hidden_states |
| noise.pt[0] vs noise-condition.pt | - | - | - | - | - | - | 0.00000 | 1.000000 | sorted values compared (dev (1008, 96), cpu (1, 24, 1, 48, 84)); max /diff/ 0 |
| noise.pt[1] vs noise-video.pt | - | - | - | - | - | - | 0.00000 | 1.000000 | sorted values compared (dev (32256, 96), cpu (1, 24, 32, 48, 84)); max /diff/ 0 |
| noise.pt[2] vs noise-audio.pt | - | - | - | - | - | - | 0.00000 | 1.000000 | sorted values compared (dev (356, 32), cpu (356, 32)); max /diff/ 0 |
| entry inputs.assembly_indices | - | - | - | - | - | - | - | - | no CPU counterpart (used for the row map) |
| entry inputs.video_out_indices | - | - | - | - | - | - | - | - | no CPU counterpart (used for the row map) |
| entry inputs.audio_out_indices | - | - | - | - | - | - | - | - | no CPU counterpart (used for the row map) |
| entry inputs.pad_to | - | - | - | - | - | - | - | - | no CPU counterpart |
| entry inputs.adaln_tile_map | - | - | - | - | - | - | - | - | no CPU counterpart |
| entry inputs.adaln_expanded_indices | - | - | - | - | - | - | - | - | no CPU counterpart |
| entry inputs.modulation_row_indices | - | - | - | - | - | - | - | - | no CPU counterpart |
| entry layout | - | - | - | - | - | - | - | - | no CPU counterpart |
| entry pad_to | - | - | - | - | - | - | - | - | no CPU counterpart |
| entry token | - | - | - | - | - | - | - | - | no CPU counterpart |
| entry job | - | - | - | - | - | - | - | - | no CPU counterpart |
| entry stack_kwargs | - | - | - | - | - | - | - | - | no CPU counterpart |
| entry assembly | - | - | - | - | - | - | - | - | no CPU counterpart (v_len for the row map) |
| entry output_indices | - | - | - | - | - | - | - | - | no CPU counterpart |
| entry timestep_rows | - | - | - | - | - | - | - | - | no CPU counterpart |
| entry bucket | - | - | - | - | - | - | - | - | no CPU counterpart |
| hidden-in.pt vs block-in.pt (enters block 0) | 0.00581 | 0.999988 | 0.00477 | 0.999992 | 0.01362 | 0.01451 | 0.00628 | 0.999985 |  |
| block 00 (authors' 00) n1 | 0.00652 | 0.999981 | 0.00599 | 0.999982 | 0.01295 | 0.01098 | 0.00699 | 0.999977 |  |
| block 00 (authors' 00) ares | 0.01786 | 0.999845 | 0.01923 | 0.999894 | 0.00773 | 0.01328 | 0.01645 | 0.999869 |  |
| block 00 (authors' 00) n2 | 0.01581 | 0.999875 | 0.02913 | 0.999579 | 0.01688 | 0.01088 | 0.01591 | 0.999874 |  |
| block 00 (authors' 00) out | 0.02142 | 0.999772 | 0.01925 | 0.999893 | 0.01968 | 0.00812 | 0.01973 | 0.999958 |  |
| block 01 (authors' 01) out | 0.01508 | 0.999903 | 0.01677 | 0.999966 | 0.01578 | 0.02181 | 0.01514 | 0.999906 |  |
| block 02 (authors' 02) n1 | 0.04171 | 0.999156 | 0.01563 | 0.999932 | 0.01469 | 0.01675 | 0.04053 | 0.999203 |  |
| block 02 (authors' 02) ares | 0.01610 | 0.999880 | 0.02639 | 0.999798 | 0.01603 | 0.02010 | 0.01610 | 0.999883 |  |
| block 02 (authors' 02) n2 | 0.04056 | 0.999218 | 0.02710 | 0.999697 | 0.01498 | 0.02109 | 0.03922 | 0.999267 |  |
| block 02 (authors' 02) out | 0.01870 | 0.999826 | 0.02601 | 0.999811 | 0.01402 | 0.01997 | 0.01833 | 0.999835 |  |
| block 03 (authors' 03) n1 | 0.03875 | 0.999259 | 0.01791 | 0.999847 | 0.01545 | 0.02007 | 0.03786 | 0.999292 |  |
| block 03 (authors' 03) ares | 0.01983 | 0.999804 | 0.02296 | 0.999737 | 0.01467 | 0.02005 | 0.01944 | 0.999812 |  |
| block 03 (authors' 03) n2 | 0.03856 | 0.999275 | 0.02821 | 0.999635 | 0.01355 | 0.02085 | 0.03763 | 0.999308 |  |
| block 03 (authors' 03) out | 0.02001 | 0.999800 | 0.02289 | 0.999738 | 0.01431 | 0.02001 | 0.01954 | 0.999810 |  |
| block 04 (authors' 04) n1 | 0.03943 | 0.999230 | 0.01613 | 0.999870 | 0.01613 | 0.02109 | 0.03883 | 0.999253 |  |
| block 04 (authors' 04) ares | 0.02028 | 0.999795 | 0.02246 | 0.999748 | 0.01478 | 0.01996 | 0.01985 | 0.999803 |  |
| block 04 (authors' 04) n2 | 0.03477 | 0.999399 | 0.03370 | 0.999444 | 0.01359 | 0.01962 | 0.03411 | 0.999422 |  |
| block 04 (authors' 04) out | 0.02026 | 0.999795 | 0.02230 | 0.999752 | 0.01506 | 0.01977 | 0.01984 | 0.999803 |  |
| block 05 (authors' 05) n1 | 0.03641 | 0.999337 | 0.01186 | 0.999930 | 0.01695 | 0.02123 | 0.03508 | 0.999385 |  |
| block 05 (authors' 05) ares | 0.02040 | 0.999794 | 0.01591 | 0.999960 | 0.01685 | 0.01965 | 0.02014 | 0.999798 |  |
| block 05 (authors' 05) n2 | 0.03496 | 0.999389 | 0.01512 | 0.999886 | 0.01435 | 0.02052 | 0.03416 | 0.999417 |  |
| block 05 (authors' 05) out | 0.02007 | 0.999801 | 0.01593 | 0.999959 | 0.01686 | 0.01940 | 0.01981 | 0.999804 |  |
| block 06 (authors' 07) n1 | 0.03593 | 0.999354 | 0.01125 | 0.999937 | 0.01700 | 0.02092 | 0.03525 | 0.999378 |  |
| block 06 (authors' 07) ares | 0.01997 | 0.999803 | 0.01592 | 0.999959 | 0.01747 | 0.01936 | 0.01977 | 0.999805 |  |
| block 06 (authors' 07) n2 | 0.03374 | 0.999431 | 0.00889 | 0.999961 | 0.01547 | 0.02073 | 0.03298 | 0.999456 |  |
| block 06 (authors' 07) out | 0.01982 | 0.999806 | 0.01593 | 0.999959 | 0.01772 | 0.01948 | 0.01965 | 0.999807 |  |
| block 07 (authors' 08) n1 | 0.03624 | 0.999344 | 0.01095 | 0.999940 | 0.01798 | 0.02218 | 0.03568 | 0.999364 |  |
| block 07 (authors' 08) ares | 0.01976 | 0.999807 | 0.01593 | 0.999959 | 0.01768 | 0.01954 | 0.01960 | 0.999808 |  |
| block 07 (authors' 08) n2 | 0.03477 | 0.999396 | 0.00997 | 0.999950 | 0.01561 | 0.02101 | 0.03407 | 0.999420 |  |
| block 07 (authors' 08) out | 0.01963 | 0.999810 | 0.01593 | 0.999959 | 0.01742 | 0.01954 | 0.01946 | 0.999811 |  |
| block 08 (authors' 09) n1 | 0.03545 | 0.999373 | 0.01095 | 0.999940 | 0.01808 | 0.02241 | 0.03492 | 0.999392 |  |
| block 08 (authors' 09) ares | 0.01961 | 0.999810 | 0.01594 | 0.999959 | 0.01769 | 0.01954 | 0.01946 | 0.999811 |  |
| block 08 (authors' 09) n2 | 0.03300 | 0.999456 | 0.00957 | 0.999954 | 0.01575 | 0.02049 | 0.03241 | 0.999475 |  |
| block 08 (authors' 09) out | 0.01945 | 0.999813 | 0.01594 | 0.999959 | 0.01798 | 0.01942 | 0.01933 | 0.999813 |  |
| block 09 (authors' 10) n1 | 0.03437 | 0.999412 | 0.01251 | 0.999923 | 0.01869 | 0.02132 | 0.03373 | 0.999433 |  |
| block 09 (authors' 10) ares | 0.01939 | 0.999814 | 0.01593 | 0.999959 | 0.01843 | 0.01951 | 0.01931 | 0.999814 |  |
| block 09 (authors' 10) n2 | 0.03096 | 0.999523 | 0.01011 | 0.999950 | 0.01609 | 0.02019 | 0.03048 | 0.999537 |  |
| block 09 (authors' 10) out | 0.01922 | 0.999817 | 0.01592 | 0.999959 | 0.01804 | 0.01949 | 0.01913 | 0.999817 |  |
| block 10 (authors' 11) n1 | 0.03417 | 0.999419 | 0.01233 | 0.999925 | 0.01974 | 0.02151 | 0.03369 | 0.999435 |  |
| block 10 (authors' 11) ares | 0.01914 | 0.999818 | 0.01591 | 0.999958 | 0.01846 | 0.01951 | 0.01909 | 0.999818 |  |
| block 10 (authors' 11) n2 | 0.03224 | 0.999482 | 0.01298 | 0.999916 | 0.01817 | 0.02112 | 0.03185 | 0.999494 |  |
| block 10 (authors' 11) out | 0.01913 | 0.999818 | 0.01592 | 0.999958 | 0.01848 | 0.01933 | 0.01908 | 0.999818 |  |
| block 11 (authors' 12) n1 | 0.03357 | 0.999440 | 0.00969 | 0.999953 | 0.02020 | 0.02114 | 0.03312 | 0.999454 |  |
| block 11 (authors' 12) ares | 0.01913 | 0.999818 | 0.01579 | 0.999958 | 0.01942 | 0.01946 | 0.01915 | 0.999817 |  |
| block 11 (authors' 12) n2 | 0.03112 | 0.999517 | 0.01155 | 0.999933 | 0.01839 | 0.02021 | 0.03076 | 0.999528 |  |
| block 11 (authors' 12) out | 0.01906 | 0.999819 | 0.01579 | 0.999958 | 0.01959 | 0.01942 | 0.01909 | 0.999818 |  |
| block 12 (authors' 13) n1 | 0.03270 | 0.999469 | 0.01136 | 0.999936 | 0.02138 | 0.02125 | 0.03226 | 0.999483 |  |
| block 12 (authors' 13) ares | 0.01916 | 0.999817 | 0.01579 | 0.999957 | 0.02036 | 0.01958 | 0.01924 | 0.999815 |  |
| block 12 (authors' 13) n2 | 0.03089 | 0.999525 | 0.01165 | 0.999935 | 0.02014 | 0.02018 | 0.03056 | 0.999534 |  |
| block 12 (authors' 13) out | 0.01919 | 0.999816 | 0.01579 | 0.999957 | 0.01790 | 0.01959 | 0.01908 | 0.999818 |  |
| block 13 (authors' 14) n1 | 0.03312 | 0.999455 | 0.01119 | 0.999943 | 0.02317 | 0.02167 | 0.03278 | 0.999465 |  |
| block 13 (authors' 14) ares | 0.01938 | 0.999812 | 0.01553 | 0.999954 | 0.01829 | 0.01982 | 0.01928 | 0.999814 |  |
| block 13 (authors' 14) n2 | 0.03087 | 0.999525 | 0.01534 | 0.999893 | 0.02061 | 0.02046 | 0.03056 | 0.999534 |  |
| block 13 (authors' 14) out | 0.01930 | 0.999814 | 0.01551 | 0.999954 | 0.01913 | 0.01985 | 0.01928 | 0.999815 |  |
| block 14 (authors' 15) n1 | 0.03258 | 0.999473 | 0.01433 | 0.999914 | 0.02445 | 0.02188 | 0.03222 | 0.999484 |  |
| block 14 (authors' 15) ares | 0.01938 | 0.999812 | 0.01555 | 0.999949 | 0.02021 | 0.01995 | 0.01944 | 0.999812 |  |
| block 14 (authors' 15) n2 | 0.03038 | 0.999541 | 0.01755 | 0.999862 | 0.02342 | 0.02091 | 0.03015 | 0.999547 |  |
| block 14 (authors' 15) out | 0.01942 | 0.999811 | 0.01556 | 0.999948 | 0.02049 | 0.02016 | 0.01950 | 0.999811 |  |
| block 15 (authors' 16) n1 | 0.03161 | 0.999505 | 0.01794 | 0.999864 | 0.02777 | 0.02181 | 0.03140 | 0.999510 |  |
| block 15 (authors' 16) ares | 0.01967 | 0.999807 | 0.01558 | 0.999943 | 0.02102 | 0.02039 | 0.01977 | 0.999806 |  |
| block 15 (authors' 16) n2 | 0.03088 | 0.999525 | 0.01606 | 0.999879 | 0.02610 | 0.02129 | 0.03068 | 0.999530 |  |
| block 15 (authors' 16) out | 0.01969 | 0.999806 | 0.01558 | 0.999943 | 0.02207 | 0.02059 | 0.01988 | 0.999804 |  |
| block 16 (authors' 17) n1 | 0.03163 | 0.999502 | 0.01738 | 0.999866 | 0.02897 | 0.02274 | 0.03145 | 0.999507 |  |
| block 16 (authors' 17) ares | 0.01976 | 0.999805 | 0.01536 | 0.999940 | 0.02256 | 0.02065 | 0.01998 | 0.999802 |  |
| block 16 (authors' 17) n2 | 0.03237 | 0.999477 | 0.01271 | 0.999966 | 0.02830 | 0.02188 | 0.03204 | 0.999487 |  |
| block 16 (authors' 17) out | 0.01994 | 0.999801 | 0.01200 | 0.999928 | 0.02292 | 0.02105 | 0.02015 | 0.999798 |  |
| block 17 (authors' 18) n1 | 0.03226 | 0.999481 | 0.01577 | 0.999880 | 0.03166 | 0.02318 | 0.03217 | 0.999483 |  |
| block 17 (authors' 18) ares | 0.02042 | 0.999792 | 0.01063 | 0.999944 | 0.02486 | 0.02125 | 0.02070 | 0.999788 |  |
| block 17 (authors' 18) n2 | 0.03370 | 0.999432 | 0.01900 | 0.999847 | 0.03192 | 0.02304 | 0.03359 | 0.999436 |  |
| block 17 (authors' 18) out | 0.02951 | 0.999567 | 0.01077 | 0.999951 | 0.02531 | 0.02177 | 0.02923 | 0.999577 |  |
| block 18 (authors' 19) n1 | 0.03442 | 0.999408 | 0.01336 | 0.999912 | 0.03371 | 0.02362 | 0.03434 | 0.999410 |  |
| block 18 (authors' 19) ares | 0.02808 | 0.999607 | 0.01105 | 0.999949 | 0.02497 | 0.02153 | 0.02788 | 0.999614 |  |
| block 18 (authors' 19) n2 | 0.03587 | 0.999357 | 0.01563 | 0.999880 | 0.03367 | 0.02438 | 0.03574 | 0.999361 |  |
| block 18 (authors' 19) out | 0.02920 | 0.999574 | 0.01087 | 0.999952 | 0.02452 | 0.02229 | 0.02893 | 0.999582 |  |
| block 19 (authors' 20) n1 | 0.03763 | 0.999293 | 0.01392 | 0.999907 | 0.03640 | 0.02577 | 0.03751 | 0.999297 |  |
| block 19 (authors' 20) ares | 0.02676 | 0.999643 | 0.01115 | 0.999949 | 0.02399 | 0.02121 | 0.02660 | 0.999647 |  |
| block 19 (authors' 20) n2 | 0.03822 | 0.999275 | 0.01727 | 0.999851 | 0.03409 | 0.02535 | 0.03804 | 0.999281 |  |
| block 19 (authors' 20) out | 0.02799 | 0.999611 | 0.01068 | 0.999952 | 0.02274 | 0.02247 | 0.02773 | 0.999617 |  |
| block 20 (authors' 23) n1 | 0.03921 | 0.999245 | 0.01385 | 0.999905 | 0.03499 | 0.02559 | 0.03902 | 0.999251 |  |
| block 20 (authors' 23) ares | 0.02955 | 0.999566 | 0.01177 | 0.999946 | 0.02199 | 0.02231 | 0.02919 | 0.999578 |  |
| block 20 (authors' 23) n2 | 0.04045 | 0.999182 | 0.01588 | 0.999874 | 0.03567 | 0.02611 | 0.04022 | 0.999191 |  |
| block 20 (authors' 23) out | 0.03136 | 0.999509 | 0.01301 | 0.999940 | 0.02161 | 0.02377 | 0.03088 | 0.999525 |  |
| block 21 (authors' 24) n1 | 0.04059 | 0.999178 | 0.01478 | 0.999892 | 0.03559 | 0.02654 | 0.04038 | 0.999186 |  |
| block 21 (authors' 24) ares | 0.03142 | 0.999509 | 0.01355 | 0.999936 | 0.02278 | 0.02391 | 0.03100 | 0.999523 |  |
| block 21 (authors' 24) n2 | 0.04390 | 0.999037 | 0.01836 | 0.999846 | 0.03834 | 0.02775 | 0.04364 | 0.999048 |  |
| block 21 (authors' 24) out | 0.03313 | 0.999451 | 0.01395 | 0.999932 | 0.02236 | 0.02517 | 0.03262 | 0.999468 |  |
| block 22 (authors' 25) n1 | 0.04517 | 0.998986 | 0.01543 | 0.999887 | 0.04202 | 0.02763 | 0.04503 | 0.998991 |  |
| block 22 (authors' 25) ares | 0.03058 | 0.999532 | 0.01423 | 0.999930 | 0.02199 | 0.02410 | 0.03023 | 0.999543 |  |
| block 22 (authors' 25) n2 | 0.05006 | 0.998752 | 0.02062 | 0.999815 | 0.04382 | 0.02962 | 0.04975 | 0.998767 |  |
| block 22 (authors' 25) out | 0.03686 | 0.999320 | 0.01419 | 0.999930 | 0.02335 | 0.02810 | 0.03626 | 0.999343 |  |
| block 23 (authors' 26) n1 | 0.05071 | 0.998733 | 0.01705 | 0.999868 | 0.05129 | 0.02896 | 0.05069 | 0.998732 |  |
| block 23 (authors' 26) ares | 0.03001 | 0.999555 | 0.01488 | 0.999920 | 0.02261 | 0.02123 | 0.02974 | 0.999564 |  |
| block 23 (authors' 26) n2 | 0.05484 | 0.998496 | 0.02381 | 0.999741 | 0.05307 | 0.03152 | 0.05471 | 0.998503 |  |
| block 23 (authors' 26) out | 0.04015 | 0.999194 | 0.01498 | 0.999919 | 0.02810 | 0.02697 | 0.03962 | 0.999215 |  |
| block 24 (authors' 27) n1 | 0.04874 | 0.998821 | 0.02088 | 0.999801 | 0.05859 | 0.02888 | 0.04901 | 0.998807 |  |
| block 24 (authors' 27) ares | 0.03293 | 0.999458 | 0.01593 | 0.999904 | 0.02677 | 0.02190 | 0.03272 | 0.999465 |  |
| block 24 (authors' 27) n2 | 0.05911 | 0.998265 | 0.02787 | 0.999664 | 0.06118 | 0.03195 | 0.05914 | 0.998263 |  |
| block 24 (authors' 27) out | 0.05090 | 0.998704 | 0.01602 | 0.999903 | 0.03392 | 0.03338 | 0.05033 | 0.998733 |  |
| block 25 (authors' 28) n1 | 0.06028 | 0.998234 | 0.02426 | 0.999736 | 0.06829 | 0.03121 | 0.06055 | 0.998215 |  |
| block 25 (authors' 28) ares | 0.03849 | 0.999267 | 0.01612 | 0.999897 | 0.03409 | 0.02167 | 0.03835 | 0.999272 |  |
| block 25 (authors' 28) n2 | 0.06714 | 0.997753 | 0.02948 | 0.999613 | 0.07214 | 0.03382 | 0.06728 | 0.997743 |  |
| block 25 (authors' 28) out | 0.05957 | 0.998226 | 0.01680 | 0.999884 | 0.04955 | 0.03560 | 0.05919 | 0.998249 |  |
| block 26 (authors' 29) n1 | 0.07130 | 0.997492 | 0.02860 | 0.999624 | 0.08554 | 0.03564 | 0.07181 | 0.997455 |  |
| block 26 (authors' 29) ares | 0.04660 | 0.998914 | 0.01678 | 0.999881 | 0.04925 | 0.02555 | 0.04665 | 0.998912 |  |
| block 26 (authors' 29) n2 | 0.08593 | 0.996337 | 0.03608 | 0.999364 | 0.09808 | 0.04157 | 0.08641 | 0.996296 |  |
| block 26 (authors' 29) out | 0.07325 | 0.997313 | 0.01728 | 0.999870 | 0.07644 | 0.04245 | 0.07332 | 0.997308 |  |
| block 27 (authors' 30) n1 | 0.09318 | 0.995756 | 0.03373 | 0.999449 | 0.12433 | 0.04380 | 0.09440 | 0.995643 |  |
| block 27 (authors' 30) ares | 0.06172 | 0.998095 | 0.01966 | 0.999830 | 0.07929 | 0.03055 | 0.06237 | 0.998055 |  |
| block 27 (authors' 30) n2 | 0.11192 | 0.993783 | 0.04896 | 0.998817 | 0.13475 | 0.05215 | 0.11295 | 0.993668 |  |
| block 27 (authors' 30) out | 0.10208 | 0.994800 | 0.02270 | 0.999768 | 0.10802 | 0.05315 | 0.10229 | 0.994780 |  |
| block 28 (authors' 31) n1 | 0.12190 | 0.992652 | 0.05190 | 0.998664 | 0.17526 | 0.05447 | 0.12408 | 0.992386 |  |
| block 28 (authors' 31) ares | 0.08298 | 0.996558 | 0.02685 | 0.999667 | 0.10623 | 0.03856 | 0.08395 | 0.996478 |  |
| block 28 (authors' 31) n2 | 0.14247 | 0.989916 | 0.06200 | 0.998089 | 0.17912 | 0.06516 | 0.14412 | 0.989683 |  |
| block 28 (authors' 31) out | 0.13247 | 0.991258 | 0.03755 | 0.999320 | 0.15618 | 0.06474 | 0.13358 | 0.991115 |  |
| block 29 (authors' 32) n1 | 0.15628 | 0.987879 | 0.06933 | 0.997604 | 0.23348 | 0.06905 | 0.15950 | 0.987372 |  |
| block 29 (authors' 32) ares | 0.10464 | 0.994542 | 0.05067 | 0.998739 | 0.15248 | 0.04361 | 0.10679 | 0.994315 |  |
| block 29 (authors' 32) n2 | 0.17669 | 0.984428 | 0.10140 | 0.994846 | 0.23940 | 0.07835 | 0.17987 | 0.983865 |  |
| block 29 (authors' 32) out | 0.17083 | 0.985432 | 0.07737 | 0.997021 | 0.22667 | 0.07493 | 0.17379 | 0.984927 |  |
| block 30 (authors' 33) n1 | 0.19297 | 0.981495 | 0.12657 | 0.991958 | 0.30711 | 0.07994 | 0.19807 | 0.980503 |  |
| block 30 (authors' 33) ares | 0.13050 | 0.991500 | 0.07852 | 0.996925 | 0.20169 | 0.05239 | 0.13402 | 0.991035 |  |
| block 30 (authors' 33) n2 | 0.21644 | 0.976660 | 0.14349 | 0.989677 | 0.30500 | 0.09561 | 0.22121 | 0.975621 |  |
| block 30 (authors' 33) out | 0.20741 | 0.978566 | 0.11600 | 0.993294 | 0.28537 | 0.08800 | 0.21192 | 0.977630 |  |
| block 31 (authors' 34) n1 | 0.23880 | 0.971638 | 0.17233 | 0.985117 | 0.38259 | 0.10008 | 0.24562 | 0.969992 |  |
| block 31 (authors' 34) ares | 0.15410 | 0.988143 | 0.10239 | 0.994789 | 0.23557 | 0.05898 | 0.15850 | 0.987457 |  |
| block 31 (authors' 34) n2 | 0.24966 | 0.968971 | 0.18101 | 0.983580 | 0.34833 | 0.10778 | 0.25493 | 0.967648 |  |
| block 31 (authors' 34) out | 0.24296 | 0.970587 | 0.13562 | 0.990854 | 0.32617 | 0.09773 | 0.24791 | 0.969387 |  |
| block 32 (authors' 35) n1 | 0.26904 | 0.964003 | 0.19550 | 0.980824 | 0.42993 | 0.10909 | 0.27628 | 0.962036 |  |
| block 32 (authors' 35) ares | 0.17231 | 0.985186 | 0.13363 | 0.991089 | 0.25579 | 0.06471 | 0.17672 | 0.984419 |  |
| block 32 (authors' 35) n2 | 0.26848 | 0.964091 | 0.21576 | 0.976699 | 0.37387 | 0.10889 | 0.27415 | 0.962559 |  |
| block 32 (authors' 35) out | 0.26565 | 0.964810 | 0.17043 | 0.985514 | 0.35012 | 0.09813 | 0.27077 | 0.963452 |  |
| block 33 (authors' 36) n1 | 0.29040 | 0.958006 | 0.22635 | 0.974348 | 0.46116 | 0.11160 | 0.29832 | 0.955682 |  |
| block 33 (authors' 36) ares | 0.19735 | 0.980487 | 0.15550 | 0.987931 | 0.28716 | 0.07147 | 0.20218 | 0.979523 |  |
| block 33 (authors' 36) n2 | 0.29470 | 0.956758 | 0.24693 | 0.969455 | 0.40630 | 0.10963 | 0.30088 | 0.954926 |  |
| block 33 (authors' 36) out | 0.25306 | 0.967995 | 0.17958 | 0.983900 | 0.36604 | 0.10269 | 0.25828 | 0.966672 |  |
| block 34 (authors' 37) n1 | 0.32357 | 0.947946 | 0.24163 | 0.970783 | 0.51593 | 0.11949 | 0.33215 | 0.945147 |  |
| block 34 (authors' 37) ares | 0.20830 | 0.978318 | 0.16473 | 0.986508 | 0.31065 | 0.07610 | 0.21292 | 0.977351 |  |
| block 34 (authors' 37) n2 | 0.31646 | 0.950060 | 0.26191 | 0.965592 | 0.44037 | 0.10950 | 0.32338 | 0.947845 |  |
| block 34 (authors' 37) out | 0.27595 | 0.961968 | 0.21836 | 0.976098 | 0.39231 | 0.10682 | 0.28175 | 0.960358 |  |
| block 35 (authors' 38) n1 | 0.33386 | 0.944514 | 0.26110 | 0.966053 | 0.56849 | 0.11906 | 0.34317 | 0.941379 |  |
| block 35 (authors' 38) ares | 0.23953 | 0.971341 | 0.17678 | 0.984370 | 0.35612 | 0.09012 | 0.24496 | 0.970028 |  |
| block 35 (authors' 38) n2 | 0.37599 | 0.929390 | 0.27301 | 0.962773 | 0.50362 | 0.12648 | 0.38292 | 0.926768 |  |
| block 35 (authors' 38) out | 0.31432 | 0.950645 | 0.21422 | 0.977133 | 0.44631 | 0.12987 | 0.32111 | 0.948507 |  |
| block 36 (authors' 39) n1 | 0.40827 | 0.917049 | 0.28447 | 0.959553 | 0.62302 | 0.14305 | 0.41716 | 0.913396 |  |
| block 36 (authors' 39) ares | 0.27478 | 0.962406 | 0.19997 | 0.980045 | 0.40961 | 0.10434 | 0.28136 | 0.960590 |  |
| block 36 (authors' 39) n2 | 0.41939 | 0.912030 | 0.29204 | 0.957342 | 0.53997 | 0.14751 | 0.42580 | 0.909318 |  |
| block 36 (authors' 39) out | 0.34500 | 0.940606 | 0.24812 | 0.969285 | 1.03631 | 0.14074 | 0.68250 | 0.767899 |  |
| block 37 (authors' 40) n1 | 0.44830 | 0.900127 | 0.29930 | 0.955209 | 0.66405 | 0.15744 | 0.45684 | 0.896271 |  |
| block 37 (authors' 40) ares | 0.30802 | 0.952665 | 0.19763 | 0.980566 | 1.01501 | 0.11778 | 0.58206 | 0.831113 |  |
| block 37 (authors' 40) n2 | 0.45779 | 0.895527 | 0.29606 | 0.956186 | 0.59879 | 0.16432 | 0.46508 | 0.892153 |  |
| block 37 (authors' 40) out | 0.37846 | 0.928470 | 0.23843 | 0.971735 | 1.02720 | 0.15099 | 0.67240 | 0.774526 |  |
| block 38 (authors' 41) n1 | 0.46826 | 0.891157 | 0.29485 | 0.956584 | 0.69941 | 0.16821 | 0.47673 | 0.887172 |  |
| block 38 (authors' 41) ares | 0.32934 | 0.945913 | 0.19193 | 0.981658 | 1.00317 | 0.12529 | 0.57635 | 0.834560 |  |
| block 38 (authors' 41) n2 | 0.46719 | 0.891397 | 0.29849 | 0.955524 | 0.61580 | 0.17151 | 0.47451 | 0.887946 |  |
| block 38 (authors' 41) out | 0.39236 | 0.923346 | 0.22665 | 0.974336 | 1.02207 | 0.15377 | 0.66051 | 0.783076 |  |
| block 39 (authors' 42) n1 | 0.48831 | 0.881451 | 0.29357 | 0.957037 | 0.71925 | 0.17596 | 0.49656 | 0.877413 |  |
| block 39 (authors' 42) ares | 0.34110 | 0.942130 | 0.18272 | 0.983390 | 0.99005 | 0.12671 | 0.57319 | 0.836801 |  |
| block 39 (authors' 42) n2 | 0.44682 | 0.900507 | 0.29128 | 0.957544 | 0.62881 | 0.16461 | 0.45548 | 0.896611 |  |
| block 39 (authors' 42) out | 0.39616 | 0.921875 | 0.21465 | 0.977032 | 1.01746 | 0.14098 | 0.66921 | 0.777598 |  |
| block 40 (authors' 43) n1 | 0.44105 | 0.902968 | 0.28627 | 0.959054 | 0.72386 | 0.15816 | 0.45123 | 0.898440 |  |
| block 40 (authors' 43) ares | 0.33018 | 0.945705 | 0.17772 | 0.984280 | 0.98649 | 0.12172 | 0.55503 | 0.846837 |  |
| block 40 (authors' 43) n2 | 0.38201 | 0.926844 | 0.29279 | 0.957114 | 0.61104 | 0.13947 | 0.39316 | 0.922518 |  |
| block 40 (authors' 43) out | 0.38894 | 0.924264 | 0.25723 | 0.967015 | 1.00118 | 0.12764 | 0.65295 | 0.787408 |  |
| block 41 (authors' 44) n1 | 0.39496 | 0.922177 | 0.28821 | 0.958497 | 0.72524 | 0.14395 | 0.40676 | 0.917459 |  |
| block 41 (authors' 44) ares | 0.30584 | 0.953146 | 0.18275 | 0.983322 | 0.96178 | 0.11172 | 0.51726 | 0.866310 |  |
| block 41 (authors' 44) n2 | 0.32457 | 0.947181 | 0.29077 | 0.957686 | 0.58650 | 0.12563 | 0.33815 | 0.942677 |  |
| block 41 (authors' 44) out | 0.33376 | 0.944155 | 0.22265 | 0.975396 | 0.95407 | 0.11407 | 0.56240 | 0.842001 |  |
| block 42 (authors' 45) n1 | 0.33741 | 0.943101 | 0.28281 | 0.959781 | 0.71133 | 0.12838 | 0.35075 | 0.938518 |  |
| block 42 (authors' 45) ares | 0.29953 | 0.955016 | 0.17825 | 0.984128 | 0.93207 | 0.11936 | 0.48448 | 0.882624 |  |
| block 42 (authors' 45) n2 | 0.29660 | 0.955874 | 0.27418 | 0.962259 | 0.61645 | 0.12537 | 0.31352 | 0.950701 |  |
| block 42 (authors' 45) out | 0.30949 | 0.951994 | 0.19902 | 0.980252 | 0.79677 | 0.12302 | 0.47417 | 0.887751 |  |
| block 43 (authors' 46) n1 | 0.31005 | 0.952032 | 0.28384 | 0.959571 | 0.73175 | 0.13987 | 0.32571 | 0.947068 |  |
| block 43 (authors' 46) ares | 0.29160 | 0.957365 | 0.16528 | 0.986353 | 0.78898 | 0.12169 | 0.43782 | 0.904214 |  |
| block 43 (authors' 46) n2 | 0.28887 | 0.958214 | 0.24694 | 0.969442 | 0.64038 | 0.12775 | 0.30577 | 0.953188 |  |
| block 43 (authors' 46) out | 0.30299 | 0.954081 | 0.17938 | 0.983869 | 0.78718 | 0.12508 | 0.43887 | 0.903954 |  |
| block 44 (authors' 47) n1 | 0.31606 | 0.950170 | 0.26017 | 0.966154 | 0.73232 | 0.14552 | 0.33067 | 0.945465 |  |
| block 44 (authors' 47) ares | 0.28829 | 0.958394 | 0.16459 | 0.986441 | 0.78534 | 0.12695 | 0.40918 | 0.916425 |  |
| block 44 (authors' 47) n2 | 0.27870 | 0.961081 | 0.22477 | 0.974706 | 0.60769 | 0.12655 | 0.29465 | 0.956508 |  |
| block 44 (authors' 47) out | 0.28950 | 0.958008 | 0.19623 | 0.980724 | 0.77710 | 0.12855 | 0.39797 | 0.920854 |  |
| block 45 (authors' 48) n1 | 0.30659 | 0.953117 | 0.24728 | 0.969377 | 0.72780 | 0.14743 | 0.32293 | 0.947997 |  |
| block 45 (authors' 48) ares | 0.27284 | 0.962693 | 0.13350 | 0.991090 | 0.75589 | 0.13133 | 0.35483 | 0.937028 |  |
| block 45 (authors' 48) n2 | 0.26393 | 0.965144 | 0.17311 | 0.985034 | 0.58844 | 0.13025 | 0.28051 | 0.960635 |  |
| block 45 (authors' 48) out | 0.25665 | 0.966865 | 0.12824 | 0.991773 | 0.72538 | 0.11816 | 0.31534 | 0.950044 |  |
| block 46 (authors' 49) n1 | 0.27970 | 0.961130 | 0.16795 | 0.985923 | 0.67136 | 0.13715 | 0.29682 | 0.956226 |  |
| block 46 (authors' 49) ares | 0.23772 | 0.971551 | 0.10760 | 0.994198 | 0.70008 | 0.12747 | 0.28050 | 0.960423 |  |
| block 46 (authors' 49) n2 | 0.26578 | 0.964877 | 0.16622 | 0.986241 | 0.55634 | 0.14044 | 0.28190 | 0.960453 |  |
| block 46 (authors' 49) out | 0.20055 | 0.979945 | 0.07277 | 0.997351 | 0.60915 | 0.12238 | 0.23737 | 0.971918 |  |
| v.pt vs forward00 v (final output) | 0.09601 | 0.995414 | - | - | - | - | 0.09601 | 0.995414 | CPU's 1008 condition rows left out; first 32256 device rows (target rows only) |
| va.pt vs forward00 va (final output) | - | - | 0.06129 | 0.998130 | - | - | 0.06129 | 0.998130 | first 356 device rows (target rows only) |

<!-- t1609 bf16 curve: begin -->
## The authors' bf16 forward 0 beside the device (task 1609)

Same forward, same inputs, the authors' code in bf16 on host CPUs (f201, torch 2.14.0+cpu), a dump per block; each against the float32 run, like the device rows above. The per-block bf16 dump is on f201: `/home/smarton/fasth3-f201/t1609/bf16` (47 block files).

| device block (authors') | device video relL2 | bf16 video relL2 | device ÷ bf16 | device audio relL2 | bf16 audio relL2 | device all relL2 | bf16 all relL2 |
|---|---|---|---|---|---|---|---|
| 0 (0) | 0.02142 | 0.00673 | 3.18 | 0.01925 | 0.00350 | 0.01973 | 0.00777 |
| 1 (1) | 0.01508 | 0.00543 | 2.78 | 0.01677 | 0.00332 | 0.01514 | 0.00545 |
| 2 (2) | 0.01870 | 0.00579 | 3.23 | 0.02601 | 0.00652 | 0.01833 | 0.00571 |
| 3 (3) | 0.02001 | 0.00603 | 3.32 | 0.02289 | 0.00581 | 0.01954 | 0.00593 |
| 4 (4) | 0.02026 | 0.00603 | 3.36 | 0.02230 | 0.00587 | 0.01984 | 0.00596 |
| 5 (5) | 0.02007 | 0.00608 | 3.30 | 0.01593 | 0.00424 | 0.01981 | 0.00605 |
| 6 (7) | 0.01982 | 0.00621 | 3.19 | 0.01593 | 0.00428 | 0.01965 | 0.00621 |
| 7 (8) | 0.01963 | 0.00640 | 3.07 | 0.01593 | 0.00433 | 0.01946 | 0.00637 |
| 8 (9) | 0.01945 | 0.00656 | 2.97 | 0.01594 | 0.00438 | 0.01933 | 0.00655 |
| 9 (10) | 0.01922 | 0.00674 | 2.85 | 0.01592 | 0.00440 | 0.01913 | 0.00673 |
| 10 (11) | 0.01913 | 0.00692 | 2.77 | 0.01592 | 0.00445 | 0.01908 | 0.00688 |
| 11 (12) | 0.01906 | 0.00716 | 2.66 | 0.01579 | 0.00448 | 0.01909 | 0.00715 |
| 12 (13) | 0.01919 | 0.00731 | 2.63 | 0.01579 | 0.00453 | 0.01908 | 0.00724 |
| 13 (14) | 0.01930 | 0.00753 | 2.56 | 0.01551 | 0.00455 | 0.01928 | 0.00748 |
| 14 (15) | 0.01942 | 0.00775 | 2.51 | 0.01556 | 0.00469 | 0.01950 | 0.00777 |
| 15 (16) | 0.01969 | 0.00799 | 2.46 | 0.01558 | 0.00487 | 0.01988 | 0.00807 |
| 16 (17) | 0.01994 | 0.00816 | 2.44 | 0.01200 | 0.00438 | 0.02015 | 0.00835 |
| 17 (18) | 0.02951 | 0.01056 | 2.79 | 0.01077 | 0.00395 | 0.02923 | 0.01052 |
| 18 (19) | 0.02920 | 0.01020 | 2.86 | 0.01087 | 0.00411 | 0.02893 | 0.01022 |
| 19 (20) | 0.02799 | 0.00957 | 2.93 | 0.01068 | 0.00425 | 0.02773 | 0.00963 |
| 20 (23) | 0.03136 | 0.01122 | 2.80 | 0.01301 | 0.00470 | 0.03088 | 0.01127 |
| 21 (24) | 0.03313 | 0.01155 | 2.87 | 0.01395 | 0.00530 | 0.03262 | 0.01155 |
| 22 (25) | 0.03686 | 0.01208 | 3.05 | 0.01419 | 0.00566 | 0.03626 | 0.01203 |
| 23 (26) | 0.04015 | 0.01392 | 2.88 | 0.01498 | 0.00593 | 0.03962 | 0.01395 |
| 24 (27) | 0.05090 | 0.01504 | 3.39 | 0.01602 | 0.00627 | 0.05033 | 0.01509 |
| 25 (28) | 0.05957 | 0.01735 | 3.43 | 0.01680 | 0.00684 | 0.05919 | 0.01759 |
| 26 (29) | 0.07325 | 0.02101 | 3.49 | 0.01728 | 0.00708 | 0.07332 | 0.02173 |
| 27 (30) | 0.10208 | 0.02978 | 3.43 | 0.02270 | 0.00801 | 0.10229 | 0.03103 |
| 28 (31) | 0.13247 | 0.03954 | 3.35 | 0.03755 | 0.01243 | 0.13358 | 0.04180 |
| 29 (32) | 0.17083 | 0.05376 | 3.18 | 0.07737 | 0.02866 | 0.17379 | 0.05809 |
| 30 (33) | 0.20741 | 0.06899 | 3.01 | 0.11600 | 0.03886 | 0.21192 | 0.07560 |
| 31 (34) | 0.24296 | 0.08491 | 2.86 | 0.13562 | 0.04537 | 0.24791 | 0.09301 |
| 32 (35) | 0.26565 | 0.09783 | 2.72 | 0.17043 | 0.05650 | 0.27077 | 0.10718 |
| 33 (36) | 0.25306 | 0.09136 | 2.77 | 0.17958 | 0.05953 | 0.25828 | 0.10089 |
| 34 (37) | 0.27595 | 0.10728 | 2.57 | 0.21836 | 0.07367 | 0.28175 | 0.11835 |
| 35 (38) | 0.31432 | 0.13015 | 2.42 | 0.21422 | 0.07612 | 0.32111 | 0.14323 |
| 36 (39) | 0.34500 | 0.15017 | 2.30 | 0.24812 | 0.09142 | 0.68250 | 0.31559 |
| 37 (40) | 0.37846 | 0.17304 | 2.19 | 0.23843 | 0.09231 | 0.67240 | 0.31519 |
| 38 (41) | 0.39236 | 0.18493 | 2.12 | 0.22665 | 0.09304 | 0.66051 | 0.31196 |
| 39 (42) | 0.39616 | 0.19079 | 2.08 | 0.21465 | 0.09094 | 0.66921 | 0.31895 |
| 40 (43) | 0.38894 | 0.19234 | 2.02 | 0.25723 | 0.10991 | 0.65295 | 0.31513 |
| 41 (44) | 0.33376 | 0.16571 | 2.01 | 0.22265 | 0.09650 | 0.56240 | 0.27564 |
| 42 (45) | 0.30949 | 0.15253 | 2.03 | 0.19902 | 0.08755 | 0.47417 | 0.23523 |
| 43 (46) | 0.30299 | 0.14617 | 2.07 | 0.17938 | 0.07981 | 0.43887 | 0.21741 |
| 44 (47) | 0.28950 | 0.13621 | 2.13 | 0.19623 | 0.08755 | 0.39797 | 0.19601 |
| 45 (48) | 0.25665 | 0.11471 | 2.24 | 0.12824 | 0.05823 | 0.31534 | 0.15149 |
| 46 (49) | 0.20055 | 0.08930 | 2.25 | 0.07277 | 0.03450 | 0.23737 | 0.11457 |

Final output against the float32 run: velocity: device 0.09601 (video rows), the bf16 run 0.04155 (whole tensor; task 1517's bf16 run of blx04: 0.04155); audio: device 0.06129, the bf16 run 0.02571.
<!-- t1609 bf16 curve: end -->

## Verdict

- Rule: a block 'jumps' when its video relative L2 is at least 2x the previous block's AND at least 0.01 above it (previous of block 0 = hidden-in).
- Video relL2 per device block, with its growth factor over the block before: 00: 0.02142 (x3.68), 01: 0.01508 (x0.70), 02: 0.01870 (x1.24), 03: 0.02001 (x1.07), 04: 0.02026 (x1.01), 05: 0.02007 (x0.99), 06: 0.01982 (x0.99), 07: 0.01963 (x0.99), 08: 0.01945 (x0.99), 09: 0.01922 (x0.99), 10: 0.01913 (x1.00), 11: 0.01906 (x1.00), 12: 0.01919 (x1.01), 13: 0.01930 (x1.01), 14: 0.01942 (x1.01), 15: 0.01969 (x1.01), 16: 0.01994 (x1.01), 17: 0.02951 (x1.48), 18: 0.02920 (x0.99), 19: 0.02799 (x0.96), 20: 0.03136 (x1.12), 21: 0.03313 (x1.06), 22: 0.03686 (x1.11), 23: 0.04015 (x1.09), 24: 0.05090 (x1.27), 25: 0.05957 (x1.17), 26: 0.07325 (x1.23), 27: 0.10208 (x1.39), 28: 0.13247 (x1.30), 29: 0.17083 (x1.29), 30: 0.20741 (x1.21), 31: 0.24296 (x1.17), 32: 0.26565 (x1.09), 33: 0.25306 (x0.95), 34: 0.27595 (x1.09), 35: 0.31432 (x1.14), 36: 0.34500 (x1.10), 37: 0.37846 (x1.10), 38: 0.39236 (x1.04), 39: 0.39616 (x1.01), 40: 0.38894 (x0.98), 41: 0.33376 (x0.86), 42: 0.30949 (x0.93), 43: 0.30299 (x0.98), 44: 0.28950 (x0.96), 45: 0.25665 (x0.89), 46: 0.20055 (x0.78)
- **First jump: device block 00 (authors' block 00)**: video relL2 0.02142, x3.68 over hidden-in.
- Video relL2: at entry 0.00581, after block 00 0.02142, after the last compared block (46) 0.20055.
- Audio relL2: at entry 0.00477, after block 00 0.01925, after block 46 0.07277.
- Inside block 00 (video relL2): in 0.00581 -> n1 0.00652 -> ares 0.01786 -> n2 0.01581 -> out 0.02142; largest step up at **ares** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 02 (video relL2): in 0.01508 -> n1 0.04171 -> ares 0.01610 -> n2 0.04056 -> out 0.01870; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 03 (video relL2): in 0.01870 -> n1 0.03875 -> ares 0.01983 -> n2 0.03856 -> out 0.02001; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 04 (video relL2): in 0.02001 -> n1 0.03943 -> ares 0.02028 -> n2 0.03477 -> out 0.02026; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 05 (video relL2): in 0.02026 -> n1 0.03641 -> ares 0.02040 -> n2 0.03496 -> out 0.02007; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 06 (video relL2): in 0.02007 -> n1 0.03593 -> ares 0.01997 -> n2 0.03374 -> out 0.01982; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 07 (video relL2): in 0.01982 -> n1 0.03624 -> ares 0.01976 -> n2 0.03477 -> out 0.01963; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 08 (video relL2): in 0.01963 -> n1 0.03545 -> ares 0.01961 -> n2 0.03300 -> out 0.01945; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 09 (video relL2): in 0.01945 -> n1 0.03437 -> ares 0.01939 -> n2 0.03096 -> out 0.01922; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 10 (video relL2): in 0.01922 -> n1 0.03417 -> ares 0.01914 -> n2 0.03224 -> out 0.01913; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 11 (video relL2): in 0.01913 -> n1 0.03357 -> ares 0.01913 -> n2 0.03112 -> out 0.01906; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 12 (video relL2): in 0.01906 -> n1 0.03270 -> ares 0.01916 -> n2 0.03089 -> out 0.01919; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 13 (video relL2): in 0.01919 -> n1 0.03312 -> ares 0.01938 -> n2 0.03087 -> out 0.01930; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 14 (video relL2): in 0.01930 -> n1 0.03258 -> ares 0.01938 -> n2 0.03038 -> out 0.01942; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 15 (video relL2): in 0.01942 -> n1 0.03161 -> ares 0.01967 -> n2 0.03088 -> out 0.01969; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 16 (video relL2): in 0.01969 -> n1 0.03163 -> ares 0.01976 -> n2 0.03237 -> out 0.01994; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 17 (video relL2): in 0.01994 -> n1 0.03226 -> ares 0.02042 -> n2 0.03370 -> out 0.02951; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 18 (video relL2): in 0.02951 -> n1 0.03442 -> ares 0.02808 -> n2 0.03587 -> out 0.02920; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 19 (video relL2): in 0.02920 -> n1 0.03763 -> ares 0.02676 -> n2 0.03822 -> out 0.02799; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 20 (video relL2): in 0.02799 -> n1 0.03921 -> ares 0.02955 -> n2 0.04045 -> out 0.03136; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 21 (video relL2): in 0.03136 -> n1 0.04059 -> ares 0.03142 -> n2 0.04390 -> out 0.03313; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 22 (video relL2): in 0.03313 -> n1 0.04517 -> ares 0.03058 -> n2 0.05006 -> out 0.03686; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 23 (video relL2): in 0.03686 -> n1 0.05071 -> ares 0.03001 -> n2 0.05484 -> out 0.04015; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 24 (video relL2): in 0.04015 -> n1 0.04874 -> ares 0.03293 -> n2 0.05911 -> out 0.05090; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 25 (video relL2): in 0.05090 -> n1 0.06028 -> ares 0.03849 -> n2 0.06714 -> out 0.05957; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 26 (video relL2): in 0.05957 -> n1 0.07130 -> ares 0.04660 -> n2 0.08593 -> out 0.07325; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 27 (video relL2): in 0.07325 -> n1 0.09318 -> ares 0.06172 -> n2 0.11192 -> out 0.10208; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 28 (video relL2): in 0.10208 -> n1 0.12190 -> ares 0.08298 -> n2 0.14247 -> out 0.13247; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 29 (video relL2): in 0.13247 -> n1 0.15628 -> ares 0.10464 -> n2 0.17669 -> out 0.17083; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 30 (video relL2): in 0.17083 -> n1 0.19297 -> ares 0.13050 -> n2 0.21644 -> out 0.20741; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 31 (video relL2): in 0.20741 -> n1 0.23880 -> ares 0.15410 -> n2 0.24966 -> out 0.24296; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 32 (video relL2): in 0.24296 -> n1 0.26904 -> ares 0.17231 -> n2 0.26848 -> out 0.26565; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 33 (video relL2): in 0.26565 -> n1 0.29040 -> ares 0.19735 -> n2 0.29470 -> out 0.25306; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 34 (video relL2): in 0.25306 -> n1 0.32357 -> ares 0.20830 -> n2 0.31646 -> out 0.27595; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 35 (video relL2): in 0.27595 -> n1 0.33386 -> ares 0.23953 -> n2 0.37599 -> out 0.31432; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 36 (video relL2): in 0.31432 -> n1 0.40827 -> ares 0.27478 -> n2 0.41939 -> out 0.34500; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 37 (video relL2): in 0.34500 -> n1 0.44830 -> ares 0.30802 -> n2 0.45779 -> out 0.37846; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 38 (video relL2): in 0.37846 -> n1 0.46826 -> ares 0.32934 -> n2 0.46719 -> out 0.39236; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 39 (video relL2): in 0.39236 -> n1 0.48831 -> ares 0.34110 -> n2 0.44682 -> out 0.39616; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 40 (video relL2): in 0.39616 -> n1 0.44105 -> ares 0.33018 -> n2 0.38201 -> out 0.38894; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 41 (video relL2): in 0.38894 -> n1 0.39496 -> ares 0.30584 -> n2 0.32457 -> out 0.33376; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 42 (video relL2): in 0.33376 -> n1 0.33741 -> ares 0.29953 -> n2 0.29660 -> out 0.30949; largest step up at **out** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 43 (video relL2): in 0.30949 -> n1 0.31005 -> ares 0.29160 -> n2 0.28887 -> out 0.30299; largest step up at **out** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 44 (video relL2): in 0.30299 -> n1 0.31606 -> ares 0.28829 -> n2 0.27870 -> out 0.28950; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 45 (video relL2): in 0.28950 -> n1 0.30659 -> ares 0.27284 -> n2 0.26393 -> out 0.25665; largest step up at **n1** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Inside block 46 (video relL2): in 0.25665 -> n1 0.27970 -> ares 0.23772 -> n2 0.26578 -> out 0.20055; largest step up at **n2** (n1 = attention input, ares = after attention and its residual, n2 = feed-forward input, out = block output).
- Final v against the CPU's: relL2 0.09601, PCC 0.995414.
- Final va against the CPU's: relL2 0.06129, PCC 0.998130.
