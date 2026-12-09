# t1577: device against CPU, per block (forward 0)

- CPU dump: `/home/smarton/fasth3/data/t1577/f32-f0/blocks`; device dump: `/home/smarton/fasth3/data/t1608/dev/flashofp32refp/blocks`
- Complete run on both sides.
- Block outputs present: device 0-46 (47); CPU, authors' numbers, 0-5, 7-20, 23-49 (47); compared: device 0-46 (47)
- Block numbers: device block i = authors' block kept[i]; the authors' run drops blocks [6, 21, 22]
- Rows: 34892 logical = 1272 text + 1008 condition video + 356 audio + 32256 video targets (video target count from entry.assembly args); device rows past 34892 are padding and dropped. 'video' = condition + target rows, 'cond' = condition rows alone.
- Timestep slots, CPU -> device: {0: 0, 1: 1, 2: 2}
- relL2 = ||dev - cpu|| / ||cpu||, all values cast to float32, sums in float64.
- CPU layout 'position_ids' has no device counterpart in the dump
- CPU layout 'endpoint_timestep' has no device counterpart in the dump
- inner file mod: CPU only, device blocks 0-46
- inner file n1: CPU only, device blocks 0-46
- inner file attn: CPU only, device blocks 0-46
- inner file ares: CPU only, device blocks 0-46
- inner file n2: CPU only, device blocks 0-46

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
| block 00 (authors' 00) out | 0.01454 | 0.999894 | 0.01327 | 0.999981 | 0.02097 | 0.00819 | 0.02084 | 0.999950 |  |
| block 01 (authors' 01) out | 0.01208 | 0.999951 | 0.01402 | 0.999991 | 0.01579 | 0.02209 | 0.01242 | 0.999951 |  |
| block 02 (authors' 02) out | 0.01808 | 0.999837 | 0.01525 | 0.999964 | 0.01417 | 0.02116 | 0.01776 | 0.999845 |  |
| block 03 (authors' 03) out | 0.02002 | 0.999800 | 0.01340 | 0.999970 | 0.01441 | 0.02119 | 0.01956 | 0.999809 |  |
| block 04 (authors' 04) out | 0.02117 | 0.999780 | 0.01345 | 0.999969 | 0.01519 | 0.02099 | 0.02069 | 0.999787 |  |
| block 05 (authors' 05) out | 0.02186 | 0.999771 | 0.00680 | 0.999978 | 0.01675 | 0.02066 | 0.02147 | 0.999774 |  |
| block 06 (authors' 07) out | 0.02182 | 0.999773 | 0.00683 | 0.999978 | 0.01778 | 0.02077 | 0.02151 | 0.999774 |  |
| block 07 (authors' 08) out | 0.02185 | 0.999774 | 0.00685 | 0.999978 | 0.01751 | 0.02082 | 0.02152 | 0.999775 |  |
| block 08 (authors' 09) out | 0.02157 | 0.999780 | 0.00689 | 0.999978 | 0.01806 | 0.02064 | 0.02131 | 0.999779 |  |
| block 09 (authors' 10) out | 0.02123 | 0.999787 | 0.00688 | 0.999978 | 0.01809 | 0.02072 | 0.02099 | 0.999786 |  |
| block 10 (authors' 11) out | 0.02102 | 0.999791 | 0.00692 | 0.999978 | 0.01841 | 0.02042 | 0.02082 | 0.999789 |  |
| block 11 (authors' 12) out | 0.02061 | 0.999796 | 0.00714 | 0.999976 | 0.01953 | 0.02048 | 0.02052 | 0.999793 |  |
| block 12 (authors' 13) out | 0.02060 | 0.999795 | 0.00715 | 0.999976 | 0.01770 | 0.02061 | 0.02036 | 0.999796 |  |
| block 13 (authors' 14) out | 0.02046 | 0.999797 | 0.00732 | 0.999974 | 0.01894 | 0.02081 | 0.02032 | 0.999796 |  |
| block 14 (authors' 15) out | 0.02029 | 0.999799 | 0.00758 | 0.999972 | 0.02037 | 0.02107 | 0.02028 | 0.999796 |  |
| block 15 (authors' 16) out | 0.02028 | 0.999798 | 0.00792 | 0.999969 | 0.02199 | 0.02144 | 0.02040 | 0.999793 |  |
| block 16 (authors' 17) out | 0.02019 | 0.999801 | 0.00742 | 0.999976 | 0.02290 | 0.02189 | 0.02036 | 0.999794 |  |
| block 17 (authors' 18) out | 0.02265 | 0.999745 | 0.00709 | 0.999983 | 0.02576 | 0.02261 | 0.02275 | 0.999742 |  |
| block 18 (authors' 19) out | 0.02275 | 0.999749 | 0.00716 | 0.999982 | 0.02478 | 0.02349 | 0.02278 | 0.999746 |  |
| block 19 (authors' 20) out | 0.02282 | 0.999763 | 0.00792 | 0.999979 | 0.02248 | 0.02440 | 0.02276 | 0.999760 |  |
| block 20 (authors' 23) out | 0.02347 | 0.999726 | 0.00616 | 0.999982 | 0.02133 | 0.02456 | 0.02330 | 0.999729 |  |
| block 21 (authors' 24) out | 0.02439 | 0.999704 | 0.00659 | 0.999979 | 0.02208 | 0.02504 | 0.02422 | 0.999708 |  |
| block 22 (authors' 25) out | 0.02682 | 0.999646 | 0.00680 | 0.999977 | 0.02260 | 0.02680 | 0.02657 | 0.999651 |  |
| block 23 (authors' 26) out | 0.02822 | 0.999607 | 0.00727 | 0.999974 | 0.02596 | 0.02548 | 0.02806 | 0.999611 |  |
| block 24 (authors' 27) out | 0.03452 | 0.999410 | 0.00813 | 0.999967 | 0.03066 | 0.03081 | 0.03434 | 0.999415 |  |
| block 25 (authors' 28) out | 0.03845 | 0.999261 | 0.00915 | 0.999959 | 0.04338 | 0.03036 | 0.03859 | 0.999256 |  |
| block 26 (authors' 29) out | 0.04661 | 0.998917 | 0.00984 | 0.999952 | 0.06644 | 0.03409 | 0.04744 | 0.998878 |  |
| block 27 (authors' 30) out | 0.06353 | 0.997983 | 0.01259 | 0.999921 | 0.09674 | 0.04091 | 0.06536 | 0.997866 |  |
| block 28 (authors' 31) out | 0.08271 | 0.996583 | 0.02199 | 0.999759 | 0.14340 | 0.04816 | 0.08631 | 0.996281 |  |
| block 29 (authors' 32) out | 0.10887 | 0.994074 | 0.05103 | 0.998702 | 0.21193 | 0.05525 | 0.11572 | 0.993307 |  |
| block 30 (authors' 33) out | 0.13584 | 0.990785 | 0.07005 | 0.997545 | 0.26799 | 0.06444 | 0.14525 | 0.989467 |  |
| block 31 (authors' 34) out | 0.16359 | 0.986629 | 0.07968 | 0.996821 | 0.30875 | 0.07172 | 0.17410 | 0.984861 |  |
| block 32 (authors' 35) out | 0.18349 | 0.983211 | 0.10594 | 0.994378 | 0.33154 | 0.07114 | 0.19428 | 0.981185 |  |
| block 33 (authors' 36) out | 0.20835 | 0.978369 | 0.11473 | 0.993401 | 0.34885 | 0.07363 | 0.21541 | 0.976883 |  |
| block 34 (authors' 37) out | 0.22877 | 0.973932 | 0.14084 | 0.990048 | 0.37203 | 0.07529 | 0.23646 | 0.972156 |  |
| block 35 (authors' 38) out | 0.25473 | 0.967651 | 0.14398 | 0.989607 | 0.42304 | 0.09226 | 0.26423 | 0.965202 |  |
| block 36 (authors' 39) out | 0.27671 | 0.961849 | 0.16705 | 0.985993 | 0.59988 | 0.10189 | 0.42356 | 0.910718 |  |
| block 37 (authors' 40) out | 0.30327 | 0.954126 | 0.16746 | 0.985903 | 0.59953 | 0.11198 | 0.42720 | 0.909091 |  |
| block 38 (authors' 41) out | 0.31524 | 0.950511 | 0.16541 | 0.986236 | 0.59957 | 0.11682 | 0.42626 | 0.909684 |  |
| block 39 (authors' 42) out | 0.32084 | 0.948787 | 0.16049 | 0.987065 | 0.59961 | 0.10869 | 0.43327 | 0.906840 |  |
| block 40 (authors' 43) out | 0.30591 | 0.953091 | 0.19416 | 0.981086 | 0.59224 | 0.09917 | 0.42023 | 0.911891 |  |
| block 41 (authors' 44) out | 0.26244 | 0.965478 | 0.17024 | 0.985443 | 0.57631 | 0.08970 | 0.36922 | 0.932004 |  |
| block 42 (authors' 45) out | 0.24036 | 0.971031 | 0.15444 | 0.988008 | 0.48801 | 0.09695 | 0.31763 | 0.949909 |  |
| block 43 (authors' 46) out | 0.23022 | 0.973453 | 0.14123 | 0.989977 | 0.48716 | 0.09847 | 0.29686 | 0.956197 |  |
| block 44 (authors' 47) out | 0.21549 | 0.976732 | 0.15405 | 0.988082 | 0.49180 | 0.10046 | 0.27281 | 0.962920 |  |
| block 45 (authors' 48) out | 0.18064 | 0.983593 | 0.10411 | 0.994572 | 0.48316 | 0.09222 | 0.21743 | 0.976271 |  |
| block 46 (authors' 49) out | 0.13914 | 0.990349 | 0.05872 | 0.998274 | 0.42575 | 0.09260 | 0.16513 | 0.986419 |  |
| v.pt vs forward00 v (final output) | 0.06250 | 0.998076 | - | - | - | - | 0.06250 | 0.998076 | CPU's 1008 condition rows left out; first 32256 device rows (target rows only) |
| va.pt vs forward00 va (final output) | - | - | 0.06230 | 0.998209 | - | - | 0.06230 | 0.998209 | first 356 device rows (target rows only) |

## Verdict

- Rule: a block 'jumps' when its video relative L2 is at least 2x the previous block's AND at least 0.01 above it (previous of block 0 = hidden-in).
- Video relL2 per device block, with its growth factor over the block before: 00: 0.01454 (x2.50), 01: 0.01208 (x0.83), 02: 0.01808 (x1.50), 03: 0.02002 (x1.11), 04: 0.02117 (x1.06), 05: 0.02186 (x1.03), 06: 0.02182 (x1.00), 07: 0.02185 (x1.00), 08: 0.02157 (x0.99), 09: 0.02123 (x0.98), 10: 0.02102 (x0.99), 11: 0.02061 (x0.98), 12: 0.02060 (x1.00), 13: 0.02046 (x0.99), 14: 0.02029 (x0.99), 15: 0.02028 (x1.00), 16: 0.02019 (x1.00), 17: 0.02265 (x1.12), 18: 0.02275 (x1.00), 19: 0.02282 (x1.00), 20: 0.02347 (x1.03), 21: 0.02439 (x1.04), 22: 0.02682 (x1.10), 23: 0.02822 (x1.05), 24: 0.03452 (x1.22), 25: 0.03845 (x1.11), 26: 0.04661 (x1.21), 27: 0.06353 (x1.36), 28: 0.08271 (x1.30), 29: 0.10887 (x1.32), 30: 0.13584 (x1.25), 31: 0.16359 (x1.20), 32: 0.18349 (x1.12), 33: 0.20835 (x1.14), 34: 0.22877 (x1.10), 35: 0.25473 (x1.11), 36: 0.27671 (x1.09), 37: 0.30327 (x1.10), 38: 0.31524 (x1.04), 39: 0.32084 (x1.02), 40: 0.30591 (x0.95), 41: 0.26244 (x0.86), 42: 0.24036 (x0.92), 43: 0.23022 (x0.96), 44: 0.21549 (x0.94), 45: 0.18064 (x0.84), 46: 0.13914 (x0.77)
- **No block jumps: even growth**; mean growth factor per block x1.0503 (from block 00 to block 46).
- Video relL2: at entry 0.00581, after block 00 0.01454, after the last compared block (46) 0.13914.
- Audio relL2: at entry 0.00477, after block 00 0.01327, after block 46 0.05872.
- Final v against the CPU's: relL2 0.06250, PCC 0.998076.
- Final va against the CPU's: relL2 0.06230, PCC 0.998209.
