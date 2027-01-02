# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which group_norm test cells run in the per-PR `fused` jobs and which only run nightly.

The suite is a cross product of shapes, layouts, dtypes and affine forms, and most cells cost one kernel JIT compile
each (about 2 s on Wormhole). The per-PR fused groups (`--splits 2`) ran the whole product and took 17 minutes each; a
cell listed here is marked `slow`, so it is skipped unless `--runslow` is given, and the nightly job
"ttnn nightly group_norm slow tests" (tests/pipeline_reorg/ops_unit_tests.yaml) runs exactly those with
`--runslow -m slow`. A skipped test still counts in pytest-split, so demoting a cell does not move any other test
between the two fused groups.

A cell is demoted only when a per-PR cell exercises the same path: a duplicate geometry, the other member of a
bf16 / fp32 or TILE / RM pair on a shape that another cell already covers, or a data-only parameter (mean, pad
value, sigma, in-place) whose program is compiled by its twin. Every shape class, layout, dtype, affine form,
residency regime, placement and in-place / out-of-place pair keeps at least one per-PR cell. Tests marked
`merge_gate` are never demoted.

NIGHTLY_ONLY: (test file, test function) -> regexes (re.search) over the param id; a matching cell is nightly-only.
PER_PR_ONLY: (test file, test function) -> the param ids that run per PR; every other cell of the function is
nightly-only.
"""

NIGHTLY_ONLY = {
    # single_tile, cg10_two_spans (merge_gate) and many_units stay in both layouts; the other shapes are further Cg values of
    # the same planner path
    ("test_group_norm", "test_groupnorm_shapes"): [
        "^(multi_tile_cg32|cg20_one_span|tall_cg4|multi_batch_cg32|mid_cg20)-(TILE|RM)$|^(multi_batch_cg24|nonsquare_cg56)-RM$",
        "^(nonsquare_cg56|multi_batch_cg24)-TILE$",
    ],
    # cg10 (merge_gate) keeps both affine modes in both layouts; the multi-batch shape adds no planner path
    ("test_group_norm", "test_groupnorm_affine_modes"): [
        "^multi_batch_cg24-",
    ],
    # C1760 / C1888 pin the WH / BH in_depth asserts; C2560 stays as the two-slice case
    ("test_group_norm", "test_groupnorm_wide_group_span"): [
        "^C(1024|2048)$",
    ],
    # the aligned control and the hr15 case repeat hr8 / c_non_aligned
    ("test_group_norm_bf8b", "test_op_error_quantized_input"): [
        "^2x64x256_aligned$",
        "^47x320_cg10_hr15$",
    ],
    # 16384x512 is the deep case the partial-residency test already covers
    ("test_group_norm_bf8b", "test_bf8b_large"): [
        "^16384x512$",
    ],
    # bf8b weights keep all three shapes; bf16 RM weights keep only the 1024x2080 G=1 shape
    ("test_group_norm_bf8b", "test_more_than_64_channel_tiles"): [
        "BFLOAT16.*\\(2, 1, 4096, 2112\\)|BFLOAT16.*num_groups=4",
    ],
    # 128x80_g4 repeats the others; each remaining shape keeps one dtype (the pad value is data-only)
    ("test_group_norm_c_non_aligned", "test_tile_padding_garbage"): [
        "^128x80_g4-",
        "^64x330_g33_gx3-bf16-|^2x64x47_g1-fp32-",
    ],
    # keeps bf16 RM stream and fp32 RM partial
    ("test_group_norm_c_non_aligned", "test_residency"): [
        "^(bf16-tile-partial|bf16-rm-partial|fp32-tile-stream_only|fp32-rm-stream_only|fp32-tile-partial)$",
        "^bf16-tile-stream_only$",
    ],
    # diagonal: bf16-tile, fp32-rm
    ("test_group_norm_hw_non_aligned", "test_offset_heavy"): [
        "^(bf16-rm|fp32-tile)$",
    ],
    # 2x100x128_g4 keeps the pad-value check; 47x320 repeats it
    ("test_group_norm_hw_non_aligned", "test_tile_padding_garbage"): [
        "^47x320_g32-",
    ],
    # keeps fp32 TILE stream and fp32 RM partial
    ("test_group_norm_hw_non_aligned", "test_residency"): [
        "^(fp32-rm-stream_only|fp32-tile-partial|bf16-tile-partial)$",
        "^bf16-rm-partial$",
        "^bf16-rm-stream_only$",
    ],
    # diagonal: resident-tile, partial-rm
    ("test_group_norm_hw_non_aligned", "test_multi_unit_per_core"): [
        "^(resident-rm|partial-tile)$",
    ],
    # diagonal: resident-tile, partial-rm
    ("test_group_norm_c_non_aligned", "test_multi_unit_per_core"): [
        "^(resident-rm|partial-tile)$",
    ],
    # diagonal: tile-stream_only, rm-partial
    ("test_group_norm_dtypes", "test_fp32_residency"): [
        "^(rm-stream_only|tile-partial)$",
    ],
    # rm-resident, rm-partial
    ("test_group_norm_dtypes", "test_fp32_multi_unit_per_core"): [
        "^tile-resident$",
        "^tile-partial$",
    ],
    # the wide slice in both layouts; the deep one is the partial-residency case
    ("test_group_norm_dtypes", "test_fp32_large"): [
        "^tile-16384x512$",
        "^rm-16384x512$",
    ],
    # diagonal: bf16-height, fp32-block
    ("test_group_norm_native_parity", "test_rm_sharded_c_not_multiple_of_32_affine"): [
        "-(height_2x256x40_g5|block_512x120_g10_3x2)$|^(bf16-block_1024x80_g10_2x4|fp32-height_1024x40_g5)$",
    ],
    # even-bf16 and odd-fp32
    ("test_group_norm_native_parity", "test_bias_only_rm_interleaved"): [
        "^(even_groups-fp32|odd_groups-bf16)$",
    ],
    # padded_sticks_block and lanes_height stay (in-place and out-of-place)
    ("test_group_norm_native_parity", "test_sharded_interleaved_fallback"): [
        "-(padded_sticks_height_1024x4_g1|lanes_block_1024x512_g128_2x4)$",
    ],
    # the lanes_height case; the plain test keeps padded_sticks_block
    ("test_group_norm_native_parity", "test_sharded_interleaved_fallback_affine"): [
        "^(padded_sticks_height_1024x4_g1|lanes_block_1024x512_g128_2x4)$",
        "^padded_sticks_block_1024x96_g24_8x4$",
    ],
    # fp32 gamma-only and bf16 gamma+beta stay
    ("test_group_norm_native_parity", "test_l1_output_without_l1_plan"): [
        "^fp32_16384x1152_g32_gamma_beta$",
    ],
    # 13 cases to 4: DRAM tile, DRAM streaming, hw_non_aligned, sharded RM in-place (the mean is data-only: a case keeps all four)
    ("test_group_norm_large_mean", "test_large_mean_rel_rms_ceiling"): [
        "^(sharded_tile_16384x512_8x8|ragged_sharded_tile_1024x1280_8x7|l1_interleaved_512x768|fp32_dram_rm_512x768|fp32_sharded_rm_inplace_2x1024x512_8x8|ragged_sharded_rm_4096x640_6x8|bf8b_dram_512x768|fp32_sharded_tile_512x1280_8x8|fp32_dram_512x768)-",
    ],
    # cases alternate plain / affine; the constant is data-only
    ("test_group_norm_fp32_large_offset", "test_fp32_constant_group"): [
        "^(dram_tile_32x64_g1|dram_tile_32x64_g2|hs_tile_512x128_g16_4)-",
        "^dram_rm_32x64_g2-.*-plain$|^(dram_tile_512x768_g32|hs_rm_512x128_g16_4)-.*-affine$",
    ],
    # cases alternate plain / affine
    ("test_group_norm_fp32_large_offset", "test_fp32_large_offset_noise"): [
        "^(dram_tile_32x64_g1|dram_tile_32x64_g2|hs_tile_512x128_g16_4)-",
        "^dram_rm_32x64_g2-plain$|^(dram_tile_512x768_g32|hs_rm_512x128_g16_4)-affine$",
    ],
    # kind x HW keeps dram-4096, height-4096 and block-256; where / sigma are data-only
    ("test_group_norm_pilot_outlier", "test_pilot_outlier_bf16"): [
        "^kind=height-HW=256-|^kind=block-HW=4096-|^kind=dram-HW=256-",
    ],
    # small_1tile and medium_cg20_rm stay; the large and offset cases repeat test_groupnorm_large and the large-mean tests
    ("test_group_norm_precision_baseline", "test_precision_baseline"): [
        "^(offset_mean5|batched_cg32|large_vae_cg4)$",
        "^(offset_mean10|large_refiner_cg36)$",
    ],
    # six of eleven ragged geometries
    ("test_group_norm_ragged", "test_ragged_oop"): [
        "^(tile_1024x1920_8x8_padcol|tile_4096x1152_8x8_padcol|rm_1024x1280_8x7_padrow|rm_2x256x1280_8x3_straddle|tile_1024x1280_7x8_grpcol)$",
    ],
    # three of eleven ragged geometries (the out-of-place twin keeps the rest)
    ("test_group_norm_ragged", "test_ragged_inplace"): [
        "^(tile_1024x1920_8x8_padcol|tile_4096x1152_8x8_padcol|rm_1024x1280_8x7_padrow|rm_2x256x1280_8x3_straddle|tile_1024x1280_7x8_grpcol|tile_1024x1280_8x7_padrow|rm_1024x1280_7x8_grpcol|rm_4096x640_6x8_padcol)$",
    ],
    # six of eleven geometries; the dropped ones are near-duplicates of the kept ones
    ("test_group_norm_sharded", "test_sharded_oop"): [
        "^(tile_4096x640_4x8|tile_256x640_4x4|rm_4096x384_8x8_k2|rm_2x1024x640_4x8)$",
        "^(tile_1024x768_8x8|rm_4096x960_8x8_w15)$",
    ],
    # same cells as the out-of-place test
    ("test_group_norm_sharded", "test_sharded_inplace"): [
        "^(tile_4096x640_4x8|tile_256x640_4x4|rm_4096x384_8x8_k2|rm_2x1024x640_4x8)$",
        "^(tile_1024x768_8x8|rm_4096x960_8x8_w15)$",
    ],
    # images_straddle_core is also in the sharded hw-unaligned straddle cases; the band-wrap RM and the row-straddle TILE
    # cases stay as the other layout of each topology
    ("test_group_norm_height_sharded", "test_topology"): [
        "^hs_3x64x64_2x1_images_straddle_core-",
        "^hs_2x384x64_4x3_band_wraps_row-rm-|^bscol_1024x1280_8x7_groups_straddle_rows-tile-",
    ],
    # keeps the HS / COL grids, welford, RM output and one 1024-wide grid per G; the other 1024-wide grid sweeps are nightly
    ("test_group_norm_sharded_hw_unaligned", "test_g4_cells"): [
        "^G4-(9|10|14|15|16|18|19|20)$",
        "^G4-(13|17)$",
        "^G4-(3|7)$",
    ],
    # five of ten HR values, each in one dtype (alternating)
    ("test_group_norm_sharded_hw_unaligned", "test_hr_edges"): [
        "^hw(13_hr13|33_hr1|49_hr17|100_hr4|8_hr8)-|^hw(48_hr16|63_hr31|200_hr8)-bf16$|^hw(1_hr1|45_hr13)-fp32$",
    ],
    # six of eight geometries, each in one dtype (alternating)
    ("test_group_norm_sharded_hw_unaligned", "test_geometry"): [
        "^(hs_2x100x64_2x2_bands|hs_1000x64_4x2)-|^(hs_2x100x64_two_ends_one_core|bs_100x256_2x2|col_1000x256_5x4_ragged)-bf16$|^(hs_3x45x64_2x1_straddle|hs_2x72x64_3x1_straddle|col_2x100x256_2x4)-fp32$",
    ],
    # two cases, one dtype each
    ("test_group_norm_sharded_hw_unaligned", "test_pad_invariance"): [
        "^(hs_2x72x64_3x1_straddle|hs_45x64_hr13)-",
        "^hs_100x256-bf16$|^col_100x256_2x2-fp32$",
    ],
    # hs_1024x320 (fp32 affine), hs_2x32x64 (bf16 affine) and bs_512x1280 (both)
    ("test_group_norm_sharded_fp32", "test_sharded_fp32"): [
        "^(hs_256x256_g16_1|hs_512x128_g16_4|bs_256x1280_g32_8x4|hs_512x800_g16_8|bs_2x1024x512_g32_8x8)-",
        "^hs_1024x320_g16_8-.*-gb_bf16$|^hs_2x32x64_g2_1-.*-gb_fp32$",
    ],
    # the straddle geometry also runs in the ragged test
    ("test_group_norm_sharded_fp32", "test_sharded_fp32_ragged_rm"): [
        "^rm_2x256x1280_8x3_straddle-",
    ],
    # rows_per_core=32 only (64 and 96 are the same code on more rows)
    ("test_group_norm_compat", "test_negative_mask_short_shards"): [
        "rows_per_core=64-",
        "rows_per_core=96-",
    ],
    # hw_non_aligned-partial keeps the partial regime; aligned-stream_only keeps stream
    ("test_group_norm_bf8b", "test_bf8b_residency"): [
        "^aligned-partial$",
    ],
    # aligned-resident and hw_non_aligned-resident keep the multi-unit path
    ("test_group_norm_bf8b", "test_bf8b_multi_unit_per_core"): [
        "^aligned-partial$",
    ],
    # one dtype per geometry, except hs_100x256 which the two-core straddle case covers in both
    ("test_group_norm_sharded_hw_unaligned", "test_inplace"): [
        "^(hs_3x45x64_2x1_straddle|col_100x256_2x2)-fp32$|^hs_100x256-",
    ],
    # one dtype per geometry
    ("test_group_norm_sharded_hw_unaligned", "test_large_mean"): [
        "^hs_200x128-bf16$|^hs_3x45x64_2x1_straddle-fp32$",
    ],
    # tile-gb_bf16_tile, rm-g_fp32_rm and rm-none stay
    ("test_group_norm_hw_non_aligned", "test_hw_non_aligned_affine"): [
        "^(rm-none|tile-g_bf16_tile)$",
    ],
    # tile-gb_bf16_tile, rm-g_fp32_rm and rm-none stay
    ("test_group_norm_c_non_aligned", "test_c_non_aligned_affine"): [
        "^(tile-g_fp32_rm|tile-none|rm-gb_bf16_tile)$",
    ],
    # diagonal: bf16-tile, fp32-rm
    ("test_group_norm_c_non_aligned", "test_offset_heavy"): [
        "^(bf16-rm|fp32-tile)$",
    ],
    # zero-bf16, negative-bf16 and negative-fp32 stay
    ("test_group_norm_native_parity", "test_non_positive_epsilon"): [
        "^zero-fp32$",
    ],
    # bf16 is checked by every other test (check_output asserts the output dtype)
    ("test_group_norm_output_contract", "test_output_dtype_is_input_dtype"): [
        "^bf16$",
    ],
    # one mean (data-only)
    ("test_group_norm_height_sharded", "test_hs_offset_heavy"): [
        "-mean10$",
    ],
    # fp32, bf8b and c_non_aligned_rm stay
    ("test_group_norm_out_mem", "test_l1_out_formats"): [
        "^c_non_aligned_tile$",
    ],
    # out-of-place TILE and in-place RM / TILE of the block-sharded col-major spec; in-place is data-only on top of the
    # out-of-place program, so one in-place cell and both layouts stay
    ("test_group_norm_height_sharded", "test_bs_col_major_output_spec"): [
        "^(rm-oop|tile-inplace)$",
    ],
    # the RM and TILE cells of the other dtype pair are the same program as the kept bf16-tile / fp32-rm cells
    ("test_group_norm_c_non_aligned", "test_hw_and_c_non_aligned"): [
        "^bf16-rm$",
    ],
    # the mixed bf16 / fp32 gamma-beta cells; same-dtype gamma/beta stays for both input dtypes, one mixed cell each way
    ("test_group_norm_sharded_hw_unaligned", "test_affine_dtypes"): [
        "^(bf16-gb_fp32|fp32-gb_bf16)$",
    ],
    # resident-TILE and partial-RM stay: both layouts, both residency regimes
    ("test_group_norm", "test_groupnorm_multi_unit_per_core"): [
        "^(resident-RM|partial-TILE)$",
    ],
    # RM fully_resident repeats the TILE one; both layouts stay in stream_only / partial_resident
    ("test_group_norm", "test_groupnorm_residency_regimes"): [
        "^RM-fully_resident$",
    ],
}

PER_PR_ONLY = {
    # every affine form in both layouts once, on the shapes that cost least
    ("test_group_norm_dtypes", "test_fp32_input"): [
        "g_f32_rm-rm-256x256_g8",
        "g_f32_rm-tile-2x512x128_g4",
        "gb_bf16_tile-rm-256x256_g8",
        "gb_bf16_tile-tile-256x256_g8",
        "gb_f32_rm-rm-256x256_g8",
        "gb_f32_rm-tile-2x512x128_g4",
        "gb_f32_tile-rm-1024x32_cg4",
        "gb_f32_tile-rm-256x256_g8",
        "gb_f32_tile-rm-64x1280_g32",
        "gb_f32_tile-tile-2x512x128_g4",
        "none-rm-256x256_g8",
        "none-tile-64x1280_g32",
    ],
    # every affine form in both layouts once, on three of the six shapes; 64x96_cg3 (odd C/G, halfword stores) keeps the
    # default form in both layouts
    ("test_group_norm_dtypes", "test_bf16_input_affine_formats"): [
        "g_bf16_tile-rm-64x96_cg3",
        "g_bf16_tile-tile-256x256_g8",
        "gb_bf16_tile-rm-64x96_cg3",
        "gb_bf16_tile-tile-64x96_cg3",
        "gb_f32_rm-rm-64x1280_g32",
        "gb_f32_rm-tile-64x96_cg3",
        "gb_f32_tile-rm-64x1280_g32",
        "gb_f32_tile-tile-256x256_g8",
    ],
    # every shape class (aligned, odd C/G, HR edge, C edge, both) with the default affine; every other affine form once
    ("test_group_norm_bf8b", "test_bf8b_input"): [
        "g_b8_tile-17x64_g1",
        "gb_b8_tile-64x96_cg3",
        "gb_bf16_rm-256x256_g8",
        "gb_bf16_rm-3x48x320_hr16_cg10",
        "gb_bf16_rm-64x100_g2",
        "gb_bf16_rm-64x96_cg3",
        "gb_f32_tile-64x96_cg3",
        "none-2x50x300_both",
    ],
    # every (affine, input dtype, layout) pair once, on 256x256_g8 and 64x96_cg3
    ("test_group_norm_bf8b", "test_bf8b_affine"): [
        "affine=gamma_beta-bf16-rm-64x96_cg3",
        "affine=gamma_beta-fp32-tile-256x256_g8",
        "affine=gamma_only-bf16-tile-64x96_cg3",
        "affine=gamma_only-fp32-rm-256x256_g8",
    ],
    # all four (dtype, layout) pairs; every shape class in at least one layout
    ("test_group_norm_c_non_aligned", "test_c_non_aligned"): [
        "bf16-rm-2x64x47_g1",
        "bf16-tile-256x330_g33_gx3",
        "bf16-tile-2x96x6_g3",
        "fp32-rm-64x200_g8",
        "fp32-tile-64x17_g1",
    ],
    # all four (dtype, layout) pairs; every HR class (HW < 32, hr1, hr16, hr31, large) in at least one layout
    ("test_group_norm_hw_non_aligned", "test_hw_non_aligned"): [
        "bf16-rm-17x64_g1",
        "bf16-tile-2x63x64_hr31",
        "bf16-tile-mochi_4x6360x768_g32",
        "fp32-rm-3x48x320_hr16_cg10",
        "fp32-tile-33x64_hr1",
    ],
    # height and block grids, packed and plain, both layouts, one pair each
    ("test_group_norm_native_parity", "test_sharded_fp32_affine"): [
        "1x1280x1x512_g32_block_8x8-rm-packed",
        "1x1280x1x512_g32_block_8x8-tile-plain",
        "1x256x1x256_g16_height_1x1-tile-packed",
        "1x256x1x256_g16_height_1x1-tile-plain",
        "1x320x32x32_g16_height_8x1-rm-plain",
        "1x320x32x32_g16_height_8x1-tile-packed",
    ],
    # L1 and DRAM input, TILE and RM, both output placements, each at least once
    ("test_group_norm_out_mem", "test_l1_interleaved"): [
        "2x100x128_g1_l1-RM-out_l1",
        "2x100x128_g1_l1-TILE-out_default",
        "4096x320_l1-TILE-out_default",
        "4096x320_l1-TILE-out_l1",
        "xtts_505x1024_dram-RM-out_default",
        "xtts_505x1024_dram-RM-out_l1",
        "xtts_505x1024_dram-TILE-out_l1",
        "xtts_505x1024_l1-TILE-out_default",
        "xtts_505x1024_l1-TILE-out_l1",
    ],
}
