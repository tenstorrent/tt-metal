# Tensix hardware contract (Blackhole): a guide for writing Tensix code

Generated from `hw/` (tt-isa-documentation 894a5d6 (29 November 2026)). Every rule cites the ISA documentation; nothing here names software. Use it as a checklist: before an instruction executes, every field in its table must hold the value given (MUST), and the ordering rules that involve it must be kept.

Values: `X if C` means X when C holds and anything otherwise; `st('unit.Field')` is the value that field holds at the time; `srcA`, `srcB`, `out` are the operands (`format.l1` in L1, `format.unpacked` in the source register, `format.dest` in Dst). Each field names the registers (`cfg_defines.h`) that hold it.

Contents: (1) the instructions with hand-written requirements; (2) ordering rules on one core; (3) NoC, RISCV memory-ordering and Ethernet rules; (4) every instruction of the ISA, extracted: its summary, the configuration it reads, what the ISA marks unsupported or undefined, and its scheduling rules; (5) the state fields. A register word index (as in a raw configuration write) is looked up in `hw/tensix_registers.yaml` (`by_word`); a name in `fields` gives `[space, word, shift, mask]`.

## Instructions with requirements

### UNPACR: `unpack_tiles_srcA`

Unpacker 0 reads whole tiles from L1 into SrcA, face f of a tile to SrcA rows 16f onward, the Z counter counting faces.

Parameters: `transpose`: each 16x16 face is transposed

- Legal only when `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked)`

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `unpack.Input_format[srcA]` | `srcA.format.l1` | MUST | THCON_SEC0_REG0_TileDescriptor | format of the data in L1 (tile descriptor InDataFormat) |
| `unpack.Out_data_format[srcA]` | `srcA.format.unpacked` | MUST | THCON_SEC0_REG2_Out_data_format | format written to the source register; also the unit of the output address and, on Blackhole, the bank's implied format |
| `unpack.Uncompressed[srcA]` | `1` | MUST | THCON_SEC0_REG2_Disable_zero_compress_cntx0 | the input is not zero-compressed; compressed input is unsupported |
| `unpack.Fp8_exponent[srcA]` | `is_fp8_e4m3(srcA.format.l1)` | MUST | THCON_SEC0_REG1_Unp_LF8_4b_exp | FP8 input is e4m3 rather than e5m2 |
| `unpack.Tileize_mode` | `0` | MUST | THCON_SEC0_REG2_Tileize_mode | tiles are contiguous in L1 |
| `unpack.Row_stride` | `0` | MUST | THCON_SEC0_REG2_Shift_amount_cntx0, THCON_SEC0_REG2_Shift_amount_cntx1, THCON_SEC0_REG2_Shift_amount_cntx2 | outside tileize mode the field is a column shift, which is unsupported |
| `unpack.Haloize_mode` | `transpose` | MUST | THCON_SEC0_REG2_Haloize_mode | unpacker 0 transposes each 16x16 face into SrcA (ignored on unpacker 1) |
| `unpack.Unpack_to_dest` | `0` | MUST | THCON_SEC0_REG2_Unpack_if_sel_cntx0, THCON_SEC0_REG2_Unpack_if_sel_cntx1 | unpacker 0 writes Dst instead of SrcA, per context |
| `unpack.SrcA_addr_override` | `1` | MUST | SRCA_SET_SetOvrdWithAddr, SRCA_SET_Base | unpacking to SrcA without it is unsupported |
| `unpack.Config_context` | `0` | MUST | UNPACK_MISC_CFG_CfgContextOffset_0 | contexts past 1 are unsupported; the rules here are written for context 0 |
| `unpack.Dest_counter` | `1` | MUST | UNP0_ADD_DEST_ADDR_CNTR_add_dest_addr_cntr | the Z counter moves the output only when the channel 1 address is added to Dest_address |
| `unpack.Dest_address` | `64` | MUST | THCON_SEC0_REG5_Dest_cntx0_address, THCON_SEC0_REG5_Dest_cntx1_address | SrcA row = address / 16 - 4: the first face lands on row 0 |
| `unpack.Zstride[srcA]` | `src_face_bytes(srcA.format.unpacked) if srcA.tile.num_faces > 1` | MUST | UNP0_ADDR_CTRL_ZW_REG_1_Zstride | face f lands 16f rows down |
| `unpack.Tile_x_dim[srcA]` | `srcA.tile.face_r_dim * 16` | MUST | THCON_SEC0_REG5_Tile_x_dim_cntx0 | unpacker 0 takes XDim from here: one face per Z step |
| `unpack.Num_faces[srcA]` | `srcA.tile.num_faces if is_bfp(srcA.format.l1)` | MUST | THCON_SEC0_REG0_TileDescriptor | XDim x YDim x ZDim sizes the exponent section the unpacker skips |

Ordering rules: [UNP-SETDVALID](#unp-setdvalid), [UNP-ZEROSRC](#unp-zerosrc), [UNP-DST-THEN-SRCA](#unp-dst-then-srca), [UNP-DST-SETOVRD](#unp-dst-setovrd), [UNP-BFP2](#unp-bfp2), [MOV-BANK-OWNER](#mov-bank-owner), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-UNPACK](#dst-handoff-unpack), [DST-UNPACK-THEN-PACK](#dst-unpack-then-pack)

### UNPACR: `unpack_tiles_srcB`

Unpacker 1 reads whole tiles from L1 into SrcB, face f of a tile to SrcB rows 16f onward, the Z counter counting faces.

- Legal only when `unpack_to_src_ok(srcB.format.l1, srcB.format.unpacked)`

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `unpack.Input_format[srcB]` | `srcB.format.l1` | MUST | THCON_SEC1_REG0_TileDescriptor | format of the data in L1 (tile descriptor InDataFormat) |
| `unpack.Out_data_format[srcB]` | `srcB.format.unpacked` | MUST | THCON_SEC1_REG2_Out_data_format | format written to the source register; also the unit of the output address and, on Blackhole, the bank's implied format |
| `unpack.Uncompressed[srcB]` | `1` | MUST | THCON_SEC1_REG2_Disable_zero_compress_cntx0 | the input is not zero-compressed; compressed input is unsupported |
| `unpack.Fp8_exponent[srcB]` | `is_fp8_e4m3(srcB.format.l1)` | MUST | THCON_SEC1_REG1_Unp_LF8_4b_exp | FP8 input is e4m3 rather than e5m2 |
| `unpack.Zstride[srcB]` | `src_face_bytes(srcB.format.unpacked) if srcB.tile.num_faces > 1` | MUST | UNP1_ADDR_CTRL_ZW_REG_1_Zstride | face f lands 16f rows down |
| `unpack.Face_x_dim[srcB]` | `srcB.tile.face_r_dim * 16` | MUST | THCON_SEC1_REG0_TileDescriptor | one face per Z step |
| `unpack.Num_faces[srcB]` | `srcB.tile.num_faces if is_bfp(srcB.format.l1)` | MUST | THCON_SEC1_REG0_TileDescriptor | XDim x YDim x ZDim sizes the exponent section the unpacker skips |

Ordering rules: [UNP-SETDVALID](#unp-setdvalid), [UNP-ZEROSRC](#unp-zerosrc), [UNP-DST-THEN-SRCA](#unp-dst-then-srca), [UNP-DST-SETOVRD](#unp-dst-setovrd), [UNP-BFP2](#unp-bfp2), [MOV-BANK-OWNER](#mov-bank-owner), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-UNPACK](#dst-handoff-unpack), [DST-UNPACK-THEN-PACK](#dst-unpack-then-pack)

### UNPACR: `unpack_rows_tileize`

Unpacker 0 reads a row-major block from L1 in tileize mode: every 16 datums (8-bit input) or 32 datums (wider input) it steps the input address by the row pitch, so a tile's rows are gathered from the block. Output to SrcA.

Parameters: `row_pitch`: bytes from one row of the row-major block to the next in L1

- Legal only when `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked)`
- Legal only when `srcA.format.l1 not in (Bfp4, Bfp4_b, Bfp2, Bfp2_b)`: tileize with datums under 8 bits is unsupported
- Legal only when `row_pitch % 16 == 0 and row_pitch // 16 < 4096`: the pitch is three 4-bit fields of 16-byte units

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `unpack.Input_format[srcA]` | `srcA.format.l1` | MUST | THCON_SEC0_REG0_TileDescriptor | format of the data in L1 (tile descriptor InDataFormat) |
| `unpack.Out_data_format[srcA]` | `srcA.format.unpacked` | MUST | THCON_SEC0_REG2_Out_data_format | format written to the source register; also the unit of the output address and, on Blackhole, the bank's implied format |
| `unpack.Uncompressed[srcA]` | `1` | MUST | THCON_SEC0_REG2_Disable_zero_compress_cntx0 | tileize with compressed input is undefined |
| `unpack.Fp8_exponent[srcA]` | `is_fp8_e4m3(srcA.format.l1)` | MUST | THCON_SEC0_REG1_Unp_LF8_4b_exp | FP8 input is e4m3 rather than e5m2 |
| `unpack.Tileize_mode` | `1` | MUST | THCON_SEC0_REG2_Tileize_mode | input rows are discontiguous: every 16 or 32 datums the input address steps by Row_stride |
| `unpack.Row_stride` | `row_pitch // 16` | MUST | THCON_SEC0_REG2_Shift_amount_cntx0, THCON_SEC0_REG2_Shift_amount_cntx1, THCON_SEC0_REG2_Shift_amount_cntx2 | in tileize mode, the L1 row pitch in 16-byte units, one 12-bit value split over the three 4-bit fields (RowStride = cntx0 << 4 \| cntx1 << 8 \| cntx2 << 12, so a pitch of 4 reads cntx0 = 4, cntx1 = cntx2 = 0); otherwise the column shift of unpacker 0, which must be 0 |
| `unpack.Haloize_mode` | `0` | MUST | THCON_SEC0_REG2_Haloize_mode | unpacker 0 transposes each 16x16 face into SrcA (ignored on unpacker 1) |
| `unpack.Unpack_to_dest` | `0` | MUST | THCON_SEC0_REG2_Unpack_if_sel_cntx0, THCON_SEC0_REG2_Unpack_if_sel_cntx1 | unpacker 0 writes Dst instead of SrcA, per context |
| `unpack.SrcA_addr_override` | `1` | MUST | SRCA_SET_SetOvrdWithAddr, SRCA_SET_Base | SrcA row comes from the output address (SetOvrdWithAddr=1, Base=0); must be 1 when unpacking to a source register and 0 when unpacking to Dst |
| `unpack.Config_context` | `0` | MUST | UNPACK_MISC_CFG_CfgContextOffset_0 | added to the instruction's context number; contexts past 1 are unsupported |
| `unpack.Dest_address` | `64` | MUST | THCON_SEC0_REG5_Dest_cntx0_address, THCON_SEC0_REG5_Dest_cntx1_address | the tile lands on SrcA row 0 |

Ordering rules: [UNP-SETDVALID](#unp-setdvalid), [UNP-ZEROSRC](#unp-zerosrc), [UNP-DST-THEN-SRCA](#unp-dst-then-srca), [UNP-DST-SETOVRD](#unp-dst-setovrd), [UNP-BFP2](#unp-bfp2), [MOV-BANK-OWNER](#mov-bank-owner), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-UNPACK](#dst-handoff-unpack), [DST-UNPACK-THEN-PACK](#dst-unpack-then-pack)

### MOVA2D: `copy_srca_to_dst`

Copy SrcA rows to Dst unchanged (an exact copy, as tilize or a datacopy needs).

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `math.Zero_flag` | `1 if hw(srcA.format.unpacked) != 14` | MUST | ALU_ACC_CTRL_Zero_Flag_disabled_src | with the flag at 0 a datum whose exponent bits are 0 becomes +0: denormals and -0.0 are lost, and an INT16 datum with a zero low byte becomes 0 (INT8 keeps its value) |
| `math.Int8_math` | `0 if not st('math.Fp32_dest')` | MUST | ALU_ACC_CTRL_INT8_math_enabled | a move writes 32-bit Dst datums only with Fp32_dest; Int8_math alone makes the Dst valid bits go to the wrong rows (undefined) |
| `math.Src_format_override` | `0` | MUST | ALU_FORMAT_SPEC_REG_SrcA_val, ALU_FORMAT_SPEC_REG_SrcA_override, ALU_FORMAT_SPEC_REG_SrcB_val, ALU_FORMAT_SPEC_REG_SrcB_override | the move then takes the format the unpacker attached to the bank |

Ordering rules: [CFG-RMWCIB-FPU](#cfg-rmwcib-fpu), [CFG-SETC16-MATH](#cfg-setc16-math), [UNP-SETDVALID](#unp-setdvalid), [FPU-DST-REREAD](#fpu-dst-reread), [FPU-THEN-SFPLOAD](#fpu-then-sfpload), [MOV-THEN-PACK](#mov-then-pack), [MOV-BANK-OWNER](#mov-bank-owner), [SFPU-STORE-THEN-FPU](#sfpu-store-then-fpu), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-PACK](#dst-handoff-pack), [DST-PACK-THEN-WRITE](#dst-pack-then-write)

### MVMUL: `matmul_faces`

Dst[8x16] += SrcB[8x16] @ SrcA[16x16]. The left operand of the product is in SrcB.

- Legal only when `fpu_family(srcA.format.unpacked) == fpu_family(srcB.format.unpacked) and fpu_family(srcA.format.unpacked) != int16`: the supported combinations are TF32/BF16 with TF32/BF16, FP16 with FP16, integer 8 with integer 8
- Legal only when `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked) and unpack_to_src_ok(srcB.format.l1, srcB.format.unpacked)`: SrcA and SrcB hold only what an unpacker can write to them: never FP32 or a 32-bit integer

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `math.Stochastic_rounding` | `(0, 0, 0)` | MUST | ALU_ROUNDING_MODE_Fpu_srnd_en, ALU_ROUNDING_MODE_Gasket_srnd_en, ALU_ROUNDING_MODE_Packer_srnd_en | stochastic rounding (FPU, gasket or packer) is unsupported; the exact arithmetic assumes it is off |
| `math.Zero_flag` | `0` | MUST | ALU_ACC_CTRL_Zero_Flag_disabled_src | keeping source datums with zero exponent bits is unsupported for MVMUL |
| `math.Int8_math` | `1 if fpu_family(srcA.format.unpacked) == int8 else 0` | MUST | ALU_ACC_CTRL_INT8_math_enabled | integer math; MVMUL then writes 32-bit Dst datums, moves do not |
| `math.Src_format_override` | `0` | MUST | ALU_FORMAT_SPEC_REG_SrcA_val, ALU_FORMAT_SPEC_REG_SrcA_override, ALU_FORMAT_SPEC_REG_SrcB_val, ALU_FORMAT_SPEC_REG_SrcB_override | explicit source formats; off, the formats are the ones the unpacker attached to the bank |

Ordering rules: [CFG-RMWCIB-FPU](#cfg-rmwcib-fpu), [CFG-SETC16-MATH](#cfg-setc16-math), [UNP-SETDVALID](#unp-setdvalid), [FPU-DST-REREAD](#fpu-dst-reread), [FPU-THEN-SFPLOAD](#fpu-then-sfpload), [MOV-BANK-OWNER](#mov-bank-owner), [MOV-B2A-AFTER-MATH](#mov-b2a-after-math), [SFPU-STORE-THEN-FPU](#sfpu-store-then-fpu), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-PACK](#dst-handoff-pack), [DST-PACK-THEN-WRITE](#dst-pack-then-write)

### ELWADD, ELWSUB or ELWMUL: `eltwise_faces`

Dst[8x16] = (or +=) SrcA[8x16] op SrcB[8x16], element by element, op add, subtract or multiply. SrcB can be broadcast (one row to all rows, column 0 to all columns). A datacopy into FP32 or integer Dst uses ELWADD too.

- Legal only when `fpu_family(srcA.format.unpacked) == fpu_family(srcB.format.unpacked) and fpu_family(srcA.format.unpacked) != int16`: the supported combinations are TF32/BF16 with TF32/BF16, FP16 with FP16, integer 8 with integer 8
- Legal only when `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked) and unpack_to_src_ok(srcB.format.l1, srcB.format.unpacked)`: SrcA and SrcB hold only what an unpacker can write to them: never FP32 or a 32-bit integer

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `math.Stochastic_rounding` | `(0, 0, 0)` | MUST | ALU_ROUNDING_MODE_Fpu_srnd_en, ALU_ROUNDING_MODE_Gasket_srnd_en, ALU_ROUNDING_MODE_Packer_srnd_en | stochastic rounding (FPU, gasket or packer) is unsupported; the exact arithmetic assumes it is off |
| `math.Zero_flag` | `0` | MUST | ALU_ACC_CTRL_Zero_Flag_disabled_src | with the flag at 1 the instruction keeps SrcB datums whose exponent bits are 0, an asymmetric mode that cannot represent 0.0 and should not be used |
| `math.Fp16a_force` | `0` | MUST | FP16A_FORCE_Enable | forcing FP16A is unsupported |
| `math.Int8_math` | `1 if fpu_family(srcA.format.unpacked) == int8 else 0` | MUST | ALU_ACC_CTRL_INT8_math_enabled | the flag alone selects integer arithmetic: without it integer 8 operands are read as FP16, with it any operands are read as integers |
| `math.Fidelity_base` | `0` | MUST | FIDELITY_BASE_Phase | ELWADD and ELWSUB with a nonzero fidelity phase are unsupported; for ELWMUL the phases are counted from the RWC, which assumes a base of 0 |

Ordering rules: [CFG-RMWCIB-FPU](#cfg-rmwcib-fpu), [CFG-SETC16-MATH](#cfg-setc16-math), [UNP-SETDVALID](#unp-setdvalid), [FPU-DST-REREAD](#fpu-dst-reread), [FPU-THEN-SFPLOAD](#fpu-then-sfpload), [MOV-BANK-OWNER](#mov-bank-owner), [MOV-B2A-AFTER-MATH](#mov-b2a-after-math), [SFPU-STORE-THEN-FPU](#sfpu-store-then-fpu), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-PACK](#dst-handoff-pack), [DST-PACK-THEN-WRITE](#dst-pack-then-write)

### GMPOOL: `max_pool_faces`

Max down each column of a 16x16 block of SrcA (scaled by the exponents of a SrcB row), max-ed into one Dst row. Reduce with max uses it.

- Legal only when `fpu_family(srcA.format.unpacked) != int16 and (fpu_family(srcA.format.unpacked) == int8 or fpu_family(srcB.format.unpacked) == fpu_family(srcA.format.unpacked))`: the supported combinations are TF32/BF16 with TF32/BF16, FP16 with FP16, integer 8 with SrcB of any type
- Legal only when `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked) and unpack_to_src_ok(srcB.format.l1, srcB.format.unpacked)`: SrcA and SrcB hold only what an unpacker can write to them: never FP32 or a 32-bit integer

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `math.Stochastic_rounding` | `(0, 0, 0)` | MUST | ALU_ROUNDING_MODE_Fpu_srnd_en, ALU_ROUNDING_MODE_Gasket_srnd_en, ALU_ROUNDING_MODE_Packer_srnd_en | stochastic rounding (FPU, gasket or packer) is unsupported; the exact arithmetic assumes it is off |
| `math.Fp16a_force` | `0` | MUST | FP16A_FORCE_Enable | forcing FP16A is unsupported |
| `math.Int8_math` | `1 if fpu_family(srcA.format.unpacked) == int8 else 0` | MUST | ALU_ACC_CTRL_INT8_math_enabled | integer max needs the flag; without it integer 8 datums are ranked as FP16 |
| `math.Fp32_dest` | `0 if fpu_family(srcA.format.unpacked) == int8` | MUST | ALU_ACC_CTRL_Fp32_enabled | an integer max needs Fp32_enabled clear; with it set, integer 8 datums are ranked as if they were BF16 and the low bits of the result are cleared |

Ordering rules: [CFG-RMWCIB-FPU](#cfg-rmwcib-fpu), [CFG-SETC16-MATH](#cfg-setc16-math), [UNP-SETDVALID](#unp-setdvalid), [FPU-DST-REREAD](#fpu-dst-reread), [FPU-THEN-SFPLOAD](#fpu-then-sfpload), [MOV-BANK-OWNER](#mov-bank-owner), [MOV-B2A-AFTER-MATH](#mov-b2a-after-math), [SFPU-STORE-THEN-FPU](#sfpu-store-then-fpu), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-PACK](#dst-handoff-pack), [DST-PACK-THEN-WRITE](#dst-pack-then-write)

### GAPOOL: `sum_pool_faces`

Dst[4x16] += SrcB[4x16] @ SrcA[16x16], the MVMUL product on four rows. Reduce with sum or average along columns or both uses it, with the scaler in SrcB.

- Legal only when `fpu_family(srcA.format.unpacked) == fpu_family(srcB.format.unpacked) and fpu_family(srcA.format.unpacked) != int16`: as MVMUL: TF32/BF16 with TF32/BF16, FP16 with FP16, integer 8 with integer 8
- Legal only when `unpack_to_src_ok(srcA.format.l1, srcA.format.unpacked) and unpack_to_src_ok(srcB.format.l1, srcB.format.unpacked)`: SrcA and SrcB hold only what an unpacker can write to them: never FP32 or a 32-bit integer

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `math.Stochastic_rounding` | `(0, 0, 0)` | MUST | ALU_ROUNDING_MODE_Fpu_srnd_en, ALU_ROUNDING_MODE_Gasket_srnd_en, ALU_ROUNDING_MODE_Packer_srnd_en | stochastic rounding (FPU, gasket or packer) is unsupported; the exact arithmetic assumes it is off |
| `math.Zero_flag` | `0` | MUST | ALU_ACC_CTRL_Zero_Flag_disabled_src | as MVMUL, whose functional model GAPOOL shares: keeping source datums with zero exponent bits is unsupported |
| `math.Int8_math` | `1 if fpu_family(srcA.format.unpacked) == int8 else 0` | MUST | ALU_ACC_CTRL_INT8_math_enabled | integer math; MVMUL then writes 32-bit Dst datums, moves do not |
| `math.Src_format_override` | `0` | MUST | ALU_FORMAT_SPEC_REG_SrcA_val, ALU_FORMAT_SPEC_REG_SrcA_override, ALU_FORMAT_SPEC_REG_SrcB_val, ALU_FORMAT_SPEC_REG_SrcB_override | explicit source formats; off, the formats are the ones the unpacker attached to the bank |

Ordering rules: [CFG-RMWCIB-FPU](#cfg-rmwcib-fpu), [CFG-SETC16-MATH](#cfg-setc16-math), [UNP-SETDVALID](#unp-setdvalid), [FPU-DST-REREAD](#fpu-dst-reread), [FPU-THEN-SFPLOAD](#fpu-then-sfpload), [MOV-BANK-OWNER](#mov-bank-owner), [MOV-B2A-AFTER-MATH](#mov-b2a-after-math), [SFPU-STORE-THEN-FPU](#sfpu-store-then-fpu), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-PACK](#dst-handoff-pack), [DST-PACK-THEN-WRITE](#dst-pack-then-write)

### UNPACR: `unpack_tiles_dst`

Unpacker 0 writes whole tiles from L1 straight to Dst instead of SrcA (32-bit data, which a source register cannot hold). The Matrix Unit is not involved; the data is in Dst for the packer or the Vector Unit.

- Legal only when `dst_format_ok(srcA.format.unpacked)`: the unpacker writes the Dst data types

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `unpack.Input_format[srcA]` | `srcA.format.l1` | MUST | THCON_SEC0_REG0_TileDescriptor | format of the data in L1 (tile descriptor InDataFormat) |
| `unpack.Out_data_format[srcA]` | `srcA.format.unpacked` | MUST | THCON_SEC0_REG2_Out_data_format | format written to the source register; also the unit of the output address and, on Blackhole, the bank's implied format |
| `unpack.Uncompressed[srcA]` | `1` | MUST | THCON_SEC0_REG2_Disable_zero_compress_cntx0 | the input is not zero-compressed; compressed input is unsupported |
| `unpack.Unpack_to_dest` | `1` | MUST | THCON_SEC0_REG2_Unpack_if_sel_cntx0, THCON_SEC0_REG2_Unpack_if_sel_cntx1 | selects Dst instead of SrcA as the output |
| `unpack.SrcA_addr_override` | `0` | MUST | SRCA_SET_SetOvrdWithAddr, SRCA_SET_Base | with it set, silicon writes Row & 0x3CF: rows 16 to 63 of each group of 64 overwrite rows 0 to 15 |
| `unpack.Haloize_mode` | `0` | MUST | THCON_SEC0_REG2_Haloize_mode | transposing while unpacking to Dst is unsupported |
| `unpack.Config_context` | `0` | MUST | UNPACK_MISC_CFG_CfgContextOffset_0 | contexts past 1 are unsupported; the rules here are written for context 0 |

Ordering rules: [UNP-SETDVALID](#unp-setdvalid), [UNP-ZEROSRC](#unp-zerosrc), [UNP-DST-THEN-SRCA](#unp-dst-then-srca), [UNP-DST-SETOVRD](#unp-dst-setovrd), [UNP-BFP2](#unp-bfp2), [MOV-BANK-OWNER](#mov-bank-owner), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-UNPACK](#dst-handoff-unpack), [DST-UNPACK-THEN-PACK](#dst-unpack-then-pack)

### MOVD2A or MOVD2B: `move_dst_to_src`

Move one row or four rows of Dst to SrcA (MOVD2A) or SrcB (MOVD2B): FP32 or BF16 Dst data becomes TF32 or BF16, FP16 and integer-8 data pass through. Used to transpose or re-use results (DEST reuse, transposes, reductions). With 32-bit Dst data, the move reads 32-bit datums when Fp32_dest or Int8_math is set.

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `math.Fp16a_force` | `0` | MUST | FP16A_FORCE_Enable | forcing FP16A is unsupported |
| `math.SrcA_format_explicit` | `1` | SHOULD | DISABLE_IMPLIED_SRCA_FMT_Base | on Blackhole the move takes the format of a bank that may not be valid; the ISA strongly recommends setting DISABLE_IMPLIED_SRCA_FMT for these moves |

Ordering rules: [CFG-RMWCIB-FPU](#cfg-rmwcib-fpu), [CFG-SETC16-MATH](#cfg-setc16-math), [UNP-SETDVALID](#unp-setdvalid), [FPU-DST-REREAD](#fpu-dst-reread), [FPU-THEN-SFPLOAD](#fpu-then-sfpload), [MOV-BANK-OWNER](#mov-bank-owner), [MOV-D2X-FORMAT](#mov-d2x-format), [SFPU-STORE-THEN-FPU](#sfpu-store-then-fpu), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-PACK](#dst-handoff-pack), [DST-HANDOFF-UNPACK](#dst-handoff-unpack), [DST-PACK-THEN-WRITE](#dst-pack-then-write)

### MOVB2D: `copy_srcb_to_dst`

Copy SrcB rows to Dst unchanged, optionally broadcasting a row or column 0 (as a broadcast datacopy needs). On Blackhole, moving only the low 16 bits of 32-bit Dst datums needs Int8_math rather than Fp32_dest (with Fp32_dest set the low half is ORed in, erratum TEN-4245).

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `math.Zero_flag` | `1 if hw(srcB.format.unpacked) != 14` | MUST | ALU_ACC_CTRL_Zero_Flag_disabled_src | with the flag at 0 a datum whose low byte is 0 becomes 0: an exact copy needs it at 1 (integer 8 keeps its value either way) |
| `math.Int8_math` | `0 if not st('math.Fp32_dest')` | MUST | ALU_ACC_CTRL_INT8_math_enabled | a move writes 32-bit Dst datums only with Fp32_dest; Int8_math alone sets the Dst valid bits of the wrong rows (undefined) |
| `math.Fp16a_force` | `0` | MUST | FP16A_FORCE_Enable | forcing FP16A is unsupported |
| `math.Src_format_override` | `0` | MUST | ALU_FORMAT_SPEC_REG_SrcA_val, ALU_FORMAT_SPEC_REG_SrcA_override, ALU_FORMAT_SPEC_REG_SrcB_val, ALU_FORMAT_SPEC_REG_SrcB_override | the move then takes the format the unpacker attached to the bank |

Ordering rules: [CFG-RMWCIB-FPU](#cfg-rmwcib-fpu), [CFG-SETC16-MATH](#cfg-setc16-math), [UNP-SETDVALID](#unp-setdvalid), [FPU-DST-REREAD](#fpu-dst-reread), [FPU-THEN-SFPLOAD](#fpu-then-sfpload), [MOV-THEN-PACK](#mov-then-pack), [MOV-BANK-OWNER](#mov-bank-owner), [SFPU-STORE-THEN-FPU](#sfpu-store-then-fpu), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-PACK](#dst-handoff-pack), [DST-PACK-THEN-WRITE](#dst-pack-then-write)

### MOVB2A: `copy_srcb_to_srca`

Copy one row or four rows of SrcB to SrcA (after a TRNSPSRCB, to bring a transposed block back to SrcA).

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `math.Zero_flag` | `1 if hw(srcB.format.unpacked) != 14` | MUST | ALU_ACC_CTRL_Zero_Flag_disabled_src | with the flag at 0 a datum whose low byte is 0 becomes 0: an exact copy needs it at 1 |

Ordering rules: [CFG-RMWCIB-FPU](#cfg-rmwcib-fpu), [CFG-SETC16-MATH](#cfg-setc16-math), [UNP-SETDVALID](#unp-setdvalid), [FPU-DST-REREAD](#fpu-dst-reread), [FPU-THEN-SFPLOAD](#fpu-then-sfpload), [MOV-BANK-OWNER](#mov-bank-owner), [MOV-B2A-AFTER-MATH](#mov-b2a-after-math), [SFPU-STORE-THEN-FPU](#sfpu-store-then-fpu), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-PACK](#dst-handoff-pack), [DST-PACK-THEN-WRITE](#dst-pack-then-write)

### ZEROACC: `zero_dst`

Mark 1, 16, 256, 512 or 1024 rows of Dst as undefined: the packer then reads them as zero, FPU instructions as their identity (zero, or minus infinity for max pooling). On Blackhole the 16-row mode addresses faces within the half of Dst the row falls in, unless Zeroacc_mode is set.

Parameters: `absolute`: the 16-row mode's face number is absolute rather than within the half of Dst

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `math.Zero_flag_dst` | `0` | MUST | ALU_ACC_CTRL_Zero_Flag_disabled_dst | setting it is unsupported: undefined rows would read as their old contents |
| `math.Zeroacc_mode` | `absolute` | MUST | DEST_ACCESS_CFG_zeroacc_absolute_tile_mode | ZEROACC addresses tiles absolutely |

Ordering rules: [CFG-RMWCIB-FPU](#cfg-rmwcib-fpu), [CFG-SETC16-MATH](#cfg-setc16-math), [UNP-SETDVALID](#unp-setdvalid), [FPU-DST-REREAD](#fpu-dst-reread), [FPU-THEN-SFPLOAD](#fpu-then-sfpload), [MOV-BANK-OWNER](#mov-bank-owner), [SFPU-STORE-THEN-FPU](#sfpu-store-then-fpu), [DST-UNPACK-VS-FPU](#dst-unpack-vs-fpu), [DST-HANDOFF-PACK](#dst-handoff-pack), [DST-PACK-THEN-WRITE](#dst-pack-then-write)

### SFPLOAD or SFPSTORE: `sfpu_dst_access`

The Vector Unit moves datums between Dst and its LRegs in the default format mode (MOD0_FMT_SRCB), which picks 32-bit, BF16 or FP16 from the configuration. The explicit format modes (FP32, BF16, INT32 ...) need none of this; Dst must then hold data of that width.

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `math.SFPU_Fp32` | `1 if st('math.Fp32_dest') else 0` | MUST | ALU_ACC_CTRL_SFPU_Fp32_enabled | in the default mode the Vector Unit reads and writes 32-bit Dst datums only with SFPU_Fp32 set; it must match the width the Matrix Unit and the packer use |
| `math.SFPU_dest_format` | `0` | SHOULD | SFPU_DEST_FMT_Enable, SFPU_DEST_FMT_Base | when enabled, its format replaces SrcB's configured format in choosing BF16 or FP16 |

Ordering rules: [CFG-SETC16-MATH](#cfg-setc16-math), [FPU-THEN-SFPLOAD](#fpu-then-sfpload), [MOV-THEN-PACK](#mov-then-pack), [SFPU-STORE-THEN-FPU](#sfpu-store-then-fpu), [SFPU-SWAP](#sfpu-swap), [SFPU-CONFIG](#sfpu-config), [DST-HANDOFF-PACK](#dst-handoff-pack), [DST-HANDOFF-UNPACK](#dst-handoff-unpack), [DST-PACK-THEN-WRITE](#dst-pack-then-write)

### PACR: `pack_tiles`

Pack whole 16-datum rows of Dst to L1, overwriting it (or adding to it, with L1_acc, for an output format that sums), in the output format, stepping Dst rows with the Y counter. Dst was written by moves or by floating-point math (MVMUL with Int8_math also writes 32-bit datums; not covered here).

Parameters: `relu`: the ReLU setting the caller wants applied

- Legal only when `dst_format_ok(out.format.dest)`

| Field | Must hold | Level | Registers | Why |
| --- | --- | --- | --- | --- |
| `math.Stochastic_rounding` | `(0, 0, 0)` | MUST | ALU_ROUNDING_MODE_Fpu_srnd_en, ALU_ROUNDING_MODE_Gasket_srnd_en, ALU_ROUNDING_MODE_Packer_srnd_en | stochastic rounding is unsupported; in the packer's BFP conversion it is biased and can turn a datum into zero |
| `pack.Out_data_format` | `out.format.l1` | MUST | THCON_SEC0_REG1_Out_data_format | format written to L1 |
| `pack.Dest_read_32b` | `1 if st('math.Fp32_dest') else 0` | MUST | PCK_DEST_RD_CTRL_Read_32b_data | the packer reads Dst at the width the Matrix Unit wrote it: 32-bit with Fp32_dest |
| `pack.Ystride` | `16 * addr_unit(st('pack.In_data_format'))` | MUST | PCK0_ADDR_CTRL_XY_REG_0_Ystride | a Dst row is 16 datums, and the packer divides its Dst address by the datum size of In_data_format |
| `pack.Exp_threshold_en` | `0` | MUST | THCON_SEC0_REG1_Exp_threshold_en | exponent thresholding is unsupported |
| `pack.L1_acc` | `0 if not l1_acc_sums(out.format.l1)` | MUST | THCON_SEC0_REG1_Pack_L1_Acc, PACK_GLOBAL_CFG_CTL_pack_disable_fast_tile_end_drain | with L1_acc set the packer adds into L1, a sum only for the output formats l1_acc_sums names; for any other format the result is not a sum |
| `pack.Relu` | `relu` | MUST | STACC_RELU_ApplyRelu, STACC_RELU_ReluThreshold | ReLU on pack |
| `pack.Dest_format_override` | `0` | MUST | ALU_FORMAT_SPEC_REG_Dstacc_val, ALU_FORMAT_SPEC_REG_Dstacc_override | explicit Dst format override; off |

Ordering rules: [MOV-THEN-PACK](#mov-then-pack), [DST-PACK-THEN-WRITE](#dst-pack-then-write), [DST-UNPACK-THEN-PACK](#dst-unpack-then-pack)

## Ordering rules

### CFG-WRCFG

- **First:** WRCFG
- **Then:** an instruction that reads the configuration WRCFG wrote
- **MUST:** at least one instruction between them (any Tensix NOP)
- **Otherwise:** the consumer may read the old value
- ISA: WormholeB0/TensixTile/TensixCoprocessor/WRCFG.md § "Instruction scheduling"

### CFG-SHIFTMASK

- **First:** CFGSHIFTMASK
- **Then:** an instruction other than a configuration-unit instruction that reads the configuration it wrote
- **MUST:** at least one NOP between them
- **Otherwise:** the consumer may read the old value
- ISA: TensixTile/TensixCoprocessor/CFGSHIFTMASK.md § "Instruction scheduling"

### CFG-STREAMWRCFG

- **First:** STREAMWRCFG
- **Then:** any instruction that consumes what it wrote, or another configuration-unit instruction
- **SHOULD:** STALLWAIT after the STREAMWRCFG (or use LOADREG then WRCFG instead)
- **Otherwise:** later configuration writes can overtake it (hardware bug), and a non-configuration consumer can read the old value
- ISA: TensixTile/TensixCoprocessor/STREAMWRCFG.md § "Instruction scheduling"

### CFG-RDCFG

- **First:** RDCFG
- **Then:** an instruction that reads the GPR RDCFG wrote
- **MUST:** not the next instruction; STALLWAIT for the configuration unit (B7 with C12) is the safe way
- **Otherwise:** the consumer reads the GPR's old value
- ISA: TensixTile/TensixCoprocessor/RDCFG.md § "Instruction scheduling"

### CFG-RMWCIB-FPU

- **First:** RMWCIB of the zero flag, the explicit SrcA format or Fp32_enabled
- **Then:** Matrix Unit instructions
- **MUST:** nothing; each Matrix Unit instruction uses the values written before it in the thread's stream
- **Otherwise:** (no hazard; listed so that no STALLWAIT is added where none is needed)
- ISA: TensixTile/TensixCoprocessor/RMWCIB.md § "Instruction scheduling"

### CFG-SETC16-MATH

- **First:** SETC16 of DEST_TARGET_REG_CFG_MATH_Offset or ADDR_MOD_DST_SEC
- **Then:** Matrix Unit and Vector Unit instructions
- **MUST:** nothing; the instruction right after the SETC16 uses the new value
- **Otherwise:** (no hazard)
- ISA: TensixTile/TensixCoprocessor/SETC16.md § "Instruction scheduling"

### CFG-STATE-ID

- **First:** reset
- **Then:** any Tensix instruction
- **MUST:** SETC16 of CFG_STATE_ID_StateID once after reset; no instruction fused in the same RISCV bundle after it may depend on the new value
- **Otherwise:** Auto TTSync misbehaves (hardware bug)
- ISA: TensixTile/TensixCoprocessor/SETC16.md § "Instruction scheduling"

### UNP-SETDVALID

- **First:** UNPACR to a bank
- **Then:** SETDVALID that hands the bank to the Matrix Unit
- **MUST:** STALLWAIT B0 with C1 (SrcA) or C2 (SrcB) between them; across threads, synchronize with the unpacking thread instead
- **Otherwise:** the Matrix Unit gets the bank with only the datums written so far
- ISA: WormholeB0/TensixTile/TensixCoprocessor/SETDVALID.md § "Instruction scheduling"

### UNP-ZEROSRC

- **First:** UNPACR to a bank
- **Then:** ZEROSRC that clears that bank
- **MUST:** STALLWAIT B6 with C1 and/or C2 (the unpackers that may still be writing) before the ZEROSRC
- **Otherwise:** datums of the unpack land after the clear and stay in the bank
- ISA: WormholeB0/TensixTile/TensixCoprocessor/ZEROSRC.md § "Instruction scheduling"

### UNP-DST-THEN-SRCA

- **First:** UNPACR on unpacker 0 to Dst
- **Then:** UNPACR on unpacker 0 to SrcA
- **MUST:** STALLWAIT B3 (or B0) with C1 before the second UNPACR; a configuration write in between is not enough
- **Otherwise:** the last writes of the first unpack also land in SrcA (Blackhole)
- ISA: WormholeB0/TensixTile/TensixCoprocessor/UNPACR_Regular.md § "Instruction scheduling"

### UNP-DST-SETOVRD

- **First:** UNPACR to Dst
- **Then:** SETC16 that sets SetOvrdWithAddr back to 1
- **MUST:** STALLWAIT B7 with C1 before the SETC16
- **Otherwise:** the unpack's remaining writes go to Row & 0x3CF and overwrite rows 0 to 15 of each group of 64
- ISA: WormholeB0/TensixTile/TensixCoprocessor/UNPACR_Regular.md § "Instruction scheduling"

### UNP-BFP2

- **First:** UNPACR with OutDataFormat BFP2 (or BFP8, BFP4, FP8, INT8)
- **Then:** UNPACR on the same unpacker with any other OutDataFormat (or BFP2)
- **MUST:** STALLWAIT B3 (or B0) with C1 (C2 for unpacker 1) before the later UNPACR
- **Otherwise:** undefined; the last 32 datums are not written, or writes go past the end, or the unpacker hangs (Blackhole bug)
- ISA: WormholeB0/TensixTile/TensixCoprocessor/UNPACR_Regular.md § "Instruction scheduling"

### FPU-DST-REREAD

- **First:** a Matrix Unit instruction that writes or accumulates into an 8x16 block of Dst
- **Then:** a Matrix Unit instruction that reads that block
- **SHOULD:** nothing for correctness (hardware stalls for five cycles); loop over at least six distinct blocks to avoid the stall
- **Otherwise:** the thread stalls
- ISA: TensixTile/TensixCoprocessor/Dst.md § "Instruction scheduling"

### FPU-THEN-SFPLOAD

- **First:** a Matrix Unit instruction that writes Dst
- **Then:** SFPLOAD of the same rows
- **MUST:** at least three unrelated Tensix instructions between them, or STALLWAIT B8 with C4
- **Otherwise:** SFPLOAD reads the old contents
- ISA: TensixTile/TensixCoprocessor/SFPLOAD.md § "Instruction scheduling"

### MOV-THEN-PACK

- **First:** MOVA2D or MOVB2D
- **Then:** PACR or SFPLOAD of the rows it wrote
- **MUST:** STALLWAIT with C7 and B2 (before PACR) or B8 (before SFPLOAD)
- **Otherwise:** the move's write can land later than three cycles, after the read
- ISA: WormholeB0/TensixTile/TensixCoprocessor/MOVB2D.md § "Instruction scheduling"

### MOV-BANK-OWNER

- **First:** an UNPACR (or UNPACR_NOP clear) of the bank the Matrix Unit uses next
- **Then:** MOVD2A, MOVD2B or MOVB2A into that bank
- **MUST:** the move must not run before the Matrix Unit owns the bank; these moves do not wait for it
- **Otherwise:** undefined; which write survives depends on timing
- ISA: WormholeB0/TensixTile/TensixCoprocessor/MOVD2B.md § "Instruction scheduling"

### MOV-B2A-AFTER-MATH

- **First:** MVMUL, DOTPV, ELWADD, ELWSUB, ELWMUL, GAPOOL or GMPOOL
- **Then:** MOVB2A
- **MUST:** STALLWAIT B6 with C4 (Blackhole) before the MOVB2A; counting instructions or NOPs is not reliable
- **Otherwise:** undefined if MOVB2A starts exactly three cycles after; an internal queue entry is lost and later Dst writes go to wrong rows or are dropped
- ISA: WormholeB0/TensixTile/TensixCoprocessor/MOVB2A.md § "Instruction scheduling"

### MOV-D2X-FORMAT

- **First:** configuration
- **Then:** MOVD2A or MOVD2B
- **SHOULD:** set DISABLE_IMPLIED_SRCA_FMT (SrcA_format_explicit) on Blackhole
- **Otherwise:** the format of an invalid bank is ill-specified
- ISA: WormholeB0/TensixTile/TensixCoprocessor/MOVD2B.md § "Instruction scheduling"

### SFPU-STORE-THEN-FPU

- **First:** SFPSTORE
- **Then:** a Matrix Unit instruction on the same rows (MOVD2A, MOVD2B, MOVA2D ...)
- **MUST:** at least one instruction between them, or STALLWAIT B6 with C11
- **Otherwise:** the Matrix Unit can get to Dst first when the SFPSTORE is held by an SFPMAD stall
- ISA: TensixTile/TensixCoprocessor/Dst.md § "Instruction scheduling"

### SFPU-MAD-RESULT

- **First:** SFPMAD (or another instruction that writes its result a cycle late)
- **Then:** SFPAND or SFPOR with USE_VB, SFPIADD, SFPSHFT, SFPCONFIG, SFPSETEXP/SFPSETMAN/SFPSETSGN without ARG_IMM, SFPSWAP (other than SWAP mode), or SFPSHFT2 shuffle modes reading its result; or any consumer inside an SFPLOADMACRO sequence
- **MUST:** an SFPNOP between them
- **Otherwise:** the automatic stall misses these reads and the consumer reads the old value
- ISA: TensixTile/TensixCoprocessor/SFPMAD.md § "Instruction scheduling"

### SFPU-SWAP

- **First:** SFPSWAP
- **Then:** the next Vector Unit instruction
- **MUST:** nothing outside SFPLOADMACRO (hardware stalls one cycle); inside SFPLOADMACRO, account for its two cycles
- **Otherwise:** inside a macro, the next instruction collides with its second cycle
- ISA: TensixTile/TensixCoprocessor/SFPSWAP.md § "Instruction scheduling"

### SFPU-CONFIG

- **First:** SFPCONFIG that changes LaneConfig.DISABLE_BACKDOOR_LOAD
- **Then:** the next Vector Unit instruction
- **MUST:** an SFPNOP between them if the old and new values would behave differently
- **Otherwise:** the next instruction may see either value
- ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPCONFIG.md § "Instruction scheduling"

### DST-UNPACK-VS-FPU

- **First:** Matrix Unit instructions that write Dst (or an UNPACR to Dst)
- **Then:** an UNPACR to Dst (or Matrix Unit instructions), on any thread, even into the other half of Dst
- **MUST:** the issuing thread waits for the first with STALLWAIT C4 (C1 after an unpack) before the second starts, e.g. B1 with C4 before its SEMPOST
- **Otherwise:** the two writes merge (bitwise OR into one row) and the intended rows keep their old contents
- ISA: TensixTile/TensixCoprocessor/Dst.md § "Instruction scheduling"

### DST-HANDOFF-PACK

- **First:** Matrix Unit (and Vector Unit) instructions that write a half of Dst
- **Then:** SEMPOST that hands the half to the packer on another thread (on another thread)
- **MUST:** STALLWAIT B1 with C4 (and C11 if the Vector Unit wrote) before the SEMPOST; no further padding is needed
- **Otherwise:** the packer reads rows before the results are in Dst
- ISA: TensixTile/TensixCoprocessor/Dst.md § "Instruction scheduling"

### DST-HANDOFF-UNPACK

- **First:** UNPACR to Dst
- **Then:** SEMPOST that lets another thread read those rows (SFPLOAD, MOVD2A, MOVD2B), or the same thread's own reads (on another thread)
- **MUST:** STALLWAIT B1 with C1 before the SEMPOST (or before the reads)
- **Otherwise:** readers get to the half between two rows of the unpack and read old contents
- ISA: TensixTile/TensixCoprocessor/Dst.md § "Instruction scheduling"

### DST-PACK-THEN-WRITE

- **First:** PACR of rows of Dst
- **Then:** a Matrix Unit instruction, SFPSTORE or ZEROACC that writes those rows
- **MUST:** STALLWAIT B6 and B8 with C3 before the write; across threads, the packing thread waits (B1) before its SEMGET or SEMPOST; no number of NOPs is enough
- **Otherwise:** the packer reads some of the new values
- ISA: TensixTile/TensixCoprocessor/Dst.md § "Instruction scheduling"

### DST-UNPACK-THEN-PACK

- **First:** UNPACR to Dst
- **Then:** PACR of the rows it wrote
- **MUST:** STALLWAIT B2 with C1 before the PACR
- **Otherwise:** the packer reads the old contents of the rows the unpack writes first
- ISA: TensixTile/TensixCoprocessor/Dst.md § "Instruction scheduling"

### DST-RISCV-ORDER

- **First:** Tensix instructions issued by a thread
- **Then:** a RISCV store (to a semaphore or to L1) from the same core
- **MUST:** a RISCV store is not ordered after the thread's earlier Tensix instructions; use a STALLWAIT before a Tensix SEMPOST instead
- **Otherwise:** the other side sees the signal before the results
- ISA: TensixTile/TensixCoprocessor/Dst.md § "Instruction scheduling"

### SEM-AFTER-WORK

- **First:** a Tensix instruction whose completion a semaphore should signal
- **Then:** SEMPOST, SEMGET or SEMINIT
- **MUST:** STALLWAIT B1 with the conditions of the units that must finish
- **Otherwise:** the semaphore changes while the work is still running
- ISA: WormholeB0/TensixTile/TensixCoprocessor/SEMPOST.md § "Instruction scheduling"

### WAIT-CONDITIONS

- **First:** STALLWAIT
- **Then:** (its own conditions)
- **MUST:** do not use conditions C6 and C9; include the block bit that matches each condition (C1/C2 with B3, C3 with B2, C4 with B6, C11 with B8, C12 with B7)
- **Otherwise:** C6 and C9 are unsupported; without the matching block bit, new instructions keep flowing into the unit being waited for
- ISA: TensixTile/TensixCoprocessor/STALLWAIT.md § "Condition mask"

## NoC, RISCV memory ordering and Ethernet

### NOC-ALIGN-L1

- **About:** a read or write request with a length, between L1 addresses
- **MUST:** source and destination addresses congruent mod 16
- **Otherwise:** undefined behaviour
- ISA: WormholeB0/NoC/Alignment.md § "When `NOC_AT_LEN_BE` contains a length"

### NOC-ALIGN-DRAM

- **About:** a read from DRAM (or any non-L1, non-MMIO address) into L1
- **MUST:** the two addresses congruent mod 64 on Blackhole (mod 32 on Wormhole); writes from L1 to DRAM need mod 16
- **Otherwise:** undefined behaviour
- ISA: NoC/Alignment.md § "Differences on Blackhole"

### NOC-ALIGN-MMIO

- **About:** a request whose source or destination is an MMIO address (>= 0xFF00_0000 in Tensix and Ethernet tiles)
- **MUST:** 4-byte aligned addresses, length 4 (or not crossing an aligned 4-byte boundary, see the table)
- **Otherwise:** undefined behaviour
- ISA: WormholeB0/NoC/Alignment.md § "When `NOC_AT_LEN_BE` contains a length"

### NOC-ALIGN-ATOMIC

- **About:** atomic requests
- **MUST:** the target is an L1 address of a Tensix or Ethernet tile, the operation stays within an aligned 16-byte region, and a response address (NOC_CMD_RESP_MARKED) is a 4-byte aligned L1 address
- **Otherwise:** undefined behaviour
- ISA: WormholeB0/NoC/Alignment.md § "When `NOC_AT_LEN_BE` contains atomic opcode and operands"

### NOC-INLINE-L1

- **About:** write requests with NOC_CMD_WR_INLINE to an L1 address
- **MUST:** do not use them on Blackhole; use an ordinary 4-byte write from L1 instead (inline writes to MMIO stay safe)
- **Otherwise:** if the L1 port is busy, the receiving NIU stops accepting requests on that NoC until reset (hardware bug)
- ISA: NoC/MemoryMap.md § "`NOC_CTRL`"

### NOC-L1-ACC

- **About:** NOC_CMD_L1_ACC_AT_EN (accumulate into L1 instead of writing)
- **MUST:** always 0
- **Otherwise:** hardware bug; the accumulation is not safe
- ISA: NoC/MemoryMap.md § "`NOC_CTRL`"

### NOC-CMD-BUSY

- **About:** reconfiguring an NIU request initiator
- **MUST:** read the low bit of NOC_CMD_CTRL and write no field of the initiator until it reads 0
- **Otherwise:** the request in flight is corrupted
- ISA: NoC/MemoryMap.md § "`NOC_CMD_CTRL`"

### NOC-FIFO-FULL

- **About:** NOC_CMD_CTRL with the NIU request FIFOs enabled
- **MUST:** check that the initiator's byte of CMD_BUF_AVAIL is non-zero before each write to NOC_CMD_CTRL (or never queue more than 16)
- **Otherwise:** the request is silently discarded and never counted
- ISA: NoC/MemoryMap.md § "NIU Request FIFOs"

### NOC-LINKED

- **About:** multi-request transactions (NOC_CMD_VC_LINKED)
- **MUST:** every request of the transaction goes to the same destination tile (or rectangle, with the same NOC_CMD_BRCST_XY); end it with a request without the flag
- **Otherwise:** complete NoC failure, or the NIU can no longer initiate any request
- ISA: NoC/MemoryMap.md § "`NOC_CTRL`"

### NOC-SPLIT

- **About:** requests longer than 16384 bytes (split automatically)
- **MUST:** after writing 1 to NOC_CMD_CTRL, write NOC_CMD_CTRL of no initiator at the same NIU until it reverts to 0
- **Otherwise:** the split request is disturbed
- ISA: NoC/Counters.md § "Automatic request splitting"

### NOC-BRCST-SELF

- **About:** a broadcast whose rectangle contains only the initiating tile
- **MUST:** never initiate it (unless NOC_CMD_BRCST_SRC_INCLUDE is 1 and NOC_CMD_PATH_RESERVE is 0)
- **Otherwise:** it never completes, and every later broadcast from that NIU stays stuck behind it
- ISA: NoC/MemoryMap.md § "`NOC_CTRL`"

### NOC-BRCST-RESERVE

- **About:** broadcasts with NOC_CMD_PATH_RESERVE
- **MUST:** keep other broadcasts off the routers it passes through while it is in flight (e.g. wait for each such broadcast to complete); without path reservation, software must avoid deadlocking traffic patterns itself
- **Otherwise:** a refused reservation two or more hops away can lose a flit and hang the NoC (hardware bug)
- ISA: NoC/MemoryMap.md § "`NOC_CTRL`"

### NOC-BRCST-MASKS

- **About:** broadcast receiver masks (ROUTER_CFG_1, ROUTER_CFG_3)
- **MUST:** keep the mask bits of non-Tensix and fused-off columns set, the same at every router on both NoCs
- **Otherwise:** a clock-gated tile in the rectangle stalls the broadcast forever
- ISA: NoC/README.md § "Broadcast receivers"

### NOC-BRCST-COUNT

- **About:** completion of a non-posted broadcast
- **MUST:** count one acknowledgement per tile that receives it (tiles opted out by the masks send none)
- **Otherwise:** waiting for the wrong number of acknowledgements hangs or returns early
- ISA: NoC/README.md § "Broadcast receivers"

### NOC-SELF-OVERLAP

- **About:** a request whose source and destination are in the same L1 and overlap without being identical
- **MUST:** split it into non-overlapping requests (highest addresses first when moving up), waiting for each
- **Otherwise:** the overlapping destination bytes get unpredictable values
- ISA: WormholeB0/NoC/Ordering.md § "Source and destination in the same L1"

### NOC-ORDER-BYTES

- **About:** the bytes of one write packet to L1
- **MUST:** do not poll the end of a packet as a sign that the rest has arrived; on Blackhole the four 16-byte streams of each 64 bytes are unordered
- **Otherwise:** the flag is seen before earlier bytes are written
- ISA: NoC/Ordering.md § "Differences on Blackhole"

### NOC-ORDER-WRITE-THEN-FLAG

- **About:** a data write followed by a write or atomic increment that signals it (to L1 or to MMIO)
- **MUST:** wait for the data write's acknowledgement (NOC_CMD_RESP_MARKED) before sending the signal
- **Otherwise:** the atomic or MMIO write can be performed before every byte of the data is in L1, even on the same virtual channel
- ISA: WormholeB0/NoC/Ordering.md § "Ordering properties of two packets"

### NOC-ORDER-VC

- **About:** ordering between two requests
- **MUST:** two packets are ordered only if they share the route and the virtual channel at every hop (NOC_CMD_VC_STATIC, NOC_CMD_VC_LINKED, or the order of writes to NOC_CMD_CTRL); responses are never ordered; across NoCs only waiting for the response orders
- **Otherwise:** requests are reordered or interleaved
- ISA: WormholeB0/NoC/Ordering.md § "Ordering properties of two packets"

### NOC-STRONGER

- **About:** any ordering stronger than the above
- **MUST:** issue the request, wait for its response, then issue the next
- **Otherwise:** no other mechanism orders them
- ISA: WormholeB0/NoC/Ordering.md § "Stronger ordering"

### NOC-COUNTERS

- **About:** knowing that requests have completed
- **MUST:** use the NIU counters (all responses of a set, not individual ones); a write's source bytes have all been read once NIU_MST_WRITE_REQS_OUTGOING_ID of its transaction ID reads 0 or its acknowledgement arrived; do not read NIU_MST_RD_DATA_WORD_RECEIVED
- **Otherwise:** the source is overwritten while still being read, or completion is assumed too early
- ISA: NoC/Counters.md § "Write requests with `NOC_CMD_WR_INLINE=false`"

### RV-NOC-SOURCE

- **About:** a RISCV store to L1 followed by a NoC write that sends those bytes
- **MUST:** read the last store back (lw of the same address) and consume the value before the store to NOC_CMD_CTRL
- **Otherwise:** the NoC can read the source bytes before the store is processed and send the old value
- ISA: TensixTile/BabyRISCV/MemoryOrdering.md § "Instructing the NoC"

### RV-NOC-REUSE

- **About:** a RISCV store to the source bytes of a NoC write already issued
- **MUST:** wait until the NoC has read them (NIU_MST_WRITE_REQS_OUTGOING_ID of the transaction ID reads 0, or the acknowledgement arrived)
- **Otherwise:** the NoC sends the new bytes
- ISA: TensixTile/BabyRISCV/MemoryOrdering.md § "Instructing the NoC"

### RV-CFG-THEN-INSTR

- **About:** a RISCV store to Tensix GPRs or configuration, then a store that pushes a Tensix instruction that reads it
- **MUST:** Auto TTSync, or read the store back before pushing, or push a STALLWAIT with C10 in between (RISCV T only)
- **Otherwise:** the instruction can execute before the configuration write takes effect
- ISA: TensixTile/BabyRISCV/MemoryOrdering.md § "Enforcing stronger ordering"

### RV-FENCE

- **About:** fence between a store and a later access to another memory region
- **MUST:** a fence only drains the store queue; to know a store was processed, read it back from the same region
- **Otherwise:** the two requests can still be processed out of order
- ISA: TensixTile/BabyRISCV/MemoryOrdering.md § "Fences"

### RV-COUNTER-READ

- **About:** reading an NIU counter right after writing NOC_CMD_CTRL
- **MUST:** apply the RISCV memory-ordering rules so the read is not reordered, and allow for the counter updating a few cycles after the write arrives
- **Otherwise:** the counter is read before it counts the request
- ISA: NoC/Counters.md § "NIU Counters"

### ETH-ORDER

- **About:** TT-link writes between chips
- **MUST:** packets from one TX queue take effect in order; different TX queues are unordered; a flag polled by the receiver must sit within one aligned 16-byte unit
- **Otherwise:** a flag written to two units can be seen half-updated; packets of different queues interleave
- ISA: EthernetTile/EthernetTxRx.md § "Ordering of TT-link writes"

### ETH-STRICT

- **About:** reading data after seeing the flag that follows it from the same TX queue
- **SHOULD:** for a strict guarantee, after seeing the flag wait for ETH_RXQ_OUTSTANDING_WR_CNT of the receiving RX queue to read 0
- **Otherwise:** the last 16-byte units of the earlier data can become visible slightly after the flag
- ISA: EthernetTile/EthernetTxRx.md § "Ordering of TT-link writes"

### ETH-TX-ALIGN

- **About:** TT-link L1 write packets
- **MUST:** source and destination L1 addresses 16-byte aligned, size a multiple of 16; MMIO writes 4 bytes, 4-byte aligned
- **Otherwise:** the transfer is malformed
- ISA: EthernetTile/EthernetTxRx.md § "TX Queue Memory Map"

### ETH-TX-CMD

- **About:** issuing TX queue commands
- **MUST:** after writing ETH_TXQ_CMD, write it again only once ETH_TXQ_STATUS_CMD_ONGOING_BIT shows the command was accepted (observing RISCV memory ordering when reading it straight after)
- **Otherwise:** the command is lost or corrupted
- ISA: EthernetTile/EthernetTxRx.md § "`ETH_TXQ_CMD`"

### ETH-QUEUES

- **About:** which queues carry what
- **MUST:** TX queue 2 sends neither TT-link MMIO writes nor NoC Overlay packets, RX queue 2 receives no TT-link MMIO writes; at most one RX queue configured for MMIO writes and one for Overlay packets
- **Otherwise:** those packets are not handled
- ISA: EthernetTile/EthernetTxRx.md § "RX Queues"

## Every instruction, from the ISA

Extracted mechanically from each instruction page; `when` is the enclosing condition in the page's functional model. Where an instruction also appears above, the requirements above come first.

### ADCs (concept)

Packer and unpacker instructions assume the presence of the following global variable:

- UNSUPPORTED (do not rely on it): On both Wormhole and Blackhole, an ADC instruction with a non-zero ThreadOverride (SETADC, SETADCXY, SETADCZW, INCADCXY, INCADCZW, ADDRCRXY or ADDRCRZW; ThreadOverride itself is UnsupportedFunctionality) isn't kept apart from the instructions of the thread whose ADCs it names. (Overriding another thread's ADCs)

ISA: WormholeB0/TensixTile/TensixCoprocessor/ADCs.md

### ADDDMAREG

Performs addition between two Tensix GPRs, or between a Tensix GPR and an unsigned 6-bit immediate. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): The RightImm6 variant is UnsupportedFunctionality, and its use is strongly discouraged; use the RightReg variant, with the constant in a GPR, instead. (`ADDDMAREG` (Perform addition on GPRs))
- UNSUPPORTED (do not rely on it): RightImm6 variant (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/ADDDMAREG.md

### ADDRCRXY

ADDRCRXY (Manipulate some ADC X and Y counters) Unit: Miscellaneous Unit.

- UNSUPPORTED (do not rely on it): Use of ThreadOverride is UnsupportedFunctionality and is strongly discouraged. (Syntax)
- UNSUPPORTED (do not rely on it) when `(ThreadOverride)`: Wormhole and Blackhole hardware behave as below (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/ADDRCRXY.md

### ADDRCRZW

ADDRCRZW (Manipulate some ADC Z and W counters) Unit: Miscellaneous Unit.

- UNSUPPORTED (do not rely on it): Use of ThreadOverride is UnsupportedFunctionality and is strongly discouraged. (Syntax)
- UNSUPPORTED (do not rely on it) when `(ThreadOverride)`: Wormhole and Blackhole hardware behave as below (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/ADDRCRZW.md

### ATCAS

Block execution of the Tensix thread until a 32-bit field in L1 contains a particular 4-bit value, then atomically change that field to contain a new 4-bit value. The instruction completes execution once the Scalar Unit has received confirmation that the change has been made in L1, at which point the thread's next instruction can execute. Note that the Scalar Unit remains busy for the duration of the instruction, and that repeated requests are made through the ThCon L1 access port until the comparison succeeds, making this a fairly heavyweight instruction - the facilities of the Sync Unit should be used instead where possible. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`ATCAS` (L1 atomic compare and set))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it): Address must be in L1 (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/ATCAS.md

### ATGETM

Atomically acquire a Tensix mutex for the current thread. The thread will be blocked from issuing subsequent Tensix instructions until the mutex has been acquired. Once the thread no longer needs the mutex, it should use ATRELM to release it, which will allow other threads to acquire it. Unit: Sync Unit.

- UNDEFINED (never do it) when `(Index == 1 || Index > 4)`: if (Index == 1 || Index > 4) { // No mutex has this index, so the instruction never leaves the Wait Gate and the thread hangs. UndefinedBehavior(); (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mutex[Index].HeldBy == CurrentThread)`: if (Mutex[Index].HeldBy == CurrentThread) { NonContractualBehavior { (Functional model)

ISA: TensixTile/TensixCoprocessor/ATGETM.md

### ATINCGET

Atomically increments an integer in L1, whose width is between 1 and 32 bits, by an arbitrary amount. The original value of the integer (from before the increment) is returned to a Tensix GPR. The instruction completes execution as soon as the atomic-request has been sent towards L1, at which point the thread's next instruction can execute. Note that until the atomic-request subsequently reaches L1, clients other than the Scalar Unit will not observe the change to memory. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`ATINCGET` (Atomically increment an integer in L1))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it): Address must be in L1 (Functional model)

- Scheduling: Various mechanisms exist to wait for the original value to be written to the GPR, including STALLWAIT (with condition bit C0), FLUSHDMA (with condition bit C0), and RISCV TTSync. In _most_ cases it also suffices to just let some cycles elapse, for example by issuing 24 DMANOP instructions after ATINCGET, though such an approach is inherently racy.

ISA: WormholeB0/TensixTile/TensixCoprocessor/ATINCGET.md

### ATINCGETPTR

A FIFO is usually controlled by two counters, with those two counters typically called the read pointer and the write pointer. For a FIFO with capacity 2<sup>N</sup>, these counters are both unsigned <code>N+1</code>-bit integers. When two counters of this form (†) exist as adjacent values in L1, this instruction can do one of four things: Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`ATINCGETPTR` (Atomically push or pop FIFO control counters in L1))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it): Address must be in L1 (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/ATINCGETPTR.md

### ATRELM

Atomically release a Tensix mutex held by the current thread. The thread should have previously used ATGETM to acquire the mutex. Unit: Sync Unit.

- UNDEFINED (never do it) when `(Index == 1 || Index > 4)`: if (Index == 1 || Index > 4) { // No mutex has this index, so the instruction never leaves the Wait Gate and the thread hangs. UndefinedBehavior(); (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(not (Mutex[Index].HeldBy == CurrentThread))`: Mutex[Index].HeldBy = Nobody; } else { NonContractualBehavior { (Functional model)

ISA: TensixTile/TensixCoprocessor/ATRELM.md

### ATSWAP

Write up to 128 bits from GPRs to L1, using a mask to specify which 16-bit granules get written. The instruction completes execution as soon as the write-request has been sent towards L1, at which point the thread's next instruction can execute. Note that until the write-request subsequently reaches L1, clients other than the Scalar Unit will not observe the write. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`ATSWAP` (L1 128b store at 16b granularity))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it): Address must be in L1 (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/ATSWAP.md

### BITWOPDMAREG

Performs a bitwise and/or/xor operation between two Tensix GPRs, or between a Tensix GPR and an unsigned 6-bit immediate. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`BITWOPDMAREG` (Perform bitwise and/or/xor on GPRs))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it): case BITWOPDMAREG_MODE_OR : ResultVal = LeftVal | RightVal; break; case BITWOPDMAREG_MODE_XOR: ResultVal = LeftVal ^ RightVal; break; default: UndefinedBehavior(); break; (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/BITWOPDMAREG.md

### BackendConfiguration (concept)

Instruction descriptions assume the presence of the global variables Config and ThreadConfig, which along with ConfigDualWrite are mapped (one immediately after the other) into the address space of RISCV B / T0 / T1 / T2 starting at address TENSIX_CFG_BASE:

- UNSUPPORTED (do not rely on it): Reads from ConfigDualWrite are UnsupportedFunctionality; in practice, a read from ConfigDualWrite[j] is equivalent to reading from Config[0][j]. (Tensix Backend Configuration)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): A write to Config or ThreadConfig (by any instruction, or by RISCV) keeps those bits and drops the others, which then read back as zero; setting a bit which belongs to no field is NonContractualBehavior. (Tensix Backend Configuration)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): This happens for writes by RISCV store instructions and by WRCFG, but not for RMWCIB: it changes the stored value without seeding anything, which software should not rely on (NonContractualBehavior). (Special cases)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): This happens for writes by RISCV store instructions and by WRCFG, but not for RMWCIB: it changes the stored mask without invalidating anything, which software should not rely on (NonContractualBehavior). (Special cases)
- UNSUPPORTED (do not rely on it): Setting Disable_trisc or Disable_ncrisc is UnsupportedFunctionality. (Special cases)
- UNSUPPORTED (do not rely on it): The RISCV cores are not designed to operate with a partially disabled branch predictor, so software should leave these fields set to false; setting any of them is UnsupportedFunctionality. (Special cases)

ISA: TensixTile/TensixCoprocessor/BackendConfiguration.md

### CFGSHIFTMASK

Mutate 32 bits of thread-agnostic backend configuration using one of the SCRATCH_SEC[].val configuration registers. The current thread's CFG_STATE_ID_StateID determines which configuration bank is written to. This instruction cannot be used to write to ThreadConfig (see SETC16 for that). Unit: Configuration Unit.

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0), `SCRATCH_SEC`

- UNSUPPORTED (do not rely on it): Any other value of these fields is UnsupportedFunctionality, and its use is strongly discouraged: it has no known usage. (`CFGSHIFTMASK` (Mutate thread-agnostic backend configuration))
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(CfgIndex >= (CFG_STATE_SIZE*4))`: ```c if (CfgIndex >= (CFG_STATE_SIZE*4)) { NonContractualBehavior { (Functional model)
- UNSUPPORTED (do not rely on it) when `(MaskMode != 1 || AluMode != 3 || MaskWidth != 31 || RotateAmt != 0)`: No known usage (Functional model)

- Scheduling: Software must ensure that the instruction immediately after CFGSHIFTMASK is not trying to consume the configuration written by the CFGSHIFTMASK instruction. A NOP instruction can be inserted to ensure this (any kind of Tensix NOP suffices, though plain NOP is conventional). A NOP instruction does not need to be inserted if the consuming instruction is another Configuration Unit instruction, as the pipeline insertion rules of the Configuration Unit will already ensure that an idle cycle is inserted if necessary.

ISA: TensixTile/TensixCoprocessor/CFGSHIFTMASK.md

### CLEARDVALID

The SrcA and/or SrcB banks currently being used by the Matrix Unit (FPU) are given to the Unpackers, and then the Matrix Unit (FPU) is optionally flipped to using the other SrcA and/or SrcB bank. Unit: Matrix Unit (FPU).

- UNSUPPORTED (do not rely on it): This mode is UnsupportedFunctionality and its use is strongly discouraged, as it will typically result in nondeterministic hangs. (`CLEARDVALID` (Give `SrcA` / `SrcB` banks to Unpackers))
- UNSUPPORTED (do not rely on it) when `(Reset)`: Reset is unsafe and drops SrcA/B banks: see https://github.com/tenstorrent/tt-metal/issues/22383 (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/CLEARDVALID.md

### CLREXPHIST

Resets the exponent histogram of all four packers. Unit: Matrix Unit (FPU).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`CLREXPHIST` (Reset packer exponent histograms))
- UNSUPPORTED (do not rely on it): Use of this instruction is UnsupportedFunctionality. (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/CLREXPHIST.md

### CMPDMAREG

Performs an unsigned comparison (less than, greater than, or equal) between two Tensix GPRs, or between a Tensix GPR and an unsigned 6-bit immediate. The result is a single bit (true or false). Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`CMPDMAREG` (Perform comparison on GPRs))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it): case CMPDMAREG_MODE_LT: ResultVal = LeftVal <  RightVal; break; case CMPDMAREG_MODE_EQ: ResultVal = LeftVal == RightVal; break; default: UndefinedBehavior(); break; (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/CMPDMAREG.md

### ConfigurationUnit (concept)

The Configuration Unit can read or write backend configuration. Its WRCFG and RDCFG instructions access the same GPRs as the Scalar Unit (ThCon). The instructions executed by the Configuration Unit are:

ISA: TensixTile/TensixCoprocessor/ConfigurationUnit.md

### DMANOP

Does nothing other than occupying the Scalar Unit (ThCon) for one cycle. Unit: Scalar Unit (ThCon).

Functional model (from the ISA):

```c
// Causes no effects
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/DMANOP.md

### DOTPV

This instruction is identical to MVMUL, except that it lacks the BroadcastSrcBRow option (BroadcastSrcBRow is always taken to be false). MVMUL should always be used in preference to this instruction. Unit: Matrix Unit (FPU).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage, and MVMUL does everything it does. (`DOTPV` (`Dst += SrcB @ SrcA` matrix multiply))
- UNSUPPORTED (do not rely on it): Use of this instruction is UnsupportedFunctionality. (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/DOTPV.md

### Dst (concept)

The Dst register can be viewed as either having 1024 rows and 16 columns of 16-bit data, or 512 rows and 16 columns of 32-bit data. Instruction descriptions use Dst16b for the former, and Dst32b for the latter. In either case, the underlying storage is the same:

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0), `DEST_ACCESS_CFG_remap_addrs` (config word 220), `DEST_ACCESS_CFG_swizzle_32b` (config word 220), `RISC_DEST_ACCESS_CTRL_SEC`

- UNSUPPORTED (do not rely on it): Use of this bit in software is UnsupportedFunctionality because the resulting UnpredictableValue semantics can lead to difficult-to-diagnose issues. (`Dst`)
- UNDEFINED (never do it): In particular, ZEROACC doesn't give the Vector Unit (SFPU) zeros: SFPLOAD of an undefined row is UndefinedBehavior, so software that wants zeros in Dst for the Vector Unit to read must write them, e.g. with SFPSTORE. (`Dst`)
- UNSUPPORTED (do not rely on it): The nature of this mapping varies based on the Tensix backend configuration settings RISC_DEST_ACCESS_CTRL_SEC[].{no_swizzle, unsigned_int, fmt}; setting no_swizzle is UnsupportedFunctionality. (RISCV access to `Dst`)
- UNSUPPORTED (do not rely on it): No known usage (RISCV access to `Dst`)
- UNDEFINED (never do it): break; default: UndefinedBehavior(); (RISCV access to `Dst`)
- UNSUPPORTED (do not rely on it): No known usage (RISCV access to `Dst`)
- UNDEFINED (never do it): break; default: UndefinedBehavior(); (RISCV access to `Dst`)
- UNSUPPORTED (do not rely on it): No known usage (RISCV access to `Dst`)
- UNDEFINED (never do it): } default: UndefinedBehavior(); (RISCV access to `Dst`)
- UNSUPPORTED (do not rely on it): No known usage (RISCV access to `Dst`)
- UNDEFINED (never do it): break; default: UndefinedBehavior(); (RISCV access to `Dst`)
- UNSUPPORTED (do not rely on it): No known usage (RISCV access to `Dst`)
- UNDEFINED (never do it): break; default: UndefinedBehavior(); (RISCV access to `Dst`)
- UNSUPPORTED (do not rely on it): No known usage (RISCV access to `Dst`)
- UNDEFINED (never do it): break; default: UndefinedBehavior(); (RISCV access to `Dst`)

- Scheduling: After issuing a Matrix Unit (FPU) instruction which writes to Dst, then for the next five cycles, the aligned 8x16 block of Dst containing that write cannot be read. If a thread presents a Matrix Unit (FPU) instruction which wants to read from that block, then hardware will automatically stall the thread for an appropriate number of cycles. In particular, for instructions which accumulate onto Dst (such as MVMUL, GAPOOL, DOTPV, GMPOOL, ELWMUL), software needs to be looping over at least six distinct 8x16 blocks of Dst to avoid being stalled. Additionally, if using multiple fidelity phases, with one loop over blocks of Dst and one loop over fidelity phases, then the fidelity loop should be the _outer_ loop to avoid being stalled.
- Scheduling: In addition, each half of Dst (either rows 0 through 511 of DstBits, or rows 512 through 1023) is only accessed by one client at a time, where the clients are the Matrix Unit (FPU), the Vector Unit (SFPU), the unpackers, the packers, and RISCV. While one client has an access in progress against a half of Dst, the other clients will wait before accessing that half. The accesses tracked in this way are Matrix Unit (FPU) instructions which access Dst (including MOVD2A and MOVD2B, which only read it), Vector Unit (SFPU) SFPLOAD and SFPSTORE instructions, unpacks to Dst, PACR instructions, and RISCV accesses to Dst. The wait lasts until the access in progress has finished, rather than for a fixed number of cycles. This keeps two clients from accessing the same half of Dst at the same time; it does not replace the instruction scheduling rules of individual instructions, such as SFPLOAD's.
- Scheduling: An SFPSTORE scheduled via SFPLOADMACRO is the exception: the Vector Unit (SFPU) holds a half of Dst for a fixed seven cycles after each SFPLOAD, SFPSTORE or SFPLOADMACRO into it, and a scheduled store writes Dst about three cycles after its SFPLOADMACRO plus its delay. So a store scheduled with a delay of 5, 6 or 7 cycles, or one whose delay counts instructions and is still waiting for them, can write after the other clients have been let back into that half. Each half of Dst takes one write per cycle into each of its two groups of rows (the rows whose DstBits row, Adj16(Row) or Adj32(Row) as above, has bit 4 clear, and the rows whose DstBits row has bit 4 set), and the Vector Unit's write wins: if the store writes in the same cycle as a Matrix Unit (FPU) instruction or an unpack writes rows of the same half and group, that write is lost, all of it in that group, even though it targets other rows. With DEST_ACCESS_CFG at zero the group is bit 4 of a Dst16b row or bit 3 of a Dst32b row, and DEST_ACCESS_CFG_remap_addrs and DEST_ACCESS_CFG_swizzle_32b change which rows share a group: with remap_addrs, bit 5 of a Dst16b row or bit 4 of a Dst32b row; with swizzle_32b (which leaves Dst16b rows alone), bit 4 XOR bit 2 of a Dst32b row, or bit 5 XOR bit 2 with remap_addrs too. So with swizzle_32b, an instruction which writes an aligned group of eight Dst32b rows has rows in both groups of rows, and only its rows in the store's group are lost. A Matrix Unit (FPU) instruction that reads the store's rows before the store writes reads their old contents. For example, an SFPLOADMACRO whose store has a delay of 7 cycles, followed by a MOVB2D of one row into the same half and group anywhere from zero to six instructions later, loses the MOVB2D's write, and a MOVD2B of the store's rows in the same place moves their old contents. To avoid this, a Matrix Unit (FPU) instruction or unpack which accesses that half of Dst should come at least 4 + Delay cycles after an SFPLOADMACRO whose store counts cycles, and after the SFPNOPs that drain a schedule which counts instructions, plus two more instructions. If the other client is on another thread, the thread that issued the SFPLOADMACRO drains its schedule before handing the half over, as it does for any Dst access. An unpack to Dst also meets the store from the other side: it writes Dst some 16 cycles after its UNPACR and claims its half only as it writes, so an SFPLOADMACRO issued shortly after an UNPACR to Dst takes the half first, and the unpack's write, held back for the seven cycles, can then land in the same cycle as a store with a delay of 7 cycles and be lost (with a shorter delay the store can instead write before the unpack, the reverse of their order). Waiting for the unpacker before the SFPLOADMACRO, e.g. STALLWAIT with block bit B8 and condition C1 (or with block bit B1 before a SEMPOST, if another thread issues the SFPLOADMACRO), avoids this.
- Scheduling: An access is tracked from when it starts rather than from when its instruction is issued, so an access issued just after another can start first. A PACR reads Dst a few rows at a time, each read an access of its own, and a read that finds the Vector Unit (SFPU) using its half waits until the Vector Unit stops. So a Matrix Unit (FPU) instruction, an SFPSTORE or a ZEROACC issued after a PACR can write rows of Dst that the PACR has yet to read, and once a stream of Vector Unit instructions (e.g. one replayed by REPLAY) gets to the half first, the PACR reads the rest of its rows only after the stream ends, seeing everything the stream wrote to them. No number of instructions between the two makes this safe: a PACR, then an ELWADD into the same rows with up to 2 instructions between them packs some of the ELWADD's results (with 3 or more, none); a PACR of 64 rows of 32-bit Dst data to FP32 or BFP8, then a replayed stream of SFPLOAD, SFPMUL, SFPSTORE over the same 64 rows, packs what the stream wrote in its last 4 rows when nothing comes between them, and in up to its last 8 rows with up to 4 instructions between them when the NoC is also writing to L1. In the other direction, a PACR issued shortly after an UNPACR to Dst can read the old contents of the rows the unpack writes first (seen with up to 10 instructions between them, not with 12 or more). To reuse rows that a PACR reads, wait for the packer first, e.g. STALLWAIT with block bits B6 and B8 and condition C3; to pack rows that an unpack to Dst wrote, wait for the unpacker first, e.g. STALLWAIT with block bit B2 and condition C1. If the two instructions are on different threads, the thread that issued the first one waits before handing the rows over, e.g. STALLWAIT with block bit B1 before its SEMGET or SEMPOST.
- Scheduling: A Matrix Unit (FPU) instruction pushed immediately after an SFPSTORE, with no instruction between them, can get to Dst first when the SFPSTORE is held back by SFPMAD's automatic stall (it stores an LReg that an SFPMAD just before it writes): a MOVD2A or MOVD2B then moves the rows' old contents, and a MOVA2D writing the same rows has its result overwritten by the SFPSTORE. One instruction of any kind between the two (NOP, SFPNOP, SETRWC, INCRWC and STALLWAIT were tried) was enough in every case tried; a STALLWAIT with block bit B6 and condition C11 orders them regardless.
- Scheduling: Unpacks to Dst and Matrix Unit (FPU) instructions share one write path into Dst, which the tracking of halves above doesn't cover. If an UNPACR to Dst writes in the same cycle as a Matrix Unit instruction writes its results, even into the other half of Dst, the two writes merge: the row at the bitwise OR of their two rows gets the bitwise OR of their data, and the rows they were meant to write keep their old contents (unless one of them is that row). So an unpack to Dst and Matrix Unit instructions which write Dst must not overlap: before an unpack to Dst starts, the thread that issued the Matrix Unit instructions waits for them with STALLWAIT condition C4 (e.g. with block bit B1 before its SEMPOST), and before Matrix Unit instructions follow an unpack to Dst, the thread that issued the unpack waits for it with condition C1. A RISCV write (to a semaphore, or to L1) isn't ordered after the Tensix instructions its thread issued earlier, so it can't take the place of that wait. For example, a math thread that ends a block of MVMULs into one half of Dst and then lets another thread unpack partial sums into the other half, without waiting, can lose the results of its last MVMULs.
- Scheduling: So to hand a half of Dst that Matrix Unit (FPU) instructions wrote to a packer on another thread, that wait is all the thread needs: STALLWAIT with block bit B1 and condition C4 (and C11 if Vector Unit (SFPU) instructions also wrote the half), then SEMPOST. A SEMPOST behind that wait is seen only once those instructions' results are in Dst, so no further delay (NOPs or other padding) is needed, whatever the number of fidelity phases and whether Dst holds 16-bit or 32-bit data; the same wait before a SEMPOST that lets another thread unpack to Dst keeps the unpack's writes clear of the Matrix Unit's. With 32-bit data, the two halves are Dst32b rows 0 through 255 and rows 256 through 511 (Adj32 maps row 256 to DstBits row 512).
- Scheduling: Another thread's reads of rows that an unpack to Dst writes need the unpacker's wait too. The unpack holds its half of Dst only while it writes each row, so an SFPLOAD, MOVD2A or MOVD2B from another thread can get to the half between two of its rows and read the old contents of the rows still to come (e.g. an UNPACR of 1024 FP32 datums to 32-bit Dst followed straight away by a SEMPOST, and on the other thread a SEMWAIT on that semaphore, then SFPLOADs of the rows: up to 24 of the 64 rows read old; with four such UNPACRs before the SEMPOST, all of the last one's rows). So the thread that issued the unpack waits for it before handing the rows over: STALLWAIT with block bit B1 and condition C1, then SEMPOST. Once C1 is met, the unpack's writes are in Dst, and no further delay is needed. The thread that issued the unpack needs the same wait before reading the rows itself, as its own reads can also get to the half between two of the unpack's rows: an SFPLOAD of the last four rows pushed right behind an UNPACR of 1024 FP32 datums to 32-bit Dst (only a SETADCXX between them) reads their old contents, and SFPLOADs of every row of an UNPACR of 2048 FP32 datums, first rows or last rows first, read old in its last 8 to 12 rows (4 with four SFPNOPs between them, none with fifteen). Put STALLWAIT with block bits B6 and B8 and condition C1 between the UNPACR and an SFPLOAD, MOVD2A or MOVD2B of its rows.

ISA: TensixTile/TensixCoprocessor/Dst.md

### ELWADD

An aligned 8x16 block of SrcA is added element-wise to an aligned 8x16 block of SrcB, and the result either assigned to an aligned 8x16 block of Dst or added element-wise to an aligned 8x16 block of Dst. Broadcasting is supported on the SrcB operand; any 1x16 row can be broadcasted up to 8x16 and/or column 0 can be broadcasted to all columns. Unit: Matrix Unit (FPU).

Reads configuration: `ALU_ACC_CTRL_Fp32_enabled` (config word 1), `ALU_ACC_CTRL_INT8_math_enabled` (config word 1), `ALU_ACC_CTRL_Zero_Flag_disabled_src` (config word 2), `ALU_FORMAT_SPEC_REG0_SrcA` (config word 1), `ALU_FORMAT_SPEC_REG1_SrcB` (config word 1), `ALU_FORMAT_SPEC_REG_SrcA_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcA_val` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_val` (config word 0), `CFG_STATE_ID_StateID` (thread word 0), `CLR_DVALID_SrcA_Disable` (thread word 7), `CLR_DVALID_SrcB_Disable` (thread word 7), `DEST_REGW_BASE_Base` (config word 6), `DEST_TARGET_REG_CFG_MATH_Offset` (thread word 1), `DISABLE_IMPLIED_SRCA_FMT_Base` (thread word 2), `DISABLE_IMPLIED_SRCB_FMT_Base` (thread word 3), `FIDELITY_BASE_Phase` (thread word 11), `FP16A_FORCE_Enable` (thread word 55)

- UNSUPPORTED (do not rely on it) when `(ThreadConfig[CurrentThread].FP16A_FORCE_Enable)`: No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it) when `(!FlushDenormals)`: Asymmetric "keep SrcB denormals" mode that cannot represent 0.0 should not be used (Functional model)
- UNSUPPORTED (do not rely on it) when `(FidelityPhase)`: ELWADD/SUB should not be used with FidelityPhase (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/ELWADD.md

### ELWMUL

An aligned 8x16 block of SrcA is multiplied element-wise with an aligned 8x16 block of SrcB, and the result added element-wise to an aligned 8x16 block of Dst. Broadcasting is supported on the SrcB operand; any 1x16 row can be broadcasted up to 8x16 and/or column 0 can be broadcasted to all columns. The hardware multipliers consume at most 5 bits of SrcA magnitude/mantissa and at most 7 bits of SrcB magnitude/mantissa, so software may wish to execute up to four separate fidelity phases, subject to the precision of the input data and the desired output precision. To get the effect of Dst = SrcA * SrcB (i.e. = rather than +=), ZEROACC can be used prior to ELWMUL, as ELWMUL reads undefined rows as zero. Unit: Matrix Unit (FPU).

Reads configuration: `ALU_ACC_CTRL_Fp32_enabled` (config word 1), `ALU_ACC_CTRL_INT8_math_enabled` (config word 1), `ALU_ACC_CTRL_Zero_Flag_disabled_src` (config word 2), `ALU_FORMAT_SPEC_REG0_SrcA` (config word 1), `ALU_FORMAT_SPEC_REG1_SrcB` (config word 1), `ALU_FORMAT_SPEC_REG_SrcA_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcA_val` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_val` (config word 0), `CFG_STATE_ID_StateID` (thread word 0), `CLR_DVALID_SrcA_Disable` (thread word 7), `CLR_DVALID_SrcB_Disable` (thread word 7), `DEST_REGW_BASE_Base` (config word 6), `DEST_TARGET_REG_CFG_MATH_Offset` (thread word 1), `DISABLE_IMPLIED_SRCA_FMT_Base` (thread word 2), `DISABLE_IMPLIED_SRCB_FMT_Base` (thread word 3), `FIDELITY_BASE_Phase` (thread word 11), `FP16A_FORCE_Enable` (thread word 55)

- UNSUPPORTED (do not rely on it) when `(ThreadConfig[CurrentThread].FP16A_FORCE_Enable)`: No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it) when `(!FlushDenormals)`: Asymmetric "keep SrcB denormals" mode that cannot represent 0.0 should not be used (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/ELWMUL.md

### ELWSUB

An aligned 8x16 block of SrcB is subtracted element-wise from an aligned 8x16 block of SrcA, and the result either assigned to an aligned 8x16 block of Dst or added element-wise to an aligned 8x16 block of Dst. Broadcasting is supported on the SrcB operand; any 1x16 row can be broadcasted up to 8x16 and/or column 0 can be broadcasted to all columns. Unit: Matrix Unit (FPU).

ISA: WormholeB0/TensixTile/TensixCoprocessor/ELWSUB.md

### FLUSHDMA

One or more assorted conditions are selected using a bitmask, and until all of the selected conditions are simultaneously met, the thread executing FLUSHDMA will be stalled, as will any other thread attempting to execute a Scalar Unit (ThCon) instruction. In almost every case, it is preferable to use STALLWAIT (with the same condition mask, and all bits of the block mask set), as STALLWAIT will not block other threads from issuing Scalar Unit (ThCon) instructions. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage, and STALLWAIT should be used instead. (`FLUSHDMA` (Occupy Scalar Unit until assorted conditions met))
- UNSUPPORTED (do not rely on it): No known usage; use STALLWAIT instead (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/FLUSHDMA.md

### GAPOOL

This instruction is almost identical to MVMUL, except that it lacks the BroadcastSrcBRow option (BroadcastSrcBRow is always taken to be false), and Dst / SrcB are both 4x16 matrices rather than 8x16 matrices. The alignment restriction on SrcB is the same as for MVMUL though, so the 4x16 SrcB matrix is the top half of an aligned 8x16 matrix. The alignment restriction on Dst is however slightly laxer; it only needs to be an aligned 4x16 matrix. There are a few cases where this instruction can do something that MVMUL can't, but outside of those, software is encouraged to use MVMUL instead, as MVMUL achieves 2x the operations per second of GAPOOL. Unit: Matrix Unit (FPU).

ISA: WormholeB0/TensixTile/TensixCoprocessor/GAPOOL.md

### GATESRCRST

There is a one-slot operand cache between SrcB and the Matrix Unit (FPU). This instruction will forcibly invalidate the cache. It should only be required if there are hardware bugs in the cache invalidation logic. Unit: Matrix Unit (FPU).

ISA: WormholeB0/TensixTile/TensixCoprocessor/GATESRCRST.md

### GMPOOL

An aligned 16x16 block of SrcA is reduced to a single 1x16 row by performing max along every column. An element-wise max is then performed between this 1x16 row and a 1x16 row from Dst, with the result written back to Dst. The row of Dst must be the top row of an aligned 4x16 block, and zero will be written to the other rows of the block. To get the effect of avoiding the element-wise max with Dst, ZEROACC can be used prior to GMPOOL, as GMPOOL reads undefined rows as minus infinity (i.e. all bits set). When operating on floating-point data, the SrcA matrix is element-wise scaled before the max operation, where the matrix of scaling factors is formed by starting with a 1x16 row of SrcB (the top row of some aligned 8x16 block), taking just the exponents (i.e. element-wise exp2 ∘ floor ∘ log2), transposing that row to form a 16x1 column, and then broadcasting that column to a 16x16 matrix. If software does not want scaling, it should ensure that this 1x16 row of SrcB contains the value 1.0 in all datums. Unit: Matrix Unit (FPU).

Reads configuration: `ALU_ACC_CTRL_Fp32_enabled` (config word 1), `ALU_ACC_CTRL_INT8_math_enabled` (config word 1), `ALU_FORMAT_SPEC_REG0_SrcA` (config word 1), `ALU_FORMAT_SPEC_REG1_SrcB` (config word 1), `ALU_FORMAT_SPEC_REG_SrcA_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcA_val` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_val` (config word 0), `CFG_STATE_ID_StateID` (thread word 0), `CLR_DVALID_SrcA_Disable` (thread word 7), `CLR_DVALID_SrcB_Disable` (thread word 7), `DEST_REGW_BASE_Base` (config word 6), `DEST_TARGET_REG_CFG_MATH_Offset` (thread word 1), `DISABLE_IMPLIED_SRCA_FMT_Base` (thread word 2), `DISABLE_IMPLIED_SRCB_FMT_Base` (thread word 3), `FP16A_FORCE_Enable` (thread word 55)

- UNSUPPORTED (do not rely on it) when `(ThreadConfig[CurrentThread].FP16A_FORCE_Enable)`: No known usage, confidence in specification below is weak (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/GMPOOL.md

### INCADCXY

INCADCXY (Increment some ADC X and Y counters) Unit: Miscellaneous Unit.

- UNSUPPORTED (do not rely on it): Use of ThreadOverride is UnsupportedFunctionality and is strongly discouraged. (Syntax)
- UNSUPPORTED (do not rely on it) when `(ThreadOverride)`: Wormhole and Blackhole hardware behave as below (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/INCADCXY.md

### INCADCZW

INCADCZW (Increment some ADC Z and W counters) Unit: Miscellaneous Unit.

- UNSUPPORTED (do not rely on it): Use of ThreadOverride is UnsupportedFunctionality and is strongly discouraged. (Syntax)
- UNSUPPORTED (do not rely on it) when `(ThreadOverride)`: Wormhole and Blackhole hardware behave as below (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/INCADCZW.md

### INCRWC

INCRWC (Increment RWC SrcA / SrcB / Dst counters) Unit: Matrix Unit (FPU).

Functional model (from the ISA):

```c
auto& RWC = RWCs[CurrentThread];
if (SrcACr) {
  RWC.SrcA_Cr += SrcAInc;
  RWC.SrcA = RWC.SrcA_Cr;
} else {
  RWC.SrcA += SrcAInc;
}
if (SrcBCr) {
  RWC.SrcB_Cr += SrcBInc;
  RWC.SrcB = RWC.SrcB_Cr;
} else {
  RWC.SrcB += SrcBInc;
}
if (DstCr) {
  RWC.Dst_Cr += DstInc;
  RWC.Dst = RWC.Dst_Cr;
} else {
  RWC.Dst += DstInc;
}
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/INCRWC.md

### LOADIND

Read between 8 and 128 bits from L1 to Tensix GPR(s). The instruction completes execution as soon as the read-request has been sent towards L1, at which point the thread's next instruction can execute. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`LOADIND` (L1 read to GPR))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it): Address must be in L1 (Functional model)

- Scheduling: Various mechanisms exist to wait for the read to have completed, including STALLWAIT (with condition bit C0), FLUSHDMA (with condition bit C0), and RISCV TTSync. In _most_ cases it also suffices to just let some cycles elapse, for example by issuing seven DMANOP instructions after LOADIND, though such an approach is inherently racy.

ISA: WormholeB0/TensixTile/TensixCoprocessor/LOADIND.md

### LOADREG

Read 32 bits from a small window of the MMIO address space, placing the result into a Tensix GPR. The instruction completes execution as soon as the read-request has been sent towards the MMIO device, at which point the thread's next instruction can execute. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`LOADREG` (MMIO register read to GPR))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it) when `(uintptr_t(Addr) < 0xFFB11000)`: uint32_t* Addr = 0xFFB00000 + (AddrLo << 2); if (uintptr_t(Addr) < 0xFFB11000) { UndefinedBehavior(); (Functional model)

- Scheduling: Various mechanisms exist to wait for the read to have completed, including STALLWAIT (with condition bit C0), FLUSHDMA (with condition bit C0), and RISCV TTSync. In _most_ cases it also suffices to just let some cycles elapse, for example by issuing seven DMANOP instructions after LOADREG, though such an approach is inherently racy.

ISA: WormholeB0/TensixTile/TensixCoprocessor/LOADREG.md

### LReg (concept)

Vector Unit (SFPU) instructions assume the presence of the following global variable:

ISA: WormholeB0/TensixTile/TensixCoprocessor/LReg.md

### MOP

The MOP Expander removes this instruction from the instruction stream, and replaces it with a different sequence of up to 32639 instructions. The sequence is based on one of two possible templates; template 0 uses a mixture of pre-programmed configuration and Count1 and MaskLo, whereas template 1 exclusively uses pre-programmed configuration. RISCV B cannot use this instruction, as the point where it pushes instructions is after the MOP Expander.

ISA: WormholeB0/TensixTile/TensixCoprocessor/MOP.md

### MOPExpander (concept)

The Tensix frontend contains one so-called MOP Expander per Tensix thread. Once appropriately configured, a MOP expander allows a single incoming MOP (macro-op) instruction to be expanded out to a long sequence of instructions (up to 32639 on Wormhole, and more on Blackhole, which uses wider iteration counts), though typical configuration might result in something more like 10 to 100 instructions.

- UNSUPPORTED (do not rely on it): InnerCount = MopCfg[1] & 1023 if OuterOverride := (Instruction.Bits >> 10) & 1023: # instruction bits [19:10] UnsupportedFunctionality() # No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it): OuterCount = OuterOverride if InnerOverride := Instruction.Bits & 1023: # instruction bits [9:0] UnsupportedFunctionality() # No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it): # because Loop0Last / Loop1Last override the last iteration. if IsNop(StartOp) and InnerCount == 0 and not IsNop(EndOp0): UnsupportedFunctionality() # No plausible utility, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it): OuterCount += 1 # Hardware bug elif TTArchitecture == Blackhole and IsNop(StartOp) and InnerCount == 0 and not IsNop(EndOp1): UnsupportedFunctionality() # Expands to nothing on its own, but straight after another MOP the inner loop runs anyway (Functional model)
- UNDEFINED (never do it): Each instance of MopCfg is mapped into the address space of one RISCV core as if it were uint32_t[9], starting at address TENSIX_MOP_CFG_BASE, though the address range is **write-only**: attempting to read it from RISCV triggers UndefinedBehavior. (Configuration)
- UNSUPPORTED (do not rely on it): Use of these override fields has not been validated and is therefore UnsupportedFunctionality. (Configuration)

ISA: WormholeB0/TensixTile/TensixCoprocessor/MOPExpander.md

### MOP_CFG

MOP instructions using template 0 usually want to specify a 32-bit mask, but the MOP instruction only has space for 16 bits of the mask. MOP_CFG is used prior to such a MOP to specify the high 16 bits of the mask.

ISA: WormholeB0/TensixTile/TensixCoprocessor/MOP_CFG.md

### MOVA2D

Move one row of datums from SrcA to Dst, or move an aligned block of eight rows of datums from SrcA to Dst. To bridge the gap between SrcA data types and Dst data types, TF32 / BF16 in SrcA can be converted to FP32 in Dst, and any of BF16 / FP16 / Integer "8" in SrcA can be passed through unchanged to Dst. If used with care, software can also use a pair of MOVA2D instructions to lanewise combine two spans of 16-bit data in SrcA to form a single span of 32-bit data in Dst. Unit: Matrix Unit (FPU).

Reads configuration: `ALU_ACC_CTRL_Fp32_enabled` (config word 1), `ALU_ACC_CTRL_INT8_math_enabled` (config word 1), `ALU_ACC_CTRL_Zero_Flag_disabled_src` (config word 2), `ALU_FORMAT_SPEC_REG0_SrcA` (config word 1), `ALU_FORMAT_SPEC_REG_SrcA_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcA_val` (config word 0), `CFG_STATE_ID_StateID` (thread word 0), `DEST_REGW_BASE_Base` (config word 6), `DEST_TARGET_REG_CFG_MATH_Offset` (thread word 1), `DISABLE_IMPLIED_SRCA_FMT_Base` (thread word 2), `FP16A_FORCE_Enable` (thread word 55)

- UNSUPPORTED (do not rely on it) when `(ThreadConfig[CurrentThread].FP16A_FORCE_Enable)`: No known usage, confidence in specification below is weak (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(UseDst32bLo && !UseDst32b)`: if (UseDst32bLo && !UseDst32b) { // Data is written as below, but DstRowValid is updated at the wrong row (see below) NonContractualBehavior(); (Functional model)
- UNDEFINED (never do it) when `(not (UseDst32bLo && !UseDst32b))`: DstRowValid update addressing is incorrect in this case (Functional model)
- UNSUPPORTED (do not rely on it) when `(not (Move8Rows)) and ((TTArchitecture == Blackhole) && (AddrMod & 1))`: // copies the aligned group of four rows of SrcA to the aligned group of four rows of Dst, // setting the DstRowValid of exactly those four rows (and AddrMod still advances the RWCs). UnsupportedFunctionality(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(not (Move8Rows)) and (SrcRow & 0x10)`: // Erratum (Wormhole and Blackhole): in practice, SrcA rows 16 through 31 and 48 through 63 move // as zeros. The eight-row form is unaffected. UnsupportedFunctionality(); (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(UseDst32b) and (UseDst32bLo) and (TTArchitecture == Blackhole)`: if (TTArchitecture == Blackhole) { // HW erratum TEN-4245: the low 16 bits also get Val16b (see below). NonContractualBehavior(); (Functional model)
- UNDEFINED (never do it) when `(UseDst32b) and (UseDst32bLo) and (not (TTArchitecture == Blackhole))`: Wormhole behavior is unlikely to be useful (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): This is NonContractualBehavior; software should keep bit 2 of DstRow clear for eight-row moves. (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): This is NonContractualBehavior; to write the low halves of Dst32b rows, software should set ALU_ACC_CTRL_INT8_math_enabled (which, unlike ALU_ACC_CTRL_Fp32_enabled, does not turn the move into a TF32 move). (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): This is NonContractualBehavior; to write only the low halves of Dst32b rows, software should set ALU_ACC_CTRL_INT8_math_enabled in place of ALU_ACC_CTRL_Fp32_enabled (see above). (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): This is NonContractualBehavior; to write the low halves of Dst32b rows on Wormhole, software should set ALU_ACC_CTRL_Fp32_enabled or ALU_ACC_CTRL_INT8_math_enabled. (Functional model)

- Scheduling: If MOVA2D is used, then for the next three cycles, software should avoid reading from the region of Dst which was written to. To partially enforce this, if a thread presents an instruction from the following list (regardless of where in Dst it might access), hardware will automatically stall the thread for an appropriate number of cycles: MOVD2A, MOVD2B, ELWMUL, MVMUL, DOTPV, GMPOOL, GAPOOL, MFCONV3S1, CONV3S1, MPOOL3S1, APOOL3S1, CONV3S2, MPOOL3S2, APOOL3S2.
- Scheduling: PACR and SFPLOAD are not in this list, and if the Matrix Unit (FPU) is still working on earlier instructions from the thread when the thread issues MOVA2D, its write to Dst can happen later than three cycles after the thread issues it. Software can use STALLWAIT (with condition code C7, and block bit B2 for PACR or B8 for SFPLOAD) to wait for it; see Dst and SFPLOAD.

ISA: WormholeB0/TensixTile/TensixCoprocessor/MOVA2D.md

### MOVB2A

Move one row of datums from SrcB to SrcA, or move an aligned block of four rows of datums from SrcB to SrcA. Unit: Matrix Unit (FPU).

Reads configuration: `ALU_ACC_CTRL_Zero_Flag_disabled_src` (config word 2), `ALU_FORMAT_SPEC_REG1_SrcB` (config word 1), `ALU_FORMAT_SPEC_REG_SrcB_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_val` (config word 0), `CFG_STATE_ID_StateID` (thread word 0), `DISABLE_IMPLIED_SRCB_FMT_Base` (thread word 3)

- UNSUPPORTED (do not rely on it) when `(Move4Rows) and (SrcARow & 3)`: // In practice (Wormhole and Blackhole) the SrcA rows are not aligned down: the move writes SrcA rows // starting at SrcARow (the SrcB rows are still aligned down). UnsupportedFunctionality(); (Functional model)
- UNDEFINED (never do it): If unpacker 0 writes that bank (an UNPACR, or an UNPACR_NOP that clears it) before giving it to the Matrix Unit, and MOVB2A runs before the Matrix Unit has the bank, then which of the two writes survives depends on timing, and the result is UndefinedBehavior. (Instruction scheduling)
- UNDEFINED (never do it): MOVB2A must not start exactly three cycles after the Matrix Unit (FPU) starts an MVMUL, DOTPV, ELWADD, ELWSUB, ELWMUL, GAPOOL or GMPOOL; doing so is UndefinedBehavior. (Instruction scheduling)

- Scheduling: MOVB2A does not wait at the Wait Gate for SrcA[MatrixUnit.SrcABank].AllowedClient == SrcClient::MatrixUnit: it writes the bank that MatrixUnit.SrcABank selects even while the Unpackers own it, which is the bank unpacker 0 writes next. If unpacker 0 writes that bank (an UNPACR, or an UNPACR_NOP that clears it) before giving it to the Matrix Unit, and MOVB2A runs before the Matrix Unit has the bank, then which of the two writes survives depends on timing, and the result is UndefinedBehavior. This includes an unpacker instruction issued before MOVB2A, even from the same thread, as the Unpackers can finish it after MOVB2A writes. Software should first make sure the Matrix Unit has the bank: with STALLWAIT (block bit B6 and condition code C10, or C7 on Blackhole), with an earlier instruction from the same thread that waits for it (e.g. MOVA2D or ELWADD), or by having the thread that issued the unpacker's instructions wait for that unpacker to finish (STALLWAIT condition C1) before it signals this thread. If the Unpackers give the bank without writing it (SETDVALID, or the UNPACR_NOP that only gives it), what MOVB2A wrote is still there once the Matrix Unit has the bank.
- Scheduling: If MOVB2A is used, then on the next cycle, the only instructions that the Matrix Unit (FPU) can accept are MOVD2A and MOVB2A. If a thread presents any other Matrix Unit (FPU) instruction, then hardware will automatically stall the thread for one cycle. On Blackhole, this restriction instead applies for the next two cycles, and the automatic stall is for up to two cycles.
- Scheduling: MOVB2A must not start exactly three cycles after the Matrix Unit (FPU) starts an MVMUL, DOTPV, ELWADD, ELWSUB, ELWMUL, GAPOOL or GMPOOL; doing so is UndefinedBehavior. In practice, one entry of an internal queue is lost for good, after which the Dst writes of later instructions from that list can go to the wrong rows or be dropped. As the Matrix Unit (FPU) can start an instruction later than the thread issues it, counting instructions (or NOPs) between the two is not a reliable way to avoid this; one reliable way is to use STALLWAIT (with block bit B6 and condition code C7, or C4 on Blackhole) prior to MOVB2A.

ISA: WormholeB0/TensixTile/TensixCoprocessor/MOVB2A.md

### MOVB2D

Move one row of datums from SrcB to Dst, or move an aligned block of four rows of datums from SrcB to Dst, or broadcast one row of SrcB to an aligned block of eight rows of Dst. Furthermore, within each row, there can optionally be broadcasting of column 0 to all columns. To bridge the gap between SrcB data types and Dst data types, TF32 / BF16 in SrcB can be converted to FP32 in Dst, and any of BF16 / FP16 / Integer "8" in SrcB can be passed through unchanged to Dst. If used with care, software can also use a pair of MOVB2D instructions to lanewise combine two spans of 16-bit data in SrcB to form a single span of 32-bit data in Dst. Unit: Matrix Unit (FPU).

Reads configuration: `ALU_ACC_CTRL_Fp32_enabled` (config word 1), `ALU_ACC_CTRL_INT8_math_enabled` (config word 1), `ALU_ACC_CTRL_Zero_Flag_disabled_src` (config word 2), `ALU_FORMAT_SPEC_REG0_SrcA` (config word 1), `ALU_FORMAT_SPEC_REG1_SrcB` (config word 1), `ALU_FORMAT_SPEC_REG_SrcA_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcA_val` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_val` (config word 0), `CFG_STATE_ID_StateID` (thread word 0), `DEST_REGW_BASE_Base` (config word 6), `DEST_TARGET_REG_CFG_MATH_Offset` (thread word 1), `DISABLE_IMPLIED_SRCA_FMT_Base` (thread word 2), `DISABLE_IMPLIED_SRCB_FMT_Base` (thread word 3), `FP16A_FORCE_Enable` (thread word 55)

- UNSUPPORTED (do not rely on it) when `(ThreadConfig[CurrentThread].FP16A_FORCE_Enable)`: No known usage, confidence in specification below is weak (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(UseDst32bLo && !UseDst32b)`: if (UseDst32bLo && !UseDst32b) { // Data is written as below, but DstRowValid is updated at the wrong row (see below) NonContractualBehavior(); (Functional model)
- UNDEFINED (never do it) when `(not (UseDst32bLo && !UseDst32b))`: DstRowValid update addressing is incorrect in this case (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(UseDst32b) and (UseDst32bLo) and (TTArchitecture == Blackhole)`: if (TTArchitecture == Blackhole) { // HW erratum TEN-4245: the low 16 bits also get Val16b (see below). NonContractualBehavior(); (Functional model)
- UNDEFINED (never do it) when `(UseDst32b) and (UseDst32bLo) and (not (TTArchitecture == Blackhole))`: Wormhole behavior is unlikely to be useful (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): This is NonContractualBehavior: software should not read rows a four-row MOVB2D marked this way before writing them, and should keep bit 2 of DstRow clear for eight-row moves. (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): This is NonContractualBehavior; to write the low halves of Dst32b rows, software should set ALU_ACC_CTRL_INT8_math_enabled (which, unlike ALU_ACC_CTRL_Fp32_enabled, does not turn the move into a TF32 move). (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): This is NonContractualBehavior; to write only the low halves of Dst32b rows, software should set ALU_ACC_CTRL_INT8_math_enabled in place of ALU_ACC_CTRL_Fp32_enabled (see above). (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): This is NonContractualBehavior; to write the low halves of Dst32b rows on Wormhole, software should set ALU_ACC_CTRL_Fp32_enabled or ALU_ACC_CTRL_INT8_math_enabled. (Functional model)

- Scheduling: If MOVB2D is used, then for the next three cycles, software should avoid reading from the region of Dst which was written to. To partially enforce this, if a thread presents an instruction from the following list (regardless of where in Dst it might access), hardware will automatically stall the thread for an appropriate number of cycles: MOVD2A, MOVD2B, ELWMUL, MVMUL, DOTPV, GMPOOL, GAPOOL, MFCONV3S1, CONV3S1, MPOOL3S1, APOOL3S1, CONV3S2, MPOOL3S2, APOOL3S2.
- Scheduling: PACR and SFPLOAD are not in this list, and if the Matrix Unit (FPU) is still working on earlier instructions from the thread when the thread issues MOVB2D, its write to Dst can happen later than three cycles after the thread issues it. Software can use STALLWAIT (with condition code C7, and block bit B2 for PACR or B8 for SFPLOAD) to wait for it; see Dst and SFPLOAD.

ISA: WormholeB0/TensixTile/TensixCoprocessor/MOVB2D.md

### MOVD2A

Move one row of datums from Dst to SrcA, or move an aligned block of four rows of datums from Dst to SrcA. To bridge the gap between Dst data types and SrcA data types, either of FP32 / BF16 in Dst can be converted to either of TF32 / BF16 in SrcA, and either of FP16 / Integer "8" in Dst can be passed through unchanged to SrcA. If used with care, software can also take 32-bit data in Dst and move either the low or high bits of each datum to SrcA. Unit: Matrix Unit (FPU).

Reads configuration: `ALU_ACC_CTRL_Fp32_enabled` (config word 1), `ALU_ACC_CTRL_INT8_math_enabled` (config word 1), `ALU_FORMAT_SPEC_REG0_SrcA` (config word 1), `ALU_FORMAT_SPEC_REG_SrcA_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcA_val` (config word 0), `CFG_STATE_ID_StateID` (thread word 0), `DEST_REGW_BASE_Base` (config word 6), `DEST_TARGET_REG_CFG_MATH_Offset` (thread word 1), `DISABLE_IMPLIED_SRCA_FMT_Base` (thread word 2), `FP16A_FORCE_Enable` (thread word 55)

- UNSUPPORTED (do not rely on it) when `(ThreadConfig[CurrentThread].FP16A_FORCE_Enable)`: No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it) when `(Move4Rows) and (SrcRow & 3)`: // In practice (Wormhole and Blackhole) the SrcA rows are not aligned down: the move writes SrcA rows // starting at SrcRow, stopping at the end of the aligned group of 16 rows that contains SrcRow (the Dst rows are still aligned down). UnsupportedFunctionality(); (Functional model)
- UNDEFINED (never do it) when `(UseDst32bLo)`: if (UseDst32bLo) { // DstVal isn't wide enough to contain 32-bit data. UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it): } else { // DstVal isn't wide enough to contain fp32 or tf32 data. UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it): If unpacker 0 writes that bank (an UNPACR, or an UNPACR_NOP that clears it) before giving it to the Matrix Unit, and MOVD2A runs before the Matrix Unit has the bank, then which of the two writes survives depends on timing, and the result is UndefinedBehavior. (Instruction scheduling)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): In practice, SFPU_DEST_FMT_Base will be used as the default implied format for an invalid bank, but this is a NonContractualBehavior and should not be relied on by software. (Instruction scheduling)

- Scheduling: MOVD2A does not wait at the Wait Gate for SrcA[MatrixUnit.SrcABank].AllowedClient == SrcClient::MatrixUnit: it writes the bank that MatrixUnit.SrcABank selects even while the Unpackers own it, which is the bank unpacker 0 writes next. If unpacker 0 writes that bank (an UNPACR, or an UNPACR_NOP that clears it) before giving it to the Matrix Unit, and MOVD2A runs before the Matrix Unit has the bank, then which of the two writes survives depends on timing, and the result is UndefinedBehavior. This includes an unpacker instruction issued before MOVD2A, even from the same thread, as the Unpackers can finish it after MOVD2A writes. Software should first make sure the Matrix Unit has the bank: with STALLWAIT (block bit B6 and condition code C10, or C7 on Blackhole), with an earlier instruction from the same thread that waits for it (e.g. MOVA2D or ELWADD), or by having the thread that issued the unpacker's instructions wait for that unpacker to finish (STALLWAIT condition C1) before it signals this thread. The STALLWAIT needs no Matrix Unit drain (C7, or C4 on Blackhole) when an earlier instruction of the same thread that clears SrcA's data valid (ELWADD, MVMUL or SETRWC with CLR_A) is still in the Matrix Unit: the condition waits for the bank that instruction moves MatrixUnit.SrcABank to. If the Unpackers give the bank without writing it (SETDVALID, or the UNPACR_NOP that only gives it), what MOVD2A wrote is still there once the Matrix Unit has the bank.
- Scheduling: If MOVD2A is used, then on the next cycle, the only instructions that the Matrix Unit (FPU) can accept are MOVD2A and MOVB2A. If a thread presents any other Matrix Unit (FPU) instruction, then hardware will automatically stall the thread for one cycle. On Blackhole, this restriction instead applies for the next two cycles, and the automatic stall is for up to two cycles.
- Scheduling: It is strongly recommended to set DISABLE_IMPLIED_SRCA_FMT_Base on Blackhole when using this instruction, as the interaction with ImpliedSrcAFmt is ill-specified when the bank is not valid. In practice, SFPU_DEST_FMT_Base will be used as the default implied format for an invalid bank, but this is a NonContractualBehavior and should not be relied on by software.

ISA: WormholeB0/TensixTile/TensixCoprocessor/MOVD2A.md

### MOVD2B

Move one row of datums from Dst to SrcB, or move an aligned block of four rows of datums from Dst to SrcB. To bridge the gap between Dst data types and SrcB data types, either of FP32 / BF16 in Dst can be converted to either of TF32 / BF16 in SrcB, and either of FP16 / Integer "8" in Dst can be passed through unchanged to SrcB. If used with care, software can also take 32-bit data in Dst and move either the low or high bits of each datum to SrcB. Unit: Matrix Unit (FPU).

Reads configuration: `ALU_ACC_CTRL_Fp32_enabled` (config word 1), `ALU_ACC_CTRL_INT8_math_enabled` (config word 1), `ALU_FORMAT_SPEC_REG0_SrcA` (config word 1), `ALU_FORMAT_SPEC_REG_SrcA_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcA_val` (config word 0), `CFG_STATE_ID_StateID` (thread word 0), `DEST_REGW_BASE_Base` (config word 6), `DEST_TARGET_REG_CFG_MATH_Offset` (thread word 1), `DISABLE_IMPLIED_SRCA_FMT_Base` (thread word 2), `FP16A_FORCE_Enable` (thread word 55)

- UNSUPPORTED (do not rely on it) when `(ThreadConfig[CurrentThread].FP16A_FORCE_Enable)`: No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it) when `(Move4Rows) and (SrcRow & 3)`: // In practice (Wormhole and Blackhole) the SrcB rows are not aligned down: the move writes SrcB rows // starting at SrcRow (the Dst rows are still aligned down). UnsupportedFunctionality(); (Functional model)
- UNDEFINED (never do it) when `(UseDst32bLo)`: if (UseDst32bLo) { // DstVal isn't wide enough to contain 32-bit data. UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it): } else { // DstVal isn't wide enough to contain fp32 or tf32 data. UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it): If unpacker 1 writes that bank (an UNPACR, or an UNPACR_NOP that clears it) before giving it to the Matrix Unit, and MOVD2B runs before the Matrix Unit has the bank, then which of the two writes survives depends on timing, and the result is UndefinedBehavior. (Instruction scheduling)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): In practice, SFPU_DEST_FMT_Base will be used as the default implied format for an invalid bank, but this is a NonContractualBehavior and should not be relied on by software. (Instruction scheduling)

- Scheduling: MOVD2B does not wait at the Wait Gate for SrcB[MatrixUnit.SrcBBank].AllowedClient == SrcClient::MatrixUnit: it writes the bank that MatrixUnit.SrcBBank selects even while the Unpackers own it, which is the bank unpacker 1 writes next. If unpacker 1 writes that bank (an UNPACR, or an UNPACR_NOP that clears it) before giving it to the Matrix Unit, and MOVD2B runs before the Matrix Unit has the bank, then which of the two writes survives depends on timing, and the result is UndefinedBehavior. This includes an unpacker instruction issued before MOVD2B, even from the same thread, as the Unpackers can finish it after MOVD2B writes. Software should first make sure the Matrix Unit has the bank: with STALLWAIT (block bit B6 and condition code C11, or C8 on Blackhole), with an earlier instruction from the same thread that waits for it (e.g. MOVB2D or ELWADD), or by having the thread that issued the unpacker's instructions wait for that unpacker to finish (STALLWAIT condition C2) before it signals this thread. If the Unpackers give the bank without writing it (SETDVALID, or the UNPACR_NOP that only gives it), what MOVD2B wrote is still there once the Matrix Unit has the bank.
- Scheduling: If MOVD2B is used, then during the next three cycles, the only instruction that the Matrix Unit (FPU) can accept is another MOVD2B. If a thread presents any other Matrix Unit (FPU) instruction, then hardware will automatically stall the thread for an appropriate number of cycles.
- Scheduling: It is strongly recommended to set DISABLE_IMPLIED_SRCA_FMT_Base on Blackhole when using this instruction, as the interaction with ImpliedSrcBFmt is ill-specified when the bank is not valid. In practice, SFPU_DEST_FMT_Base will be used as the default implied format for an invalid bank, but this is a NonContractualBehavior and should not be relied on by software.

ISA: WormholeB0/TensixTile/TensixCoprocessor/MOVD2B.md

### MOVDBGA2D

This instruction is identical to MOVA2D, except that it doesn't _automatically_ wait for SrcA[MatrixUnit.SrcABank].AllowedClient == MatrixUnit. Unit: Matrix Unit (FPU).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: its only known usage is debug code that dumps SrcA, and its interaction with implied data formats is ill-specified (see below). (`MOVDBGA2D` (Move one row or eight rows from `SrcA` to `Dst`))
- UNSUPPORTED (do not rely on it): Use of this instruction is UnsupportedFunctionality. (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): In practice, SFPU_DEST_FMT_Base will be used as the default implied format for an invalid bank, but this is a NonContractualBehavior and should not be relied on by software. (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/MOVDBGA2D.md

### MULDMAREG

Performs unsigned multiplication between two Tensix GPRs, or between a Tensix GPR and an unsigned 6-bit immediate. Only the low 16 bits of each input are used, and then the result is the full 32-bit unsigned product. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): The RightImm6 variant is UnsupportedFunctionality, and its use is strongly discouraged; use the RightReg variant, with the constant in a GPR, instead. (`MULDMAREG` (Perform 16b↦32b unsigned multiplication on GPRs))
- UNSUPPORTED (do not rely on it): RightImm6 variant (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/MULDMAREG.md

### MVMUL

An aligned 8x16 matrix from SrcB is multiplied with an aligned 16x16 matrix from SrcA, and the resultant 8x16 matrix added element-wise to an aligned 8x16 block of Dst. The hardware multipliers consume at most 5 bits of SrcA magnitude/mantissa and at most 7 bits of SrcB magnitude/mantissa, so software may wish to execute up to four separate fidelity phases, subject to the precision of the input data and the desired output precision. To get the effect of Dst = SrcB @ SrcA (i.e. = rather than +=), ZEROACC can be used prior to MVMUL, as MVMUL reads undefined rows as zero. Unit: Matrix Unit (FPU).

Reads configuration: `ALU_ACC_CTRL_Fp32_enabled` (config word 1), `ALU_ACC_CTRL_INT8_math_enabled` (config word 1), `ALU_ACC_CTRL_Zero_Flag_disabled_src` (config word 2), `ALU_FORMAT_SPEC_REG0_SrcA` (config word 1), `ALU_FORMAT_SPEC_REG1_SrcB` (config word 1), `ALU_FORMAT_SPEC_REG_SrcA_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcA_val` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_val` (config word 0), `CFG_STATE_ID_StateID` (thread word 0), `CLR_DVALID_SrcA_Disable` (thread word 7), `CLR_DVALID_SrcB_Disable` (thread word 7), `DEST_REGW_BASE_Base` (config word 6), `DEST_TARGET_REG_CFG_MATH_Offset` (thread word 1), `DISABLE_IMPLIED_SRCA_FMT_Base` (thread word 2), `DISABLE_IMPLIED_SRCB_FMT_Base` (thread word 3), `FIDELITY_BASE_Phase` (thread word 11), `FP16A_FORCE_Enable` (thread word 55)

- UNSUPPORTED (do not rely on it): Unlike the data path, this valid bit update is sensitive to bits 2 and 1 of DstRow, so a DstRow with either of those bits set is UnsupportedFunctionality. (`MVMUL` (`Dst += SrcB @ SrcA` matrix multiply))
- UNSUPPORTED (do not rely on it) when `(ThreadConfig[CurrentThread].FP16A_FORCE_Enable)`: No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it) when `(!FlushDenormals)`: Asymmetric "keep SrcB denormals" mode that cannot represent 0.0 should not be used (Functional model)
- UNSUPPORTED (do not rely on it) when `(BroadcastSrcBRow && (DstRow & 6))`: // it instead marks row (DstRow & 0x3f8) + (DstRow & 3) as valid, or, if bit 2 of DstRow is set, // marks no row of the lower half of the block as valid at all. UnsupportedFunctionality(); (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/MVMUL.md

### MatrixUnit (concept)

The Matrix Unit (FPU) performs arithmetic on low-precision (≤ 19-bit) matrices in SrcA and SrcB, usually accumulating the results onto matrices in Dst (in either 16-bit or 32-bit precision). AI workloads are expected to make heavy use of the MVMUL instruction for matrix multiplication, though there is also GMPOOL for performing max reduction along columns, and ELWMUL / ELWADD / ELWSUB for performing element-wise matrix arithmetic. Various data movement instructions also exist.

- UNSUPPORTED (do not rely on it): nonconforming INT8 datum value is UnsupportedFunctionality. (Pseudocode helpers)

ISA: WormholeB0/TensixTile/TensixCoprocessor/MatrixUnit.md

### MatrixUnitArithmetic (concept)

The functional models of ELWADD, ELWSUB, ELWMUL, MVMUL, DOTPV and GAPOOL describe their floating-point arithmetic with C float operations, which is only a rough guide. This page gives the exact arithmetic for one output datum, bit for bit, for Blackhole, and for Wormhole with the differences listed at the end. It covers the floating-point cases only (SrcAStyle is BF16, FP16 or TF32); integer arithmetic (ALU_ACC_CTRL_INT8_math_enabled) is as the instruction pages describe it.

- UNSUPPORTED (do not rely on it): It also assumes ALU_ROUNDING_MODE_Fpu_srnd_en (stochastic rounding) and ALU_ROUNDING_MODE_GS_LF are clear, which this page does not describe; setting either is UnsupportedFunctionality. (Matrix Unit (FPU) floating-point arithmetic, exactly)
- UNSUPPORTED (do not rely on it): * ALU_ROUNDING_MODE_GS_LF changes the multiplier inputs, and is not described here; the model assumes it is clear (setting it is UnsupportedFunctionality on both chips). (Differences on Wormhole)

ISA: WormholeB0/TensixTile/TensixCoprocessor/MatrixUnitArithmetic.md

### MiscellaneousUnit (concept)

The Miscellaneous Unit can perform instructions to manipulate ADCs, along with a few other instructions that don't fit anywhere else. All Miscellaneous Unit instructions execute in a single cycle, and the Miscellaneous Unit can accept one instruction per thread per cycle.

ISA: WormholeB0/TensixTile/TensixCoprocessor/MiscellaneousUnit.md

### NOP

Does nothing other than delaying the issuing thread's next Tensix instruction by one cycle. Note that this Tensix NOP instruction is not the same as a RISCV nop instruction. Unit: Miscellaneous Unit.

Functional model (from the ISA):

```c
// Causes no effects
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/NOP.md

### PACR

Issue work to the packer, which will move some number of datums from Dst to a contiguous range of L1, possibly performing some minor data transformations in the process. Between one and four Dst read interfaces can be enabled, and each enabled read interface contributes one row of Dst. Unit: Packer.

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0), `DEST_ACCESS_CFG_remap_addrs` (config word 220)

- UNSUPPORTED (do not rely on it): The following are UnsupportedFunctionality, and their use is strongly discouraged: a non-zero CfgContext, CtxtCtrl, AddrCntContext or RowPadZero; OvrdThreadId or Flush set; a ReadIntfSel other than 0, 0b0001, 0b0011, 0b0101, 0b0111, 0b1010 or 0b1111; and a strided 32-bit read (DstAccessMode with PCK_DEST_RD_CTRL_Read_32b_data) with DEST_ACCESS_CFG_swizzle_32b clear. (`PACR` (Move datums from `Dst` to L1))
- UNSUPPORTED (do not rely on it) when `((ReadIntfMask << (StartRow & 3)) > 0b1111)`: every enabled read interface has to stay within the group of four (`Dst` read interfaces)
- UNSUPPORTED (do not rely on it): Changing those counters or L1_Dest_addr anywhere within a tile packed to a BFP format, or before a converted tile has read 128 bytes from Dst, is UnsupportedFunctionality. (`Dst` read interfaces)
- UNSUPPORTED (do not rely on it) when `((ReadIntfMask << Pos) > 0b1111)`: every enabled read interface has to stay within the group of four (Strided reads (`DstAccessMode`))
- UNSUPPORTED (do not rely on it): A strided read of 32-bit data (PCK_DEST_RD_CTRL_Read_32b_data) assumes the DEST_ACCESS_CFG_swizzle_32b layout: with swizzle_32b clear it reads other datums, not described here, and is UnsupportedFunctionality. (Strided reads (`DstAccessMode`))
- UNDEFINED (never do it): A STALLWAIT on the same thread that waits for the packer (wait condition C3) between the two is therefore UndefinedBehavior: in practice it never finishes. (Output held until the next `PACR`)
- UNDEFINED (never do it): A PACR with Flush set is UndefinedBehavior on Blackhole if any PACR has run since reset: in practice the packer keeps writing copies of data it already packed to L1 past the tile and never becomes idle, so a later wait for the packer never finishes. (`Flush`)
- UNSUPPORTED (do not rely on it): Setting it is UnsupportedFunctionality. (Instruction fields)
- UNSUPPORTED (do not rely on it): * Flush: UnsupportedFunctionality, and UndefinedBehavior after any earlier PACR (see above). (Instruction fields)
- UNSUPPORTED (do not rely on it): A non-zero value is UnsupportedFunctionality. (Instruction fields)
- UNSUPPORTED (do not rely on it): A non-zero value of either is UnsupportedFunctionality. (Instruction fields)
- UNSUPPORTED (do not rely on it): A non-zero value is UnsupportedFunctionality. (Instruction fields)

ISA: TensixTile/TensixCoprocessor/PACR.md

### PACR_SETREG

Once all previous PACR instructions have gotten past the packer's late format conversion stage, flush any data in the packer buffers just before L1 and simultaneously perform a 32-bit memory write within a small window of the MMIO address space. Unit: Packers.

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0)

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`PACR_SETREG` (MMIO register write sequenced with PACR))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it) when `(Addr < 0xFFB11000)`: uint32_t Value32 = Value10 + ((ValueHi & 0x1ffff) << 12); if (Addr < 0xFFB11000) { UndefinedBehavior(); (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/PACR_SETREG.md

### RDCFG

Move 32 bits from thread-agnostic backend configuration to a Tensix GPR. The current thread's CFG_STATE_ID_StateID determines which configuration bank is read from. This instruction cannot be used to read from ThreadConfig. Unit: Configuration Unit.

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0)

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(CfgIndex >= (CFG_STATE_SIZE*4))`: uint1_t StateID = ThreadConfig[CurrentThread].CFG_STATE_ID_StateID; if (CfgIndex >= (CFG_STATE_SIZE*4)) { NonContractualBehavior { (Functional model)

- Scheduling: Software must ensure that the instruction(s) immediately after RDCFG are not trying to consume the GPR written by the RDCFG instruction. In _most_ cases, this applies to the one instruction after RDCFG, but it can apply to more than one instruction if there is contention for the GPR write. After issuing one or more RDCFG instructions, software is encouraged to use STALLWAIT to wait for the Configuration Unit to no longer be busy.

ISA: TensixTile/TensixCoprocessor/RDCFG.md

### REG2FLOP

This instruction has two distinct modes:

ISA: WormholeB0/TensixTile/TensixCoprocessor/REG2FLOP.md

### REG2FLOP_ADC

Move between 8 and 32 bits of a GPR to an ADC value, where it can subsequently be used for unpacker or packer address computations. To instead move a constant to an ADC value, see SETADC or SETADCXX or SETADCXY or SETADCZW. This instruction is UnsupportedFunctionality and its use is discouraged. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is discouraged. (`REG2FLOP` (Move from GPRs to ADCs))
- UNSUPPORTED (do not rely on it): No known usage, confidence in specification below is weak (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/REG2FLOP_ADC.md

### REG2FLOP_Configuration (concept)

Use the Scalar Unit (ThCon) to write to thread-agnostic backend configuration, but only for fields whose name starts with THCON_. In most cases, the WRCFG instruction should be used instead, unless explicitly trying to avoid contention around the Configuration Unit. Unit: Scalar Unit (ThCon).

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0)

- UNSUPPORTED (do not rely on it) when `(TTArchitecture == Blackhole)`: No known usage, confidence in specification below is weak (Functional model)
- UNDEFINED (never do it) when `(ThConCfgIndex >= (GLOBAL_CFGREG_BASE_ADDR32 - THCON_CFGREG_BASE_ADDR32))`: // Can only write to backend configuration whose field name starts with THCON_. // See WRCFG for a similar instruction without this limitation. UndefinedBehavior(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(SizeSel == 0)`: No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it) when `(not (SizeSel == 0)) and (SizeSel == 3)`: No known usage (Functional model)

- Scheduling: Software must ensure that the instruction immediately after REG2FLOP is not trying to consume the configuration written by the REG2FLOP instruction. A NOP instruction can be inserted to ensure this (any kind of Tensix NOP suffices, though plain NOP is conventional).
- Scheduling: PACR is an exception: a PACR immediately after REG2FLOP, with or without Flush, sees the new value of any packer configuration the REG2FLOP wrote (e.g. L1_Dest_addr), as the REG2FLOP holds its thread until its write is done, and the packers read no configuration for a PACR before they accept it. In the other direction, a PACR before a REG2FLOP sees the old value even when the packers are still busy with earlier work, as the REG2FLOP can't start until the packers have accepted that PACR. So the usual way of moving the packers to their next tile, a REG2FLOP of L1_Dest_addr followed at once by a PACR with Flush and then the tile's PACRs, needs no NOP.

ISA: WormholeB0/TensixTile/TensixCoprocessor/REG2FLOP_Configuration.md

### REPLAY

Causes the next several Tensix instructions to be stored to the replay buffer instead of (or as well as) being executed, or expands to several Tensix instructions previously stored in the replay buffer.

- NON-CONTRACTUAL (silicon does it today; not guaranteed): if Count == 0: # Current silicon treats a Count of 0 as 32 on Wormhole and as 64 on Blackhole (not architecturally guaranteed) NonContractualBehavior() (Functional model)
- UNDEFINED (never do it): if TTArchitecture == Wormhole and Count > 32: if Count == 33 and not Instruction.Load: UndefinedBehavior() # Current silicon emits either 33 instructions or 1, depending on timing (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): if Count == 33 and not Instruction.Load: UndefinedBehavior() # Current silicon emits either 33 instructions or 1, depending on timing NonContractualBehavior() # Current silicon uses only the low 5 bits of Count (not architecturally guaranteed) (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): Count -= 32 if Index + Count > 32: NonContractualBehavior() # Current silicon wraps Index + i around modulo 32 (not architecturally guaranteed) (Functional model)
- UNDEFINED (never do it): Instruction = await GetNextIncomingInstruction() if Instruction.Opcode == REPLAY: UndefinedBehavior() # A REPLAY cannot be one of the instructions loaded (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): Bits 2-3, 10-13 and 19-23 of a REPLAY instruction are ignored, and so is Exec when Load is clear; setting any of these is NonContractualBehavior. (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/REPLAY.md

### RMWCIB

Write up to 8 bits to thread-agnostic backend configuration. The current thread's CFG_STATE_ID_StateID determines which configuration bank is written to. This instruction cannot be used to write to ThreadConfig (see SETC16 for that). Unit: Configuration Unit.

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0)

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Index4 >= (CFG_STATE_SIZE*4))`: ```c if (Index4 >= (CFG_STATE_SIZE*4)) { NonContractualBehavior { (Functional model)

- Scheduling: Matrix Unit (FPU) instructions take ALU_ACC_CTRL_Zero_Flag_disabled_src from the configuration as they are issued, so changing it with RMWCIB needs no STALLWAIT before or after: Matrix Unit instructions ahead of the RMWCIB in the thread's instruction stream use the old value, even while they wait behind earlier Matrix Unit work or for their SrcA / SrcB bank, and the instruction right after it uses the new value.
- Scheduling: The same holds for ALU_FORMAT_SPEC_REG0_SrcA (used when DISABLE_IMPLIED_SRCA_FMT is set) and ALU_ACC_CTRL_Fp32_enabled, which software changes with RMWCIB between MOVD2B / MOVB2D / MOVA2D instructions to move the high and low halves of 32-bit Dst datums separately: each instruction uses the values written before it in the thread's instruction stream.

ISA: TensixTile/TensixCoprocessor/RMWCIB.md

### RWCs (concept)

Matrix Unit (FPU) and Vector Unit (SFPU) instructions assume the presence of the following global variable:

Reads configuration: `ADDR_MOD_AB_SEC`, `ADDR_MOD_BIAS_SEC`, `ADDR_MOD_DST_SEC`, `ADDR_MOD_SET_Base`

- NON-CONTRACTUAL (silicon does it today; not guaranteed): It is possible to use SFPLOAD for this purpose: if VD is 8 or more and Mod0 is not MOD0_FMT_INT32_ALL, then the instruction will do nothing other than ApplyPartialAddrMod(AddrMod), which leaves FidelityPhase unchanged. ZEROACC with Mode = ZEROACC_MODE_16_ROWS and Imm10 = 0xff is not suitable: on Wormhole it applies AddrMod and clears nothing only as NonContractualBehavior, and on Blackhole it clears 16 rows of Dst. (Instructions)

ISA: WormholeB0/TensixTile/TensixCoprocessor/RWCs.md

### SEMGET

Various semaphores are selected using a bitmask, and the selected semaphores have their Value decremented. Software should not decrement a semaphore whose Value is already zero; what current hardware then does (the Value remains at zero) is a NonContractualBehavior. Unit: Sync Unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed): Software should not decrement a semaphore whose Value is already zero; what current hardware then does (the Value remains at zero) is a NonContractualBehavior. (`SEMGET` (Decrement the `Value` of some semaphores))
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(SemaphoreMask.Bit[i]) and (Semaphores[i].Value == 0)`: if (SemaphoreMask.Bit[i]) { if (Semaphores[i].Value == 0) { NonContractualBehavior { (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): If the issuing thread's most recent SEMWAIT selects a semaphore that this instruction changes, its block mask does not include B1, and no instruction blocked by that mask has been issued by the thread since, then the SEMWAIT might still be latched when this instruction executes, and whether it is depends on timing, but the outcome does not, and is NonContractualBehavior: the SEMWAIT is evaluated against the semaphores as they were before this instruction, and is forgotten if that evaluation finds its conditions met, else stays latched and sees this instruction's change, as executing the two in (Instruction scheduling)

- Scheduling: If the programmer intent is for the semaphore decrement to happen after some earlier Tensix instruction has _finished_ execution, it may be necessary to insert a STALLWAIT instruction (with block bit B1) somewhere between that earlier instruction and the SEMGET instruction.
- Scheduling: If the issuing thread's most recent SEMWAIT selects a semaphore that this instruction changes, its block mask does not include B1, and no instruction blocked by that mask has been issued by the thread since, then the SEMWAIT might still be latched when this instruction executes, and whether it is depends on timing, but the outcome does not, and is NonContractualBehavior: the SEMWAIT is evaluated against the semaphores as they were before this instruction, and is forgotten if that evaluation finds its conditions met, else stays latched and sees this instruction's change, as executing the two in program order would (what other threads and RISCV cores do to the semaphores in between still matters, as for any SEMWAIT). Software should not rely on this: include B1 in the SEMWAIT's block mask.

ISA: WormholeB0/TensixTile/TensixCoprocessor/SEMGET.md

### SEMINIT

Various semaphores are selected using a bitmask, and the selected semaphores have their Value and Max set to the provided values. Max is subsequently used by SEMWAIT, and software should not SEMPOST a semaphore whose Value is at or above its Max (current hardware ignores Max in SEMPOST; this is a NonContractualBehavior). Software should also not set a Value above the Max (current hardware stores both as given; this is a NonContractualBehavior). Unit: Sync Unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed): Max is subsequently used by SEMWAIT, and software should not SEMPOST a semaphore whose Value is at or above its Max (current hardware ignores Max in SEMPOST; this is a NonContractualBehavior). (`SEMINIT` (Set the `Value` and `Max` of some semaphores))
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(SemaphoreMask.Bit[i]) and (NewValue > NewMax)`: if (SemaphoreMask.Bit[i]) { if (NewValue > NewMax) { NonContractualBehavior { (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): If the issuing thread's most recent SEMWAIT selects a semaphore that this instruction changes, its block mask does not include B1, and no instruction blocked by that mask has been issued by the thread since, then the SEMWAIT might still be latched when this instruction executes, and whether it is depends on timing, but the outcome does not, and is NonContractualBehavior: the SEMWAIT is evaluated against the semaphores as they were before this instruction, and is forgotten if that evaluation finds its conditions met, else stays latched and sees this instruction's change, as executing the two in (Instruction scheduling)

- Scheduling: If the programmer intent is for the semaphore manipulation to happen after some earlier Tensix instruction has _finished_ execution, it may be necessary to insert a STALLWAIT instruction (with block bit B1) somewhere between that earlier instruction and the SEMINIT instruction.
- Scheduling: If the issuing thread's most recent SEMWAIT selects a semaphore that this instruction changes, its block mask does not include B1, and no instruction blocked by that mask has been issued by the thread since, then the SEMWAIT might still be latched when this instruction executes, and whether it is depends on timing, but the outcome does not, and is NonContractualBehavior: the SEMWAIT is evaluated against the semaphores as they were before this instruction, and is forgotten if that evaluation finds its conditions met, else stays latched and sees this instruction's change, as executing the two in program order would (what other threads and RISCV cores do to the semaphores in between still matters, as for any SEMWAIT). Software should not rely on this: include B1 in the SEMWAIT's block mask.

ISA: WormholeB0/TensixTile/TensixCoprocessor/SEMINIT.md

### SEMPOST

Various semaphores are selected using a bitmask, and the selected semaphores have their Value incremented. Software should not increment a semaphore whose Value is already at or above its Max; what current hardware then does (increment, unless the Value is 15, in which case it remains at 15) is a NonContractualBehavior. Unit: Sync Unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed): Software should not increment a semaphore whose Value is already at or above its Max; what current hardware then does (increment, unless the Value is 15, in which case it remains at 15) is a NonContractualBehavior. (`SEMPOST` (Increment the `Value` of some semaphores))
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(SemaphoreMask.Bit[i]) and (Semaphores[i].Value >= Semaphores[i].Max)`: if (SemaphoreMask.Bit[i]) { if (Semaphores[i].Value >= Semaphores[i].Max) { NonContractualBehavior { (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): If the issuing thread's most recent SEMWAIT selects a semaphore that this instruction changes, its block mask does not include B1, and no instruction blocked by that mask has been issued by the thread since, then the SEMWAIT might still be latched when this instruction executes, and whether it is depends on timing, but the outcome does not, and is NonContractualBehavior: the SEMWAIT is evaluated against the semaphores as they were before this instruction, and is forgotten if that evaluation finds its conditions met, else stays latched and sees this instruction's change, as executing the two in (Instruction scheduling)

- Scheduling: If the programmer intent is for the semaphore increment to happen after some earlier Tensix instruction has _finished_ execution, it may be necessary to insert a STALLWAIT instruction (with block bit B1) somewhere between that earlier instruction and the SEMPOST instruction.
- Scheduling: If the issuing thread's most recent SEMWAIT selects a semaphore that this instruction changes, its block mask does not include B1, and no instruction blocked by that mask has been issued by the thread since, then the SEMWAIT might still be latched when this instruction executes, and whether it is depends on timing, but the outcome does not, and is NonContractualBehavior: the SEMWAIT is evaluated against the semaphores as they were before this instruction, and is forgotten if that evaluation finds its conditions met, else stays latched and sees this instruction's change, as executing the two in program order would (what other threads and RISCV cores do to the semaphores in between still matters, as for any SEMWAIT). Software should not rely on this: include B1 in the SEMWAIT's block mask.

ISA: WormholeB0/TensixTile/TensixCoprocessor/SEMPOST.md

### SEMWAIT

One or more semaphore conditions are selected using a bitmask, and one or more blocked instructions are selected using another bitmask. The issuing thread can continue execution until one of the blocked instructions is reached, at which point execution of the thread is paused until all of the selected conditions are simultaneously met. Unit: Sync Unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(not (ConditionMask))`: WaitGate[CurrentThread].LatchedWaitInstruction.SemaphoreMask = SemaphoreMask; } else { NonContractualBehavior { (Functional model)

ISA: TensixTile/TensixCoprocessor/SEMWAIT.md

### SETADC

SETADC (Set one ADC counter) Unit: Miscellaneous Unit.

- UNSUPPORTED (do not rely on it): Use of a non-zero ThreadOverride is UnsupportedFunctionality and is strongly discouraged. (Syntax)
- UNSUPPORTED (do not rely on it) when `(ThreadOverride)`: Wormhole and Blackhole hardware behave as below (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SETADC.md

### SETADCXX

SETADCXX (Set ADC X counters) Unit: Miscellaneous Unit.

Functional model (from the ISA):

```c
if (U0) ApplyTo(ADCs[CurrentThread].Unpacker[0]);
if (U1) ApplyTo(ADCs[CurrentThread].Unpacker[1]);
if (PK) ApplyTo(ADCs[CurrentThread].Packers);
void ApplyTo(ADC& ADC_) {
  ADC_.Channel[0].X = X0Val, ADC_.Channel[0].X_Cr = X0Val;
  ADC_.Channel[1].X = X1Val, ADC_.Channel[1].X_Cr = X1Val;
}
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/SETADCXX.md

### SETADCXY

SETADCXY (Set some ADC X and Y counters) Unit: Miscellaneous Unit.

- UNSUPPORTED (do not rely on it): Use of ThreadOverride is UnsupportedFunctionality and is strongly discouraged. (Syntax)
- UNSUPPORTED (do not rely on it) when `(ThreadOverride)`: Wormhole and Blackhole hardware behave as below (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SETADCXY.md

### SETADCZW

SETADCZW (Set some ADC Z and W counters) Unit: Miscellaneous Unit.

- UNSUPPORTED (do not rely on it): Use of ThreadOverride is UnsupportedFunctionality and is strongly discouraged. (Syntax)
- UNSUPPORTED (do not rely on it) when `(ThreadOverride)`: Wormhole and Blackhole hardware behave as below (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SETADCZW.md

### SETC16

Write 16 bits to thread-specific backend configuration. Writes are always performed against the configuration bank specific to the thread issuing the instruction. Unit: Configuration Unit.

- UNDEFINED (never do it) when `(CfgIndex >= THD_STATE_SIZE) and (CfgIndex == 128)`: if (CfgIndex == 128) { // Writes CFG_STATE_ID_StateID, but Auto TTSync does not see the change. UndefinedBehavior(); (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(CfgIndex >= THD_STATE_SIZE)`: UndefinedBehavior(); } NonContractualBehavior { (Functional model)

- Scheduling: Matrix Unit (FPU) and Vector Unit (SFPU) instructions read DEST_TARGET_REG_CFG_MATH_Offset and ADDR_MOD_DST_SEC[i] as they leave the issuing thread, so a SETC16 of these fields needs no STALLWAIT before or after it: instructions ahead of the SETC16 in the thread's instruction stream use the old value, even while they are still executing, and the instruction right after it uses the new value.
- Scheduling: When CfgIndex == CFG_STATE_ID_StateID_ADDR32, some scheduling restrictions apply to work around hardware bugs in Auto TTSync:
- Scheduling: 1. After coming out of reset, TT_SETC16(CFG_STATE_ID_StateID_ADDR32, x) needs to be executed for _some_ x.
- Scheduling: 2. The RISCV frontend can fuse together up to four adjacent .ttinsn instructions. If any instruction within a fused bundle is TT_SETC16(CFG_STATE_ID_StateID_ADDR32, x), software must ensure that any instructions after it in the bundle do not depend upon the value x.

ISA: TensixTile/TensixCoprocessor/SETC16.md

### SETDMAREG

This instruction has two distinct modes:

ISA: WormholeB0/TensixTile/TensixCoprocessor/SETDMAREG.md

### SETDMAREG_Immediate

Write 16 bits to one half of a Tensix GPR, leaving the other half as-is. Note that all 32 bits of a GPR can be set by using two SETDMAREG instructions. Unit: Scalar Unit (ThCon).

- Scheduling: On Blackhole, if an instruction executing at a unit other than the Scalar Unit (for example WRCFG) wants to consume the GPR written by SETDMAREG, then software must place a STALLWAIT with condition C0 between the two; see Scalar Unit (ThCon). This is not required on Wormhole.

ISA: WormholeB0/TensixTile/TensixCoprocessor/SETDMAREG_Immediate.md

### SETDMAREG_Special

Read 128 bits of packer configuration or state, and write between 16 and 128 bits of that to GPRs. Can also be used to set four consecutive GPRs to zero. Unit: Scalar Unit (ThCon).

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0), `Out_data_format`, `Packers`, `THCON_SEC0_REG1_All_pack_disable_zero_compress`, `THCON_SEC0_REG1_All_pack_disable_zero_compress_ovrd` (config word 70)

Functional model (from the ISA):

```c
typedef struct {
  // First 32 bits:
  uint16_t TileSize;
  uint16_t reserved;
  // Next 32 bits: (in order, from least significant bits)
  uint16_t reserved;
  uint4_t DataFormat;
  uint1_t DisableZeroCompression;
  uint3_t SpareBits;
  uint8_t reserved;
  // Next 32 bits:
  uint32_t AllZeroFlags;
  // Final 32 bits:
  uint32_t reserved;
} __attribute__((packed)) TileHeader;
// Various 128 bit values, chosen using InputSource field.
uint32_t Values[4] = {0};
switch (InputSource) {
case 0:
  for (unsigned i = 0; i < 4; ++i) {
    uint16_t hi = Packers[i].AccTileSize[CurrentThread];
    uint16_t lo = Packers[i].LastThread == CurrentThread ? Packers[i].LastTileSize : 0;
    Values[i] = (uint32_t(hi) << 16) + lo;
  }
  break;
case 1:
  for (unsigned i = 0; i < 4; ++i) {
    Values[i] = Packers[i].AllZeroFlags;
  }
  break;
case 2: case 3: case 4: case 5:
  unsigned i = InputSource - 2;
  uint1_t StateID = ThreadConfig[CurrentThread].CFG_STATE_ID_StateID;
  TileHeader *ValuesTH = (TileHeader*)&Values;
  ValuesTH->TileSize = (Packers[i].LastThread == CurrentThread ? Packers[i].LastTileSize : 0) + 1;
  ValuesTH->DataFormat = Packers[i].Config[StateID].Out_data_format;
  if (Config[StateID].THCON_SEC0_REG1_All_pack_disable_zero_compress_ovrd) {
    ValuesTH->DisableZeroCompression = Config[StateID].THCON_SEC0_REG1_All_pack_disable_zero_compress.Bit[i];
  } else {
    ValuesTH->DisableZeroCompression = Config[StateID].Packers[i].Disable_zero_compress;
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/SETDMAREG_Special.md

### SETDVALID

The SrcA and/or SrcB banks currently being used by the Unpackers are given to the Matrix Unit (FPU), and then the relevant Unpacker(s) are prepared for writing to the other SrcA and/or SrcB bank. Unit: Miscellaneous Unit.

Reads configuration: `SRCA_SET_Base` (thread word 5), `SRCB_SET_Base` (thread word 6)

- UNSUPPORTED (do not rely on it): On Blackhole, this instruction is UnsupportedFunctionality and its use is strongly discouraged, as its interaction with implied data formats is ill-specified. (`SETDVALID` (Give `SrcA` / `SrcB` banks to Matrix Unit))
- UNSUPPORTED (do not rely on it) when `(TTArchitecture == Blackhole)`: No known usage and interaction with ImpliedSrc*Fmt is ill-specified; UNPACR_NOP is recommended as an alternative (Functional model)
- UNDEFINED (never do it) when `(FlipSrcA) and (Unpackers[0].WroteDst)`: Hardware bug; see Unpackers[0].WroteDst in SrcASrcB.md (Functional model)

- Scheduling: SETDVALID doesn't wait for anything: not at the Wait Gate for AllowedClient == SrcClient::Unpackers, and not for earlier UNPACR instructions to finish writing, not even the issuing thread's own. If an UNPACR to the bank is still writing when SETDVALID executes, the bank is given to the Matrix Unit with only the datums written so far. Software should put a STALLWAIT with block bit B0 and condition C1 (for SrcA) or C2 (for SrcB) between its last UNPACR and SETDVALID; C1 and C2 only see the current thread's instructions, so when another thread does the unpacking, synchronize with that thread instead.

ISA: WormholeB0/TensixTile/TensixCoprocessor/SETDVALID.md

### SETRWC

SETRWC (Set RWC SrcA / SrcB / Dst / Fidelity counters) Unit: Matrix Unit (FPU).

Reads configuration: `CLR_DVALID_SrcA_Disable` (thread word 7), `CLR_DVALID_SrcB_Disable` (thread word 7)

Functional model (from the ISA):

```c
auto& RWC = RWCs[CurrentThread];
if (SrcA) {
  if (SrcACr) SrcAVal += RWC.SrcA_Cr;
  RWC.SrcA = SrcAVal;
  RWC.SrcA_Cr = SrcAVal;
}
if (SrcB) {
  if (SrcBCr) SrcBVal += RWC.SrcB_Cr;
  RWC.SrcB = SrcBVal;
  RWC.SrcB_Cr = SrcBVal;
}
if (Dst || DstCtoCr) {
  if (DstCtoCr) DstVal += RWC.Dst;
  else if (DstCr) DstVal += RWC.Dst_Cr;
  RWC.Dst = DstVal;
  RWC.Dst_Cr = DstVal;
}
if (Fidelity) {
  RWC.FidelityPhase = 0;
}
if (FlipSrcA) {
  if (!ThreadConfig[CurrentThread].CLR_DVALID_SrcA_Disable) {
    SrcA[MatrixUnit.SrcABank].AllowedClient = SrcClient::Unpackers;
  }
  MatrixUnit.SrcABank ^= 1;
}
if (FlipSrcB) {
  if (!ThreadConfig[CurrentThread].CLR_DVALID_SrcB_Disable) {
    SrcB[MatrixUnit.SrcBBank].AllowedClient = SrcClient::Unpackers;
  }
  MatrixUnit.SrcBBank ^= 1;
}
if (TTArchitecture == Blackhole && Sp) {
  RWC.Sp = ((DstVal & 3) << 8) | (SrcBVal << 4) | SrcAVal;
}
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/SETRWC.md

### SFPABS

Performs lanewise absolute value on a vector of two's complement integers or a vector of FP32. In the latter case, -NaN is left as -NaN rather than becoming +NaN. To instead take the absolute value on a vector of sign-magnitude integers, or a vector of FP32 without special case handling of NaN, SFPSETSGN can be used. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 > 1)`: ```c if (Mod1 > 1) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPABS.md

### SFPADD

Identical to SFPMAD, but is the preferred opcode when VA == 10, as this causes the computation to be lanewise FP32 VD = ±(1.0 * VB) ± VC (see the definition of [LReg[10]](LReg.md)). Do not use this instruction unless VA == 10; use SFPMAD instead for other cases. Unit: Vector Unit (SFPU), MAD sub-unit.

- Scheduling: As per SFPMAD.

ISA: TensixTile/TensixCoprocessor/SFPADD.md

### SFPADDI

Performs lanewise FP32 VD = BF16ToFP32(Imm16) ± VD. Unit: Vector Unit (SFPU), MAD sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 & 5)`: ```c if (Mod1 & 5) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

- Scheduling: As per SFPMAD.

ISA: TensixTile/TensixCoprocessor/SFPADDI.md

### SFPAND

Performs lanewise bitwise-and between two vectors of 32-bit unsigned integers. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 > 1)`: ```c if (Mod1 > 1) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

ISA: TensixTile/TensixCoprocessor/SFPAND.md

### SFPARECIP

Performs lanewise FP32 reciprocal (1/x) or lanewise FP32 exponential (<code>e<sup>x</sup></code>). In both cases, the computation is approximate. Software may wish to follow this instruction with other instructions to improve the accuracy (for example performing a few Newton-Raphson iterations), or precede it with other instructions to reduce the input range down to where the approximation works best. Unit: Vector Unit (SFPU), simple sub-unit.

Functional model (from the ISA):

```c
if (VD < 8 || VD == 16) {
  lanewise {
    if (LaneEnabled) {
      uint32_t x = LReg[VC].u32; // FP32
      uint32_t Sign = x & 0x80000000u;
      switch (Mod1) {
      case SFPARECIP_MOD1_RECIP:
        x = Sign + ApproxRecip(x - Sign);
        break;
      case SFPARECIP_MOD1_COND_RECIP:
        if (LReg[VB].i32 < 0) {
          x = ApproxRecip(x - Sign);
        }
        break;
      case SFPARECIP_MOD1_EXP:
      default:
        x = Sign + ApproxExp(x - Sign);
        break;
      }
      LReg[VD].u32 = x; // FP32
    }
  }
}
#define SFPARECIP_MOD1_RECIP 0
#define SFPARECIP_MOD1_COND_RECIP 1
#define SFPARECIP_MOD1_EXP 2
uint32_t ApproxRecip(uint32_t x) {
  static const uint8_t LUT[128] = {
    127, 125, 123, 121, 119, 117, 116, 114, 112, 110, 109, 107, 105, 104, 102, 100, 99,
    97, 96, 94, 93, 91, 90, 88, 87, 85, 84, 83, 81, 80, 79, 77, 76, 75, 74, 72, 71, 70,
    69, 68, 66, 65, 64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48,
    47, 46, 45, 44, 43, 42, 41, 40, 40, 39, 38, 37, 36, 35, 35, 34, 33, 32, 31, 31, 30,
    29, 28, 28, 27, 26, 25, 25, 24, 23, 23, 22, 21, 21, 20, 19, 19, 18, 17, 17, 16, 15,
    15, 14, 14, 13, 12, 12, 11, 11, 10, 9, 9, 8, 8, 7, 7, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1,
    1, 0
  };
  if (x < 0x00800000) { // x < 2**-126
    return 0x7f800000; // Inf
  } else if (x < 0x7e800000) { // x < 2**126
    return ((253 - (x >> 23)) << 23) | (LUT[(x >> 16) & 0x7f] << 16);
```

ISA: TensixTile/TensixCoprocessor/SFPARECIP.md

### SFPCAST

This instruction has three distinct modes:

ISA: TensixTile/TensixCoprocessor/SFPCAST.md

### SFPCAST_IntAbs

Performs lanewise absolute value on a vector of two's complement integers. This encoding of SFPCAST was intended to do something else, but due to a hardware bug, it ends up computing the absolute value. It is documented merely so that all encodings of SFPCAST have defined behavior; software is strongly encouraged to use SFPABS rather than this encoding of SFPCAST. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 > 3)`: ```c if (Mod1 > 3) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

ISA: TensixTile/TensixCoprocessor/SFPCAST_IntAbs.md

### SFPCAST_IntFloat

Performs lanewise conversion of 32-bit sign-magnitude integers to FP32. The conversion is exact for inputs <code>|x| ≤ 2<sup>24</sup></code>. Inputs outside this range require rounding, which can either be stochastic or round to nearest with ties to even. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 > 3)`: ```c if (Mod1 > 3) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

ISA: TensixTile/TensixCoprocessor/SFPCAST_IntFloat.md

### SFPCAST_IntInt

Performs lanewise conversion of 32-bit signed two's complement integers to 32-bit sign-magnitude integers, or conversion of 32-bit sign-magnitude integers to 32-bit signed two's complement integers. Both formats have one value not representable in the other (two's complement <code>-2<sup>31</sup></code> and sign-magnitude -0), and the conversion maps these values to each other. To avoid surprises, software is encouraged to avoid input values which are not representable in the output format. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 > 3)`: ```c if (Mod1 > 3) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

ISA: TensixTile/TensixCoprocessor/SFPCAST_IntInt.md

### SFPCOMPC

Used to implement else when a compiler maps SIMT if / else onto the vector conditional execution stack. Unit: Vector Unit (SFPU), simple sub-unit.

Functional model (from the ISA):

```c
lanewise {
  if (VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) {
    // Peek at stack top.
    FlagStackEntry Top;
    if (FlagStack.IsEmpty()) {
      Top.UseLaneFlagsForLaneEnable = true;
      Top.LaneFlags = true;
    } else {
      Top = FlagStack.Top();
    }
    // Invert LaneFlags, subject to Top.
    if (Top.UseLaneFlagsForLaneEnable && UseLaneFlagsForLaneEnable) {
      LaneFlags = Top.LaneFlags && !LaneFlags;
    } else {
      LaneFlags = false;
    }
  }
}
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPCOMPC.md

### SFPCONFIG

In its simplest mode, SFPCONFIG moves values to LReg[11] through LReg[14]. In the next mode up, SFPCONFIG manipulates LaneConfig. In its most complex modes, it manipulates LoadMacroConfig, which is used by the SFPLOADMACRO instruction. Unit: Vector Unit (SFPU).

- UNSUPPORTED (do not rely on it): case 9: case 10: // Current silicon is seen to do nothing, but this is not verified UnsupportedFunctionality(); (Functional model)
- UNSUPPORTED (do not rely on it): |2|1|ENABLE_DEST_INDEX|If true, causes SFPSWAP to perform argmin and argmax rather than min and max; while this bit is set, instructions other than SFPLOAD, SFPLOADI, SFPSWAP, or SFPTRANSP that write LReg[4..7] are UnsupportedFunctionality due to Wormhole/Blackhole HW erratum TEN-2932 (fixed in Quasar)| (`LaneConfig`)

- Scheduling: If SFPCONFIG is used to change the value of LaneConfig.DISABLE_BACKDOOR_LOAD, the next Vector Unit (SFPU) instruction might observe either the old value or the new value of LaneConfig.DISABLE_BACKDOOR_LOAD. If this would cause a difference in instruction behavior, software should insert an SFPNOP instruction immediately after SFPCONFIG.

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPCONFIG.md

### SFPDIVP2

Performs lanewise adjustment of FP32 exponent bits. The exponent bits are either set to the provided immediate, or the provided immediate is added to the exponent bits. In the latter case, no addition is performed if the starting value is infinity or NaN, and the result of the addition can wrap around. If software wishes to have exponent saturation rather than exponent wrapping, SFPMULI can be used instead. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 > 1)`: ```c if (Mod1 > 1) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPDIVP2.md

### SFPENCC

Used to set UseLaneFlagsForLaneEnable. When UseLaneFlagsForLaneEnable is true, the per-lane LaneFlags boolean acts as a predication mask on Vector Unit (SFPU) instructions, allowing some lanes to be active whilst others are not. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 & 4)`: ```c if (Mod1 & 4) { // Reserved instruction modifier NonContractualBehavior { (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPENCC.md

### SFPEXEXP

Performs lanewise extraction of FP32 exponent bits, depositing them as an integer either in the range 0 through 255 or -127 through +128. When the latter range is used, the result is a two's complement integer. Lane flags can also be set based on the sign of the result. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 & 4)`: ```c if (Mod1 & 4) { // Reserved instruction modifier NonContractualBehavior { (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPEXEXP.md

### SFPEXMAN

Performs lanewise extraction of FP32 mantissa bits, depositing them in the low 23 bits. The next significant bit can be set to either 0 or 1, and then the top 8 bits are always set to zero. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 > 1)`: ```c if (Mod1 > 1) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPEXMAN.md

### SFPGT

Operating lanewise on 32-bit sign-magnitude integers, performs a comparison VD > VC, and writes the result of the comparison to VD and/or LaneFlags and/or the top of the vector conditional execution stack. Can instead be operating on FP32 values, in which case it uses the total order where -NaN < -Inf < ... < -0 < +0 < ... < +Inf < +NaN. Unit: Vector Unit (SFPU), simple sub-unit.

Functional model (from the ISA):

```c
unsigned VB = VD;
lanewise {
  if (VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) {
    bool IsVcSmaller = SignMagIsSmaller(LReg[VC].u32, LReg[VB].u32);
    if (LaneEnabled) {
      if (Mod1 & SFPGT_MOD1_SET_VD) {
        if (VD < 8 || VD == 16) LReg[VD].i32 = IsVcSmaller ? -1 : 0;
      }
      if (Mod1 & SFPGT_MOD1_SET_CC) {
        LaneFlags = IsVcSmaller;
      }
    }
    if (Mod1 & SFPGT_MOD1_MUTATE_STACK) {
      // On an empty stack, this writes Entries[7] (as ReplaceTop does), which only a stack moved past its ends reads.
      FlagStackEntry Top = FlagStack.Top();
      if (Mod1 & SFPGT_MOD1_MUTATE_OR) {
        Top.LaneFlags |= IsVcSmaller;
      } else {
        Top.LaneFlags &= IsVcSmaller;
      }
      FlagStack.ReplaceTop(Top);
    }
  }
}
#define SFPGT_MOD1_SET_CC       1
#define SFPGT_MOD1_MUTATE_STACK 2
#define SFPGT_MOD1_MUTATE_OR    4
#define SFPGT_MOD1_SET_VD       8
bool SignMagIsSmaller(uint32_t C, uint32_t D) {
  // This treats C and D as sign-magnitude integers and determines
  // whether C is less than D. If C and D are instead FP32, this
  // still determines whether C is less than D, using the total
  // order where -NaN < -Inf < ... < -0 < +0 < ... < +Inf < +NaN.
  // For purposes of exposition, remap sign-mag -0 ... -(2^31-1)
  // to two's-comp -1 ... -2^31, then perform two's-comp comparison.
  C ^= (uint32_t)((int32_t)C >> 30) >> 1;
  D ^= (uint32_t)((int32_t)D >> 30) >> 1;
  return (int32_t)C < (int32_t)D;
}
```

ISA: TensixTile/TensixCoprocessor/SFPGT.md

### SFPIADD

Performs lanewise addition or subtraction between two vectors of 32-bit unsigned integers or 32-bit signed two's complement integers, or adds a signed 12-bit immediate to all lanes of such a vector. Lane flags can also be set based on the sign of the result. Unit: Vector Unit (SFPU), simple sub-unit.

Functional model (from the ISA):

```c
unsigned VB = VD;
if (VD < 8 || VD == 16) {
  lanewise {
    if (LaneEnabled) {
      if (Mod1 & SFPIADD_MOD1_ARG_IMM) {
        LReg[VD].u32 = LReg[VC].u32 + SignExtend(Imm12);
      } else if (Mod1 & SFPIADD_MOD1_ARG_2SCOMP_LREG_DST) {
        LReg[VD].u32 = LReg[VC].u32 - LReg[VB].u32;
      } else {
        LReg[VD].u32 = LReg[VC].u32 + LReg[VB].u32;
      }
      if (VD < 8) {
        if (Mod1 & SFPIADD_MOD1_CC_NONE) {
          // Leave LaneFlags as-is.
        } else {
          LaneFlags = LReg[VD].i32 < 0;
        }
        if (Mod1 & SFPIADD_MOD1_CC_GTE0) {
          LaneFlags = !LaneFlags;
        }
      }
    }
  }
}
#define SFPIADD_MOD1_ARG_LREG_DST        0
#define SFPIADD_MOD1_ARG_IMM             1
#define SFPIADD_MOD1_ARG_2SCOMP_LREG_DST 2
#define SFPIADD_MOD1_CC_LT0  0
#define SFPIADD_MOD1_CC_NONE 4
#define SFPIADD_MOD1_CC_GTE0 8
uint32_t SignExtend(uint12_t x) {
  return (uint32_t)(int32_t)(int12_t)x;
}
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPIADD.md

### SFPLE

Operating lanewise on 32-bit sign-magnitude integers, performs a comparison VD <= VC, and writes the result of the comparison to VD and/or LaneFlags and/or the top of the vector conditional execution stack. Can instead be operating on FP32 values, in which case it uses the total order where -NaN < -Inf < ... < -0 < +0 < ... < +Inf < +NaN. Unit: Vector Unit (SFPU), simple sub-unit.

Functional model (from the ISA):

```c
unsigned VB = VD;
lanewise {
  if (VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) {
    bool IsVcGreaterEqual = !SignMagIsSmaller(LReg[VC].u32, LReg[VB].u32);
    if (LaneEnabled) {
      if (Mod1 & SFPLE_MOD1_SET_VD) {
        if (VD < 8 || VD == 16) LReg[VD].i32 = IsVcGreaterEqual ? -1 : 0;
      }
      if (Mod1 & SFPLE_MOD1_SET_CC) {
        LaneFlags = IsVcGreaterEqual;
      }
    }
    if (Mod1 & SFPLE_MOD1_MUTATE_STACK) {
      // On an empty stack, this writes Entries[7] (as ReplaceTop does), which only a stack moved past its ends reads.
      FlagStackEntry Top = FlagStack.Top();
      if (Mod1 & SFPLE_MOD1_MUTATE_OR) {
        Top.LaneFlags |= IsVcGreaterEqual;
      } else {
        Top.LaneFlags &= IsVcGreaterEqual;
      }
      FlagStack.ReplaceTop(Top);
    }
  }
}
#define SFPLE_MOD1_SET_CC       1
#define SFPLE_MOD1_MUTATE_STACK 2
#define SFPLE_MOD1_MUTATE_OR    4
#define SFPLE_MOD1_SET_VD       8
bool SignMagIsSmaller(uint32_t C, uint32_t D) {
  // This treats C and D as sign-magnitude integers and determines
  // whether C is less than D. If C and D are instead FP32, this
  // still determines whether C is less than D, using the total
  // order where -NaN < -Inf < ... < -0 < +0 < ... < +Inf < +NaN.
  // For purposes of exposition, remap sign-mag -0 ... -(2^31-1)
  // to two's-comp -1 ... -2^31, then perform two's-comp comparison.
  C ^= (uint32_t)((int32_t)C >> 30) >> 1;
  D ^= (uint32_t)((int32_t)D >> 30) >> 1;
  return (int32_t)C < (int32_t)D;
}
```

ISA: TensixTile/TensixCoprocessor/SFPLE.md

### SFPLOAD

Move (up to) 32 datums from the even or odd columns of four consecutive rows of Dst to an LReg. To bridge the gap between Dst data types and LReg data types, some data type conversions are supported as part of the instruction, though software might still want a subsequent SFPSTOCHRND or SFPCAST instruction to achieve a richer set of conversions. Unit: Vector Unit (SFPU), load sub-unit.

Reads configuration: `ALU_ACC_CTRL_SFPU_Fp32_enabled` (config word 1), `ALU_FORMAT_SPEC_REG1_SrcB` (config word 1), `ALU_FORMAT_SPEC_REG_SrcB_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_val` (config word 0), `CFG_STATE_ID_StateID` (thread word 0), `DEST_REGW_BASE_Base` (config word 6), `DEST_SP_BASE_Base` (config word 7), `DEST_TARGET_REG_CFG_MATH_Offset` (thread word 1), `SFPU_DEST_FMT_Base` (thread word 4), `SFPU_DEST_FMT_Enable` (thread word 4), `SFPU_STACK_Incr` (thread word 36)

- UNSUPPORTED (do not rely on it) when `(Mod0 == MOD0_FMT_INT32_ALL)`: } else if (ConfigState.DEST_SP_BASE_Base >= 1024) { // In practice the address still steps down by SFPU_STACK_Incr, though Sp stays 0. UnsupportedFunctionality(); (Functional model)

- Scheduling: At least three unrelated Tensix instructions need to execute after a Matrix Unit (FPU) instruction which writes (or accumulates) to Dst and an SFPLOAD instruction which wants to read that same region of Dst. If software lacks useful instructions to fill the gap, any kind of Tensix NOP instruction can be used for this purpose. Software can also use STALLWAIT (with block bit B8 and condition code C4), though the recommendation (in this context) is to insert three unrelated Tensix instructions rather than using STALLWAIT.

ISA: TensixTile/TensixCoprocessor/SFPLOAD.md

### SFPLOADI

Convert a 16-bit immediate to 32 bits and then write it to all lanes of an LReg, or write just 16 bits to the upper or lower half of all lanes of an LReg, leaving the other half of all lanes unchanged. Unit: Vector Unit (SFPU), load sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(VD < 8) and (LaneEnabled)`: case SFPLOADI_MOD0_LOWER:  LReg[VD].u32 = (LReg[VD].u32 & 0xffff0000) | Imm16; break; default: NonContractualBehavior { (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPLOADI.md

### SFPLOADMACRO

This instruction starts by executing as per SFPLOAD to move (up to) 32 datums from Dst to an LReg. It then schedules up to four additional Vector Unit (SFPU) instructions for execution in future cycles, with this consisting of at most one instruction from each of the following four columns: Unit: Vector Unit (SFPU), load sub-unit.

- UNDEFINED (never do it): switch (SequenceBits & 7) { case 0: continue; // Do not schedule anything for this sub-unit. case 1: UndefinedBehavior(); break; (Functional model)
- UNDEFINED (never do it) when `(!SubUnit.CanExecuteOpcode(Insn.Opcode)) and (!SubUnit.CanExecuteOpcode(Insn.Opcode))`: if (!SubUnit.CanExecuteOpcode(Insn.Opcode)) { // This branch applies to StoreSubUnit, which should not be fed SFPNOP. UndefinedBehavior(); (Functional model)

- Scheduling: At least three unrelated Tensix instructions need to execute after a Matrix Unit (FPU) instruction which writes (or accumulates) to Dst and an SFPLOADMACRO instruction which wants to read that same region of Dst. If software lacks useful instructions to fill the gap, any kind of Tensix NOP instruction can be used for this purpose. Software can also use STALLWAIT (with block bit B8 and condition code C4), though the recommendation (in this context) is to insert three unrelated Tensix instructions rather than using STALLWAIT.
- Scheduling: If scheduling Vector Unit (SFPU) instructions for future execution, software should ensure that it doesn't subsequently issue a regular Vector Unit (SFPU) instruction to the same sub-unit for the same cycle.
- Scheduling: A scheduled SFPSTORE is protected from the other clients of Dst for only seven cycles after the SFPLOADMACRO, so a store with a delay of 5 or more cycles, or one whose delay counts instructions, can meet a Matrix Unit (FPU) instruction or an unpack in the same half of Dst; see Dst for what then happens and how far apart to keep them.
- Scheduling: The automatic stalling described in SFPMAD does not apply to instructions scheduled via SFPLOADMACRO: if an instruction in the MAD column writes an LReg (or LReg[16]), an instruction which reads that LReg on the very next cycle will observe its old value, if either of the two instructions was scheduled via SFPLOADMACRO. Software should ensure that at least one cycle separates them.
- Scheduling: If the MAD sub-unit's byte of a Sequence has bit 6 set (so Insn.VD = 16) but schedules SFPNOP (or an instruction which the MAD sub-unit cannot execute, which becomes SFPNOP), and that SFPNOP reaches the MAD sub-unit on the cycle immediately after the MAD sub-unit started an instruction other than SFPNOP (issued or scheduled via SFPLOADMACRO), then every subsequent SFPSWAP (issued or scheduled) writes the value meant for its VD to LReg[16] instead, leaving LReg[VD] unchanged, until the MAD sub-unit next starts an instruction other than SFPNOP. This is a hardware bug; software should not set bit 6 of a MAD sub-unit byte which schedules SFPNOP.
- Scheduling: If SFPCONFIG is used to change LoadMacroConfig.Sequence or LoadMacroConfig.Misc, and the very next Vector Unit (SFPU) instruction is SFPLOADMACRO, then that SFPLOADMACRO might observe either the old value or the new value. Similarly, if SFPCONFIG is used to change LoadMacroConfig.InstructionTemplate[i], an instruction scheduled via SFPLOADMACRO from that template which executes on the very next cycle might be either the old or the new instruction. In both cases, software should insert an SFPNOP instruction immediately after SFPCONFIG.
- Scheduling: If SFPCONFIG is used to change LoadMacroConfig.InstructionTemplate[i] and the very next Vector Unit (SFPU) instruction is written to InstructionTemplate[j] by way of VD ≥ 12 (see LaneConfig.DISABLE_BACKDOOR_LOAD), then InstructionTemplate[i] might end up containing either the value from SFPCONFIG or the instruction bits of that next instruction. Software should insert an SFPNOP instruction between them.
- Scheduling: For the purpose of writing to InstructionTemplate[VD - 12] via VD ≥ 12, the VD field of SFPLOAD, SFPLOADI, SFPSTORE and SFPLUT is in bits 23:20 of the instruction, and that of every other instruction is in bits 7:4. SFPCONFIG and SFPLOADMACRO are never written to InstructionTemplate this way.

ISA: TensixTile/TensixCoprocessor/SFPLOADMACRO.md

### SFPLUT

Operating lanewise, performs one of the FP32 multiply then add variants from the following table: Unit: Vector Unit (SFPU), MAD sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod0 & 3)`: ```c if (Mod0 & 3) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

- Scheduling: As per SFPMAD.

ISA: TensixTile/TensixCoprocessor/SFPLUT.md

### SFPLUTFP32

Operating lanewise, performs one of the FP32 multiply then add variants from one of the following tables. After the computation, the sign bit of the result can optionally be replaced with the original sign bit of LReg[3]. Unit: Vector Unit (SFPU), MAD sub-unit.

- Scheduling: As per SFPMAD.
- Scheduling: For the purpose of computing the result, the Mod1 field from the instruction encoding is used. However, for the purpose of automatic instruction scheduling, the Mod1Mirror field from the instruction encoding is used, and furthermore only the SFPLUTFP32_MOD1_INDIRECT_VD bit therein is used. The implications for the automatic stalling logic are:
- Scheduling: * When SFPLUTFP32_MOD1_INDIRECT_VD is set in Mod1Mirror: the stalling logic conservatively assumes that SFPLUTFP32 reads from every LReg and writes to every LReg.
- Scheduling: * When SFPLUTFP32_MOD1_INDIRECT_VD is clear in Mod1Mirror: the stalling logic conservatively assumes that SFPLUTFP32 reads from every LReg other than LReg[7], and writes to VD.
- Scheduling: When using SFPLUTFP32_MOD1_FP16_3ENTRY_TABLE, the stalling logic is conservative: it assumes that LReg[4], LReg[5], and LReg[6] are read, even though SFPLUTFP32_MOD1_FP16_3ENTRY_TABLE doesn't depend on any of these. This can have negative effects on performance. Software can work around this by entirely disabling the automatic stalling logic, with the tradeoff that software then becomes responsible for correct instruction scheduling.

ISA: TensixTile/TensixCoprocessor/SFPLUTFP32.md

### SFPLZ

Performs lanewise count leading zeroes (lzcnt) on a vector of 32-bit unsigned integers or on the magnitudes of a vector of sign-magnitude integers. Inputs equal to zero are considered to have 32 leading zeroes. Lane flags can also be set based on whether the input was equal to zero. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 & 1)`: ```c if (Mod1 & 1) { // Reserved instruction modifier NonContractualBehavior { (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPLZ.md

### SFPMAD

Performs lanewise FP32 VD = ±(VA * VB) ± VC. In some modes, the VA and/or VD indices from the instruction bits are ignored, and instead come from the low four bits of LReg[7] (which allows these bits to potentially differ between lanes). Unit: Vector Unit (SFPU), MAD sub-unit.

- Scheduling: SFPMAD requires two cycles to compute its result. If SFPMAD is used, hardware will ensure that on the next cycle, the Vector Unit (SFPU) does not execute an instruction which reads from any location written to by the SFPMAD. If a thread presents a Vector Unit (SFPU) instruction which wants to read from such a location, then hardware will automatically stall the thread for one cycle. If SFPMAD_MOD1_INDIRECT_VA is used, the stalling logic conservatively assumes that SFPMAD reads from every LReg. Similarly, if SFPMAD_MOD1_INDIRECT_VD is used, the stalling logic conservatively assumes that SFPMAD writes to every LReg. This can lead to decreased performance when these modifiers are used.
- Scheduling: Automatic stalling does not apply to SFPMAD instructions executed as part of an SFPLOADMACRO sequence. When constructing such sequences, software must ensure a gap of at least one cycle between the SFPMAD instruction and any instruction consuming the output of SFPMAD.
- Scheduling: Due to hardware bugs, a handful of cases are not detected by the automatic stalling logic:
- Scheduling: * SFPAND when SFPAND_MOD1_USE_VB is used: the stalling logic ignores SFPAND_MOD1_USE_VB, and therefore thinks that SFPAND always reads from VD and never reads from VB.
- Scheduling: * SFPOR when SFPOR_MOD1_USE_VB is used: the stalling logic ignores SFPOR_MOD1_USE_VB, and therefore thinks that SFPOR always reads from VD and never reads from VB.
- Scheduling: * SFPARECIP when SFPARECIP_MOD1_COND_RECIP is used: the stalling logic thinks that SFPARECIP reads from VD in this mode, whereas it actually reads from VB.
- Scheduling: * SFPIADD: the stalling logic does not realize that SFPIADD reads from VD.
- Scheduling: * SFPSHFT: the stalling logic does not realize that SFPSHFT reads from VD.
- Scheduling: * SFPCONFIG: the stalling logic does not realize that SFPCONFIG can read from LReg[0].
- Scheduling: * SFPSETEXP, SFPSETMAN and SFPSETSGN without their _MOD1_ARG_IMM modifier: the stalling logic has the modifier backwards, so it thinks that these instructions read from VD when _MOD1_ARG_IMM is used (they don't), and doesn't realize that they read from VD when it isn't.
- Scheduling: * SFPSWAP in all modes _except_ SFPSWAP_MOD1_SWAP: these modes read from VC and VD during their 1<sup>st</sup> cycle to compare them, and then read them _again_ during their 2<sup>nd</sup> cycle if they need to be swapped, but the stalling logic does not realize that any reads are performed during the 1<sup>st</sup> cycle.
- Scheduling: * SFPSHFT2 when SFPSHFT2_MOD1_SUBVEC_SHFLROR1_AND_COPY4 or SFPSHFT2_MOD1_SUBVEC_SHFLROR1 or SFPSHFT2_MOD1_SUBVEC_SHFLSHR1 are used: the stalling logic does not realize that these modes of SFPSHFT2 read anything.
- Scheduling: * SFPSHFT2 when SFPSHFT2_MOD1_SHFT_LREG or SFPSHFT2_MOD1_SHFT_IMM are used: the stalling logic thinks that these modes of SFPSHFT2 read from VD whereas they actually read from VB.
- Scheduling: * SFPLOADI with SFPLOADI_MOD0_UPPER or SFPLOADI_MOD0_LOWER, and SFPLOAD with MOD0_FMT_HI16_ONLY or MOD0_FMT_LO16_ONLY: these write half of LReg[VD] and preserve the other half, but if SFPMAD wrote the same LReg, the half that should be preserved is instead an UnpredictableValue().
- Scheduling: If SFPMAD is followed by one of the above cases, with SFPMAD writing to a location which is not detected by the automatic stalling logic, software must ensure a gap of at least one cycle between SFPMAD and the consuming instruction. An SFPNOP instruction can be inserted to ensure this.
- Scheduling: A Matrix Unit (FPU) instruction pushed right behind an SFPSTORE that this stall holds back can access Dst before the SFPSTORE does; see Dst.

ISA: TensixTile/TensixCoprocessor/SFPMAD.md

### SFPMOV

Usually just moves one vector register to another, though some other modes of operation are also available: Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 & 4)`: bool AllLanes = Mod1 == SFPMOV_MOD1_ALL_LANES_ENABLED; if (Mod1 & 4) { // Reserved instruction modifier NonContractualBehavior { (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPMOV.md

### SFPMUL

Identical to SFPMAD, but is the preferred opcode when VC == 9, as this causes the computation to be lanewise FP32 VD = ±(VA * VB) ± 0 (see the definition of [LReg[9]](LReg.md)). If software cares about preserving the sign of negative zero in multiplications, it should use SFPMUL with VC == 9 and SFPMAD_MOD1_NEGATE_VC set within Mod1, as -0 rather than +0 is the identity element in floating-point addition. Do not use this instruction unless VC == 9; use SFPMAD instead for other cases. Unit: Vector Unit (SFPU), MAD sub-unit.

- Scheduling: As per SFPMAD.

ISA: TensixTile/TensixCoprocessor/SFPMUL.md

### SFPMUL24

Performs lanewise multiplication of two 23-bit integers, returning either the low 23 bits or high 23 bits of their product. In some modes, the VA and/or VD indices from the instruction bits are ignored, and instead come from the low four bits of LReg[7] (which allows these bits to potentially differ between lanes). Due to how the floating-point datapath is reused for SFPMUL24, an exotic shift/add-like operation is seen after the multiply when the exponent field of LReg[VC] is not zero. This is UnsupportedFunctionality, so software should turn this operation into a no-op by always setting VC == 9 (which refers to the constant zero; see the definition of [LReg[9]](LReg.md)). Unit: Vector Unit (SFPU), MAD sub-unit.

- UNSUPPORTED (do not rely on it): This is UnsupportedFunctionality, so software should turn this operation into a no-op by always setting VC == 9 (which refers to the constant zero; see the definition of [LReg[9]](LReg.md)). (`SFPMUL24` (Vectorized multiply of 23-bit integers))
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 & 2)`: ```c if (Mod1 & 2) { // Reserved instruction modifier NonContractualBehavior { (Functional model)
- UNSUPPORTED (do not rely on it) when `(VD < 12 || LaneConfig[Lane].DISABLE_BACKDOOR_LOAD) and (LaneEnabled) and ((c >> 23) & 0xff)`: // Current silicon is seen to give d = Mul24ShiftAdd(d, c) (from reuse of the floating-point datapath), but this // is not verified UnsupportedFunctionality(); (Functional model)

- Scheduling: As per SFPMAD.

ISA: TensixTile/TensixCoprocessor/SFPMUL24.md

### SFPMULI

Performs lanewise FP32 VD = ±VD * BF16ToFP32(Imm16) + 0. Note that the embedded + 0 causes negative zero to become positive zero. Unit: Vector Unit (SFPU), MAD sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 & 5)`: ```c if (Mod1 & 5) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

- Scheduling: As per SFPMAD.

ISA: TensixTile/TensixCoprocessor/SFPMULI.md

### SFPNOP

Does nothing other than occupying a Vector Unit (SFPU) sub-unit for one cycle. Unit: Vector Unit (SFPU), load sub-unit (or, if scheduled via SFPLOADMACRO, simple sub-unit or MAD sub-unit or round sub-unit).

Functional model (from the ISA):

```c
// Causes no effects
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPNOP.md

### SFPNOT

Performs lanewise bitwise-not on a vector of 32-bit unsigned integers. Unit: Vector Unit (SFPU), simple sub-unit.

Functional model (from the ISA):

```c
if (VD < 8 || VD == 16) {
  lanewise {
    if (LaneEnabled) {
      LReg[VD].u32 = ~LReg[VC].u32;
    }
  }
}
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPNOT.md

### SFPOR

Performs lanewise bitwise-or between two vectors of 32-bit unsigned integers. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 > 1)`: ```c if (Mod1 > 1) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

ISA: TensixTile/TensixCoprocessor/SFPOR.md

### SFPPOPC

In its simplest mode, SFPPOPC pops from the vector conditional execution stack, replacing LaneFlags and UseLaneFlagsForLaneEnable with values popped from the stack. In its more complex modes, SFPPOPC peeks from the vector conditional execution stack, mutating LaneFlags and UseLaneFlagsForLaneEnable in various ways based on the contents of the top of the stack. The simple mode must not be used when the stack is empty (what current hardware then does is a NonContractualBehavior; see the flag stack). Due to a hardware bug, the complex modes should not be used when the stack is full. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed): The simple mode must not be used when the stack is empty (what current hardware then does is a NonContractualBehavior; see the flag stack). (`SFPPOPC` (Pop or peek vector conditional execution stack))
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) and (FlagStack.Size() > 8)`: // Peek at stack top (false and false when the stack is empty). if (FlagStack.Size() > 8) { NonContractualBehavior { (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) and (Mod1 == 0) and (FlagStack.IsEmpty())`: if (FlagStack.IsEmpty()) { // Software should avoid using `Mod1 == 0` when the stack is empty. NonContractualBehavior { (Functional model)

ISA: TensixTile/TensixCoprocessor/SFPPOPC.md

### SFPPUSHC

Pushes a copy of the current lane predication masks (per-lane LaneFlags and UseLaneFlagsForLaneEnable) onto the vector conditional execution stack. The stack has a maximum capacity of eight elements, and this instruction must not be used if the stack is already full (what current hardware then does is a NonContractualBehavior; see the flag stack). Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed): The stack has a maximum capacity of eight elements, and this instruction must not be used if the stack is already full (what current hardware then does is a NonContractualBehavior; see the flag stack). (`SFPPUSHC` (Push onto vector conditional execution stack))
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) and (Mod1 == 0) and (FlagStack.Size() >= 8)`: if (FlagStack.Size() >= 8) { // Software should avoid using `Mod1 == 0` when the stack is full. NonContractualBehavior { (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) and (not (Mod1 == 0)) and (FlagStack.IsEmpty() || FlagStack.Size() > 8)`: (Size() above 8 is only reached after an earlier NonContractualBehavior.) (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) and (not (Mod1 == 0)) and (FlagStack.IsEmpty() || FlagStack.Size() > 8)`: // Software should avoid using `Mod1 != 0` when the stack is empty. // (Size() above 8 is only reached after an earlier NonContractualBehavior.) NonContractualBehavior { (Functional model)

ISA: TensixTile/TensixCoprocessor/SFPPUSHC.md

### SFPSETCC

Operating lanewise, performs a comparison VC < 0 or VC != 0 or VC >= 0 or VC == 0, and writes the result of the comparison to LaneFlags. The elements of the input vector can be any type of 32-bit data, though software should ensure that sign-magnitude integers and FP32 have had negative zero flushed to positive zero. Unit: Vector Unit (SFPU), simple sub-unit.

Functional model (from the ISA):

```c
lanewise {
  if (VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) {
    if (LaneEnabled) {
      if (!UseLaneFlagsForLaneEnable) {
        LaneFlags = false;
      } else if (Mod1 & SFPSETCC_MOD1_CLEAR) {
        LaneFlags = false;
      } else if (Mod1 & SFPSETCC_MOD1_IMM_BIT0) {
        LaneFlags = (Imm1 != 0);
      } else {
        int32_t c = LReg[VC].i32;
        switch (Mod1) {
        case SFPSETCC_MOD1_LREG_LT0:  LaneFlags = (c <  0); break;
        case SFPSETCC_MOD1_LREG_NE0:  LaneFlags = (c != 0); break;
        case SFPSETCC_MOD1_LREG_GTE0: LaneFlags = (c >= 0); break;
        case SFPSETCC_MOD1_LREG_EQ0:  LaneFlags = (c == 0); break;
        }
      }
    }
  }
}
#define SFPSETCC_MOD1_IMM_BIT0  1
#define SFPSETCC_MOD1_CLEAR     8
#define SFPSETCC_MOD1_LREG_LT0  0
#define SFPSETCC_MOD1_LREG_NE0  2
#define SFPSETCC_MOD1_LREG_GTE0 4
#define SFPSETCC_MOD1_LREG_EQ0  6
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPSETCC.md

### SFPSETEXP

Operating lanewise, combines the FP32 exponent bits from one place (either an immediate, or part of the destination register) with the FP32 sign and mantissa bits from somewhere else. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 > 3)`: ```c if (Mod1 > 3) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPSETEXP.md

### SFPSETMAN

Operating lanewise, combines the FP32 mantissa bits from one place (either an immediate, or part of the destination register) with the FP32 sign and exponent bits from somewhere else. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 > 1)`: ```c if (Mod1 > 1) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPSETMAN.md

### SFPSETSGN

Operating lanewise, combines the FP32 sign bit from one place (either an immediate, or part of the destination register) with the FP32 exponent and mantissa bits from somewhere else. Can instead be operating on sign-magnitude integers, combining the sign bit from one place (either an immediate, or part of the destination register) with the magnitude bits from somewhere else. In either case, when the sign bit comes from an immediate, this is computing either the absolute value or the negated absolute value. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Mod1 > 1)`: ```c if (Mod1 > 1) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPSETSGN.md

### SFPSHFT

Performs lanewise bitwise shift left or arithmetic shift right or bitwise shift right on a vector of 32-bit integers. Unit: Vector Unit (SFPU), simple sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `((Mod1 > 7) || (Mod1 == 4) || (Mod1 == 6))`: ```c if ((Mod1 > 7) || (Mod1 == 4) || (Mod1 == 6)) { // Reserved instruction modifiers NonContractualBehavior { (Functional model)

ISA: TensixTile/TensixCoprocessor/SFPSHFT.md

### SFPSHFT2

Performs some kind of bitwise shift within vector lanes, or some kind of shuffle of vector lanes. The exact behavior is determined by the Mod1 field; see the functional model for descriptions of each mode. Unit: Vector Unit (SFPU), round sub-unit.

- NON-CONTRACTUAL (silicon does it today; not guaranteed): (see below); issued directly, this mode is NonContractualBehavior. (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): break; default: // Mod1 7 - 15 NonContractualBehavior { (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): Issuing it directly is NonContractualBehavior: current silicon does what the functional model says, but software should use SFPSHFT with SFPSHFT_MOD1_ARG_IMM_USE_VC instead. (Functional model)
- UNDEFINED (never do it): Violations of this restriction result in UndefinedBehavior. (Instruction scheduling)

- Scheduling: If SFPSHFT2_MOD1_SUBVEC_SHFLROR1_AND_COPY4 or SFPSHFT2_MOD1_SUBVEC_SHFLROR1 or SFPSHFT2_MOD1_SUBVEC_SHFLSHR1 are used, then on the next cycle, the only instruction that the Vector Unit (SFPU) can accept is SFPNOP. If a thread presents any other Vector Unit (SFPU) instruction, then hardware will automatically stall the thread for one cycle. As such, software does not _need_ to insert an SFPNOP instruction after these modes of SFPSHFT2, but if it does regardless, the sequence of SFPSHFT2 and SFPNOP only requires two cycles rather than three.
- Scheduling: Automatic stalling does not apply to SFPSHFT2 instructions executed as part of an SFPLOADMACRO sequence. When constructing such sequences, software should ensure at least one idle cycle occurs after an SFPSHFT2 instruction with SFPSHFT2_MOD1_SUBVEC_SHFLROR1_AND_COPY4 or SFPSHFT2_MOD1_SUBVEC_SHFLROR1 or SFPSHFT2_MOD1_SUBVEC_SHFLSHR1. Violations of this restriction result in UndefinedBehavior.

ISA: TensixTile/TensixCoprocessor/SFPSHFT2.md

### SFPSTOCHRND

This instruction has three distinct modes:

ISA: TensixTile/TensixCoprocessor/SFPSTOCHRND.md

### SFPSTOCHRND_FloatFloat

Operating lanewise, reduces mantissa precision of an FP32 value down from 23 bits to either 7 bits or 10 bits. The discarded mantissa bits are used for rounding, which can be: Unit: Vector Unit (SFPU), round sub-unit.

Functional model (from the ISA):

```c
if (Mod1 != SFPSTOCHRND_MOD1_FP32_TO_FP16A
 && Mod1 != SFPSTOCHRND_MOD1_FP32_TO_FP16B) {
  // Is some other flavour of SFPSTOCHRND; see other pages for details.
  return;
}
lanewise {
  if (VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) {
    if (LaneEnabled) {
      uint32_t PRNGBits = AdvancePRNG() & 0x7fffff; // 23 bits
      switch (RoundingMode) {
      case SFPSTOCHRND_RND_NEAREST: PRNGBits = 0x400000; break;
      case SFPSTOCHRND_RND_ZERO:    PRNGBits = 0x7fffff; break;
      }
      uint32_t x = LReg[VC].u32; // FP32.
      uint32_t Exp = (x >> 23) & 0xff;
      if (Exp == 0) {
        // Denormal or zero? Becomes zero.
        x = 0;
      } else if (Exp == 255) {
        // +Infinity or +NaN? Becomes +Infinity.
        // -Infinity or -NaN? Becomes -Infinity.
        x &= 0xff800000u;
      } else if (Mod1 == SFPSTOCHRND_MOD1_FP32_TO_FP16A) {
        // Keep 10 bits of mantissa precision, discard 13 bits (use them for rounding).
        uint32_t DiscardedBits = x & 0x1fff;
        x -= DiscardedBits;
        if (DiscardedBits >= (PRNGBits >> 10)) x += 0x2000;
      } else /* Mod1 == SFPSTOCHRND_MOD1_FP32_TO_FP16B */ {
        // Keep 7 bits of mantissa precision, discard 16 bits (use them for rounding).
        uint32_t DiscardedBits = x & 0xffff;
        x -= DiscardedBits;
        if (DiscardedBits >= (PRNGBits >> 7)) x += 0x10000;
      }
      if (VD < 8 || VD == 16) {
        LReg[VD].u32 = x; // FP32.
      }
    }
  }
}
#define SFPSTOCHRND_MOD1_FP32_TO_FP16A  0
```

ISA: TensixTile/TensixCoprocessor/SFPSTOCHRND_FloatFloat.md

### SFPSTOCHRND_FloatInt

Operating lanewise, starts with FP32, rounds that to an integer (can be stochastic or round to nearest with ties away from zero or round to zero †), then does one of: Unit: Vector Unit (SFPU), round sub-unit.

Functional model (from the ISA):

```c
bool KeepSign;
uint32_t MaxMagnitude;
switch (Mod1) {
case SFPSTOCHRND_MOD1_FP32_TO_INT8  : KeepSign = true ; MaxMagnitude =   127; break;
case SFPSTOCHRND_MOD1_FP32_TO_UINT8 : KeepSign = false; MaxMagnitude =   255; break;
case SFPSTOCHRND_MOD1_FP32_TO_INT16 : KeepSign = true ; MaxMagnitude = 32767; break;
case SFPSTOCHRND_MOD1_FP32_TO_UINT16: KeepSign = false; MaxMagnitude = 65535; break;
default:
  // Is some other flavour of SFPSTOCHRND; see other pages for details.
  return;
}
lanewise {
  if (VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) {
    if (LaneEnabled) {
      uint32_t PRNGBits = AdvancePRNG() & 0x7fffff;
      switch (RoundingMode) {
      case SFPSTOCHRND_RND_NEAREST: PRNGBits = 0x400000; break;
      case SFPSTOCHRND_RND_ZERO:    PRNGBits = 0x7fffff; break;
      }
      uint32_t c = LReg[VC].u32; // FP32.
      uint32_t Sign = KeepSign ? (c & 0x80000000u) : 0;
      int32_t Exp = ((c >> 23) & 0xff) - 127;
      uint64_t Mag;
      if (Exp < -1) {
        // |x| < 0.5 always becomes zero.
        Mag = 0;
        Sign = 0;
      } else if (Exp >= 16) {
        // |x| ≥ 2**16 always becomes maximum magnitude, as does NaN.
        Mag = MaxMagnitude;
      } else {
        Mag = 0x800000 | (c & 0x7fffff);
        Mag = (Exp >= 0) ? Mag << Exp : Mag >> -Exp;
        Mag = (Mag >> 23) + ((Mag & 0x7fffff) >= PRNGBits);
        if (Mag > MaxMagnitude) Mag = MaxMagnitude;
        if (Mag == 0) Sign = 0;
      }
      if (VD < 8 || VD == 16) {
        LReg[VD].u32 = Sign + Mag; // Sign-magnitude integer.
      }
```

ISA: TensixTile/TensixCoprocessor/SFPSTOCHRND_FloatInt.md

### SFPSTOCHRND_IntInt

Operating lanewise, starts with a 32-bit sign-magnitude integer, shifts the magnitude right by some number of bits (the discarded bits are used for rounding, which can be stochastic or round to nearest with ties away from zero or round to zero †), then either clamps to the range -127 through +127 or takes the absolute value and then clamps to the range 0 through 255. The result remains a 32-bit sign-magnitude integer, though if the absolute value was taken, the result can be interpreted as any kind of integer. Unit: Vector Unit (SFPU), round sub-unit.

Functional model (from the ISA):

```c
if (Mod1 != SFPSTOCHRND_MOD1_INT32_TO_UINT8
 && Mod1 != SFPSTOCHRND_MOD1_INT32_TO_INT8) {
  // Is some other flavour of SFPSTOCHRND; see other pages for details.
  return;
}
lanewise {
  if (VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) {
    if (LaneEnabled) {
      uint32_t PRNGBits = AdvancePRNG() & 0x7fffff;
      switch (RoundingMode) {
      case SFPSTOCHRND_RND_NEAREST: PRNGBits = 0x400000; break;
      case SFPSTOCHRND_RND_ZERO:    PRNGBits = 0x7fffff; break;
      }
      uint32_t c = LReg[VC].u32; // Sign-magnitude integer.
      uint32_t Sign = c & 0x80000000u;
      uint64_t Mag  = c & 0x7fffffffu;
      Mag <<= 23;
      Mag >>= UseImm5 ? Imm5 : (LReg[VB].u32 & 31);
      if (c != 0) { // +0 is never rounded up, even when PRNGBits is 0 (-0 can be)
        Mag = (Mag >> 23) + ((Mag & 0x7fffff) >= PRNGBits);
      }
      if (Mod1 == SFPSTOCHRND_MOD1_INT32_TO_UINT8) {
        if (Mag > 255) Mag = 255;
        Sign = 0;
      } else /* Mod1 == SFPSTOCHRND_MOD1_INT32_TO_INT8 */ {
        if (Mag > 127) Mag = 127;
        if (Mag == 0) Sign = 0;
      }
      if (VD < 8 || VD == 16) {
        LReg[VD].u32 = Sign + Mag; // Sign-magnitude integer.
      }
    }
  }
}
#define SFPSTOCHRND_MOD1_INT32_TO_UINT8 4
#define SFPSTOCHRND_MOD1_INT32_TO_INT8  5
#define SFPSTOCHRND_RND_NEAREST 0
#define SFPSTOCHRND_RND_STOCH 1
#define SFPSTOCHRND_RND_ZERO 2
```

ISA: TensixTile/TensixCoprocessor/SFPSTOCHRND_IntInt.md

### SFPSTORE

Move (up to) 32 datums from an LReg to the even or odd columns of four consecutive rows of Dst. To bridge the gap between LReg data types and Dst data types, some data type conversions are supported as part of the instruction, though software might still want a preceding SFPSTOCHRND or SFPCAST instruction to achieve a richer set of conversions. Unit: Vector Unit (SFPU).

Reads configuration: `ALU_ACC_CTRL_SFPU_Fp32_enabled` (config word 1), `ALU_FORMAT_SPEC_REG1_SrcB` (config word 1), `ALU_FORMAT_SPEC_REG_SrcB_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcB_val` (config word 0), `CFG_STATE_ID_StateID` (thread word 0), `DEST_REGW_BASE_Base` (config word 6), `DEST_SP_BASE_Base` (config word 7), `DEST_TARGET_REG_CFG_MATH_Offset` (thread word 1), `SFPU_DEST_FMT_Base` (thread word 4), `SFPU_DEST_FMT_Enable` (thread word 4), `SFPU_STACK_Incr` (thread word 36)

Functional model (from the ISA):

```c
uint1_t StateID = ThreadConfig[CurrentThread].CFG_STATE_ID_StateID;
auto& ConfigState = Config[StateID];
// Resolve MOD0_FMT_SRCB to something concrete.
if (Mod0 == MOD0_FMT_SRCB) {
  if (ConfigState.ALU_ACC_CTRL_SFPU_Fp32_enabled) {
    Mod0 = MOD0_FMT_FP32;
  } else {
    uint4_t SrcBFmt = ConfigState.ALU_FORMAT_SPEC_REG_SrcB_override ? ConfigState.ALU_FORMAT_SPEC_REG_SrcB_val : ConfigState.ALU_FORMAT_SPEC_REG1_SrcB;
    if ((TTArchitecture == Blackhole) && ThreadConfig[CurrentThread].SFPU_DEST_FMT_Enable) {
      SrcBFmt = ThreadConfig[CurrentThread].SFPU_DEST_FMT_Base;
    }
    if (SrcBFmt in {FP32, TF32, BF16, BFP8, BFP4, BFP2, INT32, INT16}) {
      Mod0 = MOD0_FMT_BF16;
    } else {
      Mod0 = MOD0_FMT_FP16;
    }
  }
}
// Apply various Dst address adjustments.
// The top 8 bits of Addr end up selecting an aligned group of four rows of Dst, the
// next bit selects between even and odd columns, and the low bit goes unused.
uint10_t Addr = Imm10 + ThreadConfig[CurrentThread].DEST_TARGET_REG_CFG_MATH_Offset;
uint10_t DstOffset = RWCs[CurrentThread].Dst + ConfigState.DEST_REGW_BASE_Base;
uint10_t SpOffset = RWCs[CurrentThread].Sp + ConfigState.DEST_SP_BASE_Base;
if (Mod0 == MOD0_FMT_INT32_ALL) {
  Addr += SpOffset + (DstOffset & 3);
  RWCs[CurrentThread].Sp += ThreadConfig[CurrentThread].SFPU_STACK_Incr;
} else {
  Addr += DstOffset + (SpOffset & 3);
}
for (unsigned Lane = 0; Lane < 32; ++Lane) {
  if (LaneConfig[Lane].BLOCK_DEST_WR_FROM_SFPU) continue;
  if (VD < 12 || LaneConfig[Lane].DISABLE_BACKDOOR_LOAD) {
    if (LaneEnabled[Lane] || Mod0 == MOD0_FMT_INT32_ALL) {
      uint32_t Datum = LReg[VD][Lane].u32;
      uint10_t Row = (Addr & ~3) + (Lane / 8);
      uint4_t Column = (Lane & 7) * 2;
      if ((Addr & 2) || LaneConfig[Lane & 7].DEST_WR_COL_EXCHANGE) {
        Column += 1;
      }
```

ISA: TensixTile/TensixCoprocessor/SFPSTORE.md

### SFPSWAP

In its simplest mode, SFPSWAP swaps the contents of two vectors. In the next mode up, it takes two vectors of FP32 or two vectors of 32-bit sign-magnitude integers, simultaneously computes the lanewise minimum and lanewise maximum, and returns both vectors. In its most complex mode, it can be used for argmin+argmax: conditionally swap a pair of vectors (lanewise) based on the results of comparing a different pair of vectors (lanewise). Unit: Vector Unit (SFPU).

- NON-CONTRACTUAL (silicon does it today; not guaranteed): In all lanes, VD = max and VC = min; current silicon behavior (not architecturally guaranteed) (Functional model)

- Scheduling: If SFPSWAP is used, then on the next cycle, the only instruction that the Vector Unit (SFPU) can accept is SFPNOP. If a thread presents any other Vector Unit (SFPU) instruction, then hardware will automatically stall the thread for one cycle. As such, software does not _need_ to insert an SFPNOP instruction after SFPSWAP, but if it does regardless, the sequence of SFPSWAP and SFPNOP only requires two cycles rather than three.
- Scheduling: Unlike on Wormhole, that stall is all the instruction after SFPSWAP needs: its writes never collide with the SFPSWAP's second write, whether it is SFPSTOCHRND, SFPSHFT2, an instruction whose VD comes from LReg[7], or a write of half an LReg, so no SFPNOP is needed before any of these.
- Scheduling: Automatic stalling does not apply to SFPSWAP instructions executed as part of an SFPLOADMACRO sequence. When constructing such sequences, software should be aware that SFPSWAP executes for two cycles: it reads VC and VD on its 1<sup>st</sup> cycle to compare them, and then if a swap is to be performed, the 2<sup>nd</sup> cycle involves reading VC and VD again and then writing them (swapped around).
- Scheduling: In all modes except SFPSWAP_MOD1_SWAP, the reads SFPSWAP performs during its 1<sup>st</sup> cycle are not seen by the automatic stalling that follows SFPMAD and the other instructions which write their result a cycle late. If SFPSWAP is issued on the cycle right after such an instruction writes to VC or VD, it compares the value from before that write, but moves the value that was written, so the result of the comparison can be wrong. Whether the two instructions issue on consecutive cycles depends on timing as well as on the instruction sequence, so software must ensure a gap of at least one cycle between them; an SFPNOP or any unrelated Vector Unit (SFPU) instruction in between is sufficient.

ISA: TensixTile/TensixCoprocessor/SFPSWAP.md

### SFPTRANSP

Viewing each vector register as a 4x8 grid of lanes, a group of four registers is stacked vertically to form a 16x8 grid, then a transpose is performed within each column: the 16 values in the column are reshaped to 4x4, transposed, then reshaped back. This is applied to LReg[0:4] and also to LReg[4:8]. Unit: Vector Unit (SFPU), simple sub-unit.

Functional model (from the ISA):

```c
if (VD < 12 || LaneConfig.DISABLE_BACKDOOR_LOAD) {
  Transpose4(0);
  Transpose4(4);
}
void Transpose4(unsigned Base) {
  for (unsigned Column = 0; Column < 8; ++Column) {
    for (unsigned i = 0; i < 4; ++i) {
      for (unsigned j = 0; j < i; ++j) {
        auto ij = LReg[Base + i][j * 8 + Column];
        auto ji = LReg[Base + j][i * 8 + Column];
        if (LaneEnabled[j * 8 + Column]) LReg[Base + i][j * 8 + Column] = ji;
        if (LaneEnabled[i * 8 + Column]) LReg[Base + j][i * 8 + Column] = ij;
      }
    }
  }
}
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPTRANSP.md

### SFPXOR

Performs lanewise bitwise exclusive-or between two vectors of 32-bit unsigned integers. Unit: Vector Unit (SFPU), simple sub-unit.

Functional model (from the ISA):

```c
unsigned VB = VD;
if (VD < 8 || VD == 16) {
  lanewise {
    if (LaneEnabled) {
      LReg[VD].u32 = LReg[VB].u32 ^ LReg[VC].u32;
    }
  }
}
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/SFPXOR.md

### SHIFTDMAREG

Performs an unsigned bitwise shift (left or right) of one Tensix GPR by another, or of one Tensix GPR by a 5-bit immediate. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`SHIFTDMAREG` (Perform bitwise shift on GPRs))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it): case SHIFTDMAREG_MODE_LEFT:  ResultVal = LeftVal << RightVal; break; case SHIFTDMAREG_MODE_RIGHT: ResultVal = LeftVal >> RightVal; break; default: UndefinedBehavior(); break; (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SHIFTDMAREG.md

### SHIFTXA

An aligned block of 16 rows of SrcA is shifted left or right by one lane, with the vacant lane filled with zero, and written to the first 16 rows of SrcA. On Wormhole, a hardware bug makes it difficult to choose the block; on Blackhole, the block is always the first 16 rows. This instruction is UnsupportedFunctionality and its use is strongly discouraged. Unit: Matrix Unit (FPU).

Reads configuration: `ALU_FORMAT_SPEC_REG0_SrcA` (config word 1), `ALU_FORMAT_SPEC_REG_SrcA_override` (config word 0), `ALU_FORMAT_SPEC_REG_SrcA_val` (config word 0)

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged. (`SHIFTXA` (Shift 16 rows of `SrcA` left or right by one lane))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): This is a NonContractualBehavior. (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SHIFTXA.md

### SHIFTXB

One row of SrcB is either rotated left by one lane, or shifted left by one lane and the rightmost lane set to zero. Unit: Matrix Unit (FPU).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: its only known usage is debug code that dumps SrcB. (`SHIFTXB` (Shift or rotate one row of `SrcB` left by one lane))
- UNSUPPORTED (do not rely on it): Only known usage is debug dumps of SrcB (Functional model)

- Scheduling: If SHIFTXB is used, then on the next cycle, the Matrix Unit (FPU) is not able to accept any instruction. If a thread presents any Matrix Unit (FPU) instruction, then hardware will automatically stall the thread for one cycle.

ISA: WormholeB0/TensixTile/TensixCoprocessor/SHIFTXB.md

### STALLWAIT

One or more assorted conditions are selected using a bitmask, and one or more blocked instructions are selected using another bitmask. The issuing thread can continue execution until one of the blocked instructions is reached, at which point execution of the thread is paused until all of the selected conditions are simultaneously met. Unit: Sync Unit.

- UNSUPPORTED (do not rely on it): A BlockMask or ConditionMask of zero is UnsupportedFunctionality, and its use is strongly discouraged: it has no known usage. (`STALLWAIT` (Limit thread execution until assorted conditions met))
- UNSUPPORTED (do not rely on it) when `(ConditionMask == 0 || BlockMask == 0)`: A mask of zero: no known usage (Functional model)
- UNSUPPORTED (do not rely on it) when `(ConditionMask & ((1u << 6) | (1u << 9)))`: C6 and C9: no known usage (Functional model)
- UNSUPPORTED (do not rely on it): Conditions C6 and C9 are UnsupportedFunctionality, and their use is strongly discouraged: they have no known usage. (Condition mask)

ISA: TensixTile/TensixCoprocessor/STALLWAIT.md

### STOREIND

This instruction has three distinct modes:

ISA: WormholeB0/TensixTile/TensixCoprocessor/STOREIND.md

### STOREIND_L1

Write between 8 and 128 bits from Tensix GPR(s) to L1. The instruction completes execution as soon as the write-request has been sent towards L1, at which point the thread's next instruction can execute. Note that until the write-request subsequently reaches L1, clients other than the Scalar Unit will not observe the write. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction (in all three of its modes) is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`STOREIND` (L1 write from GPR))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it): Address must be in L1 (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/STOREIND_L1.md

### STOREIND_MMIO

Write 32 bits to a small window of the MMIO address space, with the value coming from a Tensix GPR. The instruction completes execution as soon as the write-request has been sent towards the MMIO device, at which point the thread's next instruction can execute. Note that until the write-request subsequently reaches the MMIO device, clients other than the Scalar Unit will not observe the write. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction (in all three of its modes) is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`STOREIND` (MMIO register write from GPR))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it) when `(Addr < 0xFFB11000)`: Addr = 0xFFB00000 + (Addr & 0x000FFFFC); if (Addr < 0xFFB11000) { UndefinedBehavior(); (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/STOREIND_MMIO.md

### STOREIND_Src

Write four BF16 values to either SrcA or SrcB, with the values coming from a pair of Tensix GPRs. Unit: Scalar Unit (ThCon).

Reads configuration: `SRCA_SET_SetOvrdWithAddr` (thread word 5)

- UNSUPPORTED (do not rely on it): This instruction (in all three of its modes) is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`STOREIND` (SrcA/SrcB write 4xBF16 from 2xGPR))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it) when `(Addr & 0xf0000)`: } if (Addr & 0xf0000) { UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it) when `(StoreToSrcB) and (Row >= 16)`: unsigned Row = Addr >> 2; if (Row >= 16) { UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it) when `(not (StoreToSrcB)) and (Row >= 0) and (ThreadConfig[CurrentThread].SRCA_SET_SetOvrdWithAddr) and (Row >= 64)`: if (ThreadConfig[CurrentThread].SRCA_SET_SetOvrdWithAddr) { if (Row >= 64) { UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it) when `(not (StoreToSrcB)) and (Row >= 0) and (not (ThreadConfig[CurrentThread].SRCA_SET_SetOvrdWithAddr)) and (Row >= 16)`: } else { if (Row >= 16) { UndefinedBehavior(); (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/STOREIND_Src.md

### STOREREG

Write 32 bits to a small window of the MMIO address space, with the value coming from a Tensix GPR. The instruction completes execution as soon as the write-request has been sent towards the MMIO device, at which point the thread's next instruction can execute. Note that until the write-request subsequently reaches the MMIO device, clients other than the Scalar Unit will not observe the write. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): Writes to addresses outside the NoC overlay's stream registers (0xFFB40000 through 0xFFB7FFFF) are UnsupportedFunctionality, and their use is strongly discouraged: they have no known usage. (`STOREREG` (MMIO register write from GPR))
- UNDEFINED (never do it) when `(Addr < 0xFFB11000)`: uint32_t Addr = 0xFFB00000 + (AddrLo << 2); if (Addr < 0xFFB11000) { UndefinedBehavior(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(Addr < 0xFFB40000 || Addr >= 0xFFB80000)`: No known usage outside the NoC overlay (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/STOREREG.md

### STREAMWAIT

One NoC Overlay stream condition is selected, and then one or more blocked instructions are selected using a bitmask. The issuing thread can continue execution until one of the blocked instructions is reached, at which point execution of the thread is paused until the selected condition is met. Unit: Sync Unit.

Reads configuration: `STREAMWAIT_NUM_MSGS_HI_Val` (thread word 58), `STREAMWAIT_PHASE_HI_Val` (thread word 57)

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`STREAMWAIT` (Limit thread execution until NoC Overlay stream condition met))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)

ISA: TensixTile/TensixCoprocessor/STREAMWAIT.md

### STREAMWRCFG

Move 32 bits from NoC Overlay to thread-agnostic backend configuration. The current thread's CFG_STATE_ID_StateID determines which configuration bank is written to. This instruction cannot be used to write to ThreadConfig (see SETC16 for that). Unit: Configuration Unit.

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0), `STREAM_ID_SYNC_SEC`

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`STREAMWRCFG` (Move from NoC Overlay to thread-agnostic backend configuration))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNDEFINED (never do it): Cannot index out of bounds. (Functional model)

- Scheduling: STREAMWRCFG spends at least one cycle, and possibly more in the case of contention, preparing to issue a memory request. Due to a hardware bug, if a STREAMWRCFG is in one of these cycles, the thread which issued STREAMWRCFG can still issue additional Configuration Unit instructions, and those instructions (if not themselves STREAMWRCFG) will re-order and jump ahead of the pending STREAMWRCFG instruction. After this initial phase is complete, any subsequently issued Configuration Unit instructions will correctly wait for the completion of the STREAMWRCFG instruction.
- Scheduling: If the result of the STREAMWRCFG instruction is consumed by an instruction other than a Configuration Unit instruction, software must ensure that the STREAMWRCFG has completed before the consuming instruction starts.
- Scheduling: To deal with both of the above, software is encouraged to use STALLWAIT after STREAMWRCFG. Alternatively, LOADREG followed by WRCFG can be used instead of STREAMWRCFG.

ISA: TensixTile/TensixCoprocessor/STREAMWRCFG.md

### SUBDMAREG

Performs subtraction between two Tensix GPRs, or between a Tensix GPR and an unsigned 6-bit immediate. Unit: Scalar Unit (ThCon).

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`SUBDMAREG` (Perform subtraction on GPRs))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/SUBDMAREG.md

### ScalarUnit (concept)

The Scalar Unit can perform various operations on the Tensix GPRs of the issuing thread. The Configuration Unit accesses these same GPRs, and they are also mapped into the RISCV address space. They are not used by any other backend units.

- UNDEFINED (never do it): An access at REGFILE_BASE + 0x300 through REGFILE_BASE + 0x3FF (no thread) is UndefinedBehavior: it never completes, so the RISCV B core hangs. (RISCV access to GPRs)
- NON-CONTRACTUAL (silicon does it today; not guaranteed): Bits 11:8 of the offset are ignored, so REGFILE_BASE + 0x100 through REGFILE_BASE + 0xFFF access the same GPRs as the offset with those bits clear; this aliasing is NonContractualBehavior. (RISCV access to GPRs)

ISA: WormholeB0/TensixTile/TensixCoprocessor/ScalarUnit.md

### SrcASrcB (concept)

Each of SrcA and SrcB can be viewed as having 2 banks of 64 rows of 16 columns of 19-bit data. They are best considered as a temporary staging area for Matrix Unit (FPU) computation instruction operands: load up to 64 rows into each, execute some Matrix Unit (FPU) instructions to consume those rows, load up a completely new set of up to 64 rows into either (or both), execute some Matrix Unit (FPU) instructions to consume them, rinse and repeat. The two banks allow the Unpackers to be writing to one bank while the Matrix Unit (FPU) is using the other bank. Instruction descriptions assume the following definition of SrcA and SrcB:

- UNDEFINED (never do it): On both Wormhole and Blackhole, while Unpackers[0].WroteDst is true, giving a SrcA bank to the Matrix Unit (FPU) is UndefinedBehavior if it is done by any of: (Hardware bug: giving `SrcA` to the Matrix Unit after an `UNPACR` to `Dst`)
- UNSUPPORTED (do not rely on it): * By SETDVALID (UnsupportedFunctionality on Blackhole): an UnpredictableValue. (Implied data format (Blackhole only))

ISA: WormholeB0/TensixTile/TensixCoprocessor/SrcASrcB.md

### SyncUnit (concept)

The Sync Unit contains mutexes and semaphores to help coordinate the three Tensix threads. The instructions executed by the Sync Unit are:

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(new_val & 1) and (Semaphores[i].Value == 0)`: // This is like a SEMGET instruction. if (Semaphores[i].Value == 0) { NonContractualBehavior { (RISCV access to semaphores)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(not (new_val & 1)) and (Semaphores[i].Value >= Semaphores[i].Max)`: // This is like a SEMPOST instruction. if (Semaphores[i].Value >= Semaphores[i].Max) { NonContractualBehavior { (RISCV access to semaphores)

ISA: TensixTile/TensixCoprocessor/SyncUnit.md

### TRNSPSRCB

Transposes the 16x16 matrix present in SrcB rows 16 (inclusive) through 32 (exclusive). Unit: Matrix Unit (FPU).

Functional model (from the ISA):

```c
while (SrcB[MatrixUnit.SrcBBank].AllowedClient != MatrixUnit) {
  wait;
}
uint6_t RowBase = 16;
for (unsigned i = 0; i < 16; ++i) {
  for (unsigned j = 0; j < i; ++j) {
    uint19_t ij = SrcB[MatrixUnit.SrcBBank][RowBase + i][j];
    uint19_t ji = SrcB[MatrixUnit.SrcBBank][RowBase + j][i];
    SrcB[MatrixUnit.SrcBBank][RowBase + i][j] = ji;
    SrcB[MatrixUnit.SrcBBank][RowBase + j][i] = ij;
  }
}
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/TRNSPSRCB.md

### UNPACR

This instruction has three distinct modes:

ISA: WormholeB0/TensixTile/TensixCoprocessor/UNPACR.md

### UNPACR_FlushCache

Flush the cache which unpacker input address generators use for determining the byte-level start/end points within compressed data. Software might need to use this between UNPACR (Move datums from L1 to SrcA or SrcB or Dst) instructions if performing decompression as part of unpacking, and it is rapidly reusing the memory containing compressed data. Unit: Unpackers.

ISA: WormholeB0/TensixTile/TensixCoprocessor/UNPACR_FlushCache.md

### UNPACR_IncrementContextCounter

When in MultiContextMode, UNPACR (Move datums from L1 to SrcA or SrcB or Dst) can use a counter to quickly switch between multiple distinct sets of configuration. This instruction increments said counter. Unit: Unpackers.

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0), `Context_count`

Functional model (from the ISA):

```c
uint1_t StateID = ThreadConfig[CurrentThread].CFG_STATE_ID_StateID;
auto& ConfigState = Config[StateID];
auto& CurrentUnpacker = Unpackers[WhichUnpacker];
uint3_t WhichContext = CurrentUnpacker.ContextCounter[CurrentThread];
uint3_t IncrementedCounter = WhichContext + 1;
if (IncrementedCounter >= (1 << ConfigState.THCON_SEC[WhichUnpacker].Context_count)) {
  IncrementedCounter = 0;
}
CurrentUnpacker.ContextCounter[CurrentThread] = IncrementedCounter;
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/UNPACR_IncrementContextCounter.md

### UNPACR_NOP

Similar to a ZEROSRC instruction, but sequenced after previous instructions to the same unpacker, and optionally setting data valid afterwards. Blackhole's encoding of this instruction differs from Wormhole's throughout. Unit: Unpackers.

Reads configuration: `ALU_FORMAT_SPEC_REG0_SrcAUnsigned` (config word 1), `ALU_FORMAT_SPEC_REG0_SrcBUnsigned` (config word 1), `REG0_TileDescriptor`, `REG2_Out_data_format`, `SRCA_SET_Base` (thread word 5), `UNP0_NOP_REG_CLR_VAL`, `UNP1_NOP_REG_CLR_VAL`

- UNSUPPORTED (do not rely on it) when `(Mode != 1)`: 0 and 3 free buffer space in the NoC overlay, 2 is a delay between unpacks; no known usage (Functional model)
- UNSUPPORTED (do not rely on it) when `(StreamId != 0 || MsgClrCnt != 0)`: Only meaningful with other modes; no known usage (Functional model)
- UNSUPPORTED (do not rely on it) when `(ClearValue >= 2 || ClrTo1FmtCtrl != 0)`: 2 clears to one, 3 to a value held in a register; see below (Functional model)
- UNSUPPORTED (do not rely on it) when `(WhichUnpacker == 1 && ClearValue == 1)`: Clearing SrcB to negative infinity; no known usage (Functional model)
- UNSUPPORTED (do not rely on it) when `(BothBanks)`: Races against the other unpacker, and the wait below covers just one bank; see below (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(SetDvalid) and (Src[UnpackBank].AllowedClient != SrcClient::Unpackers)`: Only possible with WaitLikeUnpacr false, which waited for the Matrix Unit's bank instead (Functional model)
- UNSUPPORTED (do not rely on it) when `(SetDvalid) and (WhichUnpacker == 0 && ThreadConfig[CurrentThread].SRCA_SET_Base != 0)`: No known usage (Functional model)
- UNSUPPORTED (do not rely on it): ClearValue values of 2 and 3, and a nonzero ClrTo1FmtCtrl, are UnsupportedFunctionality, but the hardware's behavior is as follows. (Clearing to one or to a register value)
- UNSUPPORTED (do not rely on it): BothBanks is UnsupportedFunctionality, but the hardware's behavior is as follows. (Clearing both banks)

ISA: TensixTile/TensixCoprocessor/UNPACR_NOP.md

### UNPACR_NOP_Nop

Does nothing other than occupying an unpacker for one cycle. Unit: Unpackers.

Functional model (from the ISA):

```c
// Causes no effects
```

ISA: WormholeB0/TensixTile/TensixCoprocessor/UNPACR_NOP_Nop.md

### UNPACR_NOP_OverlayClear

Like UNPACR_NOP (MMIO register write sequenced with UNPACR), but for writing to very specific NoC Overlay registers. This mode is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage, and the write is ordered against nothing other than the unpacker's own L1 reads. Unit: Unpackers.

Reads configuration: `NOC_OVERLAY_MSG_CLEAR_StreamId`

- UNSUPPORTED (do not rely on it): This mode is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage, and the write is ordered against nothing other than the unpacker's own L1 reads. (`UNPACR_NOP` (MMIO register write to Overlay `STREAM_MSG_DATA_CLEAR_REG_INDEX`, sequenced with UNPACR))
- UNSUPPORTED (do not rely on it): No known usage, confidence in specification below is weak (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/UNPACR_NOP_OverlayClear.md

### UNPACR_NOP_SETDVALID

Similar to a SETDVALID instruction, but sequenced after previous instructions to the same unpacker. Unit: Unpackers.

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0), `REG2_Out_data_format`, `SRCA_SET_Base` (thread word 5), `SRCB_SET_Base` (thread word 6)

- UNDEFINED (never do it) when `(WhichUnpacker == 0) and (Unpackers[0].WroteDst)`: Hardware bug; see Unpackers[0].WroteDst in SrcASrcB.md (Functional model)

- Scheduling: This instruction does not automatically wait at the Wait Gate to ensure that AllowedClient == SrcClient::Unpackers, so unless sequenced after an UNPACR (Move datums from L1 to SrcA or SrcB or Dst) or UNPACR_NOP (Set SrcA or SrcB to zero, sequenced with UNPACR) instruction which performs the desired wait, software may wish to use STALLWAIT (with block bit B3 and condition code C10 or C11) prior to UNPACR_NOP.

ISA: WormholeB0/TensixTile/TensixCoprocessor/UNPACR_NOP_SETDVALID.md

### UNPACR_NOP_SETREG

Once previous UNPACR instructions have finished their L1 reads, perform a 32-bit memory write within a small window of the MMIO address space. This mode is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage, the address window is selected by state (SetRegBase) which is not part of the regular backend configuration, and the write is ordered against nothing other than the unpacker's own L1 reads. Unit: Unpackers.

- UNSUPPORTED (do not rely on it): This mode is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage, the address window is selected by state (SetRegBase) which is not part of the regular backend configuration, and the write is ordered against nothing other than the unpacker's own L1 reads. (`UNPACR_NOP` (MMIO register write sequenced with UNPACR))
- UNSUPPORTED (do not rely on it): No known usage, confidence in specification below is weak (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/UNPACR_NOP_SETREG.md

### UNPACR_NOP_ZEROSRC

Similar to a ZEROSRC instruction, but sequenced after previous instructions to the same unpacker. Unit: Unpackers.

- UNSUPPORTED (do not rely on it) when `(BothBanks)`: No known usage; the wait below covers just one bank, so clearing the other races against the Matrix Unit (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(BothBanks || Bank == UnpackBank) and (not (WhichUnpacker == 0)) and ((TTArchitecture == Wormhole) && NegativeInfSrcA)`: } else { if ((TTArchitecture == Wormhole) && NegativeInfSrcA) { NonContractualBehavior { (Functional model)

- Scheduling: If this instruction does its clearing in the same cycle as the Matrix Unit executes a ZEROSRC with SingleBankMatrixUnit or BothBanks set, it takes that ZEROSRC's choice of bank: it clears MatrixUnit.SrcABank / MatrixUnit.SrcBBank (or, for BothBanks, both banks) rather than UnpackBank, and UnpackBank is left as it was. This happens whichever of SrcA / SrcB the ZEROSRC itself clears.
- Scheduling: Whatever the ZEROSRC's choice of bank, the two instructions also share the SrcA clear value in that cycle: if the ZEROSRC has NegativeInfSrcA set (even if it only clears SrcB), or this instruction clears SrcA with NegativeInfSrcA set, every SrcA bank cleared in that cycle is set to negative infinity.
- Scheduling: With WaitLikeUnpacr false, this instruction waits until the Matrix Unit's current bank belongs to the Unpackers, so it does not overlap a ZEROSRC that the Matrix Unit issues while still using that bank. With WaitLikeUnpacr true it waits only for UnpackBank, so it can execute while the Matrix Unit is using the other bank; software must not let it race with any ZEROSRC that has SingleBankMatrixUnit or BothBanks set.

ISA: WormholeB0/TensixTile/TensixCoprocessor/UNPACR_NOP_ZEROSRC.md

### UNPACR_Regular

Issue work to one unpacker, moving some number of datums from L1 to SrcA or SrcB or Dst. Unit: Unpackers.

Reads configuration: `ADDR_BASE_REG_1_Base`, `ADDR_CTRL_XY_REG_1_Ystride`, `ADDR_CTRL_ZW_REG_1_Wstride`, `ADDR_CTRL_ZW_REG_1_Zstride`, `ADD_DEST_ADDR_CNTR_add_dest_addr_cntr`, `ALU_FORMAT_SPEC_REG0_SrcAUnsigned` (config word 1), `ALU_FORMAT_SPEC_REG0_SrcBUnsigned` (config word 1), `CFG_STATE_ID_StateID` (thread word 0), `Context_count`, `FORCED_SHARED_EXP_shared_exp`, `REG0_TileDescriptor`, `REG1_Unp_LF8_4b_exp`, `REG1_ovrd_default_throttle_mode`, `REG2_Disable_zero_compress_cntx`, `REG2_Force_shared_exp`, `REG2_Haloize_mode`, `REG2_Out_data_format`, `REG2_Ovrd_data_format`, `REG2_Shift_amount_cntx`, `REG2_Throttle_mode`, `REG2_Tileize_mode`, `REG2_Unpack_If_Sel`, `REG2_Unpack_if_sel_cntx`, `REG2_Upsample_and_interleave`, `REG2_Upsample_rate`, `REG3_Base_address`, `REG3_Base_cntx`, `REG5_Dest_cntx`, `REG5_Tile_x_dim_cntx`, `REG7_Offset_address`, `REG7_Offset_cntx`, `REG7_Unpack_data_format_cntx`, `REG7_Unpack_out_data_format_cntx`, `SRCA_SET_Base` (thread word 5), `SRCA_SET_SetOvrdWithAddr` (thread word 5), `SRCB_SET_Base` (thread word 6), `UNP0_BLOBS_Y_START_CNTX`, `UNPACK_MISC_CFG_CfgContextOffset`, `Unpack_Src_Reg_Set_Upd`, `Unpack_fifo_size`, `Unpack_limit_address`

- UNSUPPORTED (do not rely on it) when `(RowSearch || UseContextCounter || !MultiContextMode)`: No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it) when `(ContextADC || ContextNumber)`: Blackhole hardware behaves as below; on Wormhole, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it) when `(MultiContextMode)`: WhichContext += ThreadConfig[CurrentThread].UNPACK_MISC_CFG_CfgContextOffset[WhichUnpacker]; WhichADC = ContextADC; if (WhichUnpacker == 1 && WhichContext >= 2) UnsupportedFunctionality(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(MultiContextMode)`: No known usage of contexts past 1 (Functional model)
- UNDEFINED (never do it) when `(MultiContextMode)`: There is no ADC 3: X, X end and Y come from counters that don't exist (Functional model)
- UNSUPPORTED (do not rely on it) when `(!IsUncompressed)`: No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it) when `(MultiContextMode && ConfigState.THCON_SEC[WhichUnpacker].REG2_Ovrd_data_format)`: No known usage (Functional model)
- UNSUPPORTED (do not rely on it) when `(ConfigState.THCON_SEC[WhichUnpacker].REG2_Force_shared_exp)`: No known usage (Functional model)
- UNSUPPORTED (do not rely on it) when `(not (IsUncompressed)) and ((XPos >= XLimit) || (XEnd > XLimit))`: Hardware wraps around within the 14-bit field (Functional model)
- UNDEFINED (never do it) when `(not (IsUncompressed)) and (XEnd < XPos)`: Hardware searches for an end address that it has already passed (Functional model)
- UNSUPPORTED (do not rely on it) when `(DiscontiguousInputRows) and (DatumSizeBytes < 1)`: BFP2(a) has no valid Throttle_mode with tileize; BFP4(a) addressing is incorrect (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(not (WhichUnpacker == 0)) and (Transpose)`: UnpackToDst = false; if (Transpose) { NonContractualBehavior { (Functional model)
- UNDEFINED (never do it) when `((TTArchitecture == Blackhole) && !UnpackToDst)`: Some pairs that FormatConversion calls UndefinedBehavior run on Blackhole as if they were legal: (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `((TTArchitecture == Blackhole) && !UnpackToDst) and (InDataFormat == TF32 && OutDataFormat in {TF32, BF16, FP16})`: // Some pairs that FormatConversion calls UndefinedBehavior run on Blackhole as if they were legal: if (InDataFormat == TF32 && OutDataFormat in {TF32, BF16, FP16}) { NonContractualBehavior { (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `((TTArchitecture == Blackhole) && !UnpackToDst)`: || (WhichUnpacker == 1 && OutDataFormat == BF16 && InDataFormat in {BFP4, BFP2}) || (WhichUnpacker == 1 && OutDataFormat == FP16 && InDataFormat in {BFP4a, BFP2a})) { NonContractualBehavior { (Functional model)
- UNSUPPORTED (do not rely on it) when `(OutDataFormat in {FP32, TF32, INT32})`: + ADC_Out.W * ConfigState.UNP[WhichUnpacker].ADDR_CTRL_ZW_REG_1_Wstride; if (OutDataFormat in {FP32, TF32, INT32}) { if (OutAddr & 3) UnsupportedFunctionality(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(OutDataFormat in {FP16, BF16, INT16})`: OutAddr >>= 2; } else if (OutDataFormat in {FP16, BF16, INT16}) { if (OutAddr & 1) UnsupportedFunctionality(); (Functional model)
- UNSUPPORTED (do not rely on it) when `((OutAddr & 15) || ((WhichUnpacker == 0) && (OutAddr < 64)))`: No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it) when `(ConfigState.THCON_SEC[WhichUnpacker].Unpack_Src_Reg_Set_Upd)`: No known usage (Functional model)
- UNSUPPORTED (do not rely on it) when `((TTArchitecture == Blackhole) && (WhichUnpacker == 1) && ConfigState.THCON_SEC[1].Unpack_Src_Reg_Set_Upd && OutAddr != 0)`: Hardware drops some of the writes to SrcB (Functional model)
- UNSUPPORTED (do not rely on it) when `(UpsampleZeroes || UpsampleInterleave || ColShift)`: No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it) when `(Transpose || DiscontiguousInputRows) and (InAddr_Datums != floor(InAddr_Datums / 16.) * 16.)`: // These modes require that InAddr_Datums start at an aligned 16 byte boundary. if (InAddr_Datums != floor(InAddr_Datums / 16.) * 16.) { UnsupportedFunctionality(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(BfpExpStream) and (Misalignment != 0 && ((FirstDatum % 16) != 0 || Misalignment + InputNumDatums * DatumSizeBytes > 16))`: double Misalignment = InAddr_Datums - floor(InAddr_Datums / 16.) * 16.; if (Misalignment != 0 && ((FirstDatum % 16) != 0 || Misalignment + InputNumDatums * DatumSizeBytes > 16)) { UnsupportedFunctionality(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(Misalignment != 0 && Misalignment + InputNumDatums * DatumSizeBytes > 16)`: double Misalignment = InAddr_Datums - floor(InAddr_Datums / 16.) * 16.; if (Misalignment != 0 && Misalignment + InputNumDatums * DatumSizeBytes > 16) { UnsupportedFunctionality(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(IsUncompressed && DatumSizeBytes == 0.25 && (InputNumDatums & 1))`: if (IsUncompressed && DatumSizeBytes == 0.25 && (InputNumDatums & 1)) { // BFP2a/BFP2 datums are unpacked in pairs, so an odd count also writes the position after the last datum. UnsupportedFunctionality(); (Functional model)
- UNDEFINED (never do it) when `(DiscontiguousInputRows && (UpsampleZeroes > 0 || !IsUncompressed))`: } if (DiscontiguousInputRows && (UpsampleZeroes > 0 || !IsUncompressed)) { UndefinedBehavior(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(UnpackToDst && (ColShift || Transpose))`: } if (UnpackToDst && (ColShift || Transpose)) { UnsupportedFunctionality(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(UnpackToDst) and (ThreadConfig[CurrentThread].SRCA_SET_SetOvrdWithAddr)`: Silicon behavior is "Row &= 0x3CF", which is not useful; do not use this mode (Functional model)
- UNSUPPORTED (do not rely on it) when `(not (UnpackToDst)) and (!ThreadConfig[CurrentThread].SRCA_SET_SetOvrdWithAddr)`: No known usage, confidence in specification below is weak (Functional model)
- UNSUPPORTED (do not rely on it) when `((TTArchitecture == Wormhole) && (ThrottleMode > 2))`: x8 ThrottleMode is illegal on Wormhole (Functional model)
- UNDEFINED (never do it) when `((TTArchitecture == Blackhole) && ConfigState.THCON_SEC[0].REG1_ovrd_default_throttle_mode && (ThrottleMode == 3) && (DatumSizeBytes == 0.5 || DatumSizeBytes >= 2))`: // BFP4a/BFP4 can hang the unpacker, FP32 converted to FP16 or BF16 hangs it, and other 16-bit // and 32-bit input writes only half of its rows. UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it) when `(BfpExpStream && (DatumSizeBytes == 0.5) && (TTArchitecture == Wormhole ? ThrottleMode == 2 : (ThrottleMode >= 2 || !ConfigState.THCON_SEC[0].REG1_ovrd_default_throttle_mode))) and ((FirstDatum % 256) != 0 && FirstDatum + InputNumDatums > (FirstDatum / 256 + 1) * 256)`: // some such runs hang the unpacker or leave it in a state where later unpacks go wrong. if ((FirstDatum % 256) != 0 && FirstDatum + InputNumDatums > (FirstDatum / 256 + 1) * 256) { UndefinedBehavior(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(StartRow & (BurstRows - 1))`: Src bursts may span 16-row set boundaries and drop writes (Functional model)
- UNDEFINED (never do it) when `(InAddr_Datums != floor(InAddr_Datums / 16.) * 16. && (StartRow / 16) != (EndRow / 16))`: uint32_t EndRow = (OutAddr + InputNumDatums - 1) / 16 - RowOffset; if (InAddr_Datums != floor(InAddr_Datums / 16.) * 16. && (StartRow / 16) != (EndRow / 16)) { UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it) when `(FlipSrc && !UnpackToDst && DatumSizeBytes >= 1 && InAddr_Datums != floor(InAddr_Datums / 16.) * 16.) and (GroupBytes && EndByte > GroupBytes) and (Shift + LastGroupBytes * OutPerInBytes > GroupBytes)`: On Blackhole this is conservative for 8-bit input into SrcB (Functional model)
- UNSUPPORTED (do not rely on it) when `(IsBFPFormat(InDataFormat)) and (not (ConfigState.THCON_SEC[WhichUnpacker].REG2_Force_shared_exp)) and (FirstDatum + i > 65536)`: The datum index addressing the exponents is only 16 bits wide (Functional model)
- UNSUPPORTED (do not rely on it) when `(WhichUnpacker == 1)`: } Row += CurrentUnpacker.SrcRow[CurrentThread]; if (Row >= 64) UnsupportedFunctionality(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(not (WhichUnpacker == 1)) and (!UnpackToDst) and (ThreadConfig[CurrentThread].SRCA_SET_SetOvrdWithAddr) and (not (TTArchitecture == Blackhole))`: Row &= 63; } else { if (Row >= 64) UnsupportedFunctionality(); (Functional model)
- UNSUPPORTED (do not rely on it) when `(not (WhichUnpacker == 1)) and (!UnpackToDst) and (not (ThreadConfig[CurrentThread].SRCA_SET_SetOvrdWithAddr))`: } } else { if (Row >= 16) UnsupportedFunctionality(); (Functional model)
- UNDEFINED (never do it) when `(FlipSrc) and (WhichUnpacker == 0 && Unpackers[0].WroteDst)`: Hardware bug; see Unpackers[0].WroteDst in SrcASrcB.md (Functional model)
- UNDEFINED (never do it): Address must be in L1 (Functional model)
- UNDEFINED (never do it) when `(InDataFormat == FP32)`: break; default: UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it) when `(not (InDataFormat == FP32))`: // Exactly one conversion is permitted for all other input types. In these // cases, OutDataFormat has no meaning, but must be equal to InDataFormat. if (InDataFormat != OutDataFormat) UndefinedBehavior(); (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `((TTArchitecture == Wormhole) && !UnpackToDst && BFP8aExpOutOfRange(Bits, ExpBits))`: DatumBits = ((Bits & 0x80) << 8) | (InDataFormat == BFP4a && BFP4AtX4 ? 0x7f80 : 0x7fff); } else if ((TTArchitecture == Wormhole) && !UnpackToDst && BFP8aExpOutOfRange(Bits, ExpBits)) { NonContractualBehavior { (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `((TTArchitecture == Blackhole) && BFP8aExpOutOfRange(Bits, ExpBits))`: } } else if ((TTArchitecture == Blackhole) && BFP8aExpOutOfRange(Bits, ExpBits)) { NonContractualBehavior { (Functional model)
- UNDEFINED (never do it) when `(not (UnpackToDst))`: // specify InDataFormat == FP32 and OutDataFormat == TF32). Blackhole treats // it as FP32 before getting here; see above. UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it): FP32/INT32 with !UnpackToDst is intentionally UndefinedBehavior. SrcA/SrcB datum slots are 19 bits; (Functional model)
- UNDEFINED (never do it): // behavior in this case is not merely an UnpredictableValue(); the exact behavior has not been // validated and must not be relied upon by software. case INT32: return UnpackToDst ? DstEncodeFP32(DatumBits) : UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it): // validated and must not be relied upon by software. case INT32: return UnpackToDst ? DstEncodeFP32(DatumBits) : UndefinedBehavior(); case FP32:  return UnpackToDst ? DstEncodeFP32(DatumBits) : UndefinedBehavior(); (Functional model)
- UNDEFINED (never do it) when `(not (Mag == 0))`: Mag <<= LZ; ExpBits -= LZ; if (ExpBits & 0xe0) UndefinedBehavior(); (Functional model)
- UNSUPPORTED (do not rely on it): If a SETC16 sets SetOvrdWithAddr back to true while the UNPACR is still writing, its remaining writes go to Row & 0x3CF (as in the UnsupportedFunctionality case above): datums meant for rows 16 to 63 of each group of 64 overwrite rows 0 to 15 of that group. (Instruction scheduling)
- UNDEFINED (never do it): Doing so is UndefinedBehavior: if the earlier one's is BFP2, the last 32 datums it should write are never written (those positions keep their old contents); otherwise it also writes to positions past its last datum, or the unpacker hangs. (Instruction scheduling)

- Scheduling: An UNPACR with UnpackToDst uses ThreadConfig[CurrentThread].SRCA_SET_SetOvrdWithAddr at each of its writes to Dst, not only when it starts. If a SETC16 sets SetOvrdWithAddr back to true while the UNPACR is still writing, its remaining writes go to Row & 0x3CF (as in the UnsupportedFunctionality case above): datums meant for rows 16 to 63 of each group of 64 overwrite rows 0 to 15 of that group. E.g. an unpack of 1024 FP32 datums followed directly by that SETC16 leaves the last 256 datums in rows 0 to 15 and nothing in rows 16 to 63. Software must not issue that SETC16 until the UNPACR has finished: a STALLWAIT with block mask B7 and condition C1 before it orders them, as does any earlier instruction in the thread that waits for C1 (e.g. a SEMPOST behind STALLWAIT B1 with C1).
- Scheduling: On Wormhole, while clock gating of the ThCon unit is enabled (CG_CTRL_EN bit 12, in any thread's ThreadConfig) with a short hysteresis (2 cycles shows this; the reset value, 16, does not), the size of the BFP exponent section that an UNPACR skips follows a change to the tile descriptor's YDim, ZDim or WDim only once a Scalar Unit instruction (e.g. DMANOP, SETDMAREG, REG2FLOP) has executed since the change. Until then every UNPACR of a BFP tile with an exponent section uses the size from the old dimensions, so it reads its datums from the wrong address, however many other instructions come between (NOP, ADC instructions, STALLWAIT, other UNPACRs). After changing those fields with WRCFG or RMWCIB, issue a DMANOP before the next such UNPACR. With clock gating off, or at the reset hysteresis, the WRCFG rule (two instructions between) suffices.
- Scheduling: On Blackhole, an UNPACR on Unpacker 0 that writes to SrcA must not start while an earlier UNPACR on the same unpacker with UnpackToDst is still writing to Dst. Otherwise one or two of the earlier instruction's last 16-datum writes to Dst are also written to SrcA (at the row number their Dst address would give, modulo 64), overwriting whatever the second UNPACR or earlier ones left in those rows. The unpacker does not wait for this by itself, and neither does a configuration write in between (e.g. the WRCFG or RMWCIB that clears Unpack_if_sel), even with a STALLWAIT that blocks only the Configuration Unit. A STALLWAIT with block mask B3 (or B0) and condition C1 before the second UNPACR orders them, as does any earlier instruction in the thread that waits for C1 (e.g. a SEMPOST behind STALLWAIT B1 with C1). Wormhole doesn't need this.
- Scheduling: On Blackhole, due to a hardware bug, an UNPACR must not reach an unpacker before an earlier UNPACR on the same unpacker has finished if the earlier one's OutDataFormat is BFP2 and the later one's is anything else, or if the earlier one's is BFP8, BFP4, FP8 or INT8 and the later one's is BFP2. Doing so is UndefinedBehavior: if the earlier one's is BFP2, the last 32 datums it should write are never written (those positions keep their old contents); otherwise it also writes to positions past its last datum, or the unpacker hangs. A STALLWAIT with block mask B3 (or B0) and condition C1 (C2 for Unpacker 1) before the later UNPACR orders them, as does any earlier instruction in the thread that waits for that condition (e.g. a STALLWAIT with block mask B7 and condition C1 before the WRCFG that changes OutDataFormat).

ISA: WormholeB0/TensixTile/TensixCoprocessor/UNPACR_Regular.md

### VectorUnit (concept)

The Vector Unit (SFPU) performs arithmetic and manipulation on 32-bit floating-point values or 32-bit integers in LReg. It can be considered as a general-purpose SIMD engine, consisting of 32 lanes of 32 bits.

- NON-CONTRACTUAL (silicon does it today; not guaranteed): Software must not push onto a full stack, pop from an empty one, or replace the top of an empty one; the instruction descriptions mark each of these as NonContractualBehavior, and current hardware does what the definitions above say: a push onto a full stack overwrites Entries[Ptr % 8] and leaves Ptr above 8, a pop from an empty stack leaves Ptr at 15, and replacing the top of an empty stack writes Entries[7]. (Lane Predication Masks)

ISA: TensixTile/TensixCoprocessor/VectorUnit.md

### WRCFG

Move either 32 or 128 bits from Tensix GPRs to thread-agnostic backend configuration. The current thread's CFG_STATE_ID_StateID determines which configuration bank is written to. This instruction cannot be used to write to ThreadConfig (see SETC16 for that). Unit: Configuration Unit.

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0)

- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(CfgIndex >= (CFG_STATE_SIZE*4))`: ```c if (CfgIndex >= (CFG_STATE_SIZE*4)) { NonContractualBehavior { (Functional model)

- Scheduling: Software must ensure that the instruction immediately after WRCFG is not trying to consume the configuration written by the WRCFG instruction. A NOP instruction can be inserted to ensure this (any kind of Tensix NOP suffices, though plain NOP is conventional).
- Scheduling: On Wormhole, if the consuming instruction is an unpacker instruction (e.g. UNPACR) and the configuration is one of the THCON_ fields, then there need to be at least _two_ instructions between WRCFG and the consuming instruction.

ISA: WormholeB0/TensixTile/TensixCoprocessor/WRCFG.md

### WaitGate (concept)

The Tensix frontend contains one so-called Wait Gate per Tensix thread. It is the final stage of the frontend; once an instruction has passed through the Wait Gate, it is considered to be in the backend rather than the frontend. The entire frontend, up to and including the Wait Gate, is strictly in order: instructions leave the Wait Gate in the exact same order as baby RISCV cores push them. The sole purpose of the Wait Gate is to control the flow of instructions into the backend, meaning that an instruction will wait at the Wait Gate until the backend is ready to accept it. Reasons that an instruction might be held at its thread's Wait Gate include:

ISA: WormholeB0/TensixTile/TensixCoprocessor/WaitGate.md

### XMOV

Asynchronous bulk copy of data from L1 or from /dev/null, to L1 or to Tensix Backend Configuration or RISCV NC Instruction RAM, in aligned 16 byte units. Unit: Mover.

Reads configuration: `CFG_STATE_ID_StateID` (thread word 0), `THCON_SEC0_REG6_Buffer_size` (config word 90), `THCON_SEC0_REG6_Destination_address` (config word 89), `THCON_SEC0_REG6_Source_address` (config word 88), `THCON_SEC0_REG6_Transfer_direction` (config word 90)

- UNSUPPORTED (do not rely on it): This instruction is UnsupportedFunctionality and its use is strongly discouraged: it has no known usage. (`XMOV` (Instruct the mover))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)

- Scheduling: The thread issuing an XMOV instruction will be automatically stalled until the mover is able to _start_ work, at which point XMOV will execute in a single cycle - the mover proceeds with the task in the background. STALLWAIT can be used with condition C12 to ensure that subsequent instructions do not start until the mover has finished the task.

ISA: WormholeB0/TensixTile/TensixCoprocessor/XMOV.md

### ZEROACC

Mark either 1, 16, 256, 512, or 1024 rows of Dst as undefined. Subsequent operations which read from Dst then interpret undefined: Unit: Matrix Unit (FPU).

Reads configuration: `ALU_ACC_CTRL_Fp32_enabled` (config word 1), `ALU_ACC_CTRL_INT8_math_enabled` (config word 1), `CFG_STATE_ID_StateID` (thread word 0), `DEST_ACCESS_CFG_zeroacc_absolute_tile_mode` (config word 220), `DEST_REGW_BASE_Base` (config word 6), `DEST_TARGET_REG_CFG_MATH_Offset` (thread word 1)

- UNSUPPORTED (do not rely on it): Setting ALU_ACC_CTRL_Zero_Flag_disabled_dst is UnsupportedFunctionality. (`ZEROACC` (Mark some rows of `Dst` as undefined))
- UNDEFINED (never do it): * The Vector Unit (SFPU) exhibits UndefinedBehavior when reading (i.e. (`ZEROACC` (Mark some rows of `Dst` as undefined))
- UNDEFINED (never do it): * Unpackers exhibit UndefinedBehavior if an unpack to Dst writes to _some_ columns of an undefined row but leaves other columns unwritten. (`ZEROACC` (Mark some rows of `Dst` as undefined))
- NON-CONTRACTUAL (silicon does it today; not guaranteed): Every other use of Revert on Blackhole is NonContractualBehavior. (Functional model)
- UNDEFINED (never do it) when `(TTArchitecture == Blackhole && Mode >= 4)`: ```c if (TTArchitecture == Blackhole && Mode >= 4) { UndefinedBehavior(); (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(Revert) and (TTArchitecture == Blackhole)`: // other effect. } else if (TTArchitecture == Blackhole) { NonContractualBehavior { (Functional model)
- UNDEFINED (never do it) when `(not (Revert))`: } } else { UndefinedBehavior(); (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(not (Mode == ZEROACC_MODE_ONE_ROW)) and (Mode == ZEROACC_MODE_16_ROWS && TTArchitecture == Blackhole) and (Face >= NumFaces)`: } if (Face >= NumFaces) { NonContractualBehavior { (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(not (Mode == ZEROACC_MODE_ONE_ROW)) and (Mode == ZEROACC_MODE_16_ROWS) and (Imm10 > 0xFF)`: } else if (Mode == ZEROACC_MODE_16_ROWS) { if (Imm10 > 0xFF) { NonContractualBehavior { (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(not (Mode == ZEROACC_MODE_ONE_ROW)) and (UseDst32b) and (not (Imm10 < 32))`: for (unsigned i = 0; i < 16; i++) DstRowValid[Imm10*32 + (i & 8)*2 + (i & 7)] = false; } else { NonContractualBehavior { (Functional model)
- NON-CONTRACTUAL (silicon does it today; not guaranteed) when `(not (Mode == ZEROACC_MODE_ONE_ROW)) and (not (UseDst32b)) and (not (Imm10 < 64))`: for (unsigned i = 0; i < 16; i++) DstRowValid[Imm10*16 + i] = false; } else { NonContractualBehavior { (Functional model)

ISA: WormholeB0/TensixTile/TensixCoprocessor/ZEROACC.md

### ZEROSRC

Set either all or half of SrcA or SrcB (or both) to 0 or floating-point negative infinity (SrcA only, and Wormhole only). Unit: Matrix Unit (FPU).

- UNSUPPORTED (do not rely on it): Every other form, including NegativeInfSrcA, is UnsupportedFunctionality. (`ZEROSRC` (Set `SrcA` and/or `SrcB` to zero))
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNSUPPORTED (do not rely on it): Clears nothing: most likely a software bug (Functional model)
- UNSUPPORTED (do not rely on it): No known usage (Functional model)
- UNSUPPORTED (do not rely on it): No known usage (Functional model)

- Scheduling: If clearing just a single bank, software may wish to use STALLWAIT (with block bit B6 and some of condition codes C8 through C11) prior to using ZEROSRC.
- Scheduling: ZEROSRC does not wait for unpack instructions that are still writing to SrcA or SrcB. If an UNPACR that writes a bank this ZEROSRC clears may still be in progress, some of its datums can land after the clear, leaving that data in the bank instead of zeros; on Wormhole this happens whether ZEROSRC clears one bank or both. Use STALLWAIT with block bit B6 and condition codes C1 and/or C2 (the Unpackers that may still be writing) before such a ZEROSRC.
- Scheduling: If an Unpacker's UNPACR_NOP clears a bank in the same cycle as a ZEROSRC with SingleBankMatrixUnit or BothBanks set, the UNPACR_NOP clears the Matrix Unit's current bank of its register (or both banks, for BothBanks) rather than the Unpacker's own bank, even if this ZEROSRC does not clear that register. The two also share the SrcA clear value whenever they coincide; see UNPACR_NOP's instruction scheduling.

ISA: WormholeB0/TensixTile/TensixCoprocessor/ZEROSRC.md

## State

| Field | Registers | Read by | Meaning |
| --- | --- | --- | --- |
| `unpack.Input_format` | srcA: THCON_SEC0_REG0_TileDescriptor; srcB: THCON_SEC1_REG0_TileDescriptor | UNPACR | format of the data in L1 (tile descriptor InDataFormat) |
| `unpack.Face_x_dim` | srcA: THCON_SEC0_REG0_TileDescriptor; srcB: THCON_SEC1_REG0_TileDescriptor | UNPACR | tile descriptor XDim: datums per row of the described block; unpacker 0 reads Tile_x_dim instead |
| `unpack.Num_faces` | srcA: THCON_SEC0_REG0_TileDescriptor; srcB: THCON_SEC1_REG0_TileDescriptor | UNPACR | tile descriptor ZDim (0 reads as 1); with XDim and YDim it sizes the BFP exponent section |
| `unpack.Tile_x_dim` | srcA: THCON_SEC0_REG5_Tile_x_dim_cntx0 | UNPACR | XDim of unpacker 0 in multi-context mode |
| `unpack.Uncompressed` | srcA: THCON_SEC0_REG2_Disable_zero_compress_cntx0; srcB: THCON_SEC1_REG2_Disable_zero_compress_cntx0 | UNPACR | the input is not zero-compressed; compressed input is unsupported |
| `unpack.Out_data_format` | srcA: THCON_SEC0_REG2_Out_data_format; srcB: THCON_SEC1_REG2_Out_data_format | UNPACR | format written to the source register; also the unit of the output address and, on Blackhole, the bank's implied format |
| `unpack.Fp8_exponent` | srcA: THCON_SEC0_REG1_Unp_LF8_4b_exp; srcB: THCON_SEC1_REG1_Unp_LF8_4b_exp | UNPACR | FP8 input is e4m3 rather than e5m2 |
| `unpack.Zstride` | srcA: UNP0_ADDR_CTRL_ZW_REG_1_Zstride; srcB: UNP1_ADDR_CTRL_ZW_REG_1_Zstride | UNPACR | output address step per Z (channel 1), in bytes of the output format |
| `unpack.Ystride` | srcA: UNP0_ADDR_CTRL_XY_REG_1_Ystride | UNPACR | output address step per Y (channel 1), in bytes of the output format |
| `unpack.Dest_counter` | UNP0_ADD_DEST_ADDR_CNTR_add_dest_addr_cntr | UNPACR | unpacker 0 adds its channel 1 address to Dest_address instead of using Dest_address alone |
| `unpack.Dest_address` | THCON_SEC0_REG5_Dest_cntx0_address, THCON_SEC0_REG5_Dest_cntx1_address | UNPACR | unpacker 0 output base per context, in datums; row = address / 16 - 4 |
| `unpack.Tileize_mode` | THCON_SEC0_REG2_Tileize_mode | UNPACR | input rows are discontiguous: every 16 or 32 datums the input address steps by Row_stride |
| `unpack.Row_stride` | THCON_SEC0_REG2_Shift_amount_cntx0, THCON_SEC0_REG2_Shift_amount_cntx1, THCON_SEC0_REG2_Shift_amount_cntx2 | UNPACR | in tileize mode, the L1 row pitch in 16-byte units, one 12-bit value split over the three 4-bit fields (RowStride = cntx0 << 4 \| cntx1 << 8 \| cntx2 << 12, so a pitch of 4 reads cntx0 = 4, cntx1 = cntx2 = 0); otherwise the column shift of unpacker 0, which must be 0 |
| `unpack.Haloize_mode` | THCON_SEC0_REG2_Haloize_mode | UNPACR | unpacker 0 transposes each 16x16 face into SrcA (ignored on unpacker 1) |
| `unpack.SrcA_addr_override` | SRCA_SET_SetOvrdWithAddr, SRCA_SET_Base | UNPACR | SrcA row comes from the output address (SetOvrdWithAddr=1, Base=0); must be 1 when unpacking to a source register and 0 when unpacking to Dst |
| `unpack.Unpack_to_dest` | THCON_SEC0_REG2_Unpack_if_sel_cntx0, THCON_SEC0_REG2_Unpack_if_sel_cntx1 | UNPACR | unpacker 0 writes Dst instead of SrcA, per context |
| `unpack.Base_address` | srcA: THCON_SEC0_REG3_Base_address, THCON_SEC0_REG3_Base_cntx1_address; srcB: THCON_SEC1_REG3_Base_address, THCON_SEC1_REG3_Base_cntx1_address | UNPACR | L1 address of the input, (bytes / 16) - 1 |
| `unpack.Config_context` | UNPACK_MISC_CFG_CfgContextOffset_0 | UNPACR | added to the instruction's context number; contexts past 1 are unsupported |
| `unpack.MOP` | (program: unpack thread macro-op program) | MOP expander | unpack thread macro-op program |
| `unpack.Replay` | (program: unpack thread replay buffer) | REPLAY | unpack thread replay buffer |
| `unpack.X_end` | (program: channel 1 X of the unpacker ADCs: the last datum of a run) | UNPACR | channel 1 X of the unpacker ADCs: the last datum of a run |
| `math.Fp32_dest` | ALU_ACC_CTRL_Fp32_enabled | Matrix Unit | Dst holds 32-bit datums; on Blackhole moves then write 32-bit too |
| `math.SFPU_Fp32` | ALU_ACC_CTRL_SFPU_Fp32_enabled | Vector Unit | the SFPU reads and writes Dst as 32-bit in the default format mode of SFPLOAD and SFPSTORE |
| `math.Int8_math` | ALU_ACC_CTRL_INT8_math_enabled | Matrix Unit | integer math; MVMUL then writes 32-bit Dst datums, moves do not |
| `math.Src_unsigned` | srcA: ALU_FORMAT_SPEC_REG0_SrcAUnsigned; srcB: ALU_FORMAT_SPEC_REG0_SrcBUnsigned | UNPACR | INT8 input is unsigned; must not change during an unpack |
| `math.Stochastic_rounding` | ALU_ROUNDING_MODE_Fpu_srnd_en, ALU_ROUNDING_MODE_Gasket_srnd_en, ALU_ROUNDING_MODE_Packer_srnd_en | Matrix Unit and packer | stochastic rounding in the FPU, gasket and packer; setting any of them is unsupported |
| `math.Zero_flag` | ALU_ACC_CTRL_Zero_Flag_disabled_src | Matrix Unit | 1 keeps source datums whose exponent bits are 0; 0 flushes them to +0 (MOVA2D, ELWADD) and is required by MVMUL |
| `math.Src_format_override` | ALU_FORMAT_SPEC_REG_SrcA_val, ALU_FORMAT_SPEC_REG_SrcA_override, ALU_FORMAT_SPEC_REG_SrcB_val, ALU_FORMAT_SPEC_REG_SrcB_override | Matrix Unit | explicit source formats; off, the formats are the ones the unpacker attached to the bank |
| `math.SrcA_format` | ALU_FORMAT_SPEC_REG0_SrcA | Matrix Unit | explicit SrcA format, used only when implied formats are disabled |
| `math.SrcA_keep_valid` | CLR_DVALID_SrcA_Disable | Matrix Unit | the FPU does not release SrcA after use; one word with CLR_DVALID_SrcB_Disable |
| `math.Zeroacc_mode` | DEST_ACCESS_CFG_zeroacc_absolute_tile_mode | ZEROACC | ZEROACC addresses tiles absolutely |
| `math.Dest_remap` | DEST_ACCESS_CFG_remap_addrs, DEST_ACCESS_CFG_swizzle_32b | every Dst client | Dst address remapping; every client of the same data must agree |
| `math.Dest_offset` | DEST_TARGET_REG_CFG_MATH_Offset | Matrix Unit | added to the Dst row of every FPU instruction |
| `math.SrcA_format_explicit` | DISABLE_IMPLIED_SRCA_FMT_Base | Matrix Unit | 1: the Matrix Unit takes SrcA's format from SrcA_format instead of the format the unpacker attached to the bank |
| `math.Fp16a_force` | FP16A_FORCE_Enable | MOVD2B and GMPOOL | Dst datums moved to SrcB are taken as FP16A |
| `math.SFPU_lane_config` | (program: the Vector Unit's LaneConfig, set by SFPCONFIG) | Vector Unit | the Vector Unit's LaneConfig, set by SFPCONFIG |
| `math.SrcB_format_explicit` | DISABLE_IMPLIED_SRCB_FMT_Base | Matrix Unit | 1: the Matrix Unit takes SrcB's format from the configured format instead of the format the unpacker attached to the bank |
| `math.SrcB_keep_valid` | CLR_DVALID_SrcB_Disable | Matrix Unit | the FPU does not release SrcB after use; one word with CLR_DVALID_SrcA_Disable |
| `math.Fidelity_base` | FIDELITY_BASE_Phase | Matrix Unit | added to the fidelity-phase counter of every FPU instruction; ELWADD and ELWSUB need the sum to be 0 |
| `math.Dest_base` | DEST_REGW_BASE_Base | Matrix Unit and Vector Unit | added to the Dst row of every FPU instruction, SFPLOAD and SFPSTORE, after Dest_offset |
| `math.Zero_flag_dst` | ALU_ACC_CTRL_Zero_Flag_disabled_dst | Matrix Unit | 1: FPU instructions read rows ZEROACC marked undefined as whatever they hold, instead of as zero (or minus infinity for max pooling); setting it is unsupported |
| `math.SFPU_dest_format` | SFPU_DEST_FMT_Enable, SFPU_DEST_FMT_Base | Vector Unit | Blackhole: when enabled, SFPLOAD and SFPSTORE in the default format mode take the Dst format from Base instead of from SrcB's configured format |
| `math.Config_state_id` | CFG_STATE_ID_StateID | every Tensix instruction of the thread | which of the two configuration banks the thread's instructions read; must be set once after reset |
| `math.MOP` | (program: math thread macro-op program) | MOP expander | math thread macro-op program |
| `math.Replay` | (program: math thread replay buffer) | REPLAY | math thread replay buffer |
| `math.Addr_mod` | (program: address modifier slot: how an instruction advances the RWCs) | Matrix Unit and Vector Unit | address modifier slot: how an instruction advances the RWCs |
| `pack.In_data_format` | THCON_SEC0_REG1_In_data_format | PACR | format of the datums read from Dst; its low two bits give the bytes per datum of the Dst address |
| `pack.Out_data_format` | THCON_SEC0_REG1_Out_data_format | PACR | format written to L1 |
| `pack.Exp_section_size` | THCON_SEC0_REG1_Exp_section_size | PACR | size of the BFP exponent section |
| `pack.Fp8_exponent` | THCON_SEC0_REG1_Pac_LF8_4b_exp | PACR | FP8 output is e4m3 |
| `pack.Exp_threshold` | THCON_SEC0_REG1_Exp_threshold | PACR | exponent below which datums are flushed, when Exp_threshold_en is set |
| `pack.Exp_threshold_en` | THCON_SEC0_REG1_Exp_threshold_en | PACR | exponent thresholding on; its use is unsupported |
| `pack.Dest_format` | ALU_FORMAT_SPEC_REG2_Dstacc | nothing on Blackhole | Dst format for the packer on Wormhole; no effect on the Blackhole packer |
| `pack.Dest_format_override` | ALU_FORMAT_SPEC_REG_Dstacc_val, ALU_FORMAT_SPEC_REG_Dstacc_override | PACR | explicit Dst format override; off |
| `pack.Dest_read_32b` | PCK_DEST_RD_CTRL_Read_32b_data | PACR | the packer reads Dst as 32-bit datums; must match how Dst was written |
| `pack.Dest_read` | PCK_DEST_RD_CTRL_Read_int8, PCK_DEST_RD_CTRL_Read_unsigned, PCK_DEST_RD_CTRL_Round_10b_mant | PACR | the rest of the early conversion: raw, unsigned, rounding to 10 mantissa bits |
| `pack.Ystride` | PCK0_ADDR_CTRL_XY_REG_0_Ystride | PACR | Dst-side address step per row, in bytes of In_data_format |
| `pack.Zstride` | PCK0_ADDR_CTRL_ZW_REG_0_Zstride | PACR | Dst-side address step per Z and W |
| `pack.Out_strides` | PCK0_ADDR_CTRL_XY_REG_1_Xstride, PCK0_ADDR_CTRL_ZW_REG_1_Zstride | PACR | L1-side strides |
| `pack.Packs_per_face` | PACK_COUNTERS_SEC0_pack_per_xy_plane | PACR | automatic Last generation |
| `pack.Reads_per_face` | PACK_COUNTERS_SEC0_pack_reads_per_xy_plane | PACR | rows per xy plane for the edge-mask tile position |
| `pack.Edge_masks` | PCK_EDGE_OFFSET_SEC0_mask, PCK_EDGE_OFFSET_SEC1_mask, PCK_EDGE_TILE_ROW_SET_SELECT_select, TILE_ROW_SET_MAPPING_0_row_set_mapping_0, TILE_ROW_SET_MAPPING_1_row_set_mapping_0, TILE_FACE_SET_MAPPING_0_face_set_mapping_0, PCK_EDGE_TILE_FACE_SET_SELECT_select, PCK_EDGE_TILE_FACE_SET_SELECT_enable | PACR | edge masks and row/face set mapping. With the face-set select off, a row's mask is PCK_EDGE_OFFSET_SEC[c] with c = TILE_ROW_SET_MAPPING[b][Y] and b = PCK_EDGE_TILE_ROW_SET_SELECT_select's 2 bits for the PACR's context. pass_through: every row maps to a mask of 0xFFFF. It holds when word 24 holds PCK_EDGE_OFFSET_SEC0_mask = 0xFFFF and nothing else (so PCK_EDGE_MODE_mode = 0 and PCK_EDGE_TILE_ROW_SET_SELECT_select = 0), TILE_ROW_SET_MAPPING_0 = 0 and the face-set select is off: then only TILE_ROW_SET_MAPPING_0 and PCK_EDGE_OFFSET_SEC0 are read, and TILE_ROW_SET_MAPPING_1 and PCK_EDGE_OFFSET_SEC1 may hold anything |
| `pack.L1_acc` | THCON_SEC0_REG1_Pack_L1_Acc, PACK_GLOBAL_CFG_CTL_pack_disable_fast_tile_end_drain | PACR | the packer adds into L1 instead of overwriting |
| `pack.Relu` | STACC_RELU_ApplyRelu, STACC_RELU_ReluThreshold | PACR | ReLU on pack |
| `pack.Dest_offset` | DEST_TARGET_REG_CFG_PACK_SEC0_Offset, DEST_TARGET_REG_CFG_PACK_SEC1_Offset, DEST_TARGET_REG_CFG_PACK_SEC2_Offset, DEST_TARGET_REG_CFG_PACK_SEC3_Offset | PACR | the Dst row each packer starts from, sampled when a PACR starts |
| `pack.L1_address` | THCON_SEC0_REG1_L1_Dest_addr | PACR | L1 address of the output, (bytes / 16) - 1 |
| `pack.MOP` | (program: pack thread macro-op program) | MOP expander | pack thread macro-op program |
| `pack.Replay` | (program: pack thread replay buffer) | REPLAY | pack thread replay buffer |
| `pack.Addr_mod` | (program: address modifier slot of the pack thread) | PACR and Vector Unit | address modifier slot of the pack thread |
| `pack.X_end` | (program: channel 1 X of the packer ADCs: the last datum of a row) | PACR | channel 1 X of the packer ADCs: the last datum of a row |

## Not established by the ISA documentation (SHOULD)

- **HW-P1** A tile that unpacker 0 tilized from 16- or 32-bit input reaches Dst with its rows swizzled; software SHOULD pack it in a mode that undoes the swizzle. 8-bit input is not affected. (Not in the ISA documentation. Mainline device code relies on it; no reproducer or failure rate on named silicon is recorded.)
