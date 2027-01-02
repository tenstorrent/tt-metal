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
