# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The router tail's two LLK copies without a device: ``kernels/topk_lanes.h`` and ``kernels/exp_live.h`` are LLK
functions copied verbatim plus a mask, so each is regenerated here from the LLK source of this tree and compared, and
the LLK facts the masks rely on are checked on the same sources; an LLK change fails here instead of diverging the
served router silently."""

from __future__ import annotations

import re

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import router_tail as rt


def _code(text):
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S))


def test_masked_sort_is_the_llk_sort_with_a_pass_guard():
    # kernels/topk_lanes.h must contain the LLK's _bitonic_topk_phases_steps with
    # `if (pass_mask & (1u << (face * 2 + col)))` around each pass's phase loop, regenerated from this tree's LLK.
    header = (fp.REPO_ROOT / rt.LANES_HEADER).read_text()
    llk = (
        (fp.REPO_ROOT / "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_topk.h")
        .read_text()
        .splitlines()
    )
    declaration = next(i for i, l in enumerate(llk) if "inline void _bitonic_topk_phases_steps(" in l)
    start = max(i for i in range(declaration) if llk[i].startswith("template <"))
    replay_reset = next(i for i in range(start, len(llk)) if llk[i].strip() == "topk_replay_init = -1;")
    end = next(i for i in range(replay_reset, len(llk)) if llk[i].startswith("}"))
    body = llk[start : end + 1]
    signature = declaration - start
    # Rename and add the pass_mask arg on the joined text: the signature can span several lines.
    body = (
        "\n".join(body)
        .replace("_bitonic_topk_phases_steps(", "_bitonic_topk_phases_steps_lanes(")
        .replace("const int i_start_step)", "const int i_start_step, const std::uint32_t pass_mask)")
        .splitlines()
    )
    # The col loop opens on its own line, so the guard starts right after it.
    col_open = next(i for i, l in enumerate(body) if l == "        for (int col = 0; col < 2; col++) {")
    close = next(i for i, l in enumerate(body) if l == "            dst_addr_offset += 2;")
    inner = ["    " + l if l.strip() else l for l in body[col_open + 1 : close]]
    guard = ["            if (pass_mask & (1u << (face * 2 + col)))", "            {"]
    expected = "\n".join(body[: col_open + 1] + guard + inner + ["            }"] + body[close:])
    assert _code(expected) in _code(
        header
    ), "kernels/topk_lanes.h no longer matches the LLK's _bitonic_topk_phases_steps + guard"
    assert expected.count("if (pass_mask & (1u << (face * 2 + col)))") == 1  # one guard, around each pass's phase loop
    assert (
        _code(header).index(_code("#ifdef TRISC_MATH"))
        < _code(header).index(_code(expected))
        < _code(header).rindex("#endif")
    )
    assert "topk_replay_init = -1;" in header  # the replay-buffer bookkeeping is the LLK's
    assert _code(
        "uint32_t idst, int idir, int i_end_phase, uint32_t pass_mask, int i_start_phase = 0, int i_end_step = 0, int i_start_step = 0)"
    ) in _code(
        header
    )  # the LLK's phase / step window passes through, defaulted as topk_local_sort defaults it
    assert "        i_start_phase,\n        i_end_step,\n        i_start_step,\n        pass_mask));" in header
    assert "VectorMode::RC_custom" in header and "calculate_bitonic_topk_phases_steps_lanes" in header


def test_live_exp_is_the_llk_precise_loop_with_a_vector_guard():
    # kernels/exp_live.h must contain the precise fp32-dest loop of the LLK's calculate_exponential with
    # `if ((pair_mask >> (d >> 1)) & 1u)` around the load / exp / store and the `dst_reg++` kept outside it.
    header = (fp.REPO_ROOT / rt.EXP_LIVE_HEADER).read_text()
    llk = (
        (fp.REPO_ROOT / "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_exp.h")
        .read_text()
        .splitlines()
    )
    start = next(i for i, l in enumerate(llk) if l.startswith("void calculate_exponential("))
    branch = next(i for i in range(start, len(llk)) if llk[i].strip() == "} else {")  # the fp32-dest branch
    # its sfpi form, which the replayed form that runs by default is tested bit-exact against
    sfpi_form = next(i for i in range(branch, len(llk)) if llk[i].strip() == "#ifdef DISABLE_SFPLOADMACRO")
    assert all(
        l.strip().startswith("//") for l in llk[branch + 1 : sfpi_form]
    ), "the LLK's fp32-dest branch gained a statement before its sfpi form: re-derive exp_live.h"
    loop = next(i for i in range(sfpi_form, len(llk)) if "for (int d = 0; d < ITERATIONS; d++) {" in llk[i])
    assert (
        loop == sfpi_form + 1
    ), "the LLK's fp32-dest sfpi form gained a statement before its loop: re-derive exp_live.h"
    close = next(i for i in range(loop, len(llk)) if llk[i].strip() == "}" and "dst_reg++" in llk[i - 1])
    assert [l.strip() for l in llk[close + 1 : close + 5]] == [
        "#else",
        "_sfpu_exp_fp32_accurate_tti_<SCALE_EN, ITERATIONS, SCALE_FP32>(exp_base_scale_factor);",
        "#endif",
        "}",
    ], "the LLK's fp32-dest branch changed after its sfpi loop: re-derive exp_live.h"
    replay_tests = (fp.REPO_ROOT / "tests/tt_metal/tt_metal/llk/test_sfpu_exp_fp32_replay.cpp").read_text()
    assert "TEST_F(LLKBlackholeSingleCardFixture, TensixSfpuExpFp32ReplayBitExact)" in replay_tests
    body = [l.strip() for l in llk[loop : close + 1]]
    # the copy is the bf16-scale branch (SCALE_FP32 false), calculate_exponential's default
    assert body[1:9] == [
        "sfpi::vFloat val = sfpi::dst_reg[0];",
        "if constexpr (SCALE_FP32) {",
        "sfpi::dst_reg[0] = _ckernel_sfpu_exp_accurate_fp32_scale_<SCALE_EN, is_fp32_dest_acc_en>(",
        "val, exp_base_scale_factor);",
        "} else {",
        "sfpi::dst_reg[0] =",
        "_ckernel_sfpu_exp_accurate_<SCALE_EN, is_fp32_dest_acc_en>(val, exp_base_scale_factor);",
        "}",
    ], body
    assert body[9] == "sfpi::dst_reg++;" and body[10] == "}"
    expected = "\n".join(
        [
            "    for (int d = 0; d < end; d++) {",  # end = 2 * (last live pair + 1): the face step is CR-based (see the header)
            "        if ((pair_mask >> (d >> 1)) & 1u) {",
            "            sfpi::vFloat val = sfpi::dst_reg[0];",
            "            sfpi::dst_reg[0] = _ckernel_sfpu_exp_accurate_<SCALE_EN, is_fp32_dest_acc_en>(val, exp_base_scale_factor);",
            "        }",
            "        sfpi::dst_reg++;",
            "    }",
        ]
    )
    assert expected in header, "kernels/exp_live.h no longer matches the LLK's precise exp loop + guard"
    assert "            end = 2 * (p + 1);" in header and "for (int p = 0; p < ITERATIONS / 2; p++) {" in header
    # the face step the trailing skip relies on: a carriage-return SETRWC (D = CR + 8, twice), not an increment of D
    common = (fp.REPO_ROOT / "tt_metal/tt-llk/tt_llk_blackhole/common/inc/cmath_common.h").read_text()
    assert "TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, num_rows, 0, 0, p_setrwc::SET_D);" in common
    assert (
        _code(header).index(_code("#ifdef TRISC_MATH"))
        < _code(header).index(_code(expected))
        < _code(header).rindex("#endif")
    )
    # the fp32-dest path is the loop, not the bf16 replay body: pinned on the LLK source and on the copy
    llk = (fp.REPO_ROOT / "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_exp.h").read_text()
    assert (
        "_sfpu_exp_21f_bf16_tti_<SCALE_EN, is_fp32_dest_acc_en, CLAMP_NEGATIVE, ITERATIONS, SCALE_FP32>" in llk
    )  # the other branch
    assert _code('static_assert(is_fp32_dest_acc_en, "the live-vector exp is the precise fp32-dest path') in _code(
        header
    )
    # the face loop is the LLK's VectorMode::RC dispatch: one calculation scope around the walk of the four faces of
    # the default shape, each face followed by a one-face step
    llk_lib = fp.REPO_ROOT / "tt_metal/tt-llk/tt_llk_blackhole/llk_lib"
    params = (llk_lib / "llk_math_eltwise_unary_sfpu_params.h").read_text()
    assert "llk::sfpu::walk_faces<llk::sfpu::detail::legacy_shape<VectorMode::RC>()>(dst_index, face);" in params
    shim = (llk_lib / "sfpu/shim.h").read_text()
    assert (
        "template <VectorMode Mode, int Iterations = MAX_FACE_VECTORS>\nconstexpr ckernel::TensorShape legacy_shape()"
        in shim
    )
    assert "Mode == VectorMode::RC || Mode == VectorMode::C ? ckernel::MAX_NUM_FACES_R_DIM : 1;" in shim
    assert "Mode == VectorMode::RC || Mode == VectorMode::R ? ckernel::MAX_NUM_FACES_C_DIM : 1;" in shim
    traverse = (llk_lib / "sfpu/traverse.h").read_text()
    walk = traverse[traverse.index("inline void walk_faces") :]
    loop = walk.index("detail::repeat<face_count(Shape), UnrollFaces>(")
    assert walk.index("CalculationScope scope(output_index);") < loop
    assert loop < walk.index("functor();\n                step_faces<face_stride>();")
    math = header[header.index("inline void exp_tile_live_math") : header.index("}  // namespace sfpu")]
    assert (
        math.index("_llk_math_eltwise_sfpu_start_(dst_index);")
        < math.index("for (int face = 0; face < 4; face++)")
        < math.index("calculate_exponential_live<is_fp32_dest_acc_en>((pair_mask >> (4 * (face >> 1))) & 0xFu);")
        < math.index("_llk_math_eltwise_sfpu_inc_dst_face_addr_();")
        < math.index("_llk_math_eltwise_sfpu_done_();")
    )
    # the face increment is the walk's one-face step: 16 DST rows = one face of the fp32 tile; a vector is two rows
    assert "inline void _llk_math_eltwise_sfpu_inc_dst_face_addr_()\n{\n    llk::sfpu::step_faces<1>();\n}" in shim
    assert "constexpr std::size_t rows = (Faces * 8) << 1;" in traverse
    assert "_sfpu_check_<DST_SYNC_MODE>(idst, VectorMode::RC)" in header
    exp_api = (fp.REPO_ROOT / "tt_metal/hw/inc/api/compute/eltwise_unary/exp.h").read_text()
    assert _code(
        "(approx, is_fp32_dest_acc_en, scale_en, iterations, (input_clamping == InputClamping::ClampToNegative),"
        " (scale_dtype == ScaleDType::Fp32))"
    ) in _code(exp_api)
    assert "int iterations = 8" in exp_api  # 8 vectors per face
