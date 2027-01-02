// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/cpp/ttnn/operations/experimental/kda/device/kernels/chronology.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/kda/prepare_chunk_recurrence/device/kernels/dataflow/prep_dataflow.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/kda/prepare_chunk_recurrence/device/kernels/work_batches.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/kda/prepare_chunk_recurrence/device/kernels/dataflow/read_multi_update.hpp"

#include <cstdint>

#include "api/tile_constants.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

constexpr uint32_t fp32_one_bits = __builtin_bit_cast(uint32_t, 1.0F);
constexpr uint32_t fp32_minus_one_bits = __builtin_bit_cast(uint32_t, -1.0F);

// Fill one tile of `ones` with `ones_bits`, and one tile of `split` with `lower_bits` on and below the diagonal and
// `upper_bits` above it. A face row seeded in L1 is replicated with local NoC reads: down its face, and the first face
// across the tile.
// One out-of-line copy serves both fills; it runs once per program, and a copy per value overflows the kernel config
// buffer.
template <typename DFB0, typename DFB1>
__attribute__((noinline)) void fill_ones_and_split(
    DFB0& ones, uint32_t ones_bits, DFB1& split, uint32_t lower_bits, uint32_t upper_bits) {
    constexpr uint32_t face_height = tt::constants::FACE_HEIGHT;
    constexpr uint32_t face_width = tt::constants::FACE_WIDTH;
    constexpr uint32_t face_elements = tt::constants::FACE_HW;
    constexpr uint32_t faces_per_tile = tt::constants::TILE_HW / face_elements;
    constexpr uint32_t faces_per_tile_row = tt::constants::TILE_WIDTH / face_width;
    constexpr uint32_t row_bytes = face_width * sizeof(uint32_t);
    constexpr uint32_t face_bytes = face_elements * sizeof(uint32_t);
    constexpr uint32_t upper_right_face = 1;
    constexpr uint32_t lower_left_face = faces_per_tile_row;
    constexpr uint32_t bottom_right_face = faces_per_tile_row + 1;

    split.reserve_back(1);
    ones.reserve_back(1);
    Noc noc;
    UnicastEndpoint self;
    const auto local = [&](uint32_t address) {
        return noc_traits_t<UnicastEndpoint>::src_args_type{
            .noc_x = my_x[noc.get_noc_id()], .noc_y = my_y[noc.get_noc_id()], .addr = address};
    };
    // Seed the first row of a face with `bits`, then replicate it down the face.
    const auto fill_face = [&](auto& buffer, uint32_t face, uint32_t bits) {
        auto* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer.get_write_ptr()) + face * face_elements;
        for (uint32_t column = 0; column < face_width; ++column) {
            row[column] = bits;
        }
        const auto source = local(buffer.get_write_ptr() + face * face_bytes);
        for (uint32_t r = 1; r < face_height; ++r) {
            noc.async_read(self, buffer, row_bytes, source, {.offset_bytes = face * face_bytes + r * row_bytes});
        }
    };

    fill_face(ones, 0, ones_bits);
    fill_face(split, 0, upper_bits);
    noc.async_read_barrier();
    const auto ones_source = local(ones.get_write_ptr());
    for (uint32_t face = 1; face < faces_per_tile; ++face) {
        noc.async_read(self, ones, face_bytes, ones_source, {.offset_bytes = face * face_bytes});
    }
    noc.async_read(
        self, split, face_bytes, local(split.get_write_ptr()), {.offset_bytes = upper_right_face * face_bytes});
    noc.async_read_barrier();
    // The upper-right face holds upper_bits only and the lower-left face lower_bits only; the diagonal faces take
    // lower_bits on and below their diagonal, the first filled in place and copied to the last.
    fill_face(split, lower_left_face, lower_bits);
    auto* split_tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(split.get_write_ptr());
    for (uint32_t row = 0; row < face_height; ++row) {
        for (uint32_t column = 0; column <= row; ++column) {
            split_tile[row * face_width + column] = lower_bits;
        }
    }
    noc.async_read_barrier();
    noc.async_read(
        self, split, face_bytes, local(split.get_write_ptr()), {.offset_bytes = bottom_right_face * face_bytes});
    noc.async_read_barrier();
    split.push_back(1);
    ones.push_back(1);
}

// The identity and the nested inverse's block masks, which compute reads last.
template <typename DFB0, typename DFB1>
inline void fill_inverse_constants(DFB0& eye, DFB1& block_masks) {
    constexpr uint32_t tile_height = tt::constants::TILE_HEIGHT;
    constexpr uint32_t tile_width = tt::constants::TILE_WIDTH;
    constexpr uint32_t tile_elements = tt::constants::TILE_HW;
    constexpr uint32_t face_height = tt::constants::FACE_HEIGHT;
    constexpr uint32_t face_width = tt::constants::FACE_WIDTH;
    constexpr uint32_t face_elements = tt::constants::FACE_HW;
    constexpr uint32_t faces_per_tile_row = tile_width / face_width;
    constexpr uint32_t inverse_block_size = 4;
    constexpr uint32_t inverse_pair_size = 2 * inverse_block_size;
    constexpr uint32_t mask_tile_count = 3;
    constexpr uint32_t face_bytes = face_elements * sizeof(uint32_t);

    eye.reserve_back(1);
    block_masks.reserve_back(mask_tile_count);
    Noc noc;
    noc.async_write_zeros(eye, eye.get_entry_size());
    noc.async_write_zeros(block_masks, mask_tile_count * block_masks.get_entry_size());
    noc.write_zeros_l1_barrier();

    // The nested inverse consumes one mask per level, each -1 on the strictly lower entries it extracts from the raw
    // Akk (so the product is that level's part of N = -strictly_lower(Akk)): those of the 4-row diagonal blocks it
    // inverts directly, the block-lower part that pairs those blocks into 8-row blocks, and the block-lower part that
    // joins the 8-row blocks.
    // Store only the set entries, row by row: in row r the 4-row block's strictly lower part is columns [4(r/4), r),
    // the pair's is [8(r/8), 4(r/4)) (empty in the pair's first block), and the joining part is [0, 8(r/8)).
    volatile tt_l1_ptr uint32_t* masks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(block_masks.get_write_ptr());
    auto set_columns = [&](uint32_t mask, uint32_t row, uint32_t first, uint32_t last) {
        const uint32_t row_base =
            (row / face_height) * faces_per_tile_row * face_elements + (row % face_height) * face_width;
        for (uint32_t column = first; column < last; ++column) {
            masks[mask * tile_elements + row_base + (column / face_width) * face_elements + column % face_width] =
                fp32_minus_one_bits;
        }
    };
    for (uint32_t row = 0; row < tile_height; ++row) {
        const uint32_t block = row / inverse_block_size * inverse_block_size;
        const uint32_t pair = row / inverse_pair_size * inverse_pair_size;
        set_columns(0, row, block, row);
        set_columns(1, row, pair, block);
        set_columns(2, row, 0, pair);
    }

    volatile tt_l1_ptr uint32_t* eye_tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eye.get_write_ptr());
    for (uint32_t row = 0; row < face_height; ++row) {
        eye_tile[row * face_width + row] = fp32_one_bits;
    }
    UnicastEndpoint self;
    const auto eye_face = noc_traits_t<UnicastEndpoint>::src_args_type{
        .noc_x = my_x[noc.get_noc_id()], .noc_y = my_y[noc.get_noc_id()], .addr = eye.get_write_ptr()};
    noc.async_read(self, eye, face_bytes, eye_face, {.offset_bytes = 3 * face_bytes});
    noc.async_read_barrier();

    eye.push_back(1);
    block_masks.push_back(mask_tile_count);
}

template <
    uint32_t Ct,
    uint32_t Kt,
    uint32_t source_heads,
    uint32_t heads_per_group,
    uint32_t updates_per_token,
    uint32_t input_value_tiles,
    uint32_t max_items,
    uint32_t batch_items,
    uint32_t scalar_gate,
    uint32_t GATE_HALF_SCALE_BITS>
TT_KERNEL void writer(uint32_t work_item_start, uint32_t work_item_count, uint32_t num_chunks) {
    // Generate compute's constants in order of first use while the reader reads the first batch: the gate matrices,
    // the L2 norm's ones and the causal mask, then the inverse's identity and block masks.
    // The gate's centered prefix-sum and sum-broadcast (all-ones) matrices carry half the gate scale s, so the
    // cumulative sums apply it without a separate pass over the gate (exactly for any BF16-representable scale, since
    // the HiFi4 product of BF16 g and s/2 is exact in FP32). The centered matrix holds s/2 on and below the diagonal
    // and -s/2 above it, so one matmul yields G - G_last/2; the sum-broadcast matmul yields the anchor G_last/2.
    {
        static_assert(Ct == 1, "fill_ones_and_split fills one tile per chunk matrix");
        DataflowBuffer eye(dfb::eye);
        DataflowBuffer tril(dfb::tril);
        DataflowBuffer ones(dfb::ones);
        DataflowBuffer gate_centered(dfb::gate_centered);
        DataflowBuffer gate_ones(dfb::gate_ones);
        DataflowBuffer block_masks(dfb::block_masks);
        constexpr uint32_t fp32_sign_bit = 0x80000000U;
        if constexpr (scalar_gate) {
            // The scalar path uses the strict upper mask to form suffix and interval sums.
            fill_ones_and_split(gate_ones, GATE_HALF_SCALE_BITS, gate_centered, 0, fp32_one_bits);
        } else {
            fill_ones_and_split(
                gate_ones,
                GATE_HALF_SCALE_BITS,
                gate_centered,
                GATE_HALF_SCALE_BITS,
                GATE_HALF_SCALE_BITS ^ fp32_sign_bit);
        }
        fill_ones_and_split(ones, fp32_one_bits, tril, fp32_one_bits, /*upper_bits=*/0);
        fill_inverse_constants(eye, block_masks);
    }
    DataflowBuffer control(dfb::chronology_writer);
    control.wait_front(1);
    const auto topology = kda_chronology::load(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(control.get_read_ptr()));
    const uint32_t valid_chunks = topology.chunk_count();
    control.pop_front(1);
    constexpr uint32_t cc = Ct * Ct;
    constexpr uint32_t ck = Ct * Kt;

    // The reader writes v_beta and k_dec_t on the other NoC.
    const auto kd_accessor = TensorAccessor(tensor::kd_output);
    const auto q_decay_accessor = TensorAccessor(tensor::q_decay_output);
    const auto intra_accessor = TensorAccessor(tensor::intra_output);
    const auto final_decay_accessor = TensorAccessor(tensor::final_decay_output);
    const auto t_inv_accessor = TensorAccessor(tensor::t_inv_output);
    DataflowBuffer kd(dfb::kd);
    DataflowBuffer q_decay(dfb::q_decay);
    DataflowBuffer intra(dfb::intra);
    DataflowBuffer final_decay(dfb::final_decay);
    DataflowBuffer t_inv(dfb::t_inv);
    Noc noc;

    // Multi-update preparation uses this core to expand K while the other expands Q, V, decay and beta.
    using namespace kda_prep::multi_update;
    constexpr Layout layout{source_heads, heads_per_group, updates_per_token, Kt, input_value_tiles};
    Input<Field::k, layout> keys;
    // Compute publishes each output for a whole stage batch, in this order.
    for (kda_prep::Batches<batch_items> batches(work_item_start, work_item_count, num_chunks, valid_chunks);
         batches.next();) {
        if constexpr (kda_prep::multi_update::enabled) {
            const auto k_accessor = TensorAccessor(*tensor::get_token_if_present<"k">());
            DataflowBuffer k(*dfb::get_token_if_present<"k">());
            keys.publish(noc, k_accessor, k, batches, topology.partial_chunk(), topology.partial_rows());
        }
        kda_prep::drain_items(noc, final_decay, final_decay_accessor, Kt, batches.items, batches.size);
        kda_prep::drain_items(noc, q_decay, q_decay_accessor, ck, batches.items, batches.size);
        kda_prep::drain_items(noc, kd, kd_accessor, ck, batches.items, batches.size);
        kda_prep::drain_items(noc, intra, intra_accessor, cc, batches.items, batches.size);
    }
    // Compute inverts every item's Akk together after the per-item terms, padded to max_items, and publishes them
    // together: write them with one barrier.
    uint32_t inverse_work_items[max_items];
    uint32_t inverse_items = 0;
    for (uint32_t index = 0; index < work_item_count; ++index) {
        const uint32_t work_item = work_item_start + index;
        if (kda_prep::is_valid(work_item, num_chunks, valid_chunks)) {
            inverse_work_items[inverse_items++] = work_item;
        }
    }
    if (inverse_items != 0) {
        kda_prep::drain_items(noc, t_inv, t_inv_accessor, cc, inverse_work_items, inverse_items);
        // Discard the zero-padded items' inverses.
        t_inv.wait_front((max_items - inverse_items) * cc);
        t_inv.pop_front((max_items - inverse_items) * cc);
    }
}
