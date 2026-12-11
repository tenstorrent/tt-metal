// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Host side of fused_recurrent_gated_delta_rule: the contract (shape rules, then combination rules, in a fixed order
// so a given bad call always fails on the same message) in front of the program. The program reads the layer's
// tensors itself, folds the norm and the scale into its passes and writes the outputs in the caller's layouts; this
// file is the contract and one launch.

#include "fused_recurrent_gated_delta_rule.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "device/fused_recurrent_gated_delta_rule_device_operation.hpp"
#include "device/kernels/fused_recurrent_gdn_cb.hpp"
#include "device/kernels/fused_recurrent_gdn_units.hpp"

#include "ttnn/device.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"

using namespace tt::tt_metal;

namespace ttnn::transformer {

namespace {

constexpr const char* kOp = "fused_recurrent_gated_delta_rule";

// The cost model: the program's device time in ns for `heads` heads of Kt x Vt state tiles, T tokens, NV slices per
// head on C cores, U units on the busiest core. Integer arithmetic, so the Python mirror gives the same number.
// Fitted on a P100 (fp32 inputs, the state in DRAM, 6 to 384 heads, one to twelve units per core, Vs 1 to 4); outside
// that range it is a guess:
//   a core's first unit and token      4000 + 3150 Vs - 100 Vs^2   Vs = Vt / NV, the unit's V tile columns
//   each later token                   2950 + 1420 Vs
//   each later unit's first token      3000 + 1100 Vs
//   the call's state, read and written 12.5 per state tile         the part the compute does not hide
//   each core                          75                          DRAM and NoC traffic of one more core
// and, when the state traffic is the bound (large batches): 2000 + 25 per state tile.
// Splitting a head shortens a core's compute, but the head's state bytes stay and every core adds traffic, so the
// largest NV is not always the fastest: at one token four slices win up to 72 cores, and two wherever they fit.
uint64_t predicted_time_ns(uint64_t heads, uint64_t Kt, uint64_t Vt, uint64_t T, uint64_t NV, uint64_t C, uint64_t U) {
    // 128-bit, as the mirror's ints: the inputs fit 32 bits, so nothing here overflows. Saturates at uint64's max.
    using i128 = __int128;
    const i128 Vs = static_cast<i128>(Vt / NV);
    const i128 first = 4000 + 3150 * Vs - 100 * Vs * Vs;
    const i128 later_token = 2950 + 1420 * Vs;
    const i128 later_unit = 3000 + 1100 * Vs;
    const i128 state_tiles = static_cast<i128>(heads) * Kt * Vt;
    const i128 t = T;
    const i128 u = U;
    const i128 core = first + (t - 1) * later_token + (u - 1) * (later_unit + (t - 1) * later_token) +
                      state_tiles * 25 / 2 + 75 * static_cast<i128>(C);
    const i128 dram = 2000 + state_tiles * 25;
    constexpr uint64_t max64 = std::numeric_limits<uint64_t>::max();
    const i128 ns = std::max(core, dram);
    return ns > static_cast<i128>(max64) ? max64 : static_cast<uint64_t>(ns);
}

}  // namespace

std::pair<uint32_t, uint32_t> FusedRecurrentGdnGeometry::core_units(uint32_t c) const {
    TT_FATAL(c < num_cores, "{}: core {} is outside the {} cores of the call", kOp, c, num_cores);
    const auto range = gdn_decode_units::core_units(num_units, num_cores, c);
    return {range.first, range.count};
}

std::tuple<uint32_t, uint32_t, uint32_t> FusedRecurrentGdnGeometry::unit(uint32_t u) const {
    TT_FATAL(u < num_units, "{}: unit {} is outside the {} units of the call", kOp, u, num_units);
    const auto at = gdn_decode_units::unit_at(u, num_value_heads, num_slices);
    return {at.b, at.hv, at.s};
}

FusedRecurrentGdnGeometry resolve_fused_recurrent_gdn_geometry(
    uint32_t batch_size,
    uint32_t num_value_heads,
    uint32_t key_dim,
    uint32_t value_dim,
    uint32_t num_tokens,
    uint64_t grid_x,
    uint64_t grid_y,
    const std::optional<FusedRecurrentGdnProgramConfig>& program_config,
    std::optional<uint64_t> l1_bytes) {
    TT_FATAL(
        batch_size >= 1 && num_value_heads >= 1 && num_tokens >= 1 && grid_x >= 1 && grid_y >= 1,
        "{}: the batch, the value heads, the tokens and the grid must be at least 1, got B {} HV {} T {} grid {}x{}",
        kOp,
        batch_size,
        num_value_heads,
        num_tokens,
        grid_x,
        grid_y);
    TT_FATAL(value_dim >= 32 && value_dim % 32 == 0, "{}: V must be a non-zero multiple of 32, got {}", kOp, value_dim);
    constexpr uint64_t max32 = std::numeric_limits<uint32_t>::max();
    TT_FATAL(
        uint64_t{batch_size} * num_value_heads <= max32 / 4 && grid_x <= max32 && grid_y <= max32 &&
            grid_x * grid_y <= max32,
        "{}: B * HV * 4 and the grid's cores must fit 32 bits, got B {} HV {} grid {}x{}",
        kOp,
        batch_size,
        num_value_heads,
        grid_x,
        grid_y);
    TT_FATAL(key_dim >= 32 && key_dim % 32 == 0, "{}: K must be a non-zero multiple of 32, got {}", kOp, key_dim);
    const uint32_t Kt = key_dim / 32;
    const uint32_t Vt = value_dim / 32;
    const uint32_t grid_cores = static_cast<uint32_t>(grid_x * grid_y);
    const uint32_t heads = batch_size * num_value_heads;
    const std::optional<uint32_t> num_slices = program_config ? program_config->num_slices : std::nullopt;
    const std::optional<uint32_t> units_per_core = program_config ? program_config->units_per_core : std::nullopt;
    if (num_slices) {
        TT_FATAL(
            *num_slices == 1 || *num_slices == 2 || *num_slices == 4,
            "{}: program_config.num_slices must be 1, 2 or 4, got {}",
            kOp,
            *num_slices);
        TT_FATAL(
            Vt % *num_slices == 0, "{}: program_config.num_slices ({}) must divide V / 32 ({})", kOp, *num_slices, Vt);
    }
    TT_FATAL(
        !units_per_core || *units_per_core >= 1,
        "{}: program_config.units_per_core must be at least 1, got {}",
        kOp,
        units_per_core.value_or(0));
    // The cores of a slice count: as many as the units_per_core cap asks for, else the units spread over the grid.
    const auto cores_of = [&](uint32_t nv) {
        const uint32_t n = heads * nv;
        return units_per_core ? gdn_decode_units::cores_for(n, *units_per_core) : std::min(n, grid_cores);
    };
    const auto time_of = [&](uint32_t nv, uint32_t tokens) {
        const uint32_t n = heads * nv;
        const uint32_t c = cores_of(nv);
        return predicted_time_ns(heads, Kt, Vt, tokens, nv, c, gdn_decode_units::busiest_core_units(n, c));
    };
    // A unit's buffers at NV slices, the largest the call can take: a bf16 input and output, and the ring's index page
    // (B * HV int32, DRAM-aligned).
    const auto fits_l1 = [&](uint32_t nv) {
        const uint32_t n = heads * nv;
        const uint32_t s_nbuf =
            gdn_decode_units::busiest_core_units(n, cores_of(nv)) > 1 ? gdn_decode_cb::state_S_nbuf : 1u;
        const uint64_t blk_page_bytes = (uint64_t{heads} * 4 + 63) / 64 * 64;
        return !l1_bytes || gdn_decode_cb::unit_l1_bytes(Kt, Vt / nv, s_nbuf, true, true, blk_page_bytes) <= *l1_bytes;
    };
    // The op's pick of NV: the lowest estimate at one token among the slice counts that fit the grid and L1; a tie goes
    // to the smaller NV. The estimate is fitted at one token, and the measured picks at more tokens are the same. When
    // no count fits L1, the most slices that fit the grid (the smallest buffers), and the factory reports the size.
    uint32_t NV = num_slices.value_or(1);
    if (!num_slices) {
        std::optional<uint32_t> best;
        std::optional<uint32_t> most_slices;
        for (const uint32_t nv : {1u, 2u, 4u}) {
            if (Vt % nv != 0 || cores_of(nv) > grid_cores) {
                continue;
            }
            most_slices = nv;
            if (fits_l1(nv) && (!best || time_of(nv, 1) < time_of(*best, 1))) {
                best = nv;
            }
        }
        NV = best.value_or(most_slices.value_or(1));
    }
    const uint32_t N = heads * NV;
    const uint32_t C = cores_of(NV);
    TT_FATAL(
        C <= grid_cores,
        "{}: program_config.units_per_core ({}) puts {} units on {} cores, and the grid has {}",
        kOp,
        units_per_core.value_or(0),
        N,
        C,
        grid_cores);
    return FusedRecurrentGdnGeometry{
        .num_slices = NV,
        .units_per_core = gdn_decode_units::busiest_core_units(N, C),
        .num_cores = C,
        .num_units = N,
        .grid_y = static_cast<uint32_t>(grid_y),
        .num_value_heads = num_value_heads,
        .predicted_time_ns = time_of(NV, num_tokens)};
}

namespace {

// The dimensions a call names, read off q and v.
struct Dims {
    uint32_t B, T, H, K, HV, V;
};

bool is_floating_input(const ttnn::Tensor& t) {
    return t.dtype() == DataType::BFLOAT16 || t.dtype() == DataType::FLOAT32;
}

void require_on_device(const ttnn::Tensor& t, const char* name, const ttnn::Tensor& q) {
    TT_FATAL(
        t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr,
        "{}: {} must be allocated on device",
        kOp,
        name);
    TT_FATAL(t.device() == q.device(), "{}: {} must be on the same device as q", kOp, name);
}

// A view has its own Buffer at its owner's address: compare the allocations that own the memory.
bool same_allocation(const ttnn::Tensor& a, const ttnn::Tensor& b) {
    const auto& sa = a.device_storage();
    const auto& sb = b.device_storage();
    if (!sa.is_root_allocated() || !sb.is_root_allocated()) {
        return a.buffer() == b.buffer();
    }
    return sa.get_root_mesh_buffer().unique_id() == sb.get_root_mesh_buffer().unique_id();
}

// The kernels find pages from the logical shape. Checked on every call: the program hash ignores tile transposes.
void require_plain_tiles(const ttnn::Tensor& t, const char* name) {
    TT_FATAL(t.layout() == Layout::TILE, "{}: {} must be TILE layout", kOp, name);
    TT_FATAL(!t.is_sharded(), "{}: {} must be interleaved, not sharded", kOp, name);
    const auto& tile = t.tensor_spec().tile();
    const auto ts = tile.get_tile_shape();
    const bool transposed = tile.get_transpose_within_face() || tile.get_transpose_of_faces();
    TT_FATAL(
        ts[0] == tt::constants::TILE_HEIGHT && ts[1] == tt::constants::TILE_WIDTH && !transposed,
        "{}: {} must use 32x32 tiles that are not transposed, got {}x{}{}",
        kOp,
        name,
        ts[0],
        ts[1],
        transposed ? " transposed" : "");
    const TensorSpec plain(t.logical_shape(), TensorLayout(t.dtype(), PageConfig(Layout::TILE), t.memory_config()));
    TT_FATAL(
        t.padded_shape() == plain.padded_shape(),
        "{}: {} must have the default tile padding {}, got {}",
        kOp,
        name,
        plain.padded_shape(),
        t.padded_shape());
}

// Shape rules: ranks, consistent dimensions, dtypes and layouts, head dimensions, the token cap.
Dims check_shapes(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& v,
    const ttnn::Tensor& g,
    const ttnn::Tensor& beta) {
    const auto& qs = q.logical_shape();
    const auto& ks = k.logical_shape();
    const auto& vs = v.logical_shape();
    const auto& gs = g.logical_shape();
    const auto& bs = beta.logical_shape();
    TT_FATAL(qs.rank() == 4, "{}: q must be [B,T,H,K] (rank 4), got rank {}", kOp, qs.rank());
    TT_FATAL(ks == qs, "{}: k must have q's shape [B,T,H,K], got {} vs {}", kOp, ks, qs);
    Dims d{};
    d.B = qs[0];
    d.T = qs[1];
    d.H = qs[2];
    d.K = qs[3];
    TT_FATAL(
        vs.rank() == 4 && vs[0] == qs[0] && vs[1] == qs[1],
        "{}: v must be [B,T,HV,V] (rank 4) with q's B and T, got {}",
        kOp,
        vs);
    d.HV = vs[2];
    d.V = vs[3];
    TT_FATAL(
        gs.rank() == 3 && gs[0] == d.B && gs[1] == d.T && gs[2] == d.HV, "{}: g must be [B,T,HV], got {}", kOp, gs);
    TT_FATAL(
        bs.rank() == 3 && bs[0] == d.B && bs[1] == d.T && bs[2] == d.HV, "{}: beta must be [B,T,HV], got {}", kOp, bs);
    TT_FATAL(
        d.B >= 1 && d.T >= 1 && d.H >= 1, "{}: B, T and H must be at least 1, got B {} T {} H {}", kOp, d.B, d.T, d.H);
    TT_FATAL(d.HV % d.H == 0, "{}: HV ({}) must be a multiple of H ({})", kOp, d.HV, d.H);
    TT_FATAL(
        d.K >= 32 && d.K % 32 == 0 && d.V >= 32 && d.V % 32 == 0,
        "{}: K and V must be non-zero multiples of 32, got K {} and V {}",
        kOp,
        d.K,
        d.V);
    TT_FATAL(
        d.T <= kFusedRecurrentGdnMaxTokensPerCall,
        "{}: T ({}) exceeds the maximum of {} tokens per call",
        kOp,
        d.T,
        kFusedRecurrentGdnMaxTokensPerCall);
    for (const auto& [t, name] : {std::pair{&q, "q"}, {&k, "k"}, {&v, "v"}, {&g, "g"}, {&beta, "beta"}}) {
        require_on_device(*t, name, q);
        TT_FATAL(is_floating_input(*t), "{}: {} must be bfloat16 or float32, got {}", kOp, name, t->dtype());
        require_plain_tiles(*t, name);
    }
    TT_FATAL(
        k.dtype() == q.dtype() && v.dtype() == q.dtype(),
        "{}: q, k and v must share one dtype (bfloat16 or float32), got q {} k {} v {}",
        kOp,
        q.dtype(),
        k.dtype(),
        v.dtype());
    return d;
}

// Combination rules. Returns Bs, the rows of the state tensor (B when there is none).
uint32_t check_rules(
    const Dims& d,
    const std::optional<ttnn::Tensor>& initial_state,
    bool inplace_final_state,
    bool output_per_token_state,
    const std::optional<ttnn::Tensor>& output_tensor,
    const std::optional<ttnn::Tensor>& initial_state_block_idx,
    const ttnn::Tensor& q) {
    const bool ring = initial_state_block_idx.has_value();
    uint32_t Bs = d.B;
    // The direct state: [Bs, HV, K, V] fp32 with Bs >= B (the leading-row form). The ring's shape is the device
    // operation's check.
    if (initial_state.has_value()) {
        require_on_device(*initial_state, "initial_state", q);
        if (!ring) {
            const auto& ss = initial_state->logical_shape();
            TT_FATAL(
                ss.rank() == 4 && static_cast<uint32_t>(ss[0]) >= d.B && ss[1] == d.HV && ss[2] == d.K &&
                    ss[3] == d.V && initial_state->dtype() == DataType::FLOAT32,
                "{}: initial_state must be [Bs, HV, K, V] fp32 with Bs >= B (rows [0:B] are the batch), got {} {}",
                kOp,
                initial_state->dtype(),
                ss);
            Bs = ss[0];
        }
        require_plain_tiles(*initial_state, "initial_state");
    }
    TT_FATAL(!inplace_final_state || initial_state.has_value(), "{}: inplace_final_state requires initial_state", kOp);
    TT_FATAL(
        !(inplace_final_state && ring),
        "{}: inplace_final_state does not apply in ring mode (the ring is written in place already)",
        kOp);
    TT_FATAL(
        !(inplace_final_state && output_per_token_state),
        "{}: inplace_final_state and output_per_token_state are exclusive",
        kOp);
    // The preallocated output: o's shape in the input dtype.
    if (output_tensor.has_value()) {
        const auto& os = output_tensor->logical_shape();
        const bool ok = os.rank() == 4 && os[0] == d.B && os[1] == d.T && os[2] == d.HV && os[3] == d.V &&
                        output_tensor->dtype() == q.dtype() && output_tensor->layout() == Layout::TILE &&
                        output_tensor->storage_type() == StorageType::DEVICE && output_tensor->device() == q.device();
        TT_FATAL(
            ok,
            "{}: output_tensor must be [B, T, HV, V] in the input dtype, TILE, on q's device, got {} {}",
            kOp,
            output_tensor->dtype(),
            os);
        require_plain_tiles(*output_tensor, "output_tensor");
        // o's shape can be the state's (T = HV = K): its rows would land in state tiles other units still read.
        TT_FATAL(
            !initial_state.has_value() || !same_allocation(*output_tensor, *initial_state),
            "{}: output_tensor must not share initial_state's buffer",
            kOp);
    }
    TT_FATAL(!ring || output_per_token_state, "{}: initial_state_block_idx requires output_per_token_state", kOp);
    return Bs;
}

}  // namespace

std::tuple<ttnn::Tensor, std::optional<ttnn::Tensor>> fused_recurrent_gated_delta_rule(
    const ttnn::Tensor& q_in,
    const ttnn::Tensor& k_in,
    const ttnn::Tensor& v_in,
    const ttnn::Tensor& g_in,
    const ttnn::Tensor& beta_in,
    std::optional<float> scale_opt,
    const std::optional<ttnn::Tensor>& initial_state,
    bool inplace_final_state,
    bool output_final_state,
    bool output_per_token_state,
    bool use_qk_l2norm_in_kernel,
    const std::optional<ttnn::Tensor>& output_tensor,
    const std::optional<ttnn::Tensor>& initial_state_block_idx,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<FusedRecurrentGdnProgramConfig>& program_config) {
    const Dims d = check_shapes(q_in, k_in, v_in, g_in, beta_in);
    const uint32_t Bs = check_rules(
        d, initial_state, inplace_final_state, output_per_token_state, output_tensor, initial_state_block_idx, q_in);
    // The state is written in place while other units still read the token inputs.
    if (inplace_final_state) {
        const std::pair<const ttnn::Tensor*, const char*> inputs[] = {
            {&q_in, "q"}, {&k_in, "k"}, {&v_in, "v"}, {&g_in, "g"}, {&beta_in, "beta"}};
        for (const auto& [t, name] : inputs) {
            TT_FATAL(
                !same_allocation(*initial_state, *t),
                "{}: with inplace_final_state, initial_state must not share {}'s buffer",
                kOp,
                name);
        }
    }

    auto* dev = q_in.device();
    const uint32_t B = d.B;
    const uint32_t T = d.T;
    const uint32_t H = d.H;
    const uint32_t K = d.K;
    const uint32_t HV = d.HV;
    const float scale = scale_opt.has_value() ? *scale_opt : (1.0f / std::sqrt(static_cast<float>(K)));
    (void)Bs;
    // o in q's or k's buffer: a slice could read rows another slice of the head has overwritten, so heads stay whole.
    auto config = program_config;
    if (output_tensor.has_value() && (same_allocation(*output_tensor, q_in) || same_allocation(*output_tensor, k_in))) {
        const uint32_t asked_num_slices = config ? config->num_slices.value_or(1u) : 1u;
        TT_FATAL(
            asked_num_slices == 1,
            "{}: output_tensor shares q's or k's buffer, so a head runs whole: program_config.num_slices must be 1, "
            "got {}",
            kOp,
            asked_num_slices);
        config = config.value_or(FusedRecurrentGdnProgramConfig{});
        config->num_slices = 1;
    }
    // The geometry, with the program config's rules. The pick's L1 is what this device has for CBs at this call: from
    // the CB base up to the lowest allocated L1 buffer, within the L1 bank (the device's worker_l1_size and
    // l1_small_size move it). The largest L1 a device can be opened with is more than that, and a unit sized by it
    // would pass here and fail when the program's CBs are placed.
    const bool ring = initial_state_block_idx.has_value();
    const auto out_mem = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG);
    TT_FATAL(!out_mem.is_sharded(), "{}: memory_config must be interleaved, not sharded", kOp);
    // Outputs the op allocates in L1 come before the CBs: leave their share of a bank out of the pick's L1.
    uint64_t l1_for_cbs = ttnn::operations::core::available_program_l1_capacity(dev);
    if (out_mem.buffer_type() == BufferType::L1) {
        const auto& alloc = dev->allocator();
        const auto per_bank = [&](const ttnn::Shape& shape, DataType dtype) -> uint64_t {
            return tt::tt_metal::TensorSpec(shape, tt::tt_metal::TensorLayout(dtype, PageConfig(Layout::TILE), out_mem))
                .compute_consumed_memory_bytes_per_bank(
                    alloc->get_alignment(BufferType::L1), alloc->get_num_banks(BufferType::L1));
        };
        uint64_t outputs = output_tensor.has_value() ? 0 : per_bank(ttnn::Shape({B, T, HV, d.V}), q_in.dtype());
        if (!ring && !inplace_final_state) {
            outputs += per_bank(
                output_per_token_state ? ttnn::Shape({B, T, HV, K, d.V}) : ttnn::Shape({B, HV, K, d.V}),
                DataType::FLOAT32);
        }
        l1_for_cbs = l1_for_cbs > outputs ? l1_for_cbs - outputs : 0;
    }
    const auto grid = dev->compute_with_storage_grid_size();
    const FusedRecurrentGdnGeometry geo =
        resolve_fused_recurrent_gdn_geometry(B, HV, K, d.V, T, grid.x, grid.y, config, l1_for_cbs);
    const auto kernel_cfg = init_device_compute_kernel_config(
        dev->arch(),
        compute_kernel_config,
        MathFidelity::HiFi4,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/true,
        /*default_l1_acc=*/false);

    // Everything reaches the program as the layer holds it: the reader gathers the rows and does the GQA mapping, the
    // compute kernel folds the optional norm and the scale into its passes, the writer emits o in the input dtype
    // into [B,T,HV,V] (or the caller's output_tensor) and the state into [B,HV,K,V], [B,T,HV,K,V], the ring, or the
    // caller's state itself (inplace_final_state). The state is read as the caller holds it: [Bs,HV,K,V] fp32 with
    // Bs >= B (rows [0:B] are the batch; head h's tiles are its pages h*kv..), the [T*BH,K,V] ring in ring mode, or
    // absent, in which case the reader builds a zero state.
    const bool want_state = output_final_state || output_per_token_state || inplace_final_state;
    auto res = ttnn::prim::fused_recurrent_gated_delta_rule(
        q_in,
        k_in,
        v_in,
        g_in,
        beta_in,
        initial_state,
        initial_state_block_idx,
        output_tensor,
        B,
        H,
        HV,
        T,
        want_state && !output_per_token_state,
        output_per_token_state,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        scale,
        geo.num_slices,
        geo.units_per_core,
        geo.num_cores,
        out_mem,
        kernel_cfg);
    // res[0] is o (the caller's output_tensor when given); res[1] the state in the requested layout: the ring itself
    // (ring mode), the caller's state (in place), [B,T,HV,K,V] (per token) or [B,HV,K,V] (final).
    std::optional<ttnn::Tensor> state_opt;
    if (ring || inplace_final_state || output_per_token_state || output_final_state) {
        state_opt = res[1];
    }
    return {res[0], state_opt};
}

}  // namespace ttnn::transformer
