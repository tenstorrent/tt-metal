// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "weight_prep.hpp"

#include <algorithm>
#include <set>

#include <algorithm>
#include <optional>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <tt_stl/assert.hpp>
#if __has_include(<tt-metalium/mesh/mesh_device.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/mesh/mesh_device.hpp>
#else
#include <tt-metalium/mesh_device.hpp>
#endif

#if __has_include(<tt-metalium/mesh/allocator.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/mesh/allocator.hpp>
#else
#include <tt-metalium/allocator.hpp>
#endif
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

#include "device/amm_hw.hpp"
#include "device/arg_tables.hpp"
#include "die_contour.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/tensor/py_to_tt_tensor.hpp"

namespace ttnn::experimental::automatmul {

namespace prim = ttnn::experimental::prim::automatmul;
using namespace tt::tt_metal;

namespace {
constexpr uint32_t NB = prim::hw::NUM_BANKS, SPB = prim::hw::STRIPS_PER_BANK;

prim::WeightDtype wdt(DataType d) {
    switch (d) {
        case DataType::BFLOAT16: return prim::WeightDtype::BF16;
        case DataType::BFLOAT8_B: return prim::WeightDtype::BF8;
        case DataType::BFLOAT4_B: return prim::WeightDtype::BF4;
        case DataType::FLOAT32: return prim::WeightDtype::FP32;  // NAT-4: a float32 weight read in place
        default:  // USE2: user input (std::invalid_argument -> ValueError)
            throw std::invalid_argument("automatmul: weight dtype must be bfloat16, bfloat8_b, bfloat4_b or float32");
    }
}

// _sharded_strips: bank b holds columns [b Wb, (b + 1) Wb), its 4 strips read row by row (row stride Wb tiles)
void sharded_strips(prim::WeightLayout& w, uint32_t Wb) {
    const auto widths = prim::hw::strip_widths(NB * Wb);
    w.strips.clear();
    uint32_t c0 = 0;
    for (uint32_t b = 0; b < NB; ++b) {
        for (uint32_t j = 0; j < SPB; ++j) {
            const uint32_t ww = widths[b][j];
            // (an uneven last shard (CMP, 2026-12-02): its strips stop at the weight's last tile column)
            w.strips.push_back(prim::Strip{b, j, c0 < w.Nt ? std::min(ww, w.Nt - c0) : 0, c0, c0 - b * Wb, Wb * w.tb});
            c0 += ww;
        }
    }
    w.kt8 = w.kr = 0;
}
// ttnn.from_torch's conversion (convert_python_tensor_to_tt_tensor): a sharded block-float tensor goes through a
// bfloat16 host buffer (compute_host_dtype), so the C++ prep must too to give the same bytes (r16: Tensor::from_vector
// from float32 rounded 10 % of the bf8 values differently)
Tensor upload(const std::vector<float>& host, uint32_t rows, DataType dtype, const MemoryConfig& mc,
              distributed::MeshDevice* device, uint32_t ndies = 1) {
    auto get = [&](DataType dt) -> HostBuffer {
        if (dt == DataType::BFLOAT16) {
            std::vector<bfloat16> v;
            v.reserve(host.size());
            for (float x : host) {
                v.emplace_back(x);  // tie-to-even, as torch's .to(torch.bfloat16)
            }
            return HostBuffer(std::move(v));
        }
        TT_FATAL(dt == DataType::FLOAT32, "automatmul: unexpected host dtype {}", dt);
        return HostBuffer(std::vector<float>(host));
    };
    if (ndies > 1) {  // per-die weights stacked on dim 0, sharded over the mesh (ttnn.ShardTensorToMesh(dim=0))
        const auto mapper = ttnn::distributed::shard_tensor_to_mesh_mapper(*device, 0);
        return ttnn::convert_python_tensor_to_tt_tensor(
            Shape({ndies, 1, rows, 32}), dtype, Layout::TILE, std::nullopt, mc, ttnn::PyDType::FLOAT32, get, device,
            std::nullopt, mapper.get());
    }
    return ttnn::convert_python_tensor_to_tt_tensor(
        Shape({1, 1, rows, 32}), dtype, Layout::TILE, std::nullopt, mc, ttnn::PyDType::FLOAT32, get, device,
        std::nullopt, nullptr);
}
}  // namespace

prim::WeightLayout strip_layout(uint32_t K, uint32_t N, DataType dtype, prim::Fidelity fid, bool pairs, uint32_t n_half) {
    if (K % 32 != 0) {  // USE2: user input (ValueError, not a TT_FATAL)
        throw std::invalid_argument("automatmul: the weight's K = " + std::to_string(K) +
                                    " must be a multiple of 32 (per device); pad it with zero rows");
    }
    prim::WeightLayout w;
    w.K = K;
    w.N = N;
    w.Kt = K / 32;
    w.Nt = (N + 31) / 32;
    w.wdtype = wdt(dtype);
    w.fidelity = fid;
    w.tb = prim::hw::tile_bytes(w.wdtype);
    w.pairs = pairs;
    w.n_half = n_half;
    if (pairs && N % 64 != 0) {  // USE2: user input
        throw std::invalid_argument("automatmul: a SwiGLU-paired weight needs N = 2 x whole tiles (gate and up widths "
                                    "padded to multiples of 32), got N = " + std::to_string(N));
    }
    const auto widths = pairs ? prim::hw::pair_widths(w.Nt) : prim::hw::strip_widths(w.Nt);
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> c0s;
    uint32_t c0 = 0;
    for (uint32_t j = 0; j < SPB; ++j) {
        for (uint32_t b = 0; b < NB; ++b) {
            c0s[{b, j}] = c0;
            c0 += widths[b][j];
        }
    }
    TT_FATAL(c0 == w.Nt, "automatmul: strips do not cover N");
    for (uint32_t b = 0; b < NB; ++b) {
        uint32_t off = 0;
        for (uint32_t j = 0; j < SPB; ++j) {
            const uint32_t ww = widths[b][j];
            w.strips.push_back(prim::Strip{b, j, ww, c0s[{b, j}], off, 0});
            off += ww * w.Kt;
        }
    }
    w.kt8 = w.kr = 0;  // k_order: natural
    return w;
}

std::vector<float> to_strips(const prim::WeightLayout& w, const std::vector<float>& wt) {
    if (wt.size() != size_t(w.K) * w.N) {  // USE2: user input (a host weight of another size)
        throw std::invalid_argument("automatmul: the weight data holds " + std::to_string(wt.size()) +
                                    " values, not K x N = " + std::to_string(w.K) + " x " + std::to_string(w.N));
    }
    std::array<uint32_t, NB> bank_tiles{};
    for (const auto& s : w.strips) {
        bank_tiles[s.bank] = std::max(bank_tiles[s.bank], s.off_tiles + s.w * w.Kt);
    }
    const uint32_t T = *std::max_element(bank_tiles.begin(), bank_tiles.end());
    std::vector<float> out(size_t(NB) * T * 32 * 32, 0.0f);
    // shard tile i of bank b = strip tile (k, c) row-major over the strip's [Kt, w] tiles; out is [NB T 32, 32]
    for (const auto& s : w.strips) {
        for (uint32_t k = 0; k < w.Kt; ++k) {
            for (uint32_t n = 0; n < s.w; ++n) {
                const size_t tile = size_t(s.bank) * T + s.off_tiles + size_t(k) * s.w + n;
                const uint32_t col0 = (s.c0 + n) * 32;
                for (uint32_t r = 0; r < 32; ++r) {
                    for (uint32_t c = 0; c < 32; ++c) {
                        const uint32_t col = col0 + c;
                        out[(tile * 32 + r) * 32 + c] = col < w.N ? wt[size_t(k * 32 + r) * w.N + col] : 0.0f;
                    }
                }
            }
        }
    }
    return out;
}

std::vector<float> pair_columns(const std::vector<float>& g, const std::vector<float>& u, uint32_t K, uint32_t n) {
    const uint32_t n32 = (n + 31) / 32 * 32;
    std::vector<float> out(size_t(K) * 2 * n32, 0.0f);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t t = 0; t < n32 / 32; ++t) {
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t col = t * 32 + c;
                out[size_t(k) * 2 * n32 + 2 * t * 32 + c] = col < n ? g[size_t(k) * n + col] : 0.0f;
                out[size_t(k) * 2 * n32 + (2 * t + 1) * 32 + c] = col < n ? u[size_t(k) * n + col] : 0.0f;
            }
        }
    }
    return out;
}

// HRV: the true physical NoC0 column of each logical column of the mesh's device at `coord`, from tt-metal's
// harvest-aware hop distances. HRV2 (DESIGN.md 2.53): no plan, price, placement or key reads it; the K5 / K6 / K7 guard
// (a hang-safety check, per die like the DRAM door tables) checks every die's columns, and it is a diagnostic
// (WeightLayout::die_phys_x). The rule: NoC0 runs east on Blackhole's 17-column torus, so the hops from logical (0, 0)
// to (x, 0) are (phys(x) - phys(0)) mod 17. Tensix columns are 1-7 and 10-16 (0 and 9: DRAM, 8: L2CPU / ARC), so the
// offsets fix phys(0) once every column must be a Tensix column and the columns ascend; when more than one phys(0)
// fits, the one whose west count equals tt-metal's east DRAM anchor (the logical x of its first east worker). Empty
// when the API is not available or no single answer exists.
static std::vector<int> probe_phys_x(
    distributed::MeshDevice* device, const distributed::MeshCoordinate& coord, uint32_t gx) {
    namespace ed = tt::tt_metal::experimental::Device;
    std::vector<int> d(gx, 0);
    try {
        for (uint32_t x = 1; x < gx; ++x) {
            d[x] = int(ed::get_worker_noc_hop_distance(device, coord, CoreCoord{0, 0}, CoreCoord{x, 0}, NOC::NOC_0));
        }
    } catch (const std::exception& e) {
        log_debug(tt::LogOp, "automatmul: no NoC hop distances on this device ({}): its columns not probed", e.what());
        return {};
    }
    auto tensix = [](int c) { return (c >= 1 && c <= 7) || (c >= 10 && c <= 16); };
    std::vector<std::vector<int>> fits;
    for (int p0 = 1; p0 <= 16; ++p0) {
        if (!tensix(p0)) {
            continue;
        }
        std::vector<int> px;
        bool ok = true;
        for (uint32_t x = 0; x < gx && ok; ++x) {
            const int c = (p0 + d[x]) % 17;
            ok = tensix(c) && (px.empty() || c > px.back());
            px.push_back(c);
        }
        if (ok) {
            fits.push_back(px);
        }
    }
    std::optional<uint32_t> east_anchor;  // (asked only to break a tie)
    if (fits.size() > 1) {
        try {
            const auto a = device->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0, coord);
            if (const auto it = a.find(4); it != a.end()) {
                east_anchor = uint32_t(it->second.x);
            }
        } catch (const std::exception&) {
        }
    }
    if (fits.size() > 1 && east_anchor) {
        std::vector<std::vector<int>> keep;
        for (const auto& px : fits) {
            if (uint32_t(std::count_if(px.begin(), px.end(), [](int c) { return c < 9; })) == *east_anchor) {
                keep.push_back(px);
            }
        }
        fits = keep;
    }
    if (fits.size() != 1) {
        log_debug(tt::LogOp, "automatmul: {} physical column layouts fit this die's NoC hop distances: its columns "
                  "not probed", fits.size());
        return {};
    }
    return fits[0];
}

void probe_geometry(distributed::MeshDevice* device, prim::WeightLayout& w) {
    w.clock = model_slot(device);  // CAL (DESIGN §2.57): the device's clock model (its plans are priced under it)
    const auto g = device->compute_with_storage_grid_size();
    w.gx = g.x;
    w.gy = g.y;
    w.num_devices = device->num_devices();
    w.co.clear();
    for (uint32_t y = 0; y < g.y; ++y) {
        for (uint32_t x = 0; x < g.x; ++x) {
            const auto v = device->worker_core_from_logical_core(CoreCoord{x, y});  // translated: NoC0 = NoC1
            w.co[{x, y}] = {uint32_t(v.x), uint32_t(v.y), uint32_t(v.x), uint32_t(v.y)};
        }
    }
    // HRV2 (DESIGN.md 2.53): planning does not depend on the die's harvest. The planner prices and places on the column
    // model (hw::model_columns), the same on every die; the readers' rows are tt-metal's (the die's DRAM view), their
    // columns fixed: a west bank's (tt-metal anchor x 0) from x 0, an east bank's from hw::model_east_anchor (7), east of
    // the DRAM column on every die. The dies' own columns are probed for the broadcast guard and as a diagnostic.
    w.readers.clear();
    const auto anchors = device->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0);
    const uint32_t east_model = prim::hw::model_east_anchor(g.x);
    for (uint32_t b = 0; b < anchors.size(); ++b) {
        const auto& a = anchors[b];
        const uint32_t x0 = a.x == 0 ? 0 : east_model;
        TT_FATAL(x0 + SPB <= g.x, "automatmul: bank {} reader column x={} leaves too few columns east", b, x0);
        for (uint32_t j = 0; j < SPB; ++j) {
            w.readers.push_back({x0 + j, uint32_t(a.y), b, j});
        }
        if (b < w.bank_row.size()) {
            w.bank_row[b] = int32_t(a.y);
        }
    }
    w.phys_x = prim::hw::model_columns(g.x);
    // every die's true physical columns, distinct, the first device's first (the broadcast guard's and a diagnostic)
    w.die_phys_x.clear();
    for (const auto& c : distributed::MeshCoordinateRange(device->shape())) {
        auto px = probe_phys_x(device, c, g.x);
        if (!px.empty() && std::find(w.die_phys_x.begin(), w.die_phys_x.end(), px) == w.die_phys_x.end()) {
            w.die_phys_x.push_back(std::move(px));
        }
    }
}

std::pair<Tensor, LayoutPtr> prepare_weight(
    distributed::MeshDevice* device, const std::vector<float>& wt, uint32_t K, uint32_t N, DataType dtype,
    prim::Fidelity fid) {
    auto w = std::make_shared<prim::WeightLayout>(strip_layout(K, N, dtype, fid));
    new_device(device);  // the die's contour and the table store while L1 is (normally) empty: top of L1
    const auto host = to_strips(*w, wt);
    const uint32_t rows = host.size() / 32, T = rows / (NB * 32);
    const CoreRangeSet grid(CoreRange(CoreCoord{0, 0}, CoreCoord{NB - 1, 0}));
    const MemoryConfig mc(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::DRAM,
                          ShardSpec(grid, {T * 32, 32}, ShardOrientation::ROW_MAJOR));
    Tensor W = upload(host, rows, dtype, mc, device);
    probe_geometry(device, *w);
    return {W, w};
}

std::pair<Tensor, LayoutPtr> prepare_swiglu_weight(
    distributed::MeshDevice* device, const std::vector<float>& gate, const std::vector<float>& up, uint32_t K,
    uint32_t n, DataType dtype, prim::Fidelity fid) {
    const auto wt = pair_columns(gate, up, K, n);
    const uint32_t N = 2 * ((n + 31) / 32 * 32);
    auto w = std::make_shared<prim::WeightLayout>(strip_layout(K, N, dtype, fid, true, n));
    new_device(device);
    const auto host = to_strips(*w, wt);
    const uint32_t rows = host.size() / 32, T = rows / (NB * 32);
    const CoreRangeSet grid(CoreRange(CoreCoord{0, 0}, CoreCoord{NB - 1, 0}));
    const MemoryConfig mc(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::DRAM,
                          ShardSpec(grid, {T * 32, 32}, ShardOrientation::ROW_MAJOR));
    Tensor W = upload(host, rows, dtype, mc, device);
    probe_geometry(device, *w);
    return {W, w};
}

// NAT6: tt-metal's DRAM-sharded weight layout the strip programs read in place: WIDTH_SHARDED over the 8 banks in
// order, shard [K, Wb 32] covering N, whose strips take at most two widths (bands_program.cpp)
bool dram_strips_layout(const MemoryConfig& mc, uint32_t K, uint32_t N, uint32_t Np) {
    if (mc.memory_layout() != TensorMemoryLayout::WIDTH_SHARDED || !mc.shard_spec().has_value()) {
        return false;
    }
    const auto& ss = *mc.shard_spec();
    const auto bb = ss.grid.bounding_box();
    const uint32_t shard_w = ss.shape[1];
    if (!(ss.grid.num_cores() == NB && ss.orientation == ShardOrientation::ROW_MAJOR && bb.start_coord.x == 0 &&
          bb.start_coord.y == 0 && bb.end_coord.x == NB - 1 && bb.end_coord.y == 0 && shard_w % 32 == 0 &&
          ss.shape[0] == K && shard_w * NB >= Np)) {
        return false;
    }
    prim::WeightLayout probe;
    probe.Nt = (N + 31) / 32;
    sharded_strips(probe, shard_w / 32);
    std::set<uint32_t> widths;
    for (const auto& st : probe.strips) {
        if (st.w) {
            widths.insert(st.w);
        }
    }
    return widths.size() <= 2;
}

LayoutPtr wrap_weight(const Tensor& t, prim::Fidelity fid, bool transposed, bool sparse, bool natural) {
    auto w = std::make_shared<prim::WeightLayout>();
    const auto mc = t.memory_config();
    auto refuse = [](const std::string& m) { throw std::invalid_argument("automatmul: " + m); };
    // NAT-4: a weight in L1 (interleaved or sharded, as tt-metal's matmul takes it) is read in place tile by tile
    const bool in_l1 = mc.buffer_type() == BufferType::L1;
    const auto tl = t.tensor_spec().tile();
    // NAT8 (NAT6-2, DESIGN §2.73): 32x16 tiles (ttnn.Tile((32, 16))) as tt-metal's matmul takes them (exabox 291640:
    // PCC 0.99997, output in [32, 16] tiles)
    const bool t16 = t.layout() == Layout::TILE && tl.get_height() == 32 && tl.get_width() == 16;
    if (t.layout() != Layout::TILE || tl.get_height() != 32 || (tl.get_width() != 32 && !t16)) {  // FIX-6
        refuse("weight must be bfloat16 / bfloat8_b / bfloat4_b / float32 in TILE layout with 32x32 or 32x16 tiles");
    }
    // NWT R2: 32x32 tiles stored transposed (transpose_tile=True) are read as stored and transposed in the unpacker, as
    // tt-metal's 2D / 1D / reuse / DRAM-sharded programs read them (IN1_TRANSPOSE_TILE). The tile constructor sets both
    // flags together; one without the other is no tile tt-metal's matmul reads.
    if (tl.get_transpose_within_face() != tl.get_transpose_of_faces()) {
        refuse("weight tiles with only one of transpose_within_face / transpose_of_faces are not supported");
    }
    w->ttr = tl.get_transpose_within_face();
    const auto& ls = t.logical_shape();
    uint32_t batch = 1;  // NAT round 3: [..., B, K, N] -> B independent [K, N] matrices (the batched mode)
    for (size_t i = 0; i + 2 < ls.rank(); ++i) {
        batch *= ls[i];
    }
    // SPM7-T16 (DESIGN §2.79): sparse_matmul's experts [..., E, K, N] in 32x16 tiles take the batched path below (read
    // tile by tile through their TensorAccessor by the sparse program, as the 32x32 experts), with tw 16
    const bool t16_experts = t16 && sparse && batch > 1;
    if (t16 && !t16_experts) {
        // NAT8 (DESIGN §2.73): a weight in 32x16 tiles is Nt = N / 16 pages of 32x16 tiles, read tile by tile through
        // its TensorAccessor (il; any DRAM layout, L1 interleaved / WIDTH / BLOCK_SHARDED, as the 32x32 il weights) by the
        // 1D / 2D programs, whose in1 / output / partials CBs carry 32x16 tiles (matmul_block: the LLK's in1 32x16 MOP, 8
        // MVMULs per tile pair); the output is in [th, 16] tiles, as tt-metal's get_output_tile. Not taken (DESIGN
        // §2.73): transposed tiles and transpose_b (the BH LLK has no transposed in1 32x16 MOP: llk_math_matmul.h
        // asserts "Transpose with input 1 dimensions 32x16 not supported") and batched weights (the batched program's
        // 32x32 tiles). sparse_matmul's experts: below (SPM7-T16)
        if (w->ttr || transposed) {
            refuse("a weight in 32x16 tiles is read in place untransposed only (no transpose_b, no transposed tiles: "
                   "Blackhole's matmul has no transposed 32x16 in1 tile)");
        }
        if (batch > 1) {
            refuse("a batched weight in 32x16 tiles is not supported; use 32x32 tiles");
        }
        if (in_l1 && mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
            refuse("an L1 HEIGHT_SHARDED weight is not supported (tt-metal refuses it too); use L1 interleaved, WIDTH or "
                   "BLOCK_SHARDED");
        }
        new_device(t.device());
        const auto& ps16 = t.padded_shape();
        if (ps16[-2] % 32 || ps16[-1] % 16) {
            refuse("a weight in 32x16 tiles needs whole tiles");
        }
        w->K = ps16[-2];
        w->N = ls[-1];
        w->Kt = w->K / 32;
        w->wdtype = wdt(t.dtype());
        w->fidelity = fid;
        w->tw = 16;
        w->tb = prim::hw::tile_bytes(w->wdtype, 16);
        w->Nt = ps16[-1] / 16;
        w->il = true;
        w->out_perm = 0;
        w->dsh = !in_l1 && mc.memory_layout() != TensorMemoryLayout::INTERLEAVED;
        if (in_l1) {
            w->l1_banks = mc.memory_layout() == TensorMemoryLayout::INTERLEAVED
                              ? t.device()->allocator()->get_num_banks(BufferType::L1)
                              : (mc.shard_spec().has_value() ? mc.shard_spec()->grid.num_cores() : 1u);
            if (mc.memory_layout() != TensorMemoryLayout::INTERLEAVED && mc.shard_spec().has_value()) {
                w->l1_shr = (mc.shard_spec()->shape[0] + 31) / 32;  // the shard's tile rows / columns (bank map)
                w->l1_shc = (mc.shard_spec()->shape[1] + 15) / 16;
            }
        }
        probe_geometry(t.device(), *w);
        return w;
    }
    // NAT round 3 / NWT R3: a batched weight is read in place (the batched mode, tile by tile through its
    // TensorAccessor) when DRAM interleaved / HEIGHT_SHARDED by batch, or (NWT R3: runtime operands such as attention's
    // or a GDN recurrence's state, tt-metal's reuse config) L1 interleaved / HEIGHT or BLOCK_SHARDED with whole
    // batches per shard (shard width N, shard height a multiple of K: matmul_device_operation.cpp:2205-2236)
    // NWT-3 / PV (DESIGN 2.43): batched weights in L1, interleaved or sharded by batch (P V's V, HEIGHT / BLOCK_SHARDED),
    // run natively (PV lifted the batch-sharded refusal: the NoCs swapped, P V 0.97x tt-metal's reuse program)
    // NAT6 (F15 / F16): a batched DRAM weight in any other sharded layout (WIDTH_SHARDED, ND, HEIGHT_SHARDED without
    // whole batches per bank) is read the same way, tile by tile through its TensorAccessor (the batched mode's reader;
    // the accessor addresses any distribution), as tt-metal's 2D / reuse programs read it
    if (batch > 1 && mc.memory_layout() != TensorMemoryLayout::INTERLEAVED &&
        mc.memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED && !(!in_l1 && !sparse) &&
        !(in_l1 && (sparse || mc.memory_layout() == TensorMemoryLayout::BLOCK_SHARDED))) {
        refuse("a batched weight [..., B, K, N] is read in place when interleaved (DRAM or L1), DRAM HEIGHT_SHARDED by "
               "batch (or any DRAM-sharded layout), or L1 HEIGHT / BLOCK_SHARDED with whole batches per shard");
    }
    if (t16_experts && (w->ttr || transposed)) {  // SPM7-T16: as NAT8 (no transposed in1 32x16 MOP on Blackhole)
        refuse("sparse_matmul's experts in 32x16 tiles are read untransposed only (no transposed tiles: Blackhole's "
               "matmul has no transposed 32x16 in1 tile)");
    }
    // SPM7-T16: the tile width (16: Nt counts 32x16 pages, tb their DRAM-aligned bytes, the shards' tile columns)
    const uint32_t tw = t16_experts ? 16u : 32u;
    new_device(t.device());  // (_raw_weight: the die's contour on first sight)
    const auto& ps = t.padded_shape();
    // transposed: the tensor is [N, K] (transpose_b, read in place with swapped tile indices and transposed tiles)
    const uint32_t K = transposed ? ps[-1] : ps[-2], Np = transposed ? ps[-2] : ps[-1];
    w->K = K;
    w->N = t.logical_shape()[transposed ? -2 : -1];
    w->Kt = K / 32;
    w->wdtype = wdt(t.dtype());
    w->fidelity = fid;
    w->tb = tw == 32 ? prim::hw::tile_bytes(w->wdtype) : prim::hw::tile_bytes(w->wdtype, tw);
    w->tw = tw;
    // NAT-4 (round 4b): a float32 weight in DRAM is read like any DRAM weight (strips where its layout is one: interleaved
    // with ceil(N/32) % 8 == 0, or tt-metal's own DRAM-sharded layout, which tt-metal's DRAM-sharded program reads at
    // 0.83 of automatmul's tile-by-tile time on BH Galaxy, w32ds_m32); any other float32 layout tile by tile
    const bool fp32 = w->wdtype == prim::WeightDtype::FP32;
    bool fp32_tiles = false;
    if (fp32 && !in_l1 && batch == 1 && mc.memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        fp32_tiles = true;
        if (mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED && mc.shard_spec().has_value() && !transposed) {
            const auto& ss = *mc.shard_spec();
            const auto bb = ss.grid.bounding_box();
            const uint32_t sw = ss.shape[1];
            fp32_tiles = !(ss.grid.num_cores() == NB && ss.orientation == ShardOrientation::ROW_MAJOR &&
                           bb.start_coord.x == 0 && bb.start_coord.y == 0 && bb.end_coord.x == NB - 1 &&
                           bb.end_coord.y == 0 && sw % 32 == 0 && ss.shape[0] == K && sw * NB >= Np &&
                           ps[-2] % 32 == 0 && ps[-1] % 32 == 0);
        }
    }
    // NAT6 (F15 / F16): a single DRAM-sharded weight the strip programs do not read in place (an ND shard spec, HEIGHT
    // or BLOCK_SHARDED, WIDTH_SHARDED other than tt-metal's 8 in-order banks, a partial last shard leaving three strip
    // widths, an [N, K] weight under transpose_b) is read tile by tile through its TensorAccessor by 1D / 2D, as
    // tt-metal's 2D program reads an ND-sharded B (no conversion; was refused). WeightLayout::dsh: its pages are not
    // interleaved (no K-strip read, AMM_IN1_TRB8)
    const bool dram_tiles = !in_l1 && batch == 1 && !fp32_tiles && mc.memory_layout() != TensorMemoryLayout::INTERLEAVED &&
                            (transposed || !dram_strips_layout(mc, K, w->N, Np));
    if (batch == 1 && (in_l1 || fp32_tiles || dram_tiles)) {
        // NAT-4: an L1 weight (interleaved or sharded) and a float32 weight are read tile by tile through the weight's
        // TensorAccessor (1D / 2D; [N, K] with transpose_b as the DRAM-interleaved one), as tt-metal's 1D / 2D read
        // them. An interleaved L1 weight's pages rotate over the L1 banks (their serving is priced, l1_banks).
        if (ps[-2] % 32 || ps[-1] % 32) {
            refuse("a weight read tile by tile needs whole tiles");
        }
        if (transposed && in_l1 && mc.memory_layout() != TensorMemoryLayout::INTERLEAVED) {
            refuse("transpose_b reads an interleaved or DRAM-sharded [N, K] weight in place; convert this L1-sharded "
                   "one with ttnn.experimental.automatmul.prepare_weight(device, w, transpose_b=True)");
        }
        if (in_l1 && mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
            // tt-metal refuses an L1 height-sharded weight in every program config on Blackhole (NAT-4 sweep,
            // matmul_device_operation.cpp:2556 "input B in L1 must be WIDTH_SHARDED"), and the tile-by-tile read of
            // one returned wrong data here (BH Galaxy, PCC 0.02): refused
            refuse("an L1 HEIGHT_SHARDED weight is not supported (tt-metal refuses it too); use L1 interleaved, WIDTH or "
                   "BLOCK_SHARDED, or ttnn.experimental.automatmul.prepare_weight(device, w)");
        }
        w->Nt = Np / 32;
        w->il = true;
        w->trb = transposed;
        w->out_perm = 0;
        w->dsh = dram_tiles;  // NAT6
        if (in_l1) {
            w->l1_banks = mc.memory_layout() == TensorMemoryLayout::INTERLEAVED
                              ? t.device()->allocator()->get_num_banks(BufferType::L1)
                              : (mc.shard_spec().has_value() ? mc.shard_spec()->grid.num_cores() : 1u);
            if (mc.memory_layout() != TensorMemoryLayout::INTERLEAVED && mc.shard_spec().has_value()) {
                w->l1_shr = (mc.shard_spec()->shape[0] + 31) / 32;  // the shard's tile rows / columns (bank map)
                w->l1_shc = (mc.shard_spec()->shape[1] + 31) / 32;
            }
        }
        probe_geometry(t.device(), *w);
        return w;
    }
    if (transposed && mc.memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        refuse("transpose_b reads a DRAM-interleaved [N, K] weight in place; convert this one with "
               "ttnn.experimental.automatmul.prepare_weight(device, w, transpose_b=True)");
    }
    if (batch > 1) {  // NAT round 3: read tile by tile through the TensorAccessor (interleaved or height-sharded pages)
        if (ps[-2] % 32 || ps[-1] % tw) {
            refuse("a batched weight needs whole tiles");
        }
        w->Nt = Np / tw;  // (SPM7-T16: 32x16 pages for tw 16)
        w->il = true;
        w->trb = transposed;
        w->batch = batch;
        if (in_l1) {  // NWT R3: its L1 banks serve the reads (plan_batched prices them, kw.l1b)
            if (mc.memory_layout() == TensorMemoryLayout::INTERLEAVED) {
                w->l1_banks = t.device()->allocator()->get_num_banks(BufferType::L1);
                w->l1_il = true;
            } else if (sparse) {
                // SPM2: sparse_matmul's experts L1-sharded in any layout: read tile by tile through the accessor (the
                // in1 reader-writer, as tt-metal's); its shard cores serve the tiles (plan_sparse: the busiest one)
                if (transposed || (!mc.shard_spec().has_value() && !mc.nd_shard_spec().has_value())) {
                    refuse("sparse_matmul's L1-sharded experts need a shard spec (and no transpose_b)");
                }
                if (mc.shard_spec().has_value()) {
                    const auto& ss = *mc.shard_spec();
                    w->l1_banks = ss.grid.num_cores();
                    w->l1_shr = (ss.shape[0] + 31) / 32;
                    w->l1_shc = (ss.shape[1] + tw - 1) / tw;
                } else {
                    // SPM4 (F20): an ND shard spec only (no 2D equivalent, e.g. [1, 2, K / 2, N]): the accessor reads it
                    // tile by tile as any sharded layout; for the price (plan_sparse's busiest shard core) the shard's
                    // tile rows of one expert (its K extent, or its experts' whole K rows when it spans K) and columns
                    const auto& nd = *mc.nd_shard_spec();
                    const auto& sd = nd.shard_shape;
                    const uint32_t sr = sd.rank();
                    const uint32_t d_n = sd[-1], d_k = sr >= 2 ? sd[-2] : 1u, d_e = sr >= 3 ? sd[-3] : 1u;
                    const uint32_t Kt = (ps[-2] + 31) / 32;
                    w->l1_banks = nd.grid.num_cores();
                    w->l1_shr = d_k >= ps[-2] ? d_e * Kt : (d_k + 31) / 32;
                    w->l1_shc = (d_n + tw - 1) / tw;
                }
            } else {
                const auto& ss = *mc.shard_spec();
                if (transposed || ss.shape[1] < Np || ss.shape[0] % K) {
                    refuse("a batched L1-sharded weight needs whole batches per shard (shard width N, shard height a "
                           "multiple of K), as tt-metal's reuse config; transpose_b needs it interleaved");
                }
                w->l1_banks = std::min<uint32_t>(ss.grid.num_cores(), (batch + ss.shape[0] / K - 1) / (ss.shape[0] / K));
                // NWT-3: one shard column (shard width = the padded N) and every shard full: the shards in order
                if (ss.shape[1] == Np && batch % (ss.shape[0] / K) == 0 &&
                    batch / (ss.shape[0] / K) <= ss.grid.num_cores()) {
                    w->l1_bps = ss.shape[0] / K;
                    const auto cores = corerange_to_cores(ss.grid, batch / w->l1_bps,
                                                          ss.orientation == ShardOrientation::ROW_MAJOR);
                    for (const auto& c : cores) {
                        w->l1_shard_cores.emplace_back(uint32_t(c.x), uint32_t(c.y));
                    }
                }
            }
            w->out_perm = 0;
            probe_geometry(t.device(), *w);
            // NWT-3: the die's L1 bank map (link loads, plan_batched). PV: for a batch-sharded weight too: the
            // activation and the output are L1-interleaved over the same banks (P V's P rows, 286127)
            if (w->ox == 0 && w->oy == 0) {
                const uint32_t nl1 = t.device()->allocator()->get_num_banks(BufferType::L1);
                for (uint32_t b = 0; b < nl1; ++b) {
                    const auto c = t.device()->allocator()->get_logical_core_from_bank_id(b);
                    w->l1_bank_core.push_back(uint16_t(c.y * w->gx + c.x));
                }
            }
            return w;
        }
        if (mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED && mc.shard_spec().has_value() &&
            mc.shard_spec()->shape[0] % K == 0 && mc.shard_spec()->shape[1] >= Np) {
            w->bpb = mc.shard_spec()->shape[0] / K;  // NAT-14: batches per bank
        } else if (mc.memory_layout() != TensorMemoryLayout::INTERLEAVED) {
            w->dsh = true;  // NAT6: any other DRAM-sharded layout, through the accessor (priced as interleaved: §4)
        }
        w->out_perm = 0;
        probe_geometry(t.device(), *w);
        return w;
    }
    if (mc.memory_layout() == TensorMemoryLayout::INTERLEAVED && (transposed || natural || (Np / 32) % NB != 0)) {
        // NAT: read tile by tile through the TensorAccessor (1D / 2D), natural column order, no strips (GCL4 F22:
        // natural: always, for SwiGLU tile pairs; the strips' bank-major columns c = b Wb + j split every pair)
        w->Nt = Np / 32;
        w->il = true;
        w->trb = transposed;
        w->out_perm = 0;
        probe_geometry(t.device(), *w);
        return w;
    }
    if (mc.memory_layout() == TensorMemoryLayout::INTERLEAVED) {
        const uint32_t Nt = Np / 32;
        w->Nt = Nt;
        sharded_strips(*w, Nt / NB);
        w->out_perm = Nt / NB;
    } else {
        // tt-metal's DRAM-sharded weight: WIDTH_SHARDED over the 8 banks in order, shard [K, Wb 32]. An uneven last shard
        // (8 Wb 32 > N, Llama-70B BH: N = 3584 as 8 x 480) is the same bank layout: tt-metal keeps every shard [Kt, Wb]
        // tiles row-major with holes past N (buffer.cpp generate_buffer_page_mapping); strips past N are not computed
        // and the output writers stop at Nt (ISR, _pyref _wrap_dram_sharded). Anything else: ValueError naming
        // prepare_weight (DESIGN 2.22; it was a TT_FATAL before IO).
        const std::string fix = "; convert it once with ttnn.experimental.automatmul.prepare_weight(device, w)";
        if (mc.memory_layout() != TensorMemoryLayout::WIDTH_SHARDED || !mc.shard_spec().has_value()) {
            refuse("a DRAM-sharded weight is read in place only when WIDTH_SHARDED with a shard spec (tt-metal's "
                   "DRAM-sharded weight)" + fix);
        }
        const auto& ss = *mc.shard_spec();
        const uint32_t shard_w = ss.shape[1];
        bool banks_in_order = ss.grid.num_cores() == NB && ss.orientation == ShardOrientation::ROW_MAJOR;
        if (banks_in_order) {
            const auto bb = ss.grid.bounding_box();
            banks_in_order = bb.start_coord.x == 0 && bb.start_coord.y == 0 && bb.end_coord.x == NB - 1 &&
                             bb.end_coord.y == 0;
        }
        if (!banks_in_order || shard_w % 32 != 0 || ss.shape[0] != K || shard_w * NB < Np) {
            refuse("a DRAM WIDTH_SHARDED weight is read in place only as 8 shards [K, Wb x 32] over banks 0..7 in "
                   "order covering N; got shard [" + std::to_string(ss.shape[0]) + ", " +
                   std::to_string(shard_w) + "] on " + std::to_string(ss.grid.num_cores()) + " banks for [" +
                   std::to_string(K) + ", " + std::to_string(Np) + "]" + fix);
        }
        w->Nt = (w->N + 31) / 32;
        sharded_strips(*w, shard_w / 32);
        std::set<uint32_t> widths;  // the BANDS programs serve strips of at most two widths (bands_program.cpp)
        for (const auto& st : w->strips) {
            if (st.w) {
                widths.insert(st.w);
            }
        }
        if (widths.size() > 2 && fp32) {  // NAT-4: a float32 weight with three strip widths: tile by tile instead
            w->strips.clear();
            w->Nt = Np / 32;
            w->il = true;
            w->trb = false;
            w->out_perm = 0;
            probe_geometry(t.device(), *w);
            return w;
        }
        if (widths.size() > 2) {
            refuse("this DRAM-sharded weight's partial last shard (" + std::to_string(Np / 32 - (NB - 1) * (shard_w / 32)) +
                   " of " + std::to_string(shard_w / 32) + " tiles) leaves strips of three widths, which the programs "
                   "do not read in place" + fix);
        }
    }
    probe_geometry(t.device(), *w);
    return w;
}

std::pair<Tensor, LayoutPtr> prepare_weight_dies(
    distributed::MeshDevice* device, const std::vector<std::vector<float>>& per_die, uint32_t K, uint32_t N,
    DataType dtype, prim::Fidelity fid, bool pairs, uint32_t n_half) {
    const uint32_t nd = device->num_devices();
    if (per_die.size() != nd) {  // USE2: user input
        throw std::invalid_argument("automatmul: need one weight per device of the mesh (" + std::to_string(nd) +
                                    "), got " + std::to_string(per_die.size()));
    }
    auto w = std::make_shared<prim::WeightLayout>(strip_layout(K, N, dtype, fid, pairs, n_half));
    new_device(device);
    std::vector<float> host;
    uint32_t rows = 0;
    for (const auto& wt : per_die) {
        const auto h = to_strips(*w, wt);
        rows = h.size() / 32;
        host.insert(host.end(), h.begin(), h.end());
    }
    const uint32_t T = rows / (NB * 32);
    const CoreRangeSet grid(CoreRange(CoreCoord{0, 0}, CoreCoord{NB - 1, 0}));
    const MemoryConfig mc(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::DRAM,
                          ShardSpec(grid, {T * 32, 32}, ShardOrientation::ROW_MAJOR));
    Tensor W = nd > 1 ? upload(host, rows, dtype, mc, device, nd) : upload(host, rows, dtype, mc, device);
    probe_geometry(device, *w);
    return {W, w};
}

}  // namespace ttnn::experimental::automatmul
