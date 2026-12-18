// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// CAL (DESIGN §2.57, §4 NPY-1 / ISR-7c): amm.calibrate(device), the C++ port of the removed _clockcal.calibrate_clock.
// It measures the device's TDP contour (AICLK against busy core-cycles per second, per precision) with automatmul's own
// L1-resident 2D compute probe (kernels clk_feed / clk_drain / clk_mm2d: operands resident in L1, randn inputs, sub 1x4,
// pcm 4 x pcn 8 x ibw 8 x 8 K blocks) on 16 / 32 / 55 / 66 / 77 / 88 / 99 / 110 / 120 cores, telemetry-free: AICLK =
// the RISC-V wall-clock cycles between a short and a long run over the host time between them (QB2 0.15 / 0.3 s, a
// Galaxy chip 1 / 2 s from equal starts: §1.8, §2.21). It writes the mesh's cache record (~/.cache/automatmul or
// AMM_CACHE_DIR, keyed by the dies' chip ids, with the firmware bundle and the lowest TDP cap) and installs the
// contour for this device only. Opt-in: nothing calls it on its own. Run it with the device otherwise idle.
// On a mesh the program runs on every die at once and the host time is the slowest die's, so the mesh is measured as
// one unit (its slowest die), as the planner prices it.

#include "calibrate.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

#include <unistd.h>

#include <nlohmann/json.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#if __has_include(<tt-metalium/mesh/mesh_device.hpp>)
#include <tt-metalium/mesh/mesh_device.hpp>
#else
#include <tt-metalium/mesh_device.hpp>
#endif
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "die_contour.hpp"
#include "device/model/clock.hpp"
#include "ttnn/distributed/api.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/generic/generic_op.hpp"
#include "ttnn/tensor/py_to_tt_tensor.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::experimental::automatmul {

namespace clk = ttnn::experimental::prim::automatmul::clk;
using namespace tt::tt_metal;

// CAL: a named namespace (unity builds put this file in one translation unit with others: NB, upload, ...)
namespace cal_detail {
// the probe's blocking (_clockcal._Probe): one output block of pcm x pcn tiles per core, K = ibw x nb tiles, 1x4 subblocks
constexpr uint32_t PCM = 4, PCN = 8, IBW = 8, NB = 8, SH = 1, SW = 4, NS = 2;
constexpr uint32_t KT = IBW * NB, ABLK = PCM * IBW, WBLK = IBW * PCN, NOUT = PCM * PCN;
constexpr uint32_t PAIRS = PCM * PCN * IBW * NB;  // tile pairs per pass
constexpr double SETTLE_S = 0.3;                  // GLX: idle before each timed run (equal starts)

uint32_t tile_bytes(const std::string& dt) { return dt == "bf16" ? 2048 : (dt == "bf8" ? 1088 : 576); }
DataType dtype_of(const std::string& dt) {
    return dt == "bf16" ? DataType::BFLOAT16 : (dt == "bf8" ? DataType::BFLOAT8_B : DataType::BFLOAT4_B);
}
tt::DataFormat format_of(const std::string& dt) {
    return dt == "bf16" ? tt::DataFormat::Float16_b : (dt == "bf8" ? tt::DataFormat::Bfp8_b : tt::DataFormat::Bfp4_b);
}
MathFidelity fidelity_of(const std::string& f) {
    if (f == "LoFi") {
        return MathFidelity::LoFi;
    }
    if (f == "HiFi2") {
        return MathFidelity::HiFi2;
    }
    if (f == "HiFi3") {
        return MathFidelity::HiFi3;
    }
    if (f == "HiFi4") {
        return MathFidelity::HiFi4;
    }
    throw std::invalid_argument("automatmul.calibrate: unknown math fidelity " + f);
}

// the probe's core counts and their rectangles (_clockcal._GRIDS); 16 and 120 only on grids wider than 11 columns
const std::map<int, std::pair<uint32_t, uint32_t>>& grids() {
    static const std::map<int, std::pair<uint32_t, uint32_t>> g{{16, {8, 2}},  {32, {8, 4}},  {55, {11, 5}},
                                                                 {66, {11, 6}}, {77, {11, 7}}, {88, {11, 8}},
                                                                 {99, {11, 9}}, {110, {11, 10}}, {120, {12, 10}}};
    return g;
}

// CAL-1 (DESIGN §2.57 item 5): a role probe (CalibrateOptions::role): the feed's extra activity per K block (kernel
// clk_feed_role.cpp: ROLE 1 DRAM tile pages, 2 DRAM strips, 3 / 4 NoC L1 reads near / far, 5 duty), the SFPU epilogue
// (clk_mm2d_sfpu.cpp) or the activation CB's format
struct Role {
    uint32_t kind = 0, xb = 0, rb = 2048, dcyc = 0;
    uint32_t ibw = 0;          // CAL2 "blk:<ibw>": the K block's width (0: IBW); the same K (KT tiles), nb = KT / ibw
    int sfpu = -1;            // 0: the last K block, 1: every K block
    std::string in0 = "bf16";  // the activation CB's format
    // TINY4 "mm:<th>:<sh>x<sw>": the contour kernel on th-row activation tiles (8 / 16 / 32; tt-metal's tiny tiles: the
    // activation, output and partials CBs hold th x 32 tiles, matmul_block, no mm_fast.h row loop below 32 rows) with an
    // sh x sw output subblock (sh | PCM, sw | PCN): the same pairs per pass at another FPU duty
    uint32_t th = 32, sh = SH, sw = SW;
};
Role parse_role(const std::string& r) {
    Role o;
    if (r.empty()) {
        return o;
    }
    const auto c = r.find(':');
    const std::string k = r.substr(0, c), v = c == std::string::npos ? "" : r.substr(c + 1);
    auto num = [&]() -> uint32_t {
        try {
            const long x = std::stol(v);
            if (x > 0 && x <= (1L << 24)) {
                return uint32_t(x);
            }
        } catch (const std::exception&) {
        }
        throw std::invalid_argument("automatmul.calibrate: role " + r + " needs a positive count");
    };
    const std::map<std::string, uint32_t> kinds{{"dram_tile", 1}, {"dram_strip", 2}, {"noc_near", 3}, {"noc_far", 4}};
    if (auto it = kinds.find(k); it != kinds.end()) {
        o.kind = it->second;
        o.xb = num();
        // reads <= 16 KB per command (K17): tile pages 2 KB, strips a bank's 16 KB, NoC 8 KB
        o.rb = o.kind == 1 ? 2048u : (o.kind == 2 ? std::min<uint32_t>(16384, o.xb) : std::min<uint32_t>(8192, o.xb));
        if (o.xb % o.rb != 0) {
            throw std::invalid_argument("automatmul.calibrate: role " + r + ": bytes must be a multiple of " +
                                        std::to_string(o.rb));
        }
    } else if (k == "duty") {
        o.kind = 5;
        o.dcyc = num();
    } else if (k == "sfpu_last" || k == "sfpu_all") {
        o.sfpu = k == "sfpu_all" ? 1 : 0;
    } else if (k == "blk") {  // CAL2: the contour kernel at another K block width, the same FPU work per pass
        o.ibw = num();
        if (o.ibw != 2 && o.ibw != 4 && o.ibw != 8 && o.ibw != 16) {
            throw std::invalid_argument("automatmul.calibrate: role " + r + ": ibw must be 2, 4, 8 or 16");
        }
    } else if (k == "mm") {  // TINY4: "mm:<th>:<sh>x<sw>"
        const auto c2 = v.find(':'), x = v.find('x');
        try {
            if (c2 == std::string::npos || x == std::string::npos || x < c2) {
                throw std::invalid_argument("");
            }
            o.th = uint32_t(std::stoul(v.substr(0, c2)));
            o.sh = uint32_t(std::stoul(v.substr(c2 + 1, x - c2 - 1)));
            o.sw = uint32_t(std::stoul(v.substr(x + 1)));
        } catch (const std::exception&) {
            throw std::invalid_argument("automatmul.calibrate: role " + r + " must be mm:<th>:<sh>x<sw>");
        }
        if ((o.th != 8 && o.th != 16 && o.th != 32) || o.sh == 0 || o.sw == 0 || PCM % o.sh != 0 || PCN % o.sw != 0 ||
            o.sh * o.sw > 8) {
            throw std::invalid_argument("automatmul.calibrate: role " + r + ": th 8 / 16 / 32, sh | " +
                                        std::to_string(PCM) + ", sw | " + std::to_string(PCN) + ", sh x sw <= 8");
        }
    } else if (k == "in0" && (v == "fp32" || v == "bf8" || v == "bf4" || v == "bf16")) {
        o.in0 = v;
    } else {
        throw std::invalid_argument("automatmul.calibrate: unknown role " + r);
    }
    return o;
}
uint32_t in0_page(const std::string& dt) { return dt == "fp32" ? 4096 : tile_bytes(dt); }
// TINY4: a th-row activation page (role "mm": bf16 only, th x 32 x 2 bytes; 32 rows: in0_page)
uint32_t in0_page(const std::string& dt, uint32_t th) { return th == 32 ? in0_page(dt) : th * 64; }
DataType in0_dtype(const std::string& dt) { return dt == "fp32" ? DataType::FLOAT32 : dtype_of(dt); }
tt::DataFormat in0_format(const std::string& dt) { return dt == "fp32" ? tt::DataFormat::Float32 : format_of(dt); }

// a host float vector -> a [1, 1, 32, n x 32] TILE tensor in DRAM on every die (replicated; weight_prep's upload path:
// through a bfloat16 host buffer, as ttnn.from_torch)
Tensor upload(const std::vector<float>& host, uint32_t cols, DataType dtype, tt::tt_metal::distributed::MeshDevice* device) {
    auto get = [&](DataType dt) -> HostBuffer {  // the host dtype the conversion asks for (weight_prep.cpp upload)
        if (dt == DataType::BFLOAT16) {
            std::vector<bfloat16> v;
            v.reserve(host.size());
            for (float x : host) {
                v.emplace_back(x);
            }
            return HostBuffer(std::move(v));
        }
        TT_FATAL(dt == DataType::FLOAT32, "automatmul.calibrate: unexpected host dtype {}", dt);  // (fp32 / bf8 / bf4)
        return HostBuffer(std::vector<float>(host));
    };
    return ttnn::convert_python_tensor_to_tt_tensor(Shape({1, 1, 32, cols}), dtype, Layout::TILE, std::nullopt,
                                                    ttnn::DRAM_MEMORY_CONFIG, ttnn::PyDType::FLOAT32, get, device,
                                                    std::nullopt, nullptr);
}

struct Probe {
    tt::tt_metal::distributed::MeshDevice* dev;
    std::string kdir;
    std::map<std::string, std::pair<Tensor, Tensor>> ops;  // by weight dtype (| the activation's): (activation, weight)
    std::optional<Tensor> res;
    Role role;
    // the K blocking (CAL2 role "blk:<ibw>": ibw x nb = KT always, so a pass is the same PAIRS tile pairs)
    uint32_t ibw() const { return role.ibw ? role.ibw : IBW; }
    uint32_t nb() const { return KT / ibw(); }
    uint32_t ablk() const { return role.ibw ? PCM * role.ibw : ABLK; }
    uint32_t wblk() const { return role.ibw ? role.ibw * PCN : WBLK; }

    // randn operands (seeded): activation x 0.5 (bf16), weight / sqrt(K) in the precision's dtype (_Probe.operands)
    const std::pair<Tensor, Tensor>& operands(const std::string& wdt) {
        const std::string key = (role.in0 == "bf16" ? wdt : wdt + "|" + role.in0) + "|" + std::to_string(ibw());
        // (TINY4 role "mm": th-row pages read out of the same 32-row randn tensor, the same bytes at a th-row page stride)
        auto it = ops.find(key);
        if (it != ops.end()) {
            return it->second;
        }
        std::mt19937 gen(0);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const uint32_t acols = NS * ablk() * 32, wcols = NS * wblk() * 32;
        std::vector<float> a(32 * acols), w(32 * wcols);
        for (auto& x : a) {
            x = nd(gen) * 0.5f;
        }
        const float s = 1.0f / std::sqrt(float(KT * 32));
        for (auto& x : w) {
            x = nd(gen) * s;
        }
        auto ta = upload(a, acols, in0_dtype(role.in0), dev);
        auto tw = upload(w, wcols, dtype_of(wdt), dev);
        return ops.emplace(key, std::make_pair(std::move(ta), std::move(tw))).first->second;
    }

    Tensor& result() {
        if (!res) {
            const TensorSpec spec(Shape({128, 512}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR),
                                                                  ttnn::DRAM_MEMORY_CONFIG));
            res = ttnn::create_device_tensor(spec, dev);
        }
        return *res;
    }

    ProgramDescriptor program(uint32_t gx, uint32_t gy, const std::string& wdt, const std::string& fid_full, uint32_t npass,
                              uint32_t stride) {
        const bool d16 = fid_full.size() > 4 && fid_full.substr(fid_full.size() - 4) == "|d16";  // ISR-7: bf16 Dst
        const std::string fid = fid_full.substr(0, fid_full.find('|'));
        const auto& [a, w] = operands(wdt);
        const uint32_t res_addr = uint32_t(result().mesh_buffer().address());
        const uint32_t a_addr = uint32_t(a.mesh_buffer().address()), w_addr = uint32_t(w.mesh_buffer().address());
        const uint32_t th = role.th, sh = role.sh, sw = role.sw;
        const uint32_t tb = tile_bytes(wdt), ap = in0_page(role.in0, th);
        const CoreRangeSet crs(CoreRange(CoreCoord{0, 0}, CoreCoord{gx - 1, gy - 1}));
        KernelDescriptor feed, drain, comp;
        feed.kernel_source = kdir + (role.kind ? "/clk_feed_role.cpp" : "/clk_feed.cpp");
        feed.core_ranges = crs;
        feed.compile_time_args = {0, 1};
        if (role.kind) {
            feed.defines = {{"ROLE", std::to_string(role.kind)}, {"XB", std::to_string(role.xb)},
                            {"RB", std::to_string(role.rb)}, {"DCYC", std::to_string(role.dcyc)}};
        }
        feed.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0};
        drain.kernel_source = kdir + "/clk_drain.cpp";
        drain.core_ranges = crs;
        drain.compile_time_args = {4, 6, 0};
        drain.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1};
        comp.kernel_source = kdir + (role.sfpu >= 0 ? "/clk_mm2d_sfpu.cpp" : "/clk_mm2d.cpp");
        if (role.sfpu >= 0) {
            comp.defines.emplace_back("SFPU_ALL", std::to_string(role.sfpu));
        }
        comp.core_ranges = crs;
        const uint32_t ib = ibw(), nbk = nb(), ab = ablk(), wb = wblk();
        comp.compile_time_args = {ib, PCM / sh, PCM * ib, sh * ib, PCN / sw, PCN * ib, PCN, nbk, 1, 1, sh, sw,
                                  sh * sw, 1, PCM * PCN, 0, 0, 0};
        if (!d16) {
            comp.defines.emplace_back("FP32_DEST_ACC_EN", "1");
        }
        if (th == 32) {  // (TINY4: the row loop takes 32-row activation tiles only)
            comp.defines.emplace_back("AMM_FAST_MM", "1");
        }
        comp.defines.emplace_back("PACKER_L1_ACC", "1");
        comp.named_compile_time_args = {{"cb_in0", 0}, {"cb_in1", 1}, {"cb_bias", 3}, {"cb_out", 4},
                                        {"cb_intermed0", 5}, {"cb_in0_transposed", 10}, {"bias_ntiles", 1}};
        ComputeConfigDescriptor cc;
        cc.math_fidelity = fidelity_of(fid);
        cc.fp32_dest_acc_en = !d16;
        cc.dst_full_sync_en = false;
        cc.math_approx_mode = false;
        cc.unpack_to_dest_mode.assign(64, UnpackToDestMode::Default);
        if (!d16) {
            cc.unpack_to_dest_mode[5] = UnpackToDestMode::UnpackToDestFp32;
        }
        comp.config = cc;
        uint32_t i = 0;
        for (uint32_t y = 0; y < gy; ++y) {
            for (uint32_t x = 0; x < gx; ++x, ++i) {
                const CoreCoord c{x, y};
                feed.runtime_args.emplace_back(c, std::vector<uint32_t>{1, npass, nbk, ab, wb, NS, NS, a_addr, w_addr,
                                                                        ap, tb, NS * ab, NS * wb});
                drain.runtime_args.emplace_back(c, std::vector<uint32_t>{1, npass, NOUT, res_addr, i, stride, 0});
                comp.runtime_args.emplace_back(c, std::vector<uint32_t>{1, npass});
            }
        }
        auto cb = [&](uint32_t idx, uint32_t total, tt::DataFormat df, uint32_t page, uint32_t tile_h = 32) {
            CBDescriptor d;
            d.total_size = total;
            d.core_ranges = crs;
            CBFormatDescriptor f;
            f.buffer_index = uint8_t(idx);
            f.data_format = df;
            f.page_size = page;
            if (tile_h != 32) {  // TINY4: tt-metal's th x 32 tiles
                f.tile = TileDescriptor(tile_h, 32, false);
            }
            d.format_descriptors.push_back(f);
            return d;
        };
        ProgramDescriptor pd;
        pd.kernels.push_back(feed);
        pd.kernels.push_back(drain);
        pd.kernels.push_back(comp);
        pd.cbs.push_back(cb(0, ab * NS * ap, in0_format(role.in0), ap, th));
        pd.cbs.push_back(cb(1, wb * NS * tb, format_of(wdt), tb));
        const uint32_t ob = th * 64, pb = d16 ? th * 64 : th * 128;  // th-row bf16 output / partials pages
        pd.cbs.push_back(cb(4, NOUT * ob, tt::DataFormat::Float16_b, ob, th));
        pd.cbs.push_back(d16 ? cb(5, NOUT * pb, tt::DataFormat::Float16_b, pb, th)
                             : cb(5, NOUT * pb, tt::DataFormat::Float32, pb, th));
        // the timestamps (page 0) and the posted write's fence landing (page 1: clk_drain.cpp)
        pd.cbs.push_back(cb(6, 2 * 2048, tt::DataFormat::UInt32, 2048));
        SemaphoreDescriptor sem;
        sem.id = 0;
        sem.core_ranges = crs;
        sem.initial_value = 0;
        pd.semaphores.push_back(sem);
        return pd;
    }

    void sync() { tt::tt_metal::distributed::Synchronize(*dev, std::nullopt); }

    // one run: -> (host seconds, every core's wall cycles on every die)
    std::pair<double, std::vector<uint32_t>> run(uint32_t gx, uint32_t gy, const std::string& wdt, const std::string& fid,
                                                 uint32_t npass, uint32_t stride) {
        const auto pd = program(gx, gy, wdt, fid, npass, stride);
        const auto& [a, w] = operands(wdt);
        sync();
        const auto t0 = std::chrono::steady_clock::now();
        ttnn::generic_op({a, w, result()}, pd);
        sync();
        const double host = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<uint32_t> walls;
        const Tensor h = result().cpu(true);
        for (const auto& t : ttnn::distributed::get_device_tensors(h)) {
            const auto v = t.to_vector<uint32_t>();
            for (uint32_t i = 0; i < gx * gy; ++i) {
                walls.push_back(v.at(size_t(i) * 512 + 3));
            }
        }
        return {host, walls};
    }

    static uint32_t median(std::vector<uint32_t> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }

    // -> (f GHz, cycles per tile pair) of n cores (_Probe.point). settle: every timed run starts after the same idle,
    // so the two runs share their start transient and the difference cancels it (GLX)
    std::pair<double, double> point(int n, const std::string& wdt, const std::string& fid, std::pair<double, double> secs,
                                    bool settle) {
        const auto [gx, gy] = grids().at(n);
        const uint32_t npw = std::max<uint32_t>(4, uint32_t(0.02 * 1.35e9 / (PAIRS * 30)));
        const auto [h0, w0] = run(gx, gy, wdt, fid, npw, std::max<uint32_t>(1, npw / 100));
        (void)h0;
        const double cyc_pass = double(median(w0)) / npw;
        struct R {
            uint32_t npass;
            double host;
            uint32_t wmax, wmed;
        };
        std::vector<R> out;
        for (double sec : {secs.first, secs.second}) {
            if (settle) {
                std::this_thread::sleep_for(std::chrono::duration<double>(SETTLE_S));
            }
            const uint32_t npass = std::max<uint32_t>(8, uint32_t(sec * 0.9e9 / cyc_pass));
            const auto [h, w] = run(gx, gy, wdt, fid, npass, std::max<uint32_t>(1, npass / 400));
            out.push_back(R{npass, h, *std::max_element(w.begin(), w.end()), median(w)});
            if (!settle) {
                std::this_thread::sleep_for(std::chrono::duration<double>(0.3));
            }
        }
        const auto& S = out[0];
        const auto& L = out[1];
        if (L.host <= S.host || L.wmax <= S.wmax) {
            throw std::runtime_error("automatmul.calibrate: the long run was not longer than the short one (" +
                                     std::to_string(L.host) + " s vs " + std::to_string(S.host) + " s)");
        }
        return {(double(L.wmax) - double(S.wmax)) / (L.host - S.host) / 1e9, double(L.wmed) / L.npass / PAIRS};
    }
};

std::string now_utc() {
    const auto t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
    gmtime_r(&t, &tm);
    std::ostringstream o;
    o << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S+00:00");
    return o.str();
}

double round_to(double v, int digits) {
    const double s = std::pow(10.0, digits);
    return std::round(v * s) / s;
}
}  // namespace cal_detail

const std::vector<std::pair<std::string, std::string>>& calibrate_precisions() {
    // _clockcal.PRECISIONS: the six fp32-Dst precisions, then their bf16-Dst ("|d16", ISR-7) probes
    static const std::vector<std::pair<std::string, std::string>> p{
        {"bf8", "LoFi"},       {"bf8", "HiFi2"},       {"bf8", "HiFi4"},       {"bf16", "HiFi2"},
        {"bf16", "HiFi4"},     {"bf4", "LoFi"},        {"bf8", "LoFi|d16"},    {"bf8", "HiFi2|d16"},
        {"bf8", "HiFi4|d16"},  {"bf16", "HiFi2|d16"},  {"bf16", "HiFi4|d16"},  {"bf4", "LoFi|d16"}};
    return p;
}

std::string calibrate(tt::tt_metal::distributed::MeshDevice* device, const CalibrateOptions& opt) {
    new_device(device);  // the checks (supported, every die's tables) and the device's model before any program
    const auto g = device->compute_with_storage_grid_size();
    const bool settle = galaxy();
    const std::pair<double, double> secs = settle ? std::make_pair(1.0, 2.0) : std::make_pair(0.15, 0.3);
    const auto& precs = opt.precisions.empty() ? calibrate_precisions() : opt.precisions;
    std::vector<int> ns;
    for (int n : opt.cores.empty() ? std::vector<int>{16, 32, 55, 66, 77, 88, 99, 110, 120} : opt.cores) {
        auto it = cal_detail::grids().find(n);
        if (it == cal_detail::grids().end()) {
            throw std::invalid_argument("automatmul.calibrate: core count " + std::to_string(n) +
                                        " is not a probe point (16, 32, 55, 66, 77, 88, 99, 110, 120)");
        }
        const bool wide_only = n == 16 || n == 120;
        if (it->second.first <= g.x && it->second.second <= g.y && (!wide_only || g.x > 11)) {
            ns.push_back(n);
        }
    }
    for (const auto& [dt, fid] : precs) {
        if (dt != "bf16" && dt != "bf8" && dt != "bf4") {
            throw std::invalid_argument("automatmul.calibrate: dtype must be bf16, bf8 or bf4, got " + dt);
        }
        cal_detail::fidelity_of(fid.substr(0, fid.find('|')));
    }
    if (ns.empty()) {
        throw std::invalid_argument("automatmul.calibrate: no probe point fits this device's grid");
    }
    cal_detail::Probe pr{device, opt.kernel_dir, {}, std::nullopt, cal_detail::parse_role(opt.role)};
    const bool probe_only = !opt.role.empty();  // CAL-1: a role probe's points are not a contour: never written / installed
    nlohmann::json pts = nlohmann::json::object();
    if (opt.warm_s > 0 && !precs.empty()) {  // full-grid load before the first point (a cold die reads fast, §1.8)
        pr.point(*std::max_element(ns.begin(), ns.end()), precs[0].first, precs[0].second,
                 {opt.warm_s / 3, 2 * opt.warm_s / 3}, false);
    }
    for (const auto& [dt, fid] : precs) {
        auto& row = pts[dt + "|" + fid];
        row = nlohmann::json::array();
        for (int n : ns) {
            const auto [f, cyc] = pr.point(n, dt, fid, secs, settle);
            row.push_back({n, cal_detail::round_to(f, 5), cal_detail::round_to(cyc, 4)});
            if (opt.verbose) {
                log_info(tt::LogOp, "automatmul calibrate: {} {} {} cores {:.4f} GHz {:.3f} cycles per pair", dt, fid, n, f,
                         cyc);
            }
        }
    }
    pr.ops.clear();
    pr.res.reset();
    const auto ids = chip_ids(device);
    const std::optional<std::string> key = ids ? std::optional<std::string>(clk::key_of(*ids)) : std::nullopt;
    const auto fw = key ? firmware_version(device) : std::nullopt;
    const auto tdps = tdp_limits_w(device);
    const auto tdp = tdp_limit_w(device);
    if (opt.merge && key && !probe_only) {  // the cached points of precisions not measured now (same mesh, firmware and cap)
        std::ifstream f(clk::cache_path(*key));
        if (f) {
            try {
                const auto old = nlohmann::json::parse(f);
                const bool same = old.value("format", 0) == 1 &&
                                  (!fw || !old.contains("fw") || !old["fw"].is_string() || old["fw"] == *fw) &&
                                  (!tdp || !old.contains("tdp_w") || !old["tdp_w"].is_number() ||
                                   std::abs(old["tdp_w"].get<double>() - *tdp) <= 0.5);
                if (same && old.contains("points") && old["points"].is_object()) {
                    for (const auto& [k, v] : old["points"].items()) {
                        if (!pts.contains(k)) {
                            pts[k] = v;
                        }
                    }
                }
            } catch (const std::exception&) {
            }
        }
    }
    nlohmann::json rec;
    rec["format"] = 1;
    rec["key"] = key ? nlohmann::json(*key) : nlohmann::json(nullptr);
    if (ids) {
        std::vector<std::string> hex;
        for (auto c : *ids) {
            hex.push_back(clk::key_of({c}));
        }
        rec["chip_ids"] = hex;
    } else {
        rec["chip_ids"] = nullptr;
    }
    rec["fw"] = fw ? nlohmann::json(*fw) : nlohmann::json(nullptr);
    rec["tdp_w"] = tdp ? nlohmann::json(*tdp) : nlohmann::json(nullptr);  // CAL: the lowest cap over the dies
    nlohmann::json tj = nlohmann::json::array();
    for (const auto& v : tdps) {
        tj.push_back(v ? nlohmann::json(*v) : nlohmann::json(nullptr));
    }
    rec["tdps_w"] = tj;
    rec["devices"] = device->num_devices();
    rec["created"] = cal_detail::now_utc();
    rec["role"] = opt.role;
    rec["probe"] = {{"kernel", "clk_mm2d.cpp"}, {"pcm", cal_detail::PCM}, {"pcn", cal_detail::PCN}, {"ibw", pr.ibw()}, {"nb", pr.nb()},
                    {"sub", {pr.role.sh, pr.role.sw}}, {"th", pr.role.th}, {"secs", {secs.first, secs.second}}, {"settle", settle}, {"init", "randn"},
                    {"by", "amm.calibrate (C++)"}};
    rec["points"] = pts;
    const auto c = clk::contour_from_record_json(rec.dump());
    nlohmann::json cj = nlohmann::json::object();
    for (const auto& [k, v] : c) {
        nlohmann::json a = nlohmann::json::array();
        for (const auto& [f, G] : v) {
            a.push_back({f, G});
        }
        cj[k.first + "|" + k.second] = a;
    }
    rec["contour"] = cj;
    std::string src = "calibrated now (amm.calibrate)";
    if (opt.write && key && !probe_only) {
        const auto path = clk::cache_path(*key);
        std::filesystem::create_directories(std::filesystem::path(path).parent_path());
        const std::string tmp = path + "." + std::to_string(::getpid()) + ".tmp";
        {
            std::ofstream o(tmp);
            if (!o) {
                throw std::runtime_error("automatmul.calibrate: cannot write " + tmp);
            }
            o << rec.dump(1);
        }
        std::filesystem::rename(tmp, path);
        rec["path"] = path;
        src = "the mesh's cache record " + path + " (calibrated now)";
    } else if (opt.write && !probe_only) {
        log_warning(tt::LogOp, "automatmul calibrate: the chip ids cannot be read: no cache record written");
    }
    if (opt.install && !c.empty() && !probe_only) {
        install_contour(device, key, c, src);
    }
    return rec.dump();
}

}  // namespace ttnn::experimental::automatmul
