// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The linear (1D) and mesh (2D) fabric APIs on Saturn, over the Saturn router on the Quasar TT-sim: mocked modules
// (one per tensix column or row), each with a pretend DE running the router and the mock DMA engine
// (saturn_router_builder.hpp), arranged into a logical 1D line / ring or 2D mesh / torus. Every linear/api.h and
// mesh/api.h entry point is called at least once and each call's delivery is checked byte for byte on every module.
// Requires TT_METAL_SIMULATOR; skipped otherwise. Like test_saturn_a2a_sim it needs TT_METAL_QUASAR_IP_VARIANT=saturn.
// Run serially:
//
//   TT_METAL_SIMULATOR=<ttsim>/quasar-v1.17.1/libttsim.so TT_METAL_SLOW_DISPATCH_MODE=1 \
//   TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_IP_VARIANT=saturn TT_METAL_HOME=$PWD \
//   ./build_Release/test/tt_metal/tt_fabric/test_saturn_api_sim
//
// The expected destinations are computed here from plain coordinate arithmetic, independently of
// route_translation.hpp.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>

#include "tt_metal/tt_metal/common/device_fixture.hpp"
#include "tt_metal/fabric/saturn/saturn_router_builder.hpp"
#include "tests/tt_metal/tt_fabric/saturn/kernels/saturn_api_test_common.hpp"

namespace {

using namespace tt::tt_metal;
using namespace tt::tt_fabric::saturn;
using namespace saturn_api_test;

constexpr const char* kLinearKernel = "tests/tt_metal/tt_fabric/saturn/kernels/saturn_linear_api_test_sender.cpp";
constexpr const char* kMeshKernel = "tests/tt_metal/tt_fabric/saturn/kernels/saturn_mesh_api_test_sender.cpp";
constexpr const char* kInteropKernel = "tests/tt_metal/tt_fabric/saturn/kernels/saturn_interop_test_sender.cpp";

// Must match the kernels.
constexpr uint32_t kFamilyUnicast = 0;
constexpr uint32_t kFamilyMulticast = 1;
constexpr uint32_t kFamilySparse = 2;
constexpr uint32_t kFamilyAddrgen = 3;
constexpr uint32_t kFamilyAddrgenLarge = 4;

constexpr uint8_t kEast = 0;
constexpr uint8_t kWest = 1;
constexpr uint8_t kNorth = 2;
constexpr uint8_t kSouth = 3;

class SaturnApiSim : public QuasarMeshDeviceSingleCardFixture {
protected:
    void SetUp() override {
        if (std::getenv("TT_METAL_SIMULATOR") == nullptr) {
            GTEST_SKIP() << "Saturn API sim tests run only on TT-sim (set TT_METAL_SIMULATOR)";
        }
        // TODO: drop with the TT_METAL_QUASAR_IP_VARIANT sim hack once TT-sim ships a Saturn SoC descriptor.
        const char* variant = std::getenv("TT_METAL_QUASAR_IP_VARIANT");
        if (variant == nullptr || std::string(variant) != "saturn") {
            GTEST_FAIL() << "Saturn API sim tests need TT_METAL_QUASAR_IP_VARIANT=saturn (TT-sim reports GRENDEL)";
        }
        QuasarMeshDeviceSingleCardFixture::SetUp();
    }
};

std::vector<uint32_t> read_words(IDevice* dev, const CoreCoord& core, uint32_t addr, uint32_t bytes) {
    std::vector<uint32_t> out(bytes / sizeof(uint32_t));
    EXPECT_TRUE(
        detail::ReadFromDeviceL1(dev, core, addr, std::span<uint8_t>(reinterpret_cast<uint8_t*>(out.data()), bytes)));
    return out;
}

void write_words(IDevice* dev, const CoreCoord& core, uint32_t addr, const std::vector<uint32_t>& words) {
    ASSERT_TRUE(detail::WriteToDeviceL1(
        dev,
        core,
        addr,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(words.data()), words.size() * sizeof(uint32_t))));
}

uint32_t pattern_word(uint32_t i) { return 0x5A700000u | i; }

// The host polls the done word this many times before giving up (every host read also advances the simulator).
constexpr uint32_t kDonePollLimit = 20000000;

// ---- Expected deliveries ----

// hits[node][slot] = how many times the slot's call delivered to the node.
using Hits = std::vector<std::vector<uint32_t>>;

// The node `hops` steps from `self` along `dir` on an ns x ew grid (node = row * ew + col); -1 off an unwrapped edge.
int32_t step_node(uint32_t ns, uint32_t ew, bool wrap_ew, bool wrap_ns, uint32_t self, uint8_t dir, uint32_t hops) {
    int32_t row = static_cast<int32_t>(self / ew);
    int32_t col = static_cast<int32_t>(self % ew);
    const int32_t h = static_cast<int32_t>(hops);
    if (dir == kEast) {
        col += h;
    } else if (dir == kWest) {
        col -= h;
    } else if (dir == kNorth) {
        row -= h;
    } else {
        row += h;
    }
    if (wrap_ew) {
        col = ((col % static_cast<int32_t>(ew)) + static_cast<int32_t>(ew)) % static_cast<int32_t>(ew);
    }
    if (wrap_ns) {
        row = ((row % static_cast<int32_t>(ns)) + static_cast<int32_t>(ns)) % static_cast<int32_t>(ns);
    }
    if (row < 0 || row >= static_cast<int32_t>(ns) || col < 0 || col >= static_cast<int32_t>(ew)) {
        return -1;
    }
    return row * static_cast<int32_t>(ew) + col;
}

// Host-only slot kind: two kPayloadBytes pages (the addrgen scatter) -> slot [0, 2 * kPayloadBytes).
constexpr uint32_t kOpTwoPages = 100;

// Checks every slot of the destination region on every module against `hits`, slot k holding the result of op
// slot_ops[k] (sparse: slot 2 holds the sparse scatter's page layout).
void check_slots(
    const std::vector<std::vector<uint32_t>>& regions,  // [module] -> kRegionBytes of words
    const Hits& hits,
    const std::vector<uint32_t>& slot_ops,
    bool sparse_pages_slot2 = false,
    const std::vector<uint32_t>& sparse_page_nodes = {}) {
    for (uint32_t m = 0; m < regions.size(); m++) {
        for (uint32_t k = 0; k < kNumSlots; k++) {
            std::vector<uint32_t> want(kSlotBytes / 4, 0);
            const uint32_t c = hits[m][k];
            const uint32_t src_word = k * kSlotBytes / 4;
            auto copy = [&](uint32_t dst_byte, uint32_t src_byte, uint32_t bytes) {
                for (uint32_t w = 0; w < bytes / 4; w++) {
                    want[dst_byte / 4 + w] = pattern_word(src_word + src_byte / 4 + w);
                }
            };
            if (sparse_pages_slot2 && k == 2) {
                // Chip 0 of the sparse list gets page 0, chip 1 gets pages 1 and 2.
                for (uint32_t d = 0; d < 3; d++) {
                    if (sparse_page_nodes[d == 0 ? 0 : 1] == m) {
                        copy(d * kSparsePagePitch, 0, kSparsePageBytes);
                    }
                }
            } else if (c > 0) {
                const uint32_t op = slot_ops.at(k);
                switch (op) {
                    case kOpWrite: copy(0, 0, kPayloadBytes); break;
                    case kOpAtomicInc: want[kSemOffset / 4] = (k + 1) * c; break;
                    case kOpInlineWrite: want[0] = kInlineBase | k; break;
                    case kOpScatter:
                        for (uint32_t i = 0; i < 4; i++) {
                            copy(i * kScatterPitch, i * kScatterChunk, kScatterChunk);
                        }
                        break;
                    case kOpFused:
                        copy(0, 0, kPayloadBytes);
                        want[kSemOffset / 4] = (k + 1) * c;
                        break;
                    case kOpFusedScatter:
                        copy(0, 0, kFusedScatterChunk);
                        copy(kFusedScatterPitch, kFusedScatterChunk, kFusedScatterChunk);
                        want[kSemOffset / 4] = (k + 1) * c;
                        break;
                    case kOpTwoPages: copy(0, 0, 2 * kPayloadBytes); break;
                    default: FAIL() << "unknown op " << op;
                }
            }
            const std::vector<uint32_t> got(
                regions[m].begin() + k * kSlotBytes / 4, regions[m].begin() + (k + 1) * kSlotBytes / 4);
            for (uint32_t w = 0; w < want.size(); w++) {
                if (got[w] != want[w]) {
                    ADD_FAILURE() << "module " << m << " slot " << k << " (expected " << c << " deliveries) word " << w
                                  << ": got 0x" << std::hex << got[w] << " want 0x" << want[w] << std::dec;
                    break;
                }
            }
        }
    }
}

// ---- One program: the routers plus one API test sender on worker 0 of module `self` ----

struct ApiRunConfig {
    MockModuleAxis axis = MockModuleAxis::Column;
    LogicalTopology topology{};
    uint32_t self = 0;
    const char* kernel = kLinearKernel;
    std::vector<std::pair<std::string, uint32_t>> compile_args;
    std::vector<uint32_t> route_args;  // runtime args after the 5 fixed ones
    // RoutingPlaneConnectionManager connections: {tag, dst_dev_id} (dst only read on FABRIC_2D builds).
    std::vector<std::pair<uint32_t, uint32_t>> connections;
    bool fabric_2d = false;
    std::map<std::string, std::string> defines;
    uint32_t region_bytes = kRegionBytes;  // source bytes on the sender, destination bytes on every module's worker 1
};

class ApiRun {
public:
    ApiRun(const std::shared_ptr<distributed::MeshDevice>& mesh, const ApiRunConfig& c) :
        mesh_(mesh),
        dev_(mesh->get_devices()[0]),
        num_modules_(c.topology.num_nodes),
        build_(build_saturn_router(dev_, c.axis, c.topology.num_nodes, false, c.topology)) {
        for (uint32_t m = 0; m < num_modules_; m++) {
            set_saturn_mock_options(dev_, build_, m, {.module_relative_cores = true});
        }
        dst_addr_ = build_.worker_user_base;
        src_addr_ = build_.worker_user_base;
        done_addr_ = dev_->l1_size_per_core() - 60 * 1024;
        const CoreCoord sender = worker(c.self, 0).logical;
        // The API counts its payload requests under the sender's own transaction id in the sender DM's bank.
        write_words(
            dev_,
            sender,
            build_.worker_txn_counters_addr,
            std::vector<uint32_t>(build_.worker_txn_counters_bytes / 4, 0));
        write_words(dev_, sender, done_addr_, std::vector<uint32_t>(64, 0));
        std::vector<uint32_t> src(c.region_bytes / 4);
        for (uint32_t i = 0; i < src.size(); i++) {
            src[i] = pattern_word(i);
        }
        write_words(dev_, sender, src_addr_, src);
        for (uint32_t m = 0; m < num_modules_; m++) {
            write_words(dev_, worker(m, 1).logical, dst_addr_, std::vector<uint32_t>(c.region_bytes / 4, 0));
        }

        // Destinations: worker 1 of each module, named by this module's worker 1 (module-relative cores).
        const SaturnWorkerConnection& dst = worker(c.self, 1);
        std::vector<uint32_t> args = {
            static_cast<uint32_t>(dst.noc.x), static_cast<uint32_t>(dst.noc.y), dst_addr_, src_addr_, done_addr_};
        args.insert(args.end(), c.route_args.begin(), c.route_args.end());
        // RoutingPlaneConnectionManager::build_from_args: per connection {tag, eth channel, teardown L1, buffer
        // index L1}; on FABRIC_2D also {my_chip_id, my_mesh_id} and per connection {dst_dev_id, dst_mesh_id}.
        for (const auto& [tag, dst_dev] : c.connections) {
            (void)dst_dev;
            args.insert(args.end(), {tag, 0u, done_addr_ + 64, done_addr_ + 80});
        }
        if (c.fabric_2d) {
            args.insert(args.end(), {c.self, 0u});
            for (const auto& [tag, dst_dev] : c.connections) {
                (void)tag;
                args.insert(args.end(), {dst_dev, 0u});
            }
        }

        KernelSpec k{
            .unique_id = KernelSpecName{"saturn_api_test_sender"},
            .source = std::filesystem::path(c.kernel),
            .num_threads = 1,
            .hw_config = DataMovementHardwareConfig{},
        };
        for (const auto& [name, value] : c.compile_args) {
            k.compile_time_args[name] = value;
        }
        for (const auto& [name, value] : saturn_worker_defines()) {
            k.compiler_options.defines[name] = value;
        }
        for (const auto& [name, value] : c.defines) {
            k.compiler_options.defines[name] = value;
        }
        k.advanced_options.num_runtime_varargs = args.size();
        KernelRunArgs run{.kernel = k.unique_id};
        run.advanced_options.runtime_varargs[sender] = args;

        ProgramSpec spec;
        spec.name = "saturn_api_sim";
        spec.kernels = build_.kernels;
        spec.work_units = build_.work_units;
        spec.work_units.push_back(
            WorkUnitSpec{.name = "api_sender", .kernels = {k.unique_id}, .target_nodes = CoreRangeSet(sender)});
        spec.kernels.push_back(std::move(k));
        ProgramRunArgs params;
        params.kernel_run_args = build_.run_args;
        params.kernel_run_args.push_back(std::move(run));

        Program program(*mesh_, spec);
        program.set_program_run_args(params);
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(), workload, /*blocking=*/false);

        bool done = false;
        for (uint32_t i = 0; i < kDonePollLimit && !done; i++) {
            done = read_words(dev_, sender, done_addr_, sizeof(uint32_t))[0] == 1;
        }
        // On a timeout, still raise teardown so whatever was published drains.
        EXPECT_TRUE(done) << "the API test sender never reported done";
        raise_saturn_router_teardown(dev_, build_);
        distributed::Finish(mesh_->mesh_command_queue());
        for (uint32_t m = 0; m < num_modules_; m++) {
            EXPECT_EQ(read_saturn_router_status(dev_, build_, m), RouterStatus::Ok) << "module " << m;
            EXPECT_EQ(read_saturn_mock_fault(dev_, build_, m), 0u) << "module " << m;
            regions_.push_back(read_words(dev_, worker(m, 1).logical, dst_addr_, c.region_bytes));
        }
        // Every source read the calls armed was completed.
        const auto counters =
            read_words(dev_, sender, build_.worker_txn_counters_addr, build_.worker_txn_counters_bytes);
        for (size_t i = 0; i < counters.size(); i++) {
            EXPECT_EQ(counters[i], 0u) << "transaction counter word " << i;
        }
    }

    const SaturnWorkerConnection& worker(uint32_t module, uint32_t index) const {
        return build_.modules.at(module).workers.at(index);
    }
    const std::vector<std::vector<uint32_t>>& regions() const { return regions_; }

private:
    std::shared_ptr<distributed::MeshDevice> mesh_;
    IDevice* dev_;
    uint32_t num_modules_;
    SaturnRouterBuildResult build_;
    uint32_t dst_addr_ = 0;
    uint32_t src_addr_ = 0;
    uint32_t done_addr_ = 0;
    std::vector<std::vector<uint32_t>> regions_;
};

uint32_t modules_for(MockModuleAxis axis) { return axis == MockModuleAxis::Column ? 8 : 4; }

const char* axis_name(MockModuleAxis axis) { return axis == MockModuleAxis::Column ? "Column" : "Row"; }

const char* op_name(uint32_t op) {
    static constexpr const char* kNames[] = {"Write", "AtomicInc", "InlineWrite", "Scatter", "Fused", "FusedScatter"};
    return kNames[op];
}

// ============================================================================
// Linear (1D) API
// ============================================================================

// A 1D line / ring of every module (1 x N, East = increasing node id) and the routes the linear test kernel uses.
struct LineCase {
    bool ring;
    uint32_t self;
    uint32_t e_hops, w_hops;        // unicast slots 0/1/3/4
    uint32_t m_start, m_range;      // multicast East
    uint32_t w_range;               // multicast West (start 1)
    uint32_t cm_e_hops, cm_w_hops;  // connection-manager unicast
    uint32_t sparse_hops;           // two set bits
};

LineCase line_case(MockModuleAxis axis, bool ring, uint32_t op) {
    // A ring multicast that laps back onto the sender includes it, except for the inline write: an inline write to
    // the sender's own node is a local noc_inline_dw_write, which TT-sim rejects.
    const bool lap = op != kOpInlineWrite;
    if (axis == MockModuleAxis::Column) {
        // 8 nodes.
        return ring ? LineCase{true, 6, 3, 7, 2, lap ? 7u : 6u, 7, 2, 6, 0b1001}  // E 3 -> 1, W 7 -> 7, CM both -> 0
                    : LineCase{false, 3, 2, 3, 2, 3, 2, 4, 1, 0b101};
    }
    // 4 nodes.
    return ring ? LineCase{true, 0, 5, 1, 2, lap ? 3u : 2u, 3, 3, 1, 0b0110}  // E 5 -> 1, CM both -> 3
                : LineCase{false, 1, 2, 1, 1, 2, 1, 1, 1, 0b11};
}

Hits line_hits(uint32_t n, const LineCase& lc, uint32_t family) {
    Hits hits(n, std::vector<uint32_t>(kNumSlots, 0));
    auto node = [&](uint8_t dir, uint32_t hops) {
        const int32_t v = step_node(1, n, lc.ring, false, lc.self, dir, hops);
        EXPECT_GE(v, 0) << "test route walks off the line";
        return static_cast<uint32_t>(std::max(v, 0));
    };
    auto add_range = [&](uint32_t slot, uint8_t dir, uint32_t start, uint32_t range) {
        for (uint32_t d = start; d < start + range; d++) {
            hits[node(dir, d)][slot]++;
        }
    };
    if (family == kFamilySparse) {
        for (uint32_t i = 0; i < 16; i++) {
            if ((lc.sparse_hops >> i) & 1) {
                hits[node(kEast, i + 1)][0]++;
                hits[node(kEast, i + 1)][1]++;
            }
        }
        hits[node(kWest, 1)][1]++;
        return hits;
    }
    const bool mcast = family == kFamilyMulticast;
    for (uint32_t slot : {0u, 3u, 4u}) {
        mcast ? add_range(slot, kEast, lc.m_start, lc.m_range) : add_range(slot, kEast, lc.e_hops, 1);
    }
    mcast ? add_range(1, kWest, 1, lc.w_range) : add_range(1, kWest, lc.w_hops, 1);
    for (uint32_t slot : {2u, 5u, 6u}) {
        if (mcast) {
            add_range(slot, kEast, lc.m_start, lc.m_range);
            add_range(slot, kWest, 1, lc.w_range);
        } else {
            add_range(slot, kEast, lc.cm_e_hops, 1);
            add_range(slot, kWest, lc.cm_w_hops, 1);
        }
    }
    return hits;
}

void run_linear(
    const std::shared_ptr<distributed::MeshDevice>& mesh,
    MockModuleAxis axis,
    bool ring,
    uint32_t op,
    uint32_t family) {
    const uint32_t n = modules_for(axis);
    const LineCase lc = line_case(axis, ring, op);
    ApiRunConfig c;
    c.axis = axis;
    c.topology = line_topology(n, ring);
    c.self = lc.self;
    c.kernel = kLinearKernel;
    c.compile_args = {{"op", op}, {"family", family}};
    c.route_args = {
        lc.e_hops, lc.w_hops, lc.m_start, lc.m_range, lc.w_range, lc.sparse_hops, lc.cm_e_hops, lc.cm_w_hops};
    c.connections = {{kEast, 0}, {kWest, 0}};
    ApiRun run(mesh, c);
    std::vector<uint32_t> sparse_nodes;
    for (uint32_t i = 0; i < 16; i++) {
        if ((lc.sparse_hops >> i) & 1) {
            sparse_nodes.push_back(static_cast<uint32_t>(step_node(1, n, ring, false, lc.self, kEast, i + 1)));
        }
    }
    check_slots(
        run.regions(),
        line_hits(n, lc, family),
        std::vector<uint32_t>(kNumSlots, family == kFamilySparse ? kOpWrite : op),
        family == kFamilySparse,
        sparse_nodes);
}

struct LinearParam {
    MockModuleAxis axis;
    bool ring;
    uint32_t op;
    uint32_t family;
};

class SaturnLinearApiSim : public SaturnApiSim, public ::testing::WithParamInterface<LinearParam> {};

// Every linear/api.h entry point for one op and family: client_interface (EAST and WEST senders) and connection
// manager (EAST + WEST connections), non-stateful and set_state + with_state (with and without field updates), on a
// line or a ring.
TEST_P(SaturnLinearApiSim, EveryEntryPoint) {
    const LinearParam p = GetParam();
    run_linear(devices_[0], p.axis, p.ring, p.op, p.family);
}

std::vector<LinearParam> linear_params() {
    std::vector<LinearParam> out;
    for (MockModuleAxis axis : {MockModuleAxis::Column, MockModuleAxis::Row}) {
        for (bool ring : {false, true}) {
            for (uint32_t family : {kFamilyUnicast, kFamilyMulticast}) {
                for (uint32_t op = 0; op < kNumOps; op++) {
                    out.push_back({axis, ring, op, family});
                }
            }
            out.push_back({axis, ring, kOpWrite, kFamilySparse});
        }
    }
    return out;
}

INSTANTIATE_TEST_SUITE_P(Linear, SaturnLinearApiSim, ::testing::ValuesIn(linear_params()), [](const auto& info) {
    const LinearParam& p = info.param;
    const std::string family =
        p.family == kFamilyUnicast ? "Unicast" : (p.family == kFamilyMulticast ? "Multicast" : "Sparse");
    return std::string(axis_name(p.axis)) + (p.ring ? "Ring" : "Line") + family +
           (p.family == kFamilySparse ? "" : op_name(p.op));
});

// ============================================================================
// Mesh (2D) API
// ============================================================================

struct Range {
    uint32_t e, w, n, s;
    uint32_t packed() const { return e | (w << 8) | (n << 16) | (s << 24); }
};

// The nodes a same-mesh MeshMcastRange from `self` names: the sender's row (n = s = 0) or the rows the N/S walks land
// on, times the sender's column plus the columns the E/W walks land on; the sender only if a walk laps onto it.
std::vector<uint32_t> rect_nodes(const LogicalTopology& t, uint32_t self, const Range& r) {
    const bool wrap_ew = (t.wrap & kWrapEastWest) != 0;
    const bool wrap_ns = (t.wrap & kWrapNorthSouth) != 0;
    const uint32_t row = self / t.ew_dim;
    const uint32_t col = self % t.ew_dim;
    std::vector<bool> rows(t.ns_dim, false), cols(t.ew_dim, false);
    bool self_lap = false;
    if (r.n == 0 && r.s == 0) {
        rows[row] = true;
    }
    for (const auto& [count, dir] : {std::pair{r.n, kNorth}, std::pair{r.s, kSouth}}) {
        for (uint32_t k = 1; k <= count; k++) {
            const int32_t v = step_node(t.ns_dim, t.ew_dim, wrap_ew, wrap_ns, self, dir, k);
            EXPECT_GE(v, 0) << "test range walks off the mesh";
            rows[static_cast<uint32_t>(std::max(v, 0)) / t.ew_dim] = true;
            self_lap |= static_cast<uint32_t>(v) == self;
        }
    }
    cols[col] = true;
    for (const auto& [count, dir] : {std::pair{r.e, kEast}, std::pair{r.w, kWest}}) {
        for (uint32_t k = 1; k <= count; k++) {
            const int32_t v = step_node(t.ns_dim, t.ew_dim, wrap_ew, wrap_ns, self, dir, k);
            EXPECT_GE(v, 0) << "test range walks off the mesh";
            cols[static_cast<uint32_t>(std::max(v, 0)) % t.ew_dim] = true;
            self_lap |= (r.n == 0 && r.s == 0 && static_cast<uint32_t>(v) == self);
        }
    }
    std::vector<uint32_t> out;
    for (uint32_t y = 0; y < t.ns_dim; y++) {
        for (uint32_t x = 0; x < t.ew_dim; x++) {
            const uint32_t node = y * t.ew_dim + x;
            if (rows[y] && cols[x] && (node != self || self_lap)) {
                out.push_back(node);
            }
        }
    }
    return out;
}

struct MeshCase {
    LogicalTopology topology;
    uint32_t self;
    uint32_t uni_dev;
    uint32_t wrong_dev;
    uint32_t cm_dev[2];
    Range r1, r2, r3;
};

MeshCase mesh_case(MockModuleAxis axis, bool torus, uint32_t op) {
    // A torus lap onto the sender includes it, except for the inline write (TT-sim rejects a local inline write).
    const bool lap = op != kOpInlineWrite;
    const uint32_t wrap = torus ? (kWrapEastWest | kWrapNorthSouth) : 0u;
    if (axis == MockModuleAxis::Column) {
        // 2 rows x 4 columns; self (1, 1).
        const LogicalTopology t = mesh_topology(2, 4, wrap);
        return torus ? MeshCase{t, 5, 2, 7, {3, 4}, {3, 0, 1, 0}, {lap ? 4u : 3u, 0, 0, 0}, {0, 2, 0, 0}}
                     : MeshCase{t, 5, 2, 7, {3, 4}, {2, 1, 1, 0}, {2, 0, 0, 0}, {0, 1, 0, 0}};
    }
    // 2 x 2; self (0, 0).
    const LogicalTopology t = mesh_topology(2, 2, wrap);
    return torus ? MeshCase{t, 0, 3, 1, {1, 2}, {0, 1, 1, 0}, {lap ? 2u : 1u, 0, 0, 0}, {0, 0, 1, 0}}
                 : MeshCase{t, 0, 3, 1, {1, 2}, {1, 0, 0, 1}, {1, 0, 0, 0}, {0, 0, 0, 1}};
}

bool mesh_has_set_route_slot(bool mcast, uint32_t op) {
    return mcast ? (op == kOpWrite || op == kOpFused || op == kOpFusedScatter)
                 : (op != kOpAtomicInc && op != kOpInlineWrite);
}

void run_mesh(
    const std::shared_ptr<distributed::MeshDevice>& mesh,
    MockModuleAxis axis,
    bool torus,
    uint32_t op,
    uint32_t family) {
    const MeshCase mc = mesh_case(axis, torus, op);
    ApiRunConfig c;
    c.axis = axis;
    c.topology = mc.topology;
    c.self = mc.self;
    c.kernel = kMeshKernel;
    c.compile_args = {{"op", op}, {"family", family}};
    c.route_args = {mc.uni_dev, mc.wrong_dev, mc.r1.packed(), mc.r2.packed(), mc.r3.packed()};
    c.connections = {{kEast, mc.cm_dev[0]}, {kWest, mc.cm_dev[1]}};
    c.fabric_2d = true;
    c.defines = {{"FABRIC_2D", "1"}};
    ApiRun run(mesh, c);

    Hits hits(mc.topology.num_nodes, std::vector<uint32_t>(kNumSlots, 0));
    std::vector<uint32_t> ops(kNumSlots, op);
    auto add = [&](uint32_t slot, const std::vector<uint32_t>& nodes) {
        for (uint32_t n : nodes) {
            hits[n][slot]++;
        }
    };
    const std::vector<uint32_t> d = {mc.uni_dev};
    const std::vector<uint32_t> r1 = rect_nodes(mc.topology, mc.self, mc.r1);
    const std::vector<uint32_t> r2 = rect_nodes(mc.topology, mc.self, mc.r2);
    const std::vector<uint32_t> r3 = rect_nodes(mc.topology, mc.self, mc.r3);
    if (family == kFamilyAddrgen) {
        ops = {
            kOpWrite,
            kOpWrite,
            kOpFused,
            kOpFused,
            kOpTwoPages,
            kOpTwoPages,
            kOpWrite,
            kOpWrite,
            kOpTwoPages,
            kOpTwoPages,
            kOpFused,
            kOpFused};
        for (uint32_t k = 0; k < 6; k++) {
            add(k, d);
            add(k + 6, r1);
        }
    } else if (family == kFamilyUnicast) {
        for (uint32_t k : {0u, 2u, 3u}) {
            add(k, d);
        }
        for (uint32_t k : {1u, 4u, 5u}) {
            add(k, {mc.cm_dev[0], mc.cm_dev[1]});
        }
        if (mesh_has_set_route_slot(false, op)) {
            add(6, d);
        }
    } else {
        for (uint32_t k : {0u, 2u, 3u}) {
            add(k, r1);
        }
        for (uint32_t k : {1u, 4u, 5u}) {
            add(k, r2);
            add(k, r3);
        }
        if (mesh_has_set_route_slot(true, op)) {
            add(6, r1);
        }
        if (op != kOpInlineWrite && op != kOpScatter) {
            add(7, r2);
        }
    }
    check_slots(run.regions(), hits, ops);
}

struct MeshParam {
    MockModuleAxis axis;
    bool torus;
    uint32_t op;
    uint32_t family;
};

class SaturnMeshApiSim : public SaturnApiSim, public ::testing::WithParamInterface<MeshParam> {};

// Every mesh/api.h entry point for one op and family: client_interface and connection manager, non-stateful,
// SetRoute = false, set_state + with_state (with and without field updates), source-inject multicast, and the addrgen
// overloads, on a 2D mesh or torus.
TEST_P(SaturnMeshApiSim, EveryEntryPoint) {
    const MeshParam p = GetParam();
    run_mesh(devices_[0], p.axis, p.torus, p.op, p.family);
}

std::vector<MeshParam> mesh_params() {
    std::vector<MeshParam> out;
    for (MockModuleAxis axis : {MockModuleAxis::Column, MockModuleAxis::Row}) {
        for (bool torus : {false, true}) {
            for (uint32_t family : {kFamilyUnicast, kFamilyMulticast}) {
                for (uint32_t op = 0; op < kNumOps; op++) {
                    out.push_back({axis, torus, op, family});
                }
            }
            out.push_back({axis, torus, kOpWrite, kFamilyAddrgen});
        }
    }
    return out;
}

INSTANTIATE_TEST_SUITE_P(Mesh, SaturnMeshApiSim, ::testing::ValuesIn(mesh_params()), [](const auto& info) {
    const MeshParam& p = info.param;
    const std::string family =
        p.family == kFamilyUnicast ? "Unicast" : (p.family == kFamilyMulticast ? "Multicast" : "Addrgen");
    return std::string(axis_name(p.axis)) + (p.torus ? "Torus" : "Mesh") + family +
           (p.family == kFamilyAddrgen ? "" : op_name(p.op));
});

// Pages larger than one stateful request (32 KiB): the addrgen _with_state calls split them into pieces, the two-page
// scatter falls back to two writes past 64 KiB, the non-stateful write leaves the split to the a2a layer. Page p (40
// KiB) lands at dst + p * kLargePage from src + p * kLargePage (see the mesh kernel's run_addrgen_large).
TEST_F(SaturnApiSim, MeshAddrgenLargePages) {
    constexpr uint32_t kLargePage = 40 * 1024;
    constexpr uint32_t kPages = 6;
    const MeshCase mc = mesh_case(MockModuleAxis::Column, false, kOpWrite);
    ApiRunConfig c;
    c.axis = MockModuleAxis::Column;
    c.topology = mc.topology;
    c.self = mc.self;
    c.kernel = kMeshKernel;
    c.compile_args = {{"op", kOpWrite}, {"family", kFamilyAddrgenLarge}};
    c.route_args = {mc.uni_dev, mc.wrong_dev, mc.r1.packed(), mc.r2.packed(), mc.r3.packed()};
    c.connections = {{kEast, mc.cm_dev[0]}, {kWest, mc.cm_dev[1]}};
    c.fabric_2d = true;
    c.defines = {{"FABRIC_2D", "1"}};
    c.region_bytes = kPages * kLargePage + kSlotBytes;  // pages, then the fused write's semaphore
    ApiRun run(devices_[0], c);
    const std::vector<uint32_t> r1 = rect_nodes(mc.topology, mc.self, mc.r1);
    for (uint32_t m = 0; m < mc.topology.num_nodes; m++) {
        const auto& got = run.regions()[m];
        const bool uni = m == mc.uni_dev;
        const bool mcast = std::find(r1.begin(), r1.end(), m) != r1.end();
        for (uint32_t p = 0; p < kPages; p++) {
            // Pages 0..4 go to the unicast chip, page 5 to the multicast rectangle.
            const bool hit = p < 5 ? uni : mcast;
            for (uint32_t w = 0; w < kLargePage / 4; w++) {
                const uint32_t idx = p * kLargePage / 4 + w;
                const uint32_t want = hit ? pattern_word(idx) : 0u;
                if (got[idx] != want) {
                    ADD_FAILURE() << "module " << m << " page " << p << " word " << w << ": got 0x" << std::hex
                                  << got[idx] << " want 0x" << want << std::dec;
                    break;
                }
            }
        }
        EXPECT_EQ(got[kPages * kLargePage / 4], uni ? 1u : 0u) << "fused write semaphore, module " << m;
    }
}

// ============================================================================
// Interop: the same destinations named as 1D hops, 2D chip ids, a 2D rectangle and an a2a peer list
// ============================================================================

struct InteropCase {
    const char* name;
    MockModuleAxis axis;
    LogicalTopology topology;
    uint32_t self;
    uint8_t line_dir;
    uint32_t line_start, line_range;
    Range rect;
    std::vector<uint32_t> nodes;  // written out by hand
};

std::vector<InteropCase> interop_cases() {
    const uint32_t torus = kWrapEastWest | kWrapNorthSouth;
    return {
        {"ColumnMeshRowEast", MockModuleAxis::Column, mesh_topology(2, 4, 0), 5, kEast, 1, 2, {2, 0, 0, 0}, {6, 7}},
        {"ColumnMeshColumnNorth", MockModuleAxis::Column, mesh_topology(2, 4, 0), 5, kNorth, 1, 1, {0, 0, 1, 0}, {1}},
        {"ColumnRingEastWrap",
         MockModuleAxis::Column,
         line_topology(8, true),
         6,
         kEast,
         1,
         4,
         {4, 0, 0, 0},
         {7, 0, 1, 2}},
        {"ColumnLineWest", MockModuleAxis::Column, line_topology(8, false), 4, kWest, 1, 4, {0, 4, 0, 0}, {3, 2, 1, 0}},
        {"RowTorusWestWrap", MockModuleAxis::Row, mesh_topology(2, 2, torus), 0, kWest, 1, 1, {0, 1, 0, 0}, {1}},
        {"RowTorusSouthWrap", MockModuleAxis::Row, mesh_topology(2, 2, torus), 3, kSouth, 1, 1, {0, 0, 0, 1}, {1}},
    };
}

class SaturnInteropSim : public SaturnApiSim, public ::testing::WithParamInterface<InteropCase> {};

// Slots 0-3 write and slots 4-7 increment the same destinations through linear multicast (hops), mesh unicast (one
// call per chip id), mesh multicast (a rectangle) and a2a multicast (an explicit device list). Every slot must land on
// exactly the hand-listed nodes, once.
TEST_P(SaturnInteropSim, SameDestinationsEveryWay) {
    const InteropCase& ic = GetParam();
    ApiRunConfig c;
    c.axis = ic.axis;
    c.topology = ic.topology;
    c.self = ic.self;
    c.kernel = kInteropKernel;
    c.route_args = {
        ic.line_dir, ic.line_start, ic.line_range, ic.rect.packed(), static_cast<uint32_t>(ic.nodes.size())};
    for (uint32_t i = 0; i < 8; i++) {
        c.route_args.push_back(i < ic.nodes.size() ? ic.nodes[i] : 0u);
    }
    ApiRun run(devices_[0], c);
    Hits hits(ic.topology.num_nodes, std::vector<uint32_t>(kNumSlots, 0));
    for (uint32_t n : ic.nodes) {
        for (uint32_t k = 0; k < 8; k++) {
            hits[n][k]++;
        }
    }
    std::vector<uint32_t> ops(kNumSlots, kOpWrite);
    for (uint32_t k = 4; k < 8; k++) {
        ops[k] = kOpAtomicInc;
    }
    check_slots(run.regions(), hits, ops);
}

INSTANTIATE_TEST_SUITE_P(Interop, SaturnInteropSim, ::testing::ValuesIn(interop_cases()), [](const auto& info) {
    return std::string(info.param.name);
});

}  // namespace
