// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Saturn router on the Quasar TT-sim: mocked modules (one per tensix column or row), each with a pretend DE running the
// router and the mock DMA engine. Requires TT_METAL_SIMULATOR; skipped otherwise.
//
// TT-sim v1.17.1's SoC descriptor reports the GRENDEL IP variant, but the Saturn fabric API is selected by
// IP_VARIANT_SATURN. Until TT-sim ships a Saturn descriptor these tests need the temporary override
// TT_METAL_QUASAR_IP_VARIANT=saturn (see rtoptions.cpp); they fail fast without it. Run serially:
//
//   TT_METAL_SIMULATOR=<ttsim>/quasar-v1.17.1/libttsim.so TT_METAL_SLOW_DISPATCH_MODE=1 \
//   TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_IP_VARIANT=saturn TT_METAL_HOME=$PWD \
//   ./build_Release/test/tt_metal/tt_fabric/test_saturn_router_sim

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>

#include "impl/dispatch/host_device_transfer.hpp"
#include "tt_metal/tt_metal/common/device_fixture.hpp"
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include "tt_metal/fabric/saturn/saturn_router_builder.hpp"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "hostdev/saturn_packet_header.hpp"
#include "tests/tt_metal/tt_fabric/saturn/kernels/saturn_test_stress_common.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/pull_all_gather/device/pull_all_gather_program.hpp"

namespace {

using namespace tt::tt_metal;
using namespace tt::tt_fabric::saturn;

constexpr const char* kProducerKernel = "tests/tt_metal/tt_fabric/saturn/kernels/saturn_test_producer.cpp";
constexpr const char* kSenderKernel = "tests/tt_metal/tt_fabric/saturn/kernels/saturn_test_sender.cpp";
constexpr const char* kReceiverKernel = "tests/tt_metal/tt_fabric/saturn/kernels/saturn_test_receiver.cpp";
constexpr const char* kStressSenderKernel = "tests/tt_metal/tt_fabric/saturn/kernels/saturn_test_stress_sender.cpp";
constexpr const char* kStressReceiverKernel = "tests/tt_metal/tt_fabric/saturn/kernels/saturn_test_stress_receiver.cpp";

class SaturnRouterSim : public QuasarMeshDeviceSingleCardFixture, public ::testing::WithParamInterface<MockModuleAxis> {
protected:
    void SetUp() override {
        if (std::getenv("TT_METAL_SIMULATOR") == nullptr) {
            GTEST_SKIP() << "Saturn router sim tests run only on TT-sim (set TT_METAL_SIMULATOR)";
        }
        // TODO: drop with the TT_METAL_QUASAR_IP_VARIANT sim hack once TT-sim ships a Saturn SoC descriptor.
        const char* variant = std::getenv("TT_METAL_QUASAR_IP_VARIANT");
        if (variant == nullptr || std::string(variant) != "saturn") {
            GTEST_FAIL() << "Saturn router sim tests need TT_METAL_QUASAR_IP_VARIANT=saturn (TT-sim reports GRENDEL)";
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

std::vector<uint8_t> read_bytes(IDevice* dev, const CoreCoord& core, uint32_t addr, uint32_t bytes) {
    std::vector<uint8_t> out(bytes);
    EXPECT_TRUE(detail::ReadFromDeviceL1(dev, core, addr, std::span<uint8_t>(out)));
    return out;
}

void write_words(IDevice* dev, const CoreCoord& core, uint32_t addr, const std::vector<uint32_t>& words) {
    ASSERT_TRUE(detail::WriteToDeviceL1(
        dev,
        core,
        addr,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(words.data()), words.size() * sizeof(uint32_t))));
}

void clear_words(IDevice* dev, const CoreCoord& core, uint32_t addr, uint32_t bytes) {
    write_words(dev, core, addr, std::vector<uint32_t>(bytes / sizeof(uint32_t), 0));
}

// Worker-local words (flags, logs, results) the kernels poll: far above the DFBs and scratchpads a program allocates
// from the bottom of unreserved L1, 16 B apart where they are NoC atomic targets.
uint32_t local_words(IDevice* dev) { return dev->l1_size_per_core() - 64 * 1024; }

// saturn_test_sender.cpp's done word, on the sender core: clear of the other local words.
uint32_t sender_done_addr(IDevice* dev) { return local_words(dev) + 4096; }

// A word the host polls to learn a worker is done: `core`'s L1 word at `addr` reaches at least `at_least`.
struct DoneWord {
    CoreCoord core;
    uint32_t addr;
    uint32_t at_least = 1;
};

// Host polls before giving up on the done words (every host read also advances the simulator).
constexpr uint32_t kDonePollLimit = 20000000;

// The one host-teardown path every test uses. Teardown is host-issued only: workers never tear the router down. The
// program (enqueued non-blocking; in slow dispatch it cannot complete while the routers run) runs until every done
// word has been reached, then the host raises every module's router teardown and waits for the program: the routers
// drain what was published and exit, then the mock DMAs.
void finish_with_host_teardown(
    distributed::MeshDevice& mesh, const SaturnRouterBuildResult& build, const std::vector<DoneWord>& done) {
    IDevice* dev = mesh.get_devices()[0];
    auto all_done = [&] {
        for (const DoneWord& w : done) {
            if (read_words(dev, w.core, w.addr, sizeof(uint32_t))[0] < w.at_least) {
                return false;
            }
        }
        return true;
    };
    bool finished = false;
    for (uint32_t i = 0; i < kDonePollLimit && !finished; i++) {
        finished = all_done();
    }
    // On a timeout, still raise teardown so whatever was published drains; a worker that is truly stuck then keeps
    // the program from completing.
    EXPECT_TRUE(finished) << "workers never reported done";
    raise_saturn_router_teardown(dev, build);
    distributed::Finish(mesh.mesh_command_queue());
}

// Descriptors the mock DMA of `module` has completed on DMA queue `queue` (one per chunk / header-only op).
uint32_t read_mock_completions(IDevice* dev, const SaturnRouterBuildResult& build, uint32_t module, uint32_t queue) {
    const uint32_t addr =
        build.shared_addr + offsetof(SoftDmaShared, q) + queue * sizeof(SoftDmaQueue) + offsetof(SoftDmaQueue, cpl_wr);
    return read_words(dev, build.modules.at(module).logical, addr, sizeof(uint32_t))[0];
}

// word i of producer pattern 0 entry e
uint32_t pattern_word(uint32_t e, uint32_t i) { return 0xA5000000u | (e << 16) | i; }

std::vector<uint32_t> pattern_words(uint32_t first_entry, uint32_t entries, uint32_t entry_bytes) {
    const uint32_t words = entry_bytes / sizeof(uint32_t);
    std::vector<uint32_t> out(words * entries);
    for (uint32_t e = 0; e < entries; e++) {
        for (uint32_t i = 0; i < words; i++) {
            out[e * words + i] = pattern_word(first_entry + e, i);
        }
    }
    return out;
}

using NodeArgs = std::vector<std::pair<CoreCoord, std::vector<uint32_t>>>;

// One program: the routers of a mocked system plus the test's worker kernels.
class SimRun {
public:
    SimRun(
        const std::shared_ptr<distributed::MeshDevice>& mesh,
        MockModuleAxis axis,
        uint32_t num_modules,
        bool common_queue_enabled,
        const SaturnMockOptions& options = {}) :
        mesh_(mesh),
        dev_(mesh->get_devices()[0]),
        build_(build_saturn_router(dev_, axis, num_modules, common_queue_enabled)) {
        for (uint32_t m = 0; m < num_modules; m++) {
            set_saturn_mock_options(dev_, build_, m, options);
        }
        spec_.name = "saturn_router_sim";
        spec_.kernels = build_.kernels;
        spec_.work_units = build_.work_units;
        params_.kernel_run_args = build_.run_args;
    }

    IDevice* dev() const { return dev_; }
    const SaturnRouterBuildResult& build() const { return build_; }
    const SaturnWorkerConnection& worker(uint32_t module, uint32_t index) const {
        return build_.modules.at(module).workers.at(index);
    }
    void set_options(uint32_t module, const SaturnMockOptions& options) {
        set_saturn_mock_options(dev_, build_, module, options);
    }

    // A producer filling a payload DFB and a Fabric sender draining it, on every core in `args` (pull_all_gather's
    // shape). The sender gets the Saturn worker defines and the fabric request scratchpad.
    void add_sender(
        const char* source,
        KernelSpec::CompileTimeArgs producer_ct,
        KernelSpec::CompileTimeArgs sender_ct,
        uint32_t entry_bytes,
        uint32_t num_entries,
        const NodeArgs& producer_args,
        const NodeArgs& sender_args) {
        const DFBSpecName kPayloadDfb{"payload"};
        const ScratchpadSpecName kRequests{"fabric_requests"};
        KernelSpec producer{
            .unique_id = KernelSpecName{"saturn_test_producer"},
            .source = std::filesystem::path(kProducerKernel),
            .num_threads = 1,
            .hw_config = DataMovementHardwareConfig{},
        };
        producer.dfb_bindings = {ProducerOf(kPayloadDfb, "payload")};
        producer.compile_time_args = std::move(producer_ct);
        producer.advanced_options.num_runtime_varargs = producer_args.front().second.size();
        KernelSpec sender{
            .unique_id = KernelSpecName{"saturn_test_sender"},
            .source = std::filesystem::path(source),
            .num_threads = 1,
            .hw_config =
                DataMovementHardwareConfig{
                    .config_2xx =
                        DataMovementHardwareConfig::DataMovement2XXConfig{
                            .disable_dfb_implicit_sync_for = {kPayloadDfb}}},
        };
        sender.dfb_bindings = {ConsumerOf(kPayloadDfb, "payload")};
        sender.scratchpad_bindings = {{.scratchpad_spec_name = kRequests, .accessor_name = "fabric_requests"}};
        sender.compile_time_args = std::move(sender_ct);
        for (const auto& [k, v] : saturn_worker_defines()) {
            sender.compiler_options.defines[k] = v;
        }
        sender.advanced_options.num_runtime_varargs = sender_args.front().second.size();

        spec_.dataflow_buffers.push_back({
            .unique_id = kPayloadDfb,
            .entry_size = entry_bytes,
            .num_entries = num_entries,
            .data_format_metadata = tt::DataFormat::Float16_b,  // raw bytes; the format is only metadata
        });
        spec_.scratchpads.push_back({
            .unique_id = kRequests,
            .size_per_node = sizeof(tt::tt_fabric::FabricPullRequestSet<
                                    tt::tt_fabric::SaturnPacketHeader,
                                    tt::tt_fabric::fabric_max_routes<tt::tt_fabric::Topology::AllToAll>>),
        });
        add_work_unit("senders", {producer.unique_id, sender.unique_id}, sender_args);
        add_run_args(producer.unique_id, producer_args);
        add_run_args(sender.unique_id, sender_args);
        spec_.kernels.push_back(std::move(producer));
        spec_.kernels.push_back(std::move(sender));
    }

    void add_kernel(const std::string& name, const char* source, KernelSpec::CompileTimeArgs ct, const NodeArgs& args) {
        KernelSpec k{
            .unique_id = KernelSpecName{name},
            .source = std::filesystem::path(source),
            .num_threads = 1,
            .hw_config = DataMovementHardwareConfig{},
        };
        k.compile_time_args = std::move(ct);
        k.advanced_options.num_runtime_varargs = args.front().second.size();
        add_work_unit(name, {k.unique_id}, args);
        add_run_args(k.unique_id, args);
        spec_.kernels.push_back(std::move(k));
    }

    // Enqueues the program without waiting: it completes only after finish() raises router teardown.
    void start() {
        Program program(*mesh_, spec_);
        program.set_program_run_args(params_);
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(), workload, /*blocking=*/false);
    }

    // Waits for `done`, raises router teardown from the host and waits for the program (finish_with_host_teardown).
    void finish(const std::vector<DoneWord>& done) { finish_with_host_teardown(*mesh_, build_, done); }

    void run(const std::vector<DoneWord>& done) {
        start();
        finish(done);
    }

    void expect_healthy() const {
        for (uint32_t m = 0; m < build_.modules.size(); m++) {
            EXPECT_EQ(read_saturn_router_status(dev_, build_, m), RouterStatus::Ok) << "module " << m;
            EXPECT_EQ(read_saturn_mock_fault(dev_, build_, m), 0u) << "module " << m;
        }
    }

private:
    void add_work_unit(const std::string& name, std::vector<KernelSpecName> kernels, const NodeArgs& args) {
        std::set<CoreRange> ranges;
        for (const auto& [core, unused] : args) {
            ranges.insert(CoreRange(core, core));
        }
        spec_.work_units.push_back(
            WorkUnitSpec{.name = name, .kernels = std::move(kernels), .target_nodes = CoreRangeSet(ranges)});
    }
    void add_run_args(const KernelSpecName& kernel, const NodeArgs& args) {
        KernelRunArgs run{.kernel = kernel};
        for (const auto& [core, values] : args) {
            run.advanced_options.runtime_varargs[core] = values;
        }
        params_.kernel_run_args.push_back(std::move(run));
    }

    std::shared_ptr<distributed::MeshDevice> mesh_;
    IDevice* dev_;
    SaturnRouterBuildResult build_;
    ProgramSpec spec_;
    ProgramRunArgs params_;
};

// Sender modes; must match kernels/saturn_test_sender.cpp.
constexpr uint32_t kModeWrites = 0;
constexpr uint32_t kModeWritesAtomic = 1;
constexpr uint32_t kModeInlineFusedScatter = 2;
constexpr uint32_t kModeTxnLog = 3;
constexpr uint32_t kModeOrdering = 4;
constexpr uint32_t kModeErrorGate = 5;
constexpr uint32_t kModeEveryApi = 6;
constexpr uint32_t kBytes = 4096;
constexpr uint32_t kChunkPitch = 2048;
constexpr uint32_t kScatterSizes[4] = {1024, 512, 1536, kBytes - 3072};
constexpr uint32_t kFusedInc = 5;
constexpr uint32_t kInlineValue = 0xC0FFEE01u;
// Minimum destination bytes cleared before the run: covers the fused + scatter + semaphore + inline-value layout.
constexpr uint32_t kDstClearBytes = 4 * kBytes;

// One saturn_test_sender.cpp worker (module 0, worker 0) toward `peer_mask`; `dst` names the destination core.
struct SenderConfig {
    uint32_t num_modules = 2;
    uint32_t peer_mask = 0b11;  // includes the local node; the Fabric API strips it
    uint32_t dst_module = 1;
    uint32_t dst_worker = 0;
    uint32_t send_bytes = kBytes;   // bytes per write
    uint32_t entry_bytes = kBytes;  // DFB entry (>= send_bytes, whole words)
    uint32_t num_entries = 2;
    uint32_t producer_entries = 0;  // 0 = num_writes
    uint32_t num_writes = 1;
    uint32_t mode = kModeWrites;
    uint32_t aux0 = 0;
    uint32_t aux1 = 0;
    SaturnMockOptions options{};
};

NodeArgs sender_node_args(const SimRun& run, const SenderConfig& c, uint32_t dst_addr) {
    const SaturnWorkerConnection& src = run.worker(0, 0);
    const SaturnWorkerConnection& dst = run.worker(c.dst_module, c.dst_worker);
    std::vector<uint32_t> args = {
        c.peer_mask,
        /*self_node=*/0u,
        static_cast<uint32_t>(dst.noc.x),
        static_cast<uint32_t>(dst.noc.y),
        dst_addr,
        sender_done_addr(run.dev()),
        c.aux0,
        c.aux1,
    };
    return {{src.logical, args}};
}

// The done word of the add_test_sender() worker.
DoneWord sender_done(const SimRun& run) { return {run.worker(0, 0).logical, sender_done_addr(run.dev())}; }

void add_test_sender(SimRun& run, const SenderConfig& c, uint32_t dst_addr) {
    clear_words(run.dev(), run.worker(0, 0).logical, sender_done_addr(run.dev()), 16);
    const uint32_t producer_entries = c.producer_entries != 0 ? c.producer_entries : c.num_writes;
    run.add_sender(
        kSenderKernel,
        {{"num_bytes", c.entry_bytes}, {"num_writes", producer_entries}, {"pattern", 0}},
        {{"num_bytes", c.send_bytes}, {"num_writes", c.num_writes}, {"mode", c.mode}},
        c.entry_bytes,
        c.num_entries,
        {{run.worker(0, 0).logical, {}}},
        sender_node_args(run, c, dst_addr));
}

struct SenderRun {
    IDevice* dev;
    CoreCoord dst;
    uint32_t dst_addr;
    std::vector<uint32_t> pattern;  // producer pattern, num_writes entries of kBytes
};

// One worker drives the sender kernel in `mode` toward a peer node; num_writes DFB entries (transaction ids
// 0..num_writes-1). Checks router status and mock-DMA faults; the caller checks destination memory.
SenderRun run_sender(
    const std::vector<std::shared_ptr<distributed::MeshDevice>>& devices,
    MockModuleAxis axis,
    uint32_t num_writes,
    uint32_t mode) {
    SenderConfig c;
    c.num_writes = num_writes;
    c.mode = mode;
    SimRun run(devices[0], axis, c.num_modules, /*common_queue_enabled=*/false);
    const SaturnWorkerConnection& dst = run.worker(1, 0);
    const uint32_t dst_addr = run.build().worker_user_base + 2 * kBytes;
    // 16 B aligned so the semaphores (atomic targets) placed at kBytes multiples are too.
    EXPECT_EQ(dst_addr % 16, 0u);
    const uint32_t clear_bytes = std::max(kDstClearBytes, num_writes * kBytes + 16);  // writes + trailing semaphore
    clear_words(run.dev(), dst.logical, dst_addr, clear_bytes);
    add_test_sender(run, c, dst_addr);
    run.run({sender_done(run)});
    run.expect_healthy();
    return {run.dev(), dst.logical, dst_addr, pattern_words(0, num_writes, kBytes)};
}

TEST_P(SaturnRouterSim, UnicastWrite) {
    const auto r = run_sender(devices_, GetParam(), 1, kModeWrites);
    EXPECT_EQ(read_words(r.dev, r.dst, r.dst_addr, kBytes), r.pattern);
}

// Credits return per transaction id by NoC atomic; ids that are not multiples of 4 only work with the 16 B counter
// stride.
TEST_P(SaturnRouterSim, MultiTxnCredits) {
    const auto r = run_sender(devices_, GetParam(), 6, kModeWrites);
    EXPECT_EQ(read_words(r.dev, r.dst, r.dst_addr, kBytes * 6), r.pattern);
}

// AllToAll atomic inc (Saturn header, header-only, no txn id): each write is followed by an inc of 1 on a 16 B aligned
// semaphore through the same queue. Data and the final count must both land.
TEST_P(SaturnRouterSim, WritesThenAtomicInc) {
    constexpr uint32_t kWrites = 2;
    const auto r = run_sender(devices_, GetParam(), kWrites, kModeWritesAtomic);
    EXPECT_EQ(read_words(r.dev, r.dst, r.dst_addr, kBytes * kWrites), r.pattern);
    const uint32_t sem_addr = r.dst_addr + kWrites * kBytes;
    EXPECT_EQ(sem_addr % 16, 0u);
    EXPECT_EQ(read_words(r.dev, r.dst, sem_addr, 16), (std::vector<uint32_t>{kWrites, 0, 0, 0}));
}

// One mechanism behind every API surface: on one DM, Fabric (FabricDataflowBuffer) writes interleaved with a2a, linear
// and mesh writes, then one atomic increment through each, all to module 1. Every write lands; the Fabric transactions
// (in flight across the other calls) and the sender's own transaction all complete, so every counter of the sender's
// bank is back at 0; the semaphore counts 4.
TEST_P(SaturnRouterSim, EveryApiSurfaceOnOneDm) {
    constexpr uint32_t kWrites = 2;
    SenderConfig c;
    c.num_writes = kWrites;
    c.mode = kModeEveryApi;
    SimRun run(devices_[0], GetParam(), c.num_modules, /*common_queue_enabled=*/false);
    const SaturnWorkerConnection& src = run.worker(0, 0);
    const SaturnWorkerConnection& dst = run.worker(1, 0);
    const uint32_t dst_addr = run.build().worker_user_base + 2 * kBytes;
    const uint32_t sem_addr = dst_addr + 4 * kWrites * kBytes;
    ASSERT_EQ(sem_addr % 16, 0u);
    c.aux0 = local_words(run.dev()) + 8192;  // clear of the done word
    std::vector<uint32_t> api_source(kBytes / sizeof(uint32_t));
    for (uint32_t w = 0; w < api_source.size(); w++) {
        api_source[w] = 0xA0000000u | w;
    }
    write_words(run.dev(), src.logical, c.aux0, api_source);
    clear_words(run.dev(), dst.logical, dst_addr, 4 * kWrites * kBytes + 16);
    add_test_sender(run, c, dst_addr);
    run.run({sender_done(run)});
    run.expect_healthy();

    const auto pattern = pattern_words(0, kWrites, kBytes);
    EXPECT_EQ(read_words(run.dev(), dst.logical, dst_addr, kWrites * kBytes), pattern) << "Fabric writes";
    for (uint32_t s = kWrites; s < 4 * kWrites; s++) {
        EXPECT_EQ(read_words(run.dev(), dst.logical, dst_addr + s * kBytes, kBytes), api_source)
            << "a2a / linear / mesh write in slot " << s;
    }
    EXPECT_EQ(read_words(run.dev(), dst.logical, sem_addr, 16), (std::vector<uint32_t>{4, 0, 0, 0})) << "semaphore";
    const auto counters =
        read_words(run.dev(), src.logical, run.build().worker_txn_counters_addr, run.build().worker_txn_counters_bytes);
    for (uint32_t i = 0; i < counters.size(); i++) {
        EXPECT_EQ(counters[i], 0u) << "sender transaction counter word " << i;
    }
}

// One inline write, one fused write+atomic (entry 0), one 4-chunk scatter (entry 1) to module 1.
TEST_P(SaturnRouterSim, InlineFusedScatter) {
    const auto r = run_sender(devices_, GetParam(), 2, kModeInlineFusedScatter);
    constexpr uint32_t kWords = kBytes / sizeof(uint32_t);
    const std::vector<uint32_t> entry0(r.pattern.begin(), r.pattern.begin() + kWords);
    const std::vector<uint32_t> entry1(r.pattern.begin() + kWords, r.pattern.end());

    EXPECT_EQ(read_words(r.dev, r.dst, r.dst_addr, kBytes), entry0) << "fused data";
    uint32_t offset = 0;
    for (uint32_t c = 0; c < 4; c++) {
        const std::vector<uint32_t> want(
            entry1.begin() + offset / sizeof(uint32_t),
            entry1.begin() + (offset + kScatterSizes[c]) / sizeof(uint32_t));
        EXPECT_EQ(read_words(r.dev, r.dst, r.dst_addr + kBytes + c * kChunkPitch, kScatterSizes[c]), want)
            << "scatter chunk " << c;
        offset += kScatterSizes[c];
    }
    const uint32_t sem_addr = r.dst_addr + kBytes + 4 * kChunkPitch;
    EXPECT_EQ(sem_addr % 16, 0u);
    EXPECT_EQ(read_words(r.dev, r.dst, sem_addr, 16), (std::vector<uint32_t>{kFusedInc, 0, 0, 0})) << "fused semaphore";
    EXPECT_EQ(read_words(r.dev, r.dst, sem_addr + 16, 4), (std::vector<uint32_t>{kInlineValue})) << "inline value";
}

// 3 modules; module 0 multicasts one 8704 B write (2 chunks per destination) to the other two (peer mask 0b110). The
// destination is the same module-relative core (worker 1) in each module. Both copies match; the sender's transaction
// counter starts at 2 and reaches 0 exactly once (one decrement per destination, after all its chunks).
TEST_P(SaturnRouterSim, MulticastAllPeers) {
    constexpr uint32_t kMcastBytes = 8704;
    SenderConfig c;
    c.num_modules = 3;
    c.peer_mask = 0b110;
    c.dst_module = 1;
    c.dst_worker = 1;
    c.send_bytes = kMcastBytes;
    c.entry_bytes = kMcastBytes;
    c.mode = kModeTxnLog;
    c.options.module_relative_cores = true;
    SimRun run(devices_[0], GetParam(), c.num_modules, /*common_queue_enabled=*/false, c.options);
    const uint32_t dst_addr = run.build().worker_user_base;
    const uint32_t log_addr = local_words(run.dev());
    c.aux0 = log_addr;
    for (uint32_t m = 0; m < 3; m++) {
        clear_words(run.dev(), run.worker(m, 1).logical, dst_addr, kMcastBytes + 64);
    }
    clear_words(run.dev(), run.worker(0, 0).logical, log_addr, 64);
    add_test_sender(run, c, dst_addr);
    run.run({sender_done(run)});
    run.expect_healthy();

    const auto want = pattern_words(0, 1, kMcastBytes);
    for (uint32_t m = 1; m < 3; m++) {
        EXPECT_EQ(read_words(run.dev(), run.worker(m, 1).logical, dst_addr, kMcastBytes), want) << "module " << m;
        EXPECT_EQ(
            read_words(run.dev(), run.worker(m, 1).logical, dst_addr + kMcastBytes, 64), std::vector<uint32_t>(16, 0))
            << "overrun, module " << m;
        EXPECT_EQ(read_mock_completions(run.dev(), run.build(), 0, m), 2u) << "chunks to module " << m;
    }
    EXPECT_EQ(
        read_words(run.dev(), run.worker(0, 1).logical, dst_addr, kMcastBytes),
        std::vector<uint32_t>(kMcastBytes / 4, 0))
        << "the local module is not a destination";

    const auto log = read_words(run.dev(), run.worker(0, 0).logical, log_addr, 64);
    const uint32_t n = log[0];
    ASSERT_GE(n, 1u);
    ASSERT_LE(n, 15u) << "counter changed too often";
    // Preset to one credit per destination: 2 decrements bring it to 0.
    EXPECT_EQ(log[1], 2u) << "first sample must be the preset (one credit per destination)";
    uint32_t zeros = 0;
    for (uint32_t k = 0; k < n; k++) {
        EXPECT_LE(log[1 + k], 2u) << "sample " << k << ": counter over its preset (underflow?)";
        if (k > 0) {
            EXPECT_LT(log[1 + k], log[k]) << "sample " << k << ": counter went up";
        }
        zeros += log[1 + k] == 0 ? 1 : 0;
    }
    EXPECT_EQ(log[n], 0u);
    EXPECT_EQ(zeros, 1u) << "counter must reach 0 exactly once";
}

// 100 iterations of { 16 writes, then one atomic inc } to module 1. The receiver waits for the semaphore and checks
// that every one of the 16 buffers already holds this iteration's data, then clears them and acks the sender.
TEST_P(SaturnRouterSim, WritesThenAtomicOrdering) {
    constexpr uint32_t kBufs = 16;
    constexpr uint32_t kBufBytes = 1024;
    constexpr uint32_t kIterations = 100;
    SenderConfig c;
    c.send_bytes = kBufBytes;
    c.entry_bytes = kBufBytes;
    c.num_writes = kBufs;
    c.producer_entries = kBufs * kIterations;
    c.mode = kModeOrdering;
    c.aux1 = kIterations;
    SimRun run(devices_[0], GetParam(), c.num_modules, /*common_queue_enabled=*/false);
    const SaturnWorkerConnection& src = run.worker(0, 0);
    const SaturnWorkerConnection& dst = run.worker(1, 0);
    const uint32_t buf_addr = run.build().worker_user_base;
    const uint32_t sem_addr = buf_addr + kBufs * kBufBytes;
    const uint32_t ack_addr = local_words(run.dev());
    const uint32_t result_addr = local_words(run.dev());
    ASSERT_EQ(sem_addr % 16, 0u);
    c.aux0 = ack_addr;
    clear_words(run.dev(), dst.logical, buf_addr, kBufs * kBufBytes + 16);
    clear_words(run.dev(), dst.logical, result_addr, 32);
    clear_words(run.dev(), src.logical, ack_addr, 16);
    add_test_sender(run, c, buf_addr);
    run.add_kernel(
        "saturn_test_receiver",
        kReceiverKernel,
        {{"num_bytes", kBufBytes}, {"num_bufs", kBufs}},
        {{dst.logical,
          {buf_addr,
           sem_addr,
           kIterations,
           static_cast<uint32_t>(src.noc.x),
           static_cast<uint32_t>(src.noc.y),
           ack_addr,
           result_addr}}});
    run.run({sender_done(run)});
    run.expect_healthy();

    const auto result = read_words(run.dev(), dst.logical, result_addr, 24);
    EXPECT_EQ(result[0], kIterations) << "iterations checked";
    EXPECT_EQ(result[1], 0u) << "words missing when the semaphore was seen; first at iteration " << result[2]
                             << " buffer " << result[3] << " word " << result[4] << " value 0x" << std::hex
                             << result[5];
    EXPECT_EQ(read_words(run.dev(), dst.logical, sem_addr, 16), (std::vector<uint32_t>{kIterations, 0, 0, 0}));
}

// One 13057 B write (3 * 4352 + 1) to module 1: split into 4 chunks, lands byte for byte, nothing past the end.
TEST_P(SaturnRouterSim, SplitLargeWrite) {
    constexpr uint32_t kSplitBytes = 13057;
    constexpr uint32_t kEntryBytes = 13072;  // whole 16 B words for the DFB / producer
    static_assert(kSplitBytes == 3 * kMaxChunkBytes + 1);
    SenderConfig c;
    c.send_bytes = kSplitBytes;
    c.entry_bytes = kEntryBytes;
    SimRun run(devices_[0], GetParam(), c.num_modules, /*common_queue_enabled=*/false);
    const SaturnWorkerConnection& dst = run.worker(1, 0);
    const uint32_t dst_addr = run.build().worker_user_base;
    clear_words(run.dev(), dst.logical, dst_addr, kEntryBytes + 64);
    add_test_sender(run, c, dst_addr);
    run.run({sender_done(run)});
    run.expect_healthy();

    const auto words = pattern_words(0, 1, kEntryBytes);
    std::vector<uint8_t> want(kEntryBytes + 64, 0);
    std::memcpy(want.data(), words.data(), kSplitBytes);
    const auto got = read_bytes(run.dev(), dst.logical, dst_addr, kEntryBytes + 64);
    uint32_t bad = 0;
    uint32_t first_bad = 0;
    for (uint32_t b = 0; b < got.size(); b++) {
        if (got[b] != want[b] && bad++ == 0) {
            first_bad = b;
        }
    }
    EXPECT_EQ(bad, 0u) << "first bad byte at " << first_bad;
    EXPECT_EQ(read_mock_completions(run.dev(), run.build(), 0, 1), 4u) << "chunks";
}

// The mock reports an error on its 3rd completion (write 3 of 5, which it then does not perform). The host polls the
// router's status until SwqError, then lets the sender publish writes 4 and 5: the halted router must not deliver
// them. Finally the host clears the sender's undrainable transaction counters so it can exit, and tears down.
TEST_P(SaturnRouterSim, InjectedSwqErrorFailStops) {
    constexpr uint32_t kWrites = 5;
    constexpr uint32_t kBeforeError = 3;
    constexpr uint32_t kPollLimit = 2000000;
    constexpr uint32_t kSettleReads = 50000;
    SenderConfig c;
    c.num_writes = kWrites;
    c.num_entries = 8;  // the failed write's entry is never released
    c.mode = kModeErrorGate;
    c.aux1 = kBeforeError;
    SimRun run(devices_[0], GetParam(), c.num_modules, /*common_queue_enabled=*/false);
    run.set_options(0, SaturnMockOptions{.inject_error_on_seq = 3});
    const SaturnWorkerConnection& src = run.worker(0, 0);
    const SaturnWorkerConnection& dst = run.worker(1, 0);
    const uint32_t dst_addr = run.build().worker_user_base;
    const uint32_t gate_addr = local_words(run.dev());
    c.aux0 = gate_addr;
    clear_words(run.dev(), dst.logical, dst_addr, kWrites * kBytes);
    clear_words(run.dev(), src.logical, gate_addr, 32);
    add_test_sender(run, c, dst_addr);
    run.start();

    // Every host read also advances the simulator.
    auto poll = [&](auto&& done) {
        for (uint32_t i = 0; i < kPollLimit; i++) {
            if (done()) {
                return true;
            }
        }
        return false;
    };
    const bool failed = poll([&] { return read_saturn_router_status(run.dev(), run.build(), 0) != RouterStatus::Ok; });
    ASSERT_TRUE(failed) << "router never reported the injected error";
    EXPECT_EQ(read_saturn_router_status(run.dev(), run.build(), 0), RouterStatus::SwqError);
    write_words(run.dev(), src.logical, gate_addr, {1});
    const bool published = poll([&] { return read_words(run.dev(), src.logical, gate_addr + 16, 4)[0] != 0; });
    EXPECT_TRUE(published) << "sender never published the later writes";
    for (uint32_t i = 0; i < kSettleReads; i++) {
        read_saturn_router_status(run.dev(), run.build(), 1);
    }

    EXPECT_EQ(read_saturn_router_status(run.dev(), run.build(), 0), RouterStatus::SwqError);
    EXPECT_EQ(read_saturn_router_status(run.dev(), run.build(), 1), RouterStatus::Ok);
    EXPECT_EQ(read_saturn_mock_fault(run.dev(), run.build(), 0), 0u) << "an injected error is not a wrong-module fault";
    EXPECT_EQ(read_words(run.dev(), dst.logical, dst_addr, 2 * kBytes), pattern_words(0, 2, kBytes))
        << "writes before the error";
    for (uint32_t e = 2; e < kWrites; e++) {
        EXPECT_EQ(
            read_words(run.dev(), dst.logical, dst_addr + e * kBytes, kBytes), std::vector<uint32_t>(kBytes / 4, 0))
            << "write " << e + 1 << " must not be delivered";
    }

    // Release the sender (its failed and unsent transactions never get credits), then the DEs through the host
    // teardown: the mock exits on it, the halted router already has.
    clear_words(run.dev(), src.logical, run.build().worker_txn_counters_addr, run.build().worker_txn_counters_bytes);
    run.finish({sender_done(run)});
    EXPECT_EQ(read_saturn_router_status(run.dev(), run.build(), 0), RouterStatus::SwqError);
}

// Every module multicasts sequence-numbered writes of mixed sizes (one in 8 splits into two chunks) from two sender
// cores to the receiver core of every other module, with an atomic inc after every 4 writes, while every mock DMA
// delays its queues by seeded random step counts and the common queue is on (the queues fill and spill into it).
// Receivers check, as data arrives: (a) per (sender DM, receiver) sequence order, (b) every atomic only after the
// source's earlier writes landed, no corruption; mock_fault stays 0 and every router stays Ok.
TEST_P(SaturnRouterSim, OrderingStress) {
    using namespace saturn_stress;
    constexpr uint32_t kModules = 4;
    constexpr uint32_t kSendersPerModule = 2;
    constexpr uint32_t kWrites = 48;
    constexpr uint32_t kAtomicEvery = 4;
    constexpr uint32_t kDelayMaxSteps = 512;
    constexpr uint32_t kPayloadEntries = 8;  // writes in flight per sender
    constexpr uint32_t kSources = kModules * kSendersPerModule;
    constexpr uint32_t kReceiverWorker = kSendersPerModule;  // workers 0..1 send, worker 2 receives
    static_assert(kWrites % kAtomicEvery == 0 && kSources <= kMaxSources && kWrites <= kMaxWrites);

    SimRun run(devices_[0], GetParam(), kModules, /*common_queue_enabled=*/true);
    for (uint32_t m = 0; m < kModules; m++) {
        run.set_options(
            m,
            SaturnMockOptions{
                .module_relative_cores = true, .delay_max_steps = kDelayMaxSteps, .delay_seed = 0x5EED0000u + m});
    }
    const uint32_t buf_base = run.build().worker_user_base;
    const uint32_t sem_base = buf_base + kSources * kWrites * kStressSlotBytes;
    const uint32_t scratch = local_words(run.dev());  // coordinator done counter / receiver result
    const SaturnWorkerConnection& coordinator = run.worker(0, 0);
    const uint32_t total_done = kSources + kModules;

    NodeArgs producer_args;
    NodeArgs sender_args;
    NodeArgs receiver_args;
    for (uint32_t m = 0; m < kModules; m++) {
        const SaturnWorkerConnection& receiver = run.worker(m, kReceiverWorker);
        uint32_t src_mask = 0;
        for (uint32_t o = 0; o < kModules; o++) {
            for (uint32_t j = 0; j < kSendersPerModule; j++) {
                src_mask |= o != m ? 1u << (o * kSendersPerModule + j) : 0u;
            }
        }
        clear_words(run.dev(), receiver.logical, buf_base, sem_base + kSources * kSemStride - buf_base);
        clear_words(run.dev(), receiver.logical, scratch, 32);
        receiver_args.push_back(
            {receiver.logical,
             {buf_base,
              sem_base,
              src_mask,
              static_cast<uint32_t>(coordinator.noc.x),
              static_cast<uint32_t>(coordinator.noc.y),
              scratch,
              scratch}});
        for (uint32_t j = 0; j < kSendersPerModule; j++) {
            const uint32_t src = m * kSendersPerModule + j;
            const SaturnWorkerConnection& sender = run.worker(m, j);
            producer_args.push_back({sender.logical, {src}});
            std::vector<uint32_t> args = {
                (1u << kModules) - 1u,  // every module; the API strips the local one
                m,
                src,
                static_cast<uint32_t>(receiver.noc.x),  // module-relative: the receiver core of every module
                static_cast<uint32_t>(receiver.noc.y),
                buf_base,
                sem_base,
                static_cast<uint32_t>(coordinator.noc.x),
                static_cast<uint32_t>(coordinator.noc.y),
                scratch,
            };
            sender_args.push_back({sender.logical, args});
        }
    }
    clear_words(run.dev(), coordinator.logical, scratch, 16);
    run.add_sender(
        kStressSenderKernel,
        {{"num_bytes", kStressSlotBytes}, {"num_writes", kWrites}, {"pattern", 1}},
        {{"num_writes", kWrites}, {"atomic_every", kAtomicEvery}},
        kStressSlotBytes,
        kPayloadEntries,
        producer_args,
        sender_args);
    run.add_kernel(
        "saturn_test_stress_receiver",
        kStressReceiverKernel,
        {{"num_writes", kWrites}, {"atomic_every", kAtomicEvery}},
        receiver_args);
    // Every sender and receiver increments the coordinator's done counter when it is finished.
    run.run({{coordinator.logical, scratch, total_done}});
    run.expect_healthy();

    for (uint32_t m = 0; m < kModules; m++) {
        const CoreCoord receiver = run.worker(m, kReceiverWorker).logical;
        const auto r = read_words(run.dev(), receiver, scratch, 24);
        EXPECT_EQ(r[0], 1u) << "module " << m << " receiver did not see every write and atomic (passes " << r[5] << ")";
        // Backpressure really happened: full DMA queues spilled descriptors into the common queue.
        EXPECT_GT(
            read_words(
                run.dev(),
                run.build().modules[m].logical,
                run.build().shared_addr + offsetof(SoftDmaShared, common_wr),
                4)[0],
            0u)
            << "module " << m << " never spilled to the common queue";
        EXPECT_GT(r[5], 1u) << "module " << m << " receiver checked only after all data had landed";
        EXPECT_EQ(r[1], 0u) << "module " << m << " order violations; first 0x" << std::hex << r[4];
        EXPECT_EQ(r[2], 0u) << "module " << m << " atomics before earlier writes; first 0x" << std::hex << r[4];
        EXPECT_EQ(r[3], 0u) << "module " << m << " corrupt writes; first 0x" << std::hex << r[4];
        for (uint32_t src = 0; src < kSources; src++) {
            const uint32_t want = src / kSendersPerModule == m ? 0u : kWrites / kAtomicEvery;
            EXPECT_EQ(read_words(run.dev(), receiver, sem_base + src * kSemStride, 4)[0], want)
                << "module " << m << " semaphore of source " << src;
        }
    }
}

// Height-sharded L1 tile tensor of `rows` x `cols` bfloat16, shards of `shard_rows` rows over `cores`.
TensorSpec sharded_tile_spec(uint32_t rows, uint32_t cols, uint32_t shard_rows, const CoreRangeSet& cores) {
    return TensorSpec(
        Shape{1, 1, rows, cols},
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig(BufferType::L1, NdShardSpec{Shape{1, 1, shard_rows, cols}, cores})));
}

Buffer& device_buffer(const MeshTensor& tensor) {
    return *tensor.mesh_buffer().get_device_buffer(distributed::MeshCoordinate(0, 0));
}

// pull_all_gather -- the ttnn op's own program builder and kernels -- over the Saturn router on 3 mocked modules of one
// chip. Module m owns block m: a (1,1,128,64) bfloat16 input, height sharded 64 rows per shard over the module's first
// worker cores. Every module's (1,1,384,64) output replica (128-row shards, one per worker core, the same L1 address in
// every module so one multicast address names the same bytes everywhere) must equal the host concatenation of the
// three inputs. Chunks: min(4352 B payload cap, rest of input shard, rest of output shard) = 4352, 3840, 4352, 3840:
// two router-sized chunks that are not tile multiples, and two short ones that end an input shard.
TEST_P(SaturnRouterSim, PullAllGather3Modules) {
    namespace pag = ttnn::operations::ccl::pull_all_gather;
    constexpr uint32_t kModules = 3;
    constexpr uint32_t kRows = 128;
    constexpr uint32_t kCols = 64;
    constexpr uint32_t kInShardRows = 64;
    constexpr uint32_t kOutShardRows = 128;
    constexpr uint32_t kTensorCores = 3;  // the module's first worker cores; worker 0 also runs the op's kernels
    distributed::MeshDevice& mesh = *devices_[0];
    IDevice* dev = mesh.get_devices()[0];

    // The factory's AllToAll step: the Saturn router (and mock DMA) of every module.
    const SaturnRouterBuildResult router = pag::build_gather_router(dev, GetParam(), kModules);
    ASSERT_EQ(router.modules.size(), kModules);

    auto module_cores = [&](uint32_t m) {
        std::set<CoreRange> ranges;
        for (uint32_t c = 0; c < kTensorCores; c++) {
            const CoreCoord core = router.modules[m].workers.at(c).logical;
            ranges.insert(CoreRange(core, core));
        }
        return CoreRangeSet(ranges);
    };

    std::vector<MeshTensor> inputs;
    std::vector<MeshTensor> outputs;
    std::vector<std::vector<uint32_t>> input_words;
    for (uint32_t m = 0; m < kModules; m++) {
        inputs.push_back(
            MeshTensor::allocate_on_device(mesh, sharded_tile_spec(kRows, kCols, kInShardRows, module_cores(m))));
        Buffer& in = device_buffer(inputs.back());
        std::vector<uint32_t> words(in.size() / sizeof(uint32_t));
        for (uint32_t i = 0; i < words.size(); i++) {
            words[i] = (0x5Au << 24) | (m << 20) | i;
        }
        slow_dispatch::WriteToBuffer(in, words);
        input_words.push_back(std::move(words));

        const TensorSpec out_spec = sharded_tile_spec(kRows * kModules, kCols, kOutShardRows, module_cores(m));
        if (m == 0) {
            outputs.push_back(MeshTensor::allocate_on_device(mesh, out_spec));
        } else {
            // A view of the same L1 range on module m's cores; module 0's allocation reserves it in every L1 bank.
            const Buffer& first = device_buffer(outputs.front());
            distributed::DeviceLocalBufferConfig local{
                .page_size = out_spec.compute_page_size_bytes(),
                .buffer_type = BufferType::L1,
                .sharding_args = out_spec.compute_buffer_sharding_args(),
            };
            auto view = distributed::MeshBuffer::create(
                distributed::ReplicatedBufferConfig{.size = out_spec.compute_packed_buffer_size_bytes()},
                local,
                &mesh,
                first.address());
            outputs.push_back(MeshTensor::from_buffer(std::move(*view), out_spec));
        }
        Buffer& out = device_buffer(outputs.back());
        ASSERT_EQ(out.address(), device_buffer(outputs.front()).address());
        slow_dispatch::WriteToBuffer(out, std::vector<uint32_t>(out.size() / sizeof(uint32_t), 0));
    }

    std::set<CoreRange> sem_cores;
    for (uint32_t m = 0; m < kModules; m++) {
        const CoreCoord core = router.modules[m].workers[0].logical;
        sem_cores.insert(CoreRange(core, core));
    }
    const GlobalSemaphore barrier = CreateGlobalSemaphore(mesh, CoreRangeSet(sem_cores), 0, BufferType::L1);
    ASSERT_EQ(barrier.address() % 16, 0u) << "NoC atomics only hit word 0 of a 16 B block";
    // Each sender's done word, which the host polls before it raises router teardown.
    const GlobalSemaphore done = CreateGlobalSemaphore(mesh, CoreRangeSet(sem_cores), 0, BufferType::L1);

    const pag::GatherConfig config{
        .topology = tt::tt_fabric::Topology::AllToAll,
        .geometry = pag::make_chunk_geometry(inputs[0].tensor_spec(), outputs[0].tensor_spec(), kMaxChunkBytes),
        .num_producers = 4,
        .dfb_depth = 8,
    };
    EXPECT_EQ(config.geometry.txns_per_device, 4u);
    EXPECT_EQ(config.geometry.bytes_per_dma_txn, kMaxChunkBytes);

    std::vector<const MeshTensor*> in_ptrs;
    std::vector<const MeshTensor*> out_ptrs;
    for (uint32_t m = 0; m < kModules; m++) {
        in_ptrs.push_back(&inputs[m]);
        out_ptrs.push_back(&outputs[m]);
    }
    const auto done_addr = static_cast<uint32_t>(done.address());
    Program program = pag::make_saturn_mock_gather_program(
        mesh, router, config, in_ptrs, out_ptrs, static_cast<uint32_t>(barrier.address()), done_addr);
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh.shape()), std::move(program));
    distributed::EnqueueMeshWorkload(mesh.mesh_command_queue(), workload, /*blocking=*/false);
    std::vector<DoneWord> done_words;
    for (const auto& [core, addr] : pag::saturn_gather_done_words(router, done_addr)) {
        done_words.push_back({core, addr});
    }
    finish_with_host_teardown(mesh, router, done_words);

    for (uint32_t m = 0; m < kModules; m++) {
        EXPECT_EQ(read_saturn_router_status(dev, router, m), RouterStatus::Ok) << "module " << m;
        EXPECT_EQ(read_saturn_mock_fault(dev, router, m), 0u) << "module " << m;
    }
    const uint32_t block_words = config.geometry.block_bytes / sizeof(uint32_t);
    for (uint32_t m = 0; m < kModules; m++) {
        std::vector<uint32_t> got;
        slow_dispatch::ReadFromBuffer(device_buffer(outputs[m]), got);
        ASSERT_EQ(got.size(), kModules * block_words);
        for (uint32_t d = 0; d < kModules; d++) {
            uint32_t bad = 0;
            uint32_t first_bad = 0;
            for (uint32_t i = 0; i < block_words; i++) {
                if (got[d * block_words + i] != input_words[d][i] && bad++ == 0) {
                    first_bad = i;
                }
            }
            EXPECT_EQ(bad, 0u) << "module " << m << " replica, block " << d << ": first bad word " << first_bad
                               << " got 0x" << std::hex << got[d * block_words + first_bad] << " want 0x"
                               << input_words[d][first_bad];
        }
        EXPECT_EQ(
            read_words(dev, router.modules[m].workers[0].logical, static_cast<uint32_t>(barrier.address()), 4)[0], 0u)
            << "module " << m << " barrier must count every peer plus itself, then return to 0";
    }
}

INSTANTIATE_TEST_SUITE_P(
    Axes,
    SaturnRouterSim,
    ::testing::Values(MockModuleAxis::Column, MockModuleAxis::Row),
    [](const ::testing::TestParamInfo<MockModuleAxis>& info) {
        return info.param == MockModuleAxis::Column ? std::string("Column") : std::string("Row");
    });

}  // namespace
