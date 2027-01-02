// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Marshaller: flatten a tt-metal Program/IDevice into the public POD. This is the ONLY
// place that reads private tt-metal types (ProgramImpl, Kernel, CircularBufferImpl, DFB,
// metal_SocDescriptor, HAL); the interpretation modules consume the POD alone. Reads mirror
// silicon's extraction 1:1 so the POD carries exactly what silicon feeds. Every consumer
// (program_model / kernel_defines / metal2_emit / device_map / cb_dfb_setup) reads this POD.

#include <filesystem>
#include "emule_descriptor_builder.hpp"

#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <type_traits>

#include "impl/buffers/circular_buffer.hpp"
#include "impl/buffers/semaphore.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_accessor.hpp"
#include "impl/dataflow_buffer/dataflow_buffer_impl.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/metal2_host_api/llk_metadata.hpp"
#include "impl/program/program_impl.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include "emule_device_map.hpp"              // NOC_NODE_ID_BITS
#include "emule_tile_geometry.hpp"           // resolve_tile_geometry, ResolvedTileGeometry
#include "host_sanitizers.hpp"               // emule_asan_enabled (host ASAN master switch)
#include "jit_build/build_env_manager.hpp"   // BuildEnvManager (kernel build-env defines)
#include "jit_build/jit_build_settings.hpp"  // NamedCTArgNamespaces, NamedRuntimeArgNamespaces
#include "jit_build/genfiles.hpp"            // jit_build_genfiles_descriptors
#include "jit_build/jit_build_options.hpp"   // JitBuildOptions
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unistd.h>
#include <tt-metalium/workload/legacy/kernel_types.hpp>  // DataMovementConfig/ComputeConfig, DataMovementProcessor

#include <tt-metalium/mesh/allocator.hpp>  // Allocator: device->allocator() bank queries below
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/data_formats/face_geometry.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>         // is_2d_fabric_config
#include "tt_metal/fabric/control_plane.hpp"  // get_fabric_node_id_from_physical_chip_id

namespace tt_emule {

using namespace tt::tt_metal;

namespace {

// Per-kernel thread count and the processor ids each thread runs as:
// - QuasarDataMovementKernel: one thread per DM processor (0..7).
// - QuasarComputeKernel: one thread per NEO engine (0..3), each running 4 TRISCs.
// - Other kernels: single thread at the kernel's processor type.
struct ProcIdList {
    std::vector<uint8_t> proc_ids;
    uint32_t num_threads;
};
ProcIdList compute_proc_ids_and_thread_count(
    Kernel& kernel,
    experimental::quasar::QuasarDataMovementKernel* qdm,
    experimental::quasar::QuasarComputeKernel* qck) {
    ProcIdList out{};
    out.num_threads = 1;
    if (qdm && !qdm->get_dm_processors().empty()) {
        for (const auto& proc : qdm->get_dm_processors()) {
            out.proc_ids.push_back(
                static_cast<uint8_t>(static_cast<std::underlying_type_t<std::remove_cvref_t<decltype(proc)>>>(proc)));
        }
        out.num_threads = static_cast<uint32_t>(qdm->get_dm_processors().size());
    } else if (qck) {
        std::set<uint8_t> neo_ids_seen;
        for (const auto& proc : qck->get_compute_processors()) {
            uint8_t neo_id = static_cast<uint8_t>(
                static_cast<std::underlying_type_t<std::remove_cvref_t<decltype(proc)>>>(proc) /
                experimental::quasar::QUASAR_NUM_COMPUTE_PROCESSORS_PER_TENSIX_ENGINE);
            if (neo_ids_seen.insert(neo_id).second) {
                out.proc_ids.push_back(neo_id);
            }
        }
        out.num_threads = static_cast<uint32_t>(neo_ids_seen.size());
    } else {
        out.proc_ids.push_back(static_cast<uint8_t>(kernel.get_kernel_processor_type(0)));
    }
    return out;
}

// The kernel's chlkc_descriptors.h as a silicon build generates it (Program::compile's prep_kernel), from its DFBs.
// prep_kernel also applies set_cb_data_fmt_and_tile; a Quasar compute kernel has no legacy CBs, so that adds nothing.
std::string generate_chlkc_descriptors(detail::ProgramImpl& impl, IDevice& device, Kernel& kernel) {
    const auto& env = MetalContext::instance(impl.get_context_id())
                          .build_env_manager()
                          .get_device_build_env(device.build_id())
                          .build_env;
    JitBuildOptions options(env);
    kernel.set_build_options(options);
    impl.set_dfb_data_fmt_and_tile(kernel.logical_coreranges(), options);
    // A directory of its own per call (mkdtemp): the same kernel compiled for two devices at once must not share,
    // and then delete, one scratch path.
    std::string dir = (std::filesystem::temp_directory_path() / "tt_emule_chlkc_XXXXXX").string();
    TT_FATAL(
        ::mkdtemp(dir.data()) != nullptr,
        "emule: cannot create a scratch directory for kernel {}'s chlkc_descriptors.h: {}",
        kernel.name(),
        std::strerror(errno));
    // Removes the directory however this returns, including when generation throws.
    struct RemoveDir {
        const std::string& dir;
        ~RemoveDir() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
            if (ec) {
                log_warning(tt::LogMetal, "emule: cannot remove scratch directory {}: {}", dir, ec.message());
            }
        }
    } remove_dir{dir};
    options.path = dir + "/";
    jit_build_genfiles_descriptors(env, options);
    std::ifstream in(options.path + "chlkc_descriptors.h");
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    TT_FATAL(!text.empty(), "emule: no chlkc_descriptors.h generated for kernel {}", kernel.name());
    return text;
}

}  // namespace

// ── SocView: SoC geometry, bank maps, and the HAL/arch reads the interpretation modules need.
SocView build_soc_view(IDevice* device, Program& program) {
    auto& ctx = MetalContext::instance();
    // Fabric routing identity (mesh/chip id + ROUTING_TABLE addr) is per program-context; the rest
    // of the SoC view is program-invariant.
    auto& prog_ctx = MetalContext::instance(program.impl().get_context_id());
    auto& cluster = ctx.get_cluster();
    const auto& msoc = cluster.get_soc_desc(device->id());
    const auto& hw = ctx.hal();

    SocView v;
    v.arch = static_cast<uint32_t>(cluster.arch());
    v.fabric_2d = tt::tt_fabric::is_2d_fabric_config(ctx.get_fabric_config());

    // DRAM views: per-view [NOC0,NOC1] preferred worker coord + address offset.
    const uint32_t num_views = static_cast<uint32_t>(msoc.get_num_dram_views());
    for (uint32_t view = 0; view < num_views; ++view) {
        DramView dv;
        auto dc0 = msoc.get_preferred_worker_core_for_dram_view(static_cast<int>(view), 0);
        auto dc1 = msoc.get_preferred_worker_core_for_dram_view(static_cast<int>(view), 1);
        dv.noc_xy[0] = (static_cast<uint32_t>(dc0.y) << NOC_NODE_ID_BITS) | static_cast<uint32_t>(dc0.x);
        dv.noc_xy[1] = (static_cast<uint32_t>(dc1.y) << NOC_NODE_ID_BITS) | static_cast<uint32_t>(dc1.x);
        dv.address_offset = static_cast<uint32_t>(msoc.get_address_offset(static_cast<int>(view)));
        v.dram_views.push_back(dv);
    }

    // L1 banks: logical core + virtual noc_xy per bank (allocator distribution).
    const auto& allocator = device->allocator();
    const uint32_t nbanks = allocator->get_num_banks(BufferType::L1);
    for (uint32_t b = 0; b < nbanks; ++b) {
        auto logical = allocator->get_logical_core_from_bank_id(b);
        auto virt = device->virtual_core_from_logical_core(logical, tt::CoreType::WORKER);
        L1Bank bank;
        bank.logical_x = logical.x;
        bank.logical_y = logical.y;
        bank.noc_xy = (static_cast<uint32_t>(virt.y) << NOC_NODE_ID_BITS) | static_cast<uint32_t>(virt.x);
        v.l1_banks.push_back(bank);
    }

    v.dram_alignment = hw.get_alignment(tt::tt_metal::HalMemType::DRAM);
    v.l1_alignment = hw.get_alignment(tt::tt_metal::HalMemType::L1);
    v.arch_num_circular_buffers = hw.get_num_dataflow_buffers();
    v.num_semaphores = tt::tt_metal::NUM_SEMAPHORES;
    v.has_tile_counter_registers = hw.has_tile_counter_registers();

    const uint32_t pct_count = hw.get_programmable_core_type_count();
    for (uint32_t pct = 0; pct < pct_count; ++pct) {
        auto ct = hw.get_programmable_core_type(pct);
        PctInfo p;
        p.core_type = static_cast<uint32_t>(ct);
        // Only the TENSIX routing-table addr is consumed (setup_core_state's fabric-identity write);
        // get_dev_addr(ROUTING_TABLE) may be undefined for other core types. Program-context addr.
        if (ct == HalProgrammableCoreType::TENSIX) {
            p.routing_table_addr =
                static_cast<uint32_t>(prog_ctx.hal().get_dev_addr(ct, HalL1MemAddrType::ROUTING_TABLE));
        }
        v.pcts.push_back(p);
    }
    const auto fabric_node = prog_ctx.get_control_plane().get_fabric_node_id_from_physical_chip_id(device->id());
    v.mesh_id = static_cast<uint32_t>(*fabric_node.mesh_id);
    v.chip_id = static_cast<uint32_t>(fabric_node.chip_id);
    return v;
}

// ── EmuleProgramDescriptor: mirrors collect_kernels / init_core_* / semaphores reads.
// CB and DFB geometry resolve to the same 7 POD fields; one converter keeps them identical so a field
// added to one and not the other can't give CBs and DFBs different EMULE_TILE_* values (one-home rule).
static ResolvedGeom to_resolved_geom(const tt::tt_metal::emule::ResolvedTileGeometry& g, tt::DataFormat fmt) {
    return ResolvedGeom{
        g.tile.get_tile_size(fmt),
        g.tile.get_height(),
        g.tile.get_width(),
        g.face_r_dim,
        g.num_faces,
        g.partial_face,
        g.narrow_tile};
}

// Per-core CB / DFB / semaphore setup (init_core_cb_sync / allocate_dfbs_on_core / init_core_semaphores)
// plus the semaphore table: everything setup_core_state reads on each dispatch.
static void fill_core_state(Program& program, EmuleProgramDescriptor& pd) {
    auto& impl = program.impl();
    // logical_cores() returns one vector per programmable core type; the outer index IS the pct.
    const auto logical_cores = impl.logical_cores();
    // Creation order is the order prep_kernel's set_cb/dfb_data_fmt_and_tile visit them.
    std::unordered_map<const void*, uint32_t> cb_creation_index, dfb_creation_index;
    for (const auto& cb : impl.circular_buffers()) {
        cb_creation_index.emplace(cb.get(), cb_creation_index.size());
    }
    for (const auto& dfb : impl.dataflow_buffers()) {
        dfb_creation_index.emplace(dfb.get(), dfb_creation_index.size());
    }
    for (uint32_t pct = 0; pct < logical_cores.size(); ++pct) {
        for (const tt::tt_metal::CoreCoord& core : logical_cores[pct]) {
            CoreDescriptor cs;
            cs.programmable_core_type = pct;
            cs.logical_x = core.x;
            cs.logical_y = core.y;

            for (const auto& cb : impl.circular_buffers_on_core(core)) {
                if (!cb) {
                    continue;
                }
                CbDescriptor cd;
                // A compile (fast dispatch, or slow dispatch's eager compile) builds the descriptor before allocation;
                // address_valid says so, and tt-emule refuses a launch from such a descriptor.
                cd.address = cb->is_allocated() ? cb->address() : 0;
#ifdef TT_EMULE_CB_DESCRIPTOR_HAS_ADDRESS_VALID
                cd.address_valid = cb->is_allocated();
#endif
                cd.total_size = cb->size();
                cd.globally_allocated = cb->globally_allocated();
                cd.creation_index = cb_creation_index.at(cb.get());
                for (uint8_t idx : cb->local_buffer_indices()) {
                    CbBuffer b;
                    b.index = idx;
                    b.page_size = cb->page_size(idx);
                    b.num_pages = cb->num_pages(idx);
                    cd.buffers.push_back(std::move(b));
                }
                // set_cb_data_fmt_and_tile's slots: every buffer index, local and remote. Silicon's
                // tile/face precedence is applied here (marshaller has the live Tile).
                for (uint8_t idx : cb->buffer_indices()) {
                    const auto fmt = cb->data_format(idx);
                    const auto& tile = cb->tile(idx);
                    const auto& face = cb->unpack_face_geometry(idx);
                    cd.geom_slots.push_back(CbGeomSlot{
                        idx,
                        static_cast<uint32_t>(fmt),
                        tile.has_value() || face.has_value(),
                        to_resolved_geom(tt::tt_metal::emule::resolve_tile_geometry(tile, face), fmt)});
                }
                cs.cbs.push_back(std::move(cd));
            }

            for (const auto& dfb : impl.dataflow_buffers_on_core(core)) {
                if (!dfb) {
                    continue;
                }
                const auto& c = dfb->config;
                DfbDescriptor dd;
                dd.device_slot = dfb->device_slot;
                dd.creation_index = dfb_creation_index.at(dfb.get());
                dd.entry_size = c.entry_size;
                dd.num_entries = c.num_entries;
                dd.num_producers = c.num_producers;
                dd.num_consumers = c.num_consumers;
                dd.producer_risc_mask = c.producer_risc_mask;
                dd.consumer_risc_mask = c.consumer_risc_mask;
                dd.cap = static_cast<AccessPattern>(static_cast<uint8_t>(c.cap));
                dd.data_format = static_cast<uint32_t>(c.data_format);
                // Only valid-format DFBs feed the geometry tables (build_kernel_defines skips Invalid).
                // Face layout lives on Tile; DFB no longer carries a separate unpack FaceGeometry.
                if (c.data_format != tt::DataFormat::Invalid) {
                    const tt::tt_metal::emule::ResolvedTileGeometry g =
                        tt::tt_metal::emule::resolve_tile_geometry(c.tile, std::nullopt);
                    dd.geom = to_resolved_geom(g, c.data_format);
                    dd.sets_tile_dims = c.tile.has_value();
                }
                auto cl = dfb->core_lookup_.find(core);
                dd.has_finalize = (cl != dfb->core_lookup_.end());
                dd.finalize_l1_offset = dd.has_finalize ? cl->second.second : 0;  // 0-based L1 offset
                cs.dfbs.push_back(std::move(dd));
            }

            for (const auto& sem : impl.semaphores()) {
                if (sem.initialized_on_logical_core(core)) {
                    cs.semaphore_ids.push_back(sem.id());
                }
            }
            pd.cores.push_back(std::move(cs));
        }
    }

    for (const auto& sem : impl.semaphores()) {
        SemaphoreDescriptor sd;
        sd.id = sem.id();
        sd.initial_value = sem.initial_value();
        pd.semaphores.push_back(sd);
    }
}

EmuleProgramDescriptor build_emule_descriptor(Program& program, IDevice* device) {
    auto& impl = program.impl();  // non-const: get_kernels/get_kernel_groups/get_program_config_sizes
    auto& metal_context = MetalContext::instance(impl.get_context_id());
    const auto& hw = metal_context.hal();
    const tt::ARCH arch = metal_context.get_cluster().arch();
    const auto& rtoptions = MetalEnvAccessor(metal_context.get_env()).impl().get_rtoptions();
    std::string quasar_arch_include;
    if (arch == tt::ARCH::QUASAR) {
        auto variant = metal_context.get_cluster().get_quasar_ip_variant();
        const std::string lower_variant = [&]() {
            std::string result = std::string(enchantum::to_string(variant));
            std::transform(result.begin(), result.end(), result.begin(), ::tolower);
            return result;
        }();
        const std::string dir = rtoptions.get_root_dir() + "tt_metal/tt-llk/tt_llk_quasar/arch/" + lower_variant;
        if (std::filesystem::is_directory(dir)) {
            quasar_arch_include = dir;
        }
    }

    EmuleProgramDescriptor pd;
    pd.config.context_id = static_cast<uint32_t>(impl.get_context_id().get());
    pd.config.asan_enabled = tt::tt_metal::emule::emule_asan_enabled();
    pd.config.build_env_defines =
        metal_context.build_env_manager().get_device_build_env(device->build_id()).build_env.get_defines();

    // Per (programmable core type, logical core) -> the kernels placed there with resolved launch
    // offsets + unique RTA; stitched into each CoreDescriptor below. pct is part of the key because a
    // worker and an ethernet core can share a logical (x,y) and must not merge their kernels.
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::vector<CoreKernel>> core_kernels;

    [[maybe_unused]] bool build_state_defines_copied = false;
    const uint32_t pct_count = hw.get_programmable_core_type_count();
    for (uint32_t pct = 0; pct < pct_count; ++pct) {
        pd.config.sem_offset.push_back(impl.get_program_config(pct).sem_offset);

        for (auto& [handle, kptr] : impl.get_kernels(pct)) {
            if (!kptr) {
                continue;
            }
            Kernel& k = *kptr;
            KernelDescriptor kd;
            kd.id = handle;
            kd.compile_time_args = k.compile_time_args();
            kd.named_compile_time_args = k.named_compile_time_args();
            kd.common_runtime_args = k.common_runtime_args();
            kd.programmable_core_type = static_cast<uint32_t>(k.get_kernel_programmable_core_type());

            // source (raw KernelSource; path resolution stays in the consumer)
            const auto& ksrc = k.kernel_source();
            kd.source.is_file = (ksrc.source_type_ == KernelSource::FILE_PATH);
            kd.source.path = ksrc.path_;
            kd.source.inline_src = ksrc.source_;
            k.process_include_paths([&kd](const std::string& p) { kd.include_paths.push_back(p); });
            k.process_named_ct_arg_namespaces([&kd](const NamedCTArgNamespaces& ns) {
                for (const auto& [name, entries] : ns) {
                    kd.named_ct_arg_namespaces[name] = entries;
                }
            });
            k.process_named_runtime_args([&kd](const NamedRuntimeArgNamespaces& ns) {
                for (const auto& [name, entries] : ns) {
                    auto& out = kd.named_runtime_arg_namespaces[name];
                    for (const auto& e : entries) {
                        out.push_back(NamedRtEntry{e.field, e.index, e.length, static_cast<uint32_t>(e.dispatch)});
                    }
                }
            });
            k.process_defines([&kd](const std::string& dk, const std::string& dv) { kd.defines[dk] = dv; });
            // The defines jit_build adds to every kernel build from its build state. They are the same for every
            // build state, so tt-emule gets them once and picks what it implements.
            auto build_state_recipe = [&]() {
                return metal_context.build_env_manager()
                    .get_kernel_build_state(
                        device->build_id(),
                        hw.get_programmable_core_type_index(k.get_kernel_programmable_core_type()),
                        enchantum::to_underlying(k.get_kernel_processor_class()),
                        k.get_kernel_processor_type(0))
                    .export_target_recipe(nullptr);
            };
#ifdef TT_EMULE_PROGRAM_CONFIG_HAS_BUILD_STATE_DEFINES
            if (!build_state_defines_copied) {
                for (const auto& flag : build_state_recipe().defines) {
                    pd.config.build_state_defines += flag + " ";
                }
                build_state_defines_copied = true;
            }
#else
            for (const auto& flag : build_state_recipe().defines) {
                for (const std::string_view name : {"DISPATCH_MESSAGE_ADDR", "FDS_SIGNALLING"}) {
                    const std::string prefix = "-D" + std::string(name);
                    if (flag.starts_with(prefix) && (flag.size() == prefix.size() || flag[prefix.size()] == '=')) {
                        kd.defines[std::string(name)] =
                            flag.size() == prefix.size() ? "" : flag.substr(prefix.size() + 1);
                    }
                }
            }
#endif
            if (!k.get_full_kernel_name().empty()) {
                kd.elf_paths = k.elf_paths_by_processor_index(
                    *device,
                    metal_context.build_env_manager()
                        .get_device_build_env(device->build_id())
                        .build_env.get_out_kernel_root_path());
            }
            if (!quasar_arch_include.empty()) {
                kd.include_paths.insert(kd.include_paths.begin(), quasar_arch_include);
            }
            kd.is_compute = (k.get_kernel_processor_class() == HalProcessorClassType::COMPUTE);
            {
                const auto cfg = k.config();
                if (const auto* dc = std::get_if<DataMovementConfig>(&cfg)) {
                    kd.dm_processor = static_cast<uint32_t>(dc->processor);
                }
                if (const auto* cc = std::get_if<ComputeConfig>(&cfg)) {
                    kd.has_compute_config = true;
                    kd.fp32_dest_acc_en = cc->fp32_dest_acc_en;
                    kd.dst_full_sync_en = cc->dst_full_sync_en;
                    kd.math_fidelity = static_cast<uint32_t>(cc->math_fidelity);
                    for (const auto m : cc->unpack_to_dest_mode) {
                        kd.unpack_to_dest_mode.push_back(static_cast<uint8_t>(m));
                    }
                } else if (const auto* qc = std::get_if<experimental::quasar::QuasarComputeConfig>(&cfg)) {
                    // Quasar carries the same compute scalars on its own config type.
                    kd.has_compute_config = true;
                    kd.fp32_dest_acc_en = qc->fp32_dest_acc_en;
                    kd.dst_full_sync_en = qc->dst_full_sync_en;
                    kd.math_fidelity = static_cast<uint32_t>(qc->math_fidelity);
                    for (const auto m : qc->unpack_to_dest_mode) {
                        kd.unpack_to_dest_mode.push_back(static_cast<uint8_t>(m));
                    }
                }
            }
            {
                // COMPILE_FOR_* selection index + the PROCESSOR_INDEX define value (collect_kernels). An ethernet
                // kernel is data movement on its own core type (EthernetKernel is not a DataMovementKernel).
                auto* dm_kernel = dynamic_cast<DataMovementKernel*>(&k);
                auto* eth_kernel = dynamic_cast<EthernetKernel*>(&k);
                auto* de_kernel = dynamic_cast<experimental::quasar::DispatchEngineKernel*>(&k);
                kd.is_data_movement = (dm_kernel != nullptr || eth_kernel != nullptr || de_kernel != nullptr);
                uint32_t proc_type_idx = 0;
                if (dm_kernel != nullptr &&
                    std::get<DataMovementConfig>(dm_kernel->config()).processor == DataMovementProcessor::RISCV_1) {
                    proc_type_idx = 1;
                }
                if (de_kernel != nullptr) {
                    proc_type_idx = de_kernel->get_kernel_processor_type(0);
                    kd.dm_processor = proc_type_idx;
                }
                if (eth_kernel != nullptr) {
                    const auto processor = std::get<EthernetConfig>(eth_kernel->config()).processor;
                    kd.dm_processor = static_cast<uint32_t>(processor);
                    proc_type_idx = static_cast<uint32_t>(processor);
                }
                if (eth_kernel != nullptr || de_kernel != nullptr) {
                    // Silicon's JIT takes an ethernet or dispatch-engine build's per-RISC macros (COMPILE_FOR_ERISC,
                    // COMPILE_FOR_DISPATCH_ENGINE, ...) from HAL.
                    for (const auto& define : hw.get_jit_build_query().defines(
                             {false,
                              k.get_kernel_programmable_core_type(),
                              HalProcessorClassType::DM,
                              proc_type_idx,
                              rtoptions})) {
                        const auto eq = define.find('=');
                        const std::string name = define.substr(0, eq);
                        if (name == "PROCESSOR_INDEX" || name == "PROGRAMMABLE_CORE_TYPE") {
                            continue;  // collect_kernels sets these for every kernel
                        }
                        kd.defines[name] = eq == std::string::npos ? "1" : define.substr(eq + 1);
                    }
                }
                kd.compile_processor_index = hw.get_processor_index(
                    k.get_kernel_programmable_core_type(), k.get_kernel_processor_class(), proc_type_idx);
            }
            {
                auto* qdm = dynamic_cast<experimental::quasar::QuasarDataMovementKernel*>(&k);
                auto* qck = dynamic_cast<experimental::quasar::QuasarComputeKernel*>(&k);
                ProcIdList procs = compute_proc_ids_and_thread_count(k, qdm, qck);
                kd.proc_ids.assign(procs.proc_ids.begin(), procs.proc_ids.end());
                kd.num_threads = procs.num_threads;
                kd.is_quasar_compute = kd.is_compute && (qck != nullptr);
                kd.rvv_enabled = k.get_rvv_enabled();
            }
            if (kd.is_quasar_compute) {
                kd.chlkc_descriptors = generate_chlkc_descriptors(impl, *device, k);
            }
            // Metal 2.0 binding handles (mirror build_metal2_snapshot).
            kd.bindings.is_metal2 = k.is_metal2_kernel();
            kd.bindings.rta_names = k.get_runtime_arg_names();
            kd.bindings.crta_names = k.get_common_runtime_arg_names();
            k.process_dataflow_buffer_binding_handles([&kd, arch](
                                                          const std::string& name,
                                                          uint16_t id,
                                                          bool is_relay,
                                                          uint8_t pipe,
                                                          const std::optional<LLKMetadata>& llk,
                                                          uint8_t pap,
                                                          uint8_t cap,
                                                          uint8_t /*trisc_roles*/) {
                kd.bindings.dfb.push_back(
                    DfbBinding{name, id, is_relay, pipe, llk ? serialize_llk_metadata(*llk, arch) : "", pap, cap});
            });
            k.process_semaphore_binding_handles(
                [&kd](const std::string& name, uint16_t id, auto scope, uint32_t harts) {
                    kd.bindings.sem.push_back(
                        SemBinding{name, id, static_cast<tt_emule::SemScope>(static_cast<uint8_t>(scope)), harts});
                });
            k.process_tensor_binding_handles([&kd, arch](
                                                 const std::string& name,
                                                 uint32_t cta_off,
                                                 bool is_per_node,
                                                 uint32_t addr_offset,
                                                 uint32_t /*num_rt*/,
                                                 const LLKMetadata& llk,
                                                 std::optional<uint32_t> page_check_rta_offset) {
                // num_rt needs no handling: crta_vararg_offset (below) already counts those words.
                // The emulator embeds the llk string as the token's whole constructor argument list.
                kd.bindings.tensor.push_back(TensorBinding{
                    name,
                    cta_off,
                    addr_offset,
                    tensor_binding_token_args(llk, page_check_rta_offset, arch),
                    is_per_node});
            });
            k.process_prefetcher_pipe_binding_handles([&kd](const std::string& name, uint8_t prefetcher_pipe_id) {
                kd.bindings.prefetcher_pipe.push_back(PrefetcherPipeBinding{name, prefetcher_pipe_id});
            });
            k.process_scratchpad_binding_handles([&kd, arch](
                                                     const std::string& name,
                                                     uint32_t size_bytes,
                                                     uint32_t addr_crta_word,
                                                     const std::optional<LLKMetadata>& llk) {
                kd.bindings.scratch.push_back(
                    ScratchBinding{name, size_bytes, addr_crta_word, llk ? serialize_llk_metadata(*llk, arch) : ""});
            });
            k.process_global_semaphore_binding_handles([&kd](const std::string& name, uint32_t addr_crta_word) {
                kd.bindings.global_sem.push_back(GlobalSemBinding{name, addr_crta_word});
            });
            k.process_fabric_connection_binding_handles(
                [&kd](const std::string& name, uint32_t rta_word, uint32_t num_targets) {
                    kd.bindings.fabric_connection.push_back(FabricConnectionBinding{name, rta_word, num_targets});
                });
            kd.bindings.crta_vararg_offset = k.get_crta_layout().vararg_section_offset;
            kd.bindings.rta_vararg_offset = k.get_rta_layout().vararg_section_offset;
            {
                const KernelArrayArgs& arrays = k.get_array_args();
                for (const auto& a : arrays.runtime) {
                    kd.bindings.array_args.runtime.push_back(ArrayArg{a.name, a.word_offset, a.size});
                }
                for (const auto& a : arrays.common_runtime) {
                    kd.bindings.array_args.common_runtime.push_back(ArrayArg{a.name, a.word_offset, a.size});
                }
                kd.bindings.array_args.compile_time = arrays.compile_time;
            }
            k.process_tensor_binding_sequences([&kd](const std::string& name, const std::vector<std::string>& members) {
                kd.bindings.tensor_sequences.push_back(TensorBindingSequence{name, members});
            });
            kd.bindings.compile_time_vararg_count = k.get_compile_time_vararg_count();
            for (const auto& r : k.core_range_set().ranges()) {
                kd.core_ranges.push_back(
                    {static_cast<uint32_t>(r.start_coord.x),
                     static_cast<uint32_t>(r.start_coord.y),
                     static_cast<uint32_t>(r.end_coord.x),
                     static_cast<uint32_t>(r.end_coord.y)});
            }
            pd.kernel_order.push_back(kd.id);
            pd.kernels.emplace(kd.id, std::move(kd));
        }

        // Resolve each (kernel, core) launch offset + unique RTA — the KernelGroup launch_msg read,
        // done here so collect_kernels needs no firmware/KG access. Mirrors collect_kernels' core loop:
        // key by (kernel, core) because a kernel on cores across KGs has distinct launch layouts.
        std::map<std::pair<uint32_t, std::pair<uint32_t, uint32_t>>, KernelGroup*> k2kg;
        for (const auto& kg : impl.get_kernel_groups(pct)) {
            if (!kg) {
                continue;
            }
            for (const auto& cr : kg->core_ranges.ranges()) {
                for (auto x = cr.start_coord.x; x <= cr.end_coord.x; ++x) {
                    for (auto y = cr.start_coord.y; y <= cr.end_coord.y; ++y) {
                        for (auto kid : kg->kernel_ids) {
                            k2kg.emplace(
                                std::make_pair(
                                    static_cast<uint32_t>(kid),
                                    std::make_pair(static_cast<uint32_t>(x), static_cast<uint32_t>(y))),
                                kg.get());
                        }
                    }
                }
            }
        }
        for (auto& [kernel_id, kptr] : impl.get_kernels(pct)) {
            if (!kptr) {
                continue;
            }
            Kernel& k = *kptr;
            const uint32_t processor_index = hw.get_processor_index(
                k.get_kernel_programmable_core_type(), k.get_kernel_processor_class(), k.get_kernel_processor_type(0));
            for (const auto& cr : k.core_range_set().ranges()) {
                for (auto x = cr.start_coord.x; x <= cr.end_coord.x; ++x) {
                    for (auto y = cr.start_coord.y; y <= cr.end_coord.y; ++y) {
                        CoreKernel ck;
                        ck.kernel = static_cast<uint32_t>(kernel_id);
                        auto it = k2kg.find(std::make_pair(
                            static_cast<uint32_t>(kernel_id),
                            std::make_pair(static_cast<uint32_t>(x), static_cast<uint32_t>(y))));
                        if (it != k2kg.end()) {
                            auto kc = it->second->launch_msg.view().kernel_config();
                            ck.kernel_config_base = static_cast<uint32_t>(kc.kernel_config_base()[pct]);
                            auto rta = kc.rta_offset()[processor_index];
                            ck.rta_offset = rta.rta_offset();
                            ck.crta_offset = rta.crta_offset();
                            ck.remote_cb_offset = static_cast<uint16_t>(kc.remote_cb_offset());
                            ck.min_remote_cb_start_index = static_cast<uint32_t>(kc.min_remote_cb_start_index());
                        }
                        const tt::tt_metal::CoreCoord lc(x, y);
                        if (k.cores_with_runtime_args().count(lc) != 0) {
                            const auto& ra = k.runtime_args(lc);
                            ck.unique_rt_args.assign(ra.begin(), ra.end());
                        }
                        core_kernels[std::make_tuple(pct, static_cast<uint32_t>(x), static_cast<uint32_t>(y))]
                            .push_back(std::move(ck));
                    }
                }
            }
        }
    }

    fill_core_state(program, pd);
    for (CoreDescriptor& cs : pd.cores) {
        auto ck_it = core_kernels.find(std::make_tuple(cs.programmable_core_type, cs.logical_x, cs.logical_y));
        if (ck_it != core_kernels.end()) {
            cs.kernels = std::move(ck_it->second);
        }
    }
    return pd;
}

EmuleProgramDescriptor build_core_state_descriptor(Program& program) {
    EmuleProgramDescriptor pd;
    fill_core_state(program, pd);
    return pd;
}

}  // namespace tt_emule
