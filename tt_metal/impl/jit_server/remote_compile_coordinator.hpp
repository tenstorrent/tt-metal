// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "impl/context/context_types.hpp"
#include "impl/jit_server/jit_compile_rpc_client.hpp"
#include "impl/jit_server/types.hpp"
#include <tt-umd/types/cluster_descriptor_types.hpp>

namespace tt::tt_metal {

// Input descriptor for one kernel to be compiled remotely.
// Built by program.cpp during kernel prep; consumed by the coordinator.
struct KernelCompileDescriptor {
    std::size_t kernel_hash = 0;
    jit_server::CompileRequest request;
    // Local file paths where the resulting ELF blobs should be written.
    std::vector<std::string> expected_elf_paths;
    // Parallel to expected_elf_paths: true when the target uses CONTIGUOUS_XIP loading and
    // needs <path>.xip.elf materialized alongside the ELF.
    std::vector<bool> expected_elf_is_xip;
};

// Orchestrates remote JIT compilation for a batch of kernels.
//
// One instance is created per ProgramImpl::compile invocation. It handles:
//   - Cross-invocation in-flight dedup (same kernel hash -> compile once)
//   - Upload-once firmware gate per (endpoint, build_key)
//   - Endpoint sharding (kernel_hash % N)
//   - Pipelined RPC sends during submit, batched response collection in finish
//   - ELF blob materialization to disk
//
// program.cpp prepares descriptors; this class owns all mechanics.
class RemoteCompileCoordinator {
public:
    RemoteCompileCoordinator(
        std::vector<std::string> endpoints, ContextId context_id, ChipId device_build_id, uint64_t build_key);
    // One firmware artifact the kernels of a build key link against, as the server needs it.
    struct FirmwareSource {
        std::string target_name;
        std::string path;  // the weakened firmware file on this host
        bool is_kernel_object = false;
    };
    // A coordinator that looks nothing up: the firmware artifacts of `build_key` are named by the caller. For kernel
    // builds queued by a dry run, which may run when the device, its build environment or its context are gone.
    RemoteCompileCoordinator(
        std::vector<std::string> endpoints, uint64_t build_key, std::vector<FirmwareSource> firmware);
    ~RemoteCompileCoordinator();

    RemoteCompileCoordinator(const RemoteCompileCoordinator&) = delete;
    RemoteCompileCoordinator& operator=(const RemoteCompileCoordinator&) = delete;

    enum class SubmitResult {
        Sent,          // This call owns the kernel and sent it to a server.
        Reused,        // This call owns the kernel and make_descriptor() found nothing to compile.
        Deduplicated,  // An earlier submission in this process owns the kernel.
    };

    // Submit a kernel for remote compilation.
    // Deduplicates against prior submissions (even from previous batches in this process).
    // Sends the RPC immediately for new kernels; deduped kernels just record the future.
    // make_descriptor() is invoked only by the owning caller. It returns std::nullopt when the
    // kernel's ELFs are already valid on disk, in which case nothing is sent.
    SubmitResult submit(
        std::size_t kernel_hash, const std::function<std::optional<KernelCompileDescriptor>()>& make_descriptor);

    // Collect all outstanding RPC responses, write ELF blobs to disk,
    // and wait for any dedup'd kernels to complete.
    void finish();

    // Forget every kernel this process has finished submitting, so its next submission owns it
    // again. Kernels still in flight are kept. Part of experimental::ClearKernelCache().
    static void clear_dedup_cache();

private:
    const jit_server::UploadFirmwareRequest& get_firmware_request();
    void ensure_firmware_uploaded(std::size_t endpoint_index);
    void ensure_session(std::size_t endpoint_index);
    void write_elf_blob(const std::string& path, const jit_server::ElfBlob& blob);

    // -- Configuration (immutable after construction) --
    std::vector<std::string> endpoints_;
    ContextId context_id_;
    ChipId device_build_id_;
    uint64_t build_key_;
    // When set, the firmware request is made from these and context_id_ / device_build_id_ are not read.
    std::optional<std::vector<FirmwareSource>> firmware_;

    // -- Per-batch state (between submit/finish) --
    // submit() is called sequentially from the program compile loop;
    // finish() runs after all submits complete.  No mutex needed.
    // What finish() needs once a request is sent. The request itself (preprocessed sources, target
    // recipes) is not kept: the RPC message holds the serialized copy.
    struct PendingKernel {
        std::size_t kernel_hash = 0;
        std::string kernel_name;
        std::vector<std::string> expected_elf_paths;
        // Parallel to expected_elf_paths: true when <path>.xip.elf must be written next to the ELF.
        std::vector<bool> expected_elf_is_xip;
        std::shared_ptr<std::promise<void>> dedup_promise;
    };
    std::vector<std::unique_ptr<jit_server::JitCompileRpcSession>> sessions_;
    std::vector<std::vector<PendingKernel>> pending_by_endpoint_;

    std::vector<std::shared_future<void>> submitted_;

    // -- Global state (persists across batches within the process) --
    static std::mutex s_dedup_mutex_;
    static std::unordered_map<std::size_t, std::shared_future<void>> s_dedup_cache_;

    static std::mutex s_fw_gate_mutex_;
    static std::unordered_map<std::string, std::shared_future<void>> s_fw_gate_;
    // Firmware request cache: built at most once per build_key.
    static std::unordered_map<uint64_t, jit_server::UploadFirmwareRequest> s_fw_cache_;
};

}  // namespace tt::tt_metal
