// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include "tt_metal/detail/reports/memory_reporter.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <utility>
#include <enchantum/enchantum.hpp>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include "tt_metal/impl/allocator/allocator.hpp"
#include "impl/context/context_types.hpp"
#include "impl/context/metal_context.hpp"

namespace fs = std::filesystem;

namespace tt::tt_metal::detail {

namespace {
fs::path metal_reports_dir(ContextId context_id) {
    const auto& rtoptions = MetalContext::instance(context_id).rtoptions();
    return fs::path(rtoptions.get_logs_dir()) / "generated" / "reports";
}
}  // namespace

std::atomic<bool> MemoryReporter::is_enabled_ = false;

MemoryReporter::~MemoryReporter() {
    if (this->program_l1_usage_summary_report_.is_open()) {
        this->program_l1_usage_summary_report_.close();
    }
    if (this->program_memory_usage_summary_report_.is_open()) {
        this->program_memory_usage_summary_report_.close();
    }
    if (this->program_detailed_memory_usage_report_.is_open()) {
        this->program_detailed_memory_usage_report_.close();
    }
}

void write_headers(
    std::ofstream& memory_usage_summary_report, std::ofstream& l1_usage_summary_report, bool add_program_id) {
    l1_usage_summary_report << "This report indicates available space for interleaving L1 buffers\n";
    if (add_program_id) {
        l1_usage_summary_report << "Program ID";
        memory_usage_summary_report << "Program ID";
    }
    l1_usage_summary_report << ", Largest Contiguous Free Block (B), Total Free L1 Space (B)\n";
    memory_usage_summary_report
        << ", Total Allocatable Size (B), Total Allocated (B), Total Free (B), Largest Free Block (B)\n";
}

void write_memory_usage(
    const AllocatorImpl& allocator,
    const BufferType& buffer_type,
    std::ofstream& memory_usage_summary_report,
    std::ofstream& detailed_memory_usage_report,
    std::ofstream& l1_usage_summary_report) {
    auto num_banks = allocator.get_num_banks(buffer_type);
    auto stats = allocator.get_statistics(buffer_type);
    memory_usage_summary_report << "," << stats.total_allocatable_size_bytes << "," << stats.total_allocated_bytes
                                << "," << stats.total_free_bytes << "," << stats.largest_free_block_bytes << "\n";

    detailed_memory_usage_report << "," << reflect::enum_name(buffer_type) << "\n"
                                 << ",Total allocatable (B):," << (stats.total_allocatable_size_bytes * num_banks)
                                 << "\n"
                                 << ",Total allocated (B):," << (stats.total_allocated_bytes * num_banks) << "\n"
                                 << ",Total free (B):," << (stats.total_free_bytes * num_banks) << "\n";
    allocator.dump_memory_blocks(buffer_type, detailed_memory_usage_report);

    if (buffer_type == BufferType::L1) {
        l1_usage_summary_report << "," << stats.largest_free_block_bytes << ","
                                << (stats.largest_free_block_bytes * num_banks) << "\n";
    }
}

void populate_reports(
    const AllocatorImpl& allocator,
    std::ofstream& memory_usage_summary_report,
    std::ofstream& detailed_memory_usage_report,
    std::ofstream& l1_usage_summary_report) {
    write_memory_usage(
        allocator, BufferType::DRAM, memory_usage_summary_report, detailed_memory_usage_report, l1_usage_summary_report);

    write_memory_usage(
        allocator, BufferType::L1, memory_usage_summary_report, detailed_memory_usage_report, l1_usage_summary_report);

    write_memory_usage(
        allocator,
        BufferType::L1_SMALL,
        memory_usage_summary_report,
        detailed_memory_usage_report,
        l1_usage_summary_report);
}

void MemoryReporter::flush_program_memory_usage(
    uint64_t program_id, ContextId context_id, const AllocatorImpl& allocator) {
    if (not this->program_memory_usage_summary_report_.is_open()) {
        this->init_reports(context_id);
    }

    this->program_memory_usage_summary_report_ << program_id;
    this->program_l1_usage_summary_report_ << program_id;
    this->program_detailed_memory_usage_report_ << program_id;

    populate_reports(
        allocator,
        this->program_memory_usage_summary_report_,
        this->program_detailed_memory_usage_report_,
        this->program_l1_usage_summary_report_);
}

void MemoryReporter::init_reports(ContextId context_id) {
    const fs::path reports_dir = metal_reports_dir(context_id);
    fs::create_directories(reports_dir);
    this->program_memory_usage_summary_report_.open(reports_dir / "program_memory_usage_summary.csv");
    this->program_l1_usage_summary_report_.open(reports_dir / "program_l1_usage_summary.csv");
    this->program_detailed_memory_usage_report_.open(reports_dir / "program_detailed_memory_usage.csv");
    write_headers(
        this->program_memory_usage_summary_report_, this->program_l1_usage_summary_report_, /*add_program_id=*/true);
}

bool MemoryReporter::enabled() { return is_enabled_; }

void MemoryReporter::toggle(bool state) { is_enabled_ = state; }

MemoryReporter& MemoryReporter::inst() {
    static MemoryReporter inst;
    return inst;
}

void EnableMemoryReports() { MemoryReporter::toggle(true); }
void DisableMemoryReports() { MemoryReporter::toggle(false); }

}  // namespace tt::tt_metal::detail
