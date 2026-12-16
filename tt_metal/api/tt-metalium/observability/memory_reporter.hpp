// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace tt::tt_metal::detail {

/**
 * Enable generation of reports for memory allocation statistics.
 * Three reports are generated in .reports/tt_metal:
 *  - `prorgam_l1_usage_summary.csv` has a table with an entry for each program indicating the minimum largest free L1
 * block and size of largest L1 buffer that can be interleaved across available free L1 blocks
 *  - `program_memory_usage_summary.csv` for each program there is an entry indicating total allocatable, allocated,
 * free, and largest free block sizes for each DRAM and L1 bank
 *  - `program_detailed_memory_usage.csv` expands on the memory usage summary report by including each memory block
 * address, size, and allocation status
 *
 * Note: These reports are generated when program is being compiled so any DRAM or L1 buffer created after program
 * compilation will not be captured!
 *
 * Return value: void
 *
 */
void EnableMemoryReports();

/**
 * Disable generation of memory allocation statistics reports.
 *
 * Return value: void
 *
 */
void DisableMemoryReports();

}  // namespace tt::tt_metal::detail
