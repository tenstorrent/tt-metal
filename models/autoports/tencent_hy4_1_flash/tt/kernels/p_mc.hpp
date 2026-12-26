// Multicasts in prefill's kernels, data movement cores.
//
// THE RULE: while a multicast with path reservation (the API's default) is on its way, it must be the only one through every router of its
// tree on that NoC, except packets linked to it. Otherwise it can lose a flit and hang the NoC: tt-isa-documentation,
// BlackholeA0/NoC/MemoryMap.md, NOC_CMD_PATH_RESERVE, and WormholeB0/NoC/README.md. That holds for a core's own multicasts too: wait for all
// acknowledgements (noc_async_write_barrier) before the next one. A call with more than 16 KB is several multicasts unless they are linked.
// The tree on NoC 0: right to the first column of the rectangle, down that column (round the grid if the sender lies below the first row),
// right along each row; NoC 1 the other way round (WormholeB0/NoC/RoutingPaths.md). Every kernel with a multicast says why it keeps the rule.
#pragma once
#include "api/dataflow/dataflow_api.h"

// before the first packet of a linked train: while it is open its core must not start anything else on that NoC (that would block for good:
// sanitize.h, debug_sanitize_check_linked_transactions), so what was asked for earlier must have left its command buffer
inline void train() {
    for (uint32_t c = 0; c < 4; ++c) while (!noc_cmd_buf_ready(noc_index, c));
}
// len bytes as one train; open: more packets to the same rectangle follow at once, the last of them not linked
inline void multicast(uint32_t from, uint64_t to, uint32_t len, uint32_t dests, bool open) {
    train();
    for (; len > NOC_MAX_BURST_SIZE; from += NOC_MAX_BURST_SIZE, to += NOC_MAX_BURST_SIZE, len -= NOC_MAX_BURST_SIZE) noc_async_write_multicast(from, to, NOC_MAX_BURST_SIZE, dests, true);
    noc_async_write_multicast(from, to, len, dests, open);
}
