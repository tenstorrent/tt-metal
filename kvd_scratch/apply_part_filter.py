p = "/home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm/ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/dispatch/device/kernels/kvd3_planner.cpp"
s = open(p).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, (a[:60], s.count(a))
    s = s.replace(a, b)


rep(
    """    uint32_t g_hot = g_hi;
    {
        const auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_l1 + me * 64);
        if (h[::sparse_push::plan_table::kWordHasSplit] != 0) {""",
    """    uint32_t g_hot = g_hi;
    // The part this call sends (KVD_PART: 0 ALL, 1 PREFIX = blocks before the split block, 2 REST = the others). Every
    // chip plans the same chunk, so the split block is the same for every requester; without one, every row is in the
    // prefix (as sparse_kv_push).
    const auto* hme = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_l1 + me * 64);
    const bool part_has_split = hme[::sparse_push::plan_table::kWordHasSplit] != 0;
    const uint32_t part_split_block = hme[::sparse_push::plan_table::kWordSplitBlock];
    (void)part_has_split;
    (void)part_split_block;
    {
        const auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_l1 + me * 64);
        if (h[::sparse_push::plan_table::kWordHasSplit] != 0) {""",
)
rep(
    """        const uint32_t lb = u / words_per_block, w = u % words_per_block;
        const uint32_t word_off = aw % 16;""",
    """        const uint32_t lb = u / words_per_block, w = u % words_per_block;
#if KVD_PART != 0
        {
            const bool in_prefix = !part_has_split || me + lb * N < part_split_block;
            if (in_prefix != (KVD_PART == 1)) {
                return;  // this word's block is in the other part
            }
        }
#endif
        const uint32_t word_off = aw % 16;""",
)
rep(
    """#include <cstdint>\n\nusing namespace kvd;""",
    """#include <cstdint>\n\n#ifndef KVD_PART\n#define KVD_PART 0\n#endif\n\nusing namespace kvd;""",
)
open(p, "w").write(s)
print("applied")
