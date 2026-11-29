F = "/home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm/ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/dispatch/device/kernels/kvd3_planner.cpp"
s = open(F).read()
# a plan identity from the requesters' slice headers and summaries (in L1 since the header read)
old = """#if KVD_REPLAY == 2
    // Replay: this plan build's first call recorded"""
new = """#if KVD_REPLAY != 0
    // The plan's identity: every requester's slice header and nonzero-word summary (a summary changes with the
    // indices), as the record's header holds it: a record of another plan build routes instead of replaying.
    const uint32_t plan_id = [&]() {
        uint32_t h = 0x9e3779b9u;
        const auto* hw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_l1);
        for (uint32_t i = 0; i < N * 16; ++i) {
            h = ((h << 5) | (h >> 27)) ^ hw[i];
        }
#ifndef KVD_ABL_NO_SUMMARY
        const auto* sw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sum_l1);
        for (uint32_t i = 0; i < N * ::sparse_push::plan_table::kSummaryWords; ++i) {
            h = ((h << 5) | (h >> 27)) ^ sw[i];
        }
#endif
        return h;
    }();
#endif
#if KVD_REPLAY == 2
    // Replay: this plan build's first call recorded"""
assert s.count(old) == 1, "anchor1"
s = s.replace(old, new)
old = """rec_hdr[2] == ports_present && rec_hdr[4] == kRecLanding;"""
new = """rec_hdr[2] == ports_present && rec_hdr[4] == kRecLanding && rec_hdr[5] == plan_id;"""
assert s.count(old) == 1, "anchor2"
s = s.replace(old, new)
old = """            h[4] = kRecLanding;"""
new = """            h[4] = kRecLanding;
            h[5] = plan_id;"""
assert s.count(old) == 1, "anchor3"
s = s.replace(old, new)
open(F, "w").write(s)
print("patched")
