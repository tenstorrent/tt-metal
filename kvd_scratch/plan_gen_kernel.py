F = "/home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm/ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/dispatch/device/kernels/kvd3_planner.cpp"
s = open(F).read()
old = """rec_hdr[2] == ports_present && rec_hdr[4] == kRecLanding;"""
new = """rec_hdr[2] == ports_present && rec_hdr[4] == kRecLanding &&
                  rec_hdr[5] == get_common_arg_val<uint32_t>(15);  // (the plan build's generation: another one routes)"""
assert s.count(old) == 1
s = s.replace(old, new)
old = """            h[4] = kRecLanding;"""
new = """            h[4] = kRecLanding;
            h[5] = get_common_arg_val<uint32_t>(15);  // the plan build's generation"""
assert s.count(old) == 1
s = s.replace(old, new)
open(F, "w").write(s)
print("kernel patched")
