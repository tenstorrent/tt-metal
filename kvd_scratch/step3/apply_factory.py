import sys

p = (
    sys.argv[1]
    + "/ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/plan/device/sparse_push_plan_program_factory.cpp"
)
s = open(p).read()
old = """    // Workers a core: BRISC + NCRISC, or with the TRISCs too (PLAN_WORKERS=5: the dispatch-only plan only; env
    // PLAN_WORKERS=2 keeps it on the two DM RISCs)."""
assert old in s
s = s.replace(
    old,
    """    // Workers a core: BRISC + NCRISC and the three TRISCs (env PLAN_WORKERS=2 keeps it on the two DM RISCs).""",
)
old = """    const uint32_t workers = dispatch_only && !(workers_env != nullptr && std::string(workers_env) == "2") ? 5u : 2u;"""
assert old in s
s = s.replace(
    old, """    const uint32_t workers = workers_env != nullptr && std::string(workers_env) == "2" ? 2u : 5u;"""
)
old = """            {layout.bitmap_words, cores, chunks, bucket_cap, num_devices, attrs.stripe_chunk / 32},
            tt::tt_metal::ComputeConfigDescriptor{});
        trisc.defines = {{"PLAN_WORKERS", std::to_string(workers)}};"""
assert old in s
s = s.replace(
    old,
    """            {layout.bitmap_words,
             cores,
             chunks,
             bucket_cap,
             num_devices,
             attrs.stripe_chunk / 32,
             attrs.stripe_chunk,
             shape.pages_per_packet,
             shape.banks,
             range_blocks},
            tt::tt_metal::ComputeConfigDescriptor{});
        trisc.defines = {{"PLAN_WORKERS", std::to_string(workers)}};
        if (dispatch_only) {
            trisc.defines.emplace_back("PLAN_ABL_DISPATCH_ONLY", "1");
        }""",
)
s = s.replace('(name != "DISPATCH_ONLY" || dispatch_only_applies)', '(name != "DISPATCH_ONLY" || dispatch_only)')
open(p, "w").write(s)
print("ok")
