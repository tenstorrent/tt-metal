// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// Standalone CPU adversarial test. Stubs only callback registration, not the sink.
#include "glm_realtime_sink.hpp"
#include <cassert>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <sys/resource.h>

namespace rt = tt::tt_metal::experimental;
namespace {
rt::ProgramRealtimeProfilerCallback callback;
}
namespace tt::tt_metal::experimental {
ProgramRealtimeProfilerCallbackHandle RegisterProgramRealtimeProfilerCallback(ProgramRealtimeProfilerCallback cb) {
    assert(!callback);
    callback = std::move(cb);
    return 17;
}
void UnregisterProgramRealtimeProfilerCallback(ProgramRealtimeProfilerCallbackHandle handle) {
    assert(handle == 17 && callback);
    callback = {};
}
}

int main(int argc, char** argv) {
    assert(argc == 2 || argc == 3);
    const uint64_t rounds = argc == 3 ? std::stoull(argv[2]) : 4118;
    assert(rounds > 0 && rounds <= 100000);
    using Sink = ttnn::profiler::GlmRealtimeSink;
    const std::filesystem::path out(argv[1]);
    std::filesystem::create_directories(out);
    const std::array<std::string_view, 3> paths = {"z/kernel.cpp", "a/quote\"slash\\line\n.cpp", "m/kernel.cpp"};
    std::vector<uint32_t> chips;
    std::vector<rt::ProgramRealtimeRecord> records;
    Sink::Counts expected;
    for (uint32_t chip = 0; chip < 32; ++chip) {
        chips.push_back(chip);
        records.push_back({23, chip, 100, 200, 1.35, paths});
        expected[chip] = rounds;
    }
    {
        Sink sink((out / "burst.jsonl").string(), chips, 65536);
        std::thread producer([&] {
            // Same record count as the failed Galaxy q_b capture, no writer sleeps.
            for (size_t i = 0; i < rounds; ++i) {
                callback({records, 0});
            }
        });
        producer.join();
        auto report = sink.finish(expected);
        assert(report.pass() && report.buffer_high_water_bytes <= 65536);
        assert(report.received == expected && report.written == expected);
        bool rejected = false;
        try { sink.finish(expected); } catch (const std::logic_error&) { rejected = true; }
        assert(rejected);
        std::cout << "PASS burst records=" << 32 * rounds << " buffer_high_water=" << report.buffer_high_water_bytes << '\n';
    }
    {
        bool rejected = false;
        try { Sink sink((out / "burst.jsonl").string(), chips); }
        catch (const std::system_error&) { rejected = true; }
        assert(rejected && !callback);
        std::cout << "PASS exclusive output preserves prior attempt\n";
    }
    {
        const auto path = out / "owned_sources.jsonl";
        Sink sink(path.string(), {0});
        std::string source = "original-source.cpp";
        std::array<std::string_view, 1> source_views = {source};
        std::array<rt::ProgramRealtimeRecord, 1> owned = {{{7, 0, 10, 20, 1.35, source_views}}};
        callback({owned, 0});
        source.assign("changed-after-callback.cpp");
        assert(sink.finish({{0, 1}}).pass());
        std::ifstream input(path);
        std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        assert(text.find("original-source.cpp") != std::string::npos &&
               text.find("changed-after-callback") == std::string::npos);
        std::cout << "PASS owns source metadata before callback returns\n";
    }
    for (auto kind : {"backend_drop", "local_bound", "invalid_time", "missing_chip", "wrong_count", "invalid_expected"}) {
        std::string name(kind);
        Sink sink((out / (name + ".jsonl")).string(), chips, name == "local_bound" ? 64 : 65536);
        auto changed = records;
        if (name == "invalid_time") { changed[0].end_timestamp = changed[0].start_timestamp; }
        if (name == "missing_chip") { changed.pop_back(); }
        callback({changed, name == "backend_drop" ? 3U : 0U});
        Sink::Counts wanted;
        for (auto chip : chips) { wanted[chip] = name == "wrong_count" ? 2 : 1; }
        if (name == "invalid_expected") { wanted[33] = 1; }
        auto report = sink.finish(wanted, 0.001);
        assert(!report.pass());
        if (name == "backend_drop") { assert(report.backend_dropped == 3 && report.written.size() == 32); }
        if (name == "local_bound") { assert(report.local_dropped == 32 && report.written.empty()); }
        if (name == "invalid_time") { assert(report.invalid_records == 1 && report.written.size() == 32); }
        if (name == "wrong_count" || name == "invalid_expected") { assert(report.written.size() == 32); }
        std::cout << "PASS rejects " << name << '\n';
    }
    {
        Sink sink((out / "source_bound.jsonl").string(), chips);
        std::string huge(65537, 'x');
        std::array<std::string_view, 1> source = {huge};
        auto changed = records;
        changed[0].kernel_sources = source;
        callback({changed, 0});
        Sink::Counts wanted;
        for (auto chip : chips) { wanted[chip] = 1; }
        auto report = sink.finish(wanted, 0.001);
        assert(!report.pass() && report.invalid_records == 1 && report.local_dropped == 1);
        std::cout << "PASS rejects oversized source metadata\n";
    }
    {
        struct rlimit original;
        assert(getrlimit(RLIMIT_FSIZE, &original) == 0);
        struct rlimit small = original;
        small.rlim_cur = 128;
        auto old_handler = std::signal(SIGXFSZ, SIG_IGN);
        assert(setrlimit(RLIMIT_FSIZE, &small) == 0);
        Sink sink((out / "disk_failure.jsonl").string(), chips);
        callback({records, 0});
        Sink::Counts wanted;
        for (auto chip : chips) { wanted[chip] = 1; }
        auto report = sink.finish(wanted);
        assert(setrlimit(RLIMIT_FSIZE, &original) == 0);
        std::signal(SIGXFSZ, old_handler);
        assert(!report.pass() && !report.error.empty());
        std::cout << "PASS rejects file-write failure\n";
    }
    std::cout << "PASS native sink adversarial suite\n";
}
