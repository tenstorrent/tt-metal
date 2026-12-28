// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <capnp/serialize.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include <tt_stl/cleanup.hpp>

#include "impl/debug/inspector/data.hpp"
#include "impl/debug/inspector/rpc_server_controller.hpp"

namespace tt::tt_metal::inspector {

// A process can have more programs than fit in one message.
TEST(InspectorGetProgramsTest, PagesHoldEveryProgramOnce) {
    constexpr uint64_t PAGE_WORDS = 100;  // 12 programs
    std::map<uint64_t, ProgramData> programs;
    std::vector<uint64_t> program_ids;
    for (uint64_t id = 3; id <= 300; id += 3) {  // destroyed programs leave gaps
        programs.try_emplace(id);
        program_ids.push_back(id);
    }
    RpcServer server;
    server.setGetProgramsCallback([&programs](auto params, auto results) {
        Data::populate_programs_page(results, programs, params.getFirstProgramId(), PAGE_WORDS);
    });
    const auto directory =
        std::filesystem::temp_directory_path() / ("inspector_test_pages_" + std::to_string(getpid()));
    const auto cleanup = ttsl::make_cleanup([&directory] { std::filesystem::remove_all(directory); });
    server.serialize(directory);

    std::vector<uint64_t> saved_program_ids;
    kj::FdInputStream file(kj::AutoCloseFd(open((directory / "getPrograms.capnp.bin").c_str(), O_RDONLY)));
    kj::BufferedInputStreamWrapper stream(file);
    while (stream.tryGetReadBuffer().size() > 0) {
        capnp::InputStreamMessageReader page(stream);
        uint64_t words = 0;
        for (auto program : page.getRoot<rpc::Inspector::GetProgramsResults>().getPrograms()) {
            saved_program_ids.push_back(program.getProgramId());
            words += program.totalSize().wordCount;
        }
        EXPECT_LE(words, PAGE_WORDS);
    }
    EXPECT_EQ(saved_program_ids, program_ids);
}

}  // namespace tt::tt_metal::inspector
