// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <capnp/rpc-twoparty.h>
#include <capnp/serialize.h>
#include <gtest/gtest.h>
#include <kj/async-io.h>
#include <kj/std/iostream.h>
#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <tt_stl/cleanup.hpp>

#include "impl/debug/inspector/data.hpp"
#include "impl/debug/inspector/rpc_server_controller.hpp"

namespace tt::tt_metal::inspector {
namespace {

constexpr uint64_t PAGE_WORDS = 1000;

// Checks the pages of getPrograms, in order. `left` are the programs that they still have to hold.
struct PageChecker {
    std::map<uint64_t, ProgramData> left;
    uint64_t words = PAGE_WORDS;  // of the programs in the page before, and a full page if there is none
    uint64_t total_words = 0;

    void check(const rpc::Inspector::GetProgramsResults::Reader& page) {
        const auto programs = page.getPrograms();
        ASSERT_GT(programs.size(), 0);
        EXPECT_GT(words + programs[0].totalSize().wordCount, PAGE_WORDS) << "the page before had room for more";
        words = 0;
        for (const auto& program : programs) {
            words += program.totalSize().wordCount;
            ASSERT_FALSE(left.empty());
            EXPECT_EQ(program.getProgramId(), left.begin()->first);
            EXPECT_EQ(program.getSemaphores().size(), left.begin()->second.semaphores.size());
            left.erase(left.begin());
        }
        EXPECT_TRUE(words <= PAGE_WORDS || programs.size() == 1) << words << " words in a page";
        EXPECT_EQ(page.getNextProgramId(), left.empty() ? 0 : left.begin()->first);
        total_words += words;
    }
};

}  // namespace

// Triage reads the pages over RPC, or from a file after the process is gone. Both ways have to give every program once.
TEST(InspectorGetProgramsTest, PagesHoldEveryProgramOnce) {
    // Destroyed programs leave gaps between the ids. Programs that are larger than a page come between smaller ones.
    std::map<uint64_t, ProgramData> programs;
    const Semaphore semaphore(
        CoreRange({0, 0}, {1, 1}), /*id=*/0, /*initial_value=*/0, /*l1_alignment=*/16, CoreType::WORKER);
    for (uint64_t id = 3; id <= 300; id += 3) {
        programs[id].semaphores.assign(id * 7 % 300, semaphore);
    }
    const auto directory =
        std::filesystem::temp_directory_path() / ("inspector_test_pages_" + std::to_string(getpid()));
    std::filesystem::remove_all(directory);  // a killed run can leave its socket
    std::filesystem::create_directory(directory);
    const auto cleanup = ttsl::make_cleanup([&directory] { std::filesystem::remove_all(directory); });
    const std::string address = "unix:" + (directory / "socket").string();
    RpcServerController controller;
    controller.get_rpc_server().setGetProgramsCallback([&programs](auto params, auto results) {
        Data::populate_programs_page(results, programs, params.getFirstProgramId(), PAGE_WORDS);
    });
    controller.start(address);

    PageChecker rpc_pages{programs};
    {
        auto io = kj::setupAsyncIo();
        auto conn = io.provider->getNetwork().parseAddress(address).wait(io.waitScope)->connect().wait(io.waitScope);
        capnp::TwoPartyClient client(*conn);
        auto inspector = client.bootstrap().castAs<rpc::Inspector>();
        uint64_t first_program_id = 0;
        do {
            auto request = inspector.getProgramsRequest();
            request.setFirstProgramId(first_program_id);
            const auto page = request.send().wait(io.waitScope);
            ASSERT_NO_FATAL_FAILURE(rpc_pages.check(page));
            first_program_id = page.getNextProgramId();
        } while (first_program_id != 0);
    }
    EXPECT_TRUE(rpc_pages.left.empty());

    controller.get_rpc_server().serialize(directory);
    const auto path = directory / "getPrograms.capnp.bin";
    PageChecker file_pages{programs};
    {
        std::ifstream file(path, std::ios::binary);
        kj::std::StdInputStream stream(file);
        kj::BufferedInputStreamWrapper buffered(stream);
        while (buffered.tryGetReadBuffer().size() > 0) {
            capnp::InputStreamMessageReader message(buffered);
            ASSERT_NO_FATAL_FAILURE(file_pages.check(message.getRoot<rpc::Inspector::GetProgramsResults>()));
        }
    }
    EXPECT_TRUE(file_pages.left.empty());
    // A program that doesn't fit in a page must not take space in its message either. Pointers between segments add
    // less than a tenth.
    EXPECT_LT(std::filesystem::file_size(path), file_pages.total_words * sizeof(capnp::word) * 5 / 4);
}

}  // namespace tt::tt_metal::inspector
