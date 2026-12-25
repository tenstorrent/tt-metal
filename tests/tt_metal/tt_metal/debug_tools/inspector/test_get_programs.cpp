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

// Checks a page of getPrograms, and removes its programs from `programs`.
void check_page(const rpc::Inspector::GetProgramsResults::Reader& page, std::map<uint64_t, ProgramData>& programs) {
    ASSERT_GT(page.getPrograms().size(), 0);
    uint64_t words = 0;
    for (const auto& program : page.getPrograms()) {
        EXPECT_LT(words, PAGE_WORDS) << "the page was full before program " << program.getProgramId();
        words += program.totalSize().wordCount;
        ASSERT_FALSE(programs.empty());
        EXPECT_EQ(program.getProgramId(), programs.begin()->first);
        EXPECT_EQ(program.getSemaphores().size(), programs.begin()->second.semaphores.size());
        programs.erase(programs.begin());
    }
    if (programs.empty()) {
        EXPECT_EQ(page.getNextProgramId(), 0);
    } else {
        EXPECT_GE(words, PAGE_WORDS);
        EXPECT_EQ(page.getNextProgramId(), programs.begin()->first);
    }
}

}  // namespace

// Triage reads the pages over RPC, or from a file after the process is gone. Both ways have to give every program once.
TEST(InspectorGetProgramsTest, PagesHoldEveryProgramOnce) {
    // Destroyed programs leave gaps between the ids. The largest programs here don't fit in a page.
    std::map<uint64_t, ProgramData> programs;
    const Semaphore semaphore(
        CoreRange({0, 0}, {1, 1}), /*id=*/0, /*initial_value=*/0, /*l1_alignment=*/16, CoreType::WORKER);
    for (uint64_t id = 0; id < 300; id += 3) {
        programs[id].semaphores.assign(id, semaphore);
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

    auto left = programs;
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
            ASSERT_NO_FATAL_FAILURE(check_page(page, left));
            first_program_id = page.getNextProgramId();
        } while (first_program_id != 0);
    }
    EXPECT_TRUE(left.empty());

    controller.get_rpc_server().serialize(directory);
    left = programs;
    {
        std::ifstream file(directory / "getPrograms.capnp.bin", std::ios::binary);
        kj::std::StdInputStream stream(file);
        kj::BufferedInputStreamWrapper buffered(stream);
        while (buffered.tryGetReadBuffer().size() > 0) {
            capnp::InputStreamMessageReader message(buffered);
            ASSERT_NO_FATAL_FAILURE(check_page(message.getRoot<rpc::Inspector::GetProgramsResults>(), left));
        }
    }
    EXPECT_TRUE(left.empty());
}

}  // namespace tt::tt_metal::inspector
