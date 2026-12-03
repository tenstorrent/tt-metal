// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MPI transport, layer 1: MPI alone (no tt-run, no tt-metal). mpirun launches it with one transport's line
// (README.md next to it); every rank checks every byte it receives, and a test passes only when every rank agrees.

#include <gtest/gtest.h>
#include <mpi.h>
#include <sys/resource.h>

#include "tests/tt_metal/multihost/common/gtest_rank_output.hpp"

#include <cstddef>
#include <vector>

namespace {

int g_rank = 0;
int g_size = 0;

unsigned char pattern(int from, int to, std::size_t n, std::size_t i) {
    return static_cast<unsigned char>(
        (static_cast<std::size_t>(from) * 131 + static_cast<std::size_t>(to) * 17 + n * 7 + i * 31) & 0xff);
}

// true on every rank only when it is true on every rank
bool on_all_ranks(bool ok) {
    int bad = ok ? 0 : 1;
    int any_bad = 0;
    MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    return any_bad == 0;
}

TEST(MpiTransport, RingSendrecvArrivesIntact) {
    ASSERT_GE(g_size, 2);
    const int next = (g_rank + 1) % g_size;
    const int prev = (g_rank + g_size - 1) % g_size;
    for (std::size_t n = 1; n <= (std::size_t{16} << 20); n *= 8) {
        std::vector<unsigned char> out(n);
        std::vector<unsigned char> in(n);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = pattern(g_rank, next, n, i);
        }
        const int count = static_cast<int>(n);
        MPI_Sendrecv(
            out.data(),
            count,
            MPI_BYTE,
            next,
            0,
            in.data(),
            count,
            MPI_BYTE,
            prev,
            0,
            MPI_COMM_WORLD,
            MPI_STATUS_IGNORE);
        bool ok = true;
        for (std::size_t i = 0; i < n && ok; ++i) {
            ok = in[i] == pattern(prev, g_rank, n, i);
        }
        EXPECT_TRUE(on_all_ranks(ok)) << n << " bytes from rank " << prev << " arrived corrupted on some rank";
    }
}

TEST(MpiTransport, AllToAllEveryPairArrivesIntact) {
    constexpr std::size_t block = std::size_t{1} << 16;
    std::vector<unsigned char> out(block * g_size);
    std::vector<unsigned char> in(block * g_size);
    for (int to = 0; to < g_size; ++to) {
        for (std::size_t i = 0; i < block; ++i) {
            out[(to * block) + i] = pattern(g_rank, to, block, i);
        }
    }
    MPI_Alltoall(out.data(), block, MPI_BYTE, in.data(), block, MPI_BYTE, MPI_COMM_WORLD);
    bool ok = true;
    for (int from = 0; from < g_size && ok; ++from) {
        for (std::size_t i = 0; i < block && ok; ++i) {
            ok = in[(from * block) + i] == pattern(from, g_rank, block, i);
        }
    }
    EXPECT_TRUE(on_all_ranks(ok));
}

TEST(MpiTransport, AllreduceSumsTheRanks) {
    long mine = g_rank;
    long sum = 0;
    MPI_Allreduce(&mine, &sum, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_EQ(sum, static_cast<long>(g_size) * (g_size - 1) / 2);
}

}  // namespace

int main(int argc, char** argv) {
    // UCX registers RDMA buffers in locked memory; a soft limit below the hard one (Slurm hands ranks the submitting
    // shell's, often 8 MB) only makes that fail. tt-run-rank does the same for a tt-run job.
    if (struct rlimit lim{}; ::getrlimit(RLIMIT_MEMLOCK, &lim) == 0) {
        lim.rlim_cur = lim.rlim_max;
        ::setrlimit(RLIMIT_MEMLOCK, &lim);
    }
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);
    multihost::common::set_rank_gtest_output(g_rank);
    ::testing::InitGoogleTest(&argc, argv);
    if (g_rank != 0) {  // one report per job: rank 0's (every test's result is already agreed by all ranks)
        delete ::testing::UnitTest::GetInstance()->listeners().Release(
            ::testing::UnitTest::GetInstance()->listeners().default_result_printer());
    }
    int rc = RUN_ALL_TESTS();
    int job_rc = 0;
    MPI_Allreduce(&rc, &job_rc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return job_rc;
}
