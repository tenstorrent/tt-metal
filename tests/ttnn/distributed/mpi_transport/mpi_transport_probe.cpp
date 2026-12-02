// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Raw MPI over one transport, launched by mpirun directly (no tt-run, no tt-metal): every rank sends 1 B .. 16 MiB to
// the next rank (a ring), checks every byte it receives, and the job agrees on the result. Prints
// "[mpi_transport r=R n=N host=H] ok" (or "bad <messages>") and exits 0 only when every rank got everything intact.
//
// Build: mpicxx -O2 -o mpi_transport_probe mpi_transport_probe.cpp

#include <mpi.h>
#include <sys/resource.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <vector>

namespace {

unsigned char pattern(int rank, std::size_t size, std::size_t i) {
    return static_cast<unsigned char>((static_cast<std::size_t>(rank) * 131 + size * 7 + i * 31) & 0xff);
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
    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    std::array<char, 256> host{};
    ::gethostname(host.data(), host.size() - 1);
    const int next = (rank + 1) % size;
    const int prev = (rank + size - 1) % size;

    int bad = 0;
    for (std::size_t n = 1; n <= (std::size_t{16} << 20); n *= 8) {
        std::vector<unsigned char> out(n);
        std::vector<unsigned char> in(n);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = pattern(rank, n, i);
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
        for (std::size_t i = 0; i < n; ++i) {
            if (in[i] != pattern(prev, n, i)) {
                ++bad;
                break;
            }
        }
    }
    int job_bad = 0;
    MPI_Allreduce(&bad, &job_bad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (job_bad == 0) {
        std::printf("[mpi_transport r=%d n=%d host=%s] ok\n", rank, size, host.data());
    } else {
        std::printf("[mpi_transport r=%d n=%d host=%s] bad %d (job %d)\n", rank, size, host.data(), bad, job_bad);
    }
    std::fflush(stdout);
    MPI_Finalize();
    return job_bad == 0 ? 0 : 1;
}
