# Host-only exhaustive check: the kernel's in-kernel derivation (row-major index, first n_g1 cores
# own pages_g1) reproduces the op's split_work_to_cores assignment for every page count.
import ttnn
from ttnn.operations.g6_ones.perf_experiments.host_common_args import hca_program_descriptor as hca


def _derive(idx, n_g1, p1, p2):
    if idx < n_g1:
        return idx * p1, p1
    return n_g1 * p1 + (idx - n_g1) * p2, p2


def test_split_derivation():
    for gx, gy in ((11, 10), (13, 10), (8, 8), (1, 1), (12, 9), (7, 3)):
        grid = ttnn.CoreCoord(gx, gy)
        for n in list(range(1, 600)) + [1536, 4096, 12345, 65536]:
            _, assignment, n_g1, p1, p2 = hca._work_assignment(grid, n)
            for idx, (core, start, cp) in enumerate(assignment):
                assert core.y * gx + core.x == idx
                assert _derive(idx, n_g1, p1, p2) == (start, cp), (gx, gy, n, idx)
