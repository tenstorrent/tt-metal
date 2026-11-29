"""CPU: LazyShards returns the same tensors as the eager list and reads only the shards that are indexed."""
import numpy as np

from pf_two_node.ckpt_fast import LazyShards


def test_lazy_equals_eager_and_counts_reads():
    tensors = [np.full((4,), i, dtype=np.float32) for i in range(32)]
    calls = []

    def to_host(t):
        calls.append(int(t[0]))
        return t * 1

    eager = [to_host(t) for t in tensors]
    calls.clear()
    lz = LazyShards(tensors, to_host)
    assert len(lz) == 32
    got = [lz[j] for j in (3, 3, 17, 3, 5)]  # blocks owned by chips 3, 17, 5 (repeat access reads once)
    assert all(np.array_equal(g, eager[j]) for g, j in zip(got, (3, 3, 17, 3, 5)))
    assert sorted(calls) == [3, 5, 17] and lz.reads == 3
    assert all(np.array_equal(a, b) for a, b in zip(lz, eager)) and lz.reads == 32


if __name__ == "__main__":
    test_lazy_equals_eager_and_counts_reads()
    print("OK")
