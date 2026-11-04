# SPDX-License-Identifier: Apache-2.0
"""TEN-39 CPU N-gram lookup microbenchmark.

Run:
    python -m models.demos.qwen38_flash_next.tests.benchmark_ngram_lookup
"""

import statistics
import time

import torch

from models.demos.qwen38_flash_next.tt.ngram_embedding import NGramConfig, Qwen38NGramEmbedding


class Checkpoint:
    def __init__(self, table):
        self._table = table

    def ngram_table(self):
        return self._table


def benchmark(embedding, indices, repeats=100):
    durations = []

    for _ in range(repeats):
        start = time.perf_counter()
        embedding.lookup(indices)
        durations.append((time.perf_counter() - start) * 1000)

    durations.sort()

    return {
        "median_ms": statistics.median(durations),
        "p95_ms": durations[min(len(durations) - 1, int(len(durations) * 0.95))],
    }


def main():
    cfg = NGramConfig(
        vocab_size=128,
        ngram_vocab_size_base=101,
        seed=42,
        eos_token_id=2,
        ngram_size=3,
        heads_per_ngram=8,
        embed_dim=2560,
    )

    table = torch.randn(4096, cfg.row_width).bfloat16()
    checkpoint = Checkpoint(table)

    indices = torch.randint(
        0,
        table.shape[0],
        (8, 1, cfg.heads),
        dtype=torch.long,
    )

    for residency in ("mmap", "copy"):
        embedding = Qwen38NGramEmbedding(
            None,
            cfg,
            checkpoint,
            residency=residency,
        )

        embedding.initialize()

        results = benchmark(embedding, indices)

        print(
            f"{residency}: "
            f"startup={embedding.startup_seconds:.3f}s, "
            f"resident_bytes={embedding.resident_table_bytes}, "
            f"median={results['median_ms']:.3f}ms, "
            f"p95={results['p95_ms']:.3f}ms"
        )

        embedding.close()


if __name__ == "__main__":
    main()
