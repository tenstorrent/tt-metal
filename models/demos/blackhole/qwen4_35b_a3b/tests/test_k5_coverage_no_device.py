# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K5 coverage tool (``tests/perf/mtp/k5_coverage.py``): the solution cut and the counts, with a fake tokenizer (no device, no data)."""
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.mtp import k5_coverage as k


class _Tk:
    PIECES = ["Hello", " world", " The", " answer", " is", " 5", ".\n", "\n", "Question"]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.PIECES[i] for i in ids)


def test_solution_cut_is_the_shortest_prefix_that_reaches_the_solution_text():
    toks, term = k.solution_tokens(_Tk(), list(range(9)))
    assert term and toks == list(range(7))  # "...answer is 5.\n": the "." is inside the cut, the second "\n" is not
    assert _Tk().decode(toks[:-1]) == "Hello world The answer is 5"  # one token less no longer reaches "...5."


def test_unterminated_generation_is_kept_whole():
    toks, term = k.solution_tokens(_Tk(), [0, 1, 2])
    assert not term and toks == [0, 1, 2]


def test_counts_of():
    c = k.counts_of([3, 3, 5], vocab=8)
    assert c.tolist() == [0, 0, 0, 2, 0, 1, 0, 0] and c.dtype == torch.float32
