# SPDX-License-Identifier: Apache-2.0
"""Tests for TEN-39 N-gram lookup overlap orchestration."""

from concurrent.futures import Future
from types import SimpleNamespace

from models.demos.qwen38_flash_next.tt.ngram_overlap import forward_with_ngram_overlap


def test_ngram_lookup_starts_before_layer0():
    events = []
    future = Future()
    future.set_result(("embeddings", "next_context"))

    class FakeNGram:
        def start_lookup(self, ids, previous_context=None):
            events.append(("lookup", ids, previous_context))
            return future

    class FakeLayer0:
        def forward(self, h, *, mode, **kwargs):
            events.append(("layer0", mode))
            return h + 1

    class FakePLELayer:
        def __init__(self):
            self.ple = object()
            self.ngram = FakeNGram()
            self.ple_state = SimpleNamespace(token_context="previous")

        def forward(self, h, *, mode, ple_input_ids, pending_ngram, **kwargs):
            events.append(("ple", mode))
            assert pending_ngram is future
            assert ple_input_ids == "tokens"
            return h + 2

    result = forward_with_ngram_overlap(
        FakeLayer0(),
        FakePLELayer(),
        10,
        "tokens",
    )

    assert result == 13
    assert [event[0] for event in events] == ["lookup", "layer0", "ple"]
    assert events[0][2] == "previous"


def test_ngram_overlap_rejects_non_ple_layer(expect_error):
    class FakeLayer:
        ple = None

    with expect_error(ValueError, "Second layer must have both PLE and N-gram enabled"):
        forward_with_ngram_overlap(
            object(),
            FakeLayer(),
            10,
            "tokens",
        )


def test_ngram_overlap_propagates_context_and_arguments():
    """Validate argument forwarding and pending lookup ownership."""
    events = []

    class FakeFuture:
        def result(self):
            events.append("future_consumed")
            return "embeddings", "next_context"

    future = FakeFuture()

    class FakeNGram:
        def start_lookup(self, ids, previous_context=None):
            events.append("lookup_started")
            assert ids == "tokens"
            assert previous_context == "old_context"
            return future

    class FakeLayer0:
        def forward(self, h, *, mode, **kwargs):
            events.append("layer0")
            assert mode == "decode"
            assert kwargs["position"] == 7
            return h + 1

    class FakePLELayer:
        def __init__(self):
            from types import SimpleNamespace

            self.ple = object()
            self.ngram = FakeNGram()
            self.ple_state = SimpleNamespace(token_context="old_context")

        def forward(self, h, *, mode, ple_input_ids, pending_ngram, **kwargs):
            events.append("ple_layer")
            assert mode == "decode"
            assert kwargs["position"] == 8
            assert ple_input_ids == "tokens"
            assert pending_ngram is future

            embeddings, next_context = pending_ngram.result()
            assert embeddings == "embeddings"
            self.ple_state.token_context = next_context
            return h + 2

    ple_layer = FakePLELayer()

    result = forward_with_ngram_overlap(
        FakeLayer0(),
        ple_layer,
        10,
        "tokens",
        mode="decode",
        layer0_kwargs={"position": 7},
        ple_kwargs={"position": 8},
    )

    assert result == 13
    assert ple_layer.ple_state.token_context == "next_context"
    assert events == [
        "lookup_started",
        "layer0",
        "ple_layer",
        "future_consumed",
    ]


def test_ngram_overlap_matches_sequential_execution():
    """Verify two-layer execution and future consumption."""
    from concurrent.futures import Future

    import torch

    from models.demos.qwen38_flash_next.tt.ngram_overlap import forward_with_ngram_overlap

    class FakeNGram:
        def __init__(self):
            self.calls = []

        def start_lookup(self, ids, previous_context=None):
            self.calls.append((ids.clone(), previous_context))
            future = Future()
            future.set_result((ids.to(torch.float32), ids[:, -1:].clone()))
            return future

    class FakeLayer0:
        def forward(self, h, *, mode, **kwargs):
            return h * 2

    class FakePLE:
        def __init__(self):
            self.ple = object()  # Mark this mock as a PLE-enabled layer.
            self.ngram = FakeNGram()
            self.ple_state = type("State", (), {"token_context": None})()

        def forward(
            self,
            h,
            *,
            mode,
            ple_input_ids,
            pending_ngram=None,
            **kwargs,
        ):
            if pending_ngram is None:
                embeddings, context = self.ngram.start_lookup(
                    ple_input_ids,
                    previous_context=self.ple_state.token_context,
                ).result()
            else:
                embeddings, context = pending_ngram.result()

            self.ple_state.token_context = context
            return h + embeddings

    ids = torch.tensor([[3], [7]])
    hidden = torch.ones((2, 1))

    sequential_ple = FakePLE()
    sequential_layer0 = FakeLayer0()

    sequential_h = sequential_layer0.forward(hidden, mode="decode")
    sequential_out = sequential_ple.forward(
        sequential_h,
        mode="decode",
        ple_input_ids=ids,
    )

    overlap_ple = FakePLE()
    overlap_out = forward_with_ngram_overlap(
        FakeLayer0(),
        overlap_ple,
        hidden,
        ids,
        mode="decode",
    )

    torch.testing.assert_close(
        overlap_out,
        sequential_out,
        rtol=0,
        atol=0,
    )

    assert torch.equal(
        overlap_ple.ple_state.token_context,
        sequential_ple.ple_state.token_context,
    )
