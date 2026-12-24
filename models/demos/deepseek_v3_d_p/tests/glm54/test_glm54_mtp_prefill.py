# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Release golden, replay and prefill handoff contracts. The real launcher uses these same readers."""

import pytest
import torch

from models.demos.common.prefill.long_context_accuracy import fp64_golden as registry
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.golden import open_reference, products
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.golden_producer import produce
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.score import require_report, score, slices
from models.demos.deepseek_v3_d_p.tests.mtp_prefill.test_glm54_fp64 import tiny_layer


class _TinyCheckpoint:
    config = {"max_position_embeddings": 8192}
    source = {"files": {"config.json": [0, 0, 0, "abc"]}}

    def __init__(self):
        self.cfg, self.params, self.mtp, self.embedding, self.head = tiny_layer()
        self.cfg.hidden_size = 4
        self.cfg.num_hidden_layers = 4
        self.cfg.loop_first_layer = 1
        self.cfg.loop_last_layer = 2
        self.cfg.loop_count = 2
        self.cfg.loop_gate_eps = 1.1920929e-7
        self.cfg.vocab_size = len(self.embedding)
        self.cfg.indexer_types = ["full", "full", "shared", "full"]
        self.visits = []
        self.interrupt = False

    def assert_generation(self, source):
        assert source == self.source

    def text_config(self, n):
        return self.cfg

    def layer(self, i, dtype, lazy_experts=False):
        assert dtype == torch.float64
        self.visits.append(i)
        if self.interrupt and len(self.visits) == 5:
            raise IOError("interrupted after gate")
        return self.params

    def mtp_weights(self, dtype):
        assert dtype == torch.float64
        return self.mtp

    def loop_gates(self, dtype):
        return [
            dict(
                norm_weight=torch.ones(4, dtype=dtype),
                proj_weight=self.head[j : j + 1],
                proj_bias=torch.tensor([j + 0.125], dtype=dtype),
            )
            for j in range(2)
        ]

    def tensors(self, names, dtype):
        assert dtype == torch.float64
        table = {"embed": self.embedding, "norm": torch.ones(4, dtype=dtype), "head": self.head}
        return {k: table[k] for k in names}


@pytest.fixture
def golden(tmp_path, monkeypatch):
    monkeypatch.setenv(registry.ROOT_ENV, str(tmp_path))
    cp = _TinyCheckpoint()
    ids = torch.tensor([1, 3, 0, 2, 1, 4, 5])
    ref = produce(cp, cp.source, ids, "request", block=2)
    assert cp.visits == [0, 1, 2, 1, 2, 3, 4]
    assert ref.manifest["products"]["L1.window"]["start"] == 4
    assert "L2.index" not in ref.manifest["products"]
    assert ref.field("mtp.kv").dtype == torch.float64
    assert not torch.equal(ref.field("mtp.kv").float().double(), ref.field("mtp.kv"))
    return cp, ids, ref


def test_restart_preserves_cpu_history(golden, expect_error):
    cp, ids, ref = golden
    cp.visits.clear()
    cp.interrupt = True
    with expect_error(IOError, "interrupted"):
        produce(cp, cp.source, ids, "resume", block=2)
    with expect_error(registry.GoldenInvalid, "segments"):
        registry.open_golden("resume")
    cp.interrupt = False
    cp.visits.clear()
    new = produce(cp, cp.source, ids, "resume", block=2)
    assert cp.visits == [2, 3, 4]
    assert new.manifest["lookahead"] == ref.manifest["lookahead"]
    for name, product in new.read_sampled().items():
        assert torch.equal(ref.field(name), product)
    with expect_error(registry.GoldenMismatch, "token_source"):
        open_reference("resume", cp.cfg, cp.source, ids.flip(0))
    with expect_error(registry.GoldenMismatch, "weights_sha256"):
        open_reference("resume", cp.cfg, {"files": {"config.json": [0, 0, 0, "other"]}}, ids)
    torch.save(new.field("mtp.kv").float(), new.path / "mtp.kv.pt")
    with expect_error(registry.GoldenInvalid, "precision"):
        open_reference("resume", cp.cfg, cp.source, ids)


def test_cache_verdict_and_faults(golden, expect_error):
    cp, ids, ref = golden
    token = ref.manifest["lookahead"]

    def read(name, start, end):
        return ref.field(name, start, end).clone()

    valid = score(ref, cp.cfg, read, token)
    valid.update(rank=0, slot=0, identity=ref.identity, trace=True)
    assert not valid["failures"]
    require_report(valid, ref, cp.cfg, True)
    for bad in (
        dict(rank=1),
        dict(slot=2),
        dict(identity={}),
        dict(metrics={}),
        dict(trace=False),
        dict(failures=["skip"]),
    ):
        with expect_error(ValueError, ""):
            require_report(valid | bad, ref, cp.cfg, True)
    with expect_error(ValueError, "first error doubled index"):
        require_report(valid | {"failures": ["doubled index"]}, ref, cp.cfg, True)
    assert score(ref, cp.cfg, read, token + 1)["failures"]
    for fault in (lambda x: x * 2, lambda x: x.roll(1, 0), lambda x: x[[0] * len(x)], torch.zeros_like):

        def corrupt(name, start, end):
            actual = read(name, start, end)
            return fault(actual) if name == "mtp.index" else actual

        assert score(ref, cp.cfg, corrupt, token)["failures"]
    with expect_error(ValueError, "invalid readback"):
        score(ref, cp.cfg, lambda *args: torch.empty(0), token)


def test_reuse_across_prompt_boundaries(golden, expect_error):
    cp, ids, ref = golden
    with expect_error(ValueError, "complete prefix"):
        produce(cp, cp.source, ids, "bad", prefix_id="request")
    for size in (4, 6):
        parent = produce(cp, cp.source, ids[:size], f"base{size}", block=2, retain_prefix=True)
        extended = produce(cp, cp.source, ids, f"extended{size}", block=2, prefix_id=parent.golden_id)
        shorter = produce(cp, cp.source, ids[: size - 1], f"shorter{size}", block=2, prefix_id=parent.golden_id)
        direct = produce(cp, cp.source, ids[: size - 1], f"direct{size}", block=2)
        for got, want in ((extended, ref), (shorter, direct)):
            assert got.manifest["lookahead"] == want.manifest["lookahead"]
            for name, values in want.read_sampled().items():
                torch.testing.assert_close(got.field(name), values, rtol=1e-11, atol=1e-11)


def test_hidden_windows(golden, expect_error):
    cp, ids, ref = golden
    full = produce(cp, cp.source, ids, "full", block=2, retain_prefix=True, hidden_rows=len(ids))
    tail = produce(cp, cp.source, ids, "tail", block=2, hidden_rows=2)
    c = cp.cfg
    names = [name for name in full.manifest["products"] if name.startswith("H")]
    assert len(names) == c.num_hidden_layers + c.loop_last_layer - c.loop_first_layer + 1
    for name in names:
        torch.testing.assert_close(full.field(name)[-2:], tail.field(name), rtol=0, atol=0)
    with expect_error(ValueError, "bad hidden extent"):
        produce(cp, cp.source, ids, "bad", hidden_rows=len(ids) + 1)


def test_boundary_and_long_request_coverage():
    config = _TinyCheckpoint().cfg
    for rows in (5119, 5120, 5121, 1044480):
        fields = products(config, rows)
        for name, (start, _) in fields.items():
            if name.endswith(".window"):
                assert start == rows - config.loop_window_size
            else:
                assert start == (1039360 if rows == 1044480 else 0)
    probes = slices(0, 5121)
    positions = range(5121)
    assert [list(positions[probes[k]]) for k in ("first", "before-5120", "after-5120", "last")] == [
        [0],
        [5119],
        [5120],
        [5120],
    ]


def test_packed_index_plane_retains_shared_exponents():
    import ttnn
    from models.demos.deepseek_v3_d_p.utils.test_utils import packed_index_plane

    def cache(value):
        rows = torch.zeros((2, 1, 32, 32))
        rows[1].fill_(value)
        return ttnn.from_torch(rows, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)

    a, b = cache(1), cache(2)
    assert torch.equal(packed_index_plane(a, (1, 1), 0), packed_index_plane(b, (1, 1), 0))
    left, right = (packed_index_plane(t, (1, 1), 1) for t in (a, b))
    # Doubling these powers of two changes all 64 shared exponents and leaves all mantissas intact.
    assert left.shape == right.shape == (1, 1088)
    assert torch.all(left[:, :64] != right[:, :64])
    assert torch.equal(left[:, 64:], right[:, 64:])
