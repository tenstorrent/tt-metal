# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""DFlash 2 drafter taps through the H2D stream service (``TapIngest``) give the same batch as the host upload.

Runs on one device, or with ``DFLASH2_TEST_DP=<r> DFLASH2_TEST_TP=<n>`` on a ``(r, n)`` mesh (axes ``"dp"``, ``"tp"``)
with that shape's mesh graph descriptor, like ``test_dflash2_drafter.py``. Needs ``tt-train/sources`` on ``sys.path``
for ``dflash_taps`` (added below)."""

import os
import sys

import numpy as np
import pytest

import ttnn
import ttml
from ttml.models import dflash2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "sources"))

from ttml.models.dflash2.tap_ingest import TapIngest, command_queues, shared_anchors  # noqa: E402

TP = int(os.environ.get("DFLASH2_TEST_TP", "1"))
DP = int(os.environ.get("DFLASH2_TEST_DP", "1"))

SMALL = dict(
    hidden_size=512,
    intermediate_size=1024,
    num_layers=2,
    num_heads=8,
    num_kv_heads=8 if TP > 1 else 2,
    head_dim=64,
    vocab_size=2048,
    num_taps=3,
    target_hidden_size=256,
    sliding_window=96,
    mask_token_id=7,
)


@pytest.fixture(scope="module", autouse=True)
def _device():
    mgd_dir = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "mgd")
    if DP > 1:
        mgd, mesh = f"bh_galaxy_{DP}_{TP}_ring_ring.textproto", ttml.Mesh((DP, TP), ("dp", "tp"))
    elif TP > 1:
        mgd, mesh = f"bh_{TP}_1_ring_ring.textproto", ttml.Mesh((TP, 1), ("tp", "dp"))
    else:
        mgd, mesh = None, None
    if mesh is not None:
        path = os.path.join(mgd_dir, mgd)
        if "TT_MESH_GRAPH_DESC_PATH" not in os.environ and os.path.isfile(path):
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = os.path.abspath(path)
        ttml.open_device_mesh(mesh, num_command_queues=command_queues())
    yield
    if mesh is not None:
        ttml.close_device_mesh()


def _bf16_bits(a: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _clear_grads(model) -> None:
    for p in model.trainable_parameters().values():
        p.set_requires_grad(False)  # drops the accumulated gradient
        p.set_requires_grad(True)


def _loss(model, batch) -> float:
    loss = model.loss(batch)
    v = ttnn.to_torch(ttnn.get_device_tensors(loss.get_value())[0]).float().numpy().ravel()[0]
    loss.backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()
    return float(v)


@pytest.mark.parametrize("layout", ["rows", "device"])
@pytest.mark.parametrize("upload", ["borrowed", "from_torch"])  # upload="overlap": the test below
def test_streamed_taps_match_host_upload(upload, layout, tmp_path):
    """Five micro-batches through the shared-memory ring (more than its 3 slots, so slots are reused; the 2 staging
    buffers too) and the upload; each one's loss and fc gradient equal the host-upload path's on the same taps, and every
    upload's sampled devices are read back and checked bit for bit."""
    cfg = dflash2.DFlash2Config(**SMALL, tap_major_features=True)
    n, context = 2 * DP, 256
    model = dflash2.DFlash2Drafter(cfg)
    ingest = TapIngest(
        cfg, n, context, ring_path=str(tmp_path / "ring"), ring_slots=4, upload=upload, verify_every=1, layout=layout
    )
    rng = np.random.default_rng(5)
    for mb in range(5):
        taps = (rng.random((n, cfg.num_taps, context, cfg.target_hidden_size), dtype=np.float32) * 2 - 1).astype(
            np.float32
        )
        taps = (_bf16_bits(taps).astype(np.uint32) << 16).view(np.float32)  # bf16-representable
        tokens = rng.integers(0, cfg.vocab_size, (n, context))
        anchors = shared_anchors(rng, cfg, [context] * n, 8)

        ingest.forward(_bf16_bits(taps), mb, list(range(mb * n, (mb + 1) * n)), [context] * n, tokens)
        streamed, entry = ingest.next_batch(anchors)
        assert list(entry["seq_ids"]) == list(range(mb * n, (mb + 1) * n))
        l_stream = _loss(model, streamed)
        g_stream = ttnn.to_torch(ttnn.get_device_tensors(model.fc.weight.tensor.get_grad())[0]).float().numpy()
        _clear_grads(model)

        host = dflash2.make_batch(cfg, taps, tokens, anchors)
        l_host = _loss(model, host)
        g_host = ttnn.to_torch(ttnn.get_device_tensors(model.fc.weight.tensor.get_grad())[0]).float().numpy()
        _clear_grads(model)

        pcc = np.corrcoef(g_stream.ravel(), g_host.ravel())[0, 1]
        print(f"[pcc] micro-batch {mb}: streamed loss {l_stream:.6f} vs host {l_host:.6f}; fc grad pcc {pcc:.7f}")
        assert l_stream == pytest.approx(l_host, rel=1e-6), (l_stream, l_host)
        assert np.array_equal(g_stream, g_host) or pcc > 0.99999, pcc
    assert ingest.stats.micro_batches == 5 and ingest.stats.verified == 5
    ingest.close()


@pytest.mark.skipif(
    os.environ.get("TTML_NUM_COMMAND_QUEUES") != "2", reason="upload='overlap' needs TTML_NUM_COMMAND_QUEUES=2"
)
@pytest.mark.parametrize("layout", ["rows", "device"])
def test_overlapped_upload_matches_host_upload(layout, tmp_path):
    """``upload="overlap"``: each micro-batch after the first is copied on CQ1 while the previous one's backward runs on
    CQ0, into two device buffers that alternate. Six micro-batches (each buffer rewritten twice after its first upload);
    every one is read back and checked bit for bit, and its loss and fc gradient equal the host upload's."""
    cfg = dflash2.DFlash2Config(**SMALL, tap_major_features=True)
    n, context, count = 2 * DP, 256, 6
    model = dflash2.DFlash2Drafter(cfg)
    ingest = TapIngest(
        cfg, n, context, ring_path=str(tmp_path / "ring"), ring_slots=4, upload="overlap", verify_every=1, layout=layout
    )
    ctx = ttml.autograd.AutoContext.get_instance()
    rng = np.random.default_rng(11)
    data = []
    for _ in range(count):
        taps = (rng.random((n, cfg.num_taps, context, cfg.target_hidden_size), dtype=np.float32) * 2 - 1).astype(
            np.float32
        )
        taps = (_bf16_bits(taps).astype(np.uint32) << 16).view(np.float32)
        data.append((taps, rng.integers(0, cfg.vocab_size, (n, context)), shared_anchors(rng, cfg, [context] * n, 8)))

    def publish(mb):
        taps, tokens, _ = data[mb]
        ingest.forward(_bf16_bits(taps), mb, list(range(mb * n, (mb + 1) * n)), [context] * n, tokens)

    publish(0)
    for mb in range(count):
        taps, tokens, anchors = data[mb]
        streamed, entry = ingest.next_batch(anchors)
        assert list(entry["seq_ids"]) == list(range(mb * n, (mb + 1) * n))
        loss = model.loss(streamed)
        value = loss.get_value()
        loss.backward(False)
        ctx.reset_graph()
        if mb + 1 < count:
            publish(mb + 1)
            ingest.prefetch()  # the next micro-batch's CQ1 write, behind this backward on CQ0
        l_stream = float(ttnn.to_torch(ttnn.get_device_tensors(value)[0]).float().numpy().ravel()[0])
        g_stream = ttnn.to_torch(ttnn.get_device_tensors(model.fc.weight.tensor.get_grad())[0]).float().numpy()
        _clear_grads(model)
        del streamed, loss, value

        host = dflash2.make_batch(cfg, taps, tokens, anchors)
        l_host = _loss(model, host)
        g_host = ttnn.to_torch(ttnn.get_device_tensors(model.fc.weight.tensor.get_grad())[0]).float().numpy()
        _clear_grads(model)

        pcc = np.corrcoef(g_stream.ravel(), g_host.ravel())[0, 1]
        print(f"[pcc] overlap micro-batch {mb}: loss {l_stream:.6f} vs host {l_host:.6f}; fc grad pcc {pcc:.7f}")
        assert l_stream == pytest.approx(l_host, rel=1e-6), (l_stream, l_host)
        assert np.array_equal(g_stream, g_host) or pcc > 0.99999, pcc
    assert ingest.stats.micro_batches == count and ingest.stats.verified == count
    ingest.close()


@pytest.mark.skipif(not os.environ.get("DFLASH2_REAL_SHAPE_BLOCKS"), reason="set DFLASH2_REAL_SHAPE_BLOCKS to run")
@pytest.mark.parametrize("upload, layout", [("borrowed", "rows"), ("overlap", "rows"), ("overlap", "device")])
def test_streamed_matches_host_upload_at_real_shape(upload, layout, tmp_path):
    """The training shapes: the full drafter config, 2 sequences per replica of context 8192, and
    ``DFLASH2_REAL_SHAPE_BLOCKS`` blocks per sequence. Streamed micro-batches through the shared-memory ring give exactly
    the loss and fc gradient of the host upload of the same taps. ``borrowed``: one micro-batch. ``overlap`` (needs
    ``TTML_NUM_COMMAND_QUEUES=2``): four, so each device buffer gets a CQ1 write over its previous contents (micro-batches
    2 and 3, the ones compared); every micro-batch is read back and checked."""
    if upload == "overlap" and os.environ.get("TTML_NUM_COMMAND_QUEUES") != "2":
        pytest.skip("upload='overlap' needs TTML_NUM_COMMAND_QUEUES=2")
    blocks = int(os.environ["DFLASH2_REAL_SHAPE_BLOCKS"])
    cfg = dflash2.DFlash2Config(
        vocab_size=163840, num_taps=5, target_hidden_size=7168, sliding_window=2048, tap_major_features=True
    )
    n, context = 2 * DP, 8192
    count, compared = (1, [0]) if upload == "borrowed" else (4, [2, 3])
    model = dflash2.DFlash2Drafter(cfg)
    ingest = TapIngest(
        cfg, n, context, ring_path=str(tmp_path / "ring"), ring_slots=4, upload=upload, verify_every=1, layout=layout
    )
    ctx = ttml.autograd.AutoContext.get_instance()
    rng = np.random.default_rng(7)

    def draw():
        bits = (
            (rng.integers(0, 1 << 16, (n, cfg.num_taps, context, cfg.target_hidden_size), dtype=np.uint16) & 0x807F)
            | 0x3E80
        ).astype(np.uint16)
        return bits, rng.integers(0, cfg.vocab_size, (n, context)), shared_anchors(rng, cfg, [context] * n, blocks)

    data = draw()
    ingest.forward(data[0], 0, list(range(n)), [context] * n, data[1].astype(np.int32))
    for mb in range(count):
        bits, tokens, anchors = data
        streamed, _ = ingest.next_batch(anchors)
        loss = model.loss(streamed)
        value = loss.get_value()
        loss.backward(False)
        ctx.reset_graph()
        if mb + 1 < count:
            data = draw()
            ingest.forward(
                data[0], mb + 1, list(range((mb + 1) * n, (mb + 2) * n)), [context] * n, data[1].astype(np.int32)
            )
            ingest.prefetch()
        l_stream = float(ttnn.to_torch(ttnn.get_device_tensors(value)[0]).float().numpy().ravel()[0])
        g_stream = ttnn.to_torch(ttnn.get_device_tensors(model.fc.weight.tensor.get_grad())[0]).float().numpy()
        _clear_grads(model)
        del streamed, loss, value
        if mb not in compared:
            continue
        host = dflash2.make_batch(cfg, (bits.astype(np.uint32) << 16).view(np.float32), tokens, anchors)
        l_host = _loss(model, host)
        g_host = ttnn.to_torch(ttnn.get_device_tensors(model.fc.weight.tensor.get_grad())[0]).float().numpy()
        _clear_grads(model)
        del host
        pcc = np.corrcoef(g_stream.ravel(), g_host.ravel())[0, 1]
        print(
            f"[pcc] real shape, {blocks} blocks, {upload}, {layout} layout, micro-batch {mb}: streamed loss {l_stream:.6f} vs host "
            f"{l_host:.6f}; fc grad pcc {pcc:.7f}; fc grad bitwise equal: {np.array_equal(g_stream, g_host)}; "
            f"verified {ingest.stats.verified}; upload on the critical path {ingest.stats.upload_each[-1]:.3f} s for "
            f"{bits.nbytes / 1e9:.2f} GB"
        )
        assert l_stream == pytest.approx(l_host, rel=1e-6), (l_stream, l_host)
        assert np.array_equal(g_stream, g_host) or pcc > 0.99999, pcc
    assert ingest.stats.verified == count
    ingest.close()
