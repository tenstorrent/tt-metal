# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Flash and the standard Blaze output verdict with on-wire records, without a device."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ttnn
from models.demos.common.prefill.adapter import PrefillModelAdapter, get_adapter
from models.demos.common.prefill.runners import migration, prefill_producer
from models.demos.deepseek_v3_d_p.tt.runners import output_check
from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_layout import CONFIGS, KvLayout
from models.demos.nemochonk_flash_422b_a24b_preview.tt.validation import check_worker_padding, count_worker_output


@pytest.fixture
def worker(monkeypatch):
    cfg = load_config(Path(__file__).resolve().parents[1] / "fixtures")
    layout = KvLayout(cfg, (4, 4), range(26, 52), 2560, 1048576, 16)
    state = SimpleNamespace(
        kda=SimpleNamespace(geometry=layout.geo, num_slots=16, layer_ids=tuple(layout.gdp)), live_prefixes={15: 1}
    )
    table = SimpleNamespace(
        num_configs=lambda: 4,
        config_name=CONFIGS.__getitem__,
        config=lambda _: SimpleNamespace(num_slots=16),
    )
    monkeypatch.setattr(ttnn.experimental.disaggregation, "import_from_protobuf_file", lambda _: table)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda _: None)
    monkeypatch.setattr(migration, "_build_device_map", lambda *_: [(1, i, 900 + i) for i in range(16)])
    return state, [bytearray(layout.record_bytes(i)) for i in range(4)]


@pytest.mark.parametrize("field", [None, "key", "value", "index_key", "gdp_state", "conv_state"])
def test_last_rank_checks_all_real_state(worker, field, monkeypatch, capsys, expect_error):
    state, pages = worker
    if field in ("value", "key"):
        pages[0][0 if field == "value" else 256] = 0x7F  # E4M3 NaN
    if field == "index_key":
        pages[1][0], pages[1][64] = 255, 127  # BFP8_B nonfinite
    if field == "gdp_state":
        pages[2][:4] = bytes.fromhex("0000c07f")
    if field == "conv_state":
        pages[3][:2] = bytes.fromhex("c07f")
    seen = []

    def read(table, ids, cid, layer, slot, positions):
        assert len(ids) == 16
        seen.append((cid, layer, slot, positions[0], len(positions)))
        return [pages[cid]] + [bytes(len(pages[cid]))] * (len(positions) - 1)

    monkeypatch.setattr(prefill_producer, "_read_chunks", read)
    adapter = get_adapter("mistral_5_flash")

    def check():
        adapter.check_output_finite(
            1,
            state,
            SimpleNamespace(shape=(4, 4)),
            cache_num_users=17,
            slot_extents={15: 1},
            chunk_size=2560,
            sp_axis=0,
            tp_axis=1,
        )

    if field:
        with np.errstate(over="ignore"), expect_error(RuntimeError, "are not finite"):
            check()
    else:
        check()
    out = capsys.readouterr().out
    assert seen[:4] == [(0, 48, 15, 0, 1), (1, 48, 15, 0, 1), (2, 51, 15, 0, 80), (3, 51, 15, 0, 440)]
    assert seen[4:] == [(cid, layer, 15, 0, 4) for layer in (27, 32, 36, 40, 44, 48) for cid in (0, 1)]
    assert "Flash migration padding windows=6 slots=1 live_ends={15: 1}" in out
    assert f"[pp rank 1] {output_check.VERDICT} {'FAIL' if field else 'ok'}" in out
    if field:
        assert f"Flash output {field} nonfinite_rows=1 " in out


def test_only_live_index_and_kv_rows_are_checked(worker, expect_error):
    state, pages = worker
    tail = bytearray(pages[0])
    tail[704] = 0x7F  # Padding in the last transfer record must have no effect.
    reads = []

    def read(cid, layer, slot, positions):
        reads.append((slot, cid, positions[0]))
        if cid == 0 and len(positions) == 1:
            return [tail]
        return [pages[cid] for _ in positions]

    counts = count_worker_output(state, {0: 2561, 15: 1}, read)
    assert counts == {
        "key": (0, 2562),
        "value": (0, 2562),
        "index_key": (0, 2562),
        "gdp_state": (0, 2 * 40 * 64),
        "conv_state": (0, 2 * 28160),
    }
    assert (0, 0, 2560) in reads and (0, 1, 2560) in reads
    for extent in ({16: 1}, {0: 0}, {0: 1048577}):
        with expect_error(ValueError, "Invalid Flash output extent"):
            count_worker_output(state, extent, read)


@pytest.mark.parametrize("end", [49_984, 50_000, 50_047, 50_048, 51_200])
def test_worker_checks_latest_padding_after_a_longer_request(worker, end, expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_layout import KV_PITCH

    state, pages = worker
    high_water = {0: 1_048_576, 15: 51_200}
    state.live_prefixes = {0: 1_048_576, 15: end}
    dirty, seen = None, []

    def read(cid, layer, slot, positions):
        assert slot == 15 and layer >= 26
        seen.append((cid, layer, tuple(positions)))
        data = [pages[cid][:] for _ in positions]
        if dirty and dirty[:2] == (cid, layer):
            page, row = divmod(dirty[2] - positions[0], 32)
            if cid == 0:
                data[page][(row + 1) * KV_PITCH - 1] = 1
            else:
                face, r = 2 * (row // 16), row % 16
                data[page][16 * face + r] = 127
                data[page][64 + 256 * face + 16 * r] = 64
        return data

    def check():
        return check_worker_padding(state, high_water, read, range(26, 52))

    if end % 128 == 0:
        assert check() == 0 and not seen
        return
    assert check() == 6
    expected = tuple(range((end - 1) // 32 * 32, 50_048, 32))
    assert seen == [(cid, layer, expected) for layer in (27, 32, 36, 40, 44, 48) for cid in (0, 1)]
    for dirty in ((0, 27, end), (0, 48, 50_047), (1, 27, end), (1, 48, 50_047)):
        with expect_error(ValueError, "padding"):
            check()


@pytest.mark.parametrize("live", [{}, {15: 0}, {15: 51_201}, {14: 50_000}, {15: 50_000, 16: 1}])
def test_worker_rejects_invalid_live_prefixes(worker, live, expect_error):
    state, _ = worker
    state.live_prefixes = live
    with expect_error(ValueError, "live prefixes"):
        check_worker_padding(state, {15: 51_200}, None, range(26, 52))


def test_default_output_hook_keeps_last_kv_layer(monkeypatch, expect_error):
    kv = SimpleNamespace(storage=SimpleNamespace(shape=(6 * 16,)))
    calls = []
    monkeypatch.setattr(output_check, "check_output_finite", lambda *args, **kw: calls.append((args, kw)))
    PrefillModelAdapter.check_output_finite(
        None, 1, SimpleNamespace(kvpe=kv), "mesh", cache_num_users=16, slot_extents={}
    )
    assert calls == [((1, kv, "mesh"), dict(layer=5, num_layers=6, slot_extents={}))]
    with expect_error(RuntimeError, "no chunk was served"):
        output_check.report_output_finite(1, 51, {}, 0, 0, 0.1)
