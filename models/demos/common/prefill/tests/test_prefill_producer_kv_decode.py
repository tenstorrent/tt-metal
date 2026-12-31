# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from models.demos.common.prefill.runners import prefill_producer as producer
from models.demos.common.prefill.runners.prefill_producer import _decode_kv_chunk


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["fp8_e4m3", "bfloat16"])
def test_decode_row_major_kv_chunk(dtype):
    head_dim = 576
    values = torch.linspace(-2, 2, 32 * head_dim, dtype=torch.float32).reshape(32, head_dim).to(dtype)
    raw = values.view(torch.uint8).numpy().tobytes()

    actual = _decode_kv_chunk(raw, head_dim)

    assert torch.equal(actual, values.float())


def test_decode_row_major_fp8_kv_chunk_with_page_padding():
    head_dim = 33
    row_size_bytes = 64
    values = (
        torch.arange(32 * head_dim, dtype=torch.float32).reshape(32, head_dim).remainder(31).to(torch.float8_e4m3fn)
    )
    padded = torch.full((32, row_size_bytes), 0xA5, dtype=torch.uint8)
    padded[:, :head_dim] = values.view(torch.uint8)

    actual = _decode_kv_chunk(padded.numpy().tobytes(), head_dim)

    assert torch.equal(actual, values.float())


@pytest.mark.parametrize("rope_dim,pitch", [(64, 672), (64, 704), (0, 576), (0, 528)])
def test_decode_packed_scaled_fp8_kv_chunk_with_page_padding(rope_dim, pitch):
    latent = torch.arange(32 * 512, dtype=torch.float32).reshape(32, 512).remainder(31).sub(15).to(torch.float8_e4m3fn)
    scales = torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=torch.float32).repeat(32, 1)
    rope = torch.arange(32 * rope_dim, dtype=torch.float32).reshape(32, rope_dim).to(torch.bfloat16)
    rows = torch.full((32, pitch), 0xA5, dtype=torch.uint8)
    rows[:, :512] = latent.view(torch.uint8)
    rows[:, 512:528] = scales.view(torch.uint8)
    rows[:, 528 : 528 + 2 * rope_dim] = rope.view(torch.uint8)

    actual = _decode_kv_chunk(rows.numpy().tobytes(), head_dim=512 + rope_dim)
    expected = torch.cat((latent.float() * scales.repeat_interleave(128, dim=-1), rope.float()), dim=-1)

    assert torch.equal(actual, expected)


def test_decode_unknown_kv_chunk_rejected(expect_error):
    with expect_error(ValueError, "unsupported"):
        _decode_kv_chunk(bytes(17), head_dim=576)


def _bfp8_page(values):
    # Integer values below 64 are exact with shared exponent 133. Encode the four tile faces
    # independently of the producer decoder, including the sign bit of every mantissa.
    tiles = values.reshape(32, 4, 32).permute(1, 0, 2)
    faces = tiles.reshape(4, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(4, 1024)
    mantissas = faces.abs().to(torch.uint8) | ((faces < 0).to(torch.uint8) << 7)
    return torch.cat((torch.full((4, 64), 133, dtype=torch.uint8), mantissas), dim=1).numpy().tobytes()


@pytest.mark.parametrize("model", ["kimi_k3_1", "mistral_5_flash"])
@pytest.mark.parametrize("length", [1, 16, 31, 32, 33, 127, 128, 129, 159, 160, 161, 639, 640, 641, 1360, 2559, 2560])
def test_migration_live_rows(model, length, monkeypatch):
    """Stale main and index rows after a live prefix must affect neither decoder."""
    from models.demos.deepseek_v3_d_p.tests.prefill_cases import get_case

    case = get_case(model)
    start, page_rows = 19 * 2560, 32
    positions = range(start, start + length, page_rows)
    pitch = case.KV_RECORD_BYTES // page_rows
    main = torch.zeros(len(positions), page_rows, pitch, dtype=torch.uint8)
    index = torch.zeros(len(positions), page_rows, 128)
    page, last = divmod(length - 1, page_rows)
    main[page, last, 0] = 0x38  # E4M3 1.0
    main[page, last, 512:516] = torch.ones(1).view(torch.uint8)
    index[page, last, 0] = 1

    table = _Table(layers=4, heads=1)
    table.sizes[0] = case.KV_RECORD_BYTES
    monkeypatch.setattr(producer.ttnn.experimental.disaggregation, "read_dram_umd_batch", table.read_batch)

    def decode():
        for position, kv, keys in zip(positions, main, index, strict=True):
            table.pages[3, 0, position] = kv.numpy().tobytes()
            table.pages[3, 1, position] = _bfp8_page(keys)
        table.reads.clear()
        tensors = case.migration_window(table, {(0, 0): 0}, start, length)
        assert sorted(table.reads) == sorted(table.pages)
        return tensors

    result = decode()
    assert {t.shape[0] for t in result} == {length}
    assert result[0][-1, 0] == result[1][-1, 0] == 1
    if last + 1 < page_rows:
        main[page, last + 1, 0] = 0x7F  # E4M3 NaN
        index[page, last + 1, 0] = 1
        torch.testing.assert_close(decode(), result, atol=0, rtol=0)


class _Table:
    def __init__(self, layers, heads):
        self.names = [f"{kind}_h{head}" for kind in ("k", "v") for head in range(heads)]
        self.geometry = SimpleNamespace(
            num_layers=layers, num_slots=2, chunk_n_tokens=32, chunk_size_bytes=4352, max_sequence_length=64
        )
        self.sizes = [self.geometry.chunk_size_bytes] * len(self.names)
        self.foreign = set()
        self.pages = {}
        self.reads = []

    def num_configs(self):
        return len(self.names)

    def config_name(self, index):
        return self.names[index]

    def config(self, index):
        return self.geometry

    def lookup(self, layer, position, slot, config_id):
        assert slot == 1
        group = 99 if (layer, config_id) in self.foreign else config_id % (len(self.names) // 2)
        return SimpleNamespace(
            device_group_index=group, noc_addr=(layer, config_id, position), size_bytes=self.sizes[config_id]
        )

    def get_device_group(self, index):
        return SimpleNamespace(fabric_node_ids=[SimpleNamespace(mesh_id=0, chip_id=index)])

    def read(self, unique_id, address, size):
        self.reads.append(address)
        assert size == self.sizes[address[1]] == len(self.pages[address])
        return self.pages[address]

    def read_batch(self, unique_ids, addresses, sizes):
        return b"".join(self.read(uid, address, size) for uid, address, size in zip(unique_ids, addresses, sizes))


@pytest.fixture
def gqa_trace(tmp_path, monkeypatch):
    def make(frame="hf"):
        layers, heads, rotary_dim = 32, 8, 128
        config = SimpleNamespace(NUM_LAYERS=layers, NUM_KEY_VALUE_HEADS=heads, HEAD_DIM=128, ROTARY_DIM=rotary_dim)
        monkeypatch.setattr(producer, "ADAPTER", SimpleNamespace(name="llama_3p1_8b", model_config=config))
        monkeypatch.setattr(producer, "NUM_LAYERS", layers)
        monkeypatch.delenv("PREFILL_PCC_GOLDEN_LEN", raising=False)
        table = _Table(layers, heads)
        cache_dir = tmp_path / "kv_cache"
        cache_dir.mkdir(exist_ok=True)
        (tmp_path / "metadata.json").write_text(json.dumps({"rope_frame": frame}))
        generator = torch.Generator().manual_seed(823)
        for layer in range(layers):
            key, value = [torch.randint(-63, 64, (1, heads, 64, 128), generator=generator).float() for _ in range(2)]
            half = rotary_dim // 2
            rotated = key.clone()
            rotated[..., :rotary_dim:2] = key[..., :half]
            rotated[..., 1:rotary_dim:2] = key[..., half:rotary_dim]
            save_file(
                {
                    f"key_cache_layer_{layer}": (rotated if frame == "meta" else key)[:, :, :33].contiguous(),
                    f"value_cache_layer_{layer}": value[:, :, :33].contiguous(),
                },
                cache_dir / f"layer_{layer}.safetensors",
            )
            for kind, tensor in enumerate((rotated, value)):
                for head in range(heads):
                    for position in (0, 32):
                        table.pages[layer, kind * heads + head, position] = _bfp8_page(
                            tensor[0, head, position : position + 32]
                        )
        monkeypatch.setattr(producer.ttnn.experimental.disaggregation, "read_dram_umd", table.read)
        monkeypatch.setattr(producer.ttnn.experimental.disaggregation, "read_dram_umd_batch", table.read_batch)
        return table, {(0, head): head for head in range(heads)}, tmp_path

    return make


# Both golden frames must match the same device pages; Meta keys must not be permuted a second time.
@pytest.mark.parametrize("frame", ["hf", "meta"])
def test_producer_gqa_pcc_reads_named_heads_and_rotates_only_keys(gqa_trace, frame):
    table, devices, trace = gqa_trace(frame)
    result = producer._read_slot_kv_and_check_pcc(table, devices, 1, 33, trace)
    assert result == pytest.approx({"k": 1.0, "v": 1.0}, abs=1e-6)
    assert set(table.reads) == {
        (layer, config, position)
        for layer in range(32)
        for config in range(table.num_configs())
        for position in (0, 32)
    }


# Missing ownership for the final layer must fail instead of producing PCC from a partial readback.
def test_producer_llama_gqa_rejects_missing_layer(gqa_trace, expect_error):
    table, devices, trace = gqa_trace()
    table.foreign.add((31, 0))
    with expect_error(KeyError, "no fabric node"):
        producer._read_slot_kv_and_check_pcc(table, devices, 1, 33, trace)


def _golden_metadata(path, **fields):
    (path / "metadata.json").write_text(json.dumps(fields))
    return path


@pytest.fixture
def pcc_window_env(monkeypatch):
    for name in (
        "PREFILL_PCC_TAIL_WINDOW",
        "PREFILL_PCC_WINDOW_START",
        "PREFILL_PCC_WINDOW_END",
        "PREFILL_PCC_GOLDEN_OFFSET",
        "PREFILL_PCC_GOLDEN_LEN",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    "capture_rows, real_len, expected",
    [
        ((250880, 256000), 256000, (250880, 0, 5120, 0)),
        ((250880, 256000), 253440, (250880, 0, 2560, 0)),
        ((100, 300), 300, (96, 4, 200, 0)),
    ],
    ids=["tail", "truncated-request", "unaligned-start"],
)
def test_pcc_window_follows_capture_rows(tmp_path, pcc_window_env, capture_rows, real_len, expected):
    trace = _golden_metadata(tmp_path, token_ids=[], capture_rows=list(capture_rows))
    assert producer._resolve_pcc_window(trace, real_len, 32) == expected


def test_pcc_window_caps_prefix_golden_at_its_length(tmp_path, pcc_window_env):
    trace = _golden_metadata(tmp_path, token_ids=list(range(4096)))
    assert producer._resolve_pcc_window(trace, 8192, 32) == (0, 0, 4096, 0)


def test_pcc_window_rejects_request_short_of_capture(tmp_path, pcc_window_env, expect_error):
    trace = _golden_metadata(tmp_path, token_ids=[], capture_rows=[250880, 256000])
    with expect_error(ValueError, "never reaches the captured window"):
        producer._resolve_pcc_window(trace, 250880, 32)


def test_pcc_window_rejects_golden_len_cap_on_windowed_golden(tmp_path, pcc_window_env, expect_error):
    trace = _golden_metadata(tmp_path, token_ids=[], capture_rows=[250880, 256000])
    pcc_window_env.setenv("PREFILL_PCC_GOLDEN_LEN", "56320")
    with expect_error(ValueError, "PREFILL_PCC_GOLDEN_LEN caps the compare"):
        producer._resolve_pcc_window(trace, 256000, 32)
