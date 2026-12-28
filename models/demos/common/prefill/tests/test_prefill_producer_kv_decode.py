# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from models.demos.common.prefill.runners import prefill_producer as producer
from models.demos.common.prefill.runners.prefill_producer import _decode_kv_chunk
from models.demos.deepseek_v3_d_p.tests.sparse_mla.synthetic_folds import save_synthetic_folds
from models.demos.deepseek_v3_d_p.utils.kv_folds import INDEX_KEY_DIM, IndexerKeyFold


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


def test_decode_packed_scaled_fp8_kv_chunk_with_page_padding():
    latent = torch.arange(32 * 512, dtype=torch.float32).reshape(32, 512).remainder(31).sub(15).to(torch.float8_e4m3fn)
    scales = torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=torch.float32).repeat(32, 1)
    rope = torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64).to(torch.bfloat16)
    rows = torch.full((32, 672), 0xA5, dtype=torch.uint8)
    rows[:, :512] = latent.view(torch.uint8)
    rows[:, 512:528] = scales.view(torch.uint8)
    rows[:, 528:656] = rope.view(torch.uint8)

    actual = _decode_kv_chunk(rows.numpy().tobytes(), head_dim=576)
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


class _Table:
    def __init__(self, layers, heads):
        self.names = [f"{kind}_h{head}" for kind in ("k", "v") for head in range(heads)]
        self.geometry = SimpleNamespace(
            num_layers=layers, num_slots=2, chunk_n_tokens=32, chunk_size_bytes=4352, max_sequence_length=64
        )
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
        return SimpleNamespace(device_group_index=group, noc_addr=(layer, config_id, position), size_bytes=4352)

    def get_device_group(self, index):
        return SimpleNamespace(fabric_node_ids=[SimpleNamespace(mesh_id=0, chip_id=index)])

    def read(self, unique_id, address, size):
        self.reads.append(address)
        assert size == 4352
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


def _bfp4_page(values):
    """The BFP4 tiles of ``values`` [32, 128], already on their group's grid: a face row shares its largest exponent,
    two codes a byte, the first in the low nibble."""
    faces = values.reshape(2, 16, 4, 2, 16).permute(2, 0, 3, 1, 4).reshape(4, 64, 16)
    exponent = torch.frexp(faces.abs().amax(-1)).exponent - 1
    codes = (faces.abs() / torch.exp2(exponent - 2.0)[..., None]).to(torch.uint8) | ((faces < 0).to(torch.uint8) << 3)
    pairs = codes.reshape(4, 512, 2)
    packed = pairs[..., 0] | (pairs[..., 1] << 4)
    return torch.cat(((exponent + 127).to(torch.uint8), packed), dim=1).numpy().tobytes()


@pytest.fixture
def folded_index_slot(tmp_path, monkeypatch):
    """A one-layer MLA slot with BFP4 index pages of folded keys, some past the clamp. ``check(stored)`` scores a cache
    that holds ``stored`` [64, 128] against ``check.table``; ``check.stored`` is the right one."""
    rows, kv_lora, rope = 64, 8, 4
    generator = torch.Generator().manual_seed(13)
    kvpe = torch.randn(rows, kv_lora + rope, generator=generator).to(torch.bfloat16)
    keys = torch.randn(rows, INDEX_KEY_DIM, generator=generator)
    keys[::5] *= 8
    (tmp_path / "metadata.json").write_text(json.dumps({"n_prompt_tokens": rows}))
    for folder, name, tensor in (
        ("kv_cache/layer_0", "kv_post_transform_layer_0", kvpe),
        ("indexer/indexer_k_layer_0", "indexer_k_layer_0", keys),
    ):
        path = tmp_path / f"{folder}.safetensors"
        path.parent.mkdir()
        save_file({name: tensor}, path)
    folds = tmp_path / "folds.safetensors"
    save_synthetic_folds(folds, torch.zeros(INDEX_KEY_DIM), layer=0)

    adapter = SimpleNamespace(
        name="sparse_mla",
        model_config=SimpleNamespace(KV_LORA_RANK=kv_lora, QK_ROPE_HEAD_DIM=rope, INDEX_HEAD_DIM=INDEX_KEY_DIM),
        kv_pe_interleave=False,
        cache_kind=lambda config: "index",
        load_hf_config=SimpleNamespace,
    )
    table = SimpleNamespace(
        num_configs=lambda: 2,
        config_name=str,
        config=lambda index: SimpleNamespace(num_layers=1, chunk_size_bytes=len(_bfp4_page(torch.zeros(32, 128)))),
        lookup=lambda layer, position, slot, config_id=0: SimpleNamespace(device_group_index=0),
        get_device_group=lambda index: SimpleNamespace(fabric_node_ids=[SimpleNamespace(mesh_id=0, chip_id=0)]),
    )
    monkeypatch.setattr(producer, "ADAPTER", adapter)
    monkeypatch.setattr(producer, "NUM_LAYERS", 1)
    monkeypatch.setattr(producer, "MTP_LEVELS", 0)
    monkeypatch.setenv("PREFILL_KV_FOLDS", str(folds))
    for name in ("PREFILL_PCC_GOLDEN_LEN", "PREFILL_DUMP_KV_DIR"):
        monkeypatch.delenv(name, raising=False)

    def check(stored):
        def read_chunks(table, device_map, config_id, layer, slot_id, positions, local_host=None):
            if config_id == 0:
                return [kvpe[p : p + 32].contiguous().view(torch.uint8).numpy().tobytes() for p in positions]
            return [_bfp4_page(stored[p : p + 32]) for p in positions]

        monkeypatch.setattr(producer, "_read_chunks", read_chunks)
        return producer._read_slot_kv_and_check_pcc_mla(table, {(0, 0): 0}, 0, rows, tmp_path)

    check.stored = IndexerKeyFold.load(folds, 0).stored_keys(keys)
    check.table = table
    return check


def test_folded_index_keys_are_scored_in_the_caches_basis(folded_index_slot, monkeypatch):
    assert folded_index_slot.stored.abs().max() == 7
    assert folded_index_slot(folded_index_slot.stored)["index"] == pytest.approx(1.0, abs=1e-6)
    monkeypatch.delenv("PREFILL_KV_FOLDS")
    assert folded_index_slot(folded_index_slot.stored)["index"] < 0.9


def test_folds_with_another_key_format_are_refused(folded_index_slot, expect_error):
    bfp8_chunk = len(_bfp8_page(torch.zeros(32, INDEX_KEY_DIM)))
    folded_index_slot.table.config = lambda index: SimpleNamespace(num_layers=1, chunk_size_bytes=bfp8_chunk)
    with expect_error(ValueError, "needs BFP4 index keys"):
        folded_index_slot(folded_index_slot.stored)


def test_a_folded_index_key_must_end_in_exactly_one(folded_index_slot, expect_error):
    # Beside an 8 the 1 is lost.
    folded_index_slot.stored[40, -16:] = torch.tensor([8.0] + [0.0] * 15)
    with expect_error(AssertionError, "1 folded index keys do not end in exactly 1"):
        folded_index_slot(folded_index_slot.stored)
