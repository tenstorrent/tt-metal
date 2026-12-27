# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reassemble a Flash slot directly from Blaze migration records."""

import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import kda_chunk_n_tokens

from .kv_layout import (
    BFP8_TILE_BYTES,
    CONFIGS,
    KINDS,
    KV_PAD_ALIGNMENT,
    KV_PITCH,
    RECORD,
    GdpGeometry,
    decode_conv_state,
    decode_gdp_state,
)
from .model_config import FlashConfig


def decode_layer(layer, length, geo, read, *, start=0, check_padding=True):
    """Decode live rows at a final boundary. Skip the padding check for a slice of a longer prefix."""

    def pages(cid, positions, size):
        records = read(cid, positions)
        if len(records) != len(positions) or any(raw is None or len(raw) != size for raw in records):
            raise ValueError(f"Flash layer {layer} missing or malformed page for config {cid}")
        return records

    if layer in FlashConfig.DSA_LAYERS:
        # Use the producer's exact scaled FP8 and tiled BFP8_B readers.
        from models.demos.common.prefill.runners.prefill_producer import _decode_bfp8_chunk, _decode_scaled_fp8_kv_rows

        if start < 0 or start % RECORD or length <= 0:
            raise ValueError("Expected a record-aligned start and a positive DSA length")
        end = start + length
        padding = -end % KV_PAD_ALIGNMENT if check_padding else 0
        positions = range(start, end + padding, RECORD)

        def decode(cid, width, record_bytes):
            raw = pages(cid, positions, record_bytes)
            # A stale FP8 value multiplied by a zero scale would look clean
            # after decoding. Check the full DRAM row, including scales and pitch.
            if padding and cid == 0:
                for page_idx in range(length // RECORD, len(raw)):
                    first = max(0, length - page_idx * RECORD)
                    if any(raw[page_idx][first * KV_PITCH :]):
                        raise ValueError(f"Nonzero Flash KV padding in layer {layer} after token {end}")
            # Decode all validated pages in one pass, bounded by the input chunk.
            if cid == 0:
                rows = torch.frombuffer(bytearray().join(raw), dtype=torch.uint8).reshape(-1, KV_PITCH)
                values = _decode_scaled_fp8_kv_rows(rows, width)
            else:
                values = _decode_bfp8_chunk(b"".join(raw), width, pages=len(raw))
            # A partial tiled index record goes through the BFP8_B packer.
            # Compare zero values in face order using the common wire decoder.
            if padding and cid == 1 and values[length:].count_nonzero():
                raise ValueError(f"Nonzero Flash index padding in layer {layer} after token {end}")
            return values[:length]

        packed = decode(0, 576, RECORD * KV_PITCH)
        if packed[:, 512:].count_nonzero():
            raise ValueError(f"Unexpected rotary data in Flash layer {layer}")
        return {"value": packed[:, :256], "key": packed[:, 256:512], "index_key": decode(1, 128, 4 * BFP8_TILE_BYTES)}

    def snapshot(cid, count, size, decode):
        stride = kda_chunk_n_tokens(geo, KINDS[cid])
        records = pages(cid, range(0, count * stride, stride), size)
        return decode(geo, records.__getitem__)

    return {
        "gdp_state": snapshot(2, geo.recurrent_segments_per_layer, geo.recurrent_segment_bytes, decode_gdp_state),
        "conv_state": snapshot(3, geo.convolution_segments_per_layer, geo.convolution_segment_bytes, decode_conv_state),
    }


def validation_layers(device_map, rank, num_ranks):
    """One producer sees both stages. CI gives each validator only its own 4x4 device map."""
    if num_ranks not in (1, 2) or not 0 <= rank < num_ranks:
        raise ValueError("Flash needs one producer or two stage-local validators")
    chips = 32 // num_ranks
    if len(device_map) != chips or len(set(device_map.values())) != chips:
        raise ValueError(f"Expected {chips} distinct chips for Flash validator rank {rank}")
    count = FlashConfig.NUM_LAYERS // num_ranks
    return range(rank * count, (rank + 1) * count)


def _reference_manifest(root, real_len, tokens):
    manifest = json.loads((root / "manifest.json").read_text())
    if tokens != manifest["tokens"]:
        raise ValueError("Flash producer token IDs differ from the recorded prompt")
    # Recurrent state is defined only at the recorded boundary.
    if real_len != len(tokens) or not real_len:
        raise ValueError("Flash validation requires a replay ending at the requested prefix")
    return manifest


def check_blaze_inputs(summaries, trace_dir, tokens, *, accuracy, checkpoint):
    """Bind the job to the staged inputs before either rank opens the Galaxy."""
    from models.demos.common.prefill.runners.migration import is_per_host_storage
    from models.demos.common.prefill.runners.runner_utils import load_trace_token_ids

    from ..reference.golden import fingerprint
    from ..scripts.retokenize_prompt import token_hash

    if not Path(summaries).is_absolute() or is_per_host_storage(summaries):
        raise ValueError("PREFILL_SUMMARIES needs an absolute shared path for the two-rank KV table")
    root, checkpoint = Path(trace_dir), Path(checkpoint)
    ids = load_trace_token_ids(root)
    if len(ids) < tokens:
        raise ValueError(f"Flash requires {tokens} tokens, found {len(ids)} in {root}")
    vocab = json.loads((checkpoint / "config.json").read_text())["vocab_size"]
    if any(type(t) is not int or not 0 <= t < vocab for t in ids[:tokens]):
        raise ValueError("Invalid Flash token ID")
    # The reference and worker prefer the consolidated index when both names exist.
    index = "consolidated.safetensors.index.json"
    if not (checkpoint / index).exists():
        index = "model.safetensors.index.json"
    inputs = {name: fingerprint(checkpoint / name) for name in (index, "config.json", "tokenizer.json")}
    result = dict(tokens=tokens, token_ids_sha256=token_hash(ids[:tokens]), inputs=inputs)
    if accuracy:
        from ..scripts.compare_replays import checked_record
        from ..scripts.stored_replay import ORIGINAL_PROFILE
        from .stage import CHUNK

        manifest = _reference_manifest(root, tokens, ids)
        if manifest.get("profile") != ORIGINAL_PROFILE or manifest.get("chunk_size") != CHUNK:
            raise ValueError("Flash accuracy requires an original checkpoint replay at the serving chunk size")
        for name in ("params.json", "tekken.json"):
            if (checkpoint / name).exists():
                inputs[name] = fingerprint(checkpoint / name)
        if manifest.get("inputs") != inputs:
            raise ValueError("Flash reference and worker checkpoint inputs differ")
        # Only these records are read by check_slot. Each holds the full prefix or the terminal carry.
        start = (tokens - 1) // CHUNK * CHUNK
        for i in range(FlashConfig.NUM_LAYERS):
            checked_record(root, manifest, f"{start}-L{i}")
        result["manifest_sha256"] = fingerprint(root / "manifest.json")
    return result


class FlashStateChecks:
    """Collect the full prefix and its terminal recurrent snapshots for the producer verdict."""

    path = "Flash state limits"
    pcc_min = 0.99
    nrmse_max = 0.10

    def __init__(self):
        self.failures = []
        self.measured = {}
        self.lengths = {}

    def record(self, slot, length, layer, key, pcc, error):
        if self.lengths.setdefault(slot, length) != length:
            raise ValueError(f"Flash slot {slot} has inconsistent prefix lengths")
        fields = self.measured.setdefault(layer, {}).setdefault(slot, {})
        if key in fields:
            raise ValueError(f"Duplicate Flash measurement for slot {slot} L{layer} {key}")
        fields[key] = {"pcc": pcc, "nrmse": error}
        if not pcc >= self.pcc_min or not error <= self.nrmse_max:
            self.failures.append(f"slot {slot} L{layer} {key} PCC={pcc:.7f} NRMSE={error:.7f}")

    @property
    def window(self):
        return 0, max(self.lengths.values(), default=0)

    @property
    def layers_checked(self):
        return sorted(self.measured)

    def verdict(self):
        return {
            "window": list(self.window),
            "layers": self.layers_checked,
            "lengths": self.lengths,
            "limits": {"pcc_min": self.pcc_min, "nrmse_max": self.nrmse_max},
            "failures": list(self.failures),
            "measured": self.measured,
        }


def check_slot(
    table, device_map, slot_id, real_len, trace_dir, *, read_chunks, config, rank=0, num_ranks=1, checks=None
):
    from models.demos.common.prefill.runners.runner_utils import load_trace_token_ids

    root = Path(trace_dir)
    manifest = _reference_manifest(root, real_len, load_trace_token_ids(root))
    expected_names = list(CONFIGS)
    if [table.config_name(i) for i in range(table.num_configs())] != expected_names:
        raise ValueError("Unexpected Flash migration table")
    start = (real_len - 1) // manifest["chunk_size"] * manifest["chunk_size"]
    geo = GdpGeometry(config, 4)
    mins = {}
    report = checks if checks is not None else FlashStateChecks()
    for i in validation_layers(device_map, rank, num_ranks):

        def read(cid, positions, layer=i):
            return read_chunks(table, device_map, cid, layer, slot_id, positions)

        actual = decode_layer(i, real_len, geo, read)
        if checks is not None:
            fields = {"key", "value", "index_key"} if i in FlashConfig.DSA_LAYERS else {"gdp_state", "conv_state"}
            if actual.keys() != fields:
                raise ValueError(f"Unexpected Flash state fields for layer {i}")
        with safe_open(str(root / f"{start}-L{i}.safetensors"), framework="pt") as records:
            for key, value in actual.items():
                expected = records.get_tensor("post." + key).float()
                if value.shape != expected.shape or not value.isfinite().all() or not expected.isfinite().all():
                    raise ValueError(f"Invalid {key} at layer {i}")
                a, b = value.float().flatten(), expected.flatten()
                pcc = 1.0 if torch.equal(a, b) else float(torch.corrcoef(torch.stack([a, b]))[0, 1])
                error = float((a - b).norm() / b.norm().clamp_min(1e-12))
                if not math.isfinite(pcc) or not math.isfinite(error):
                    raise ValueError(f"Undefined Flash metrics for {key} at layer {i}")
                print(f"Flash layer={i} {key} PCC={pcc:.7f} NRMSE={error:.7f}")
                report.record(slot_id, real_len, i, key, pcc, error)
                mins[key] = min(mins.get(key, 1.0), pcc)
    # The multi-rank producer publishes failures in its usual rank JSON. Standalone checks still raise.
    if checks is None and report.failures:
        raise ValueError(
            f"Flash slot {slot_id} failed {len(report.failures)} state checks. First failure {report.failures[0]}"
        )
    return mins


def count_worker_output(state, slot_extents, read):
    """Inspect the last DSA and GDP states through their exported, single-owner records.

    DSA records are bounded to one input chunk at a time. GDP has one snapshot per live
    slot, at its final boundary. The extra packed-forward scratch slot is never a user.
    """
    from .stage import CHUNK, DEPTH

    dsa_layer = FlashConfig.DSA_LAYERS[-1]
    last = FlashConfig.NUM_LAYERS - 1
    if state.kda.layer_ids[-1] != last:
        raise ValueError("Missing final GDP layer from Flash state")
    counts = {}
    for slot, length in sorted(slot_extents.items()):
        if not 0 <= slot < state.kda.num_slots or not 0 < length <= DEPTH:
            raise ValueError(f"Invalid Flash output extent for slot {slot}")

        def check(layer, start, rows):
            def pages(cid, positions):
                return read(cid, layer, slot, positions)

            # This verdict counts nonfinite live values only. The migration
            # checks validate the padding separately at the final boundary.
            fields = decode_layer(layer, rows, state.kda.geometry, pages, start=start, check_padding=False)
            for key, value in fields.items():
                nonfinite = ~value.abs().amax(dim=-1).isfinite()
                bad, total = counts.get(key, (0, 0))
                counts[key] = (bad + int(nonfinite.sum()), total + nonfinite.numel())

        for start in range(0, length, CHUNK):
            check(dsa_layer, start, min(CHUNK, length - start))
        check(last, 0, length)
    return counts


def check_worker_padding(state, slot_extents, read, layers):
    """Blaze tracks the longest served request. Only the current prefix locates its migration padding."""
    ends = state.live_prefixes
    if ends.keys() != slot_extents.keys() or any(not 0 < end <= slot_extents[s] for s, end in ends.items()):
        raise ValueError("Flash live prefixes disagree with served slot extents")
    checked = 0
    for slot, end in sorted(ends.items()):
        if end % KV_PAD_ALIGNMENT == 0:
            continue
        # A boundary on a 32-row record still has up to three following records to clear.
        start = (end - 1) // RECORD * RECORD
        for layer in layers:
            if layer not in FlashConfig.DSA_LAYERS:
                continue

            def pages(cid, positions):
                return read(cid, layer, slot, positions)

            decode_layer(layer, end - start, state.kda.geometry, pages, start=start)
            checked += 1
    return checked


def check_worker_output(rank, state, mesh_device, slot_extents):
    """Run outside the timed region, after draining every forward on the last stage."""
    import time
    from functools import partial

    import ttnn
    from models.demos.common.prefill.runners.migration import _build_device_map, migration_table_path
    from models.demos.common.prefill.runners.prefill_producer import _read_chunks
    from models.demos.deepseek_v3_d_p.tt.runners.output_check import report_output_finite

    t0 = time.perf_counter()
    ttnn.synchronize_device(mesh_device)
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(migration_table_path())
    if tuple(table.config_name(i) for i in range(table.num_configs())) != CONFIGS:
        raise ValueError("Expected the four Flash cache configurations")
    if any(table.config(i).num_slots != state.kda.num_slots for i in range(len(CONFIGS))):
        raise ValueError("Flash table and user slot counts differ")
    ids = {(m, c): u for m, c, u in _build_device_map(mesh_device, tuple(mesh_device.shape))}
    layers = validation_layers(ids, rank, 2)
    read = partial(_read_chunks, table, ids)
    counts = count_worker_output(state, slot_extents, read)
    checked = check_worker_padding(state, slot_extents, read, layers)
    print(
        f"[pp rank {rank}] Flash migration padding windows={checked} slots={len(slot_extents)} "
        f"live_ends={dict(sorted(state.live_prefixes.items()))}",
        flush=True,
    )
    for name, (bad, total) in counts.items():
        print(f"[pp rank {rank}] Flash output {name} nonfinite_rows={bad} rows={total}", flush=True)
    report_output_finite(
        rank,
        FlashConfig.NUM_LAYERS - 1,
        slot_extents,
        sum(x for x, _ in counts.values()),
        sum(n for _, n in counts.values()),
        time.perf_counter() - t0,
    )
