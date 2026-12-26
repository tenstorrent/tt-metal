# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Compare CPU continuation from local state and the native KV Manager's simulated peer."""

import argparse
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import reconstruct_scaled_fp8_kv_cache

from ..reference.config import load_config
from ..reference.golden import fingerprint, write_replay_metadata
from ..reference.model import NemoChonkReference, scaled_fp8_groups
from ..tt.kv_cache import KV_GEOMETRY
from ..tt.kv_layout import KV_PITCH, RECORD, KvLayout
from ..tt.model_config import FlashConfig
from ..tt.stage import CHUNK, DEPTH
from ..tt.validation import decode_layer
from .block_inputs import check_checkpoint
from .stored_replay import ORIGINAL_PROFILE, checkpoint_replay, metrics


def _tiled(values, dtype):
    t = ttnn.from_torch(values.contiguous(), layout=ttnn.TILE_LAYOUT, dtype=dtype)
    shard = t.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))
    return t, np.from_dlpack(shard).tobytes()


def _raw(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def _check_fields(fields, shapes):
    if fields.keys() != shapes.keys():
        raise ValueError("Unexpected prefix state fields")
    for name, shape in shapes.items():
        t = fields[name]
        if t.shape != shape or t.dtype != torch.float32 or not torch.isfinite(t).all():
            raise ValueError(f"Invalid CPU prefix state in {name}")


def _dsa(fields):
    _check_fields(fields, {"value": (CHUNK, 256), "key": (CHUNK, 256), "index_key": (CHUNK, 128)})
    # Flash stores V before K. The shared cache reserves a zero rotary tail
    # and uses the Blackhole DRAM page pitch for each scaled FP8 row.
    vk = torch.cat((fields["value"], fields["key"]), dim=1).bfloat16()
    latent, scales = scaled_fp8_groups(vk, amax_floor=1e-4)
    pages = torch.zeros((len(vk), KV_PITCH), dtype=torch.uint8)
    pages[:, :512] = latent.reshape_as(vk).view(torch.uint8)
    pages[:, 512:528] = scales.reshape(len(vk), -1).contiguous().view(torch.uint8)
    packed = pages[:, : KV_GEOMETRY.packed_row_bytes].contiguous().view(torch.float8_e4m3fn)
    direct = reconstruct_scaled_fp8_kv_cache(packed, KV_GEOMETRY).float()
    index, data = _tiled(fields["index_key"].bfloat16(), ttnn.bfloat8_b)
    return (_raw(pages), data), dict(
        value=direct[:, :256], key=direct[:, 256:512], index_key=ttnn.to_torch(index).float()
    )


def _gdp(fields, geo):
    # The reference holds [head,V,K]. The native record is one [K,32] band.
    _check_fields(
        fields,
        {
            "gdp_state": (geo.nh_all, geo.dv, geo.dk),
            "conv_state": (geo.q_all + geo.k_all + geo.v_all, geo.conv_history),
        },
    )
    carry = fields["gdp_state"]
    tiles = carry.reshape(-1, RECORD, geo.dk).transpose(1, 2)
    _, recurrent = _tiled(tiles, ttnn.float32)
    history = fields["conv_state"].bfloat16()
    channels = torch.stack([geo.record_channels(i) for i in range(geo.conv_groups)])
    convolution = _raw(history[channels].transpose(1, 2))
    return (recurrent, convolution), dict(gdp_state=carry, conv_state=history)


def decode_source_layer(stream, layer, layout):
    def pages(cid, positions):
        return [stream.read(layout.record_bytes(cid)) for _ in positions]

    return decode_layer(layer, CHUNK, layout.geo, pages)


def _same(actual, expected, where):
    if actual.keys() != expected.keys():
        raise ValueError(f"State fields changed at {where}")
    for key, value in expected.items():
        torch.testing.assert_close(actual[key], value, rtol=0, atol=0, msg=lambda why: f"{where} {key} {why}")


def write_prompt(replay, manifest, layout, stream):
    """Serialize live records in layer, config and logical position order, without slot padding."""
    states = []
    for layer in layout.layers:
        stem = f"0-L{layer}"
        record = replay / f"{stem}.safetensors"
        if manifest["records"].get(stem) != fingerprint(record):
            raise ValueError(f"CPU record mismatch at {stem}")
        with safe_open(record, framework="pt") as src:
            fields = {k[5:]: src.get_tensor(k) for k in src.keys() if k.startswith("post.")}
            payloads, local = _dsa(fields) if layer in layout.dsa else _gdp(fields, layout.geo)
            for buf in payloads:
                stream.write(buf)
            states.append(local)
    return states


def read_prompt(stream, local, layout):
    received = []
    for layer, fields in zip(layout.layers, local, strict=True):
        decoded = decode_source_layer(stream, layer, layout)
        _same(decoded, fields, f"before continuation L{layer}")
        received.append(decoded)
    if stream.read(1):
        raise ValueError("Unexpected bytes after last layer")
    return received


@torch.no_grad()
def continue_prompt(checkpoint, suffix, local, received):
    """Stream the same checkpoint once per layer. All incoming state is in its serving precision."""
    if len(local) != FlashConfig.NUM_LAYERS or len(received) != len(local) or not 1 <= len(suffix) <= CHUNK:
        raise ValueError("Continuation requires all layers and a nonempty suffix of at most one chunk")
    spec = {"paths.hf": str(checkpoint), "reference.weight_dtype": "bfloat16"}
    end = CHUNK + len(suffix)
    for i, pair in enumerate(zip(local, received, strict=True)):
        ref = NemoChonkReference(spec, layers=[i])
        try:
            if i == 0:
                x = ref.embed_chunk(suffix)
                hidden = (x, x.clone())
            outputs = []
            states = []
            for h, cache in zip(hidden, pair, strict=True):
                state = ref.new_state(end)
                ref.load_state(state, i, cache, CHUNK)
                outputs.append(ref.forward_layer(i, h, CHUNK, state))
                states.append(ref.state_tensors(state, i, end))
            _same(states[0], states[1], f"after continuation L{i}")
            torch.testing.assert_close(*outputs, rtol=0, atol=0)
            hidden = outputs
            if i == len(local) - 1:
                logits = [ref.readout_chunk(h, logits_last_n=len(suffix))[1] for h in hidden]
                torch.testing.assert_close(*logits, rtol=0, atol=0)
                if not torch.isfinite(logits[0]).all() or not logits[0].count_nonzero():
                    raise ValueError("Invalid continuation logits")
                return logits[0].shape
        finally:
            ref.ckpt.close()
            del ref


def write_first_chunk(replay, manifest, dest):
    """Expose only the first verified checkpoint chunk to the common producer."""
    names = [f"0-L{i}" for i in range(FlashConfig.NUM_LAYERS)]
    if any(name not in manifest["records"] for name in names):
        raise ValueError("Expected all 52 first-chunk layer records")
    records = {name: manifest["records"][name] for name in names}
    for name, digest in records.items():
        src = replay / f"{name}.safetensors"
        if fingerprint(src) != digest:
            raise ValueError(f"Changed reference {name}")
        (dest / src.name).symlink_to(src.resolve())
    write_replay_metadata(dest, dict(manifest, tokens=manifest["tokens"][:CHUNK], records=records))


def recording_reader(layout, read_chunks, stream, *, expected_slot=0):
    """Tap the exact post-acknowledgment reads that supply the original CPU gate."""
    batches = iter((i, cid) for i in layout.layers for cid in ((0, 1) if i in layout.dsa else (2, 3)))

    def read(table, device_map, cid, layer, slot, positions):
        if slot != expected_slot or next(batches, None) != (layer, cid):
            raise ValueError("Expected one first-chunk state in global layer order")
        count = CHUNK // layout.tokens(cid) if cid < 2 else layout.segments(cid)
        stride = layout.tokens(cid)
        if list(positions) != list(range(0, count * stride, stride)):
            raise ValueError(f"Incorrect positions for layer {layer} config {cid}")
        pages = read_chunks(table, device_map, cid, layer, slot, positions)
        if len(pages) != count or any(p is None or len(p) != layout.record_bytes(cid) for p in pages):
            raise ValueError(f"Missing live bytes for layer {layer} config {cid}")
        for page in pages:
            stream.write(page)
        return pages

    return read


def prefix_inputs(checkpoint, replay, tokens):
    manifest = json.loads((replay / "manifest.json").read_text())
    if (
        manifest["profile"] != ORIGINAL_PROFILE
        or not manifest["inputs"]
        or manifest.get("layer_record_start", 0) != 0
        or manifest["chunk_size"] != CHUNK
        or type(tokens) is not int
        or not 1 <= tokens <= CHUNK
        or len(manifest["tokens"]) < CHUNK + tokens
    ):
        raise ValueError("Expected a complete FP32 chunk and a nonempty suffix")
    if json.loads((replay / "metadata.json").read_text())["token_ids"] != manifest["tokens"]:
        raise ValueError("Producer tokens differ from the CPU replay")
    check_checkpoint(checkpoint, manifest["inputs"])
    cfg = load_config(checkpoint)
    layout = KvLayout(cfg, (4, 4), range(cfg["num_hidden_layers"]), CHUNK, DEPTH, FlashConfig.MAX_USERS)
    return manifest, layout


def compare_worker_state(local, replay, stored_replay, checkpoint):
    """Attribute prefix drift before the CPU continuation modifies the captured state."""
    original, _ = checkpoint_replay(replay, stored_replay, load_config(checkpoint))
    tokens, chunk = original["tokens"], original["chunk_size"]
    if chunk != CHUNK or len(tokens) < chunk or len(local) != FlashConfig.NUM_LAYERS:
        raise ValueError("Expected one complete Flash worker prefix on all layers")

    def fields(folder, layer):
        with safe_open(str(folder / f"0-L{layer}.safetensors"), framework="pt") as src:
            return {k[5:]: src.get_tensor(k) for k in src.keys() if k.startswith("post.")}

    rows = []
    for layer, device in enumerate(local):
        original = fields(replay, layer)
        stored = fields(stored_replay, layer)
        if not device or not device.keys() == original.keys() == stored.keys():
            raise ValueError(f"Worker state fields differ at layer {layer}")
        for key, value in device.items():
            rows.append(
                dict(
                    layer=layer,
                    field=key,
                    original=metrics(value, original[key]),
                    stored=metrics(value, stored[key]),
                    storage_only=metrics(stored[key], original[key]),
                )
            )
    return rows


def submit_prefix(binary, tmp, tokens, *, slot=0):
    """Require exactly one completed native engine test before reading the worker's caches."""
    test = "FlashPrefillWorker.SubmitsPrefixAndRetiresLayers"
    prefix, report = tmp / "prefix.bin", tmp / "pipeline.xml"
    if report.exists():
        raise FileExistsError("Use a fresh directory for each native prefix")
    if len(tokens) != CHUNK or any(not 0 <= t < 262144 for t in tokens):
        raise ValueError("Expected one complete Flash prefix with in-vocabulary token IDs")
    with prefix.open("xb") as out:
        out.write(struct.pack(f"<{CHUNK}I", *tokens))
    subprocess.run(
        [str(binary.resolve()), f"--gtest_filter={test}", f"--gtest_output=xml:{report}"],
        env=dict(os.environ, TT_DGEN_FLASH_PREFIX=str(prefix), TT_DGEN_FLASH_PREFIX_SLOT=str(slot)),
        check=True,
        timeout=180,
    )
    # GTest exits successfully for skipped tests and unmatched filters.
    cases = ElementTree.parse(report).findall(".//testcase") if report.is_file() else []
    if (
        len(cases) != 1
        or f"{cases[0].get('classname')}.{cases[0].get('name')}" != test
        or cases[0].get("result") != "completed"
        or cases[0].find("failure") is not None
        or cases[0].find("skipped") is not None
    ):
        raise RuntimeError("The native Flash prefix did not complete")
    if slot:
        field = cases[0].find("./properties/property[@name='prefix_slot']")
        if field is None or field.get("value") != str(slot):
            raise RuntimeError(f"Native client did not confirm submission to slot {slot}")


def native_transfer(export, binary, tmp, *, live_worker=False):
    """Move a committed prefix to the simulated receiver, using UMD bytes as an independent oracle."""
    if (tmp / "received.bin").exists():
        raise FileExistsError("Use a fresh handoff directory for each transfer")
    test = "ReadsLiveWorkerPrefix" if live_worker else "MovesOnlySelectedKVAndEverySnapshot"
    subprocess.run(
        [str(binary.resolve()), f"--gtest_filter=FlashPrefillExport.{test}"],
        env=dict(
            os.environ,
            KV_FLASH_EXPORT_DIR=str(export.resolve()),
            KV_FLASH_EXPORT_SLOTS=str(FlashConfig.MAX_USERS),
            KV_FLASH_STATE_DIR=str(tmp.resolve()),
            KV_FLASH_LIVE_WORKER=str(int(live_worker)),
        ),
        check=True,
        timeout=240,
    )
    # A skipped or unrecognized gtest can exit successfully without moving a byte.
    if not (tmp / "received.bin").is_file() or not (tmp / "received.bin").stat().st_size:
        raise RuntimeError(f"KV Manager {test} produced no records")


def verify_transfer(checkpoint, suffix, tmp, local, layout, *, source):
    size = (tmp / "source.bin").stat().st_size
    with (tmp / "received.bin").open("rb") as stream:
        received = read_prompt(stream, local, layout)
    if fingerprint(tmp / "source.bin") != fingerprint(tmp / "received.bin"):
        raise ValueError("Native transfer changed the payload")
    shape = continue_prompt(checkpoint, suffix, local, received)
    return dict(
        mode=f"{source} to simulated KV Manager peer with CPU continuation",
        prefix=CHUNK,
        bytes=size,
        layers=len(local),
        fields=sum(map(len, local)),
        logit_shape=list(shape),
    )


def check_handoff(checkpoint, replay, export, binary, tokens):
    manifest, layout = prefix_inputs(checkpoint, replay, tokens)
    suffix = manifest["tokens"][CHUNK : CHUNK + tokens]
    with tempfile.TemporaryDirectory(prefix="flash-state-") as scratch:
        tmp = Path(scratch)
        with (tmp / "source.bin").open("xb") as stream:
            local = write_prompt(replay, manifest, layout, stream)
        native_transfer(export, binary, tmp)
        return verify_transfer(checkpoint, suffix, tmp, local, layout, source="CPU reference replay")


if __name__ == "__main__":
    # TTNN host conversion can trigger device discovery. Keep this CPU test off the live trays.
    os.environ.setdefault(
        "TT_METAL_MOCK_CLUSTER_DESC_PATH",
        str(
            Path(__file__).resolve().parents[4]
            / "tt_metal/third_party/tt-cluster-descriptors/blackhole/single_bh_galaxy_clus_desc"
            / "single_bh_galaxy_clus_desc.yaml"
        ),
    )
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "replay", "export", "binary"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tokens", type=int, default=1)
    print(json.dumps(check_handoff(**vars(parser.parse_args()))))
