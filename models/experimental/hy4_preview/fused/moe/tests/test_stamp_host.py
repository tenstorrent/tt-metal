# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host only: the stamp of the expert container (fused/moe/prepare.py container_stamp, "Container format" in its
docstring) and the two places that refuse files of another container: the loaders (prepare.check_stamp, called by
prepare.load_streams and fused/layer_mlp/program.py load_streams) and the conversion's completeness check
(fused/model/convert.py state).

    TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_galaxy.yaml> pytest <this file>

test_stamp_fields            what the stamp says of tp32, tp8g4 and the dense FFN: the entries a chip holds, which of
                             them are routed, the shared expert's entries, terms and group, the share, the bytes of an
                             entry in a bank
test_loader_refuses          a directory stamped for one shared group is refused for another (equal file sizes: the
                             shared expert would be read from zero entries), and so are another split, another
                             format number, another source and files without a stamp
test_convert_state           a layer with complete files is "unstamped" without a stamp, "complete" with this
                             tree's, "broken: stamp" with another container's; a stamp from the conversion's record
                             (convert.stamp_from_manifest) is refused when the record says another shared group
test_files_on_disk           the converted layers under $HY4_MOE_STREAMS (skipped where a split is not converted): each
                             is stamped and its stamp is what a loader of that split asks for, and its model record
                             (manifest.json and files.json, equal) names the run's checkpoint (run it with the family
                             of the directory: $HY4_HF_MODEL). It skips under spec 4.2's block, which sets no weight
                             variable; the B2 gate on the preview's adopted sets is
                                 HY4_FAMILY=preview HY4_HF_MODEL=/mnt/data/zni/models/Hy4-preview \
                                 HY4_MOE_STREAMS=/mnt/data/zni/hy4/kernel/weights/moe \
                                 HY4_SHARED_STREAMS=/mnt/data/zni/hy4/kernel/weights/moe_shared \
                                 HY4_MTP_STREAMS=/mnt/data/zni/hy4/kernel/weights/moe_mtp \
                                 HY4_MTP_SHARED_STREAMS=/mnt/data/zni/hy4/kernel/weights/moe_mtp_shared \
                                 pytest <this file> -k on_disk        -> "4 passed, 0 skipped" (after C2's adoption)
test_shared_files_on_disk    the same for the shared-order layers under $HY4_SHARED_STREAMS (format 2: shared_state,
                             check_shared_stamp, the record in manifest.shared.json and files.shared.json)
test_mtp_files_on_disk       the preview's MTP layer under $HY4_MTP_STREAMS / $HY4_MTP_SHARED_STREAMS against its record
                             (skipped for a checkpoint without an MTP layer)

The model record (prepare.py docstring; hy4_specs/hy4_backbone_decode_spec.md 3.4 and B2), on synthetic checkpoints
(``Synthetic``: the family's frozen config, a small embedding, and the expert tensors at their real shapes in a
sparse safetensors file, only the experts the tests read holding values) and containers built here from those
values by the container's own definition (``_chip``), not by prepare's derivation:
test_container_stamp_unchanged   container_stamp / shared_stamp equal their values at 0de1ab5e13b (the drafter's stamp
                                 on disk embeds the dense one, the preview's manifests the others)
test_record_refused              check_stamp, check_shared_stamp and load_shared refuse a missing record, one of the
                                 other family, of another fingerprint, of another revision (when both are known), each
                                 by its message
test_backbone_needs_a_checkpoint model="backbone" without HY4_HF_MODEL raises, naming the variable (the loaders, and
                                 prepare_layer / prepare_shared_layer before they read or write anything)
test_drafter_and_mtp_rules       the drafter's dense container is written and loaded with model=None; the MTP layer's
                                 record is the preview's identity, written and asked for by fused/mtp; tencent/Hy4 has
                                 no MTP layer
test_convert_stops_on_another_checkpoint  a layer whose record names another checkpoint stops the conversion before
                                 anything is written (another layer of the run included); --adopt-model refuses it
test_adopt_and_verify_paired     format 1 (tp8g4, tp32, the dense layer 0): --adopt-model writes the record after the
                                 source check, keeps <name>.pre_adopt, touches no tensor file; --verify --source passes;
                                 a second adoption is "already"; an entry that differs refuses the adoption (nothing
                                 written) and fails --verify --source where the checksums do not see it
test_source_check_whole_chip     an entry that differs alone is tried as the whole chip, which passes
test_adopt_and_verify_shared     format 2: --order shared reports and never converts; --adopt-model writes
                                 files.shared.json and the record only when the check passes; --verify [--source]
test_mtp_adoption                the preview's MTP layer, both formats, under its names (fused/mtp/weights.py,
                                 fused/serve/agentx/prepare_mtp_shared.py): files.json written, the preview's record
test_old_trees_ignore_the_record a manifest with a record passes the stamp comparison of a tree that does not know it
test_source_samples              the sampled (chip, entry) pairs: two routed entries on chips of different groups /
                                 chips, the shared expert's two entries on a chip of its group, a zero entry of another
                                 group; the dense layer's two terms of a slice on two chips; spread over the layers
test_loaders_default_to_the_backbone  own_stream, SharedLayers and layer_mlp load_streams refuse a set without a
                                 record when no model= is given
test_native_conversion_writes_the_record  convert of the dense layer 0 writes the record ("conversion") into
                                 manifest.json and files.json and passes --verify --source; an interrupted conversion
                                 over it leaves no JSON file (the layer is "missing", the loader refuses it)
test_shared_conversion_writes_the_record  prepare_shared_layer writes it into manifest.shared.json and
                                 files.shared.json (one chip of zeros: the JSON is tested, not the bytes); interrupted:
                                 no JSON file
test_prepare_refuses_another_checkpoint  prepare_layer / prepare_shared_layer and prepare's command line (exit 2) do not
                                 convert over a layer recorded for another checkpoint, and write nothing
test_host_only                   without TT_METAL_MOCK_CLUSTER_DESC_PATH every entry that packs streams (convert's
                                 --verify --source, --adopt-model, a conversion; adopt_layer, verify_source,
                                 source_check, prepare_layer, prepare_shared_layer, host_stream) refuses before ttnn
                                 is called; plain --verify needs no cluster

The tests of the synthetic world write about 4 GB (70 GB apparent, sparse files) under pytest's base temp: they skip
when it is on the root volume ("/" is full on the Galaxy host); give --basetemp (or TMPDIR) on a data volume, or set
HY4_TEST_ON_ROOT=1 where "/" has room.
"""

import json
import os
import shutil
from math import prod
from pathlib import Path

import pytest
import torch

from models.experimental.hy4_preview import checkpoint as CK
from models.experimental.hy4_preview.fused.model import convert
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe import prepare

STREAMS = prepare.DEFAULT_OUT


def test_stamp_fields():
    tp32, tp8, dense = (
        prepare.container_stamp("tp32"),
        prepare.container_stamp("tp8g4"),
        prepare.container_stamp("tp32", dense=True),
    )
    for stamp in (tp32, tp8, dense):
        assert stamp["format"] == prepare.FORMAT and stamp["dtype"] == "bfloat4_b" and stamp["source"] == "bf16"
        assert stamp["chips"] == 32
        json.dumps(stamp)  # plain values: it is written into manifest.json
    # tp32: every chip 1/32 of every routed expert (ids 0 .. 255) and of the shared expert's two terms
    assert (tp32["P"], tp32["S"], tp32["entries"], tp32["routed_entries"]) == (2, 4, 258, 256)
    assert tp32["shared_entries"] == [256, 257] and tp32["shared_terms"] == 2 and tp32["shared_group"] is None
    # tp8g4: a chip 1/8 of its group's 64 routed experts; the shared expert's two terms behind them, on one group
    assert (tp8["P"], tp8["S"], tp8["entries"], tp8["routed_entries"]) == (8, 1, 66, 64)
    assert tp8["shared_entries"] == [64, 65] and tp8["shared_terms"] == 2
    assert tp8["shared_group"] == prepare.GROUP_SHARED
    assert prepare.container_stamp("tp8g4", shared_group=1)["shared_group"] == 1
    # the dense FFN: 9 slices of two terms, no routed entry, no shared expert
    assert (dense["kind"], dense["entries"], dense["routed_entries"], dense["shared_entries"]) == ("dense", 18, 0, [])
    assert (dense["dense_slices"], dense["dense_terms"], dense["shared_terms"]) == (9, 2, 0)
    # an entry's bytes in a bank are the share's strides: 4 x as many for 4 x the channels
    assert tp32["entry_bytes_per_bank"] == {"gate_up": 55296, "down": 27648}
    assert tp8["entry_bytes_per_bank"] == {"gate_up": 221184, "down": 110592}


def _stamped(root, layer, split, stamp):
    path = prepare.manifest_path(root, layer, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"layer": layer, "split": split, **({"stamp": stamp} if stamp else {})}))


def test_loader_refuses(tmp_path, expect_error):
    _stamped(tmp_path, 5, "tp8g4", prepare.container_stamp("tp8g4"))
    assert prepare.check_stamp(tmp_path, 5, "tp8g4", model=None)["shared_group"] == prepare.GROUP_SHARED
    # the shared group changed and the files were kept: same sizes, the shared expert on other chips
    with expect_error(AssertionError, "holds another expert container"):
        prepare.check_stamp(tmp_path, 5, "tp8g4", shared_group=1, model=None)
    # files of one split read as another, as a dense layer, from another source
    _stamped(tmp_path, 5, "tp32", prepare.container_stamp("tp8g4"))
    with expect_error(AssertionError, "holds another expert container"):
        prepare.check_stamp(tmp_path, 5, "tp32", model=None)
    _stamped(tmp_path, 5, "tp32", prepare.container_stamp("tp32"))
    prepare.check_stamp(tmp_path, 5, "tp32", model=None)
    with expect_error(AssertionError, "holds another expert container"):
        prepare.check_stamp(tmp_path, 5, "tp32", dense=True, model=None)
    with expect_error(AssertionError, "holds another expert container"):
        prepare.check_stamp(tmp_path, 5, "tp32", source="mxfp8", model=None)
    # another format number
    _stamped(tmp_path, 6, "tp8g4", {**prepare.container_stamp("tp8g4"), "format": prepare.FORMAT + 1})
    with expect_error(AssertionError, "holds another expert container"):
        prepare.check_stamp(tmp_path, 6, "tp8g4", model=None)
    # files from before the stamp, and no files at all
    _stamped(tmp_path, 7, "tp8g4", None)
    with expect_error(AssertionError, "has no container stamp"):
        prepare.check_stamp(tmp_path, 7, "tp8g4", model=None)
    with expect_error(AssertionError, "has no container stamp"):
        prepare.check_stamp(tmp_path, 8, "tp8g4", model=None)


def _layer_on_disk(root, layer, split, stamp=None, shared_group=prepare.GROUP_SHARED):
    """A converted layer as the conversion leaves it, with one-byte files: manifest.json and files.json."""
    d = convert.layer_dir(root, layer, split)
    d.mkdir(parents=True, exist_ok=True)
    for name in convert.expected_files():
        (d / name).write_bytes(b"\0")
    want = prepare.container_stamp(split, dense=layer == 0)
    share = prepare.split_share(split)
    info = {
        "layer": layer,
        "split": split,
        "entries": want["entries"],
        "chips": 32,
        "bytes_per_chip": want["entries"] * share.expert_bytes + 768,
    }
    if prepare.split_groups(split):
        info["shared_group"] = shared_group
    files = {"layer": layer, "split": split, "complete": True, "files": {n: [1, ""] for n in convert.expected_files()}}
    if stamp is not None:
        info["stamp"] = files["stamp"] = stamp
    prepare.manifest_path(root, layer, split).write_text(json.dumps(info))
    (d / "files.json").write_text(json.dumps(files))


def test_convert_state(tmp_path, expect_error):
    assert convert.state(tmp_path, 5, split="tp8g4")[0] == "missing"
    _layer_on_disk(tmp_path, 5, "tp8g4")
    assert convert.state(tmp_path, 5, split="tp8g4")[0] == "unstamped"
    assert convert.stamp_from_manifest(tmp_path, 5, "tp8g4") == prepare.container_stamp("tp8g4")
    _layer_on_disk(tmp_path, 5, "tp8g4", stamp=prepare.container_stamp("tp8g4"))
    assert convert.state(tmp_path, 5, split="tp8g4")[0] == "complete"
    # files of another shared group: the sizes are the same, the layer is not complete
    _layer_on_disk(tmp_path, 5, "tp8g4", stamp=prepare.container_stamp("tp8g4", shared_group=1))
    assert convert.state(tmp_path, 5, split="tp8g4")[0].startswith("broken: stamp")
    # ... and a record of another shared group does not get this tree's stamp
    _layer_on_disk(tmp_path, 6, "tp8g4", shared_group=1)
    with expect_error(AssertionError, "records another container"):
        convert.stamp_from_manifest(tmp_path, 6, "tp8g4")
    # layer 0 is the dense FFN: its stamp is the dense one
    _layer_on_disk(tmp_path, 0, "tp32", stamp=prepare.container_stamp("tp32"))
    assert convert.state(tmp_path, 0, split="tp32")[0].startswith("broken: stamp")
    _layer_on_disk(tmp_path, 0, "tp32", stamp=prepare.container_stamp("tp32", dense=True))
    assert convert.state(tmp_path, 0, split="tp32")[0] == "complete"


@pytest.mark.parametrize("split", ["tp32", "tp8g4"])
def test_files_on_disk(split):
    layers = [n for n in range(78) if convert.layer_dir(STREAMS, n, split).is_dir() and (split == "tp32" or n > 0)]
    if not layers:
        pytest.skip(f"no layer of split {split} under {STREAMS}")
    states = {n: convert.state(STREAMS, n, split=split)[0] for n in layers}
    assert all(v == "complete" for v in states.values()), {n: v for n, v in states.items() if v != "complete"}
    for n in layers:
        prepare.check_stamp(STREAMS, n, split, dense=n == 0)
        _same_record(convert.records(STREAMS, n, split))
    with_shared = [n for n in layers if n > 0]
    if split == "tp8g4" and with_shared:
        other = (prepare.GROUP_SHARED + 1) % 4
        assert prepare.stamp_difference(
            prepare.read_stamp(STREAMS, with_shared[0], split), prepare.container_stamp(split, shared_group=other)
        ) == {"shared_group": (prepare.GROUP_SHARED, other)}
    assert os.path.isdir(STREAMS)


def _same_record(found: dict) -> None:
    """Both JSON files of a layer (manifest and files) are there and hold the same record (the loader reads the
    manifest's, --verify reads the files')."""
    assert len(found) == 2, sorted(map(str, found))
    first, second = found.values()
    assert first and first == second, {str(p): bool(r) for p, r in found.items()}


def test_shared_files_on_disk():
    from models.experimental.hy4_preview.fused.moe import shared as MS

    root, split = MS.ROOT, "tp8g4"
    layers = [n for n in range(1, 78) if prepare.shared_manifest_path(root, n, split).is_file()]
    if not layers:
        pytest.skip(f"no shared-order layer under {root} ($HY4_SHARED_STREAMS)")
    states = {n: convert.shared_state(root, n, split)[0] for n in layers}
    assert all(v == "complete" for v in states.values()), {n: v for n, v in states.items() if v != "complete"}
    for n in layers:
        kinds = tuple(json.loads(prepare.shared_manifest_path(root, n, split).read_text())["stamp"]["kinds"])
        prepare.check_shared_stamp(root, n, split, kinds=kinds)
        _same_record(convert.records(root, n, split, order="shared"))


def test_mtp_files_on_disk():
    from models.experimental.hy4_preview.fused.mtp import weights as MW

    ck = CK.checkpoint_or_none()
    if ck is None or "mtp" not in ck.forms:
        pytest.skip(f"{ck.name if ck else 'no checkpoint ($HY4_HF_MODEL unset)'}: no MTP layer to check")
    record, layer, seen = MW.model_record(), MW.MTP_LAYER, []
    for split in ("tp8g4", "tp32"):
        if convert.layer_dir(MW.DEFAULT_STREAMS, layer, split).is_dir():
            seen.append(split)
            assert convert.state(MW.DEFAULT_STREAMS, layer, split=split)[0] == "complete"
            prepare.check_stamp(MW.DEFAULT_STREAMS, layer, split, model=record)
            _same_record(convert.records(MW.DEFAULT_STREAMS, layer, split))
    root = MW.DEFAULT_SHARED_STREAMS
    if prepare.shared_manifest_path(root, layer, "tp8g4").is_file():
        seen.append("shared order")
        assert convert.shared_state(root, layer, "tp8g4")[0] == "complete"
        kinds = tuple(json.loads(prepare.shared_manifest_path(root, layer, "tp8g4").read_text())["stamp"]["kinds"])
        prepare.check_shared_stamp(root, layer, "tp8g4", kinds=kinds, model=record)
        _same_record(convert.records(root, layer, "tp8g4", order="shared"))
    if not seen:
        pytest.skip(f"no MTP layer under {MW.DEFAULT_STREAMS} or {root} ($HY4_MTP_STREAMS, $HY4_MTP_SHARED_STREAMS)")


# ---------------------------------------------------------------------------------------------------------------
# The model record (prepare.py docstring; hy4_specs/hy4_backbone_decode_spec.md 3.4)
# ---------------------------------------------------------------------------------------------------------------
# container_stamp() and shared_stamp() as 0de1ab5e13b wrote them: the drafter's stamp on disk embeds the dense one
# (fused/dfly2/weights.py layout_stamp) and the preview's manifests hold the others, so they may not change.
_ORDER_1 = {
    "gate_up": "bank > entry > item > K tile > (gate, up)",
    "down": "bank > entry > output tile column > K tile",
}
_COMMON = {
    "dtype": "bfloat4_b",
    "source": "bf16",
    "rounding": "host, once: BFP4 of the source value",
    "tiles": "of W^T",
    "order": _ORDER_1,
}
STAMPS_0DE1AB5 = {
    "tp32": {
        "format": 1,
        "split": "tp32",
        "kind": "moe",
        "chips": 32,
        "P": 2,
        "S": 4,
        "entries": 258,
        "routed_entries": 256,
        "shared_entries": [256, 257],
        "shared_terms": 2,
        "shared_group": None,
        "dense_slices": 0,
        "dense_terms": 0,
        **_COMMON,
        "entry_bytes_per_bank": {"gate_up": 55296, "down": 27648},
    },
    "tp8g4": {
        "format": 1,
        "split": "tp8g4",
        "kind": "moe",
        "chips": 32,
        "P": 8,
        "S": 1,
        "entries": 66,
        "routed_entries": 64,
        "shared_entries": [64, 65],
        "shared_terms": 2,
        "shared_group": 3,
        "dense_slices": 0,
        "dense_terms": 0,
        **_COMMON,
        "entry_bytes_per_bank": {"gate_up": 221184, "down": 110592},
    },
    "ep": {
        "format": 1,
        "split": "ep",
        "kind": "moe",
        "chips": 32,
        "P": 64,
        "S": 1,
        "entries": 8,
        "routed_entries": 8,
        "shared_entries": [],
        "shared_terms": 0,
        "shared_group": None,
        "dense_slices": 0,
        "dense_terms": 0,
        **_COMMON,
        "entry_bytes_per_bank": {"gate_up": 1769472, "down": 884736},
    },
    "tp32 dense": {
        "format": 1,
        "split": "tp32",
        "kind": "dense",
        "chips": 32,
        "P": 2,
        "S": 4,
        "entries": 18,
        "routed_entries": 0,
        "shared_entries": [],
        "shared_terms": 0,
        "shared_group": None,
        "dense_slices": 9,
        "dense_terms": 2,
        **_COMMON,
        "entry_bytes_per_bank": {"gate_up": 55296, "down": 27648},
    },
    "tp8g4 shared order": {
        "format": 2,
        "split": "tp8g4",
        "kind": "moe",
        "chips": 32,
        "P": 8,
        "S": 1,
        "entries": 66,
        "routed_entries": 64,
        "shared_entries": [64, 65],
        "shared_terms": 2,
        "shared_group": 3,
        "dense_slices": 0,
        "dense_terms": 0,
        **_COMMON,
        "order": {
            "gate_up": "entry > (gate, up) > K tile row > tile column (= bank)",
            "down": "entry > K tile row > output tile column (bank = column % 8)",
        },
        "entry_bytes_per_bank": {"gate_up": 221184, "down": 110592},
        "kinds": ["gate_up", "down"],
        "placement": "DRAM interleaved",
    },
}


def test_container_stamp_unchanged():
    assert prepare.container_stamp("tp32") == STAMPS_0DE1AB5["tp32"]
    assert prepare.container_stamp("tp8g4") == STAMPS_0DE1AB5["tp8g4"]
    assert prepare.container_stamp("ep") == STAMPS_0DE1AB5["ep"]
    assert prepare.container_stamp("tp32", dense=True) == STAMPS_0DE1AB5["tp32 dense"]
    assert prepare.shared_stamp("tp8g4", kinds=("gate_up", "down")) == STAMPS_0DE1AB5["tp8g4 shared order"]
    # the record is not part of the stamp
    for stamp in (prepare.container_stamp("tp8g4"), prepare.shared_stamp("tp8g4")):
        assert prepare.RECORD not in stamp


I, H = L.INTERMEDIATE, L.HIDDEN
SHARD = "model-00001-of-00001.safetensors"
MOE_LAYER = 5
MTP_LAYER = 78  # fused/mtp/weights.py MTP_LAYER
MTP_PREFIX = "model.mtp_layers.0.mlp."


def _bf16_bytes(t) -> bytes:
    return t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()


class Synthetic:
    """A checkpoint directory of ``family``: its frozen text config as config.json (flat: what checkpoint() reads
    from either file), an index, and ONE safetensors file whose tensors have their real shapes but hold data only
    where ``put`` wrote it (the file is sparse: the rest reads as zeros). The embedding is a small [256, 64] one
    (the fingerprint is a hash of its rows; the vocabulary is validated from the config)."""

    def __init__(self, root: Path, family: str, shapes: dict, seed: int):
        self.root, self.family = Path(root), family
        self.root.mkdir(parents=True)
        (self.root / "config.json").write_text(json.dumps(CK.frozen_text(family)))
        shapes = {CK.EMBEDDING: (256, 64), **shapes}
        header, offset = {}, 0
        for name, shape in shapes.items():
            n = prod(shape) * 2
            header[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [offset, offset + n]}
            offset += n
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        self.base, self.header, self.blocks = 8 + len(raw), header, {}
        with open(self.root / SHARD, "wb") as f:
            f.write(len(raw).to_bytes(8, "little"))
            f.write(raw)
            f.truncate(self.base + offset)
        index = {"metadata": {}, "weight_map": {name: SHARD for name in shapes}}
        (self.root / "model.safetensors.index.json").write_text(json.dumps(index))
        self.gen = torch.Generator().manual_seed(seed)
        self.put(CK.EMBEDDING, 0, torch.randn(256, 64, generator=self.gen))

    def shape(self, name):
        return self.header[name]["shape"]

    def put(self, name, first, value):
        """``value`` [k, ..] at index ``first`` of the tensor's first dimension (experts of a 3-D tensor, rows of a
        2-D one)."""
        shape = self.shape(name)
        value = value.to(torch.bfloat16).reshape(-1, *shape[1:])
        with open(self.root / SHARD, "r+b") as f:
            f.seek(self.base + self.header[name]["data_offsets"][0] + first * prod(shape[1:]) * 2)
            f.write(_bf16_bytes(value))
        self.blocks.setdefault(name, []).append((first, value))

    def random(self, *shape, scale=0.02):
        return torch.randn(*shape, generator=self.gen) * scale

    def rows(self, name, a, b):
        """[a, b) of the first dimension as written (zeros elsewhere), BF16."""
        out = torch.zeros(b - a, *self.shape(name)[1:], dtype=torch.bfloat16)
        for first, value in self.blocks.get(name, []):
            lo, hi = max(a, first), min(b, first + value.shape[0])
            if lo < hi:
                out[lo - a : hi - a] = value[lo - first : hi - first]
        return out

    def has(self, name, index) -> bool:
        return any(first <= index < first + v.shape[0] for first, v in self.blocks.get(name, []))


def _moe_shapes(prefix):
    return {
        prefix + "experts.gate_up_proj": (256, 2 * I, H),
        prefix + "experts.down_proj": (256, H, I),
        prefix + "shared_experts.gate_proj.weight": (I, H),
        prefix + "shared_experts.up_proj.weight": (I, H),
        prefix + "shared_experts.down_proj.weight": (H, I),
    }


def _dense_shapes(prefix):
    return {
        prefix + "gate_proj.weight": (9 * I, H),
        prefix + "up_proj.weight": (9 * I, H),
        prefix + "down_proj.weight": (H, 9 * I),
    }


def _sampled_experts(layer, split) -> set:
    """The routed experts (checkpoint ids) the source check of ``layer`` reads."""
    groups = prepare.split_groups(split)
    out = set()
    for chip, entry in prepare.source_samples(layer, split):
        base, count = prepare.group_experts(split, prepare.chip_group(split, chip)[0]) if groups else (0, 256)
        if entry < count:
            out.add(base + entry)
    return out


def _fill_moe(ck: Synthetic, prefix, layer):
    for e in sorted(_sampled_experts(layer, "tp8g4") | _sampled_experts(layer, "tp32")):
        ck.put(prefix + "experts.gate_up_proj", e, ck.random(1, 2 * I, H))
        ck.put(prefix + "experts.down_proj", e, ck.random(1, H, I))
    for n in ("gate", "up"):
        ck.put(prefix + f"shared_experts.{n}_proj.weight", 0, ck.random(I, H))
    ck.put(prefix + "shared_experts.down_proj.weight", 0, ck.random(H, I))


def _fill_dense(ck: Synthetic, prefix, layer):
    slices = sorted({entry // 2 for _, entry in prepare.source_samples(layer, "tp32", dense=True)})
    down = torch.zeros(H, 9 * I)
    for j in slices:
        ck.put(prefix + "gate_proj.weight", j * I, ck.random(I, H))
        ck.put(prefix + "up_proj.weight", j * I, ck.random(I, H))
        down[:, j * I : (j + 1) * I] = ck.random(H, I)
    ck.put(prefix + "down_proj.weight", 0, down)


def _chip(ck: Synthetic, split, chip, prefix, dense=False):
    """(gate, up [E, c, 6144], down [E, 6144, c]) fp32 of a chip by the container's definition (prepare.py's
    docstring: the entries, the shared expert's two BFP4 terms as BF16, the dense FFN's nine slices of two terms),
    from the values written into ``ck``. Not prepare's derivation: the source check is compared with this."""
    if dense:
        c = I // 32
        c0 = chip * c
        down = ck.rows(prefix + "down_proj.weight", 0, H).float()
        gate, up, dn = [], [], []
        for j in range(9):
            gu = torch.cat(
                (
                    ck.rows(prefix + "gate_proj.weight", j * I, (j + 1) * I),
                    ck.rows(prefix + "up_proj.weight", j * I, (j + 1) * I),
                )
            ).float()
            d = down[:, j * I : (j + 1) * I]
            # (two terms of zeros are zeros: only the slices that hold values go through the BFP4 rounding)
            tg = L.two_terms(gu[None]) if gu.any() else torch.zeros(2, *gu.shape)
            td = L.two_terms(d[None].contiguous()) if d.any() else torch.zeros(2, *d.shape)
            for t in range(2):
                gate.append(tg[t, c0 : c0 + c])
                up.append(tg[t, I + c0 : I + c0 + c])
                dn.append(td[t][:, c0 : c0 + c])
        return torch.stack(gate), torch.stack(up), torch.stack(dn)
    groups = prepare.split_groups(split)
    if groups:
        n, g = groups
        group, part = chip % g, chip // g
        c = I // n
        c0, ids, holds_shared = (
            part * c,
            [group * (256 // g) + e for e in range(256 // g)],
            group == prepare.GROUP_SHARED,
        )
    else:
        c = I // prepare.split_chips(split)
        c0, ids, holds_shared = chip * c, list(range(256)), True
    gu_name, dn_name = prefix + "experts.gate_up_proj", prefix + "experts.down_proj"
    gate, up, dn = [], [], []
    for x in ids:
        if ck.has(gu_name, x):
            w, d = ck.rows(gu_name, x, x + 1)[0], ck.rows(dn_name, x, x + 1)[0]
            gate.append(w[c0 : c0 + c].float())
            up.append(w[I + c0 : I + c0 + c].float())
            dn.append(d[:, c0 : c0 + c].float())
        else:
            gate.append(torch.zeros(c, H))
            up.append(torch.zeros(c, H))
            dn.append(torch.zeros(H, c))
    sg = torch.cat(
        (
            ck.rows(prefix + "shared_experts.gate_proj.weight", 0, I),
            ck.rows(prefix + "shared_experts.up_proj.weight", 0, I),
        )
    )
    terms = L.two_terms(sg[None].float()).to(torch.bfloat16)
    dterms = L.two_terms(ck.rows(prefix + "shared_experts.down_proj.weight", 0, H)[None].float()).to(torch.bfloat16)
    for t in range(2):
        if holds_shared:
            gate.append(terms[t, c0 : c0 + c].float())
            up.append(terms[t, I + c0 : I + c0 + c].float())
            dn.append(dterms[t][:, c0 : c0 + c].float())
        else:
            gate.append(torch.zeros(c, H))
            up.append(torch.zeros(c, H))
            dn.append(torch.zeros(H, c))
    return torch.stack(gate), torch.stack(up), torch.stack(dn)


def _container(ck, out, layer, split, order="paired", dense=False, prefix=None, files_json=True):
    """A layer's container under ``out`` as a conversion leaves it, without a model record: the chips the source
    check samples hold their real streams (``_chip`` through ttnn's BFP4 packing); every other chip's files are
    holes of the same size (the source check never reads them; their sizes and checksums are recorded as for any
    file). Format 1 (``order`` "paired"): manifest.json and (``files_json``) files.json; format 2: the shared-order
    files of both kinds and manifest.shared.json."""
    import ttnn

    prefix = prefix or f"model.layers.{layer}.mlp."
    share = prepare.split_share(split)
    d = Path(out) / f"layer{layer}" / split
    d.mkdir(parents=True)
    kinds = ("gate_up", "down")
    path = lambda chip, kind: (
        dict(zip(kinds, prepare.stream_paths(out, layer, split, chip)))
        if order == "paired"
        else prepare.shared_paths(out, layer, split, chip)
    )[kind]
    sizes = {}
    for chip in sorted({c for c, _ in prepare.source_samples(layer, split, dense=dense)}):
        gate, up, dn = _chip(ck, split, chip, prefix, dense=dense)
        for kind in kinds:
            stream = (
                L.gate_up_stream(gate, up, share, order=order) if kind == "gate_up" else L.down_stream(dn, share, order)
            )
            ttnn.dump_tensor(str(path(chip, kind)), prepare.host_stream(stream))
            sizes[kind] = path(chip, kind).stat().st_size
    for chip in range(32):
        for kind in kinds:
            if not path(chip, kind).is_file():
                with open(path(chip, kind), "wb") as f:
                    f.truncate(sizes[kind])
    nbytes = 32 * sum(sizes.values())
    info = {"layer": layer, "split": split, "entries": int(gate.shape[0]), "chips": 32, "bytes": nbytes}
    info["bytes_per_chip"] = nbytes // 32
    if order == "paired":
        info["stamp"] = prepare.container_stamp(split, dense=dense)
        if prepare.split_groups(split):
            info["shared_group"] = prepare.GROUP_SHARED
        prepare.manifest_path(out, layer, split).write_text(json.dumps(info))
        if files_json:
            files = {"layer": layer, "split": split, "complete": True, "entries": info["entries"], "bytes": nbytes}
            files.update(files=convert.hash_files(d, 16), stamp=info["stamp"])
            (d / "files.json").write_text(json.dumps(files))
    else:
        info["stamp"] = prepare.shared_stamp(split, kinds=kinds)
        prepare.shared_manifest_path(out, layer, split).write_text(json.dumps(info))
    return d


class World:
    """The synthetic checkpoints of both families and the containers the tests copy, built once."""

    def __init__(self, base: Path):
        self.hy4 = Synthetic(
            base / "Hy4",
            "hy4",
            {**_moe_shapes(f"model.layers.{MOE_LAYER}.mlp."), **_dense_shapes("model.layers.0.mlp.")},
            1,
        )
        _fill_moe(self.hy4, f"model.layers.{MOE_LAYER}.mlp.", MOE_LAYER)
        _fill_dense(self.hy4, "model.layers.0.mlp.", 0)
        self.preview = Synthetic(base / "Hy4-preview", "preview", _moe_shapes(MTP_PREFIX), 2)
        _fill_moe(self.preview, MTP_PREFIX, MTP_LAYER)
        c = base / "containers"
        # {name: (the tree's root, layer, split, dense)}
        self.containers = {
            "tp8g4": (c / "tp8g4", MOE_LAYER, "tp8g4", False),
            "tp32": (c / "tp32", MOE_LAYER, "tp32", False),
            "dense": (c / "dense", 0, "tp32", True),
            "shared": (c / "shared", MOE_LAYER, "tp8g4", False),
        }
        for name, (root, layer, split, dense) in self.containers.items():
            order = "shared" if name == "shared" else "paired"
            _container(self.hy4, root, layer, split, order=order, dense=dense)
        # the preview's MTP layer as its directories hold it: format 1 without files.json (both splits), format 2
        for split in ("tp8g4", "tp32"):
            _container(self.preview, c / "mtp", MTP_LAYER, split, prefix=MTP_PREFIX, files_json=False)
        _container(self.preview, c / "mtp_shared", MTP_LAYER, "tp8g4", order="shared", prefix=MTP_PREFIX)
        self.mtp, self.mtp_shared = c / "mtp", c / "mtp_shared"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("model_record")
    # About 4 GB on disk (70 GB apparent) a run, and pytest keeps three runs: not on the root volume, which is full on
    # the Galaxy host, unless asked for (module docstring).
    if os.stat(base).st_dev == os.stat("/").st_dev and not os.environ.get("HY4_TEST_ON_ROOT"):
        pytest.skip(
            f"{base} is on the root volume: give --basetemp (or TMPDIR) on a data volume, or HY4_TEST_ON_ROOT=1"
        )
    return World(base)


@pytest.fixture
def use(monkeypatch):
    """use(ck): the process's checkpoint is the synthetic ``ck`` (HY4_HF_MODEL, HY4_FAMILY of its family)."""

    def use_(ck: Synthetic):
        monkeypatch.setenv(CK.ROOT_ENV, str(ck.root))
        monkeypatch.setenv(CK.FAMILY_ENV, ck.family)
        monkeypatch.delenv(CK.REVISION_ENV, raising=False)
        CK.checkpoint.cache_clear()
        return CK.checkpoint()

    yield use_
    CK.checkpoint.cache_clear()


def _copy(src, dst) -> Path:
    """A container tree under ``dst``: its tensor files hard-linked (a test that changes one replaces it: _flip),
    its JSON files copied."""
    link = lambda a, b: os.link(a, b) if a.endswith(".tensorbin") else shutil.copy2(a, b)
    shutil.copytree(src, dst, copy_function=link)
    return Path(dst)


def _flip(path, entry, entry_bytes):
    """One byte of an entry changed, in a new file put in the place of ``path`` (the linked original is kept)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".flip")
    shutil.copyfile(path, tmp)
    size = tmp.stat().st_size
    entries = size // entry_bytes
    header = size - entries * entry_bytes
    with open(tmp, "r+b") as f:
        f.seek(header + entry * entry_bytes + 1000)
        byte = f.read(1)
        f.seek(header + entry * entry_bytes + 1000)
        f.write(bytes([byte[0] ^ 0x5A]))
    os.replace(tmp, path)


def _snapshot(root) -> dict:
    """{relative path: (size, bytes of a JSON file or the inode of a tensor file)} of a tree."""
    root = Path(root)
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            out[str(p.relative_to(root))] = (
                st.st_size,
                p.read_bytes() if p.suffix == ".json" else (st.st_ino, st.st_mtime_ns),
            )
    return out


def _with_record(root, layer, split, stamp, record, name="manifest.json"):
    path = Path(root) / f"layer{layer}" / split / name
    path.parent.mkdir(parents=True, exist_ok=True)
    info = {"layer": layer, "split": split, "stamp": stamp}
    if record is not None:
        info[prepare.RECORD] = record
    path.write_text(json.dumps(info))


def test_record_refused(tmp_path, use, world, expect_error):
    ck = use(world.hy4)
    want = ck.stamp()
    other_family = CK.checkpoint(world.preview.root).stamp()  # (another directory: validated, not guarded)
    assert other_family["name"] == CK.PREVIEW and want["name"] == CK.MODEL
    stamp, shared = prepare.container_stamp("tp8g4"), prepare.shared_stamp("tp8g4", kinds=("gate_up", "down"))
    for name, write_stamp, check, loads in (
        ("manifest.json", stamp, lambda **k: prepare.check_stamp(tmp_path, 5, "tp8g4", **k), False),
        ("manifest.shared.json", shared, lambda **k: prepare.check_shared_stamp(tmp_path, 5, "tp8g4", **k), False),
        ("manifest.shared.json", shared, lambda **k: prepare.load_shared(None, tmp_path, 5, "tp8g4", **k), True),
    ):
        # no record: converted before it existed
        _with_record(tmp_path, 5, "tp8g4", write_stamp, None, name)
        with expect_error(prepare.ModelRecordError, "has no model record"):
            check()
        with expect_error(AssertionError, "--adopt-model"):  # (an AssertionError, as the stamp's refusals)
            check()
        # the other family's files
        _with_record(tmp_path, 5, "tp8g4", write_stamp, {**other_family, "source": {}}, name)
        with expect_error(prepare.ModelRecordError, "holds weights of tencent/Hy4-preview"):
            check()
        # another fingerprint (another download, a retrained checkpoint of the same name)
        _with_record(tmp_path, 5, "tp8g4", write_stamp, {**want, "fingerprint": "0" * 32}, name)
        with expect_error(prepare.ModelRecordError, "'fingerprint'"):
            check()
        # another revision when both sides know one; one side unknown: not compared
        _with_record(tmp_path, 5, "tp8g4", write_stamp, {**want, "revision": "b" * 40}, name)
        with expect_error(prepare.ModelRecordError, "'revision'"):
            check(model={**want, "revision": "a" * 40})
        assert want["revision"] is None  # (the synthetic directory records none)
        # the run's own checkpoint (the default), model=None, a revision known on one side only: the record passes
        _with_record(tmp_path, 5, "tp8g4", write_stamp, {**want, "source": {}}, name)
        if not loads:
            check()
            check(model=None)
            check(model={**want, "revision": "a" * 40})
        else:  # (load_shared then loads the files: past the record check, it asks the mesh)
            with expect_error(AttributeError, "get_num_devices"):
                check()


def test_backbone_needs_a_checkpoint(tmp_path, monkeypatch, expect_error):
    from models.experimental.hy4_preview.fused.layer_mlp import program as M

    monkeypatch.delenv(CK.ROOT_ENV, raising=False)
    CK.checkpoint.cache_clear()
    record = {"family": "hy4", "name": CK.MODEL, "revision": None, "fingerprint": "f" * 32}
    _with_record(tmp_path, 5, "tp8g4", prepare.container_stamp("tp8g4"), record)
    _with_record(tmp_path, 5, "tp8g4", prepare.shared_stamp("tp8g4"), record, "manifest.shared.json")
    for call in (
        lambda: prepare.check_stamp(tmp_path, 5, "tp8g4"),
        lambda: prepare.check_shared_stamp(tmp_path, 5, "tp8g4"),
        lambda: prepare.load_shared(None, tmp_path, 5, "tp8g4"),
        lambda: M.load_streams(None, 5, split="tp8g4", root=tmp_path),
        lambda: prepare.prepare_layer(tmp_path / "new", 5, "tp8g4"),
        lambda: prepare.prepare_shared_layer(tmp_path / "new", 5, "tp8g4"),
    ):
        with expect_error(CK.NoCheckpointError, "HY4_HF_MODEL is unset"):
            call()
    assert not (tmp_path / "new").exists()  # (refused before anything is read or written)
    # model=None: the caller's own stamp covers the files, no checkpoint is needed
    prepare.check_stamp(tmp_path, 5, "tp8g4", model=None)
    prepare.check_shared_stamp(tmp_path, 5, "tp8g4", model=None)


def test_drafter_and_mtp_rules(tmp_path, monkeypatch, use, world, expect_error):
    from models.experimental.hy4_preview.fused.dfly2 import weights as WT
    from models.experimental.hy4_preview.fused.layer_mlp import program as M
    from models.experimental.hy4_preview.fused.mtp import weights as MW

    calls = []
    monkeypatch.setattr(prepare, "prepare_layer", lambda *a, **k: calls.append(("prepare_layer", k)) or {})
    monkeypatch.setattr(M, "load_streams", lambda *a, **k: calls.append(("load_streams", k)) or [None, None])
    monkeypatch.setattr(WT, "check", lambda *a, **k: None)
    # the drafter's dense container: written and loaded without a record (its stamp names both checkpoints)
    WT.prepare_dense(tmp_path, object(), 0)
    WT.load_dense(None, tmp_path, 0, {})
    assert [(f, k["model"]) for f, k in calls] == [("prepare_layer", None), ("load_streams", None)]
    _with_record(tmp_path, 78, "tp32", prepare.container_stamp("tp32", dense=True), None)
    prepare.check_stamp(tmp_path, 78, "tp32", dense=True, model=None)
    use(world.hy4)
    with expect_error(prepare.ModelRecordError, "has no model record"):
        prepare.check_stamp(tmp_path, 78, "tp32", dense=True)
    # the preview's MTP layer: its record is the preview's identity, written and asked for by fused/mtp
    ck = use(world.preview)
    record = MW.model_record()
    assert record == ck.stamp() and record["name"] == CK.PREVIEW
    _with_record(tmp_path, 78, "tp8g4", prepare.container_stamp("tp8g4"), {**record, "source": {}})
    prepare.check_stamp(tmp_path, 78, "tp8g4", model=record)
    calls.clear()
    MW.load_experts(None, "tp8g4", root=str(tmp_path))
    MW.prepare_experts(str(tmp_path), "tp8g4")
    assert [(f, k["model"]) for f, k in calls] == [("load_streams", record), ("prepare_layer", record)]
    # tencent/Hy4 has no MTP layer: nothing of it is written or loaded
    use(world.hy4)
    with expect_error(CK.CheckpointError, "tencent/Hy4 has no MTP layer"):
        MW.model_record()
    with expect_error(CK.CheckpointError, "tencent/Hy4 has no MTP layer"):
        MW.load_experts(None, "tp8g4", root=str(tmp_path))


def test_convert_stops_on_another_checkpoint(tmp_path, monkeypatch, use, world):
    use(world.hy4)
    src, layer, split, _ = world.containers["tp8g4"]
    out = _copy(src, tmp_path / "out")
    preview = CK.checkpoint(world.preview.root).stamp()
    for name in ("manifest.json", "files.json"):
        path = out / f"layer{layer}" / split / name
        info = json.loads(path.read_text())
        info[prepare.RECORD] = {**preview, "source": {}}
        path.write_text(json.dumps(info))

    def never(*a, **k):
        raise AssertionError("converted over another checkpoint's files")

    monkeypatch.setattr(prepare, "prepare_layer", never)
    before = _snapshot(out)
    # layer 4 is missing and would be converted; layer 5 holds the preview's files: the run stops first
    assert convert.main(["--layers", f"{layer - 1}-{layer}", "--split", split, "--out", str(out)]) == 2
    assert convert.main(["--layers", str(layer), "--split", split, "--out", str(out), "--adopt-model"]) == 2
    assert _snapshot(out) == before and not (out / f"layer{layer - 1}").exists()
    # --verify (checksums equal) and --verify --source report it by their exit status too
    assert convert.main(["--layers", str(layer), "--split", split, "--out", str(out), "--verify"]) == 2
    assert convert.main(["--layers", str(layer), "--split", split, "--out", str(out), "--verify", "--source"]) == 2
    assert _snapshot(out) == before
    # adopt_layer refuses it too, by its message
    status, message = convert.adopt_layer(out, layer, split)
    assert status == "refused" and "another checkpoint" in message
    assert _snapshot(out) == before


@pytest.mark.parametrize("which", ["tp8g4", "tp32", "dense"])
def test_adopt_and_verify_paired(tmp_path, use, world, expect_error, which):
    ck = use(world.hy4)
    src, layer, split, dense = world.containers[which]
    out = _copy(src, tmp_path / "out")
    d = out / f"layer{layer}" / split
    args = ["--layers", str(layer), "--split", split, "--out", str(out)]
    with expect_error(prepare.ModelRecordError, "has no model record"):
        prepare.check_stamp(out, layer, split, dense=dense)
    prepare.check_stamp(out, layer, split, dense=dense, model=None)
    tensors = {k: v for k, v in _snapshot(out).items() if k.endswith(".tensorbin")}
    jsons = {n: (d / n).read_bytes() for n in ("manifest.json", "files.json")}
    assert convert.main(args + ["--adopt-model"]) == 0
    records = [json.loads((d / n).read_text())[prepare.RECORD] for n in jsons]
    assert records[0] == records[1]
    record = records[0]
    assert {k: record[k] for k in prepare.IDENTITY} == ck.stamp() and record["written"] == "adoption"
    assert record["source"] == prepare.source_hashes(layer, dense=dense)
    assert sorted(record["source"]) == sorted(prepare.source_tensor_names(layer, dense=dense))
    for n, old in jsons.items():  # the copies kept beside, the rest of each file as it was
        assert (d / (n + convert.PRE_ADOPT)).read_bytes() == old
        now = json.loads((d / n).read_text())
        del now[prepare.RECORD]
        assert now == json.loads(old)
    assert {k: v for k, v in _snapshot(out).items() if k.endswith(".tensorbin")} == tensors  # (no tensor file touched)
    prepare.check_stamp(out, layer, split, dense=dense)  # the default: the run's checkpoint
    assert convert.state(out, layer, split=split)[0] == "complete"
    assert convert.main(args + ["--verify", "--source"]) == 0
    adopted = _snapshot(out)
    assert convert.main(args + ["--adopt-model"]) == 0 and _snapshot(out) == adopted  # ("already")
    assert convert.adopt_layer(out, layer, split, dense=dense)[0] == "already"
    # every sampled (chip, entry) pair was compared
    assert sorted(map(tuple, record["checked"])) == sorted(prepare.source_samples(layer, split, dense=dense))
    # only the record's source hashes differ from the checkpoint's (the identity equal): --verify --source finds it
    adopted_json = {n: (d / n).read_bytes() for n in jsons}
    name = sorted(record["source"])[0]
    for n in jsons:
        info = json.loads((d / n).read_text())
        info[prepare.RECORD]["source"][name] = "0" * 32
        (d / n).write_text(json.dumps(info))
    problems = convert.verify_source(out, layer, split, dense=dense)
    assert len(problems) == 1 and problems[0].startswith("source hashes differ") and name in problems[0], problems
    assert convert.main(args + ["--verify", "--source"]) == 1
    for n, data in adopted_json.items():
        (d / n).write_bytes(data)
    # an entry that differs from the checkpoint: the adoption refuses and writes nothing
    chip, entry = prepare.source_samples(layer, split, dense=dense)[0]
    nbytes = prepare.entry_bytes(prepare.container_stamp(split, dense=dense), "gate_up")
    bad = _copy(src, tmp_path / "bad")
    _flip(prepare.stream_paths(bad, layer, split, chip)[0], entry, nbytes)
    before = _snapshot(bad)
    assert convert.main(["--layers", str(layer), "--split", split, "--out", str(bad), "--adopt-model"]) == 1
    assert _snapshot(bad) == before
    # the same entry changed in the adopted set with its checksum recorded again (files converted wrong): --verify
    # sees nothing, --verify --source finds it
    path = prepare.stream_paths(out, layer, split, chip)[0]
    _flip(path, entry, nbytes)
    files = json.loads((d / "files.json").read_text())
    files["files"][path.name] = [path.stat().st_size, convert.sha256(path)]
    (d / "files.json").write_text(json.dumps(files))
    assert convert.main(args + ["--verify"]) == 0
    assert convert.main(args + ["--verify", "--source"]) == 1
    problems = convert.verify_source(out, layer, split, dense=dense)
    assert len(problems) == 1 and f"chip {chip}: entries (entry, kind) [({entry}, 'gate_up')]" in problems[0]


def test_source_check_whole_chip(tmp_path, monkeypatch, use, world):
    use(world.hy4)
    src, layer, split, _ = world.containers["tp8g4"]
    out = _copy(src, tmp_path / "out")
    plain = prepare.source_entries
    count = prepare.container_stamp(split)["entries"]

    def entry_alone_wrong(layer, split, chip, entries, **k):
        entries = list(entries)
        gate, up, down = plain(layer, split, chip, entries, **k)
        return (gate + 1.0, up, down) if len(entries) < count else (gate, up, down)

    monkeypatch.setattr(prepare, "source_entries", entry_alone_wrong)
    report = prepare.source_check(out, layer, split)
    assert report["ok"] and not report["failed"]
    assert report["whole_chip"] == sorted({c for c, _ in prepare.source_samples(layer, split)})


def test_adopt_and_verify_shared(tmp_path, monkeypatch, use, world, expect_error):
    ck = use(world.hy4)
    src, layer, split, _ = world.containers["shared"]
    out = _copy(src, tmp_path / "out")
    d = out / f"layer{layer}" / split
    kinds = ("gate_up", "down")
    shared = ["--order", "shared", "--out", str(out)]

    def never(*a, **k):
        raise AssertionError("--order shared converted")

    monkeypatch.setattr(prepare, "prepare_shared_layer", never)
    monkeypatch.setattr(prepare, "prepare_layer", never)
    before = _snapshot(out)
    assert convert.main(shared + ["--layers", f"{layer}-{layer + 1}"]) == 1  # (layer 6 missing: reported)
    assert convert.main(shared + ["--layers", str(layer)]) == 0
    assert convert.shared_state(out, layer + 1)[0] == "missing" and convert.shared_state(out, layer)[0] == "complete"
    assert _snapshot(out) == before
    with expect_error(prepare.ModelRecordError, "convert --order shared --adopt-model"):
        prepare.check_shared_stamp(out, layer, split, kinds=kinds)
    with expect_error(prepare.ModelRecordError, "has no model record"):
        prepare.load_shared(None, out, layer, split, kinds=("gate_up",))
    # no files.shared.json yet: nothing to verify against
    assert convert.main(shared + ["--layers", str(layer), "--verify"]) == 1
    assert convert.shared_state(out, layer, rehash=True)[0].startswith("unverified")
    # an entry that differs: refused, nothing written (no files.shared.json, no record, no copy)
    chip, entry = prepare.source_samples(layer, split)[1]
    bad = _copy(src, tmp_path / "bad")
    _flip(
        prepare.shared_paths(bad, layer, split, chip)["down"],
        entry,
        prepare.entry_bytes(prepare.shared_stamp(split), "down"),
    )
    before = _snapshot(bad)
    assert convert.main(["--order", "shared", "--out", str(bad), "--layers", str(layer), "--adopt-model"]) == 1
    assert _snapshot(bad) == before
    # adopted
    manifest = (d / "manifest.shared.json").read_bytes()
    assert convert.main(shared + ["--layers", str(layer), "--adopt-model"]) == 0
    assert (d / ("manifest.shared.json" + convert.PRE_ADOPT)).read_bytes() == manifest
    files = json.loads((d / "files.shared.json").read_text())
    info = json.loads((d / "manifest.shared.json").read_text())
    assert files[prepare.RECORD] == info[prepare.RECORD]
    assert {k: info[prepare.RECORD][k] for k in prepare.IDENTITY} == ck.stamp()
    assert len(files["files"]) == 64 and files["complete"] and files["stamp"] == info["stamp"]
    for name, (size, sha) in list(files["files"].items())[:3]:
        assert (d / name).stat().st_size == size and prepare.file_sha256(d / name) == sha
    prepare.check_shared_stamp(out, layer, split, kinds=kinds)
    assert convert.main(shared + ["--layers", str(layer), "--verify"]) == 0
    assert convert.main(shared + ["--layers", str(layer), "--verify", "--source"]) == 0
    adopted = _snapshot(out)
    assert convert.main(shared + ["--layers", str(layer), "--adopt-model"]) == 0 and _snapshot(out) == adopted


def test_mtp_adoption(tmp_path, use, world, expect_error):
    from models.experimental.hy4_preview.fused.mtp import weights as MW
    from models.experimental.hy4_preview.fused.serve.agentx import prepare_mtp_shared as PMS

    use(world.preview)
    record = MW.model_record()
    out = _copy(world.mtp, tmp_path / "mtp")
    for split in ("tp8g4", "tp32"):
        assert not (out / f"layer{MTP_LAYER}" / split / "files.json").exists()
        with expect_error(prepare.ModelRecordError, "fused.mtp.weights --adopt-model"):
            MW.load_experts(None, split, root=str(out))
    assert MW.main(["--out", str(out), "--adopt-model"]) == 0  # (both splits)
    for split in ("tp8g4", "tp32"):
        d = out / f"layer{MTP_LAYER}" / split
        files = json.loads((d / "files.json").read_text())
        assert files["complete"] and len(files["files"]) == 64 and files["adopted"]
        assert convert.state(out, MTP_LAYER, split=split)[0] == "complete"
        written = json.loads((d / "manifest.json").read_text())[prepare.RECORD]
        assert written == files[prepare.RECORD] and {k: written[k] for k in prepare.IDENTITY} == record
        assert sorted(written["source"]) == sorted(
            n.replace(f"model.layers.{MTP_LAYER}.mlp.", MTP_PREFIX) for n in prepare.source_tensor_names(MTP_LAYER)
        )
        assert (d / "manifest.json.pre_adopt").is_file() and not (d / "files.json.pre_adopt").exists()
        prepare.check_stamp(out, MTP_LAYER, split, model=record)
    assert MW.adopt_experts(out, "tp8g4")[0] == "already"
    # --verify --source of the layer is fused/mtp's (under the layer's names); convert.py refuses layer 78 for it
    assert MW.main(["--out", str(out), "--verify-source"]) == 0
    for flags in (["--verify", "--source"], ["--adopt-model"]):
        with pytest.raises(SystemExit):  # allow-pytest.raises: a host check
            convert.main(["--layers", str(MTP_LAYER), "--split", "tp8g4", "--out", str(out)] + flags)
    shared = _copy(world.mtp_shared, tmp_path / "mtp_shared")
    status, message = PMS.adopt(str(shared))
    assert status == "adopted", message
    prepare.check_shared_stamp(shared, MTP_LAYER, "tp8g4", kinds=("gate_up", "down"), model=record)
    # fused/model decode_model.py loads these files through moe/shared.py own_stream with model=MW.model_record(): on
    # the preview that is the identity own_stream's default ("backbone") asks for, so the record check is the same
    assert prepare.model_identity(record) == prepare.model_identity("backbone")
    prepare.check_shared_stamp(shared, MTP_LAYER, "tp8g4", kinds=("gate_up", "down"))
    assert (shared / f"layer{MTP_LAYER}" / "tp8g4" / "files.shared.json").is_file()
    assert PMS.main([str(shared), "--verify-source"]) == 0
    # an entry that differs: found by --verify-source (its checksum recorded again, as for files converted wrong)
    d = shared / f"layer{MTP_LAYER}" / "tp8g4"
    chip, entry = prepare.source_samples(MTP_LAYER, "tp8g4")[0]
    path = prepare.shared_paths(shared, MTP_LAYER, "tp8g4", chip)["gate_up"]
    _flip(path, entry, prepare.entry_bytes(prepare.shared_stamp("tp8g4"), "gate_up"))
    files = json.loads((d / "files.shared.json").read_text())
    files["files"][path.name] = [path.stat().st_size, prepare.file_sha256(path)]
    (d / "files.shared.json").write_text(json.dumps(files))
    problems = PMS.verify(str(shared))
    assert len(problems) == 1 and f"chip {chip}: entries (entry, kind) [({entry}, 'gate_up')]" in problems[0], problems


def test_old_trees_ignore_the_record(tmp_path, use, world):
    ck = use(world.hy4)
    record = {**ck.stamp(), "source": {}}
    _layer_on_disk(tmp_path, 5, "tp8g4", stamp=prepare.container_stamp("tp8g4"))
    for name in ("manifest.json", "files.json"):
        path = tmp_path / "layer5" / "tp8g4" / name
        info = json.loads(path.read_text())
        info[prepare.RECORD] = record
        path.write_text(json.dumps(info))
    # 0de1ab5e13b's loader: check_stamp without the record check (model=None is that code), its conversion: state
    assert prepare.check_stamp(tmp_path, 5, "tp8g4", model=None) == prepare.container_stamp("tp8g4")
    assert prepare.stamp_difference(prepare.read_stamp(tmp_path, 5, "tp8g4"), prepare.container_stamp("tp8g4")) == {}
    assert convert.state(tmp_path, 5, split="tp8g4")[0] == "complete"
    # a stamp with keys the reader does not know is compared on the reader's keys only
    have = {**prepare.container_stamp("tp8g4"), prepare.RECORD: record}
    assert prepare.stamp_difference(have, prepare.container_stamp("tp8g4")) == {}
    prepare.check_stamp(tmp_path, 5, "tp8g4")  # and this tree's loader takes the record


def test_source_samples():
    # tp8g4: two routed entries on chips of different groups, the shared expert's two entries on a chip of its group,
    # a zero entry (the shared expert's slot) on a chip of another group
    count, chips = 64, set()
    for layer in range(1, 79):
        samples = prepare.source_samples(layer, "tp8g4")
        group = {c: prepare.chip_group("tp8g4", c)[0] for c, _ in samples}
        routed = [c for c, e in samples if e < count]
        assert len(routed) == 2 and group[routed[0]] != group[routed[1]], (layer, samples)
        shared = [c for c, e in samples if e == count + 1]
        assert len(shared) == 1 and (shared[0], count) in samples and group[shared[0]] == prepare.GROUP_SHARED
        assert any(e >= count and group[c] != prepare.GROUP_SHARED for c, e in samples), (layer, samples)
        chips |= {c for c, _ in samples}
    assert len(chips) >= 16  # (the pairs move with the layer: a whole set covers many chips)
    # tp32: two routed entries on two chips, the shared expert's two entries
    for layer in range(1, 79):
        samples = prepare.source_samples(layer, "tp32")
        routed = [c for c, e in samples if e < 256]
        assert len(routed) == 2 and routed[0] != routed[1], (layer, samples)
        shared = [c for c, e in samples if e == 257]
        assert len(shared) == 1 and (shared[0], 256) in samples
    # the dense layer 0: both terms of a slice on each of two chips
    samples = prepare.source_samples(0, "tp32", dense=True)
    assert len(samples) == 4 and len({c for c, _ in samples}) == 2
    for c, e in samples[::2]:
        assert e % 2 == 0 and (c, e + 1) in samples


def test_loaders_default_to_the_backbone(tmp_path, use, world, expect_error):
    from models.experimental.hy4_preview.fused.layer_mlp import program as M
    from models.experimental.hy4_preview.fused.moe import shared as MS

    use(world.hy4)
    src, layer, _, _ = world.containers["shared"]
    out = _copy(src, tmp_path / "shared")
    with expect_error(prepare.ModelRecordError, "has no model record"):
        MS.own_stream(None, layer, root=out)
    with expect_error(prepare.ModelRecordError, "has no model record"):
        MS.SharedLayers(None, [layer], root=out)
    src, layer, split, _ = world.containers["tp8g4"]
    out = _copy(src, tmp_path / "paired")
    with expect_error(prepare.ModelRecordError, "has no model record"):
        M.load_streams(None, layer, split=split, root=out)


def test_native_conversion_writes_the_record(tmp_path, monkeypatch, use, world, expect_error):
    ck = use(world.hy4)
    out = tmp_path / "native"
    d = out / "layer0" / "tp32"
    assert convert.main(["--layers", "0", "--out", str(out)]) == 0
    info, files = (json.loads((d / n).read_text()) for n in ("manifest.json", "files.json"))
    record = info[prepare.RECORD]
    assert files[prepare.RECORD] == record and record["written"] == "conversion"
    assert {k: record[k] for k in prepare.IDENTITY} == ck.stamp()
    assert record["source"] == prepare.source_hashes(0, dense=True)
    assert convert.state(out, 0)[0] == "complete"
    prepare.check_stamp(out, 0, "tp32", dense=True)
    assert convert.adopt_layer(out, 0)[0] == "already"
    # the conversion's bytes are what the source check derives (two paths to the same entries)
    assert convert.main(["--layers", "0", "--out", str(out), "--verify", "--source"]) == 0
    # a conversion over the layer that is interrupted after its first files: no JSON file is left, so the layer is
    # "missing" to convert and refused by the loader (the checkpoint read is replaced by zeros of its shape)
    plain, calls = prepare.host_stream, []

    def interrupted(stream):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("interrupted")
        return plain(stream)

    zeros = (torch.zeros(1, 2 * I, H).expand(18, -1, -1), torch.zeros(1, H, I).expand(18, -1, -1))
    monkeypatch.setattr(prepare, "dense_experts", lambda *a, **k: zeros)
    monkeypatch.setattr(prepare, "host_stream", interrupted)
    with expect_error(RuntimeError, "interrupted"):
        prepare.prepare_layer(out, 0, "tp32", dense=True)
    assert not (d / "manifest.json").exists() and not (d / "files.json").exists()
    assert convert.state(out, 0)[0] == "missing"
    with expect_error(AssertionError, "has no container stamp"):
        prepare.check_stamp(out, 0, "tp32", dense=True)


def test_shared_conversion_writes_the_record(tmp_path, monkeypatch, use, world, expect_error):
    ck = use(world.hy4)
    # one chip of zeros: the JSON files and the record are what is tested here (the bytes: the conversion above and
    # the preview's sets, 4.3 of the spec)
    monkeypatch.setattr(prepare, "split_chips", lambda split: 1)
    zeros = (
        torch.zeros(1, 2 * I, H, dtype=torch.bfloat16).expand(258, -1, -1),
        torch.zeros(1, H, I, dtype=torch.bfloat16).expand(258, -1, -1),
    )
    monkeypatch.setattr(prepare, "layer_experts", lambda *a, **k: zeros)
    out, split, kinds = tmp_path / "shared", "tp8g4", ("gate_up", "down")
    d = out / f"layer{MOE_LAYER}" / split
    info = prepare.prepare_shared_layer(out, MOE_LAYER, split, kinds=kinds)
    manifest, files = (json.loads((d / n).read_text()) for n in ("manifest.shared.json", "files.shared.json"))
    record = manifest[prepare.RECORD]
    assert files[prepare.RECORD] == record == info[prepare.RECORD] and record["written"] == "conversion"
    assert {k: record[k] for k in prepare.IDENTITY} == ck.stamp()
    assert record["source"] == prepare.source_hashes(MOE_LAYER)
    assert files["complete"] and sorted(files["files"]) == sorted(prepare.shared_file_names(split, kinds))
    for name, (size, sha) in files["files"].items():
        assert (d / name).stat().st_size == size and prepare.file_sha256(d / name) == sha
    prepare.check_shared_stamp(out, MOE_LAYER, split, kinds=kinds)
    # interrupted over it: no JSON file is left, the layer is "missing"

    def interrupted(stream):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(prepare, "host_stream", interrupted)
    with expect_error(RuntimeError, "interrupted"):
        prepare.prepare_shared_layer(out, MOE_LAYER, split, kinds=kinds)
    assert not (d / "manifest.shared.json").exists() and not (d / "files.shared.json").exists()
    assert convert.shared_state(out, MOE_LAYER, split)[0] == "missing"


def _put_record(path, record):
    path = Path(path)
    info = json.loads(path.read_text())
    info[prepare.RECORD] = record
    path.write_text(json.dumps(info))


def test_prepare_refuses_another_checkpoint(tmp_path, monkeypatch, use, world, expect_error):
    use(world.hy4)
    preview = {**CK.checkpoint(world.preview.root).stamp(), "source": {}}

    def never(*a, **k):
        raise AssertionError("read the checkpoint for a layer of another checkpoint")

    monkeypatch.setattr(prepare, "layer_experts", never)
    monkeypatch.setattr(prepare, "dense_experts", never)
    # format 1: a record of the other checkpoint in either JSON file
    src, layer, split, _ = world.containers["tp8g4"]
    for name in ("manifest.json", "files.json"):
        out = _copy(src, tmp_path / name)
        _put_record(out / f"layer{layer}" / split / name, preview)
        before = _snapshot(out)
        with expect_error(prepare.ModelRecordError, "holds weights of tencent/Hy4-preview"):
            prepare.prepare_layer(out, layer, split)
        # the command line (a direct conversion): exit status 2, the run stops there
        assert prepare.main(["--layers", str(layer), "--split", split, "--out", str(out)]) == 2
        assert _snapshot(out) == before
    # format 2 (W3's command line)
    src, layer, split, _ = world.containers["shared"]
    out = _copy(src, tmp_path / "shared")
    _put_record(prepare.shared_manifest_path(out, layer, split), preview)
    before = _snapshot(out)
    with expect_error(prepare.ModelRecordError, "holds weights of tencent/Hy4-preview"):
        prepare.prepare_shared_layer(out, layer, split, kinds=("gate_up", "down"))
    argv = ["--layers", str(layer), "--split", split, "--order", "shared", "--kinds", "gate_up", "down"]
    assert prepare.main(argv + ["--out", str(out)]) == 2
    assert _snapshot(out) == before
    # a record of the run's checkpoint, no record and no file are converted over as before
    paths = (prepare.shared_manifest_path(out, layer, split), prepare.shared_files_path(out, layer, split))
    prepare.refuse_other_checkpoint(paths, None)
    _put_record(paths[0], {**CK.checkpoint().stamp(), "source": {}})
    prepare.refuse_other_checkpoint(paths, "backbone")


def test_host_only(tmp_path, monkeypatch, use, world, expect_error):
    import ttnn

    use(world.hy4)
    src, layer, split, _ = world.containers["tp8g4"]
    out = _copy(src, tmp_path / "out")

    def board(*a, **k):
        raise AssertionError("ttnn packed a stream without the simulated cluster")

    for name in ("from_torch", "dump_tensor"):
        monkeypatch.setattr(ttnn, name, board)
    monkeypatch.delenv(prepare.MOCK_ENV)
    before = _snapshot(out)
    args = ["--layers", str(layer), "--split", split, "--out", str(out)]
    for call in (
        lambda: convert.main(args + ["--verify", "--source"]),
        lambda: convert.main(args + ["--adopt-model"]),
        lambda: convert.main(["--layers", str(layer - 1), "--split", split, "--out", str(out)]),
        lambda: convert.main(["--order", "shared"] + args + ["--adopt-model"]),
        lambda: convert.adopt_layer(out, layer, split),
        lambda: convert.verify_source(out, layer, split),
        lambda: prepare.source_check(out, layer, split),
        lambda: prepare.prepare_layer(out, layer, split),
        lambda: prepare.prepare_shared_layer(out, layer, split),
        lambda: prepare.main(args),
        lambda: prepare.host_stream(torch.zeros(32, 32)),
    ):
        with expect_error(AssertionError, "host only"):
            call()
    assert _snapshot(out) == before and not (out / f"layer{layer - 1}").exists()
    # plain --verify (sizes and checksums, no packing) needs no cluster
    assert convert.main(args + ["--verify"]) == 0
