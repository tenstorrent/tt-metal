# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DFly2 drafter's weights (``model.dfly_layers.*``, shard 245 of tencent/Hy4) in the forms the decode engine
reads (tenstorrent/tt-metal#68939; specification hy4_specs/dfly2_device_spec.md sections 3.3, 3.4, 4.5, WP2).

What is made of the 80 tensors the drafter uses (``confidence_head`` is not read: spec 1.7):

    attention of draft layer i     the backbone's projection streams, made at build time from the shard as a
                                   backbone layer's are made from the checkpoint (``layer_weights``: fused/projections
                                   layout.layer_weights, no input-norm weight folded, q_a's norm weight into q_b;
                                   BFP8, each chip its 2 heads); its sink and norms as plain tensors; its two iHC
                                   sites constants that make them plain residuals (``residual_site``; Z: ``head_site``)
    dense MLP of draft layer i     fused/moe's container format 1 of a dense FFN (tp32, 9 slices of 2048 channels, two
                                   BFP4 terms), written by fused/moe prepare.py under the layer number DRAFT_SLOTS[i]
                                   with the names mapped (``model.layers.<slot>.mlp.*`` -> ``model.dfly_layers.<i>.mlp.*``,
                                   as fused/mtp/weights.py maps the MTP layer's)
    four hidden halves             H'' = diag(gate) H diag(hnorm.w)          the fusion's, eh_proj = (Eh | H)
                                   G_h' = G_h diag(hidden_norm.w)            the correction's, gate_proj = (G_h | G_e)
                                   U_h' = U_h diag(hidden_norm.w)            up_proj = (U_h | U_e)
                                   D = down_proj
                                   each split by INPUT columns over the 32 chips (192 a chip) as projection units of
                                   fused/projections (48 units of 6 K tiles x 4 output tiles, unit i in bank i % 8, the
                                   finishing FIN_SCALE whose parameter page holds 1): BFP8. NO scalar is folded in: the
                                   row's own 1 / RMS is applied on the root behind the gather (spec 3.4, RS-scale)
    three token tables             T'[t] = E[t] + gate * (Eh enorm(E[t])) for t != mask, T'[mask] = E[mask] (unfused)
                                   TG[t] = G_e embed_norm(E[t]),  TU[t] = U_e embed_norm(E[t])
                                   BF16 [120832, 6144] each (E: the backbone's embed_tokens); sharded by token id when
                                   they are loaded (fused/model ends_fused.EndsIn(sharded=True))

On disk, under ``out`` (``DEFAULT_OUT``, $HY4_DFLY2_WEIGHTS):

    stamp.json                         {"stamp": drafter_stamp(...), "parts": [...], "sizes": ..., "complete": true};
                                       written LAST: a conversion that stopped has none and is not read
    dense/layer<slot>/tp32/            fused/moe's files and manifest.json (its own container stamp inside)
    halves/<name>/chip<cc>.tensorbin   one host BFP8 tensor a chip ([1, 1, 4608, 256]: P.host_shard)
    tables/<name>.pt                   {"stamp": the drafter's stamp + the table's name, "table": BF16 tensor}

The stamp (spec 4.5) names the model (``model_name`` of the checkpoint's config.json: tencent/Hy4, never the
preview), the Hub revision when it is known, the RoPE pairing (interleaved), the latent and the other norms' eps,
the format number, shard 245 (size, a hash of its header and of sampled bytes: ``shard_stamp``), the paired backbone
layers, the mask id, the block size, the embedding the tables are functions of (``embedding_stamp``) and the
layout of every part. A loader compares the stamp of the files with the one of the run (``check``) and refuses
any difference: a preview cache, another shard, another embedding, another split or format.

Host only. Writing the streams packs BFP tensors with ttnn on the host: run with TT_METAL_MOCK_CLUSTER_DESC_PATH
set (ttnn's host conversion creates the device context, which opens the board otherwise):

    TT_METAL_MOCK_CLUSTER_DESC_PATH=... HY4_HF_MODEL=<tencent/Hy4 checkpoint> \\
        python -m models.experimental.hy4_preview.fused.dfly2.weights --out <dir> [--shard <shard 245>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from models.experimental.hy4_preview.reference import dfly2 as D
from models.experimental.hy4_preview.reference.attention import rms_norm

MODEL = "tencent/Hy4"
FORMAT = 1  # any change of what a file holds, or of its order, is a new number
PREFIX = D.CHECKPOINT_PREFIX
SHARD_FILE = D.SHARD_FILE
SHARD_ENV = "HY4_DFLY_SHARD"  # shard 245 itself (else found through $HY4_HF_MODEL's index)
DEFAULT_OUT = os.environ.get("HY4_DFLY2_WEIGHTS", "generated/hy4/dfly2")
STAMP_FILE = "stamp.json"
# The layer numbers of the five draft layers in fused/moe's container (and the LayerStates they become): the slots
# behind the backbone's 78. Hy4 has no MTP layer, so 78 is free.
DRAFT_SLOTS = (78, 79, 80, 81, 82)
SPLIT = "tp32"  # the dense FFN's split (as layer 0's)
CHIPS = 32
HALF_FMT = "bfp8"
UNIT_CT = 4  # output tiles a hidden-half unit (a Float32 DEST holds four)
# name -> what it is (spec 3.3 / 3.4)
HALVES = {
    "fusion_hidden": "H'' = diag(gate) H diag(hnorm.w)",
    "gate_hidden": "G_h' = G_h diag(hidden_norm.w)",
    "up_hidden": "U_h' = U_h diag(hidden_norm.w)",
    "down": "D = down_proj",
}
TABLES = {
    "fusion": "T'[t] = E[t] + gate * (Eh enorm(E[t])); T'[mask] = E[mask]",
    "gate": "TG[t] = G_e embed_norm(E[t])",
    "up": "TU[t] = U_e embed_norm(E[t])",
}
PARTS = ("dense", "halves", "tables")
EMBEDDING = "model.embed_tokens.weight"
STAMP_ROWS = 64  # embedding rows at the start, the middle and the end the embedding's hash is taken over
SHARD_SAMPLES, SHARD_CHUNK = 64, 1 << 20  # the shard's hash: its header and 64 chunks of 1 MiB spread over its data


# ---------------------------------------------------------------------------------------------------------------
# The source: the drafter's tensors by name under ``model.dfly_layers.``
# ---------------------------------------------------------------------------------------------------------------
def find_shard() -> Path:
    """Shard 245: $HY4_DFLY_SHARD, else the file $HY4_HF_MODEL's index names for the drafter."""
    path = os.environ.get(SHARD_ENV)
    if path:
        return Path(path)
    root = os.environ.get("HY4_HF_MODEL")
    assert root, f"no shard 245: set {SHARD_ENV} or HY4_HF_MODEL (a tencent/Hy4 checkpoint)"
    weight_map = json.loads((Path(root) / "model.safetensors.index.json").read_text())["weight_map"]
    name = PREFIX + "0.input_layernorm.weight"
    assert name in weight_map, f"{root} has no drafter ({name} is not in its index): not a tencent/Hy4 checkpoint"
    return Path(root) / weight_map[name]


def expected_shapes(cfg: D.Dfly2Config) -> dict:
    """{name under model.dfly_layers.: shape} of the tensors the drafter reads (the reference built on the meta
    device: no memory)."""
    with torch.device("meta"):
        model = D.Hy4Dfly2(cfg)
    return {name: tuple(model.get_parameter(p).shape) for name, p in model.parameter_map.items()}


class Source:
    """The drafter's tensors, from shard 245 (``from_shard``) or from a dict (tests: ``from_model``). ``get`` returns a
    tensor as stored (BF16 from the shard), ``fp32`` as fp32. The names and shapes are checked when it is made: the
    80 tensors of ``D.DFLY2_PARAMETERS`` at the config's shapes, and nothing else under the prefix but the ignored
    confidence head."""

    def __init__(self, cfg: D.Dfly2Config, tensors: dict | None = None, path=None):
        assert (tensors is None) != (path is None)
        self.cfg, self.tensors, self.path = cfg, tensors, None if path is None else Path(path)
        want = expected_shapes(cfg)
        if tensors is not None:
            have = {k: tuple(v.shape) for k, v in tensors.items() if k not in D.IGNORED}
        else:
            import safetensors

            with safetensors.safe_open(str(self.path), framework="pt") as f:
                keys = [k for k in f.keys() if k.startswith(PREFIX)]
                have = {
                    k[len(PREFIX) :]: tuple(f.get_slice(k).get_shape())
                    for k in keys
                    if k[len(PREFIX) :] not in D.IGNORED
                }
        diff = {k: (have.get(k), want.get(k)) for k in set(have) | set(want) if have.get(k) != want.get(k)}
        assert not diff, f"the drafter's tensors are not the ones of this config, (source, wanted): {diff}"

    @classmethod
    def from_shard(cls, path=None, cfg: D.Dfly2Config | None = None) -> "Source":
        return cls(cfg or D.Dfly2Config(), path=path or find_shard())

    @classmethod
    def from_model(cls, model: D.Hy4Dfly2) -> "Source":
        """A reference drafter's parameters as the source (its config's dims)."""
        tensors = {name: model.get_parameter(p).detach() for name, p in model.parameter_map.items()}
        return cls(model.cfg, tensors=tensors)

    def get(self, name: str) -> torch.Tensor:
        if self.tensors is not None:
            return self.tensors[name]
        import safetensors

        with safetensors.safe_open(str(self.path), framework="pt") as f:
            return f.get_tensor(PREFIX + name)

    def fp32(self, name: str) -> torch.Tensor:
        return self.get(name).float()


# ---------------------------------------------------------------------------------------------------------------
# Attention and norms of draft layer i: the backbone's forms
# ---------------------------------------------------------------------------------------------------------------
def attention_weights(source: Source, i: int):
    """(attention dict, sink [heads]) of draft layer i, the dict as fused/projections layout.layer_weights takes it
    (fused/projections prepare.py ATTENTION_NAMES without ``.weight``), fp32."""
    from models.experimental.hy4_preview.reference.attention import Hy4Attention

    attention = {}
    for p in Hy4Attention.PARAMETER_NAMES:
        suffix = "" if p == "learnable_sink_param" else ".weight"
        attention[p] = source.fp32(f"{i}.self_attn.{p}{suffix}")
    return attention, attention["learnable_sink_param"].flatten()


def layer_weights(source: Source, i: int):
    """Draft layer i's projections as a backbone layer's (fused/projections layout.LayerWeights): no input-norm weight
    folded (the site applies the whole norm), no indexer (the layer reads the paired layer's picks: spec 1.4). The
    checkpoint's RoPE pairing is interleaved (spec 2.4): a process with another pairing would build the streams in
    another frame, so it is refused."""
    from models.experimental.hy4_preview.fused.projections import layout as L
    from models.experimental.hy4_preview.reference.attention import rope_pairing

    assert (
        rope_pairing() == source.cfg.rope_pairing == "interleaved"
    ), f"HY4_ROPE_PAIRING={rope_pairing()!r}: the drafter's checkpoint is interleaved"
    attention, _ = attention_weights(source, i)
    return L.layer_weights(attention, None, None, cfg=source.cfg.attention)


def norms(source: Source, i: int) -> dict:
    """{input_layernorm, post_attention_layernorm} of draft layer i: the gammas of its two residual sites."""
    return {n: source.fp32(f"{i}.{n}.weight") for n in ("input_layernorm", "post_attention_layernorm")}


def final_norm(source: Source) -> torch.Tensor:
    """The gamma of the draft section's head site (Z)."""
    return source.fp32("final_norm.weight")


def residual_site(hidden: int = 6144, n: int = 4, large: float = 16.0):
    """An iHC site (fn, base, scale) that is a plain residual on stream 0 (a draft layer has no iHC: spec 1.3):
    fn = 0, so the coefficients are the sigmoids of the bases: pre = (1, 0, 0, 0) and post = (1, 0, 0, 0) to 1e-6.
    With x in stream 0 the sublayer's input is x and stream 0 becomes x + F. (fused/mtp/weights.py's constants,
    kept here for the drafter when the MTP layer's module goes: spec 2.1.)"""
    base = torch.tensor([large] + [-large] * (n - 1) + [0.0] + [-large] * (n - 1))
    return torch.zeros(2 * n, n * hidden), base, torch.ones(2)


def head_site(hidden: int = 6144, n: int = 4, large: float = 16.0):
    """The draft section's head site (Z) as fused/model ends_fused.head_site takes it (fn [n, n C], base [n], scale
    [1]): its pre-mix is stream 0."""
    return torch.zeros(n, n * hidden), torch.tensor([large] + [-large] * (n - 1)), torch.ones(1)


# ---------------------------------------------------------------------------------------------------------------
# The fusion and the correction: hidden halves and token tables (spec 3.3 / 3.4)
# ---------------------------------------------------------------------------------------------------------------
class Parts:
    """The fusion's and the correction's tensors split as the device takes them, fp32 (the shard's BF16 values)."""

    def __init__(self, source: Source):
        cfg = source.cfg
        d, g = cfg.hidden_size, source.fp32
        self.cfg, self.mask, self.eps = cfg, cfg.mask_token_id, cfg.norm_eps
        self.gate, self.enorm, self.hnorm = (g("mtp_fusion." + n) for n in ("gate", "enorm.weight", "hnorm.weight"))
        eh = g("mtp_fusion.eh_proj.weight")
        self.Eh, self.H = eh[:, :d], eh[:, d:]
        self.hidden_norm, self.embed_norm = (g(f"hidden_correction.{n}.weight") for n in ("hidden_norm", "embed_norm"))
        gate_proj, up_proj = (g(f"hidden_correction.{n}_proj.weight") for n in ("gate", "up"))
        self.Gh, self.Ge = gate_proj[:, :d], gate_proj[:, d:]
        self.Uh, self.Ue = up_proj[:, :d], up_proj[:, d:]
        self.D = g("hidden_correction.down_proj.weight")

    def halves(self) -> dict:
        """{name: W [out, in]} of HALVES: the hidden halves with the norms' weights folded in and no scalar."""
        return {
            "fusion_hidden": self.gate[:, None] * self.H * self.hnorm[None, :],
            "gate_hidden": self.Gh * self.hidden_norm[None, :],
            "up_hidden": self.Uh * self.hidden_norm[None, :],
            "down": self.D,
        }

    def table_rows(self, name: str, ids, rows: torch.Tensor) -> torch.Tensor:
        """Rows ``ids`` of table ``name`` in fp32 [R, out], from the embedding's rows of those ids [R, hidden]."""
        ids = torch.as_tensor(ids).long().reshape(-1)
        e = rows.float()
        if name == "fusion":
            fused = e + self.gate * torch.nn.functional.linear(rms_norm(e, self.enorm, self.eps), self.Eh)
            return torch.where((ids == self.mask)[:, None], e, fused)
        e = rms_norm(e, self.embed_norm, self.eps)
        return torch.nn.functional.linear(e, {"gate": self.Ge, "up": self.Ue}[name])

    def table(self, name: str, embedding: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        """Table ``name`` [vocab, out] BF16 (the fp32 value rounded once)."""
        out = []
        for a in range(0, embedding.shape[0], chunk):
            ids = torch.arange(a, min(a + chunk, embedding.shape[0]))
            out.append(self.table_rows(name, ids, embedding[a : a + chunk]).to(torch.bfloat16))
        return torch.cat(out)


def half_operand(w: torch.Tensor, chip: int, chips: int = CHIPS) -> torch.Tensor:
    """Chip ``chip``'s right operand of W [out, in]: the rows of W^T of its input columns, [in / chips, out]."""
    cols = w.shape[1] // chips
    assert cols * chips == w.shape[1]
    return w[:, chip * cols : (chip + 1) * cols].t().contiguous()


def half_units(operand: torch.Tensor):
    """The chip's share as units of fused/projections (fused/mtp/block_input.py's form): K = its input tiles, UNIT_CT
    output tiles each, FIN_SCALE (the parameter page's scalar: 1, no scalar is folded into the weights)."""
    from models.experimental.hy4_preview.fused.projections import layout as L
    from models.experimental.hy4_preview.fused.projections import program as P

    out_tiles = operand.shape[1] // L.TILE
    assert operand.shape[0] % L.TILE == 0 and out_tiles % UNIT_CT == 0, tuple(operand.shape)
    return [
        P.Unit(f"h{n}", operand[:, L.TILE * n : L.TILE * (n + UNIT_CT)], UNIT_CT, fin=L.FIN_SCALE, out_tile=n)
        for n in range(0, out_tiles, UNIT_CT)
    ]


def half_stream(w: torch.Tensor, chip: int) -> torch.Tensor:
    """Chip ``chip``'s weight stream of hidden half W [out, in] before its rounding ([rows, 256] fp32)."""
    from models.experimental.hy4_preview.fused.projections import program as P

    return P.unit_stream(half_units(half_operand(w, chip)), HALF_FMT)


def half_from_stream(stream: torch.Tensor, k_rows: int, out: int) -> torch.Tensor:
    """The inverse of ``half_stream``'s layout: the operand [k_rows, out] a stream [rows, 256] holds (unit i in bank
    i % 8 as its bank's block i // 8, every block K-major [K, UNIT_CT] tiles)."""
    from models.experimental.hy4_preview.fused.projections import layout as L

    T, B = L.TILE, L.BANKS
    k, units = k_rows // T, out // (T * UNIT_CT)
    per_block = k * UNIT_CT
    tiles = stream.reshape(-1, T, B, T).permute(2, 0, 1, 3)  # [bank, tile, 32, 32]
    operand = torch.empty(k_rows, out, dtype=stream.dtype)
    for u in range(units):
        blk = tiles[u % B, (u // B) * per_block : (u // B + 1) * per_block]
        wt = blk.reshape(k, UNIT_CT, T, T).permute(0, 2, 1, 3).reshape(k * T, UNIT_CT * T)
        operand[:, u * UNIT_CT * T : (u + 1) * UNIT_CT * T] = wt
    return operand


# ---------------------------------------------------------------------------------------------------------------
# Stamps (spec 4.5)
# ---------------------------------------------------------------------------------------------------------------
def _sha(*tensors) -> str:
    """A hash of BF16 tensors' shapes and values."""
    h = hashlib.sha256()
    for t in tensors:
        t = t.detach().to(torch.bfloat16).contiguous()
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.int16).numpy().tobytes())
    return h.hexdigest()[:32]


def model_name(config: dict) -> str:
    """Which checkpoint a config.json is: tencent/Hy4 (the VL architecture, no MTP layer, a drafter) or
    tencent/Hy4-preview (HYV4ForCausalLM with its MTP layer). Anything else is an error."""
    c = config.get("text_config", config)
    get = lambda k: c.get(k, config.get(k))
    arch = list(config.get("architectures") or [])
    if (
        "HYV4VLForConditionalGeneration" in arch
        and get("num_nextn_predict_layers") == 0
        and get("dfly_num_hidden_layers")
    ):
        return "tencent/Hy4"
    if "HYV4ForCausalLM" in arch and (get("num_nextn_predict_layers") or 0) > 0:
        return "tencent/Hy4-preview"
    raise ValueError(f"not a Hy4 checkpoint's config: architectures {arch}, MTP {get('num_nextn_predict_layers')}")


def read_config(root=None) -> dict:
    root = root or os.environ.get("HY4_HF_MODEL")
    assert root, "the checkpoint's config.json: set HY4_HF_MODEL"
    return json.loads((Path(root) / "config.json").read_text())


def hub_revision(root=None):
    """The Hub commit a checkpoint directory was downloaded at: $HY4_HF_REVISION, else the snapshot directory's name
    (an HF cache), else the commit ``hf download --local-dir`` recorded for config.json; None when unknown."""
    if os.environ.get("HY4_HF_REVISION"):
        return os.environ["HY4_HF_REVISION"]
    root = root or os.environ.get("HY4_HF_MODEL")
    if not root:
        return None
    parts = Path(root).resolve().parts
    if "snapshots" in parts[:-1]:
        return parts[parts.index("snapshots") + 1]
    meta = Path(root) / ".cache" / "huggingface" / "download" / "config.json.metadata"
    if meta.is_file():
        first = meta.read_text().splitlines()[:1]
        return first[0].strip() if first else None
    return None


def shard_stamp(path, samples: int = SHARD_SAMPLES, chunk: int = SHARD_CHUNK) -> dict:
    """Shard 245 by its size, a hash of its safetensors header (names, dtypes, shapes, offsets) and a hash of the
    header and ``samples`` chunks of ``chunk`` bytes spread evenly over its data (64 MiB of 6.6 GB: read in well
    under a second, at every load). Not a hash of every byte: a file whose values differ only between the samples
    passes; the size, the header and the samples refuse another shard, a cut one and another revision whose values
    moved."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = f.read(n)
        start = 8 + n
        data = size - start
        h = hashlib.sha256(header)
        step = max(data - chunk, 0)
        for k in range(samples):
            f.seek(start + (step * k) // max(samples - 1, 1))
            h.update(f.read(min(chunk, data)))
    return {
        "file": path.name,
        "bytes": size,
        "header_sha256": hashlib.sha256(header).hexdigest()[:32],
        "sample_sha256": h.hexdigest()[:32],
        "sampled": f"header + {samples} x {chunk} B",
    }


def _rows_sampled(vocab: int) -> list:
    n = min(STAMP_ROWS, vocab)
    return sorted({(a, a + n) for a in (0, max(0, vocab // 2 - n // 2), vocab - n)})


def embedding_stamp(embedding: torch.Tensor | None = None, root=None) -> dict:
    """The backbone embedding the three tables are functions of: its shape and a hash of STAMP_ROWS rows at its start,
    middle and end (read by slice from $HY4_HF_MODEL when ``embedding`` is not handed in)."""
    if embedding is None:
        import safetensors

        root = Path(root or os.environ["HY4_HF_MODEL"])
        name = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"][EMBEDDING]
        with safetensors.safe_open(str(root / name), framework="pt") as f:
            rows = f.get_slice(EMBEDDING)
            vocab, width = (int(v) for v in rows.get_shape())
            sample = [rows[a:b] for a, b in _rows_sampled(vocab)]
    else:
        vocab, width = (int(v) for v in embedding.shape)
        sample = [embedding[a:b] for a, b in _rows_sampled(vocab)]
    return {"vocab": vocab, "width": width, "sha": _sha(*sample)}


def layout_stamp(cfg: D.Dfly2Config) -> dict:
    """How every part is stored: a loader built for another layout refuses the files."""
    from models.experimental.hy4_preview.fused.moe import prepare as MP

    d = cfg.hidden_size
    return {
        "attention": "made at build time from the shard: fused/projections layout.layer_weights(gamma None, no "
        "indexer), BFP8 streams, each chip its 2 heads",
        "dense": dict(MP.container_stamp(SPLIT, dense=True), slots=list(DRAFT_SLOTS)),
        "halves": {
            "names": dict(HALVES),
            "fmt": HALF_FMT,
            "chips": CHIPS,
            "split": f"input columns, {d // CHIPS} a chip; the chip's partial covers every output column",
            "units": f"{d // CHIPS // 32} K tiles x {UNIT_CT} output tiles a unit, unit i in bank i % 8, K-major tiles",
            "finishing": "FIN_SCALE with the parameter page's 1",
            "scalar": "none folded: the row's own 1 / RMS is applied on the root behind the gather (RS-scale)",
            "rounding": "host, once: BFP8 of the fp32 product",
        },
        "tables": {"names": dict(TABLES), "dtype": "bfloat16", "rounding": "once, of the fp32 value"},
    }


def drafter_stamp(config: dict, shard: dict, embedding: dict, revision=None, cfg: D.Dfly2Config | None = None) -> dict:
    """The stamp of the drafter's files (spec 4.5), as plain values."""
    from models.experimental.hy4_preview.reference.attention import rope_pairing

    cfg = cfg or D.Dfly2Config.from_hf(config)
    return {
        "format": FORMAT,
        "kind": "hy4 dfly2 drafter",
        "model": model_name(config),
        "revision": revision,
        "rope_pairing": rope_pairing(),
        "latent_norm_eps": cfg.attention.norm_eps,
        "norm_eps": cfg.norm_eps,
        "shard": shard,
        "target_layers": list(cfg.target_layers),
        "mask_token_id": cfg.mask_token_id,
        "block_size": cfg.block_size,
        "embedding": embedding,
        "dims": {
            "hidden": cfg.hidden_size,
            "intermediate": cfg.intermediate_size,
            "correction": cfg.correction_size,
            "vocab": cfg.vocab_size,
            "layers": cfg.num_layers,
        },
        "layout": layout_stamp(cfg),
    }


def difference(have, want) -> dict:
    """{field: (on disk, wanted)} of every field that differs; {} when they agree."""
    if not isinstance(have, dict):
        return {"stamp": (have, f"format {want.get('format')}")}
    return {k: (have.get(k), want.get(k)) for k in sorted(set(have) | set(want)) if have.get(k) != want.get(k)}


def check(out, want: dict, part: str | None = None) -> dict:
    """Refuse the files under ``out`` unless their stamp is ``want`` (and ``part`` is among what they hold). Returns
    the record of stamp.json."""
    path = Path(out) / STAMP_FILE
    assert path.is_file(), f"{out} holds no complete drafter conversion (no {STAMP_FILE})"
    record = json.loads(path.read_text())
    assert record.get("complete") is True, f"{path}: the conversion did not finish"
    diff = difference(record.get("stamp"), want)
    assert not diff, f"{out} holds another drafter's files than this run reads, (on disk, wanted): {diff}"
    assert part is None or part in record.get("parts", ()), f"{out} has no {part} (it holds {record.get('parts')})"
    return record


# ---------------------------------------------------------------------------------------------------------------
# Paths, sizes
# ---------------------------------------------------------------------------------------------------------------
def dense_root(out) -> Path:
    return Path(out) / "dense"


def half_path(out, name: str, chip: int) -> Path:
    return Path(out) / "halves" / name / f"chip{chip:02d}.tensorbin"


def table_path(out, name: str) -> Path:
    return Path(out) / "tables" / f"{name}.pt"


def sizes(cfg: D.Dfly2Config | None = None) -> dict:
    """Bytes of every part on the mesh and a chip, from the formats' tile sizes (the estimates of spec 3.3)."""
    from models.experimental.hy4_preview.fused.moe import prepare as MP
    from models.experimental.hy4_preview.fused.projections import layout as L

    cfg = cfg or D.Dfly2Config()
    d, layers = cfg.hidden_size, cfg.num_layers
    bfp8, tiles = L.TILE_BYTES["bfp8"], lambda a, b: (a // 32) * (b // 32)
    attention = sum(sum(L.tiles_read(c, False).values()) for c in range(CHIPS)) * bfp8 * layers
    share = MP.split_share(SPLIT)
    dense = share.expert_bytes * MP.container_stamp(SPLIT, dense=True)["entries"] * CHIPS * layers
    # a half's streams hold every tile of W once (48 units a chip fill the 8 banks evenly: no padding)
    assert (d // (32 * UNIT_CT)) % L.BANKS == 0
    half = tiles(d, d) * bfp8
    table = cfg.vocab_size * d * 2
    out = {
        "attention (5 layers, BFP8)": attention,
        "dense MLP (5 layers, two BFP4 terms)": dense,
        "fusion hidden half H''": half,
        "correction halves G_h', U_h', D": 3 * half,
        "fusion table T'": table,
        "correction tables TG, TU": 2 * table,
    }
    out = {k: {"mesh": v, "chip": v // CHIPS} for k, v in out.items()}
    total = sum(v["mesh"] for v in out.values())
    out["total"] = {"mesh": total, "chip": total // CHIPS}
    return out


# ---------------------------------------------------------------------------------------------------------------
# The conversion
# ---------------------------------------------------------------------------------------------------------------
@contextmanager
def _mapped_names(source: Source, slot: int, i: int):
    """fused/moe prepare.py reads ``model.layers.<slot>.mlp.*`` from draft layer i's ``mlp.*`` of the source."""
    from models.experimental.hy4_preview.fused.moe import prepare as MP

    plain = MP.checkpoint_tensors
    head = f"model.layers.{slot}."

    def read(names):
        assert all(n.startswith(head + "mlp.") for n in names), names
        return [source.get(f"{i}." + n[len(head) :]) for n in names]

    MP.checkpoint_tensors = read
    try:
        yield
    finally:
        MP.checkpoint_tensors = plain


def prepare_dense(out, source: Source, i: int) -> dict:
    """Draft layer i's dense FFN as fused/moe's tp32 container of layer DRAFT_SLOTS[i] under ``dense_root(out)``."""
    from models.experimental.hy4_preview.fused.moe import prepare as MP

    with _mapped_names(source, DRAFT_SLOTS[i], i):
        return MP.prepare_layer(str(dense_root(out)), DRAFT_SLOTS[i], SPLIT, dense=True)


def prepare_halves(out, parts: Parts, chips=range(CHIPS)) -> int:
    """The four hidden halves' streams, one host BFP8 tensor a chip. Returns the bytes written."""
    import ttnn

    from models.experimental.hy4_preview.fused.projections import program as P

    nbytes = 0
    for name, w in parts.halves().items():
        for chip in chips:
            path = half_path(out, name, chip)
            path.parent.mkdir(parents=True, exist_ok=True)
            ttnn.dump_tensor(str(path), P.host_shard(half_stream(w, chip), HALF_FMT))
            nbytes += path.stat().st_size
    return nbytes


def prepare_tables(out, parts: Parts, embedding: torch.Tensor, want: dict, chunk: int = 4096) -> int:
    """The three token tables, each with the drafter's stamp and its name. Returns the bytes written."""
    nbytes = 0
    for name in TABLES:
        path = table_path(out, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")  # (renamed when whole: a reader never sees half)
        torch.save({"stamp": dict(want, table=name), "table": parts.table(name, embedding, chunk)}, tmp)
        os.replace(tmp, path)
        nbytes += path.stat().st_size
    return nbytes


def convert(out, source: Source, want: dict, embedding: torch.Tensor | None = None, parts=PARTS) -> dict:
    """Write ``parts`` of the drafter under ``out`` and then stamp.json with ``want``. ``embedding``: the backbone's
    embed_tokens [vocab, hidden] (the tables only). The old stamp is removed first, so files of a conversion that
    stops are never read."""
    from loguru import logger

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / STAMP_FILE).unlink(missing_ok=True)
    assert set(parts) <= set(PARTS), parts
    t0, written = time.time(), {}
    pieces = Parts(source)
    if "dense" in parts:
        written["dense"] = sum(prepare_dense(out, source, i)["bytes"] for i in range(source.cfg.num_layers))
    if "halves" in parts:
        written["halves"] = prepare_halves(out, pieces)
    if "tables" in parts:
        assert embedding is not None, "the tables are made of the backbone's embedding"
        assert embedding_stamp(embedding) == want["embedding"], "the embedding handed in is not the stamp's"
        written["tables"] = prepare_tables(out, pieces, embedding, want)
    record = {
        "stamp": want,
        "parts": sorted(parts),
        "bytes_written": written,
        "sizes": sizes(source.cfg),
        "seconds": round(time.time() - t0, 1),
        "complete": True,
    }
    (out / STAMP_FILE).write_text(json.dumps(record, indent=1))
    logger.info(
        f"HY4_DFLY2 weights: {sorted(parts)} of the drafter written under {out} in {record['seconds']} s: {written}"
    )
    return record


# ---------------------------------------------------------------------------------------------------------------
# Loading (every loader checks the stamp first)
# ---------------------------------------------------------------------------------------------------------------
def load_tables(out, want: dict) -> dict:
    """{name: BF16 table} of the three token tables."""
    check(out, want, "tables")
    tables = {}
    for name in TABLES:
        kept = torch.load(table_path(out, name), weights_only=True)
        diff = difference(kept.get("stamp"), dict(want, table=name))
        assert not diff, f"{table_path(out, name)}: another table than this run reads: {diff}"
        t = kept["table"]
        width = want["dims"]["hidden" if name == "fusion" else "correction"]
        assert t.dtype == torch.bfloat16 and tuple(t.shape) == (want["dims"]["vocab"], width), (name, t.dtype, t.shape)
        tables[name] = t
    return tables


def load_halves(mesh_device, out, want: dict) -> dict:
    """{name: mesh tensor} of the four hidden halves, one shard a chip (fused/projections program.mesh_stream)."""
    import ttnn

    from models.experimental.hy4_preview.fused.projections import program as P

    check(out, want, "halves")
    chips = mesh_device.get_num_devices()
    assert chips == CHIPS, chips
    return {
        name: P.mesh_stream(mesh_device, [ttnn.load_tensor(str(half_path(out, name, c))) for c in range(chips)])
        for name in HALVES
    }


def load_dense(mesh_device, out, i: int, want: dict):
    """[gate | up stream, down stream] of draft layer i (fused/layer_mlp program.load_streams: fused/moe's own stamp is
    checked there too)."""
    from models.experimental.hy4_preview.fused.layer_mlp import program as M

    check(out, want, "dense")
    return M.load_streams(mesh_device, DRAFT_SLOTS[i], split=SPLIT, root=str(dense_root(out)), dense=True)


def run_stamp(source: Source | None = None, config: dict | None = None, embedding: torch.Tensor | None = None):
    """The stamp this run reads: of the shard it has, the checkpoint config and embedding in $HY4_HF_MODEL (or
    handed in), and this tree's layout. Refuses a checkpoint that is not tencent/Hy4."""
    source = source or Source.from_shard()
    config = config or read_config()
    assert model_name(config) == MODEL, f"the drafter's files are made for {MODEL}, not {model_name(config)}"
    assert source.path is not None, "the stamp names shard 245: a Source from the shard"
    return drafter_stamp(
        config, shard_stamp(source.path), embedding_stamp(embedding), revision=hub_revision(), cfg=source.cfg
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--shard", default=None, help=f"shard 245 (default ${SHARD_ENV}, else $HY4_HF_MODEL's index)")
    ap.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS)
    args = ap.parse_args()
    assert os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"), "host only: set TT_METAL_MOCK_CLUSTER_DESC_PATH"
    torch.set_num_threads(16)
    config = read_config()
    source = Source.from_shard(args.shard, D.Dfly2Config.from_hf(config))
    embedding = None
    if "tables" in args.parts:
        from models.experimental.hy4_preview.fused.projections import prepare as PP

        embedding = PP.checkpoint_tensors([EMBEDDING])[0]
    want = run_stamp(source, config, embedding)
    record = convert(args.out, source, want, embedding, args.parts)
    print("HY4_DFLY2 weights", json.dumps({k: record[k] for k in ("parts", "bytes_written", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
