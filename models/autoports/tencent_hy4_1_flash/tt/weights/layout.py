"""Where every weight tile lives: per chip, DRAM bank and reader core, in the order the core multiplies it.

A W core is (bank 0-7, reader 0-3). Its static stream of a layer is a list of segments; a segment is a set of tiles
[in rows x out columns] of one matrix, given by explicit input and output indices of the HF matrix [out, in] (-1 = zero
padding), stored in blocks of `ct` tile columns: block, then row, then column. Routed experts are not in the stream: an
expert is one contiguous extent in every bank, the same offset in all banks, read by whichever reader takes it.
"""
from dataclasses import dataclass

import numpy as np

CHIPS, BANKS, READERS, CORES = 4, 8, 4, 32
H, QA, LAT, KROT, HD, KNOPE, INT = 3072, 1024, 512, 64, 256, 192, 1536
NE, VOCAB, DENSE = 512, 120832, 13824
KVH = KNOPE + HD  # kv_b outputs per head: K part, then V part
HEAD = 42  # the "layer" that holds the LM head
ENGRAM = (1, 11, 21, 31)
DSA = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
TILE = {("bfp8", 32): 1088, ("bfp8", 16): 544, ("bfp4", 32): 576, ("bfp4", 16): 288, ("bf16", 32): 2048}
ALIGN = 64  # DRAM read alignment on Blackhole
R = np.arange


@dataclass
class Seg:
    name: str
    tensor: tuple  # checkpoint names; several matrices are stacked along the outputs
    outs: np.ndarray
    ins: np.ndarray
    ct: int  # tile columns multiplied together (DEST holds 4 fp32 tiles)
    th: int = 32
    fmt: str = "bfp8"
    transpose: bool = False  # the matrix is applied transposed (K part of kv_b: query -> latent)

    @property
    def shape(self):
        return len(self.ins) // self.th, len(self.outs) // 32

    @property
    def bytes(self):
        n = self.shape[0] * self.shape[1] * TILE[self.fmt, self.th]
        return (n + ALIGN - 1) // ALIGN * ALIGN


def heads(layer):
    return 32 if layer in DSA else 64


def head_of(layer, chip, bank, reader):
    """(head, part, parts): the head a core serves and which part of it. SWA: 2 cores per head, DSA: 4."""
    per_chip, parts = heads(layer) // CHIPS, READERS * BANKS * CHIPS // heads(layer)
    return chip * per_chip + (bank * READERS + reader) // parts, reader % parts, parts


def glu(j, n):
    """Output indices of a stacked [gate; up] matrix (n outputs each), tiles of 16 gate + 16 up columns."""
    j = j.reshape(-1, 16)
    return np.concatenate([np.r_[g, np.where(g < 0, -1, g + n)] for g in j])


def split(x, k, n):
    return x.reshape(n, -1)[k]


def attention(layer, chip, bank, reader, fmt="bfp8"):
    p = f"model.layers.{layer}.self_attn."
    w = bank * READERS + reader
    h, part, parts = head_of(layer, chip, bank, reader)
    nh, mine = heads(layer), lambda n: split(R(n), part, parts)
    kv_b = p + "kv_b_proj.weight"
    s = [Seg("q_a", (p + "q_a_proj.weight",), split(R(QA), w, CORES), R(H), 1)]
    small, n = [p + "kv_a_proj_with_mqa.weight"], LAT + KROT
    if layer in DSA:
        c = p + "compressed_indexer."
        small += [c + "token_key_projection.weight", c + "head_weight_projection.weight"]
        n += 128 + 16
    outs = np.r_[R(n), np.full(-n % 32, -1)]
    s += [Seg("kv_a", tuple(small), outs, split(R(H), w, CORES), 4)]  # input split: partial sums, reduced over cores
    o = h * HD + mine(HD)
    if layer in DSA:
        # 16 query heads x 128 over 4 chips and 32 cores: 16 outputs per core, so split the inputs in the bank instead
        q = split(split(R(2048), chip, CHIPS), bank, BANKS)
        s += [Seg("index_q", (c + "query_projection.weight",), q, split(R(QA), reader, READERS), 2)]
    s += [Seg("q_b", (p + "q_b_proj.weight",), o, R(QA), 4)]
    # query [192] -> latent [512]: kv_b's K rows used transposed; its "outputs" are latent indices
    s += [Seg("k_t", (kv_b,), mine(LAT), h * KVH + R(KNOPE), 4, transpose=True)]
    # the gate needs only the layer input: multiplied while the K cores attend
    s += [Seg("gate", (p + "linear_gate.weight",), o, R(H), 4)]
    s += [Seg("v", (kv_b,), h * KVH + KNOPE + mine(HD), R(LAT), 4)]
    s += [Seg("o_proj", (p + "o_proj.weight",), R(H), o, 4)]
    assert nh * HD % CHIPS == 0
    for x in s:
        x.fmt = fmt
    return s


def pad16(j):
    return np.r_[j, np.full(-len(j) % 16, -1)]


def mlp(layer, chip, bank, reader, fmt="bfp8"):
    p = f"model.layers.{layer}.mlp."
    w = bank * READERS + reader
    if layer == 0:
        j = pad16(split(R(DENSE), chip * CORES + w, CHIPS * CORES))  # 108 per core, padded to 112
        s = [Seg("dense_gu", (p + "gate_proj.weight", p + "up_proj.weight"), glu(j, DENSE), R(H), 4),
             Seg("dense_down", (p + "down_proj.weight",), R(H), j, 4, th=16)]  # fmt: skip
    else:
        i3 = split(R(H), w, CORES)
        j = split(split(R(INT), chip, CHIPS), bank, BANKS)  # 48 intermediates per bank
        sh = p + "shared_experts."
        s = [Seg("router", (p + "gate.weight",), split(R(NE), chip, CHIPS), i3, 4),
             Seg("pre", (p + "routed_expert_down_proj.weight",), split(R(INT), chip, CHIPS), i3, 4),
             Seg("shared_gu", (sh + "gate_proj.weight", sh + "up_proj.weight"), glu(j, INT), split(R(H), reader, READERS), 3),
             Seg("shared_down", (sh + "down_proj.weight",), split(R(H), reader, READERS), j, 4, th=16),
             Seg("post", (p + "routed_expert_up_proj.weight",), split(R(H), w, CORES), split(R(INT), chip, CHIPS), 3)]  # fmt: skip
    for x in s:
        # bfp8 routing weights choose another expert set for 37% of the tokens (layer 2), bf16 for 2%
        x.fmt = "bf16" if x.name == "router" else fmt
    return s


def expert(layer, chip, bank, fmt="bfp4"):
    """The two segments of one routed expert in one bank (read by one core)."""
    p = f"model.layers.{layer}.mlp.experts."
    j = split(split(R(INT), chip, CHIPS), bank, BANKS)
    return [Seg("expert_gu", (p + "gate_up_proj",), glu(j, INT), R(INT), 3, fmt=fmt),
            Seg("expert_down", (p + "down_proj",), R(INT), j, 4, th=16, fmt=fmt)]  # fmt: skip


def head(chip, bank, reader, fmt="bfp8"):
    v = split(np.r_[split(R(VOCAB), chip, CHIPS), np.full(30720 - VOCAB // CHIPS, -1)], bank * READERS + reader, CORES)
    return [Seg("lm_head", ("lm_head.weight",), v, R(H), 3, fmt=fmt)]


def engram(layer, chip, bank, reader, fmt="bfp8"):
    """The four key projections and the value projection stacked; inputs split over the chips, outputs over the cores."""
    p = f"model.layers.{layer}.engram_layer."
    t = tuple(p + f"key_projs.{i}.weight" for i in range(4)) + (p + "value_proj.weight",)
    return [Seg("engram", t, split(R(5 * H), bank * READERS + reader, CORES), split(R(INT), chip, CHIPS), 4, fmt=fmt)]


def static(layer, chip, bank, reader, fmt="bfp8"):
    if layer == HEAD:
        return head(chip, bank, reader, fmt)
    if layer in ENGRAM:
        return engram(layer, chip, bank, reader, fmt) + attention(layer, chip, bank, reader, fmt) + mlp(layer, chip, bank, reader, fmt)
    return attention(layer, chip, bank, reader, fmt) + mlp(layer, chip, bank, reader, fmt)
