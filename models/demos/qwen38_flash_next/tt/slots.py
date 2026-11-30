# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""User slots of Qwen3.8-Flash-Next on a Blackhole Galaxy (8, 4): one user per chip.

Slot s = cols * r + c is the user whose attention (and QSA indexer, and KV cache) lives on chip (r, c); the GDN,
MoE, hyper-connection and PLE blocks of mesh row r process the cols users of that row together (their tokens side by
side in the row's residual, user c's segment c). vLLM's lane DP maps lane r to mesh row r and its local slot to c.

Users run independently: a prefill takes new users through the prompt chunk by chunk from position 0 together,
while the other slots keep their state; decode advances every live slot by one token at its own position. Writes to
per-slot state therefore go through per-chip positions (a mesh-sharded tensor, SKIP for slots that must not
change) or per-row masks; this module keeps the host view of the slots and builds those tensors.
"""

from dataclasses import dataclass, field

import torch

import ttnn

# Position that skips a per-chip cache write (update_padded_kv_cache direct_offset, paged_update_cache with int32 -1).
SKIP = 0xFFFFFFFF


def per_chip(mesh, values, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """values [rows, cols, *shape] -> device tensor whose chip (r, c) holds values[r, c] as [1, 1, *shape]."""
    rows, cols = mesh.shape
    values = torch.as_tensor(values)
    assert tuple(values.shape[:2]) == (rows, cols), f"per-chip values {tuple(values.shape)} for a {rows}x{cols} mesh"
    return ttnn.from_torch(
        values,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=memory_config,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=(0, 1)),
    )


def chip_blocks(values):
    """values [rows, cols, *local] (local of rank >= 2) -> [rows * local0, cols * local1, *local[2:]], in which
    ShardTensor2dMesh(dims=(0, 1)) gives chip (r, c) the block values[r, c]."""
    values = torch.as_tensor(values)
    rows, cols, *local = values.shape
    assert len(local) >= 2, f"per-chip blocks of rank >= 2, got {tuple(local)}"
    order = (0, 2, 1, 3, *range(4, values.dim()))
    return values.permute(order).reshape(rows * local[0], cols * local[1], *local[2:]).contiguous()


def per_chip_local(mesh, values, dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """values [rows, cols, *local] (local of rank >= 2) -> device tensor whose chip (r, c) holds values[r, c] with
    shape local (per_chip prepends [1, 1] instead)."""
    rows, cols = mesh.shape
    values = torch.as_tensor(values)
    assert tuple(values.shape[:2]) == (rows, cols), f"per-chip values {tuple(values.shape)} for a {rows}x{cols} mesh"
    return ttnn.from_torch(
        chip_blocks(values),
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=memory_config,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=(0, 1)),
    )


def per_chip_positions(mesh, positions):
    """int [rows, cols] (SKIP allowed) -> uint32 [1, 1, 1, 1] per chip (update_padded_kv_cache direct_offset)."""
    p = torch.as_tensor(positions, dtype=torch.int64).to(torch.int32)  # SKIP wraps to -1: the same bits
    return per_chip(mesh, p[..., None, None], ttnn.uint32)


def per_chip_indices(mesh, positions):
    """int [rows, cols] (SKIP = -1) -> int32 [1] per chip: paged_update_cache's update_idxs_tensor (-1 skips)."""
    p = torch.as_tensor(positions, dtype=torch.int64).to(torch.int32)
    return ttnn.reshape(per_chip(mesh, p, ttnn.int32), (1,))


@dataclass
class SlotPass:
    """One pass of the model over the slots, as the layers see it (built by the model, shared by the layers).

    prefill: a chunk of the new users' prompts; every chip's segment holds its user's tokens at the chunk positions
    (chunk.start ..), valid[r, c] of them real (0: the chip's user does not take part and keeps its state).
    decode: one token per chip at its own position (positions / active), rows = the per-chip KV row to write."""

    mode: str  # "prefill" or "decode"
    ids: torch.Tensor  # int64 [rows, cols, N]: each user's token ids of this pass
    valid: torch.Tensor  # int64 [rows, cols]: tokens of the pass that are the user's (decode: 1 if active)
    cos: object = None  # prefill: [1, 1, N, rope_dim] replicated; decode: [1, 1, 1, rope_dim] per chip
    sin: object = None
    chunk: object = None  # prefill: slot_attention.PrefillChunk
    rows: object = None  # decode: uint32 per chip, the KV row to write (SKIP: inactive)
    positions: torch.Tensor = None  # decode: int64 [rows, cols]
    active: torch.Tensor = None  # decode: bool [rows, cols]
    # Decode on device inputs (a traced step, or eager with the same inputs): the step's QSA indexer inputs
    # (slot_attention.QSADecodeInputs), the token ids on device (uint32, [1, cols] per mesh row) and the PLE n-gram
    # embeddings {layer index: [one per user of a row]}; None: built from ids / positions / active.
    qsa: object = None
    ids_device: object = None
    ple_inputs: object = None
    ple_selectors: object = None
    gdn_inputs: object = None
    force_prepared_gdn: bool = False
    ngram: object = None
    keep: object = None  # decode: DecodeKeep, the users of each mesh row that take the step

    @property
    def n_tokens(self):
        return self.ids.shape[-1]


@dataclass
class DecodeKeep:
    """Which users of each mesh row take a decode step, as device tensors (inputs of a traced step; 1: takes it,
    0: keeps its state). A user that does not take the step must come out of it unchanged: its KV row is SKIP, its
    QSA block sum held, and these keep its GDN and PLE state (Qwen38GatedDeltaNet.forward_decode_row,
    Qwen38FlashNextDecoderLayer._ple_decode_users).

    gate: fp32 [users, 1, 1] (GDN beta / g); conv, conv_hold: bf16 [1, users, 1] (GDN conv window: the flag and
    1 - flag); ple, ple_hold: fp32 [users, 1, 1, 1] (PLE conv history, TILE fp32 [users, 1, L, C])."""

    gate: object
    conv: object
    conv_hold: object
    ple: object
    ple_hold: object
    # A verify pass's GDN masks over its rows (gdn.verify_keep_rows), built once per pass by the model; None otherwise.
    verify_rows: object = None

    NAMES = ("gate", "conv", "conv_hold", "ple", "ple_hold")

    @staticmethod
    def host(active):
        """active bool [rows, users] -> {name: (values [rows, cols, *local], dtype)} for per_chip_local; every chip
        of mesh row r holds the flags of row r's users."""
        flags = torch.as_tensor(active, dtype=torch.bool).float()
        rows, users = flags.shape
        f = flags[:, None, :].expand(rows, users, users)  # chip (r, c): the users of row r (cols == users)
        h = 1.0 - f
        return {
            "gate": (f[..., :, None, None], ttnn.float32),
            "conv": (f[..., None, :, None], ttnn.bfloat16),
            "conv_hold": (h[..., None, :, None], ttnn.bfloat16),
            "ple": (f[..., :, None, None, None], ttnn.float32),
            "ple_hold": (h[..., :, None, None, None], ttnn.float32),
        }


@dataclass
class SlotTable:
    """Host view of the slots: whether a user occupies the slot and the next position it writes (= tokens so far)."""

    rows: int
    cols: int
    live: torch.Tensor = field(init=False)  # bool [rows, cols]
    position: torch.Tensor = field(init=False)  # int64 [rows, cols]

    def __post_init__(self):
        self.live = torch.zeros(self.rows, self.cols, dtype=torch.bool)
        self.position = torch.zeros(self.rows, self.cols, dtype=torch.int64)

    @property
    def n_slots(self):
        return self.rows * self.cols

    def chip(self, slot):
        """Slot -> (mesh row, column)."""
        assert 0 <= slot < self.n_slots, f"slot {slot} out of range ({self.n_slots} slots)"
        return divmod(slot, self.cols)

    def grid(self, per_slot, fill):
        """{slot: value} -> [rows, cols] tensor, `fill` elsewhere."""
        out = torch.full((self.rows, self.cols), fill, dtype=torch.int64)
        for slot, value in per_slot.items():
            out[self.chip(slot)] = value
        return out

    def start(self, slots):
        """New users in these slots (a prefill from position 0): any earlier user there is gone."""
        for s in slots:
            rc = self.chip(s)
            self.live[rc] = True
            self.position[rc] = 0

    def free(self, slot):
        self.live[self.chip(slot)] = False

    def chunk_writers(self, lengths, start):
        """Prefill chunk at positions start.. for the new users {slot: prompt length}: bool [rows, cols], True for the
        slots that still have prompt tokens at start (they write this chunk's state; every other slot keeps its)."""
        out = torch.zeros(self.rows, self.cols, dtype=torch.bool)
        for slot, length in lengths.items():
            out[self.chip(slot)] = start < length
        return out

    def chunk_positions(self, writers, start):
        """Write positions of a prefill chunk: start on the writing chips, SKIP elsewhere. int64 [rows, cols]."""
        return torch.where(writers, torch.tensor(start), torch.tensor(SKIP))

    def decode_positions(self, active, positions=None):
        """Write positions of a decode step: each active slot's next position (positions, default the current ones),
        SKIP elsewhere. int64 [rows, cols]."""
        at = self.position if positions is None else positions
        return torch.where(active & self.live, at, torch.tensor(SKIP))


# Field offsets of a DecodePack, in 32-bit elements: 128 bytes, so every field's slice starts at an aligned address.
PACK_ALIGN = 32
# The command queue of the traced decode: its replays and the writes of its inputs. A write on the queue of a replay
# waits for the programs enqueued before it (buffer dispatch waits for the queue's completed-workers count first).
DECODE_CQ = 0
# The command queue a traced speculative step reads its picks and drafts on (tt/spec_trace.py): DECODE_CQ already holds
# the step's accept and chain behind them, and a read there would wait for those too. Only on a mesh opened with two
# command queues (run_config.command_queues; has_command_queue checks).
READ_CQ = 1


# What MeshDevice raises for a queue it did not open (TT_FATAL in mesh_command_queue: "cq_id {} is out of range").
MISSING_QUEUE_ERROR = "is out of range"


def has_command_queue(mesh, cq_id):
    """Whether the mesh opened with command queue cq_id: an event recorded on it (and waited for, so nothing stays
    queued); ttnn has no query of the queue count, and an event on a queue the mesh lacks raises before it enqueues.
    Only that error means "no such queue"; any other failure of the probe (a device or dispatch error) propagates."""
    try:
        event = ttnn.record_event(mesh, cq_id)
    except RuntimeError as error:
        if MISSING_QUEUE_ERROR in str(error):
            return False
        raise
    ttnn.event_synchronize(event)
    return True


def bits32(values):
    """Host values -> int32 with the same 32 bits: fp32 viewed as int32 (the device bitcasts it back), integers
    truncated to 32 bits (SKIP and SENTINEL become -1: the same bits)."""
    values = torch.as_tensor(values)
    if values.dtype == torch.float32:
        return values.view(torch.int32)
    assert not values.is_floating_point(), f"pack fp32 or integers, got {values.dtype}"
    return values.to(torch.int64).to(torch.int32)


def packed_host_tensor(mesh, rows_int32):
    """int32 [rows, cols, 1, width] -> the uint32 host tensor whose chip (r, c) holds row [r, c] (no device)."""
    rows, cols = mesh.shape
    return ttnn.from_torch(
        rows_int32,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=(0, 1)),
    )


def row_host_tensor(mesh, rows_int32, dtype=ttnn.uint32):
    """int32 [rows, 1, 1, width] -> the uint32 host tensor whose chips of mesh row r all hold row r (no device): a row's
    values converted once and replicated across its chips (packed_host_tensor converts every chip's copy). dtype:
    another host dtype for rows of that type (bf16 rows as ttnn.bfloat16: VerifyInputs' n-gram row)."""
    rows, cols = mesh.shape
    return ttnn.from_torch(
        rows_int32,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=(0, None)),
    )


class DecodePack:
    """The per-chip inputs of a decode step packed into one uint32 row [1, 1, 1, width] per chip: one host-to-device
    write per step instead of one per input. Every field is a run of 32-bit values (integers, or fp32 bit patterns)
    at an aligned offset; the device slices it out (field) and converts it (to_layout, bitcast) inside the step, so a
    traced decode replays the unpacking at device speed. widths: {name: values per chip}, in pack order."""

    def __init__(self, widths):
        self.fields = {}
        offset = 0
        for name, width in widths.items():
            assert width > 0, f"field {name} of width {width}"
            self.fields[name] = (offset, width)
            offset += -(-width // PACK_ALIGN) * PACK_ALIGN
        self.width = offset

    def host(self, values):
        """values {name: [rows, cols, width] (anything bits32 takes)}, every field -> int32 [rows, cols, 1, width]."""
        assert set(values) == set(self.fields), f"pack fields {sorted(values)}, layout {sorted(self.fields)}"
        rows, cols = next(iter(values.values())).shape[:2]
        out = torch.zeros(rows, cols, 1, self.width, dtype=torch.int32)
        for name, (offset, width) in self.fields.items():
            v = bits32(values[name])
            assert tuple(v.shape) == (rows, cols, width), f"field {name}: {tuple(v.shape)}, wants {(rows, cols, width)}"
            out[:, :, 0, offset : offset + width] = v
        return out

    def host_tensor(self, mesh, values):
        """The packed host tensor (no device): chip (r, c) gets row [r, c]. Written into the step's packed device
        tensor with copy_host_to_device_tensor (SlotDecodeInputs.write)."""
        return packed_host_tensor(mesh, self.host(values))

    def field(self, packed, name):
        """Device: the field's values, uint32 ROW_MAJOR [1, 1, 1, width] per chip (a new tensor)."""
        offset, width = self.fields[name]
        return ttnn.slice(packed, (0, 0, 0, offset), (1, 1, 1, offset + width))


class DecodeTokenIds:
    """The token ids a decode step embeds, in one persistent device tensor (uint32 ROW_MAJOR [1, cols] per mesh row:
    mesh row r holds the tokens of its users, Qwen38FlashNextModel._token_ids), and the host's record of the ids it
    holds (held, int64 [rows, cols]; None: unknown). Qwen38FlashNextModel.feed_token_ids writes the caller's ids only
    when they differ from the record (upstream Flash-Next's feed_token_row). A decode step with device token feedback
    (TEN-111) writes its greedy ids into the tensor itself (Qwen38FlashNextModel.decode_slots_device): its replay makes
    the record unknown (replayed) until the host reads those ids (record), so a step whose tokens are those ids writes
    nothing. A traced decode keeps one, shared by the traces of every QSA width (a step may replay another width's
    trace than the one before; tt/slot_trace.py); an eager step has its own. writes: host-to-device writes made into
    the tensor; stamp: changes whenever the contents may (a write, a replay), so a read of an older replay's ids is not
    recorded."""

    def __init__(self):
        self.tensor = None
        self.held = None
        self.writes = 0
        self.stamp = 0

    def holds(self, tokens, active):
        """Whether the tensor holds these ids [rows, cols] on the active lanes (by the record). The ids of an inactive
        lane do not enter the step's results (its flags hold every state it would update, its outputs are unused), so
        they are not compared: the device writes its own greedy id there, the caller passes anything."""
        return self.tensor is not None and self.held is not None and torch.equal(self.held[active], tokens[active])

    def write(self, mesh, host, tokens):
        """host: the ids as a host tensor (mesh-mapped, Qwen38FlashNextModel._token_ids(on_device=False)), tokens: the
        same ids [rows, cols] -> the device tensor: allocated on the first write, then written in place on DECODE_CQ
        (SlotDecodeInputs.write). The record is unknown while the write is in flight, so a write that raises leaves
        the next step writing again."""
        self.held = None
        self.writes += 1
        self.stamp += 1
        if self.tensor is None:
            self.tensor = ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, queue_id=DECODE_CQ)
        else:
            ttnn.copy_host_to_device_tensor(host, self.tensor, cq_id=DECODE_CQ)
        self.held = tokens.clone()

    def invalidate(self):
        """The tensor's contents are no longer known (a capture or a failed step may have changed them): the next step
        writes its ids."""
        self.held = None
        self.stamp += 1

    def replayed(self):
        """A step that writes the tensor on device was launched: the contents are unknown until record. -> the stamp
        of its ids (for record)."""
        self.invalidate()
        return self.stamp

    def record(self, ids, stamp):
        """The ids [rows, cols] read back from the step whose replayed() returned stamp: what the tensor holds, unless
        it changed since (a later write or replay)."""
        if stamp == self.stamp:
            self.held = ids.clone()

    def free(self):
        if self.tensor is not None:
            ttnn.deallocate(self.tensor)
        self.tensor = self.held = None


class SlotDecodeInputs:
    """The device inputs of one decode step of the slots (Qwen38FlashNextModel.decode_inputs), two packed per-chip
    rows (DecodePack): the inputs that depend only on the positions ("packed": KV rows, RoPE positions, QSA indexer
    inputs, which users take the step) and those that depend on the tokens ("token_packed": the users' PLE n-gram
    embeddings, and the token ids unless the model has device_token_feedback); with device_token_feedback the token ids
    are in token_ids (DecodeTokenIds). The step unpacks them on device (Qwen38FlashNextModel.decode_slots_device). Eager
    decode builds a set per step; a traced decode keeps one per QSA width and writes every step's values into the same
    tensors (write), so the trace keeps reading them where it was captured; its widths share one token_ids (given
    here, freed by its owner, not by free()). tokens / positions / active: the step's host view; width: its QSA block
    columns; writes: host-to-device writes made into these tensors (token_ids counts its own)."""

    def __init__(self, token_ids=None):
        self.tensors = {}
        self.tokens = self.positions = self.active = None
        self.width = None
        self.writes = 0
        self.owns_token_ids = token_ids is None
        self.token_ids = DecodeTokenIds() if token_ids is None else token_ids

    def __getattr__(self, name):
        tensors = self.__dict__.get("tensors", {})
        if name in tensors:
            return tensors[name]
        raise AttributeError(name)

    def write(self, mesh, name, host):
        """host: a host tensor (mesh-mapped) -> the device tensor `name`: allocated on the first write, then written in
        place (copy_host_to_device_tensor: no allocation and no device op, so a trace keeps reading it). Both on
        DECODE_CQ, the queue the decode trace replays on, so a write lands after the replays enqueued before it."""
        self.writes += 1
        t = self.tensors.get(name)
        if t is None:
            self.tensors[name] = ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, queue_id=DECODE_CQ)
        else:
            ttnn.copy_host_to_device_tensor(host, t, cq_id=DECODE_CQ)

    def free(self):
        for t in self.tensors.values():
            ttnn.deallocate(t)
        self.tensors = {}
        if self.owns_token_ids:
            self.token_ids.free()


def verify_set_layout(position_width, token_width, n):
    """Offsets of a verify step's n input sets in its packed row (VerifyInputs): set t's position pack (decode_pack, its
    width) at t * (position_width + token_width), then its token pack -> [(position offset, token offset)]. Both widths
    are DecodePack widths (multiples of PACK_ALIGN), so every set, and every TILE field in it, stays tile aligned."""
    assert (
        position_width % PACK_ALIGN == 0 and token_width % PACK_ALIGN == 0
    ), "pack widths must be PACK_ALIGN multiples"
    stride = position_width + token_width
    return [(t * stride, t * stride + position_width) for t in range(n)]


def pack_verify_sets(position_rows, token_rows):
    """The host row of a verify step: position_rows / token_rows, one int32 [rows, cols, 1, width] per input set
    (DecodePack.host of decode_fields / token_fields), set after set as verify_set_layout lays them out -> int32
    [rows, cols, 1, n * (position width + token width)]."""
    assert len(position_rows) == len(token_rows) > 0, "one position and one token row per input set"
    return torch.cat([x for pair in zip(position_rows, token_rows) for x in pair], dim=-1)


@dataclass(frozen=True)
class VerifyChipRowLayout:
    """The one per-chip uint32 row of a verify step's n input sets with chip rows (Qwen38FlashNextModel.verify_inputs,
    QWEN38_VERIFY_CHIP_ROWS): each value at the width it needs and each chip only what is its own or tiny.

    [ states: set t's state row (tt/decode_pack_device.py, STATE_WIDTH 32-bit integers: positions need > 16 bits) at
      t * state_width | ids: set t's token ids of the chip's mesh row (cols values, vocabulary ids need > 16 bits; a
      few bytes, so every chip of the row holds them) at ids_at(t) | n-gram: the chip's OWN user's n-gram embeddings
      of every set, PLE layer l's set t at ngram_at(l, t), embed_dim values each ]

    The n-gram embeddings are bf16 values, sent as their fp32 bit patterns (exact): the device takes them back with the
    bitcast + typecast the old token rows used, the only conversion of 16-bit halves out of a 32-bit word validated on
    the Galaxy (a uint32 -> float32 bitcast keeps the top 19 bits, decode_pack_device.state_rows_values), and one row
    of one dtype is what makes the step one write (the step's write cost is per write, not per byte: 160 -> 80 KiB per
    chip moved the write by ~0.1 ms). Every chip sends 1 / cols of the row's embeddings and the
    device gathers them along the mesh row (all_gather on the last dim: row (l, t) of the result is the row's users'
    embeddings user-major, the layout of the old token row's n-gram field). Every offset is a PACK_ALIGN multiple and
    every n-gram chunk a whole number of 64-byte pages (the all_gather moves aligned pages as they are)."""

    n: int
    cols: int
    state_width: int
    embed_dims: tuple  # ((PLE layer index, embed_dim), ...) in layer order

    def __post_init__(self):
        assert self.n >= 1 and self.cols >= 1, f"{self.n} sets, {self.cols} users per row"
        assert self.state_width % PACK_ALIGN == 0, "state rows must be PACK_ALIGN multiples"
        dims = {e for _, e in self.embed_dims}
        assert len(dims) <= 1, f"PLE layers of different embed dims {sorted(dims)}: one gathered chunk size"
        assert all(e % PACK_ALIGN == 0 for e in dims), "n-gram chunks must be PACK_ALIGN multiples"

    @property
    def ids_width(self):
        return -(-self.cols // PACK_ALIGN) * PACK_ALIGN

    @property
    def embed_dim(self):
        return self.embed_dims[0][1] if self.embed_dims else 0

    def state_at(self, t):
        return t * self.state_width

    def ids_at(self, t):
        return self.n * self.state_width + t * self.ids_width

    @property
    def ngram_start(self):
        return self.n * (self.state_width + self.ids_width)

    def ngram_at(self, layer, t):
        """Offset of PLE layer number `layer` (0-based position in embed_dims) of set t: layer-major, so a layer's n
        sets are n consecutive chunks (n consecutive rows after the gather)."""
        return self.ngram_start + (layer * self.n + t) * self.embed_dim

    @property
    def width(self):
        return self.ngram_start + len(self.embed_dims) * self.n * self.embed_dim


def fill_chip_rows(row, layout, states, tokens, ngram):
    """Host, in place: the chip rows of a verify step into row (int32 [rows, cols, 1, layout.width], a persistent
    buffer: only the value columns are written, the pad columns keep their zeros). states: int32 [rows, cols, n,
    state_width] (decode_pack_device.state_row_ints of each set); tokens: int [rows, cols, n] (user c's input t at
    [r, c, t]); ngram: {PLE layer index: bf16 [rows, users, n, E]} (users = cols: chip c gets user c's)."""
    rows, cols, n = tokens.shape
    sw, iw = layout.state_width, layout.ids_width
    assert (n, cols) == (layout.n, layout.cols), f"{n} sets of {cols} users for a layout of {layout.n} x {layout.cols}"
    assert tuple(row.shape) == (rows, cols, 1, layout.width) and row.dtype == torch.int32, "the chip-row buffer"
    flat = row[:, :, 0]
    flat[..., : n * sw] = torch.as_tensor(states, dtype=torch.int32).reshape(rows, cols, n * sw)
    ids = flat[..., layout.ids_at(0) : layout.ids_at(0) + n * iw].view(rows, cols, n, iw)
    # chip (r, c), set t: the ids of mesh row r's users (bits32: vocabulary ids are below 2^31)
    ids[..., :cols] = bits32(tokens).permute(0, 2, 1)[:, None, :, :]
    if layout.embed_dims:
        e = layout.embed_dim
        chunks = flat[..., layout.ngram_start :].view(rows, cols, len(layout.embed_dims), n, e)
        for li, (layer, _) in enumerate(layout.embed_dims):
            values = ngram[layer]
            assert values.dtype == torch.bfloat16, "n-gram embeddings are bf16"
            chunks[:, :, li] = values.float().view(torch.int32)  # bf16 values as fp32 bits: exact
    return row


def emulate_chip_rows(row, layout):
    """Host emulation of what VerifyInputs.device_sets / Qwen38FlashNextModel.verify_ngram_rows read from the chip rows
    (row: int32 [rows, cols, 1, layout.width]), op for op on the bits -> per set t: {"state": int32 [rows, cols, 1,
    state_width], "ids": int32 [rows, cols, 1, ids_width] (slices), "ngram": {PLE layer index: fp32 bit patterns int32
    [rows, cols, users, E]} (the row's all_gather on the last dim, each chip's own user's chunk at user c's place, then
    the rows of the layer's sets reshaped user-major)}."""
    rows, cols = row.shape[:2]
    out = []
    for t in range(layout.n):
        s, i = layout.state_at(t), layout.ids_at(t)
        one = {"state": row[..., s : s + layout.state_width], "ids": row[..., i : i + layout.ids_width], "ngram": {}}
        for li, (layer, e) in enumerate(layout.embed_dims):
            at = layout.ngram_at(li, t)
            own = row[:, :, 0, at : at + e]  # [rows, chips, E]: each chip's own user's chunk
            gathered = own.reshape(rows, 1, cols * e).expand(rows, cols, cols * e)  # every chip of the row
            one["ngram"][layer] = gathered.reshape(rows, cols, cols, e)
        out.append(one)
    return out


class PersistentChipRows:
    """The host side of the chip rows: one int32 buffer [rows, cols, 1, width] allocated once and filled in place every
    step (fill_chip_rows), and its host tensor. The host tensor maps chip r * cols + c to row [r, c] with a one-dim
    mapper over every chip (shard_tensor_to_mesh_mapper dim 0, row-major as the mesh's chips) on the buffer viewed as
    uint32: one shard dim and no dtype conversion, so ttnn borrows the buffer's memory and the next steps write it
    with no host-tensor construction at all. Checked once (borrowed): a sentinel written into the buffer must show in
    the host tensor; if not (another ttnn), the host tensor is made again from the buffer every step (a plain copy, no
    dtype conversion)."""

    def __init__(self, rows, cols, width):
        self.buffer = torch.zeros(rows, cols, 1, width, dtype=torch.int32)
        self.host = None
        self.borrowed = None
        self.builds = 0

    def _make(self, mesh):
        rows, cols, _, width = self.buffer.shape
        self.builds += 1
        return ttnn.from_torch(
            self.buffer.view(rows * cols, 1, 1, width).view(torch.uint32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.shard_tensor_to_mesh_mapper(mesh, 0),
        )

    def _shows(self, mesh, host):
        """Whether host reads the buffer's memory: the last value written with a sentinel shows in it."""
        flat = self.buffer.view(-1)
        saved = int(flat[-1])
        try:
            flat[-1] = 0x5A5A5A5A
            composer = ttnn.concat_mesh_to_tensor_composer(mesh, 0)
            seen = ttnn.to_torch(host, mesh_composer=composer).reshape(-1)[-1]
            return int(seen.to(torch.int64)) & 0xFFFFFFFF == 0x5A5A5A5A
        finally:
            flat[-1] = saved

    def host_tensor(self, mesh):
        """The host tensor of the buffer as it is now (no device)."""
        if self.host is None:
            self.host = self._make(mesh)
            self.borrowed = self._shows(mesh, self.host)
            return self.host
        if not self.borrowed:
            self.host = self._make(mesh)
        return self.host


class VerifyInputs:
    """The device inputs of a verify step's n input sets in one packed uint32 row per chip (pack_verify_sets): one
    host-to-device write per step where n SlotDecodeInputs take two each. sets[t] holds set t's host view (tokens,
    positions, active, width, as SlotDecodeInputs); device_sets slices each set's packed / token_packed out of the row
    on device (ttnn.slice, as DecodePack.field does), so the step unpacks every set as it unpacks a decode step's
    inputs. A traced verify step keeps one and writes every step into the same tensor (write)."""

    def __init__(self, n):
        assert n >= 1, f"{n} input sets"
        self.sets = [SlotDecodeInputs() for _ in range(n)]
        self.tensor = None
        self.token_tensor = None  # split rows (write with token_host): the token packs, one row per mesh row
        self.ngram_tensor = None  # with ngram_host: every set's bf16 n-gram embeddings, one row per mesh row
        self.ngram_width = None  # values per set in ngram_tensor (set t at t * ngram_width)
        self.layout = None  # verify_set_layout of the written row (split: positions and tokens each from 0)
        self.widths = None  # (position width, token width)
        self.split = None
        self.writes = 0
        self.chip_layout = None  # VerifyChipRowLayout of chip rows (write_chip_rows); None: the rows above
        self.chip_host = None  # PersistentChipRows: the chip rows' host buffer and host tensor

    def __len__(self):
        return len(self.sets)

    def write(self, mesh, host, position_width, token_width, token_host=None, ngram_host=None, ngram_width=None):
        """host: the packed host tensor (packed_host_tensor of pack_verify_sets) -> the device row, allocated on the
        first write and written in place after (copy_host_to_device_tensor), on DECODE_CQ as SlotDecodeInputs.write.
        token_host: split rows: host holds every set's position row only (set t at t * position_width) and token_host
        the token rows (row_host_tensor, set t at t * token_width), written into their own tensor. ngram_host (with
        token_host): the sets' n-gram embeddings as bf16 (set t at t * ngram_width), the token rows then the ids only;
        device_sets gives each set its slice as "ngram"."""
        widths = (position_width, token_width)
        split = token_host is not None
        assert self.widths in (None, widths), f"pack widths {widths}, the row was laid out for {self.widths}"
        assert self.split in (None, split), "a verify row's split is fixed by its first write"
        assert ngram_host is None or split, "a separate n-gram row needs the split token rows"
        assert (ngram_host is None) == (ngram_width is None), "an n-gram row comes with its width per set"
        fixed = self.writes == 0 or self.ngram_width == ngram_width
        assert fixed, "a verify row's n-gram row is fixed by its first write"
        self.ngram_width = ngram_width
        n = len(self.sets)
        if split:
            layout = [(t * position_width, t * token_width) for t in range(n)]
        else:
            layout = verify_set_layout(position_width, token_width, n)
        self.widths, self.layout, self.split = widths, layout, split
        self.writes += 1
        for name, value in (("tensor", host), ("token_tensor", token_host), ("ngram_tensor", ngram_host)):
            if value is None:
                continue
            if getattr(self, name) is None:
                setattr(
                    self, name, ttnn.to_device(value, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, queue_id=DECODE_CQ)
                )
            else:
                ttnn.copy_host_to_device_tensor(value, getattr(self, name), cq_id=DECODE_CQ)

    def chip_rows(self, layout, rows):
        """The persistent host buffer of chip rows of this layout (PersistentChipRows; allocated on the first call, the
        layout is then fixed) -> its int32 buffer [rows, cols, 1, layout.width], for fill_chip_rows."""
        assert self.chip_layout in (None, layout), f"chip rows {layout}, the inputs have {self.chip_layout}"
        assert self.tensor is None or self.chip_layout is not None, "a verify row's layout is fixed by its first write"
        if self.chip_host is None:
            self.chip_layout = layout
            self.chip_host = PersistentChipRows(rows, layout.cols, layout.width)
        return self.chip_host.buffer

    def write_chip_rows(self, mesh):
        """The chip rows as filled now (chip_rows' buffer) -> the device row, allocated on the first write and written
        in place after (copy_host_to_device_tensor), on DECODE_CQ as SlotDecodeInputs.write: one write per step. Both
        from the buffer's host tensor (PersistentChipRows: chip r * cols + c over every chip, borrowed): a copy gives
        the device tensor the host tensor's topology (tt_metal tensor_apis enqueue_write_tensor), so allocating from
        the same mapping keeps the device row's metadata the same in the compile, the capture and every replay."""
        assert self.chip_host is not None, "write_chip_rows before chip_rows"
        self.writes += 1
        host = self.chip_host.host_tensor(mesh)
        if self.tensor is None:
            self.tensor = ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, queue_id=DECODE_CQ)
        else:
            ttnn.copy_host_to_device_tensor(host, self.tensor, cq_id=DECODE_CQ)

    def state_at(self, t):
        """Where set t's position (state) row starts in the device row: the chip rows' state_at, else the written
        row's layout."""
        assert self.tensor is not None, "state_at before the first write"
        if self.chip_layout is not None:
            return self.chip_layout.state_at(t)
        return self.layout[t][0]

    def device_sets(self, owned, build_positions=None):
        """Device: every set as a SlotDecodeInputs whose packed / token_packed are slices of the row (new tensors, put
        in owned for the caller to free after the step) and whose host view is sets[t]'s -> [SlotDecodeInputs].
        build_positions: the row holds each set's position state instead of its position pack (the model's
        verify_device_positions, tt/decode_pack_device.py); build_positions([every set's state slice]) -> the sets'
        packs on device (one build for all of them)."""
        assert self.tensor is not None, "device_sets before the first write"
        if self.chip_layout is not None:
            return self._chip_sets(owned, build_positions)
        position_width, token_width = self.widths
        out = []
        for view, (position_at, token_at) in zip(self.sets, self.layout):
            one = SlotDecodeInputs()
            one.tokens, one.positions, one.active, one.width = view.tokens, view.positions, view.active, view.width
            one.ids_in_token_pack = True  # Qwen38FlashNextModel.verify_token_pack: the set's ids are in its token row
            token_source = self.token_tensor if self.split else self.tensor
            for name, source, at, width in (
                ("packed", self.tensor, position_at, position_width),
                ("token_packed", token_source, token_at, token_width),
            ):
                one.tensors[name] = ttnn.slice(source, (0, 0, 0, at), (1, 1, 1, at + width))
                owned.append(one.tensors[name])
            if self.ngram_tensor is not None:  # the set's bf16 n-gram embeddings (Qwen38FlashNextModel._unpack_decode)
                t = len(out)
                at = t * self.ngram_width
                one.tensors["ngram"] = ttnn.slice(self.ngram_tensor, (0, 0, 0, at), (1, 1, 1, at + self.ngram_width))
                owned.append(one.tensors["ngram"])
            out.append(one)
        if build_positions is not None:
            packs = build_positions([one.tensors["packed"] for one in out])
            for one, pack in zip(out, packs):
                one.tensors["packed"] = pack
                owned.append(pack)
        return out

    def _chip_sets(self, owned, build_positions):
        """device_sets of chip rows: set t's state row and its ids slice of the row (its packed / token_packed: the ids
        pack of Qwen38FlashNextModel.verify_id_pack, ids_in_token_pack); the n-gram embeddings are gathered once for
        every set (Qwen38FlashNextModel.verify_ngram_rows), not per set."""
        layout, out = self.chip_layout, []
        for t, view in enumerate(self.sets):
            one = SlotDecodeInputs()
            one.tokens, one.positions, one.active, one.width = view.tokens, view.positions, view.active, view.width
            one.ids_in_token_pack = True
            for name, at, width in (
                ("packed", layout.state_at(t), layout.state_width),
                ("token_packed", layout.ids_at(t), layout.ids_width),
            ):
                one.tensors[name] = ttnn.slice(self.tensor, (0, 0, 0, at), (1, 1, 1, at + width))
                owned.append(one.tensors[name])
            out.append(one)
        if build_positions is not None:
            packs = build_positions([one.tensors["packed"] for one in out])
            for one, pack in zip(out, packs):
                one.tensors["packed"] = pack
                owned.append(pack)
        return out

    def free(self):
        if self.tensor is not None:
            ttnn.deallocate(self.tensor)
            self.tensor = None
        if self.token_tensor is not None:
            ttnn.deallocate(self.token_tensor)
            self.token_tensor = None
        if self.ngram_tensor is not None:
            ttnn.deallocate(self.ngram_tensor)
            self.ngram_tensor = None
