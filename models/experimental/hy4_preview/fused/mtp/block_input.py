# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MTP layer's block input in the form it takes on the device (goal50/draft/CHANGES.md section 3):

    x = eh_proj(cat(enorm(emb[t]), hnorm(h))) = T[t] + r (h H'^T)
    T[t] = E enorm(emb[t])        a table row of the token (BF16; what the model's IN kernel reads by id)
    H'   = H diag(hnorm.weight)   the hidden half with the norm's weight folded in, eh_proj = (E | H)
    r    = rsqrt(mean(h^2) + eps) the row's scalar

h is the verify pass's final normed hidden: the x the HEAD broadcast to every chip's MoE hub. A chip takes its 1/32
of the INPUT columns of it (192 columns: 6 row tiles of its hub's x) and computes their contribution to all 6,144
output columns, as the attention's o_proj units do for their heads: 48 units of fused/projections, K = 6 tiles, 4
output tiles each, the per-row scalar applied in the unit's finishing from the hub's parameter page. The 32 chips'
partials [8, 6144] sum to r (h H'^T). (Split by input, every tile of a chip's output buffer is written in every pass,
so the buffer can be the MoE hub's own output range of the arena: the model has no L1 left for a buffer of its
own: 18 KB between its L1 tensors and its largest program's buffers.)

Built here: the host forms (``table_rows``, ``hidden_weights``, ``host_x``) and ``hidden_program``: the chip's share
as a stand-alone program of fused/projections (rung 1: one chip, x and the scalars from the host). Not built: the
table on the device (the IN kernel on it), the 32 chips' programs in one launch with the hub's x as their input
buffer, the gather of the 32 shares to the root (the MLP half's transport), the scalars from the device.
"""

from __future__ import annotations

import os

import torch

from models.experimental.hy4_preview.fused.mtp import weights as W
from models.experimental.hy4_preview.reference.attention import rms_norm

HIDDEN = 6144
CHIPS = 32
COLUMNS = HIDDEN // CHIPS  # 192 input columns a chip: 6 tiles
EPS = 1e-5
UNIT_CT = 4  # output tiles a unit (a Float32 DEST holds four)


class Parts:
    """The layer's four own tensors, split as the device takes them."""

    def __init__(self):
        norms = W.norms()
        (eh,) = W.tensors(["eh_proj.weight"])
        self.enorm, self.hnorm = norms["enorm"].float(), norms["hnorm"].float()
        self.E, self.H = eh[:, :HIDDEN].float(), eh[:, HIDDEN:].float()
        self.Hf = self.H * self.hnorm  # H' [out, in]

    def table_rows(self, embeddings: torch.Tensor) -> torch.Tensor:
        """T rows of tokens whose embedding rows are given [R, 6144] (a row at position 0: pass zeros)."""
        return torch.nn.functional.linear(rms_norm(embeddings.float(), self.enorm, EPS), self.E)

    def hidden_weights(self, chip: int) -> torch.Tensor:
        """The chip's right operand [192, 6144]: the rows of H'^T of its input columns."""
        return self.Hf[:, chip * COLUMNS : (chip + 1) * COLUMNS].t().contiguous()

    @staticmethod
    def scale(hidden: torch.Tensor) -> torch.Tensor:
        """r [R]: the rows' 1 / RMS."""
        return torch.rsqrt(hidden.float().pow(2).mean(-1) + EPS)

    def host_x(self, hidden, embeddings, scale=None) -> torch.Tensor:
        """x [R, 6144] in the device's form: the table row and the hidden half as BF16 values, added in fp32."""
        bf16 = lambda v: v.to(torch.bfloat16).float()
        r = self.scale(hidden) if scale is None else torch.as_tensor(scale).float()
        return bf16(self.table_rows(embeddings)) + bf16(r[:, None] * (hidden.float() @ self.Hf.t()))


def hidden_units(weights: torch.Tensor):
    """The chip's share as units of fused/projections: K = 6 tiles (its columns of the row), UNIT_CT output tiles
    each, the row's scalar in the finishing (FIN_SCALE: the hub's parameter page)."""
    from models.experimental.hy4_preview.fused.projections import layout as L
    from models.experimental.hy4_preview.fused.projections import program as P

    assert tuple(weights.shape) == (COLUMNS, HIDDEN)
    return [
        P.Unit(f"h{n}", weights[:, L.TILE * n : L.TILE * (n + UNIT_CT)], UNIT_CT, fin=L.FIN_SCALE, out_tile=n)
        for n in range(0, HIDDEN // L.TILE, UNIT_CT)
    ]


def hidden_program(device, weights: torch.Tensor, fmt="bfp8", terms=1, **kw):
    """The stand-alone program of one chip's share: input buffer the chip's columns of h [8, 192] (6 row tiles),
    parameter page the rows' scalars, output buffer the partial [8, 6144]. ``set_x``, ``set_params(scale=r)``,
    ``()``, ``read()``."""
    from models.experimental.hy4_preview.fused.projections import layout as L
    from models.experimental.hy4_preview.fused.projections import program as P

    return P.ProjProgram(
        device, hidden_units(weights), x_tiles=COLUMNS // L.TILE, out_tiles=HIDDEN // L.TILE, fmt=fmt, terms=terms, **kw
    )


# ---------------------------------------------------------------------------------------------------------------
# The block input on the device: four programs behind the verify pass's HEAD, every kernel an existing one
# ---------------------------------------------------------------------------------------------------------------
R_CONST = float(os.environ.get("HY4_MTP_R_CONST", "1.997"))  # the mean 1 / RMS of the final normed hidden over the
# recordings' 6,802 rows (std 0.32): the first form's scalar for every row (host control: A_1 0.863 against 0.872 with
# the row's own). HY4_MTP_R_CONST: another trunk's (tests: 1.416 behind the 6-layer one, host_reference --prompt-rows 6)
# the draft steps' scalars: a step's hidden is the layer's OWN output (its final_layernorm's), whose 1 / RMS is another:
# the means over the recordings' 1,012 anchors, step 1 and step 2 (host control g50d_mtp_control_const_steps: A_2 /
# A_3 1.585 / 2.171 with them, 1.575 / 2.122 with R_CONST at every step, 1.606 / 2.197 with the row's own scalar)
R_STEPS = (1.574, 1.420)
# The token table's file under the cache directory: {"stamp": table_stamp(...), "table": T}, plain values and one
# tensor (read with weights_only=True). Format 1 was the bare tensor in mtp_token_table_bf16.pt, with nothing that
# said which checkpoint it was made from: such a file is not read (the table is made again under this name).
TABLE_FILE = "mtp_token_table_bf16.v2.pt"
TABLE_FORMAT = 2
EMBEDDING = "model.embed_tokens.weight"
STAMP_ROWS = 64  # embedding rows at the start, the middle and the end that the stamp's hash is taken over


def _sha(*tensors) -> str:
    """A hash of BF16 tensors' shapes and values."""
    import hashlib

    h = hashlib.sha256()
    for t in tensors:
        t = t.detach().to(torch.bfloat16).contiguous()
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.int16).numpy().tobytes())
    return h.hexdigest()[:32]


def _sample(vocab: int) -> list:
    """The row ranges [a, b) of the embedding that the stamp's hash is taken over."""
    n = min(STAMP_ROWS, vocab)
    return sorted({(a, a + n) for a in (0, max(0, vocab // 2 - n // 2), vocab - n)})


def table_stamp(parts: "Parts", embedding: torch.Tensor = None) -> dict:
    """What a token table is the table OF, as plain values: T = E enorm(emb) is a function of the checkpoint's token
    embedding and of the MTP layer's enorm and E, and of nothing else (the scalar r, R_CONST, belongs to the hidden
    half and is not in the table). The embedding is named by its shape and a hash of STAMP_ROWS rows at its start,
    middle and end (read from the checkpoint's file by slice when ``embedding`` is not handed in: a few MB of a
    1.5 GB tensor), enorm and E by a hash of all of their values (they are in ``parts``). The checkpoint's path,
    the file's name and its size are written down for the reader and are not compared (the same checkpoint at
    another path makes the same table)."""
    import json
    from pathlib import Path

    stamp = {"format": TABLE_FORMAT, "width": int(parts.E.shape[0]), "dtype": "bfloat16", "eps": EPS}
    if embedding is None:
        import safetensors

        root = os.environ.get("HY4_HF_MODEL")
        assert root, "the token table's stamp is taken from the checkpoint: set HY4_HF_MODEL"
        name = json.loads((Path(root) / "model.safetensors.index.json").read_text())["weight_map"][EMBEDDING]
        with safetensors.safe_open(str(Path(root) / name), framework="pt") as f:
            rows = f.get_slice(EMBEDDING)
            vocab, width = (int(v) for v in rows.get_shape())
            sample = [rows[a:b] for a, b in _sample(vocab)]
    else:
        vocab, width = (int(v) for v in embedding.shape)
        sample = [embedding[a:b] for a, b in _sample(vocab)]
    assert width == int(parts.E.shape[1]), (width, tuple(parts.E.shape))
    # (the checkpoint is BF16: the hash is over the BF16 values whether the rows come as BF16 or already as fp32)
    stamp["vocab"] = vocab
    stamp["embedding"] = _sha(*sample)
    stamp["layer"] = _sha(parts.enorm, parts.E)
    return stamp


def table_source() -> dict:
    """Where the checkpoint's embedding is read from (for the log and the file; never compared)."""
    import json
    from pathlib import Path

    root = os.environ.get("HY4_HF_MODEL")
    if not root or not (Path(root) / "model.safetensors.index.json").is_file():
        return {"checkpoint": root}
    name = json.loads((Path(root) / "model.safetensors.index.json").read_text())["weight_map"][EMBEDDING]
    return {"checkpoint": root, "file": name, "bytes": (Path(root) / name).stat().st_size}


def _read_table(path, want):
    """(table, None) when the file at ``path`` is a table with the stamp ``want``; else (None, why not)."""
    try:
        kept = torch.load(path, weights_only=True)
    except Exception as e:  # (a file of another kind, or cut short: it is not this table)
        return None, f"it does not load as a table file ({type(e).__name__}: {str(e)[:120]})"
    if not isinstance(kept, dict) or not isinstance(kept.get("stamp"), dict) or "table" not in kept:
        return None, "it carries no stamp"
    have, table = kept["stamp"], kept["table"]
    diff = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
    if diff:
        return None, f"its stamp names another table (kept, wanted): {diff}"
    shape = (want["vocab"], want["width"])
    if not isinstance(table, torch.Tensor) or tuple(table.shape) != shape or table.dtype != torch.bfloat16:
        return None, f"its tensor is not {list(shape)} BF16"
    return table, None


def token_table(parts: "Parts", embedding: torch.Tensor = None, cache_dir=None, chunk=4096) -> torch.Tensor:
    """T [vocab, 6144] BF16: row t = E enorm(emb[t]). Kept under ``cache_dir`` (1.48 GB) with its stamp
    (``table_stamp``); a kept file is used only when its stamp is the one of this checkpoint and this layer, and is
    made again (and written over) when it is not, with the reason in the log. ``embedding``: the checkpoint's
    token embedding [vocab, 6144] when the caller has it; None: read from $HY4_HF_MODEL when the table has to be
    made (and by slice for the stamp)."""
    import time

    from loguru import logger

    path = None if cache_dir is None else os.path.join(cache_dir, TABLE_FILE)
    want = table_stamp(parts, embedding)
    why = "no directory to keep it in"
    if path:
        why = "there is no such file"
        if os.path.isfile(path):
            table, why = _read_table(path, want)
            if table is not None:
                logger.info(
                    f"HY4_MTP token table: loaded from {path} ([{want['vocab']}, {want['width']}] BF16; stamp: embedding "
                    f"{want['embedding']}, layer {want['layer']})"
                )
                return table
    t0 = time.perf_counter()
    if embedding is None:
        from models.experimental.hy4_preview.fused.projections import prepare as PP

        embedding = PP.checkpoint_tensors([EMBEDDING])[0]
    rows = [parts.table_rows(embedding[i : i + chunk]).to(torch.bfloat16) for i in range(0, embedding.shape[0], chunk)]
    table = torch.cat(rows)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"  # (written beside it and renamed: a reader never sees half a file)
        torch.save({"stamp": want, "source": table_source(), "table": table}, tmp)
        os.replace(tmp, path)
    logger.info(
        f"HY4_MTP token table: made from the checkpoint {table_source()} in {time.perf_counter() - t0:.0f} s "
        f"([{want['vocab']}, {want['width']}] BF16; stamp: embedding {want['embedding']}, layer {want['layer']}); "
        + (f"kept at {path}; the file was not used before because {why}" if path else f"not kept: {why}")
    )
    return table


class DeviceBlockInput:
    """The MTP layer's block input computed on the device right behind a verify pass's HEAD (fused/model
    DecodeModel(mtp=True).set_draft_input(this)). ``launch(ids_out)`` queues four programs:

      1. IN on the token table   the model's IN kernel (ends_fused.EndsIn) on T with the HEAD's ids as ids (a row
                                 whose next token is forced takes it from ``set_forced``): F = T[token], the streams
                                 zero, the coefficient page "post = 1 on stream 0"
      2. the post-mix            the site alone on the root (MlpLayer.post_program's form): stream 0 = T[token]
      3. the hidden half         on every chip a fused/projections program of 48 units whose input buffer IS the
                                 chip's 6 tiles of the hub's x range, where the HEAD's broadcast left the rows'
                                 final normed hidden; they write the chip's partial [8, 6144] into the hub's
                                 output range (the units' scalar from the parameter page: one constant today)
      4. the gather              the MLP half's transport alone (layer_common xfer_hub.cpp: the root's x broadcast
                                 again, which changes nothing, then every chip's partial summed to the root): F =
                                 r (h H'^T) on the root's site cores
    The MTP layer's P1 with post=True then adds F: stream 0 = T[token] + r (h H'^T), the block input.
    No kernel of its own.

    A DRAFT STEP's block input is the same four programs behind the draft head (``launch_step(i, ids)``): the ids
    the draft head before it wrote, no forced tokens, the hub's x what that head broadcast (the layer's own
    output), and the step's own scalar (``step_scales``: a parameter page a step, R_STEPS)."""

    def __init__(
        self,
        model,
        parts: Parts,
        table: torch.Tensor,
        fmt="bfp8",
        scale=R_CONST,
        fidelity="recommended",
        step_scales=R_STEPS,
        sharded=None,
    ):
        import ttnn
        from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout
        from models.experimental.hy4_preview.fused.layer_common import transport as tp
        from models.experimental.hy4_preview.fused.model import ends_fused as EF
        from models.experimental.hy4_preview.fused.model.program import HUB_X, PAYLOAD, ROWS
        from models.experimental.hy4_preview.fused.projections import layout as L
        from models.experimental.hy4_preview.fused.projections import program as P

        self.model, st, mesh = model, model.st, model.mesh
        self.st, self.mesh = st, mesh
        assert model.mtp and st.alias_hub and st.mt is not None
        chips = mesh.get_num_devices()
        assert chips == CHIPS and tuple(table.shape) == (model.vocab, HIDDEN)
        # 1. the token table through the model's IN kernel
        # sharded (None: as the model's embedding table, DecodeModel(shard_tables=)): the token table held once on the
        # mesh, chip c the rows of its 1/32 of the vocabulary (EndsIn(sharded=True): a launch is then two programs,
        # the gather through the MLP transport and the root's spread). What the gather writes besides F is scratch
        # here too: the MoE hub's OUTPUT range (the hidden half writes it whole behind tin), the transport's staging
        # and landings (the gather below uses them behind tin), the root's xn rows (the site's norm output: nothing
        # of the block input reads it); the hub's x range, which the hidden half reads, is not written.
        self.sharded = bool(getattr(model.ein, "sharded", False)) if sharded is None else bool(sharded)
        self.tin = EF.EndsIn(st, table, sharded=self.sharded)
        site = st.site
        post = torch.zeros(ROWS, 4)
        post[:, 0] = 1.0
        coef = ihc_layout.coef_to_page(torch.zeros(ROWS, 4), post, site.lanes)
        consts = torch.cat([torch.zeros(32, 32 * site.px), coef], dim=1)
        ttnn.deallocate(self.tin.consts)
        self.tin.consts = ttnn.from_torch(
            consts.reshape(1, 1, 32, -1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # (a model built with HY4_DM_PACK: the forced ids are a slot of its pack of host-written pages)
        wpack = getattr(model, "wpack", None)
        self.force = EF.id_tensor(mesh) if wpack is None else wpack.view(4)
        self._forced = [None] * ROWS
        # 3. the hidden half. Input: the chip's 6 tiles of the hub's x range; output: the hub's output range (both in
        # the arena, as the MoE's); the parameter page, the statistic tile and the status words small tensors on the hub
        from models.experimental.hy4_preview.fused.model.program import HUB_OUT

        hub = tuple(st.hub)
        tiles, tile_bytes = COLUMNS // L.TILE, 2 * L.TILE * ROWS
        # L1 (the model has little: with the kernel config ring 16 KB longer the draft form was 7,616 B short): ONE
        # parameter page (1,536 B), host-written once: the rows' scalar 1. The fill's and the steps' scalars are in
        # their WEIGHTS (a stream of H' times the scalar each: DRAM). No statistic buffer (a unit writes one only
        # with FIN_STAT: the address given is never written). The status words in the hub core's ARENA behind the
        # HEAD's ranges (the arena is scratch between programs; the units write their words in every launch).
        self.meta = tp.core_buffer(mesh, [hub], 2 * L.META_IN_WORDS, ttnn.uint16, width=L.META_IN_WORDS)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                L.meta_words(scale=torch.ones(ROWS)).reshape(1, -1),
                dtype=ttnn.uint16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            ),
            self.meta,
        )
        self.scale = float(scale)
        self.step_scales = tuple(float(v) for v in step_scales)
        self.status_offset = -(-max(model.head.a_end, HUB_OUT + PAYLOAD) // 4096) * 4096
        self.status_bytes = 4 * P.STATUS_WORDS
        assert self.status_offset + self.status_bytes <= st.arena_bytes
        status_address = st.a.at(self.status_offset)
        grid = mesh.compute_with_storage_grid_size()
        units = hidden_units(parts.hidden_weights(0))
        # the units' cores: the grid's cores column by column from the far side of the hub's column (any cores do: the
        # program holds nothing else)
        order = sorted(
            ((x, y) for x in range(grid.x) for y in range(grid.y) if (x, y) != hub),
            key=lambda c: (-abs(c[0] - hub[0]), c[0], c[1]),
        )
        cores = order[: len(units)]
        stream = lambda value: P.mesh_stream(
            mesh,
            [
                P.host_shard(P.unit_stream(hidden_units(parts.hidden_weights(c) * value), fmt), fmt)
                for c in range(chips)
            ],
        )
        self.weights = [stream(v) for v in (self.scale,) + self.step_scales]  # the fill's, the steps'
        x_base = st.a.at(HUB_X)
        self.op = P.ProjProgram(
            mesh,
            units,
            x_tiles=tiles,
            out_tiles=HIDDEN // L.TILE,
            fmt=fmt,
            cores=cores,
            hub=hub,
            hub_buffers={
                "x": x_base,
                "out": st.a.at(HUB_OUT),
                "stat": status_address,  # (never written: no unit has FIN_STAT)
                "meta": tp.address(self.meta),
                "status": status_address,
            },
            weights=self.weights[0],
            fidelity=fidelity,
        )
        rows, cols = tuple(mesh.shape)

        def hidden(weights):  # the 32 chips' programs on the stream ``weights``
            proj = ttnn.MeshProgramDescriptor()
            io = None
            self.op.weights = weights
            for c in range(chips):  # the chip's columns of h: tiles 6 c .. 6 c + 5 of the hub's x range
                self.op.hub_addr["x"] = x_base + c * tiles * tile_bytes
                desc, io = self.op.descriptor()
                coord = ttnn.MeshCoordinate(c // cols, c % cols)
                proj[ttnn.MeshCoordinateRange(coord, coord)] = desc
            io = [t for t in io if not any(t is w for w in self.weights)] + [weights, st.a.arena, self.meta]
            return (io, proj)

        self.proj = hidden(self.weights[0])
        self.step_projs = [hidden(w) for w in self.weights[1:]]
        self.out_address = st.a.at(HUB_OUT)
        # 4. the gather: the transport alone (Transport.xfer_program's body, with the root's source an address: the
        # hub's own x range)
        # (HY4_TAIL_GATHER=1, off by default: the gather without the root's second broadcast of x, which rewrites every
        # hub's x with what the HEAD left there: the root has no sender in it and no hub waits; bit-equal)
        import os

        no_x = os.environ.get("HY4_TAIL_GATHER") == "1"
        t = st.mt
        sites = [(c.x, c.y) for c in st.site.cores]
        per = len(sites) // t.parts
        targets = [sites[k * per : (k + 1) * per] for k in range(t.parts)]
        gather = ttnn.MeshProgramDescriptor()
        hx, hy = t.hub_core
        for coord in t.topo.chips:
            desc = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
            rt = ttnn.RuntimeArgs()
            rt[hx][hy] = (
                [int(coord == t.topo.root), t.x_address, t.payload_bytes]
                + t.x_source_args()
                + [self.out_address]
                + t.feed_args(coord)
            )
            desc.kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=str(tp.KERNEL_DIR / "xfer_hub.cpp"),
                    core_ranges=tp.core_set([t.hub_core]),
                    compile_time_args=[],
                    runtime_args=rt,
                    defines=t.defines + ([("HY4L_XFER_NO_X", "1")] if no_x else []),
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                    ),
                    compiler_include_paths=t.include_paths,
                )
            ]
            if t.topo.is_head(coord):
                t.add_reduce(desc, coord, targets, st.a.f.buffer_address())
            if not (no_x and coord == t.topo.root):  # (the root's only op is the broadcast)
                t.add_sender(desc, coord)
            gather[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
        self.gather = ([x for x in t.io() if x is not None] + [st.a.arena, st.a.f], gather)
        # 2. the site's post-mix alone on the root
        self.post = model.mtp_state.mlp.post_program()
        ttnn.synchronize_device(mesh)

    def set_forced(self, tokens) -> None:
        """tokens[r]: the token row r's fill takes instead of the HEAD's id (a forced next token), or None. A host
        write only when the set changes."""
        from models.experimental.hy4_preview.fused.model import ends_fused as EF

        tokens = [None if t is None else int(t) for t in tokens]
        if tokens != self._forced:
            EF.write_ids(self.force, tokens, forced=True, vocab=self.model.vocab)
            self._forced = tokens

    def launch(self, ids) -> None:
        """Queue the four programs. ids: the id tensor the verify pass's HEAD wrote."""
        from models.experimental.hy4_preview.fused.model.program import Stack

        self.tin.launch(ids, self.force)
        Stack.launch([("post", *self.post), ("hidden", *self.proj), ("gather", *self.gather)])

    def launch_step(self, i: int, ids, step=None) -> None:
        """Queue draft step ``i``'s (0: the first step behind the fill) four programs. ids: the id tensor the
        draft head before it wrote. step: the draft step's StepInputs (ends_fused.py): its kernel then runs on every
        chip in the IN program and makes the step's positions and RoPE tiles from the step's page."""
        from models.experimental.hy4_preview.fused.model.program import Stack

        self.tin.launch(ids, step=step)
        Stack.launch([("post", *self.post), ("hidden", *self.step_projs[i]), ("gather", *self.gather)])

    def read_status(self) -> dict:
        """What is not at rest behind a pass: the units' status words of every chip (empty: at rest). The words are
        in the hub core's arena: a host read of every chip's arena (tests; not for a serving loop)."""
        import numpy as np

        a, out = self.st.a, {}
        for coord in self.st.topo.chips:
            raw = a.arena_bytes(a.read_arena(coord), tuple(self.st.hub), self.status_offset, self.status_bytes)
            words = [int(v) for v in np.frombuffer(raw, dtype=np.uint32)]
            try:
                self.op.check_status(words)  # (the piece's own rule: word 0 is its "ran" mark)
            except AssertionError as e:
                out[coord] = str(e)[:200]
        return out
