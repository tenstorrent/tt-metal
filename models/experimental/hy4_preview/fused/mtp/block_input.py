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
R_CONST = 1.997  # the mean 1 / RMS of the final normed hidden over the recordings' 6,802 rows (std 0.32): the first
# form's scalar for every row (host control: A_1 0.863 against 0.872 with the row's own)
# the draft steps' scalars: a step's hidden is the layer's OWN output (its final_layernorm's), whose 1 / RMS is another:
# the means over the recordings' 1,012 anchors, step 1 and step 2 (host control g50d_mtp_control_const_steps: A_2 /
# A_3 1.585 / 2.171 with them, 1.575 / 2.122 with R_CONST at every step, 1.606 / 2.197 with the row's own scalar)
R_STEPS = (1.574, 1.420)
TABLE_FILE = "mtp_token_table_bf16.pt"


def token_table(parts: "Parts", embedding: torch.Tensor, cache_dir=None, chunk=4096) -> torch.Tensor:
    """T [vocab, 6144] BF16: row t = E enorm(emb[t]). Kept under ``cache_dir`` (1.48 GB)."""
    import os

    path = None if cache_dir is None else os.path.join(cache_dir, TABLE_FILE)
    if path and os.path.isfile(path):
        return torch.load(path, weights_only=False)
    rows = [parts.table_rows(embedding[i : i + chunk]).to(torch.bfloat16) for i in range(0, embedding.shape[0], chunk)]
    table = torch.cat(rows)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        torch.save(table, path)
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
        # 16 token rows (DecodeModel(rows=16)): the 16-row sets' transport, attention layer and hub ranges; IN on the
        # token table at 16 rows; the hidden half's units with [16, 32] row tiles; the gather's root writes F as two
        # 8-row payloads, each site's own rows (Transport.add_reduce(f_split=)); the post-mix on both sites.
        R = int(getattr(model, "rows", ROWS))
        wide = R != ROWS
        self.rows = R
        t_set, a_set = (st.mt16, st.a16) if wide else (st.mt, st.a)
        hub_out = st.hub_out if wide else None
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
        assert not (wide and self.sharded), "the sharded token table: 8 rows"
        self.tin = EF.EndsIn(st, table, sharded=self.sharded, **({"rows": R} if wide else {}))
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
        self.force = EF.id_tensor(mesh)
        self._forced = [None] * R
        # 3. the hidden half. Input: the chip's 6 tiles of the hub's x range; output: the hub's output range (both in
        # the arena, as the MoE's); the parameter page, the statistic tile and the status words small tensors on the hub
        from models.experimental.hy4_preview.fused.model.program import HUB_OUT

        hub = tuple(st.hub)
        tiles, tile_bytes = COLUMNS // L.TILE, 2 * L.TILE * R
        if hub_out is None:
            hub_out = HUB_OUT
        payload = PAYLOAD * (R // ROWS)
        # L1 (the model has little: with the kernel config ring 16 KB longer the draft form was 7,616 B short): ONE
        # parameter page (1,536 B), host-written once: the rows' scalar 1. The fill's and the steps' scalars are in
        # their WEIGHTS (a stream of H' times the scalar each: DRAM). No statistic buffer (a unit writes one only
        # with FIN_STAT: the address given is never written). The status words in the hub core's ARENA behind the
        # HEAD's ranges (the arena is scratch between programs; the units write their words in every launch).
        self.meta = tp.core_buffer(mesh, [hub], 2 * L.META_IN_WORDS, ttnn.uint16, width=L.META_IN_WORDS)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                L.meta_words(scale=torch.ones(R), **({"rows": R} if wide else {})).reshape(1, -1),
                dtype=ttnn.uint16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            ),
            self.meta,
        )
        self.scale = float(scale)
        self.step_scales = tuple(float(v) for v in step_scales)
        self.status_offset = -(-max(model.head.a_end, hub_out + payload) // 4096) * 4096
        self.status_bytes = 4 * P.STATUS_WORDS
        assert self.status_offset + self.status_bytes <= st.arena_bytes
        status_address = a_set.at(self.status_offset)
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
            [P.host_shard(P.unit_stream(hidden_units(parts.hidden_weights(c) * value), fmt), fmt) for c in range(chips)],
        )
        self.weights = [stream(v) for v in (self.scale,) + self.step_scales]  # the fill's, the steps'
        x_base = a_set.at(HUB_X)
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
                "out": a_set.at(hub_out),
                "stat": status_address,  # (never written: no unit has FIN_STAT)
                "meta": tp.address(self.meta),
                "status": status_address,
            },
            weights=self.weights[0],
            fidelity=fidelity,
            **({"rows": R} if wide else {}),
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
            io = [t for t in io if not any(t is w for w in self.weights)] + [weights, a_set.arena, self.meta]
            return (io, proj)

        self.proj = hidden(self.weights[0])
        self.step_projs = [hidden(w) for w in self.weights[1:]]
        self.out_address = a_set.at(hub_out)
        # 4. the gather: the transport alone (Transport.xfer_program's body, with the root's source an address: the
        # hub's own x range)
        t = t_set
        sites = [(c.x, c.y) for c in st.site.cores]
        per = len(sites) // t.parts
        targets = [sites[k * per : (k + 1) * per] for k in range(t.parts)]
        f_split = None
        if wide:  # (the units' partial is [16, 32] row tiles: the root's reduce cores write each site its 8 rows)
            a16 = st.a16
            f_split = (
                (sites, st.a.f.buffer_address()),
                ([(c.x, c.y) for c in a16.site2.cores], a16.at(a16.lay.s2_f)),
            )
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
                    defines=t.defines,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                    ),
                    compiler_include_paths=t.include_paths,
                )
            ]
            if t.topo.is_head(coord) and f_split is not None:
                t.add_reduce(desc, coord, f_split=f_split if coord == t.topo.root else None)
            elif t.topo.is_head(coord):
                t.add_reduce(desc, coord, targets, st.a.f.buffer_address())
            t.add_sender(desc, coord)
            gather[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
        self.gather = ([x for x in t.io() if x is not None] + [a_set.arena, st.a.f], gather)
        # 2. the site's post-mix alone on the root (16 rows: both sites', each on its own rows of F)
        self.post = (model.mtp_state.mlp16 if wide else model.mtp_state.mlp).post_program()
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

        a, out = (self.st.a16 if self.rows != 8 else self.st.a), {}
        for coord in self.st.topo.chips:
            raw = a.arena_bytes(a.read_arena(coord), tuple(self.st.hub), self.status_offset, self.status_bytes)
            words = [int(v) for v in np.frombuffer(raw, dtype=np.uint32)]
            try:
                self.op.check_status(words)  # (the piece's own rule: word 0 is its "ran" mark)
            except AssertionError as e:
                out[coord] = str(e)[:200]
        return out
