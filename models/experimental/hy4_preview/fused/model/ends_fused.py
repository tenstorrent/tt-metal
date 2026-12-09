# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The ends of a decode step as programs of this piece (PLAN.md section 46), in place of the ttnn modules of ends.py:

    EndsIn    (root chip only, before layer 0's P1) token ids -> their embedding rows as the iHC site's F tensor, the
              streams zeroed, the coefficient page "post = 1": P1(post=True) of layer 0 then leaves the 4 streams
              equal to the embedding row. kernels/ends_in.cpp on the root's site cores; data movement only.
              rows=16 (a Stack(rows16=True)): the same on both sites of the root, rows 0..7 on the first, rows
              8..15 on the second (the 16-row layout's second site, its F rows the 16-row MLP program's).

Token ids live in DRAM (L1 does not survive a prefill pass): 16 uint32 per tensor, words 0..7 the 8 rows. A launch
names the tensor it reads (``ids``) and a second one of forced ids (``force``: word r = id | 1 << 31 takes row r's
token from the host instead of the fed-back one; 0: not forced).

    StepInputs  (every chip, in the IN program: EndsIn.program(step=)) the rows' positions, the scan's contexts and
              the RoPE tiles of the pass, made on the chip from one DRAM page it keeps and advances itself and a
              RoPE table in DRAM: what AttnLayer.set_positions, AttnLayer.set_rope and Scan.set_contexts wrote from
              the host before every pass. kernels/step_in.cpp on the query hub core; data movement only.
    StepFeed  the host's side of a pass that takes its ids from the HEAD of the pass before and its positions from
              the chips' pages: what is written when (nothing in a free-running pass).
"""

from __future__ import annotations

from pathlib import Path

import torch

import ttnn
from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout
from models.experimental.hy4_preview.fused.layer_common import transport as tp

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
ROWS = 8
PIECE = 32  # bytes: 16 BF16 values, one face-row half of an [8, 32] row tile
PAGE = 4096  # an fp32 page of the site
ID_WORDS = 16  # a 64-byte page
_DRAM_BANKS = 8  # an interleaved DRAM tensor's page p is in bank p % 8 (NUM_DRAM_BANKS; moe/layout.py BANKS)
FORCED = 1 << 31
CB_SCRATCH = 0


def id_tensor(mesh_device, ids=None):
    """A DRAM tensor of 16 uint32 on every chip (the root's is the one that is used): words 0..7 the rows' ids."""
    t = ttnn.from_torch(
        torch.zeros(1, ID_WORDS, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    if ids is not None:
        write_ids(t, ids)
    return t


class PageView:
    """A page of a Pack that the kernels take for page 0 of a tensor of its own: ``buffer_address()`` is the address
    they are given; ``tensor`` is the pack's tensor (the program's io tensor, the TensorAccessorArgs' tensor)."""

    def __init__(self, pack, slot):
        self.pack, self.slot, self.tensor = pack, int(slot), pack.tensor

    def buffer_address(self, chip=None) -> int:
        return self.pack.address(self.slot, chip)


def real(t):
    """The ttnn tensor behind an id / page tensor or a PageView of one."""
    return t.tensor if isinstance(t, PageView) else t


class Pack:
    """SEVERAL small pages the host writes (or reads) per pass as ONE DRAM tensor, so that a pass costs one host
    write and one host read where it cost one a page (a write of a page to the 32 chips is 0.15 ms back to back and
    0.4 to 0.9 ms in a serving loop; serve/tests/test_host_calls.py).

    The kernels are not changed: every one of them addresses its page as page 0 of an interleaved DRAM tensor whose
    address is a runtime argument, i.e. bank 0 at that address (kernels/step_in.cpp dram_page; TensorAccessor(args,
    address, bytes).get_noc_addr(0) in embed_hub.cpp, ends_in.cpp, head_hub.cpp). Page ``BANKS x slot`` of the
    pack's tensor lies in bank 0 at the tensor's address + slot x the page's bytes: that address is what a
    PageView gives. The pack has ``BANKS x (slots - 1) + 1`` pages; those between the slots are never read.

    Host side: a slot's content is ``content[slot]()`` (its owner's CURRENT view of the page: the step pages are
    advanced by the chips, and their owners count that), ``touch()`` says a slot changed, ``flush()`` writes the
    whole tensor once if anything was touched (queued behind what the device runs, like every host write)."""

    def __init__(self, mesh_device, slots: int, page_words: int):
        self.mesh, self.slots, self.page_words = mesh_device, int(slots), int(page_words)
        self.page_bytes = 4 * self.page_words
        assert self.page_bytes % 64 == 0, "DRAM reads and writes on whole 64-byte words"
        self.pages = _DRAM_BANKS * (self.slots - 1) + 1
        self.tensor = ttnn.from_torch(
            torch.zeros(1, 1, self.pages, self.page_words, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.content = {}  # slot -> a function that returns the slot's words now (up to page_words ints)
        self.dirty = False
        self.writes = self.reads = 0
        self._dev = None  # the chips' device tensors (kept: 32 objects are not made a call)
        self._mapper = None

    def view(self, slot: int) -> PageView:
        assert 0 <= slot < self.slots
        return PageView(self, slot)

    def _devs(self):
        if self._dev is None:
            self._dev = ttnn.get_device_tensors(self.tensor)
        return self._dev

    def address(self, slot: int, chip=None) -> int:
        base = self.tensor.buffer_address() if chip is None else self._devs()[chip].buffer_address()
        return base + slot * self.page_bytes

    def touch(self) -> None:
        self.dirty = True

    def image(self) -> list:
        """The tensor as the host would write it now: ``pages`` lists of ``page_words`` ints below 2**32 (plain
        lists: a tensor filled word by word costs more than the write)."""
        blank = [0] * self.page_words
        out = [blank] * self.pages
        for slot, fn in self.content.items():
            w = fn()
            if w is not None:
                w = [int(v) & 0xFFFFFFFF for v in (w.flatten().tolist() if hasattr(w, "flatten") else w)]
                out[_DRAM_BANKS * slot] = w + [0] * (self.page_words - len(w))
        return out

    def words(self) -> torch.Tensor:
        """``image`` as [pages, page_words] int64."""
        return torch.tensor(self.image(), dtype=torch.int64)

    def flush(self) -> bool:
        """ONE host write of every slot to every chip, if a slot was touched. True: written."""
        if not self.dirty:
            return False
        import numpy as np

        host = torch.from_numpy(np.array(self.image(), dtype=np.uint32).view(np.int32)).reshape(
            1, 1, self.pages, self.page_words
        )
        if self._mapper is None:
            self._mapper = ttnn.ReplicateTensorToMesh(self.mesh)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._mapper),
            self.tensor,
        )
        self.dirty = False
        self.writes += 1
        return True

    def read(self, chip=0) -> torch.Tensor:
        """ONE host read of a chip's tensor: [pages, page_words] int64 (slot s is row BANKS x s)."""
        self.reads += 1
        return (ttnn.to_torch(self._devs()[chip]).to(torch.int64) & 0xFFFFFFFF).reshape(self.pages, self.page_words)

    def read_slot(self, slot: int, chip=0, n=None):
        row = self.read(chip)[_DRAM_BANKS * slot]
        return [int(v) for v in (row if n is None else row[:n])]


def id_words(ids, forced=False, vocab=None) -> torch.Tensor:
    """The 16 words of an id page (write_ids' content)."""
    words = torch.zeros(ID_WORDS, dtype=torch.int64)
    for r, v in enumerate(ids):
        if v is not None:
            assert 0 <= int(v) < FORCED and (
                vocab is None or int(v) < vocab
            ), f"row {r}: token id {v} outside the vocabulary of {vocab}"
            words[r] = int(v) | (FORCED if forced else 0)
    return words


def write_ids(tensor, ids, forced=False, vocab=None):
    """ids: up to 8 ints (None: leave the word 0). forced: mark every given id as a forced one. vocab: the table's
    size: every id is asserted inside it before the write (EndsIn.write_ids passes it: the kernel's clamp of an id
    outside the table is then reached only by a corrupted tensor)."""
    if isinstance(tensor, PageView):  # (a slot of a Pack: the pack's next flush writes it, with the pass's other pages)
        held = [0] * ID_WORDS
        for r, v in enumerate(ids):
            if v is not None:
                assert 0 <= int(v) < FORCED and (
                    vocab is None or int(v) < vocab
                ), f"row {r}: token id {v} outside the vocabulary of {vocab}"
                held[r] = int(v) | (FORCED if forced else 0)
        tensor.pack.content[tensor.slot] = lambda: held
        tensor.pack.touch()
        return
    words = id_words(ids, forced, vocab).reshape(1, ID_WORDS)
    words = torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(words, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), tensor)


def read_ids(tensor, chip=0, rows=ROWS):
    if isinstance(tensor, PageView):
        return tensor.pack.read_slot(tensor.slot, chip, rows)
    words = ttnn.to_torch(ttnn.get_device_tensors(tensor)[chip]).to(torch.int64).flatten() & 0xFFFFFFFF
    return [int(v) for v in words[:rows]]


def _address(t) -> int:
    """The L1 address of a site tensor on a site core: a tensor's, or a View's (a range of another tensor)."""
    return t.tensor.buffer_address() + t.offset if hasattr(t, "offset") else t.buffer_address()


class EndsIn:
    """``stack``: the Stack whose site this writes (its F, streams and coefficient page). ``table``: the embedding
    table [vocab, hidden], BF16 values (a torch tensor; any float dtype), or a device tensor made by ``table_tensor``.
    ``rows``: 8, or 16 on a Stack(rows16=True) with a MoE layer (the 16-row sets' two sites).
    """

    def __init__(self, stack, table, rows=ROWS, sharded=None):
        """sharded (8 rows, a torch table whose rows divide by the chips; None: HY4_IN_SHARDED=1 and such a table of
        at least 4,096 rows): the table held ONCE on the mesh, chip c the rows of tokens [c V / chips, (c + 1) V /
        chips) (46 MB a chip for the checkpoint's 120,832 x 6,144 in place of 1,485 MB). A launch is then TWO
        programs (``programs``): the gather on every chip (kernels/embed_hub.cpp: the pass's ids from the root to
        every chip, each chip's rows or zeros summed to the root by the Stack's MLP transport, the rows' halves
        into the site cores' xn shards) and the root's spread of them into F (kernels/ends_in.cpp HY4_IN_LOCAL).
        What a launch writes besides F, the streams and the coefficient page: the MLP transport's staging and
        landings, the MoE hub's output range of the arena on every chip (the partial) and the root's xn rows: all
        scratch between a step's programs."""
        self.st, self.mesh = stack, stack.mesh
        site = stack.site
        self.site = site
        self.rows = int(rows)
        assert self.rows in (ROWS, 2 * ROWS)
        if self.rows != ROWS:
            assert stack.rows16 and stack.mlp16 is not None, "16 rows: a Stack(rows16=True) with a MoE layer"
            site2 = stack.a16.site2
            assert (site2.K, site2.C, site2.px, site2.lanes) == (site.K, site.C, site.px, site.lanes)
        K, C = site.K, site.C
        assert K % 2 == 0 and (K // 2) % ROWS == 0, f"{K} site cores: each half must hold the 8 token rows"
        self.tiles = C // 32 // K  # 32-column tiles of an F shard
        self.shard = self.tiles * 2 * ROWS * PIECE  # bytes of a core's F shard
        self.half = K // 2
        self.slice = self.half * self.tiles * 2 * PIECE  # bytes of a token's row one core moves
        self.row_bytes = 2 * C
        assert self.slice * 2 == self.row_bytes
        chips = self.mesh.get_num_devices()
        can_shard = (
            self.rows == ROWS
            and not isinstance(table, ttnn.Tensor)
            and int(table.shape[0]) % chips == 0
            and not stack.parse_only
        )
        if sharded is None:
            import os

            sharded = os.environ.get("HY4_IN_SHARDED", "0") == "1" and can_shard and int(table.shape[0]) >= 4096
        self.sharded = bool(sharded)
        assert not self.sharded or can_shard, "sharded: 8 rows, a torch table whose rows divide by the chips"
        self.vocab = int(table.shape[0])
        if self.sharded:
            self.per_chip = self.vocab // chips
            self.table = self.table_shards(self.mesh, table)
            assert (
                stack.mt is not None and stack.alias_hub
            ), "sharded: the Stack's MLP transport and hub ranges (a layer first)"
            assert stack.mt.parts == ROWS, "sharded: a part of the reduce's payload is one token row (8 reduce cores)"
            assert stack.mt.payload_bytes == ROWS * self.row_bytes and site.px * PAGE >= self.row_bytes
        else:
            self.table = table if isinstance(table, ttnn.Tensor) else self.table_tensor(self.mesh, table)
        assert int(self.table.shape[1]) == C
        # the constants: X_PAGES zero pages, then the coefficient page with post = 1 for every row and stream
        coef = ihc_layout.coef_to_page(torch.zeros(ROWS, 4), torch.ones(ROWS, 4), site.lanes)
        consts = torch.cat([torch.zeros(32, 32 * site.px), coef], dim=1)
        self.consts = ttnn.from_torch(
            consts.reshape(1, 1, 32, -1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.no_force = id_tensor(self.mesh)
        ttnn.synchronize_device(self.mesh)

    @staticmethod
    def table_tensor(mesh_device, table: torch.Tensor):
        """[vocab, hidden] -> BF16 row-major in DRAM: one page per token (its row whole, in one bank)."""
        return ttnn.from_torch(
            table,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    @staticmethod
    def table_shards(mesh_device, table: torch.Tensor):
        """[vocab, hidden] -> chip c's DRAM holds the rows of tokens [c vocab / chips, (c + 1) vocab / chips): BF16
        row-major, one page per token, as table_tensor's pages."""
        chips = mesh_device.get_num_devices()
        per = int(table.shape[0]) // chips
        assert per * chips == int(table.shape[0])
        hosts = [
            ttnn.from_torch(
                table[c * per : (c + 1) * per].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            for c in range(chips)
        ]
        host = ttnn.from_host_shards(hosts, mesh_device.shape)
        return ttnn.to_device(host, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def write_ids(self, tensor, ids, forced=False):
        """The host's way to put token ids into an id tensor of this step (fed ids of a first step, forced ids of
        rows that start a request): asserted inside the table before the write."""
        write_ids(tensor, ids, forced=forced, vocab=self.vocab)

    def assignment(self):
        """Per site core k: (token row, byte offset of its slice in the token's table row, the site cores it writes
        to in the order of their hidden columns). Core k moves the columns of the half it is not in."""
        out = []
        for k in range(self.site.K):
            other = 0 if k >= self.half else self.half
            out.append((k % ROWS, other * self.tiles * 2 * PIECE, list(range(other, other + self.half))))
        return out

    def sites(self):
        """[(IhcSite, its streams, coefficient page and F rows (tensors or Views), its first token row)]: the root's
        site; at 16 rows also the second one, whose F rows are the 16-row MLP program's."""
        st = self.st
        out = [(self.site, st.a.streams, self.site.coef, st.a.f, 0)]
        if self.rows != ROWS:
            a16, m16 = st.a16, st.mlp16
            assert st.a.f is a16.site_f and m16.f is a16.site_f, "the first site's F rows: one tensor for both sets"
            out.append((a16.site2, a16.site2_views["x"], a16.site2.coef, m16.site2_tensors["f"], ROWS))
        return out

    def programs(self, ids, force=None, step=None, walk=None):
        """[(io tensors, MeshProgramDescriptor)] of a launch: one program, or with the sharded table two.
        walk (DecodeModel(walk=True); the sharded table and a step only): {"page": the walk page (a PageView; the
        root's is read), "steps": the draft steps' pages (PageViews or tensors, at most two)}: the root does the
        acceptance walk in the gather (kernels/embed_hub.cpp HY4_IN_WALK, fused/model/walk.py), every chip's hub
        writes the pass's positions into its step page and the steps' pages and releases its step kernel. ``ids``
        must then be slot 0 of a read pack with a fifth page (what the pass feeds).
        The DFly2 form (DecodeModel(dfly=True); walk.py dfly_walk): also "drafts": the draft page and "source": the
        host's source page (PageViews), "steps" empty; the read pack's slot 1 is then what the pass fed and slot 2
        the rows' sources (HY4_IN_WALK == 2).
        A DFly2 pass WITH a draft section (spec 3.6, WP6; walk.py dfly_in_walk / dfly_in_feed): "form": 3 (D-in, on
        the drafter's fusion table: the walk, the 128-B broadcast, every chip's step page and "block": its BLOCK page
        (a DRAM page of 16 uint32 a chip), "mask": the table id of a DRAFT row) or 4 (the verify's IN behind the
        section: no walk, no step kernel; ``step`` None). "form": 5 (WP7, a correction step's gather of a token table
        TG / TU, fused/dfly2 correction.py: no walk, no step kernel, no page write; the root broadcasts the PREV ids of
        walk.py dfly_prev from FED and the DRAFT page; ``step`` None)."""
        if not self.sharded:
            assert walk is None, "the walk rides in the sharded table's gather (EndsIn(sharded=True))"
            return [self.program(ids, force, step)]
        return [self._gather_program(ids, force, step, walk), self.program(ids, force, None, _local=True)]

    def _gather_program(self, ids, force=None, step=None, walk=None):
        """sharded: the gather on every chip of the Stack (kernels/embed_hub.cpp around the MLP transport's
        broadcast and reduce); with ``step`` its kernel on every chip of it as well."""
        st, mt = self.st, self.st.mt
        topo, a = st.topo, st.a
        force = force if force is not None else self.no_force
        hx, hy = mt.hub_core
        partial = a.at(st.hub_out)
        assert partial % 64 == 0
        form = None if walk is None else int(walk.get("form", 2 if walk.get("drafts") is not None else 1))
        assert form in (None, 1, 2, 3, 4, 5), form
        sender_noc, staging, ready, bit = mt.x_source_args()
        ct = list(ttnn.TensorAccessorArgs(self.table).get_compile_time_args())
        ct += list(ttnn.TensorAccessorArgs(real(ids)).get_compile_time_args())
        ct += list(ttnn.TensorAccessorArgs(self.consts).get_compile_time_args())
        ct += [self.row_bytes, self.vocab, ROWS]
        tables = ttnn.get_device_tensors(self.table)
        site = [(c.x, c.y) for c in self.site.cores]
        # the root's reduce core r holds token row r: its first half (the hidden columns of the site's first half) to
        # the core of the second half that spreads row r, its second half to the core of the first (assignment())
        targets = [[site[r + self.half], site[r]] for r in range(ROWS)]
        xn = _address(a.xn)
        mesh_desc = ttnn.MeshProgramDescriptor()
        steps = set(step.chips) if step is not None else set()
        assert steps <= set(topo.chips)
        for coord in topo.chips:
            root = coord == topo.root
            chip = topo.chip(coord)
            desc = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
            rt = ttnn.RuntimeArgs()
            args = (
                [int(root), sender_noc, staging, ready, bit, ids.buffer_address(), force.buffer_address(), partial]
                + [tables[chip].buffer_address(), chip * self.per_chip, self.per_chip, self.consts.buffer_address()]
                + [CB_SCRATCH]
                + mt.feed_args(coord)
            )
            defines = mt.defines
            if walk is not None:
                # (the DFly2 form, walk["drafts"] given: kernels/embed_hub.cpp HY4_IN_WALK == 2: the draft page and the
                # host's source page in, the read pack's slots 1 (what the pass fed) and 2 (the rows' sources) out)
                dfly = walk.get("drafts") is not None
                assert (step is None) == (form in (4, 5)) and isinstance(ids, PageView) and ids.slot == 0
                assert form in (4, 5) or coord in steps
                assert dfly == (form >= 2), "the DFly2 forms carry the draft page and the host's source page"
                assert (
                    ids.pack.slots >= (3 if dfly else 5) and ids.pack.page_words == ID_WORDS
                ), "the read pack with its fed page (and, in the DFly2 form, its source page)"
                dev = lambda t: (
                    t.buffer_address(chip)
                    if isinstance(t, PageView)
                    else ttnn.get_device_tensors(t)[chip].buffer_address()
                )
                pages = ([] if step is None else [dev(step.page)]) + [dev(t) for t in walk["steps"]]
                if form == 3:  # (the BLOCK page in the slot of the draft steps' first page: 0 in form 2)
                    assert not walk["steps"] and walk.get("block") is not None
                    pages.append(dev(walk["block"]))
                assert len(pages) <= 3 and all(v % 64 == 0 for v in pages)
                defines = mt.defines + [("HY4_IN_WALK", str(form)), ("HY4_IN_WALK_ARGS", str(len(args)))]
                args = args + [dev(walk["page"])] + pages + [0] * (3 - len(pages))
                args += [0, 0] if step is None else [mt.noc_word(step.core), mt.word_address(tp.W_GATHER)]
                if dfly:
                    assert not walk["steps"], "the DFly2 form has no draft steps' pages"
                    assert dev(walk["drafts"]) % 64 == 0 and dev(walk["source"]) % 64 == 0
                    args += [dev(walk["drafts"]), dev(walk["source"])]
                if form == 3:
                    assert 0 <= int(walk["mask"]) < self.vocab, (walk["mask"], self.vocab)
                    args.append(int(walk["mask"]))
            rt[hx][hy] = args
            desc.kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "embed_hub.cpp"),
                    core_ranges=tp.core_set([mt.hub_core]),
                    compile_time_args=ct,
                    runtime_args=rt,
                    defines=defines,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                    ),
                    compiler_include_paths=mt.include_paths,
                )
            ]
            # (the walk: the root's pages 512 B, the three pages' images 192 B; form 3: 576 B and two images of 64 B)
            scratch = 320 if walk is None else 768
            desc.cbs = [
                ttnn.CBDescriptor(
                    total_size=scratch,
                    core_ranges=tp.core_set([mt.hub_core]),
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=CB_SCRATCH, data_format=ttnn.uint32, page_size=scratch)
                    ],
                )
            ]
            if topo.is_head(coord):
                mt.add_reduce(desc, coord, targets if root else None, xn)
            sender = Sender(self.mesh, coord, mt.sender_core(coord), mt.word_address(tp.W_READY), mt.wait_limit)
            if root:
                # (64 bytes, the 8 ids, into the first words of every chip's partial; the root's own by a NoC copy;
                # form 3: 128 bytes, the table ids | positions | sources | starts)
                nbytes = (8 if form == 3 else 4) * ID_WORDS
                op = sender.op(
                    mt.staging_address,
                    nbytes,
                    nbytes,
                    mt.hub_core,
                    partial,
                    mt.word_address(tp.W_X),
                    topo.x_routes(),
                    own=True,
                )
                assert op == mt.X_OP
            else:
                mt.reduce_ops(sender, coord)
            sender.finish(desc)
            if coord in steps:
                # (the walk: the step kernel waits for its hub's count in the transport's word on its own core)
                step.append_to(desc, coord, wait=None if walk is None else (mt.defines, mt.include_paths))
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
        io = list(mt.io()) + [
            self.table,
            real(ids),
            real(force),
            self.consts,
            a.xn.io if hasattr(a.xn, "offset") else a.xn,
        ]
        io += step.io() if step is not None else []
        if walk is not None:
            io += [real(walk["page"])] + [real(t) for t in walk["steps"]]
            io += [real(walk[k]) for k in ("drafts", "source", "block") if walk.get(k) is not None]
        io = [t for n, t in enumerate(io) if isinstance(t, ttnn.Tensor) and not any(t is u for u in io[:n])]
        return io, mesh_desc

    def program(self, ids, force=None, step=None, _local=False):
        """(io tensors, MeshProgramDescriptor): the root alone. ids / force: id tensors (id_tensor).
        step: a StepInputs: the program then covers every chip of it: its kernel on each (the pass's positions,
        contexts and RoPE tiles from the chip's page), beside the gather on the root.
        (sharded: ``programs``; this is then its second program, the root's spread of the rows the gather brought:
        each site core's slice lies in its xn shard.)"""
        assert _local == self.sharded, "the sharded table: programs()"
        site, st = self.site, self.st
        force = force if force is not None else self.no_force
        ct = list(ttnn.TensorAccessorArgs(self.table).get_compile_time_args())
        ct += list(ttnn.TensorAccessorArgs(real(ids)).get_compile_time_args())
        ct += list(ttnn.TensorAccessorArgs(self.consts).get_compile_time_args())
        ct += [CB_SCRATCH, site.px, self.slice, self.half, self.tiles, self.row_bytes, self.vocab]
        desc = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        io = [self.table, real(ids), real(force), self.consts]
        for one, streams, coef, f, row0 in self.sites():
            rt = ttnn.RuntimeArgs()
            xy = [n.x | (n.y << 16) for n in one.noc]
            for k, (core, (row, offset, peers)) in enumerate(zip(one.cores, self.assignment())):
                rt[core.x][core.y] = [
                    row,
                    offset,
                    _address(st.a.xn) if _local else self.table.buffer_address(),
                    ids.buffer_address(),
                    force.buffer_address(),
                    self.consts.buffer_address(),
                    _address(streams),
                    _address(coef),
                    _address(f),
                ] + [xy[p] for p in peers]
            kernel = ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "ends_in.cpp"),
                core_ranges=one.grid,
                compile_time_args=ct,
                runtime_args=rt,
                # (the second site's cores take the ids of token rows 8..15)
                defines=([("HY4_IN_ROW0", str(row0))] if row0 else []) + ([("HY4_IN_LOCAL", "1")] if _local else []),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                ),
            )
            scratch = ttnn.CBDescriptor(
                total_size=64 + 2 * 4 * ID_WORDS + self.slice,
                core_ranges=one.grid,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_SCRATCH, data_format=ttnn.uint32, page_size=64 + 2 * 4 * ID_WORDS + self.slice
                    )
                ],
            )
            desc.kernels = list(desc.kernels) + [kernel]
            desc.cbs = list(desc.cbs) + [scratch]
            # (a View's tensor is one chip's shard of a mesh tensor: the mesh tensor is the program's io tensor)
            io += [t.io if hasattr(t, "offset") else t for t in (streams, coef, f)]
        io = [t for n, t in enumerate(io) if isinstance(t, ttnn.Tensor) and not any(t is u for u in io[:n])]
        mesh_desc = ttnn.MeshProgramDescriptor()
        if step is None:
            root = ttnn.MeshCoordinate(*st.topo.root)
            mesh_desc[ttnn.MeshCoordinateRange(root, root)] = desc
            return io, mesh_desc
        root = tuple(st.topo.root)
        assert root in step.chips and tuple(step.core) not in {(c.x, c.y) for c in site.cores}
        for coord in step.chips:
            chip = desc if coord == root else ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
            step.append_to(chip, coord)
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = chip
        io = io + step.io()  # (a Pack's tensor may be the forced ids' and the step page's: once in the list)
        return [t for n, t in enumerate(io) if not any(t is u for u in io[:n])], mesh_desc

    def launch(self, ids, force=None, step=None, walk=None):
        for io, desc in self.programs(ids, force, step, walk):
            (ttnn.experimental.prepare_generic_op if tp.is_mock() else ttnn.generic_op)(io, desc)

    def host_f(self, table: torch.Tensor, tokens) -> torch.Tensor:
        """What F must hold after a launch: the rows of ``tokens`` [rows, hidden] (BF16 values as fp32)."""
        return table[torch.as_tensor(list(tokens), dtype=torch.long)].float()


# ---------------------------------------------------------------------------------------------- STEP INPUTS
IDLE = 0xFFFFFFFF  # an idle row's position
IDLE_FROM = 1 << 27  # (the appends and kernels/step_in.cpp: a position from here on is an idle row)
PAGE_WORDS = 48  # the step page: 16 positions, 16 increments, the pass counter, 15 spare words
W_STEP, W_PASSES = 16, 32
W_DELTA = 40  # StepInputs(delta=True): the 8 rows' M-RoPE deltas (int32) in words 40 .. 47 (kernels/step_in.cpp)
ROPE_PAIRS = 32
CB_STEP = 1


def rope_table_host(positions: int, acfg=None) -> torch.Tensor:
    """[positions, 64] fp32: per position the 32 pairs' cos, then their sin: the values AttnLayer.set_rope gets from
    the host per pass (reference/attention.py rope_cos_sin through tt/frames.py rope_tables), one of each pair."""
    from models.experimental.hy4_preview.reference.attention import AttentionConfig, rope_cos_sin
    from models.experimental.hy4_preview.tt import frames

    cos, sin = rope_cos_sin(torch.arange(int(positions)), acfg or AttentionConfig())
    cos, sin = frames.rope_tables(cos, sin)
    assert cos.shape[1] == 2 * ROPE_PAIRS
    assert bool((cos[:, 0::2] == cos[:, 1::2]).all() and (sin[:, 0::2] == sin[:, 1::2]).all())
    return torch.cat((cos[:, 0::2], sin[:, 0::2]), dim=1).contiguous()


def rope_table(mesh_device, positions: int, acfg=None):
    """The RoPE table of ``positions`` positions on every chip: BF16 row-major in DRAM, one 128-byte page a position
    (ttnn's own fp32 -> BF16 conversion: the one the per-pass host write went through)."""
    return ttnn.from_torch(
        rope_table_host(positions, acfg),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class StepInputs:
    """The chips' step pages, the RoPE table and the kernel that makes a pass's per-row inputs from them
    (kernels/step_in.cpp; the module docstring).

    ``targets``: the tensors the kernel writes, as the pieces made them: {"rope": the query hub's row tiles (L1 on
    ``core``), "positions": the appends' positions (DRAM, 16 uint32), "cs": the append's cos / sin tiles (DRAM; None:
    no append), "step": the scan's step tensor (DRAM, a 128-byte page a user; None: no scan)}.
    ``positions``: positions in the RoPE table (a row's position is below it). ``rows``: 8 | 16 token rows.
    ``users``: the scan's users (default: 8 with a step tensor). ``chips``: the coordinates that get the kernel."""

    def __init__(
        self,
        mesh_device,
        core,
        targets,
        positions,
        rows=ROWS,
        users=None,
        chips=None,
        table=None,
        page=None,
        delta=False,
    ):
        """page: a PageView of a Pack of 192-byte pages in place of a page tensor of this object's own: the host's
        write of the page is then the pack's (with the pass's other pages).
        delta (8 rows): the page carries each row's M-RoPE delta (spec 2.3: the RoPE angle's position is the token
        index + the request's delta; storage, contexts and the scan keep the index): kernels/step_in.cpp
        HY4_STEP_DELTA, words W_DELTA .. W_DELTA + 7; 0 for every row until set_deltas (text: 0 always). Off: the
        kernel and the page as before."""
        self.mesh, self.core, self.rows = mesh_device, tuple(core), int(rows)
        assert self.rows in (ROWS, 2 * ROWS)
        self.rope, self.positions = targets["rope"], targets["positions"]
        self.cs, self.step = targets.get("cs"), targets.get("step")
        self.users = int(users if users is not None else (ROWS if self.step is not None else 0))
        assert self.users <= self.rows and (self.step is not None or self.users == 0)
        self.table_positions = int(positions)
        self.chips = [tuple(c) for c in (chips or self._all_chips())]
        self.table = table if table is not None else rope_table(mesh_device, self.table_positions)
        assert tuple(self.table.shape)[-2:] == (self.table_positions, 2 * ROPE_PAIRS), tuple(self.table.shape)
        if page is not None:
            assert isinstance(page, PageView) and page.pack.page_words == PAGE_WORDS
            self.page = page
            # (the pack writes what the chips' page holds NOW: the positions as they advanced, the passes counted)
            page.pack.content[page.slot] = lambda: None if self.held is None else self._page_now()
        else:
            self.page = ttnn.from_torch(
                torch.zeros(1, 1, 1, PAGE_WORDS, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        self.held = None  # what the chips' pages hold as the next pass's positions (None: not written yet)
        self.steps = [1] * self.rows
        self.passes = 0
        assert not delta or self.rows == ROWS, "the page holds 8 rows' deltas"
        self.deltas = [0] * self.rows if delta else None

    def _page_now(self) -> list:
        """The page as the chips hold it (the host's count of it): ``held`` positions, the increments, the passes
        (page_words' layout, as a list of ints)."""
        words = [0] * PAGE_WORDS
        if self.rows != ROWS:
            words[:16] = [IDLE] * 16
        for r, p in enumerate(self.held):
            words[r] = int(p) & 0xFFFFFFFF
        for r, v in enumerate(self.steps):
            words[W_STEP + r] = int(v)
        words[W_PASSES] = int(self.passes)
        for r, d in enumerate(self.deltas or ()):
            words[W_DELTA + r] = int(d) & 0xFFFFFFFF
        return words

    def set_deltas(self, deltas) -> None:
        """delta=True: the rows' M-RoPE deltas (ints, <= 0 with images; 0 for text), written with the page's next
        host write (the pack's flush, or ``write``)."""
        assert self.deltas is not None, "StepInputs(delta=True)"
        deltas = [int(d) for d in deltas]
        assert len(deltas) == self.rows and all(-(1 << 31) <= d < (1 << 31) for d in deltas), deltas
        if deltas != self.deltas:
            self.deltas = deltas
            if isinstance(self.page, PageView):
                self.page.pack.touch()

    @classmethod
    def of_stack(cls, stack, positions, attn=None, **kwargs):
        """For a Stack's attention set (default its 8-row one, whose RoPE tiles, cos / sin tiles and positions the
        full-indexer set shares) and its scan."""
        from models.experimental.hy4_preview.fused.layer_attn import program as A

        a = attn if attn is not None else stack.a
        assert a.positions is not None, "the per-row inputs are the appends': AttnLayer(append=...)"
        scan = stack.scan if a.rows == ROWS else None  # (the selection chain has 8 users)
        targets = dict(rope=a.rope, positions=a.positions, cs=a.cs, step=None if scan is None else scan.step)
        return cls(stack.mesh, A.QUERY_HUB, targets, positions, rows=a.rows, chips=list(stack.topo.chips), **kwargs)

    # ------------------------------------------------------------------------------------------ the program
    def scratch_bytes(self) -> int:
        return 64 + 2 * 4 * PAGE_WORDS + self.rows * (64 + 128 + 8 * 32)

    def _all_chips(self):
        shape = tuple(self.mesh.shape)
        return [(r, c) for r in range(shape[0]) for c in range(shape[1])]

    def append_to(self, desc, coord, wait=None):
        """The kernel and its scratch buffer on ``core`` of the chip at ``coord``, into its ProgramDescriptor.
        wait (EndsIn's walk): (the MLP transport's defines, its include paths): the kernel is built with HY4_IN_WALK and
        waits for its hub's count before it reads its page."""
        chip = self._all_chips().index(tuple(coord))
        dev = lambda t: (
            0
            if t is None
            else t.buffer_address(chip)
            if isinstance(t, PageView)
            else ttnn.get_device_tensors(t)[chip].buffer_address()
        )
        for t in (self.page, self.positions, self.cs, self.step, self.table):
            assert t is None or dev(t) % 64 == 0, "DRAM reads and writes on whole 64-byte words"
        assert dev(self.rope) % 16 == 0
        x, y = self.core
        rt = ttnn.RuntimeArgs()
        rt[x][y] = [dev(self.page), dev(self.positions), dev(self.cs), dev(self.step), dev(self.rope), dev(self.table)]
        cores = tp.core_set([self.core])
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "step_in.cpp"),
            core_ranges=cores,
            compile_time_args=[CB_STEP, self.rows, self.users, self.table_positions],
            runtime_args=rt,
            defines=([] if wait is None else list(wait[0]) + [("HY4_IN_WALK", "1")])
            + ([("HY4_STEP_DELTA", "1")] if self.deltas is not None else []),
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
            **({} if wait is None else {"compiler_include_paths": list(wait[1])}),
        )
        size = self.scratch_bytes()
        scratch = ttnn.CBDescriptor(
            total_size=size,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_STEP, data_format=ttnn.uint32, page_size=size)],
        )
        desc.kernels = list(desc.kernels) + [kernel]
        desc.cbs = list(desc.cbs) + [scratch]
        return desc

    def io(self):
        return [
            real(t) for t in (self.table, self.page, self.positions, self.cs, self.step, self.rope) if t is not None
        ]

    def program(self):
        """(io tensors, MeshProgramDescriptor) of the kernel alone on its chips (bring-up; in a step it is part of
        the IN program: EndsIn.program(step=))."""
        mesh_desc = ttnn.MeshProgramDescriptor()
        for coord in self.chips:
            desc = self.append_to(ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[]), coord)
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
        return self.io(), mesh_desc

    def launch(self):
        io, desc = self.program()
        (ttnn.experimental.prepare_generic_op if tp.is_mock() else ttnn.generic_op)(io, desc)

    # ------------------------------------------------------------------------------------------ host side
    def page_words(self, positions, steps=None, passes=0) -> torch.Tensor:
        """The page as the host writes it: positions[r] None / IDLE: an idle row. Rows the pass does not have are 0
        at 8 rows and idle at 16 (AttnLayer.set_positions)."""
        words = torch.zeros(PAGE_WORDS, dtype=torch.int64)
        if self.rows != ROWS:
            words[:16] = IDLE
        for r, p in enumerate(positions):
            words[r] = IDLE if p is None else int(p) & 0xFFFFFFFF
        for r, v in enumerate(steps if steps is not None else self.steps):
            words[W_STEP + r] = int(v)
        words[W_PASSES] = int(passes)
        for r, d in enumerate(self.deltas or ()):
            words[W_DELTA + r] = int(d) & 0xFFFFFFFF
        return words

    def write(self, positions, steps=None) -> None:
        """ONE host write to every chip: the rows' positions of the next pass (None / IDLE: an idle row) and what
        each live row advances by after a pass (default: as last written; 1 for every row at first)."""
        assert len(positions) == self.rows, (len(positions), self.rows)
        if steps is not None:
            assert len(steps) == self.rows
            self.steps = [int(v) for v in steps]
        if isinstance(self.page, PageView):  # (the pack's next flush writes it: _page_now)
            self.held = [IDLE if p is None else int(p) & 0xFFFFFFFF for p in positions]
            self.page.pack.touch()
            return
        words = self.page_words(positions, passes=self.passes)
        host = torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32).reshape(1, 1, 1, PAGE_WORDS)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)
            ),
            self.page,
        )
        self.held = [IDLE if p is None else int(p) & 0xFFFFFFFF for p in positions]

    def set_positions(self, positions) -> bool:
        """The next pass's positions: written only when they are not what the chips' pages hold. True: written."""
        want = [IDLE if p is None else int(p) & 0xFFFFFFFF for p in positions]
        if want == self.held:
            return False
        self.write(positions)
        return True

    def queued(self) -> None:
        """A pass has been queued (launched, or a trace replay): the pages advance as the kernel advances them."""
        assert self.held is not None, "write the step page before the first pass"
        self.held = [p if p >= IDLE_FROM else (p + s) & 0xFFFFFFFF for p, s in zip(self.held, self.steps)]
        self.passes += 1

    def read_page(self, chip=0) -> torch.Tensor:
        if isinstance(self.page, PageView):
            return self.page.pack.read(chip)[_DRAM_BANKS * self.page.slot]
        return ttnn.to_torch(ttnn.get_device_tensors(self.page)[chip]).to(torch.int64).flatten() & 0xFFFFFFFF

    def expected(self, positions) -> dict:
        """What the kernel leaves in its targets for a pass at ``positions`` (None / IDLE: idle), from the host's
        own per-pass calls: {"positions": [16] int64, "contexts": [users] int64, "rope": the row tiles as BF16 bits
        [2, 2 * 16 * rows] int64, "cs": [rows, 128] BF16 bits}."""
        from models.experimental.hy4_preview.fused.projections import layout as PL
        from models.experimental.hy4_preview.reference.attention import AttentionConfig, rope_cos_sin
        from models.experimental.hy4_preview.tt import frames

        live = [p is not None and int(p) < IDLE_FROM for p in positions]
        deltas = self.deltas or [0] * len(positions)
        pos = [
            min(max(0, int(p) + d), self.table_positions - 1) if ok else 0 for p, ok, d in zip(positions, live, deltas)
        ]
        cos, sin = frames.rope_tables(*rope_cos_sin(torch.tensor(pos), AttentionConfig()))
        bits = lambda t: t.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        tiles = PL.to_row_tiles(torch.cat((PL.rope_tile(cos), PL.rope_tile(sin)), dim=1))
        return {
            "positions": self.page_words(positions)[:16],
            "contexts": torch.tensor([int(p) + 1 if ok else 0 for p, ok in zip(positions, live)][: self.users]),
            "rope": bits(tiles),
            "cs": bits(torch.cat((cos, sin), dim=1)),
        }

    def read_targets(self, chip=0) -> dict:
        """The targets of one chip as ``expected`` gives them, and "step": the scan's step pages [users, 32] int64,
        "cs_rest": the rows of the cos / sin tiles that are no token rows."""
        dev = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[chip])
        bits = lambda t: t.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        out = {
            "positions": dev(self.positions).to(torch.int64).flatten()[:16] & 0xFFFFFFFF,
            "rope": bits(dev(self.rope)).reshape(2, -1),
        }
        if self.cs is not None:
            cs = bits(dev(self.cs)).reshape(32, 128)
            out["cs"], out["cs_rest"] = cs[: self.rows], cs[self.rows :]
        if self.step is not None:
            out["step"] = (dev(self.step).to(torch.int64) & 0xFFFFFFFF).reshape(-1, 32)[: self.users]
            out["contexts"] = out["step"][:, 4]
        return out


class StepFeed:
    """The host's side of passes whose ids come from the HEAD of the pass before and whose positions come from the
    chips' step pages (StepInputs): what DecodeModel._inputs / _launch / _step do with it:

        feed.inputs(tokens, positions)      before a pass (None: an idle row): writes the step page only if a row's
                                            position is not what the chips hold, and the forced ids only for rows
                                            whose token is not the id the device produced for them
        ein.launch(feed.ids, feed.force, step=feed.step)    the IN program (in the trace: captured once)
        feed.queued()                       behind the launch / the replay: clears the forced ids (a queued write,
                                            only after a pass that had some), advances the host's copy of the pages
        ids = feed.read()                   the pass's ids from the root (one read of 64 B)

    ``ids``: the id tensor the HEAD writes (EndsHead.program(ids_out)). A free-running pass (every live row's token
    the device's own, positions one on) writes nothing."""

    def __init__(self, ein, step, ids, root_chip=0, head_clears=False, force=None):
        """head_clears: the HEAD program is launched with ``force=feed.force`` (EndsHead.program(force=)): the root
        zeroes the forced ids behind the pass's ids, and ``queued`` writes nothing.
        force: the forced-id tensor (default: one of this object's own; a PageView of a Pack: its write is the
        pack's). ids a PageView: ``read`` reads the pack ONCE and keeps every slot of it (``last_read``: the drafts'
        ids of the same pass are in it)."""
        self.ein, self.step, self.ids, self.rows = ein, step, ids, step.rows
        self.head_clears = bool(head_clears)
        self.force = force if force is not None else id_tensor(ein.mesh)
        self.fed = [None] * self.rows  # the ids the device holds for the next pass (None: unknown)
        self._forced = False
        self._root_chip = root_chip
        # (kept: 32 tensor objects are not made per read)
        self._root = None if isinstance(ids, PageView) else ttnn.get_device_tensors(ids)[root_chip]
        self.last_read = None  # ids a PageView: the pack as the last ``read`` found it ([pages, 16] int64)
        self.writes = {"page": 0, "force": 0, "clear": 0}

    def inputs(self, tokens, positions) -> None:
        assert len(tokens) == len(positions) == self.rows
        forced = [None if t is None or self.fed[r] == int(t) else int(t) for r, t in enumerate(tokens)]
        if any(v is not None for v in forced):
            self.ein.write_ids(self.force, forced, forced=True)
            self._forced = True
            self.writes["force"] += 1
        if self.step.set_positions([None if t is None else p for t, p in zip(tokens, positions)]):
            self.writes["page"] += 1

    def queued(self) -> None:
        if self._forced and not self.head_clears:
            write_ids(self.force, [None] * self.rows)
            self.writes["clear"] += 1
        self._forced = False
        self.step.queued()

    def read(self):
        if self._root is None:
            self.last_read = self.ids.pack.read(self._root_chip)
            words = self.last_read[_DRAM_BANKS * self.ids.slot]
        else:
            words = ttnn.to_torch(self._root).to(torch.int64).flatten() & 0xFFFFFFFF
        out = [int(v) for v in words[: self.rows]]
        self.fed = list(out)
        return out


# ---------------------------------------------------------------------------------------------- HEAD
from models.experimental.hy4_preview.fused.ihc_site.op import NormOut, SiteRef  # noqa: E402
from models.experimental.hy4_preview.fused.layer_common.sender import Sender, unicast  # noqa: E402
from models.experimental.hy4_preview.fused.moe import layout as ML  # noqa: E402
from models.experimental.hy4_preview.fused.moe import program as MP  # noqa: E402

HIDDEN = ML.HIDDEN
K_TILES = ML.K_TILES  # 192 K tiles of the hidden axis
BANKS = ML.BANKS
BF16_TILE = 2048
KB = 8  # K tiles per streamed block: 16 KB, one NOC packet
ROW_TILE = 2 * 32 * ROWS  # an [8, 32] BF16 row tile
ROW_TILE_F32 = 2 * ROW_TILE
ITEM = K_TILES * BF16_TILE  # one tile column of the head: 393,216 B
VOCAB_PER_CHIP = 3776
COLS = 120  # tile columns of a chip's stream: 118 of its 3,776 ids and 2 of padding
COLS_PER_BANK = COLS // BANKS  # 15
UNITS_PER_BANK = 8  # 7 units of 2 columns and one of 1
UNITS = BANKS * UNITS_PER_BANK
PAIR = 8  # bytes of a (key, id) entry
CB_X, CB_META, CB_CTL, CB_W, CB_OUT = 0, 1, 4, 5, 16
CFG_COLS, CFG_UNIT, CFG_COL0 = 12, 13, 14  # sync words of a unit core (kernels/head_unit.cpp)
# the hub core's arena ranges in the HEAD program (x is the MLP half's hub x buffer at offset 0)
A_LOGITS = 98_304  # 120 FP32 row tiles
A_SLOTS = A_LOGITS + COLS * ROW_TILE_F32  # the units' lists
MODE_CHIP, MODE_HEAD, MODE_ROOT = 0, 1, 2


def head_site(fn: torch.Tensor, base: torch.Tensor, scale: torch.Tensor):
    """The checkpoint's hc_head (fn [4, 4 C], base [4], scale [1]) as an entry of the Stack's site table: a site
    whose post rows are zero. Its pre-mix is reference/ihc.py IHCHead; the norm that follows it (the site's gamma)
    is the model's final norm."""
    n = fn.shape[0]
    return (
        torch.cat([fn.float(), torch.zeros_like(fn.float())], dim=0),
        torch.cat([base.float().reshape(n), torch.zeros(n)]),
        torch.cat([scale.float().reshape(1), torch.ones(1)]),
    )


# bytes of a streamed weight tile by the stream's format (EndsHead reads the format off the stream it is given)
W_TILE = {ttnn.bfloat16: BF16_TILE, ttnn.bfloat8_b: 1088}


def head_stream_host(shard: torch.Tensor, dtype=ttnn.bfloat16):
    """One chip's shard of the head [ids <= 3,776, hidden] -> its host stream tensor: [15 x 6144, 256] BF16 tiles,
    bank b's columns [32 b, 32 b + 32): the tile columns b * 15 + i of W^T, i = 0..14, one after the other (each
    192 K tiles: one streamed item). ``dtype`` ttnn.bfloat8_b: the same tiles as BFP8 (1,088 B; converted here on
    the host: nearest, ties to even), half the stream's bytes: for a head whose ids are only DRAFTS."""
    assert dtype in W_TILE, dtype
    ids, hidden = shard.shape
    assert hidden == HIDDEN and ids <= COLS * 32
    wt = torch.zeros(HIDDEN, COLS * 32, dtype=shard.dtype)
    wt[:, :ids] = shard.T
    stream = (
        wt.reshape(HIDDEN, BANKS, COLS_PER_BANK, 32).permute(2, 0, 1, 3).reshape(COLS_PER_BANK * HIDDEN, BANKS * 32)
    )
    return ttnn.from_torch(stream.contiguous()[None, None], dtype=dtype, layout=ttnn.TILE_LAYOUT)


def head_stream(mesh_device, shards, dtype=ttnn.bfloat16):
    """shards: one [ids, hidden] tensor (every chip the same: bring-up) or a function chip -> [ids, hidden].
    ``dtype``: head_stream_host's."""
    rows = COLS_PER_BANK * HIDDEN
    if callable(shards):
        hosts = [head_stream_host(shards(c), dtype) for c in range(mesh_device.get_num_devices())]
        host = ttnn.from_host_shards(hosts, mesh_device.shape)
        return ttnn.to_device(host, mesh_device, memory_config=ML.stream_memory_config(rows))
    one = head_stream_host(shards, dtype)
    host = ttnn.from_host_shards([one] * mesh_device.get_num_devices(), mesh_device.shape)
    return ttnn.to_device(host, mesh_device, memory_config=ML.stream_memory_config(rows))


def logits_tensor(mesh_device, rows=ROWS):
    """A kept copy of a step's logits: per chip 120 pages of one FP32 [rows, 32] row tile (DRAM)."""
    return ttnn.from_torch(
        torch.zeros(1, 1, COLS, ROW_TILE_F32 // 4 * (rows // ROWS)),
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def read_logits(kept, chips=None) -> torch.Tensor:
    """[chips, rows, 3776] fp32 of the kept tensor (chips: linear indices, default all); rows from its page size."""
    tensors = ttnn.get_device_tensors(kept)
    rows = int(tuple(kept.shape)[-1]) * 4 // ROW_TILE_F32 * ROWS
    out = []
    for c in range(len(tensors)) if chips is None else chips:
        tiles = ttnn.to_torch(tensors[c]).float().reshape(COLS, -1)
        out.append((ML.from_row_tiles(tiles) if rows == ROWS else ML.from_row_tiles(tiles, rows))[:, :VOCAB_PER_CHIP])
    return torch.stack(out)


def unit_cores(mesh_device, exclude_columns=(5, 6), exclude_cores=()):
    """[(core (x, y), bank, index in the bank)] of the 64 unit cores, the same on every chip: each DRAM bank takes
    UNITS_PER_BANK cores in turn, nearest its NOC0 endpoint first (the MoE piece's "side" rule), outside the
    columns of the site, the hub and the sender (and outside ``exclude_cores``: at 16 rows the second site's)."""
    grid = mesh_device.compute_with_storage_grid_size()
    anchors = MP.bank_anchors(mesh_device)
    cols = sorted({a.x for a in anchors})

    def cost(b, x, y):
        ax, ay = anchors[b].x, anchors[b].y
        later = [c for c in cols if c > ax]
        segment = range(ax, later[0] if later else grid.x)
        return (0 if x in segment else 1, (y - ay) % grid.y, (x - ax) % grid.x)

    skip = {tuple(c) for c in exclude_cores}
    cells = [(x, y) for x in range(grid.x) for y in range(grid.y) if x not in exclude_columns and (x, y) not in skip]
    order = {b: sorted(cells, key=lambda c: cost(b, *c)) for b in range(BANKS)}
    used, out = set(), {b: [] for b in range(BANKS)}
    for _ in range(UNITS_PER_BANK):
        for b in range(BANKS):
            c = next(c for c in order[b] if c not in used)
            used.add(c)
            out[b].append(c)
    return [(c, b, j) for b in range(BANKS) for j, c in enumerate(out[b])]


class EndsHead:
    """The HEAD program (module docstring of kernels/head_hub.cpp, head_unit.cpp, head_compute.cpp).

    ``stack``: a Stack with at least one layer (its MLP half's transport, hub core and site are used as they are).
    ``site_index``: the head's entry in the Stack's site table (head_site; its gamma the final norm's weight).
    ``stream``: head_stream(...). ``K``: candidates per row (1: greedy).
    ``rows``: 8, or 16 on a Stack(rows16=True) with a MoE layer: the 16-row sets' transport, arena and two sites; x,
    the logits tiles and the lists are those of 16 rows ([16, 32] row tiles; head_compute.cpp through hifi_mm16);
    the units keep clear of the second site's cores (the same placement on every chip).
    ``virtual``: bring-up on ONE chip with partners written by the host: {"mode": MODE_HEAD | MODE_ROOT, "n1", "idx1",
    "n2", "idx2"}: the hub merges landings of that size; a head's op to the root goes into slot idx2 of ITS OWN
    stage-2 landing (an own copy: no fabric connection)."""

    def write_partners(self, coord, land1=None, land2=None):
        """Bring-up: the host writes partners' lists into the hub's landings of the chip at ``coord`` and their
        arrival counts into its words. land1 / land2: {slot index: (keys [8, K], ids [8, K])}."""
        import numpy as np

        mt = self.mt
        updates = []
        for base, slots in ((self.a_land1, land1 or {}), (self.a_land2, land2 or {})):
            for i, (keys, ids) in slots.items():
                pairs = (
                    torch.stack([keys.to(torch.int64), ids.to(torch.int64)], dim=-1)
                    .reshape(-1)
                    .numpy()
                    .astype(np.uint32)
                )
                updates.append((base + i * self.list_bytes, pairs.tobytes()))
        self.a.write_arena({(tuple(coord), self.hub): updates})
        gx = self.grid[0]
        shards = []
        for chip in range(self.mesh.get_num_devices()):
            words = torch.zeros(self.grid[0] * self.grid[1], tp.WORDS, dtype=torch.int32)
            if chip == self.topo.chip(coord):
                words[self.hub[1] * gx + self.hub[0], tp.W_S1] = len(land1 or {})
                words[self.hub[1] * gx + self.hub[0], tp.W_S2] = len(land2 or {})
            shards.append(ttnn.from_torch(words, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT))
        ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, self.mesh.shape), mt.words)
        ttnn.synchronize_device(self.mesh)

    def read_canary(self) -> dict:
        """{coord: (checks, failed, code of the last failure)} of every hub's canary on the landings
        (kernels/head_hub.cpp): 1 the x count was not 1, 2 / 4 a stage count was not what the step delivers, 3 / 5 a
        stage word was not zero when the hub ended."""
        ttnn.synchronize_device(self.mesh)
        tensors = ttnn.get_device_tensors(self.sync)
        row = self.hub[1] * self.grid[0] + self.hub[0]
        out = {}
        for coord in self.topo.chips:
            words = ttnn.to_torch(tensors[self.topo.chip(coord)]).to(torch.int64).reshape(-1, 16)[row] & 0xFFFFFFFF
            out[coord] = (int(words[8]), int(words[9]), int(words[10]))
        return out

    def canary_summary(self) -> dict:
        rows = list(self.read_canary().values())
        return {
            "checks": sum(r[0] for r in rows),
            "failed": sum(r[1] for r in rows),
            "codes": sorted({r[2] for r in rows if r[1]}),
        }

    def read_parsed(self, coord):
        """After a parse-only run: (what the chip's sender wrote to its page, what the host built)."""
        want = self.parsed[tuple(coord)]
        page = (
            ttnn.to_torch(ttnn.get_device_tensors(self.st.mparse)[self.topo.chip(coord)]).to(torch.int64) & 0xFFFFFFFF
        )
        return [int(v) for v in page.flatten()[: len(want)]], list(want)

    def __init__(
        self,
        stack,
        site_index,
        stream,
        K=1,
        virtual=None,
        wait_limit=None,
        rows=ROWS,
        resident=False,
        relay_next=None,
        share=None,
    ):
        """share (the DFly2 drafter's step head, fused/dfly2 correction.py; spec 3.4 R6): another EndsHead of the same
        Stack, rows and K whose units' sync words this head uses as its own (no L1 tensor of its own: the two never run
        at the same time and their units are the same cores). A stream other than ``share``'s (the BFP8 draft head)
        reaches the units' streamer as the launch's common runtime argument (moe/kernels/stream_reader.cpp
        HY4_STREAM_RT) instead of from the sync words, which keep ``share``'s."""
        self.st, self.mesh = stack, stack.mesh
        st = stack
        assert st.mt is not None and st.hub is not None, "add a layer first: the HEAD uses the MLP half's transport"
        assert 1 <= K <= 16
        self.K, self.site_index, self.stream, self.virtual = int(K), int(site_index), stream, virtual
        # the stream's tile format (head_stream(dtype=)): BF16, or BFP8 for a head of drafts: the streamer's item and
        # block bytes and the units' weight buffer follow it; head_compute.cpp takes the format from the buffer
        self.w_dtype = stream.dtype
        assert self.w_dtype in W_TILE, f"the head's stream is BF16 or BFP8 tiles, not {self.w_dtype}"
        self.w_tile = W_TILE[self.w_dtype]
        # resident (8 rows, the site chain; HY4_TAIL_HEADS=1 in fused/model DecodeModel): the site reads its entry
        # from the chain's range, where the MLP program before this one left it (its relay; that program runs with
        # MlpLayer.site_tail_off: fn^T, not terms), instead of fetching it: the caller knows that such a program is
        # before EVERY launch of this one. Unsplit: the results are the fetching site's, bit for bit.
        self.resident = bool(resident)
        # relay_next (with resident; HY4_TAIL_P1=1): a site-table entry that 8 idle cores of the root bring into the
        # chain's range when this program's own site has handed its x over (its writers count that on those cores:
        # IhcSite.program(dead=), fused/layer_mlp site_fetch.py append_relay(wait=)): the entry of the P1 that runs
        # behind this HEAD with nothing but programs between that leave the chain's range on the site cores alone
        # (the MTP layer's P1 behind the block input's four).
        self.relay_next = None if relay_next is None else int(relay_next)
        assert self.relay_next is None or self.resident, "relay_next: a HEAD with a resident site"
        # rs_stat (the DFly2 drafter's keep, fused/dfly2 state.py Keep; spec 3.4): the root's site also derives the
        # rows' scalar rsqrt(mean(h^2) + eps) of the h it hands over (fused/ihc_site IhcSite.program(rs_stat=True)) and
        # leaves it in face 1 of its statistic page for the keep's RS-scale. Off: the HEAD's programs as they were. Set
        # before the first launch (a trace keeps what it captured).
        self.rs_stat = False
        self.rows = int(rows)
        assert self.rows in (ROWS, 2 * ROWS)
        wide = self.rows != ROWS
        assert not wide or (st.rows16 and st.mt16 is not None), "16 rows: a Stack(rows16=True) with a MoE layer"
        self.row_tile, self.row_tile_f32 = ROW_TILE * (self.rows // ROWS), ROW_TILE_F32 * (self.rows // ROWS)
        self.list_bytes = self.rows * K * PAIR
        # the program set's transport and attention layer (the arena is one for both sets)
        self.mt, self.a = (st.mt16, st.a16) if wide else (st.mt, st.a)
        self.topo, self.hub = st.topo, tuple(st.hub)
        self.wait_limit = int(wait_limit or st.wait_limit)
        from models.experimental.hy4_preview.fused.layer_mlp import program as M

        self.sender_core = M.SENDER
        rows, cols = self.topo.mesh_shape
        # arena ranges on the hub core: x at 0 (the MLP half's hub x buffer), the logits behind it
        self.a_logits = K_TILES * self.row_tile
        self.a_slots = self.a_logits + COLS * self.row_tile_f32
        self.a_land1 = self.a_slots + UNITS * self.list_bytes
        self.a_land2 = self.a_land1 + cols * self.list_bytes
        self.a_scratch = self.a_land2 + rows * self.list_bytes
        self.a_end = self.a_scratch + 3 * self.list_bytes + 128  # (the id page, a zero page for program(force=))
        assert wide or (self.a_logits, self.a_slots) == (A_LOGITS, A_SLOTS)
        assert (
            self.a_end <= st.arena_bytes and st.alias_hub and self.mt.x_address == self.a.at(0)
        ), "the hub's arena ranges"
        site2 = [(c.x, c.y) for c in st.a16.site2.cores] if wide else []
        self.units = unit_cores(self.mesh, exclude_cores=site2)
        taken = {(c.x, c.y) for c in st.site.cores} | {self.hub, tuple(self.sender_core)} | set(site2)
        assert not taken & {c for c, _, _ in self.units}, "a unit core has another role"
        grid = self.mesh.compute_with_storage_grid_size()
        self.grid = (grid.x, grid.y)
        self.grid_crs = tp.grid_set(self.mesh)
        self.unit_crs = tp.core_set([c for c, _, _ in self.units])
        self.share = share
        self.stream_rt = False
        if share is None:
            self.sync = tp.core_buffer(self.mesh, self.grid_crs, 64, ttnn.uint32, width=16)
            self._write_sync()
        else:
            assert share.share is None and share.st is stack and (share.rows, share.K) == (self.rows, self.K)
            assert share.units == self.units and share.grid == self.grid, "a shared head: the same unit cores"
            self.sync = share.sync
            self.stream_rt = stream is not share.stream
        # (its accessor arguments stand in when a launch keeps no logits)
        self._like = logits_tensor(self.mesh, self.rows)
        self.parsed = {}
        ttnn.synchronize_device(self.mesh)

    # ------------------------------------------------------------------------------------------ state
    def sync_words(self):
        """[cores, 16]: 0..7 the hand-over words (zero), 8..11 the streamer's constants (moe_common.hpp CFG_*),
        12..14 the unit's (its columns, its index, its first tile column)."""
        gx = self.grid[0]
        words = torch.zeros(self.grid[0] * self.grid[1], 16, dtype=torch.int64)
        address = self.stream.buffer_address()
        assert address % 32 == 0
        vcs = []
        for u, ((x, y), bank, j) in enumerate(self.units):
            vc = (bank + j) & 0x3
            for (ox, oy), ovc in vcs:
                if oy == y and ovc == vc:
                    vc = (vc + 1) & 0x3
            vcs.append(((x, y), vc))
            n = 2 if j < UNITS_PER_BANK - 1 else 1
            words[y * gx + x, 8:15] = torch.tensor([bank, j, vc, address >> 5, n, u, bank * COLS_PER_BANK + 2 * j])
        return words

    def _write_sync(self):
        if self.share is not None:  # (the words are the sharing head's: its stream address)
            self.share._write_sync()
            return
        host = ttnn.from_torch(
            self.sync_words().to(torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(host, self.sync)

    def reset(self):
        """After a run that left a status: the units' hand-over words to zero (the transport's words: Stack.reset)."""
        self._write_sync()
        ttnn.synchronize_device(self.mesh)

    def feed_audit(self):
        """Per unit and per column of it, from the numbers the kernels are built with: tiles the compute kernel
        waits for or pops against tiles its producers push. [(unit, bank, index, column of the unit, tile column,
        {buffer: (pushed, consumed)})]. x is HELD: pushed once by the unit's BRISC (192 row tiles), waited for once
        by head_compute.cpp and never popped; every column's matmuls index the same 192 tiles."""
        item_blocks, block_tiles = K_TILES // KB, KB  # the streamer's compile-time arguments 5 and 6
        rows = []
        words = self.sync_words()
        for u, ((x, y), bank, j) in enumerate(self.units):
            w = words[y * self.grid[0] + x]
            cols = int(w[CFG_COLS])
            assert int(w[CFG_UNIT]) == u and int(w[9]) == j and int(w[8]) == bank
            for c in range(cols):
                pushed_w = item_blocks * block_tiles  # one item of the streamer = this column
                popped_w = (K_TILES // KB) * KB  # head_compute.cpp: x_tiles / kb rounds of kb
                rows.append(
                    (
                        u,
                        bank,
                        j,
                        c,
                        int(w[CFG_COL0]) + c,
                        {"x": (K_TILES, K_TILES), "w": (pushed_w, popped_w), "out": (1, 1)},
                    )
                )
                assert pushed_w == popped_w == K_TILES
        return rows

    def columns(self):
        """Tile column -> unit index (which unit computes it)."""
        out = {}
        for u, (_, bank, j) in enumerate(self.units):
            for c in range(2 if j < UNITS_PER_BANK - 1 else 1):
                out[bank * COLS_PER_BANK + 2 * j + c] = u
        assert sorted(out) == list(range(COLS))
        return out

    # ------------------------------------------------------------------------------------------ the program
    def _noc(self, core):
        return self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(*core))

    def _roles(self, coord):
        """(mode, n1, idx1, n2, idx2) of the chip at ``coord``."""
        topo = self.topo
        if self.virtual is not None:
            v = self.virtual
            return v["mode"], v["n1"], v["idx1"], v["n2"], v["idx2"]
        mode = MODE_ROOT if coord == topo.root else (MODE_HEAD if topo.is_head(coord) else MODE_CHIP)
        return mode, topo.n1(coord), topo.idx1(coord), topo.n2, topo.idx2(coord)

    def _chip_program(self, coord, ids_out, kept, force=None):
        st, mt, a, topo = self.st, self.mt, self.a, self.topo
        coord = tuple(coord)
        root = coord == topo.root
        wide = self.rows != ROWS
        ROW_TILE, ROW_TILE_F32 = self.row_tile, self.row_tile_f32  # (the module's are the 8-row tiles)
        mode, n1, idx1, n2, idx2 = self._roles(coord)
        hub_noc = self._noc(self.hub)
        lo, hi = self._noc((0, 0)), self._noc((self.grid[0] - 1, self.grid[1] - 1))
        mc = [lo.x, lo.y, hi.x, hi.y, self.grid[0] * self.grid[1] - 1]
        defines = [
            ("ROWS", str(self.rows)),
            ("HY4_SYNC", f"{self.sync.buffer_address()}u"),
            ("HY4_SPIN_LIMIT", f"{self.wait_limit}u"),
        ]
        dm = ttnn.DataMovementConfigDescriptor
        writer_cfg = dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)
        reader_cfg = dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
        # (16 rows: head_compute.cpp runs hifi_mm16, which sets the four phases itself: the MoE router's
        # configuration at 16 rows)
        hifi4 = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi if wide else ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        includes = [str(MP.KERNEL_DIR), str(tp.KERNEL_DIR)]

        def cb(index, cores, dtype, page, pages, row_tile=False):
            kwargs = dict(buffer_index=index, data_format=dtype, page_size=page)
            if row_tile:
                kwargs["tile"] = ttnn.TileDescriptor(ttnn.Tile([self.rows, 32]))
            return ttnn.CBDescriptor(
                total_size=page * pages, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(**kwargs)]
            )

        ctl_bytes = max(1024, 64 * -(-(16 + self.list_bytes) // 64))
        cbs = [
            cb(CB_X, self.grid_crs, ttnn.bfloat16, ROW_TILE, K_TILES, row_tile=True),  # the same address on every core
            cb(CB_META, self.unit_crs, ttnn.uint32, 64, 1),
            cb(CB_CTL, self.unit_crs, ttnn.uint32, ctl_bytes, 1),
            cb(CB_W, self.unit_crs, self.w_dtype, self.w_tile, 4 * KB),
            cb(CB_OUT, self.unit_crs, ttnn.float32, ROW_TILE_F32, 2, row_tile=True),
        ]
        hx, hy = self.hub
        sx, sy = self.sender_core
        own_slot2 = self.virtual is not None and mode == MODE_HEAD
        hub_args = [
            mt.x_address,
            a.at(self.a_slots),
            a.at(self.a_scratch),
            topo.chip(coord) * VOCAB_PER_CHIP,
            mode,
            a.at(self.a_land1),
            n1,
            idx1,
            a.at(self.a_land2),
            n2,
            idx2,
            mt.noc_word(self.sender_core),
            mt.staging_address,
            mt.word_address(tp.W_READY),
            Sender.bit(0),
            ids_out.buffer_address(),
        ]
        if own_slot2:  # (bring-up: the one chip as a head: its list is the sender's second op, see below)
            hub_args[12], hub_args[14] = mt.staging_address + mt.payload_bytes, Sender.bit(1)
        if force is not None:  # (head_hub.cpp HY4_HEAD_FORCE: the root clears the pass's forced ids)
            hub_args.append(force.buffer_address())
            defines.append(("HY4_HEAD_FORCE", "1"))
        hub_rt = ttnn.RuntimeArgs()
        hub_rt[hx][hy] = hub_args
        hub_ct = (
            [CB_X, K_TILES * ROW_TILE]
            + mc
            + [UNITS, self.K]
            + list(ttnn.TensorAccessorArgs(real(ids_out)).get_compile_time_args())
        )
        unit_rt = ttnn.RuntimeArgs()
        for (x, y), _, _ in self.units:
            unit_rt[x][y] = [
                a.at(self.a_logits),
                a.at(self.a_slots),
                mt.word_address(tp.W_GATHER),
                kept.buffer_address() if kept is not None else 0,
            ]
        keep_like = kept if kept is not None else self._keep_like()
        unit_ct = [CB_X, CB_CTL, CB_OUT, K_TILES, hub_noc.x, hub_noc.y, self.K, VOCAB_PER_CHIP]
        unit_ct += list(ttnn.TensorAccessorArgs(keep_like).get_compile_time_args())
        item = K_TILES * self.w_tile  # (ITEM for a BF16 stream)
        reader_ct = [CB_W, CB_CTL, CB_META, 1, item, K_TILES // KB, KB, KB * self.w_tile, 1, 4, 2, item, 1, 0, 2 * item]

        def kernel(source, cores, ct, rt, config, extra=(), common=None):
            names = {k for k, _ in extra}
            more = {} if common is None else {"common_runtime_args": list(common)}
            return ttnn.KernelDescriptor(
                kernel_source=str(source),
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                config=config,
                defines=[d for d in defines if d[0] not in names] + list(extra),
                compiler_include_paths=includes,
                **more,
            )

        kernels = [
            kernel(KERNEL_DIR / "head_hub.cpp", tp.core_set([self.hub]), hub_ct, hub_rt, writer_cfg, mt.defines),
            kernel(
                MP.KERNEL_DIR / "stream_reader.cpp",
                self.unit_crs,
                reader_ct,
                ttnn.RuntimeArgs(),
                reader_cfg,
                [("STREAM_FIXED", "1")] + ([("HY4_STREAM_RT", "1")] if self.stream_rt else []),
                common=[self.stream.buffer_address()] if self.stream_rt else None,
            ),
            # (a unit waits for its release through the site's pass, X1' and the hub's own bounded wait: four times
            # the hub's bound, so that a unit never gives up before a hub that is still going to release it)
            kernel(
                KERNEL_DIR / "head_unit.cpp",
                self.unit_crs,
                unit_ct,
                unit_rt,
                writer_cfg,
                [("HY4_SPIN_LIMIT", f"{4 * self.wait_limit}u")],
            ),
            kernel(
                KERNEL_DIR / "head_compute.cpp",
                self.unit_crs,
                [CB_X, CB_W, CB_OUT, K_TILES, KB],
                ttnn.RuntimeArgs(),
                hifi4,
            ),
        ]
        desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        io = [self.stream, self.sync, real(ids_out)] + [real(t) for t in (kept, force) if t is not None]
        if root:
            sender_noc, staging, ready, bit = mt.x_source_args()
            norm = lambda xn, **blocks: NormOut(
                **blocks,
                gamma=None,
                xn=xn,
                sender=sender_noc,
                staging=staging,
                ready=ready,
                ready_bit=bit,
                gather=mt.word_address(tp.W_GATHER),
                status=mt.word_address(tp.W_STATUS),
                wait_limit=mt.wait_limit,
            )
            if wide:
                # two sites side by side, one per row block, each with the post-mix of its own F rows (the 16-row
                # MLP program's form: layer_mlp/program.py _chip_program); both count their shards on site core 0
                # of the first, which makes the broadcast's op ready
                m16, v = st.mlp16, st.a16.site2_views
                first = st.site.cores[0]
                gather = dict(blocks=2, gather_core=mt.noc_word((first.x, first.y)))
                passes = [
                    (st.site, a.streams, a.y, m16.f, norm(a.xn, block=0, **gather)),
                    (st.a16.site2, v["x"], v["y"], m16.site2_tensors["f"], norm(v["xn"], block=1, **gather)),
                ]
            else:
                passes = [(st.site, a.streams, a.y, a.f, norm(a.xn))]
            for site, streams, y, f, norm_out in passes:
                res, relays = {}, None
                if self.resident and not wide:
                    assert site.chain is not None, "EndsHead(resident=True): the attention's site chain"
                    res = dict(resident=True, pad=site.pads["head"], build="split")
                    if self.relay_next is not None:
                        from models.experimental.hy4_preview.fused.layer_mlp import site_fetch as sf

                        # the relay's cores: 8 cores of the root that hold no kernel in this program (the units, the
                        # hub and the site are in the descriptor; the senders come behind this) and are no site cores
                        fetch = sf.SiteFetch(self.mesh, site, st.table)
                        grid = self.mesh.compute_with_storage_grid_size()
                        busy = {(c.x, c.y) for k in desc.kernels for c in ttnn.corerange_to_cores(k.core_ranges)}
                        busy |= {(c.x, c.y) for c in site.cores} | {
                            tuple(mt.sender_core(coord)),
                            tuple(self.sender_core),
                        }
                        busy |= {tuple(c) for c in (getattr(mt, "x_sender2", None), getattr(mt, "sender2", None)) if c}
                        free = [(x, y) for x in range(grid.x) for y in range(grid.y) if (x, y) not in busy]
                        relays = sorted(free, key=lambda c: (abs(c[0] - site.cores[0].x), c[1], c[0]))[:8]
                        assert len(relays) == 8, f"{len(free)} idle cores on the root for the relay"
                        dead_sem = site.sem_base + sf.DEAD_SEM
                        res["dead"] = dict(sem=dead_sem, to=[mt.noc_word(c) for c in fetch.relay_of(relays)])
                        res["pad"] = site.pads["headr"]
                if self.rs_stat:  # (the DFly2 keep: the rows' RS-stat behind the hand-over of h, spec 3.4)
                    assert not wide, "rs_stat: the 8-row HEAD"
                    res["rs_stat"] = True
                s_io, s_desc = site.program(
                    streams, f=f, params=SiteRef(st.table, self.site_index), y=y, norm_out=norm_out, **res
                )
                if relays is not None:
                    fetch.dead_semaphore(desc, relays, dead_sem)
                    root_site = site.noc[0]
                    io = io + fetch.append_relay(
                        desc,
                        self.relay_next,
                        site.chain["address"],
                        relays,
                        wait=dict(
                            sem=dead_sem,
                            limit=mt.wait_limit,
                            root=root_site.x | (root_site.y << 16),
                            status=mt.word_address(tp.W_STATUS),
                        ),
                    )
                desc.kernels = list(desc.kernels) + list(s_desc.kernels)
                desc.cbs = list(desc.cbs) + list(s_desc.cbs)
                desc.semaphores = list(desc.semaphores) + list(s_desc.semaphores)
                io = io + s_io
        # the chip's sender: the root's broadcast of x; another chip's one op with its list
        sender = Sender(
            self.mesh,
            coord,
            self.sender_core,
            mt.word_address(tp.W_READY),
            self.wait_limit,
            parse_page=tp.address(st.mparse) if st.parse_only else None,
        )
        chunk = min(self.list_bytes, mt.chunk)
        if root:
            mt.broadcast_op(sender)
            if own_slot2:
                # bring-up: the one chip as a head: after the broadcast (its own copy of x) a second op takes its
                # list into slot idx2 of its OWN stage-2 landing (staging behind the broadcast's)
                op = sender.op(
                    mt.staging_address + mt.payload_bytes,
                    self.list_bytes,
                    chunk,
                    self.hub,
                    a.at(self.a_land2) + idx2 * self.list_bytes,
                    mt.word_address(tp.W_S2),
                    [],
                    own=True,
                )
                assert op == 1
        else:
            head = topo.is_head(coord)
            target = topo.root if head else topo.head(coord)
            slot = (
                (a.at(self.a_land2) + topo.idx2(coord) * self.list_bytes)
                if head
                else (a.at(self.a_land1) + topo.idx1(coord) * self.list_bytes)
            )
            sender.op(
                mt.staging_address,
                self.list_bytes,
                chunk,
                self.hub,
                slot,
                mt.word_address(tp.W_S2 if head else tp.W_S1),
                [unicast(target)],
                own=False,
            )
        sender.finish(desc)
        self.parsed[coord] = sender.parsed
        return desc, io

    def _keep_like(self):
        return self._like

    def program(self, ids_out, kept=None, force=None):
        """(io tensors, MeshProgramDescriptor). ids_out: the id tensor the root writes the rows' tokens to; kept: a
        logits_tensor the units also write their tiles to (None: the hub's L1 range only); force: the forced-id
        tensor the pass's IN program read: the root's hub zeroes it behind the ids (StepFeed(head_clears=True))."""
        mesh_desc = ttnn.MeshProgramDescriptor()
        io = list(self.mt.io())
        for coord in self.topo.chips:
            desc, chip_io = self._chip_program(coord, ids_out, kept, force)
            io += chip_io
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
        unique = []
        for t in io:
            if isinstance(t, ttnn.Tensor) and not any(t is u for u in unique):
                unique.append(t)
        return unique, mesh_desc

    def launch(self, ids_out, kept=None, force=None):
        io, desc = self.program(ids_out, kept, force)
        (ttnn.experimental.prepare_generic_op if tp.is_mock() else ttnn.generic_op)(io, desc)

    # ------------------------------------------------------------------------------------------ host side
    def read_hub(self, coord, image=None):
        """A chip's hub ranges after a run: x [rows, 6144] as it arrived, the logits [rows, 3776] the units wrote, the
        units' lists [units, rows, K, 2], the scratch lists [3, rows, K, 2] (chip, row, all) as (key, id) int64."""
        import numpy as np

        a = self.a
        image = a.read_arena(coord) if image is None else image
        raw = lambda off, n: a.arena_bytes(image, self.hub, off, n)
        from models.experimental.hy4_preview.fused.layer_attn.program import bytes_bf16, bytes_f32

        ROW_TILE, ROW_TILE_F32 = self.row_tile, self.row_tile_f32
        tiles = (lambda t: ML.from_row_tiles(t)) if self.rows == ROWS else (lambda t: ML.from_row_tiles(t, self.rows))
        x = tiles(bytes_bf16(raw(0, K_TILES * ROW_TILE), (K_TILES, ROW_TILE // 2)))
        logits = tiles(bytes_f32(raw(self.a_logits, COLS * ROW_TILE_F32)).reshape(COLS, ROW_TILE_F32 // 4))[
            :, :VOCAB_PER_CHIP
        ]
        pairs = lambda off, n: torch.from_numpy(
            np.frombuffer(raw(off, n * self.list_bytes), dtype=np.uint32).astype(np.int64)
        ).reshape(n, self.rows, self.K, 2)
        return {"x": x, "logits": logits, "slots": pairs(self.a_slots, UNITS), "lists": pairs(self.a_scratch, 3)}


def sort_key(values: torch.Tensor) -> torch.Tensor:
    """The kernels' sort key of fp32 values (int64): larger key <=> larger value."""
    bits = values.float().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(bits >> 31 == 1, (~bits) & 0xFFFFFFFF, bits | 0x80000000)


def host_merge(lists, K: int = 1):
    """lists: [(keys [8, k], ids [8, k]), ...] -> (keys [8, K], ids [8, K]): per row the K entries with the largest
    keys, of equal keys the lower id first (kernels/head_hub.cpp merge)."""
    keys = torch.cat([k.to(torch.int64) for k, _ in lists], dim=1)
    ids = torch.cat([i.to(torch.int64) for _, i in lists], dim=1)
    out_k, out_i = [], []
    for r in range(keys.shape[0]):
        order = sorted(range(keys.shape[1]), key=lambda n: (-int(keys[r, n]), int(ids[r, n])))[:K]
        out_k.append(keys[r, order])
        out_i.append(ids[r, order])
    return torch.stack(out_k), torch.stack(out_i)


def host_best(logits: torch.Tensor, K: int = 1):
    """logits [rows, ids] -> (keys [rows, K], ids [rows, K]): the K largest, of equal values the lower id first."""
    keys = sort_key(logits)
    order = torch.argsort(
        keys * (logits.shape[-1] + 1) + (logits.shape[-1] - torch.arange(logits.shape[-1])), dim=-1, descending=True
    )[:, :K]
    return torch.gather(keys, 1, order), order
