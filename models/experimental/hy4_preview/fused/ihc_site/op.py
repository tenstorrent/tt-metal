# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fused iHC site of Hy4-preview decode: the pre-mix, the post-mix and the two back to back, for 8 token rows, as
kernels on the Tensix cores of ONE chip (fused/README.md, decision 3; kernels/ihc_site.cpp).

    pre        streams -> y [8, C] (the collapsed sublayer input), 1 / RMS(y) per row, the site's coefficients
    post       F [8, C] (the sublayer output) + streams -> streams, in place
    post_pre   post of one sublayer and pre of the next as one program: post(attention) + pre(MLP), and
               post(MLP) + pre(next layer's attention). The same binaries serve every site of every layer: what
               differs between sites is data (fn^T and the page of constants).

Mirrors reference/ihc.py IHCWrap (hc_pre / hc_post) and the RMSNorm statistic of reference.attention.rms_norm.

Interface for the layer. Everything is L1 of the K site cores (a rectangle of cores, row major), width sharded: core
k owns hidden columns [k C / K, (k + 1) C / K) of every row and stream. A sharded tensor has the same L1 address on
each of its cores (tensor.buffer_address()), so a fragment of the layer program reaches core k's part at that
address on core k.

    streams   fp32 [1, 1, 32, C]   layout.streams_to_pages. 786 KB for C = 6144, 786 / K KB per core. Lives here for
              the whole decode step; post updates it in place; nothing else reads it.
    y         what pre leaves for the broadcast: fp32 or BF16 [1, 1, 32, C / 4], layout.rows_to_pages. Core k's
              shard is the bytes of the [8, C / K] slice as [8, 32] tiles (two faces of [8, 16]) back to back:
              4 (or 2) * 8 * C / K bytes, 196.6 KB (98.3 KB BF16) over the K cores. Not normalised: the norm is
              deferred into the consumers, which take
    stat      1 / RMS(y) per token row, fp32, on site core 0 only (self.stat's first page): token row r is the
              fp32 word at byte 64 r of that page (and the 7 lanes after it, layout.SFPU_LANES). 8 scalars.
    F         what post expects back: the sublayer output in the layout and sharding of y, fp32 or BF16 (BF16 is
              widened exactly), complete in the site cores' L1 before the program starts.
    coef      fp32 [1, 1, 32, 32 K], one page per core (every core the same): the pre and post coefficients of
              the last pre, each on all lanes of its own cell. The state post reads; it never leaves the chip.
    fn^T      BF16 [1, 1, 32, C] per site, layout.fn_to_pages; const: fp32, one page per site, layout.const_page
              (scale, base, magnitude, the epsilons, 1 / (n C), 1 / C as SFPU lane vectors). Either L1 tensors of
              one site (site_params: 393 KB + 4 K KB) or, for many sites, two DRAM tensors of all of them
              (site_table / SiteRef): the reader of each core then fetches its pages of the site named by its
              runtime arguments, and one program serves every site.

IhcSite.program returns (io tensors, ProgramDescriptor): the kernels, CBs (ids 0..8 and 16..21) and semaphores
(0..2) of the site cores, to run alone with ttnn.generic_op (pre / post / post_pre) or to merge into a layer program.

Precision. Streams, both mixes, the coefficients and both sums of squares are fp32 in the SFPU. The fn projection
runs either in the FPU (HiFi4, fp32 accumulation; its operands are 19-bit, as in tt/ihc.py: 5e-4 relative on the
mixes; fn BF16, the checkpoint's dtype) or, with sfpu_proj, in the SFPU as well (fp32 throughout; fn as fp32 pages,
four times the streams' size).
"""

from __future__ import annotations

from dataclasses import dataclass

import os

import torch

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (
    PerCoreRuntimeArgsDescriptor,
    UnifiedKernelDescriptor,
)
from models.experimental.hy4_preview.fused.ihc_site import layout
from models.experimental.hy4_preview.reference.ihc import IHCConfig, IHCWrap

KERNEL = "models/experimental/hy4_preview/fused/ihc_site/kernels/ihc_site.cpp"
PAGE = 4096  # fp32 page

# CB ids
CB_X, CB_XMM, CB_W, CB_F, CB_COEF, CB_CONST, CB_XCHG, CB_XCHG2, CB_COEF2 = 0, 1, 2, 3, 4, 5, 6, 7, 8
CB_XOUT, CB_Y, CB_PART, CB_COEF_OUT, CB_STAT, CB_DBG = 16, 17, 18, 19, 20, 21
CB_STAT_IN, CB_GAMMA, CB_XN = 9, 10, 22  # norm_out
SEM_PART, SEM_STAT, SEM_COEF = 0, 1, 2

_BYTES = {ttnn.float32: 4, ttnn.bfloat16: 2}


def _run(io, descriptor):
    """Run a program; on the mock Galaxy, compile and size-check it instead (nothing executes there)."""
    if os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        ttnn.experimental.prepare_generic_op(io, descriptor)
    else:
        ttnn.generic_op(io, descriptor)


@dataclass
class SiteParams:
    """One site's data: fn^T and the page of constants, on device."""

    w: object
    const: object


@dataclass
class SiteTable:
    """Every site's data in two DRAM tensors (IhcSite.site_table): fn^T of site s is pages [s C / 32, (s + 1) C / 32)
    of ``w``, its constants page s of ``const``. A program takes the site as runtime arguments, so one program serves
    all of them."""

    w: object
    const: object
    sites: int
    gamma: object = (
        None  # the norms' weights, one per site (site_table(gammas=...)); None: NormOut.gamma is an L1 tensor
    )
    # constants pages per site: 1, or K (IhcSite(fetch2=True)): site s's page for core k is page s K + k, so that
    # the K cores read K pages spread over the DRAM banks instead of the same page K times
    const_copies: int = 1
    # stream layout (IhcSite(stream_table=True)): ``w`` alone holds everything, one run per (site, core) in the
    # core's DRAM bank (core k: bank k % 8): [constants page | py gamma pages | fn^T pages]; ``const`` and ``gamma``
    # are None (has_gamma: the runs' gamma pages are the norms' weights, else zeros). run_bytes: bytes of a run;
    # slots: runs a site has in one bank
    stream: bool = False
    run_bytes: int = 0
    slots: int = 0
    has_gamma: bool = False


@dataclass
class SiteRef:
    """Site ``index`` of a SiteTable, in place of a SiteParams."""

    table: SiteTable
    index: int


@dataclass
class View:
    """A site tensor that is a range of ANOTHER L1 tensor: ``nbytes`` at ``offset`` of ``tensor`` (one chip's device
    tensor, allocated on a core set that contains the site's cores: the same address on each of them) on every site
    core, in place of a tensor of the site's own (IhcSite.program takes one wherever it takes a tensor; IhcSite(
    coef=, stat=) for the two it otherwise allocates). The bytes of a core's range are what its shard of the tensor
    would be. ``io``: the tensor a caller lists among the program's io tensors (the mesh tensor ``tensor`` is a
    shard of). For a layer whose L1 address space is taken: a second site's rows live in the layer's arena."""

    tensor: object
    offset: int
    nbytes: int
    dtype: object
    io: object = None


@dataclass
class NormOut:
    """The layer program's form of a pre-mix (IhcSite.program norm_out): the site cores also apply the sublayer's
    RMSNorm, x = y * (1 / RMS(y) of the row) * gamma, fp32 in the SFPU, leave it as BF16 in ``xn`` and hand it to the
    chip's sender core: core k writes its shard (the bytes of the [8, C / K] slice as [8, 32] BF16 row tiles) to
    ``staging + k * shard bytes`` on the sender core, and site core 0, once all K are there, adds ``ready_bit`` to
    the word at ``ready`` on the sender core. ``gather`` / ``status``: two persistent host-zeroed L1 words on site
    core 0 (the count of shards; a code when the bounded wait for them ran out)."""

    # fp32 rows pages of the norm's weight (IhcSite.gamma_to_device), or None: the site table holds it
    # (IhcSite.site_table(gammas=...)) and every site core fetches its pages with fn^T
    gamma: object
    xn: object  # BF16 rows tensor (IhcSite.empty_rows(ttnn.bfloat16))
    sender: int  # NoC x | y << 16
    staging: int
    ready: int
    ready_bit: int
    gather: int
    status: int
    wait_limit: int = 30_000_000
    stamps: int = 0  # measurement: two L1 words on site core 0 for (writer start, op made ready), wall clock; 0: none
    # Row blocks (a pass of 8 * blocks token rows as ``blocks`` sites side by side, each on its own cores with its
    # own rows: kernels/ihc_site.cpp HY4_IHC_ROW_BLOCK). ``block``: this site's block, or None: the form above.
    # With it the staging holds [8 * blocks, 32] row tiles: core k's shard is ``blocks`` times the bytes at
    # ``staging + k * blocks * shard bytes``, and this site writes its 8 rows of every tile's two halves into
    # them; every core of every block counts itself in ``gather`` on the core ``gather_core`` (NoC x | y << 16:
    # site core 0 of block 0), and that core alone, once all blocks' K are in, makes the op ready.
    block: int = None
    blocks: int = 1
    gather_core: int = 0
    # The broadcast over the fabric's two links (fused/layer_common Transport.set_x_plane2; not with row blocks):
    # the cores from ``split`` on write their shards to ``staging2 + (k - split) * shard bytes`` on the SECOND sender
    # core ``sender2`` (NoC x | y << 16), and site core 0 also adds ``ready_bit2`` to the word at ``ready2`` there
    # (kernels/ihc_site.cpp HY4_IHC_READY2). sender2 = 0: one sender, as above.
    sender2: int = 0
    staging2: int = 0
    ready2: int = 0
    ready_bit2: int = 0
    split: int = 0
    # The chip's OWN copy of x written by the site cores (kernels/ihc_site.cpp HY4_IHC_OWN_HUB; the 8-row, one-sender
    # form): core k also writes its shard to ``own_x + k * shard bytes`` on the core ``own_hub`` (NoC x | y << 16: the
    # hub the broadcast lands on, on this chip), and site core 0, when it makes the op ready, adds 1 to the word at
    # ``own_count`` there. The caller's broadcast op is then one WITHOUT an own slot: the sender core does not push
    # the payload a fifth time before its routes'. own_hub = 0: the sender makes the own copy, as above.
    own_hub: int = 0
    own_x: int = 0
    own_count: int = 0


def site_cores(num_cores: int, origin=(0, 0), per_row: int = 8):
    """K site cores as a rectangle, row major: core k is the k-th shard of every site tensor."""
    assert num_cores % min(num_cores, per_row) == 0, f"{num_cores} cores do not fill rows of {per_row}"
    cols = min(num_cores, per_row)
    rows = num_cores // cols
    start = ttnn.CoreCoord(origin[0], origin[1])
    end = ttnn.CoreCoord(origin[0] + cols - 1, origin[1] + rows - 1)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(start, end)])
    cores = [ttnn.CoreCoord(origin[0] + c, origin[1] + r) for r in range(rows) for c in range(cols)]
    return grid, cores


class IhcSite:
    """The site on one chip. ``num_cores`` must divide C / 128 (a core owns whole rows pages).

    Cores, measured (traced, 8 rows, C = 6144, us per post + pre program, of which 5 to 6 are the program's launch):
    SFPU projection 32.3 / 21.1 / 17.6 / 15.6 on 8 / 16 / 24 / 48 cores; FPU projection 46.7 / 26.9 / 17.7 / 13.6 /
    12.6 / 12.9 on 2 / 4 / 8 / 16 / 24 / 48. Default: 24 cores (three rows of 8), SFPU projection."""

    def __init__(
        self,
        device,
        cfg: IHCConfig = None,
        num_cores: int = 24,
        origin=(0, 0),
        y_dtype=ttnn.float32,
        f_dtype=ttnn.float32,
        lanes: str = None,
        block_unpack: bool = True,
        root_exchange: bool = None,
        low_unpack: bool = False,
        mm32: bool = False,
        sfpu_proj: bool = True,
        per_row: int = 8,
        cb_base: int = 0,
        sem_base: int = 0,
        coef: View = None,
        stat: View = None,
        fetch2: bool = None,
        stream_table: bool = None,
    ):
        """per_row: site cores per grid row (the site is a rectangle of cores, row major). cb_base / sem_base: added
        to every CB id (0..10, 16..22) and semaphore id (0..2) of the site's programs, for a program that has other
        kernels' buffers on the site cores. coef / stat: Views (a page per core each) in place of the two tensors
        the site allocates."""
        self.device = device
        self.cb_base, self.sem_base = cb_base, sem_base
        # The 4 streams pages of a batch in one unpacker run (16 faces) rather than one run per page: bit-equal
        # and 5 to 16 % faster on the board (tests/test_ihc_site.py test_latency).
        self.block_unpack = block_unpack
        # fallback: unpack into DEST slots 0..3 only (probe_device: whether the unpacker reaches the upper slots)
        self.low_unpack = low_unpack
        assert not (low_unpack and num_cores > 32), "low_unpack: the root core takes at most 4 exchange pages"
        # fallback: the projection as one full [32, 32] x [32, 32] matmul per page (layout.fn_to_pages mm32)
        self.mm32 = mm32
        # The fn projection in the SFPU (fp32 throughout) rather than the FPU (19-bit operands): fn as fp32 pages,
        # four per streams page (layout.fn_to_row_pages, 3.1 MB per site for C = 6144). On the board, 8 rows, the
        # checkpoint's layers 0-5: coefficients within 6e-7 of float64 against 3e-3 with the FPU (the ttnn form:
        # 2e-3), for 7.5 us more per program on 16 cores, 5.0 on 24, 2.7 on 48 (tests/test_ihc_site.py
        # test_precision, test_latency_sfpu_projection). False: the FPU projection (needs 1 / 8 of the fn bytes).
        self.sfpu_proj = sfpu_proj
        assert not (sfpu_proj and (low_unpack or mm32)), "the SFPU projection has neither fallback"
        self.cfg = cfg or IHCConfig()
        assert self.cfg.n == 4, "the page layout holds 4 streams"
        self.C = self.cfg.dim
        self.K = num_cores
        assert self.C % (128 * num_cores) == 0, f"{num_cores} cores do not split C = {self.C} into whole rows pages"
        assert num_cores <= 48, "the root core takes 6 exchange pages of 8 cores' partials"
        # From 16 cores the partials go to the root core only, which multicasts the coefficients; below, every
        # core sends its partial to every core (kernels/ihc_site.cpp). On the board the two are level at 8 cores
        # and the root exchange is 0.5 us ahead at 16.
        self.root_exchange = num_cores >= 16 if root_exchange is None else root_exchange
        assert self.root_exchange or num_cores <= 16, "the all-to-all exchange holds 16 cores"
        self.px = self.C // 32 // num_cores  # streams pages per core
        self.py = self.px // 4
        # a core's streams, its y and F shards and one site's fn pages against its L1 (about 1.4 MB)
        core_bytes = self.px * (PAGE + 2 * 1024) + self.px * (4 * PAGE if sfpu_proj else 2048)
        assert core_bytes < 1300 * 1024, f"{num_cores} cores: {core_bytes >> 10} KB per core do not fit L1; use more"
        self.grid, self.cores = site_cores(num_cores, origin, per_row)
        self.noc = [device.worker_core_from_logical_core(c) for c in self.cores]
        self.y_dtype, self.f_dtype = y_dtype, f_dtype
        self.lanes = lanes or layout.SFPU_LANES
        assert (coef is None) == (stat is None), "coef and stat: both the site's own or both views"
        self.coef = self._pages(torch.zeros(32, 32 * num_cores), ttnn.float32) if coef is None else coef
        self.stat = self._pages(torch.zeros(32, 32 * num_cores), ttnn.float32) if stat is None else stat
        self.dbg = None  # tests: every core's scratch page after a pre run with debug=True
        # measurement: the L1 address of 8 words on every site core (a caller's persistent buffer) where the reader
        # and the writer leave wall-clock stamps of the fetch and of what they see of the compute's stages
        # (kernels/ihc_site.cpp HY4_IHC_FETCH_STAMPS); None: no stamps, the kernels' text as it is
        self.fetch_stamps = None
        # fetch2 (a site table in DRAM): both data-movement processors of a site core fetch its fn^T pages, half
        # each over its own NoC, and every core has its own copy of the site's constants page in the table
        # (kernels/ihc_site.cpp fetch2). The compute kernel is the same; results are bit-equal. Default: the
        # environment's HY4_IHC_FETCH2 ("1": on), else off.
        self.fetch2 = os.environ.get("HY4_IHC_FETCH2") == "1" if fetch2 is None else bool(fetch2)
        # stream_table (a site table in DRAM): site_table lays every site core's data of a site out as ONE run in
        # ONE DRAM bank (SiteTable.stream) and the reader takes it as NoC packets of the largest size, instead of
        # one request per 4 KB page spread over the banks. The compute kernel is the same; results are bit-equal.
        # Default: the environment's HY4_IHC_STREAM ("1": on), else off.
        self.stream_table = os.environ.get("HY4_IHC_STREAM") == "1" if stream_table is None else bool(stream_table)
        # chain (set_chain): where a site program's tail leaves the NEXT site's data, and which site that is. A
        # program of site i with a norm_out and a paged DRAM table then also fetches site chain_next(i)'s constants
        # page, norm weight pages and fn^T pages to ``chain["address"]`` on every site core when its own work is
        # done, and program(resident=True) of that next site takes them from there as L1 data (no fetch at its
        # start). None: no program has a tail.
        self.chain = None
        self.chain_next = lambda index: None
        # split (with a chain; kernels/ihc_site.cpp HY4_IHC_SPLIT / HY4_IHC_TERMS, ihc_sfpu.hpp "The split site"): a
        # resident post + pre + norm program reads, in place of fn^T, the terms the program BEFORE computed from the
        # streams alone (program(terms=...) there: G over the first half of the fn^T pages of the chain's range, a
        # page of partials behind it) and does 13 dot products a row with F, one exchange, the pre-mix and the norm
        # as one sweep, the post-mix of the streams after the hand-over. NOT bit-equal to the unsplit site (another
        # order of summation; fp32 throughout). The caller sets it (fused/layer_attn AttnLayer(site_split=True)):
        # both programs of a pair must agree.
        self.split = False
        # split_os (HY4_SITE_SPLIT_OS=1): a split site's and a tail's unpack and pack threads built at -Os
        # (kernels/ihc_site.cpp HY4_IHC_UP_OS): the launch ring's entry of their programs
        # ("1": both threads; "u": the unpack thread only; "p": the pack thread only; with "n" (alone or as "np",
        # "nu"): HY4_IHC_NT: the two threads' LLK glue as functions that are not inlined, the build -O3)
        # HY4_SITE_OS=<the same letters>: the same for EVERY site program of this object (the unsplit sites too: a
        # change of their build, not of a statement: the results stay bit-equal)
        # ("a:b": a for the split site's build, b for the build that carries the tail)
        _os = os.environ.get("HY4_SITE_SPLIT_OS", "")
        _mask = (
            lambda v: (3 if "1" in v else 0) | (1 if "u" in v else 0) | (2 if "p" in v else 0) | (4 if "d" in v else 0)
        )
        _two = _os.split(":") if ":" in _os else [_os, _os]
        self.split_os = {"split": _mask(_two[0]), "terms": _mask(_two[1])}
        self.split_nt = {"split": "n" in _two[0], "terms": "n" in _two[1]}
        _all = os.environ.get("HY4_SITE_OS", "")
        self.all_os = (3 if "1" in _all else 0) | (1 if "u" in _all else 0) | (2 if "p" in _all else 0)
        self.all_nt = "n" in _all
        # pads (HY4_SITE_PAD_P1 / HY4_SITE_PAD_MLP, bytes, multiples of 16): text that does nothing in the pack
        # thread (kernels/ihc_site.cpp HY4_IHC_PAD) of a resident P1's site / of the MLP program's site: the size
        # of their programs' entries in the root's launch ring. The callers pass them (program(pad=)).
        # ("head": the HEAD's / the draft head's resident site; "mlph": the MLP program before a head, whose site
        # runs without the tail: HY4_SITE_PAD_HEAD / HY4_SITE_PAD_MLPH, with HY4_TAIL_HEADS=1)
        self.pads = {
            "p1": int(os.environ.get("HY4_SITE_PAD_P1", "0")),
            "mlp": int(os.environ.get("HY4_SITE_PAD_MLP", "0")),
            "head": int(os.environ.get("HY4_SITE_PAD_HEAD", "0")),
            "mlph": int(os.environ.get("HY4_SITE_PAD_MLPH", "0")),
            # (HY4_TAIL_P1=1: a head whose site's writers count their hand-over for the relay of the MTP layer's P1
            # entry; that P1's resident, unsplit site)
            "headr": int(os.environ.get("HY4_SITE_PAD_HEADR", "0")),
            "p1u": int(os.environ.get("HY4_SITE_PAD_P1U", "0")),
        }

    # ------------------------------------------------------------------ tensors
    def _memory_config(self, width):
        spec = ttnn.ShardSpec(self.grid, (32, width // self.K), ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, spec)

    def _pages(self, matrix: torch.Tensor, dtype):
        """A [32, W] page matrix -> the [1, 1, 32, W] device tensor, W / K columns per site core."""
        return ttnn.from_torch(
            matrix.float().reshape(1, 1, *matrix.shape).contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=self._memory_config(matrix.shape[-1]),
        )

    @staticmethod
    def _matrix(tensor) -> torch.Tensor:
        return ttnn.to_torch(tensor).float()[0, 0]

    def streams_to_device(self, x: torch.Tensor):
        """[T, 4, C] -> device streams."""
        return self._pages(layout.streams_to_pages(x), ttnn.float32)

    def streams_to_torch(self, streams, T: int = layout.ROWS) -> torch.Tensor:
        return layout.pages_to_streams(self._matrix(streams), T)

    def rows_to_device(self, v: torch.Tensor, dtype=None):
        """[T, C] -> device rows tensor (a sublayer output F)."""
        return self._pages(layout.rows_to_pages(v), dtype or self.f_dtype)

    def rows_to_torch(self, rows, T: int = layout.ROWS) -> torch.Tensor:
        return layout.pages_to_rows(self._matrix(rows), T)

    def empty_rows(self, dtype=None):
        return self._pages(torch.zeros(32, self.C // 4), dtype or self.y_dtype)

    def site_params(self, fn: torch.Tensor, base: torch.Tensor, scale: torch.Tensor) -> SiteParams:
        """One site's fn [8, 4 C], base [8], scale [2] -> its device data."""
        w = self._pages(*self._fn_pages(fn))
        page = layout.const_page(base, scale, self.cfg, self.lanes)
        return SiteParams(w=w, const=self._pages(page.repeat(1, self.K), ttnn.float32))

    def _fn_pages(self, fn: torch.Tensor):
        """(page matrix, dtype) of one site's fn for this site's projection."""
        if self.sfpu_proj:
            return layout.fn_to_row_pages(fn, self.cfg.n, self.lanes), ttnn.float32
        return layout.fn_to_pages(fn, self.cfg.n, self.lanes, self.mm32), ttnn.bfloat16

    def site_table(self, sites, gammas=None) -> SiteTable:
        """[(fn, base, scale), ...] -> the DRAM tensors of all those sites; site s of it is SiteRef(table, s).
        gammas: per site the weight [C] of the RMSNorm that follows its pre-mix (NormOut(gamma=None) then takes it
        from here: no L1 tensor per norm)."""
        if self.stream_table:
            return self._stream_site_table(sites, gammas)
        w_dtype = self._fn_pages(sites[0][0])[1]
        w = torch.cat([self._fn_pages(fn)[0] for fn, _, _ in sites], dim=1)
        copies = self.K if self.fetch2 else 1
        const = torch.cat(
            [layout.const_page(base, scale, self.cfg, self.lanes).repeat(1, copies) for _, base, scale in sites], dim=1
        )

        def dram(matrix, dtype):
            return ttnn.from_torch(
                matrix.float().reshape(1, 1, *matrix.shape).contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        gamma = None
        if gammas is not None:
            assert len(gammas) == len(sites)
            rows = [layout.rows_to_pages(g.float().reshape(1, -1).expand(layout.ROWS, -1)) for g in gammas]
            gamma = dram(torch.cat(rows, dim=1), ttnn.float32)
        return SiteTable(
            w=dram(w, w_dtype), const=dram(const, ttnn.float32), sites=len(sites), gamma=gamma, const_copies=copies
        )

    STREAM_BANKS = 8  # DRAM banks of a chip: a stream table is one shard of pages per bank

    def _stream_site_table(self, sites, gammas=None) -> SiteTable:
        """site_table in the stream layout (SiteTable.stream): bank b holds, site after site, the runs of the site
        cores k with k % 8 == b in core order; a run is the constants page, py pages of the norm's weight (zeros
        without ``gammas``) and the core's fn^T pages, 4 KB pages back to back."""
        assert self.sfpu_proj, "the stream table holds fp32 fn pages (the SFPU projection)"
        banks, K = self.STREAM_BANKS, self.K
        slots = -(-K // banks)
        fn_pages = 4 * self.px  # of one core
        run_pages = 1 + self.py + fn_pages
        if gammas is not None:
            assert len(gammas) == len(sites)
        total = len(sites) * slots * run_pages
        m = torch.zeros(total * 32, banks * 32)

        def put(bank, page, block):  # a [32, 32 n] page matrix -> n pages of the bank's column from ``page`` on
            n = block.shape[1] // 32
            tiles = block.reshape(32, n, 32).permute(1, 0, 2).reshape(n * 32, 32)
            m[32 * page : 32 * (page + n), 32 * bank : 32 * bank + 32] = tiles

        for s, (fn, base, scale) in enumerate(sites):
            w = self._fn_pages(fn)[0]  # [32, 32 * 4 C / 32]
            const = layout.const_page(base, scale, self.cfg, self.lanes)
            g = None
            if gammas is not None:
                g = layout.rows_to_pages(gammas[s].float().reshape(1, -1).expand(layout.ROWS, -1))
            for k in range(K):
                page = (s * slots + k // banks) * run_pages
                put(k % banks, page, const)
                if g is not None:
                    put(k % banks, page + 1, g[:, 32 * k * self.py : 32 * (k + 1) * self.py])
                put(k % banks, page + 1 + self.py, w[:, 32 * k * fn_pages : 32 * (k + 1) * fn_pages])
        shard = ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))}),
            (total * 32, 32),
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, shard)
        w = ttnn.from_torch(
            m.reshape(1, 1, *m.shape),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=config,
        )
        return SiteTable(
            w=w,
            const=None,
            sites=len(sites),
            gamma=None,
            stream=True,
            run_bytes=run_pages * PAGE,
            slots=slots,
            has_gamma=gammas is not None,
        )

    def gamma_to_device(self, weight: torch.Tensor):
        """An RMSNorm weight [C] -> its fp32 rows pages (NormOut.gamma)."""
        return self._pages(layout.rows_to_pages(weight.float().reshape(1, -1).expand(layout.ROWS, -1)), ttnn.float32)

    def coef_to_torch(self, T: int = layout.ROWS, core: int = 0):
        """(pre [T, 4], post [T, 4]) as core ``core`` holds them."""
        page = self._matrix(self.coef)[:, 32 * core : 32 * core + 32]
        return layout.coef_from_page(page, T, self.lanes)

    def coef_to_device(self, pre: torch.Tensor, post: torch.Tensor):
        """Overwrite the coefficient state (tests of post alone)."""
        page = layout.coef_to_page(pre, post, self.lanes)
        self.coef = self._pages(page.repeat(1, self.K), ttnn.float32)

    def stat_to_torch(self, T: int = layout.ROWS) -> torch.Tensor:
        """1 / RMS(y) per token row [T]."""
        return layout.stat_from_page(self._matrix(self.stat)[:, :32], T)

    def split_stat_to_torch(self, T: int = layout.ROWS) -> torch.Tensor:
        """1 / RMS(y) per token row [T] as the split site leaves it: the coefficient page's cells 30, 31 (root)."""
        page = self._matrix(self.coef)[:, :32]
        return torch.cat([layout.unit_get(page, 30 + g, self.lanes)[:, 0] for g in range(2)])[:T].contiguous()

    # ---- the DFly2 drafter's row scalar (program(rs_stat=True), rs_scale_program; spec 3.4)
    RS_COLUMN = 16  # face 1, column 0: where a token row's RS-stat scalar is in the statistic page (lane 0, set 0)

    def stat_address(self) -> int:
        """L1 address of the statistic page on the site cores (the same on each of them)."""
        if isinstance(self.stat, View):
            return int(self.stat.tensor.buffer_address()) + int(self.stat.offset)
        return int(self.stat.buffer_address())

    def rs_to_torch(self, T: int = layout.ROWS, core: int = 0) -> torch.Tensor:
        """The RS-stat scalars s [T] (rsqrt(mean(x^2) + eps) of the norm's output rows) as core ``core``'s statistic
        page holds them: face 1, row r, column 0."""
        page = self._matrix(self.stat)[:, 32 * core : 32 * core + 32]
        return page[: layout.ROWS, self.RS_COLUMN][:T].contiguous()

    def rows_dram(self, dtype=ttnn.bfloat16, device=None):
        """An interleaved DRAM tensor of rows pages ([1, 1, 32, C / 4] TILE: page p is rows page p of the site's
        layout), zero: an RS-scale program's output (the drafter's kept rows, its pages A, B)."""
        return ttnn.from_torch(
            torch.zeros(1, 1, 32, self.C // 4),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device or self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def rs_scale_program(self, f, out):
        """(io tensors, ProgramDescriptor) of RS-scale (kernels/ihc_site.cpp HY4_IHC_RS_SCALE): every site core
        multiplies its rows pages of ``f`` (a rows tensor of the site, or a View: the F a gather summed on the root)
        by the RS-stat scalar of each token row (face 1 of its statistic page, where a program(rs_stat=True) left it)
        and writes them, in ``out``'s format (BF16 or fp32; packed by the packer), as pages k py .. k py + py - 1 of
        ``out`` (rows_dram: an interleaved DRAM tensor of rows pages). F is not changed."""
        K, b = self.K, self.cb_base
        cb_f, cb_stat_in, cb_xn = b + CB_F, b + CB_STAT_IN, b + CB_XN
        f_dtype, o_dtype = f.dtype, out.dtype
        assert f_dtype in _BYTES and o_dtype in _BYTES, (f_dtype, o_dtype)
        page = 32 * 32 * _BYTES[o_dtype]
        out_fmt = ttnn.CBFormatDescriptor(
            buffer_index=cb_xn, data_format=o_dtype, page_size=page, tile=ttnn.TileDescriptor(ttnn.Tile([32, 32]))
        )
        cbs = [
            self._cb(cb_f, f, dtype=f_dtype),
            self._cb(cb_stat_in, self.stat),
            ttnn.CBDescriptor(total_size=self.py * page, core_ranges=self.grid, format_descriptors=[out_fmt]),
        ]
        io = [f, self.stat, out]
        # (every name the kernel's namespace reads; the RS-scale branch uses cb_f, cb_stat_in, cb_xn and x_pages)
        ct = [
            ("cb_x", b + CB_X),
            ("cb_xmm", b + CB_XMM),
            ("cb_w", b + CB_W),
            ("cb_f", cb_f),
            ("cb_coef", b + CB_COEF),
            ("cb_const", b + CB_CONST),
            ("cb_xchg", b + CB_XCHG),
            ("cb_xchg2", b + CB_XCHG2),
            ("cb_xout", b + CB_COEF_OUT),
            ("cb_y", b + CB_Y),
            ("cb_part", b + CB_PART),
            ("cb_coef_out", b + CB_COEF_OUT),
            ("cb_stat", b + CB_STAT),
            ("cb_dbg", b + CB_DBG),
            ("cb_coef2", b + CB_COEF2),
            ("num_cores", K),
            ("x_pages", self.px),
            ("do_post", 0),
            ("do_pre", 0),
            ("probe", 0),
            ("f_fp32", int(f_dtype == ttnn.float32)),
            ("sem_part", self.sem_base),
            ("sem_stat", self.sem_base + 1),
            ("sem_coef", self.sem_base + 2),
            ("root_exchange", int(self.root_exchange)),
            ("stop_after", 0),
            ("debug", 0),
            ("block_unpack", int(self.block_unpack)),
            ("low_unpack", int(self.low_unpack)),
            ("mm32", int(self.mm32)),
            ("site_dram", 0),
            ("sfpu_proj", int(self.sfpu_proj)),
            ("empty_program", 0),
            ("norm_out", 0),
            ("gamma_dram", 0),
            ("cb_stat_in", cb_stat_in),
            ("cb_gamma", b + CB_GAMMA),
            ("cb_xn", cb_xn),
            ("norm_wait_limit", 0),
            ("fetch2", 0),
            ("stream_table", 0),
            ("prefetch", 0),
        ]
        config = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cb in [cb_stat_in] + ([cb_f] if f_dtype == ttnn.float32 else []):
            modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
        config.unpack_to_dest_mode = modes
        per_core = PerCoreRuntimeArgsDescriptor(
            ncrisc_args=[(c, [int(k == 0)]) for k, c in enumerate(self.cores)],
            brisc_args=[(c, [int(out.buffer_address()), k * self.py]) for k, c in enumerate(self.cores)],
            trisc_args=[(c, [int(k == 0)]) for k, c in enumerate(self.cores)],
        )
        kernel = UnifiedKernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=self.grid,
            brisc_compile_time_args=list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
            ncrisc_named_compile_time_args=ct,
            brisc_named_compile_time_args=ct,
            trisc_named_compile_time_args=ct,
            trisc_compute_config=config,
            per_core_runtime_args_descriptor=per_core,
            defines=[("HY4_IHC_RS_SCALE", str(page))],
        )
        descriptor = ttnn.ProgramDescriptor(kernels=kernel.get_kernel_descriptors().kernels, semaphores=[], cbs=cbs)
        return [t.io if isinstance(t, View) else t for t in io], descriptor

    def _rs_named(self, f_dtype, wait_limit=0) -> list:
        """The named compile-time arguments of the standalone programs of the DFly2 drafter (RS-scale, corr): every
        name the kernel's namespace reads."""
        b = self.cb_base
        return [
            ("cb_x", b + CB_X),
            ("cb_xmm", b + CB_XMM),
            ("cb_w", b + CB_W),
            ("cb_f", b + CB_F),
            ("cb_coef", b + CB_COEF),
            ("cb_const", b + CB_CONST),
            ("cb_xchg", b + CB_XCHG),
            ("cb_xchg2", b + CB_XCHG2),
            ("cb_xout", b + CB_COEF_OUT),
            ("cb_y", b + CB_Y),
            ("cb_part", b + CB_PART),
            ("cb_coef_out", b + CB_COEF_OUT),
            ("cb_stat", b + CB_STAT),
            ("cb_dbg", b + CB_DBG),
            ("cb_coef2", b + CB_COEF2),
            ("num_cores", self.K),
            ("x_pages", self.px),
            ("do_post", 0),
            ("do_pre", 0),
            ("probe", 0),
            ("f_fp32", int(f_dtype == ttnn.float32)),
            ("sem_part", self.sem_base),
            ("sem_stat", self.sem_base + 1),
            ("sem_coef", self.sem_base + 2),
            ("root_exchange", int(self.root_exchange)),
            ("stop_after", 0),
            ("debug", 0),
            ("block_unpack", int(self.block_unpack)),
            ("low_unpack", int(self.low_unpack)),
            ("mm32", int(self.mm32)),
            ("site_dram", 0),
            ("sfpu_proj", int(self.sfpu_proj)),
            ("empty_program", 0),
            ("norm_out", 0),
            ("gamma_dram", 0),
            ("cb_stat_in", b + CB_STAT_IN),
            ("cb_gamma", b + CB_GAMMA),
            ("cb_xn", b + CB_XN),
            ("norm_wait_limit", int(wait_limit)),
            ("fetch2", 0),
            ("stream_table", 0),
            ("prefetch", 0),
        ]

    def corr_program(self, tg, f, a, b_rows, handover: dict):
        """(io tensors, ProgramDescriptor) of the DFly2 drafter's correction stage (kernels/ihc_site.cpp HY4_IHC_CORR;
        spec hy4_specs/dfly2_device_spec.md 3.4 row "step", WP7): on every site core, its rows pages of
        m = silu(TG + A) * (TU + B), fp32 in the SFPU, handed as BF16 to the chip's sender core as the norm_out
        hand-over does (core k's shard at ``staging + k * shard``; site core 0 makes the broadcast's op ready once
        all K shards are there).
            tg      the TG rows: a BF16 View of the site's rows layout (a spread left them there)
            f       the TU rows: the site's F (BF16)
            a, b    the A and B rows: interleaved DRAM tensors of rows pages (rows_dram, BF16: RS-scale's outputs)
            handover  {"sender": NoC x | y << 16, "staging", "ready", "ready_bit", "gather", "status", "wait_limit"}
        Nothing of the site's streams, coefficient or statistic pages is read or written."""
        assert not self.low_unpack, "corr: DEST slots 4 .. 7 straight from the unpacker"
        b = self.cb_base
        cb_f, cb_tg, cb_a, cb_b, cb_xn = b + CB_F, b + CB_Y, b + CB_W, b + CB_CONST, b + CB_XN
        for t in (tg, f, a, b_rows):
            assert t.dtype == ttnn.bfloat16, t.dtype
        page = 32 * 32 * 2
        assert self.py * page == self.py * 2048

        def program_cb(index):
            fmt = ttnn.CBFormatDescriptor(
                buffer_index=index,
                data_format=ttnn.bfloat16,
                page_size=page,
                tile=ttnn.TileDescriptor(ttnn.Tile([32, 32])),
            )
            return ttnn.CBDescriptor(total_size=self.py * page, core_ranges=self.grid, format_descriptors=[fmt])

        cbs = [
            self._cb(cb_f, f, dtype=ttnn.bfloat16),
            self._cb(cb_tg, tg, dtype=ttnn.bfloat16),
            program_cb(cb_a),
            program_cb(cb_b),
            program_cb(cb_xn),
        ]
        io = [f, tg, a, b_rows]
        ct = self._rs_named(ttnn.bfloat16, handover["wait_limit"])
        config = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )
        config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * 64
        shard = self.py * 2048
        root = self.noc[0]
        per_core = PerCoreRuntimeArgsDescriptor(
            ncrisc_args=[
                (c, [int(a.buffer_address()), int(b_rows.buffer_address()), k * self.py])
                for k, c in enumerate(self.cores)
            ],
            brisc_args=[
                (
                    c,
                    [
                        k,
                        int(handover["sender"]),
                        int(handover["staging"]) + k * shard,
                        int(handover["ready"]),
                        int(handover["ready_bit"]),
                        int(handover["gather"]),
                        int(handover["status"]),
                        root.x | (root.y << 16),
                    ],
                )
                for k, c in enumerate(self.cores)
            ],
            trisc_args=[(c, [int(k == 0)]) for k, c in enumerate(self.cores)],
        )
        kernel = UnifiedKernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=self.grid,
            ncrisc_compile_time_args=list(ttnn.TensorAccessorArgs(a).get_compile_time_args()),
            ncrisc_named_compile_time_args=ct,
            brisc_named_compile_time_args=ct,
            trisc_named_compile_time_args=ct,
            trisc_compute_config=config,
            per_core_runtime_args_descriptor=per_core,
            defines=[("HY4_IHC_CORR", str(page))],
        )
        descriptor = ttnn.ProgramDescriptor(kernels=kernel.get_kernel_descriptors().kernels, semaphores=[], cbs=cbs)
        return [t.io if isinstance(t, View) else t for t in io], descriptor

    def rs_scale(self, f, out):
        """Run RS-scale (rs_scale_program) alone; returns ``out``."""
        _run(*self.rs_scale_program(f, out))
        return out

    def chain_bytes(self) -> int:
        """Bytes per site core of one site's data as a tail leaves it: constants page | py gamma pages | fn^T pages."""
        return (1 + self.py + 4 * self.px) * PAGE

    def set_chain(self, tensor, offset, address, next_site, io=None):
        """The chain's buffer: ``chain_bytes()`` at ``offset`` of ``tensor`` (one chip's device tensor over a core
        set that contains the site cores; ``address``: the L1 address of that offset; ``io``: the mesh tensor it is
        a shard of) and ``next_site(index)`` -> the site whose data the program of site ``index`` leaves there, or
        None. The range must be free on the site cores from the end of a program with a tail to the end of the
        next site's projection."""
        assert self.sfpu_proj and not self.stream_table, "the chain: the paged table, the SFPU projection"
        f32 = ttnn.float32
        io = tensor if io is None else io
        self.chain = dict(
            address=int(address),
            const=View(tensor, offset, PAGE, f32, io),
            gamma=View(tensor, offset + PAGE, self.py * PAGE, f32, io),
            w=View(tensor, offset + (1 + self.py) * PAGE, 4 * self.px * PAGE, f32, io),
        )
        self.chain_next = next_site

    # ------------------------------------------------------------------ programs
    def _cb(self, index, tensor, tile=(32, 32), dtype=ttnn.float32):
        if isinstance(tensor, View):
            cb = ttnn.cb_descriptor_from_sharded_tensor(
                index, tensor.tensor, address_offset=tensor.offset, total_size=tensor.nbytes
            )
            cb.core_ranges = self.grid
        else:
            cb = ttnn.cb_descriptor_from_sharded_tensor(index, tensor)
        fmt = ttnn.CBFormatDescriptor(
            buffer_index=index,
            data_format=dtype,
            page_size=tile[0] * tile[1] * _BYTES[dtype],
            tile=ttnn.TileDescriptor(ttnn.Tile(list(tile))),
        )
        cb.format_descriptors = [fmt]
        return cb

    def _scratch_cb(self, index, pages):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=PAGE)
        return ttnn.CBDescriptor(total_size=pages * PAGE, core_ranges=self.grid, format_descriptors=[fmt])

    def program(
        self,
        streams,
        f=None,
        params: SiteParams = None,
        y=None,
        probe=False,
        stop_after=0,
        debug=False,
        empty=False,
        norm_out: NormOut = None,
        resident=False,
        split=False,
        terms=None,
        pad=0,
        build=None,
        dead=None,
        rs_stat=False,
    ):
        """The program descriptor and its io tensors. f: post-mix; params (and y): pre-mix. debug (tests): every
        core also leaves its scratch page in self.dbg (layout.debug_from_page). norm_out: the pre-mix also applies
        the norm and hands the result to the chip's sender core (NormOut).
        resident (set_chain; params a SiteRef): the site's data is in the chain's buffer, left there by the tail
        of the program before (the caller knows that it was): it is read as L1 data, nothing is fetched.
        split (resident, with f and norm_out): the split form: the chain's buffer holds the TERMS the program
        before left (its ``terms``), not fn^T; y and self.stat are not written (the statistic is in the coefficient
        page: split_stat_to_torch).
        terms: this program's compute kernel also leaves the NEXT site's terms in the chain's buffer when its own
        work is done. "own": the next site's data are this program's own tail's to fetch (the reader's prefetch: a
        program that fetches its own site's data from the paged table); "relay": another kernel of the caller's
        program brings them and adds 0x10000 to sem_stat (``self.sem_base + 1``) on every site core when that core's
        pages are in place (norm_out's status word on the root core gets a code when a core's wait for it runs out
        after norm_out.wait_limit polls).
        build ("split" / "terms"): the size options of that build of this line (HY4_SITE_SPLIT_OS: glue not inlined,
        threads at -Os) for a program that is neither: an unsplit site without a tail whose binaries must be as
        small as theirs (a launch-ring entry). Build options only: the results are those of the default build.
        dead (resident, norm_out, the 8-row form): dict(sem, to): every site core's writer, behind its shard of x,
        adds 1 to program semaphore ``sem`` of core ``to[k]`` (NoC x | y << 16): from then on that core's resident
        data are not read again (what a kernel that writes the next entry over them waits for; the caller declares
        the semaphore on those cores).
        rs_stat (norm_out, the 8-row unsplit form without a tail; kernels/ihc_site.cpp HY4_IHC_RS_STAT; the DFly2
        drafter's row scalar, spec hy4_specs/dfly2_device_spec.md 3.4): behind the hand-over of x the site also
        derives s = rsqrt(mean(x^2) + eps) per token row from the BF16 x it handed over (eps: the norm's, the
        constants page's) and leaves the 8 scalars in FACE 1 of the statistic page of every site core (rs_to_torch),
        where rs_scale_program reads them. Off: the kernels' text as it was."""
        do_post, do_pre = f is not None, params is not None
        if rs_stat:
            assert do_pre and norm_out is not None and norm_out.block is None, "rs_stat: norm_out, the 8-row form"
            assert not split and not terms and not (probe or stop_after or empty), "rs_stat: the unsplit site alone"
        assert terms in (None, "own", "relay", "auto"), terms
        if split:
            assert resident and do_post and norm_out is not None and self.root_exchange and self.sfpu_proj
            assert self.block_unpack and not self.low_unpack and not (probe or stop_after or debug or empty)
            assert norm_out.block is None, "the split site: the 8-row form"
        if terms and terms != "auto":
            assert self.chain is not None and do_pre and self.sfpu_proj and self.block_unpack and not self.low_unpack
            assert not (probe or stop_after or empty)
            assert terms == "own" or (resident and norm_out is not None), "terms by a relay: the resident form"
        tail = None  # the site whose data this program's tail fetches into the chain's buffer
        if resident:
            assert self.chain is not None and isinstance(params, SiteRef) and do_pre
            if norm_out is not None and norm_out.gamma is None:
                assert params.table.gamma is not None, "NormOut(gamma=None) needs site_table(gammas=...)"
                import dataclasses

                norm_out = dataclasses.replace(norm_out, gamma=self.chain["gamma"])
            params = SiteParams(w=self.chain["w"], const=self.chain["const"])
        elif (
            self.chain is not None
            and isinstance(params, SiteRef)
            and not getattr(params.table, "stream", False)
            and not (probe or empty or stop_after)
        ):
            tail = self.chain_next(params.index)
            if tail is not None and not 0 <= tail < params.table.sites:
                tail = None  # (the last site of the table has no next one)
        if terms == "auto":  # (a caller that does not know whether this program has a tail: "own" when it has)
            terms = "own" if self.split and tail is not None and do_pre else None
        assert terms != "own" or tail is not None, "terms='own': a program whose reader prefetches the next site"
        assert not (rs_stat and terms), "rs_stat: a program without a tail"
        assert do_post or do_pre
        if dead is not None:
            assert resident and norm_out is not None and norm_out.block is None and len(dead["to"]) == self.K
        K = self.K
        b = self.cb_base
        CB_X, CB_XMM, CB_W, CB_F, CB_COEF, CB_CONST, CB_XCHG, CB_XCHG2, CB_COEF2, CB_STAT_IN, CB_GAMMA = (
            b + i for i in range(11)
        )
        CB_XOUT, CB_Y, CB_PART, CB_COEF_OUT, CB_STAT, CB_DBG, CB_XN = (b + i for i in range(16, 23))
        SEM_PART, SEM_STAT, SEM_COEF = (self.sem_base + i for i in range(3))
        site_dram = isinstance(params, SiteRef)
        table = params.table if site_dram else None
        gamma_dram = do_pre and norm_out is not None and norm_out.gamma is None
        stream = site_dram and getattr(table, "stream", False)
        assert not gamma_dram or (
            site_dram and (table.has_gamma if stream else table.gamma is not None)
        ), "NormOut(gamma=None) needs site_table(gammas=...)"
        io = [streams, self.coef, self.stat]
        cbs = [self._cb(CB_X, streams), self._cb(CB_COEF_OUT, self.coef), self._cb(CB_STAT, self.stat)]
        fp32_copies = [CB_X]
        f_fp32 = True
        if do_post:
            f_fp32 = f.dtype == ttnn.float32
            cbs += [self._cb(CB_F, f, dtype=f.dtype), self._cb(CB_COEF, self.coef), self._cb(CB_XOUT, streams)]
            io.append(f)
            fp32_copies += [CB_COEF] + ([CB_F] if f_fp32 else [])
        if do_pre:
            w_tile = (32, 32) if (self.mm32 or self.sfpu_proj) else (32, 16)
            w_dtype = ttnn.float32 if self.sfpu_proj else ttnn.bfloat16
            w_bytes = self.px * (4 * PAGE if self.sfpu_proj else 2048)  # fn bytes of one core
            if self.sfpu_proj:
                fp32_copies.append(CB_W)
            else:
                cbs.append(self._cb(CB_XMM, streams, tile=(32, 32) if self.mm32 else (16, 32)))
            cbs += [
                self._scratch_cb(CB_XCHG, (K + 3) // 4 if split else (K + 7) // 8),
                self._scratch_cb(CB_XCHG2, (K + 15) // 16),
                self._scratch_cb(CB_PART, 1),
            ]
            if site_dram:
                # the reader fills these from the DRAM tensors of all sites
                w_fmt = ttnn.CBFormatDescriptor(
                    buffer_index=CB_W,
                    data_format=w_dtype,
                    page_size=w_tile[0] * w_tile[1] * _BYTES[w_dtype],
                    tile=ttnn.TileDescriptor(ttnn.Tile(list(w_tile))),
                )
                cbs += [
                    ttnn.CBDescriptor(total_size=w_bytes, core_ranges=self.grid, format_descriptors=[w_fmt]),
                    self._scratch_cb(CB_CONST, 1),
                ]
                io += [table.w] + ([] if stream else [table.const])
            else:
                cbs += [self._cb(CB_W, params.w, tile=w_tile, dtype=w_dtype), self._cb(CB_CONST, params.const)]
                io += [params.w, params.const]
            fp32_copies += [CB_CONST, CB_XCHG, CB_XCHG2]
            if self.root_exchange:
                cbs.append(self._cb(CB_COEF2, self.coef))
                fp32_copies.append(CB_COEF2)
            if not probe and not split:
                cbs.append(self._cb(CB_Y, y, dtype=y.dtype))
                io.append(y)
            if terms:
                # the next site's fn^T pages in the chain's range as the tail's input, the same range as its output
                # (G and the partials page over them), and the reader's one-page signal
                CB_TW, CB_TG, CB_TSIG = b + 11, b + 12, b + 13
                cbs += [
                    self._cb(CB_TW, self.chain["w"]),
                    self._cb(CB_TG, self.chain["w"]),
                    ttnn.CBDescriptor(
                        total_size=64,
                        core_ranges=self.grid,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(buffer_index=CB_TSIG, data_format=ttnn.float32, page_size=64)
                        ],
                    ),
                ]
                io.append(self.chain["w"])
                fp32_copies.append(CB_TW)
            if norm_out is not None:
                assert self.root_exchange and not probe and stop_after == 0 and not empty
                assert split or y.dtype == ttnn.float32, "the norm reads y back as fp32"
                cbs += [
                    self._cb(CB_STAT_IN, self.stat),
                    self._scratch_cb(CB_GAMMA, self.py) if gamma_dram else self._cb(CB_GAMMA, norm_out.gamma),
                    self._cb(CB_XN, norm_out.xn, dtype=ttnn.bfloat16),
                ]
                io += ([] if gamma_dram and stream else [table.gamma if gamma_dram else norm_out.gamma]) + [norm_out.xn]
                fp32_copies += [CB_STAT_IN, CB_GAMMA, CB_Y]
            if debug:
                if self.dbg is None:
                    self.dbg = self._pages(torch.zeros(32, 32 * K), ttnn.float32)
                cbs.append(self._cb(CB_DBG, self.dbg))
                io.append(self.dbg)
        ct = [
            ("cb_x", CB_X),
            ("cb_xmm", CB_XMM),
            ("cb_w", CB_W),
            ("cb_f", CB_F),
            ("cb_coef", CB_COEF),
            ("cb_const", CB_CONST),
            ("cb_xchg", CB_XCHG),
            ("cb_xchg2", CB_XCHG2),
            ("cb_xout", CB_XOUT if do_post else CB_COEF_OUT),
            ("cb_y", CB_Y),
            ("cb_part", CB_PART),
            ("cb_coef_out", CB_COEF_OUT),
            ("cb_stat", CB_STAT),
            ("cb_dbg", CB_DBG),
            ("cb_coef2", CB_COEF2),
            ("num_cores", K),
            ("x_pages", self.px),
            ("do_post", int(do_post)),
            ("do_pre", int(do_pre)),
            ("probe", int(probe)),
            ("f_fp32", int(f_fp32)),
            ("sem_part", SEM_PART),
            ("sem_stat", SEM_STAT),
            ("sem_coef", SEM_COEF),
            ("root_exchange", int(self.root_exchange)),
            ("stop_after", stop_after),
            ("debug", int(debug)),
            ("block_unpack", int(self.block_unpack)),
            ("low_unpack", int(self.low_unpack)),
            ("mm32", int(self.mm32)),
            ("site_dram", int(site_dram)),
            ("sfpu_proj", int(self.sfpu_proj)),
            ("empty_program", int(empty)),
            ("norm_out", int(norm_out is not None)),
            ("gamma_dram", int(gamma_dram)),
            ("cb_stat_in", CB_STAT_IN),
            ("cb_gamma", CB_GAMMA),
            ("cb_xn", CB_XN),
            ("norm_wait_limit", norm_out.wait_limit if norm_out is not None else 0),
            ("fetch2", int(site_dram and do_pre and self.fetch2)),
            ("stream_table", int(bool(stream))),
            ("prefetch", int(tail is not None)),
        ]
        config = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for cb in fp32_copies:
            modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
        config.unpack_to_dest_mode = modes
        root, first, last = self.noc[0], self.noc[0], self.noc[-1]
        peers = [v for p in self.noc for v in (p.x, p.y)]
        reader_ct, site_args, tail_args = [], lambda k: [], lambda k: []
        if stream:
            assert 0 <= params.index < table.sites and self.stream_table, "a stream table: IhcSite(stream_table=True)"
            assert table.run_bytes == (1 + self.py + 4 * self.px) * PAGE and table.slots == -(-K // self.STREAM_BANKS)
            banks = self.STREAM_BANKS
            site_args = lambda k: [
                table.w.buffer_address(),
                k % banks,
                (params.index * table.slots + k // banks) * table.run_bytes,
            ]
        elif site_dram:
            assert not self.stream_table, "IhcSite(stream_table=True) reads stream tables (its own site_table)"
            assert 0 <= params.index < table.sites
            reader_ct = list(ttnn.TensorAccessorArgs(table.w).get_compile_time_args())
            reader_ct += list(ttnn.TensorAccessorArgs(table.const).get_compile_time_args())
            if gamma_dram:
                reader_ct += list(ttnn.TensorAccessorArgs(table.gamma).get_compile_time_args())
            per_page = 4 if self.sfpu_proj else 1  # fn pages per streams page
            pages = per_page * self.C // 32  # fn pages of one site
            g_pages = self.C // 4 // 32  # rows pages of one site's gamma
            copies = getattr(table, "const_copies", 1)
            assert copies == (K if self.fetch2 else 1), "the site table was made by a site of another fetch2"
            # (the tail's arguments behind the site's own: where to, the other site's fn^T, constants and gamma pages)
            tail_args = lambda k: (
                []
                if tail is None
                else [
                    self.chain["address"],
                    tail * pages + k * per_page * self.px,
                    tail * copies + (k if copies > 1 else 0),
                ]
                + ([tail * g_pages + k * self.py] if gamma_dram else [])
            )
            site_args = lambda k: [
                table.w.buffer_address(),
                table.const.buffer_address(),
                params.index * pages + k * per_page * self.px,
                params.index * copies + (k if copies > 1 else 0),
            ] + ([table.gamma.buffer_address(), params.index * g_pages + k * self.py] if gamma_dram else [])
        fetch_half = site_dram and do_pre and self.fetch2
        shard = self.py * 2048  # a core's BF16 shard of the rows
        blocked = norm_out is not None and do_pre and norm_out.block is not None
        if blocked:  # (row blocks: the staging holds [8 * blocks, 32] tiles; two more arguments)
            assert norm_out.blocks == 2 and 0 <= norm_out.block < norm_out.blocks, (norm_out.block, norm_out.blocks)
            shard *= norm_out.blocks
        ready2 = norm_out is not None and do_pre and bool(norm_out.sender2)
        if ready2:
            assert not blocked and 0 < norm_out.split < K, "two sender cores: the 8-row form, a split inside the site"
        second = lambda k: ready2 and k >= norm_out.split
        own_hub = norm_out is not None and do_pre and bool(norm_out.own_hub)
        if own_hub:
            assert not blocked and not ready2, "the own copy by the site cores: the 8-row form with one sender"
        norm_args = lambda k: (
            []
            if norm_out is None or not do_pre
            else [
                norm_out.sender2 if second(k) else norm_out.sender,
                norm_out.staging2 + (k - norm_out.split) * shard if second(k) else norm_out.staging + k * shard,
                norm_out.ready,
                norm_out.ready_bit,
                norm_out.gather,
                norm_out.status,
                norm_out.stamps,
            ]
            + ([norm_out.gather_core, K * norm_out.blocks] if blocked else [])
            # (site core 0 makes both ops ready: split > 0, so its own sender is the first)
            + ([norm_out.sender2, norm_out.ready2, norm_out.ready_bit2] if ready2 else [])
            + ([norm_out.own_hub, norm_out.own_x + k * shard, norm_out.own_count] if own_hub else [])
        )
        per_core = PerCoreRuntimeArgsDescriptor(
            ncrisc_args=[
                (
                    c,
                    [int(k == 0), first.x, first.y, last.x, last.y] + site_args(k) + tail_args(k)
                    # (terms by a relay: the resident form has no site arguments; argument 5 is the status word)
                    + ([norm_out.status] if terms == "relay" else []),
                )
                for k, c in enumerate(self.cores)
            ],
            # (fetch2: the writer's two arguments for its half of the fetch, behind the norm's)
            brisc_args=[
                (
                    c,
                    [k, root.x, root.y]
                    + peers
                    + norm_args(k)
                    + ((site_args(k) if stream else site_args(k)[0:3:2]) if fetch_half else [])
                    + ([int(dead["to"][k])] if dead is not None else [])
                    # (rs_stat: the statistic page's L1 address, the last argument: HY4_IHC_RS_STAT's value)
                    + ([self.stat_address()] if rs_stat else []),
                )
                for k, c in enumerate(self.cores)
            ],
            trisc_args=[(c, [int(k == 0)]) for k, c in enumerate(self.cores)],
        )
        _build = build or ("split" if split else ("terms" if terms else None))  # (which of this line's builds)
        assert _build in (None, "split", "terms"), _build
        _up_os = self.all_os | (self.split_os[_build] if _build else 0)
        _nt = self.all_nt or (bool(_build) and self.split_nt[_build])
        kernel = UnifiedKernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=self.grid,
            ncrisc_compile_time_args=reader_ct,
            brisc_compile_time_args=reader_ct if fetch_half and not stream else [],
            ncrisc_named_compile_time_args=ct,
            brisc_named_compile_time_args=ct,
            trisc_named_compile_time_args=ct,
            trisc_compute_config=config,
            per_core_runtime_args_descriptor=per_core,
            defines=([("HY4_IHC_ROW_BLOCK", str(norm_out.block))] if blocked else [])
            + ([("HY4_IHC_READY2", "1")] if ready2 else [])
            + ([("HY4_IHC_OWN_HUB", "1")] if own_hub else [])
            + ([("HY4_IHC_SPLIT", "1")] if split else [])
            + (
                [
                    ("HY4_IHC_DEAD", f"{int(dead['sem'])}u"),
                    (
                        "HY4_IHC_DEAD_ARG",
                        str(
                            3
                            + 2 * K
                            + len(norm_args(0))
                            + (len(site_args(0) if stream else site_args(0)[0:3:2]) if fetch_half else 0)
                        ),
                    ),
                ]
                if dead is not None
                else []
            )
            + ([("HY4_IHC_UP_OS", str(_up_os))] if _up_os else [])
            + ([("HY4_IHC_NT", "1")] if _nt else [])
            + ([("HY4_IHC_PAD", str(int(pad)))] if pad else [])
            + (
                [
                    ("HY4_IHC_TERMS", "2" if terms == "relay" else "1"),
                    ("HY4_IHC_CB_TW", str(b + 11)),
                    ("HY4_IHC_CB_TG", str(b + 12)),
                    ("HY4_IHC_CB_TSIG", str(b + 13)),
                ]
                if terms
                else []
            )
            # (the compute part built for size: kernels/ihc_site.cpp; read when the program is built)
            + (
                [("HY4_IHC_OPT_SIZE", os.environ.get("HY4_IHC_OPT_SIZE", os.environ.get("HY4_OPT_SIZE")))]
                if os.environ.get("HY4_IHC_OPT_SIZE", os.environ.get("HY4_OPT_SIZE"))
                else []
            )
            + ([("HY4_IHC_FETCH_STAMPS", f"{int(self.fetch_stamps)}u")] if self.fetch_stamps is not None else [])
            + (
                [
                    (
                        "HY4_IHC_RS_STAT",
                        str(
                            3
                            + 2 * K
                            + len(norm_args(0))
                            + (len(site_args(0) if stream else site_args(0)[0:3:2]) if fetch_half else 0)
                            + (1 if dead is not None else 0)
                        ),
                    )
                ]
                if rs_stat
                else []
            ),
        )
        semaphores = [
            ttnn.SemaphoreDescriptor(int(SEM_PART), ttnn.CoreType.WORKER, self.grid, 0),
            ttnn.SemaphoreDescriptor(int(SEM_STAT), ttnn.CoreType.WORKER, self.grid, 0),
            ttnn.SemaphoreDescriptor(int(SEM_COEF), ttnn.CoreType.WORKER, self.grid, 0),
        ]
        descriptor = ttnn.ProgramDescriptor(
            kernels=kernel.get_kernel_descriptors().kernels, semaphores=semaphores, cbs=cbs
        )
        io = [t.io if isinstance(t, View) else t for t in io]
        return io, descriptor

    def pre(self, streams, params: SiteParams, y=None, stop_after=0, debug=False):
        """streams -> y (returned), with self.stat and self.coef updated."""
        y = y if y is not None else self.empty_rows()
        _run(*self.program(streams, params=params, y=y, stop_after=stop_after, debug=debug))
        return y

    def empty(self, streams, f, params, y):
        """The post + pre program with kernels that return at once (its launch cost on the site cores)."""
        _run(*self.program(streams, f=f, params=params, y=y, empty=True))

    def post(self, streams, f):
        """streams += post * F with the coefficients of the last pre (self.coef), in place."""
        _run(*self.program(streams, f=f))
        return streams

    def post_pre(self, streams, f, params: SiteParams, y=None, stop_after=0, debug=False):
        """post of the sublayer whose output is ``f``, then pre of the site ``params``. Returns y."""
        y = y if y is not None else self.empty_rows()
        _run(*self.program(streams, f=f, params=params, y=y, stop_after=stop_after, debug=debug))
        return y

    def debug_to_torch(self, core: int = 0) -> dict:
        """Core ``core``'s intermediates of the last pre run with debug=True (layout.debug_from_page)."""
        page = self._matrix(self.dbg)[:, 32 * core : 32 * core + 32]
        out = layout.debug_from_page(page, self.lanes)
        if self.mm32 or self.sfpu_proj:
            out["proj"] = out["part_mix"]  # the projection is accumulated outside the scratch page
        if self.root_exchange:
            # the root core keeps the mixes and pre | post in the free half of its coefficient page
            coef = self._matrix(self.coef)[:, :32]
            out["mix"] = layout._cells(coef, 16 + 0, 1, self.lanes)
            out["g"] = layout._cells(coef, 16 + 2, 1, self.lanes)
        return out

    def probe(self, page: torch.Tensor, const: torch.Tensor):
        """Run the SFPU probe (kernels/ihc_sfpu.hpp probe_cells) on one page per core; returns core 0's
        (coefficient page, statistic page)."""
        x = self._pages(page.repeat(1, self.C // 32), ttnn.float32)
        params = SiteParams(
            w=self._pages(torch.zeros(32, self.C), ttnn.bfloat16),
            const=self._pages(const.repeat(1, self.K), ttnn.float32),
        )
        _run(*self.program(x, params=params, probe=True))
        return self._matrix(self.coef)[:, :32], self._matrix(self.stat)[:, :32]


def probe_pages():
    """The probe's input pages: distinct values, small enough for rsqrt and sigmoid to be checked on them."""
    index = (32 * torch.arange(32).reshape(32, 1) + torch.arange(32).reshape(1, 32)).float()
    return 0.5 + index / 256.0, 100.0 + index


def probe_device(device) -> dict:
    """What the SFPU probe finds on the device:
        lanes        which columns one SFPU register loads: "half" or "evenodd" (layout.SFPU_LANES)
        unpack_high  whether the unpacker writes fp32 pages into DEST slots above 3 (if not: IhcSite(low_unpack=True))
    On the mock Galaxy nothing runs: the documented values."""
    site = IhcSite(device, IHCConfig(dim=128), num_cores=1, sfpu_proj=False)
    page, const = probe_pages()
    out, _ = site.probe(page, const)
    if os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        return {"lanes": layout.SFPU_LANES, "unpack_high": True}
    same = tuple(c for c in range(16) if torch.equal(out[0:4, c], page[0:4, c]))
    lanes = {tuple(range(8)): "half", tuple(range(0, 16, 2)): "evenodd"}.get(same)
    assert lanes is not None, f"SFPU probe: unit 0 came back on columns {same}"
    high = torch.equal(layout.unit_get(out, 5, lanes), layout.unit_get(const, 0, lanes))
    return {"lanes": lanes, "unpack_high": high}


def probe_projection(device, lanes: str, low_unpack: bool) -> dict:
    """The fn projection on the device against the host, on one core and 128 columns, for both forms of the
    matmul: {"mm16": relative error of the [16, 32] x [32, 16] form, "mm32": of the full-tile form}."""
    cfg = IHCConfig(dim=128)
    g = torch.Generator().manual_seed(77)
    fn = (torch.randn(8, cfg.n * cfg.dim, generator=g) * 0.02).to(torch.bfloat16).float()
    x = torch.randn(layout.ROWS, cfg.n, cfg.dim, generator=g)
    ref = x.reshape(layout.ROWS, -1).double() @ fn.double().t()
    found = {}
    for name, mm32 in (("mm16", False), ("mm32", True)):
        site = IhcSite(device, cfg, num_cores=1, lanes=lanes, low_unpack=low_unpack, mm32=mm32, sfpu_proj=False)
        params = site.site_params(fn, torch.zeros(8), torch.ones(2))
        site.pre(site.streams_to_device(x), params, debug=True)
        if os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
            found[name] = 0.0
            continue
        dev = site.debug_to_torch(0)["part_mix"].double()
        found[name] = ((dev - ref).norm() / ref.norm()).item()
    return found


def detect_lanes(device) -> str:
    return probe_device(device)["lanes"]


# ---------------------------------------------------------------------- golden
def golden_pre(cfg: IHCConfig, fn, base, scale, x: torch.Tensor):
    """reference.ihc.IHCWrap.hc_pre on x [T, 4, C] plus the RMSNorm statistic of its result.

    Returns (y [T, C], pre [T, 4], post [T, 4], inv_rms [T]), fp32."""
    wrap = IHCWrap(cfg)
    wrap.fn.data, wrap.base.data, wrap.scale.data = fn.float(), base.float(), scale.float()
    with torch.no_grad():
        pre, post = wrap.parametrize(x.float().unsqueeze(0))
        y, _ = wrap.hc_pre(x.float().unsqueeze(0))
    y = y[0]
    inv_rms = torch.rsqrt(y.pow(2).mean(-1) + cfg.norm_eps)
    return y, pre[0], post[0], inv_rms


def golden_post(cfg: IHCConfig, x: torch.Tensor, f: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    """reference.ihc.IHCWrap.hc_post: x [T, 4, C], f [T, C], post [T, 4] -> [T, 4, C]."""
    wrap = IHCWrap(cfg)
    with torch.no_grad():
        return wrap.hc_post(f.float().unsqueeze(0), x.float().unsqueeze(0), post.float().unsqueeze(0))[0]
