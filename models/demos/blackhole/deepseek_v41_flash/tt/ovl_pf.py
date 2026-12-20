# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Weight prefetch hosted by an earlier latency-bound program (DSV41_OVL_PFHOST=1, call time; default off).

The attention-side fused-tail call_post (tt/fuse_tail_ar.py) carries two prefetch jobs (tt/kft_fpf.py: the FFN mHC front's projection
blocks, 2.6 MB, and the router's K slices, 3.9 MB). Those 6.5 MB bound the call_post on the DRAM (B=8: 25.9 us against the 17.1 us of the
MoE-side call_post, which carries 2.6 MB), while the attention front (af_minbyte_fused, ~32 us with the DRAM ~45 % busy and ~75 of 120
cores idle) runs two programs earlier. With the switch the layer posts both jobs before the attention; af_minbyte_fused allocates their
L1 buffers and runs a guest kernel (ovl_kernels/ovl_pf.cpp) on every job core it leaves idle on every chip. The job cores it uses stay
with the call_post (same buffer, its own share of the pages). The readers of the buffers (mhc_proj5_reader KFT_FPF, router_mm_reader
KFT_RPF) are unchanged: same pages in the same L1 buffers, so the outputs are bit-identical; only the time the pages are read moves.

L1: the buffers are taken from the attention front on instead of from the call_post on (64 KiB per job core; the attention-side
programs in between keep >= 780 KiB of room per core, fz_tail l1probe). As in kf_tail's fix, the FFN front's outputs are allocated
before them, so nothing that is still live at moe_compute sits below a freed buffer.

Knobs (call time, timing only): DSV41_OVL_PF_DELAY_NS (wait before the first read; default 0), DSV41_OVL_PF_INFLIGHT (pages in flight
per guest core; default 0 = all).
"""

import os

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ovl_kernels")
_POSTED = (
    {}
)  # id(mesh) -> state: {"jobs": [job or None], "hosted": [None | set of hosted cores], "bufs": [buf or None]}
CLK_MHZ = 1350


def enabled():
    return os.environ.get("DSV41_OVL_PFHOST", "0") == "1"


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def used_cores(prog):
    """logical cores holding a kernel or a CB of ``prog``"""
    used = set()
    for rs in [k.core_ranges for k in prog.kernels] + [c.core_ranges for c in prog.cbs]:
        for r in rs.ranges():
            for x in range(r.start.x, r.end.x + 1):
                for y in range(r.start.y, r.end.y + 1):
                    used.add((x, y))
    return used


_SEEN = set()


def warm(key):
    """False on the first call of ``key`` (a layer at a row count), True after. The first forward of a layer allocates its programs'
    persistent L1 (fused-tail landing / receive buffers, QKS state, ...) where it would without this switch: buffers this module
    allocates earlier than the call_post would push those below them, and with them the moe_compute output shard (CB clash).
    """
    if key in _SEEN:
        return True
    _SEEN.add(key)
    return False


def post(md, jobs):
    """the layer: these call_post jobs (None entries kept for position) may be hosted by the next host program"""
    drop(md)
    if any(j is not None for j in jobs):
        _POSTED[id(md)] = dict(jobs=list(jobs), hosted=[None] * len(jobs), bufs=[None] * len(jobs))


def pending(md):
    st = _POSTED.get(id(md))
    return st is not None and all(h is None for h in st["hosted"])


def split(jobs, busy):
    """-> [(guest cores, rest cores)] per job: the job's cores that no host kernel / CB uses (``busy``: union over the chips' programs)"""
    out = []
    for j in jobs:
        if j is None:
            out.append((set(), set()))
            continue
        cs = set(j["bases"])
        out.append((cs - busy, cs & busy))
    return out


def guest(jobs, cores_of, delay_ns=None, inflight=None):
    """the guest KernelDescriptor: job k copies its pages on cores_of[k]; one kernel on the union of those cores"""
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set

    js = [j for j in jobs if j is not None]
    assert 1 <= len(js) <= 2, len(js)
    allc = sorted({c for k, j in enumerate(jobs) if j is not None for c in cores_of[k]}, key=lambda c: (c[1], c[0]))
    ct, cm = [], []
    for j in js:
        ct += [j["count"], j["page"], j["stride"]] + _acc(j["src"])
        cm += [j["src"].buffer_address(), j["buf"].buffer_address()]
    rt = ttnn.RuntimeArgs()
    for cx, cy in allc:
        rt[cx][cy] = [
            j["bases"][(cx, cy)] if (cx, cy) in cores_of[k] else 0xFFFFFFFF for k, j in enumerate(jobs) if j is not None
        ]
    delay_ns = int(os.environ.get("DSV41_OVL_PF_DELAY_NS", "0") or 0) if delay_ns is None else delay_ns
    inflight = int(os.environ.get("DSV41_OVL_PF_INFLIGHT", "0") or 0) if inflight is None else inflight
    defines = [("OVL_PF", str(len(js))), ("OVL_PF_INFLIGHT", str(inflight))]
    if delay_ns > 0:
        defines.append(("OVL_PF_DELAY_CYC", str(delay_ns * CLK_MHZ // 1000)))
    return (
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/ovl_pf.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=_merged_set(allc),
            compile_time_args=ct,
            runtime_args=rt,
            common_runtime_args=cm,
            defines=defines,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        allc,
    )


def signature(jobs, cores_of):
    """what the guest adds to a host program's hash (buffer / source addresses are common runtime args)"""
    return tuple(
        (j["kind"], j["count"], j["page"], j["stride"], tuple(_acc(j["src"])), tuple(sorted(cores_of[k])))
        for k, j in enumerate(jobs)
        if j is not None
    ) + (os.environ.get("DSV41_OVL_PF_DELAY_NS", "0"), os.environ.get("DSV41_OVL_PF_INFLIGHT", "0"))


def _pad(md):
    """a DSV41_OVL_PF_PAD_KB (default 32) KiB-per-bank L1 block taken right above the buffers and freed right after them: the L1 tensors
    the attention allocates after this point (and keeps past moe_compute) land in that hole, above the buffers, where they would sit
    without the switch. Under the buffers they would push moe_compute's output shard into its static CBs once the buffers are gone.
    """
    kb = int(os.environ.get("DSV41_OVL_PF_PAD_KB", "32") or 0)
    if kb <= 0:
        return None
    g = md.compute_with_storage_grid_size()
    tiles = (kb * 1024 // 2048) * int(g.x) * int(g.y)  # bf16 tiles, interleaved over every bank
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 32 * tiles]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.L1_MEMORY_CONFIG
    )


def host(md, progs):
    """the host program (one ProgramDescriptor per chip coordinate in ``progs``) takes the posted jobs: their L1 buffers are allocated
    here and each job's idle cores get the guest kernel. -> (progs with the guest merged in, extra io tensors) or (progs, []) when
    nothing is posted or no job core is idle."""
    st = _POSTED.get(id(md))
    if st is None or not pending(md):
        return progs, []
    from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _hash

    busy = set()
    for p in progs.values():
        busy |= used_cores(p)
    parts = split(st["jobs"], busy)
    jobs = [j if (j is not None and parts[k][0]) else None for k, j in enumerate(st["jobs"])]
    if all(j is None for j in jobs):
        return progs, []
    pad = _pad(md)
    for k, j in enumerate(jobs):
        if j is not None:
            buf = kft_fpf.new_buffer(
                md, j
            )  # the whole job's buffer, in job order (front, then router) as the call_post allocates them
            st["bufs"][k] = buf
            st["jobs"][k] = dict(j, buf=buf)
            jobs[k] = st["jobs"][k]
            st["hosted"][k] = parts[k][0]
    if pad is not None:
        ttnn.deallocate(pad)
    cores_of = [parts[k][0] if j is not None else set() for k, j in enumerate(jobs)]
    g, _ = guest(jobs, cores_of)
    sig = signature(jobs, cores_of)
    out = {}
    for coord, p in progs.items():
        m = ttnn.merge_program_descriptors([p, ttnn.ProgramDescriptor(kernels=[g], semaphores=[], cbs=[])])
        m.custom_program_hash = _hash(0x0F1, p.custom_program_hash, sig)
        out[coord] = m
    extra = [t for j in jobs if j is not None for t in (j["src"], j["buf"])]
    dump_l1(md, "host " + " ".join(f"{j['kind']}@{j['buf'].buffer_address()}" for j in jobs if j is not None))
    for k, j in enumerate(jobs):
        if j is not None and not parts[k][1]:
            kft_fpf.arm(md, j, j["buf"])  # every page is the host's: ready for its reader once the host has run
    return out, extra


def collect(md, jobs):
    """the call_post's jobs after a host ran: a fully hosted job -> None (already armed), a partly hosted one -> its remaining cores
    with the host's buffer, an unhosted one -> unchanged (the call_post allocates its buffer as before). Clears the posted state.
    """
    st = _POSTED.pop(id(md), None)
    if st is None:
        return list(jobs)
    out = []
    for k, j in enumerate(jobs):
        h = st["hosted"][k] if k < len(st["hosted"]) else None
        if j is None or h is None:
            out.append(j)
            continue
        hj = st["jobs"][k]
        rest = {c: b for c, b in hj["bases"].items() if c not in h}
        out.append(dict(hj, bases=rest) if rest else None)
    return out


def drop(md):
    """forget a posted state no call_post collected (a fully hosted buffer stays armed for its reader; a partly hosted one is freed:
    its remaining pages were never read)"""
    st = _POSTED.pop(id(md), None)
    if st is None:
        return
    for k, buf in enumerate(st["bufs"]):
        h = st["hosted"][k]
        if buf is not None and h is not None and set(st["jobs"][k]["bases"]) - h:
            ttnn.deallocate(buf)


def settle(md, jobs):
    """after the call_post: free the host's buffer of a collected job the call_post did not take (it dropped the job, e.g. a remaining
    core holds a reducer): no reader may see a partly filled buffer"""
    from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf

    for j in jobs:
        if j is None or j.get("buf") is None:
            continue
        got = kft_fpf._ARMED.get((id(md), j["kind"]))
        if got is None or got[1] is not j["buf"]:
            ttnn.deallocate(j["buf"])


_DUMPS = [0]


def dump_l1(md, tag):
    """DSV41_OVL_L1DUMP=<n> (diagnostics): the first n calls print the allocated L1 blocks (base-relative address, size), highest first"""
    n = int(os.environ.get("DSV41_OVL_L1DUMP", "0") or 0)
    if _DUMPS[0] >= n:
        return
    _DUMPS[0] += 1
    mv = ttnn.get_memory_view(md, ttnn.BufferType.L1)
    blocks = sorted(
        (int(b["address"]), int(b["size"]))
        for b in mv.block_table
        if str(b.get("allocated", "")).lower() in ("yes", "true", "1")
    )
    print(f"OVL_L1DUMP {tag} #{_DUMPS[0]} " + " ".join(f"{a}+{s}" for a, s in reversed(blocks)), flush=True)
