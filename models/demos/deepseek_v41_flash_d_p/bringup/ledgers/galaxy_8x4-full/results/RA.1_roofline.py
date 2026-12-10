# RA.1 (owner 2026-12-10): per-op roofline of one 8192-token chunk (4x2k steady), per chip, galaxy 8x4 (32 BH chips).
# Input: per-call rows (layer interval, section, op, per-chip shape, calls, ms on the ladder's slowest chip, max cores)
# extracted from the WD.4 record (serving cut, layers 0-20) and the RA.1 record (DECODER_SKIP=off, layers 0-39).
# python3 RA.1_roofline.py <rows.json> -> RA.1_tables.md (stdout)
#
# Constants (each with its source; see RA.1_report.md "Assumptions"):
F = 1.35e9  # Hz AICLK: device-reported clock in the WD.4 record (meta.ghz 1.3509); under load the stamps give 1.31 (WD.4)
FPU_HIFI2 = 2 * 32**3 / 32  # FLOP/cycle/core: a 32x32x32 tile MAC = 32 cycles at HiFi2 (owner) -> 2048
FPU_LOFI = 2 * FPU_HIFI2  # LoFi = one pass instead of two (inference; tech_reports/GEMM_FLOPS)
MM_CORES_MAX = 110  # Galaxy rule: at most 110 cores run matmul at a time
DRAM = 512e9  # B/s a chip: 8 GDDR6 channels x 64 GB/s (tech_reports/CCLs/CCL_bandwidth.md)
LINK = 25e9  # B/s a link a direction: BH Galaxy links at half the 50 GB/s rate (CCL_bandwidth.md)
LINKS = 2  # links a neighbour a direction (DS41-315: 2 fabric links a direction)
AX = 2 * LINKS * LINK  # egress B/s on one mesh axis (both ring directions): 100 GB/s
HOPS8, HOPS4 = 2.0, 1.0  # mean hops to a uniform destination on an 8-ring / 4-ring (torus XY)
PCIE_X1, PCIE_X8 = 3.94e9, 31.5e9  # Gen5 x1 (28 chips) / x8 (4 chips): sysfs current_link_* on bh-glx-110-c10u02

BF16, BFP8, BFP4 = 2.0, 1088 / 1024, 576 / 1024
ROWS = 256  # tokens a chip (8192 / 32)
H, I, E_CHIP, K = 5120, 2304, 12, 6
TOPK, WIN = 512, 128


def mm(flop, nbytes, cores, fid="hifi2"):
    rate = (FPU_HIFI2 if fid == "hifi2" else FPU_LOFI) * min(cores, MM_CORES_MAX) * F
    return {"FPU": flop / rate * 1e3, "DRAM": nbytes / DRAM * 1e3}


def dram(nbytes):
    return {"DRAM": nbytes / DRAM * 1e3}


def link(nbytes_axis8, nbytes_axis4=0.0):
    return {"link": max(nbytes_axis8 * HOPS8, nbytes_axis4 * HOPS4) / AX * 1e3}


def hist_rows(pos):  # compressed rows (ratio 2) of a 4x2k chunk's history at position pos
    return pos // 2


def roofline(sec, op, shape, pos, cores):
    """{bound: ms} for one call, or None (no model: counted as 'small ops')."""
    o = op.replace("bringup.ds41.", "").replace("moe_block.", "")
    a2a = 6 * ROWS * H * BF16 * 31 / 32  # a chip's dispatched (or combined) token rows, bytes
    if o == "grouped_matmul" and shape.startswith("256x1280"):  # wq_b
        return mm(2 * ROWS * 1280 * 32768, 32768 * 1280 * BFP8 + ROWS * 1280 * BFP8 + ROWS * 32768 * BF16, cores)
    if o == "grouped_matmul" and shape.startswith("8x256x4096"):  # wo_a, 8 groups 4096 -> 1024
        return mm(
            2 * ROWS * 4096 * 1024 * 8, 8 * 4096 * 1024 * BFP8 + 8 * ROWS * 4096 * BFP8 + ROWS * 8192 * BFP8, cores
        )
    if o == "linear" and shape.startswith("256x8192"):  # wo_b
        return mm(2 * ROWS * 8192 * H, 8192 * H * BFP8 + ROWS * 8192 * BFP8 + ROWS * H * BF16, cores)
    if o == "linear" and shape.startswith("256x5120 bfp8 · 5120x1792"):  # q_a / indexer q_a
        return mm(2 * ROWS * H * 1792, H * 1792 * BFP8 + ROWS * H * BFP8 + ROWS * 1792 * BF16, cores)
    if o == "linear" and shape.startswith("256x1280 bfp8 · 1280x4096"):  # indexer wq_b
        return mm(2 * ROWS * 1280 * 4096, 1280 * 4096 * BFP8 + ROWS * 4096 * BF16, cores)
    if o == "linear" and shape.startswith("256x5120 bf16 · 5120x1024"):  # compressor wkv + wgate (bf16)
        return mm(2 * ROWS * H * 1024, H * 1024 * BF16 + ROWS * H * BF16 + ROWS * 1024 * BF16, cores)
    if o == "rotary_embedding_indexed":
        n = 1
        for d in shape.split(" ")[0].split("x"):
            n *= int(d)
        return dram(2 * n * BF16)
    if o == "sparse_sdpa":
        hist = int(shape.split(" · ")[1].split("x")[0]) > 1408
        keys = TOPK + WIN if hist else WIN
        flop = 4 * 64 * ROWS * keys * 512  # QK + PV, MQA head_dim 512
        kv = ROWS * TOPK * 320 if hist else 0  # each row's 512 picks, no reuse between rows (assumed)
        return mm(flop, 2 * 64 * ROWS * 512 * BF16 + kv + 1408 * 512 * BF16, cores)
    if o == "mhc_post":
        return dram(ROWS * H * BF16 * 2 + 2 * ROWS * 4 * H * BF16)  # x + collapsed out, streams in + out
    if o == "mhc_pre_pack" and "25600" in shape:  # engram add
        return dram(ROWS * 20480 * BF16 * 2 + ROWS * 25600 * BF16)
    if o in ("mhc_pre_pack", "mhc_pre") or (o == "matmul" and shape.startswith("256x20480")):
        return dram(ROWS * 20480 * BF16)
    if o == "experimental.minimal_matmul":  # engram kv 1024 rows (a mesh row's tokens / TP) x 6144 -> 6400
        return mm(2 * 1024 * 6144 * 6400, 6144 * 6400 * BFP8 + 1024 * 6144 * BFP8 + 1024 * 6400 * BF16, cores)
    if o.startswith("experimental.all_to_all_async"):  # engram kv rows over the TP ring (4)
        return link(0, 1024 * 6400 * BF16 * 3 / 4)
    if o == "high_bw_all_gather":
        a, b = shape.split(" · ")
        dims = [int(x) for x in b.split(" ")[0].split("x")]
        out = dims[0] * dims[1] * (4 if "fp32" in b else BFP8 if "bfp8" in b else BF16)
        n = dims[0] // int(a.split("x")[0])  # ring all-gather: (n-1)/n of the output in over both directions
        dirs = 4 if n == 32 else 2  # whole-mesh gather: both axes
        return {"link": out * (n - 1) / n / (dirs * LINKS * LINK) * 1e3}
    if o == "moe_head":  # shared expert (1024 rows x its 576 columns, LoFi bfp8) + router (1024 x 1280 x 384)
        flop = 2 * 1024 * H * 576 * 3 + 2 * 1024 * 1280 * 384
        r = mm(flop, 3 * H * 576 * BFP8 + 384 * 1280 * BF16 + 1024 * 1280 * BF16 + 1024 * 1280 * BF16, cores, "lofi")
        r.update(link(0, 2 * 1024 * H * BF16 * 3 / 4))  # x all-gather + down reduce-scatter over the TP ring (README)
        return r
    if o == "sparse_dispatch_2d":
        return link(a2a, a2a)
    if o == "routed_experts_combine":  # 12 experts bfp4 weights, uniform load, LoFi; + the combine's return sends
        r = mm(1536 * 2 * 3 * H * I, E_CHIP * 3 * H * I * BFP4 + 2 * 1536 * H * BF16, cores, "lofi")
        r.update(link(a2a, a2a))
        return r
    if o == "moe_tail":  # tilize y_own + the shared expert's owner rows over the TP ring
        r = dram(3 * ROWS * H * BF16)
        r.update(link(0, 1024 * 1280 * BF16 * 3 / 4))
        return r
    if o == "ring_indexer_score":  # 32 heads x 256 rows x keys x 128, exact LoFi; keys = compressed history
        keys = int(shape.split(" · ")[1].split("x")[0])
        keys = hist_rows(pos) if keys == 524288 else keys  # (ring capacity; valid = history / 2)
        return mm(2 * 32 * ROWS * keys * 128, keys * 128 * BFP8, cores, "lofi")
    if o in ("scatter", "to_layout", "typecast", "untilize_with_unpadding") and "17408" in shape:  # re-index rows
        return dram(2 * ROWS * 17408 * (4 if "fp32" in shape else BF16))
    if o == "topk_large_indices":
        w = int(shape.split(" ")[0].split("x")[1])
        valid = 32768 if w == 524288 else w  # (131k: 32768 valid of 524288 wide, WD.4)
        return dram(ROWS * valid * BF16)
    if o == "block_gather":
        return dram(ROWS * 512 * 8 * BF16 * 2)
    if o == "block_max_bf16":
        return dram(16384 * 256 * BF16 * 2)
    if o == "unpack_fp8_rows":  # a chunk's new index keys (decoder)
        return dram(int(shape.split("x")[0]) * (192 + 136))
    if o == "unpack_fp8_rows_targets":  # index-key history decode: 192 B rows in, 192 B out
        rows = 65024 if pos >= 1000000 else 8704
        return dram(rows * 192 * 2)
    if o == "ckv_bfp4_rows_targets":  # owned compressed-KV packs: bf16 512 in, 320 B out
        rows = min(16384, hist_rows(pos) // 32)
        return dram(rows * (512 * BF16 + 320))
    if o == "chunk_program" and "532480x320" in shape:  # owned history sends: a chunk's 4096 new rows to every chip
        return {"link": 4096 * 320 * 31 / 32 / (4 * LINKS * LINK) * 1e3}
    if o == "chunk_program" and "524288x128" in shape:  # index-key sends
        return {"link": 4096 * 128 * BFP8 * 31 / 32 / (4 * LINKS * LINK) * 1e3}
    if o == "layer_send":  # window carry to the next SP chip: 192 rows (or 256 new rows) x 512 bf16, 2 links
        return {"link": int(shape.split(" · ")[-1].split("x")[0]) * 512 * BF16 / (LINKS * LINK) * 1e3}
    if o == "copy_host_to_device_tensor":  # engram rows upload: its device record is not the PCIe transfer (host row)
        return None
    return None


TYPES = {  # the serving cut runs layers 0-19 + layer 20's KV head; 20-39 only with DECODER_SKIP off
    "window (L0)": [0],
    "window + engram (L1)": [1],
    "compressed-KV source (L2, L8)": [2, 8],
    "source + engram (L14)": [14],
    "reuse (L3-7, 9-13, 15-19)": [3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19],
    "L20 KV head only (serving)": [20],
}
DEC_TYPES = {
    "reuse L3 (same run, reference)": [3],
    "decoder candidate (L20, full)": [20],
    "decoder re-index (L24, 28, 32, 36)": [24, 28, 32, 36],
    "decoder reuse (L21-23, 25-27, ...)": [21, 22, 23, 25, 26, 27, 29, 30, 31, 33, 34, 35, 37, 38, 39],
}
MODULE = {  # WD section -> module of the owner's list
    "attn_hc": "mHC pre",
    "attn_norm": "norms",
    "kv": "norms",
    "q_a": "q_a projection",
    "attention": "attention",
    "attn_region": "window carry (CCL)",
    "attn_index": "attention index table",
    "attn_residual": "mHC post (attention)",
    "ffn_residual": "mHC post (FFN) + window carry",
    "compressor": "compressor",
    "indexer": "indexer",
    "indexer_topk": "indexer top-k",
    "indexer_bmax": "indexer top-k",
    "indexer_gather": "indexer top-k",
    "indexer_keys": "index-key sends (CCL)",
    "history_gather": "history sends (CCL)",
    "experts": "MoE: to_layout",
    "engram_kv": "engram",
    "engram_add": "engram",
    "engram_rows": "engram",
    "chunk": "chunk glue",
}
MOE = {
    "moe_head": "MoE head: router + shared expert",
    "sparse_dispatch_2d": "MoE dispatch (CCL)",
    "routed_experts_combine": "MoE experts + combine",
    "moe_tail": "MoE tail",
}


def module_of(sec, op):
    o = op.replace("bringup.ds41.", "").replace("moe_block.", "")
    if o in MOE:
        return MOE[o]
    if o == "copy_host_to_device_tensor":
        return "engram upload (device side of the host copy)"
    if sec == "attention":
        if o == "sparse_sdpa":
            return "attention: sparse SDPA"
        if o in ("grouped_matmul", "linear"):
            return "attention: wq_b / wo_a / wo_b"
        if o == "rotary_embedding_indexed":
            return "attention: RoPE"
        if o in ("unpack_fp8_rows_targets", "ckv_bfp4_rows_targets"):
            return "history decode / pack (per chunk)"
        if o in ("copy_host_to_device_tensor", "high_bw_all_gather"):
            return "engram"
        return "attention: other"
    return MODULE.get(sec, sec)


def analyse(rows, pos, types):
    """rows: [label, section, op, shape, calls, ms, cores] -> {type: {module: [ms, roof ms, bounds]}} per layer."""
    import collections

    out = {}
    for tname, layers in types.items():
        labs = {f"L{k}" for k in layers}
        acc = collections.OrderedDict()
        for lab, sec, op, shape, n, ms, cores in rows:
            if lab not in labs:
                continue
            m = module_of(sec, op)
            r = roofline(sec, op, shape, pos, cores)
            a = acc.setdefault(m, [0.0, 0.0, collections.Counter(), 0.0])
            a[0] += ms / len(layers)
            if r:
                b = max(r, key=r.get)
                a[1] += n * r[b] / len(layers)
                a[2][b] += ms
            else:
                a[3] += ms / len(layers)  # measured ms with no op model (small ops)
        out[tname] = acc
    return out


def fmt(res):
    lines = []
    for tname, acc in res.items():
        tot = sum(v[0] for v in acc.values())
        roof = sum(v[1] for v in acc.values())
        lines.append(f"\n#### {tname}: {tot:.2f} ms measured, roofline {roof:.2f} ms (modelled ops only)\n")
        lines.append("| module | measured ms | bound | roofline ms | ratio | unmodelled small ops ms |")
        lines.append("|---|---|---|---|---|---|")
        for m, (ms, rf, bc, small) in sorted(acc.items(), key=lambda x: -x[1][0]):
            if ms < 0.01:
                continue
            b = bc.most_common(1)[0][0] if bc else "none (latency)"
            ratio = f"{(ms - small) / rf:.1f}x" if rf > 0 else "-"
            lines.append(f"| {m} | {ms:.3f} | {b} | {rf:.3f} | {ratio} | {small:.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    import json
    import sys

    rows = json.load(open(sys.argv[1]))
    for cell, rs in rows.items():
        pos = int(cell.split("|")[2])
        types = DEC_TYPES if "dec" in cell else TYPES
        print(f"\n### {cell}")
        print(fmt(analyse(rs, pos, types)))


def chunk_gaps(rows, pos, layers=None):
    """Whole chunk per module: [measured ms, roofline ms of the modelled ops, unmodelled ms, bound] (all layers)."""
    import collections

    acc = collections.defaultdict(lambda: [0.0, 0.0, 0.0, collections.Counter()])
    for lab, sec, op, shape, n, ms, cores in rows:
        if layers is not None and lab not in layers:
            continue
        m = module_of(sec, op)
        r = roofline(sec, op, shape, pos, cores)
        a = acc[m]
        a[0] += ms
        if r:
            b = max(r, key=r.get)
            a[1] += n * r[b]
            a[3][b] += ms
        else:
            a[2] += ms
    return {m: (v[0], v[1], v[2], v[3].most_common(1)[0][0] if v[3] else "none (latency)") for m, v in acc.items()}
