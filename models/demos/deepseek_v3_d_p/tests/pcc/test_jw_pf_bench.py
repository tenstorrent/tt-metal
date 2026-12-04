# JW (jerrywang, local): V4.1 prefill (encoder 0..19 + layer 20 KV-only) timing + output capture for precision A/B.
#   JW_N tokens of JW_PROMPT (ids file), chunks of JW_CHUNK; run twice (the first compiles); per-chunk wall of run 2.
#   JW_OUT: saves layer-19 output streams [S, 4, 5120] bf16 and the cache snapshot of run 2.
import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import create_fabric_router_config, get_max_payload_size
from models.demos.deepseek_v3_d_p.tt.v41.config import V41Config
from models.demos.deepseek_v3_d_p.tt.v41.prefill import V41Prefill
from models.demos.deepseek_v3_d_p.tt.v41.weights import checkpoint

if os.environ.get("JW_MM_TUNED", "0") == "1":
    # jw: attention linears with explicit program configs from test_jw_attn_mm_tune (per chip S_l x K x N, bf16 x bfp8,
    # HiFi2 like matmul's default). Keyed on the weight's (K, N); falls back to the default on any mismatch.
    _JW_MM_TABLE = {  # (K, N): (grid_x, grid_y, in0_block_w, out_subblock_h, out_subblock_w)
        (1280, 1280): (10, 8, 8, 1, 4),
        (1280, 8192): (8, 8, 8, 1, 8),
        (1280, 512): (8, 8, 8, 2, 2),
        (4096, 1024): (8, 8, 16, 1, 4),
        (2048, 5120): (10, 8, 8, 1, 4),
        (1280, 4096): (8, 8, 10, 1, 4),
        (1280, 1024): (8, 8, 8, 1, 4),
        (6144, 6400): (10, 8, 16, 1, 5),
    }
    _jw_mm_linear = ttnn.linear
    _jw_mm_seen, _jw_mm_cc = {}, {}

    def _jw_mm_cfg(a, b):
        K, N = int(b.shape[-2]), int(b.shape[-1])
        t = _JW_MM_TABLE.get((K, N))
        if t is None or int(a.shape[-1]) != K or a.layout != ttnn.TILE_LAYOUT:
            return None
        gx, gy, ibw, sh, sw = t
        Mt, Nt, Kt = int(a.shape[-2]) // 32, N // 32, K // 32
        if Mt % gy or Nt % gx or Kt % ibw or (Mt // gy) % sh or (Nt // gx) % sw:
            return None
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=ibw, out_subblock_h=sh,
            out_subblock_w=sw, per_core_M=Mt // gy, per_core_N=Nt // gx, transpose_mcast=False,
            fused_activation=None, fuse_batch=False)

    def _jw_mm_tuned(a, b, *args, **kw):
        cfg = None
        if kw.get("program_config") is None and kw.get("compute_kernel_config") is None:
            cfg = _jw_mm_cfg(a, b)
        key = (tuple(a.shape), tuple(b.shape), str(a.dtype), str(b.dtype), cfg is not None)
        if key not in _jw_mm_seen:
            _jw_mm_seen[key] = 1
            logger.info(f"[JW-MM] linear a{tuple(a.shape)} {a.dtype} w{tuple(b.shape)} {b.dtype} tuned={cfg is not None}")
        if cfg is not None:
            dev = a.device()
            if id(dev) not in _jw_mm_cc:
                _jw_mm_cc[id(dev)] = ttnn.init_device_compute_kernel_config(
                    dev.arch(), math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("JW_MM_FID", "HiFi2")), math_approx_mode=False,
                    fp32_dest_acc_en=False, packer_l1_acc=True)
            try:
                return _jw_mm_linear(a, b, *args, program_config=cfg, compute_kernel_config=_jw_mm_cc[id(dev)], **kw)
            except RuntimeError as e:
                logger.warning(f"[JW-MM] tuned config refused for w{tuple(b.shape)}: {str(e)[:160]}; default")
        return _jw_mm_linear(a, b, *args, **kw)

    ttnn.linear = _jw_mm_tuned

_JW_LIN_FID = os.environ.get("JW_LINEAR_FIDELITY", "")
if _JW_LIN_FID:
    # jw: every ttnn.linear that brings no compute_kernel_config / program_config (the attention projections, the
    # indexer w_proj, ...) runs at this math fidelity instead of matmul's default (HiFi2 for bf16 x bfp8)
    _jw_linear = ttnn.linear
    _jw_cfgs = {}

    def _jw_linear_fid(a, b, *args, **kw):
        if kw.get("compute_kernel_config") is None and kw.get("program_config") is None:
            dev = a.device()
            key = id(dev)
            if key not in _jw_cfgs:
                _jw_cfgs[key] = ttnn.init_device_compute_kernel_config(
                    dev.arch(),
                    math_fidelity=getattr(ttnn.MathFidelity, _JW_LIN_FID),
                    math_approx_mode=False,
                    fp32_dest_acc_en=False,
                    packer_l1_acc=True,
                )
            kw["compute_kernel_config"] = _jw_cfgs[key]
        return _jw_linear(a, b, *args, **kw)

    ttnn.linear = _jw_linear_fid

if os.environ.get("JW_OPLOG", "0") == "1":
    # jw: host-side op names between DevProf phase marks (V41_PREFILL_DEVPROF rows carry only program runtime ids)
    import models.demos.deepseek_v3_d_p.tt.v41.prefill as _pf
    from ttnn.decorators import FastOperation as _FO

    _JW_OPS = []
    _fo_call = _FO.__call__

    def _jw_fo_call(self, *a, **k):
        _JW_OPS.append(self.python_fully_qualified_name.replace("ttnn.", ""))
        return _fo_call(self, *a, **k)

    _FO.__call__ = _jw_fo_call
    _dp_init, _dp_call = _pf.DevProf.__init__, _pf.DevProf.__call__

    def _jw_dp_init(self, *a, **k):
        _dp_init(self, *a, **k)
        _JW_OPS.clear()

    def _jw_dp_call(self, name):
        ops = list(_JW_OPS)
        _JW_OPS.clear()
        _dp_call(self, name)
        self.f.write(json.dumps(dict(kind="oplog", tag=name, ops=ops)) + "\n")
        self.f.flush()

    _pf.DevProf.__init__, _pf.DevProf.__call__ = _jw_dp_init, _jw_dp_call

N = int(os.environ.get("JW_N", "16384"))
CHUNK = int(os.environ.get("JW_CHUNK", "4096"))
PROMPT = os.environ.get("JW_PROMPT", "/mnt/tt-data/sdawle/pod_v41/prompts/needle20480.ids")
CACHE = os.environ.get("V41_WEIGHT_CACHE")
OUT = os.environ.get("JW_OUT")
RUNS = int(os.environ.get("JW_RUNS", "2"))
NL = int(os.environ.get("JW_LAYERS", "20"))  # 20 = encoder + layer-20 KV-only (the served default); 40 = every layer
IDS_PT = os.environ.get("JW_IDS_PT")  # a torch file holding {"eval": LongTensor[T]}: score against the CPU control


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            {
                "fabric_config": {"2d": ttnn.FabricConfig.FABRIC_2D, "2d_torus_y": ttnn.FabricConfig.FABRIC_2D_TORUS_Y,
                                  "2d_torus_xy": ttnn.FabricConfig.FABRIC_2D_TORUS_XY}[os.environ.get("JW_FABRIC", "2d")],
                "fabric_router_config": create_fabric_router_config(max_payload_size=get_max_payload_size()),
                "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
                **({"num_command_queues": 2} if os.environ.get("JW_CQ2", "0") == "1" else {}),  # jw
            },
            id="fabric2d-mesh-8x4",
        )
    ],
    indirect=["mesh_device", "device_params"],
)
def test_jw_pf_bench(mesh_device, device_params):
    from blaze.models.deepseek_v4_1_flash_4_GLX.engram_host import EngramHost

    cfg = V41Config.load()
    if IDS_PT:
        ids = [int(v) for v in torch.load(IDS_PT)["eval"].tolist()][:N]
    else:
        ids = [int(v) for v in open(PROMPT).read().replace("\n", ",").split(",") if v.strip()][:N]
    S = len(ids)
    comp2d = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(2, 3))
    t0 = time.time()
    pf = V41Prefill(mesh_device, cfg, checkpoint(), max_seq_len=int(os.environ.get("JW_MAXSEQ", -(-S // CHUNK) * CHUNK)), chunk_tokens=CHUNK,
                    n_layers=NL, kv_only=NL == 20, weight_cache_path=CACHE)
    logger.info(f"[JW-PF] built in {time.time() - t0:.1f} s; expert dtype {os.environ.get('V41_PREFILL_EXPERT_DTYPE', 'bfp8')}")
    host = EngramHost(max_seq_len=int(os.environ.get("JW_ENGRAM_MAXSEQ", S + 64)), table_dir=os.environ.get("DSV41_ENGRAM_TABLE_DIR") or None)
    outs, pres, lasts = [], [], []
    cur = {"S": S}  # jw: the current prompt length (multi-prompt mode re-sets it per prompt)

    def on_hidden(name, t, pre=None):
        if not OUT or not name.endswith(":out"):
            return
        L = int(name.split(":")[0])
        n = min(pf.chunk, cur["S"] - pf.kv_actual)
        if L == 19:
            outs.append(torch.stack([ttnn.to_torch(s, mesh_composer=comp2d)[0, 0, :n] for s in t], dim=1).to(torch.bfloat16))
        if NL == 40 and L == 39:
            lasts.append(torch.stack([ttnn.to_torch(s, mesh_composer=comp2d)[0, 0, :n] for s in t], dim=1).to(torch.bfloat16))
            pres.append(ttnn.to_torch(pre, mesh_composer=comp2d)[0, 0, :n, :4].float())

    orig = pf._chunk
    times = []
    _TDP = int(os.environ["JW_TRACE_DEVPROF"]) if os.environ.get("JW_TRACE_DEVPROF") else None  # jw
    _RUN = [0]
    _IDS_DEV = os.environ.get("JW_IDS_DEV", "0") == "1"  # jw

    _pref = None
    if os.environ.get("JW_PREFETCH", "0") == "1":  # jw: the runtime's WS13 next-chunk Engram prefetch, driven from the known ids
        from models.demos.deepseek_v3_d_p.tt.v41.engram_prefetch import EngramPrefetch

        _pref = EngramPrefetch(host, pf.chunk)

    def timed(part, start, engram_host, on_hidden_, decoder=None):
        if _pref is not None and engram_host is host:
            engram_host = _pref
            nxt = int(start) + len(part)
            if nxt < len(ids):
                pf._after_engram_hook = lambda _n=nxt: _pref.prefetch(int(pf.slot), ids[_n:_n + pf.chunk], _n)
            else:
                pf._after_engram_hook = None
        ttnn.synchronize_device(mesh_device)
        tdp = _TDP is not None and int(start) == _TDP and _RUN[0] == RUNS - 1
        if tdp:  # jw: drain the profiler, so what is read after the chunk is this chunk's programs only
            ttnn.ReadDeviceProfiler(mesh_device)
            ttnn.get_latest_programs_perf_data()
        a = time.perf_counter()
        idsd = None
        if _IDS_DEV and len(part) == pf.chunk:
            # jw: what the serving runtime does (v41/runtime.py: pf._ids_dev = the request's H2D ids tensor): the chunk's ids
            # on device, so DEVICE_EMBED embeds there instead of the host gather + 40 MB upload (same rows, DEVICE_EMBED_CHECK)
            idsd = pf._ragged_ids_dev(list(part))
            pf._ids_dev = idsd
        r = orig(part, start, engram_host, on_hidden_, decoder)
        if idsd is not None:
            pf._ids_dev = None
            ttnn.deallocate(idsd)
        ttnn.synchronize_device(mesh_device)
        times.append((start, time.perf_counter() - a))
        if tdp:
            _trace_devprof(time.perf_counter() - a)
        return r

    def _trace_devprof(wall):
        # jw TIMING-ONLY (JW_TRACE_DEVPROF=<chunk start>): every chip's program fw start/end (cycles @ 1.35 GHz) for one traced
        # chunk -> per chip busy (union of program intervals), span, and the gaps; the chip-0 sequence goes to a jsonl
        ttnn.ReadDeviceProfiler(mesh_device)
        data = ttnn.get_latest_programs_perf_data()
        FW, KER = "DEVICE FW DURATION [ns]", "DEVICE KERNEL DURATION [ns]"
        per = {}
        for chip, pl in data.items():
            iv = []
            for pr in pl:
                f = pr.program_analyses_results.get(FW)
                k = pr.program_analyses_results.get(KER)
                if f is None:
                    continue
                iv.append((int(f.start_timestamp), int(f.end_timestamp), int(k.duration) if k is not None else 0,
                           int(pr.core_count), int(pr.program_execution_uid.runtime_id)))
            iv.sort()
            per[int(chip)] = iv
        out = []
        for chip, iv in sorted(per.items()):
            if not iv:
                continue
            busy, cur_s, cur_e, gaps = 0, iv[0][0], iv[0][1], []
            for s0, e0, *_ in iv[1:]:
                if s0 > cur_e:
                    busy += cur_e - cur_s
                    gaps.append(s0 - cur_e)
                    cur_s, cur_e = s0, e0
                else:
                    cur_e = max(cur_e, e0)
            busy += cur_e - cur_s
            span = iv[-1][1] - iv[0][0]
            g = sorted(gaps)
            out.append(dict(chip=chip, n=len(iv), span_ms=span / 1.35e6, busy_ms=busy / 1.35e6, gap_ms=sum(g) / 1.35e6,
                            ker_ms=sum(x[2] for x in iv) / 1e6, gaps_gt_1ms=sum(x for x in g if x > 1.35e6) / 1.35e6,
                            gaps_10us_1ms=sum(x for x in g if 1.35e4 < x <= 1.35e6) / 1.35e6,
                            gaps_lt_10us=sum(x for x in g if x <= 1.35e4) / 1.35e6, n_gaps=len(g)))
        for o in out[:4] + out[-2:]:
            logger.info("[JW-TDP] " + json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in o.items()}))
        if out:
            mx = max(out, key=lambda o: o["busy_ms"])
            logger.info(f"[JW-TDP] wall {wall * 1e3:.1f} ms; chips {len(out)}; busy ms min/mean/max "
                        f"{min(o['busy_ms'] for o in out):.1f}/{sum(o['busy_ms'] for o in out) / len(out):.1f}/{mx['busy_ms']:.1f} "
                        f"(chip {mx['chip']}); span max {max(o['span_ms'] for o in out):.1f}; gap mean "
                        f"{sum(o['gap_ms'] for o in out) / len(out):.1f}")
        with open(os.environ.get("JW_TDP_OUT", "/mnt/nvme0/jerrywang/sd/runs/tdp.jsonl"), "w") as f:
            f.write(json.dumps(dict(kind="summary", wall=wall, chips=out)) + "\n")
            for chip in sorted(per)[:1] + sorted(per)[-1:]:
                f.write(json.dumps(dict(kind="seq", chip=chip, iv=per[chip])) + "\n")

    pf._chunk = timed
    prompts_pt = os.environ.get("JW_PROMPTS_PT")
    if prompts_pt:
        # many short prompts: last-position streams + pre of layer 39 per prompt (task scoring on the host)
        P = torch.load(prompts_pt)["prompts"]
        last_h, last_p = [], []
        t = time.time()
        for i, pids in enumerate(P):
            pf.reset()
            outs.clear(); pres.clear(); lasts.clear(); times.clear()
            cur["S"] = len(pids)
            pf.prefill([int(v) for v in pids], host, on_hidden=on_hidden)
            last_h.append(torch.cat(lasts)[-1].clone())
            last_p.append(torch.cat(pres)[-1].clone())
            if i % 50 == 0:
                logger.info(f"[JW-PF] prompt {i}/{len(P)} ({time.time() - t:.0f} s)")
        torch.save({"h": torch.stack(last_h), "pre": torch.stack(last_p)}, f"{OUT}.pt")
        logger.info(f"[JW-PF] saved {OUT}.pt: {len(P)} prompts in {time.time() - t:.0f} s")
        return
    sets = [x for x in os.environ.get("JW_IDS_SETS", "").split(",") if x]
    if sets:
        for i, f in enumerate(sets):
            sids = [int(v) for v in torch.load(f)["eval"].tolist()][:N]
            if os.environ.get("PREFILL_DUMP_ROUTING_DIR"):  # jw: one routing-dump subdirectory per id set
                base = os.environ.setdefault("JW_ROUTING_BASE", os.environ["PREFILL_DUMP_ROUTING_DIR"])
                os.environ["PREFILL_DUMP_ROUTING_DIR"] = os.path.join(base, f"set{i}")
                os.makedirs(os.environ["PREFILL_DUMP_ROUTING_DIR"], exist_ok=True)
            pf.reset()
            outs.clear(); pres.clear(); lasts.clear(); times.clear()
            t = time.time()
            pf.prefill(sids, host, on_hidden=on_hidden)
            logger.info(f"[JW-PF] set {i} {f}: {len(sids)} tokens in {time.time() - t:.2f} s")
            torch.save({"out19": torch.cat(outs), "out39": torch.cat(lasts), "pre39": torch.cat(pres)}, f"{OUT}_{i}.pt")
            logger.info(f"[JW-PF] saved {OUT}_{i}.pt")
        return
    for run in range(RUNS):
        _RUN[0] = run
        if run:
            pf.reset()
        if run == 1 and os.environ.get("JW_ISLANDS", "0") == "1":  # jw: capture trace islands after the eager warm-up run
            t_cap = time.time()
            pf.enable_islands()
            logger.info(f"[JW-PF] islands captured in {time.time() - t_cap:.1f} s")
            if os.environ.get("JW_RESET_AFTER_CAPTURE", "1") == "1":
                pf.reset()  # jw: reset() clears the score masks only once the islands exist (the capture also wrote them)
        outs.clear()
        pres.clear()
        lasts.clear()
        times.clear()
        t = time.time()
        _wpt = os.environ.get("JW_WARM_IDS_PT")
        if run == 0 and _wpt:  # jw: warm-up run on ANOTHER text (stale device state then never matches the measured prompt)
            _w = [int(v) for v in torch.load(_wpt)["eval"].tolist()]
            _w = (_w * (-(-len(ids) // len(_w))))[: len(ids)]
            pf.prefill(_w, host, on_hidden=None)
        else:
            pf.prefill(ids, host, on_hidden=on_hidden if run == RUNS - 1 else None)
        logger.info(f"[JW-PF] run {run}: {S} tokens in {time.time() - t:.2f} s; chunks " +
                    " ".join(f"{s}:{d:.3f}" for s, d in times))
    res = dict(S=S, chunk=CHUNK, dtype=os.environ.get("V41_PREFILL_EXPERT_DTYPE", "bfp8"),
               chunk_s=[d for _, d in times], env={k: v for k, v in os.environ.items() if k.startswith(("V41_", "JW_"))})
    logger.info(f"[JW-PF] RESULT {json.dumps(res)}")
    if OUT:
        extra = {"out39": torch.cat(lasts), "pre39": torch.cat(pres)} if lasts else {}
        torch.save({"out19": torch.cat(outs) if outs else None, "snap": pf.cache_snapshot(), "res": res, **extra}, OUT)  # jw: islands path has no on_hidden
        logger.info(f"[JW-PF] saved {OUT}")
