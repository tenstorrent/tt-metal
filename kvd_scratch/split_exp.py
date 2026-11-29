# hot-reloaded split experiment (exec'd by test_zz_split_server with the test's locals as globals)
import copy, gc, os, statistics, time, traceback
import torch
import ttnn


def run_case_x(ns, name, req):
    out = []
    layer = int(name.split("_")[0][1:])
    dump = torch.load(f"{topk_dir}/topk_{name}.pt")
    cache = dump["chunk_start"]
    total = cache + chunk
    config = copy.deepcopy(config_only)
    config.max_seq_len = total
    full = [i for i, m in enumerate(config.indexer_types) if m == "full"]
    pos = full.index(layer)
    first, full_idx = full[pos - 1 : pos + 1]
    cache_layer_idx = full_idx - first
    layer_idx = full_idx + 1
    rope = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False).get_rope_tensors_indexed(total, chunk)
    x = ttnn.from_torch(
        make_hidden(chunk, config.hidden_size, seed=42)[:, :chunk].unsqueeze(0),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
    )
    idx = dump["indices"]
    indices = ttnn.from_torch(
        idx.reshape(-1, *idx.shape[2:]).to(torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )
    _reset_planner(mesh_device)
    mla = ttMLA(
        config,
        weights,
        mesh_device,
        topology=topology,
        layer_idx=layer_idx,
        seq_len=total,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_chunked=True,
        active_seq_len=chunk,
        layer_num=cache_layer_idx + 3,
        first_layer_idx=first,
        has_indexer=True,
        sparse_kv_cache_format=MlaKvCacheFormat.SCALED_FP8,
    )
    kv = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.SCALED_FP8,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=total,
        mesh_shape=list(mesh_device.shape),
        sp_axis=sp_axis,
        num_kvpe_cache_layers=cache_layer_idx + 3,
        tp_axis=tp_axis,
    )
    case = SparsePerfCase(mla, x, rope, kv, None, cache_layer_idx + 1, tuple(shard_dims), indexer_indices=indices)
    if req.get("plan") or req.get(
        "plan_cmp"
    ):  # plan-op microbench: sparse_push_plan alone on this case's top-k, per variant
        geo = dict(
            stripe_chunk=mla._push_stripe_chunk,
            max_rows=mla._sparse_kv_gather_buffer.shape[2],
            page_bytes=mla._push_page_bytes,
            chunk_start=cache,
        )
        out.append(f"{name}: plan geometry {geo}")
        n = int(req.get("n", 8))
        for v in req.get("plan", []):
            saved = {k: os.environ.get(k) for k in v.get("env", {})}
            os.environ.update({k: str(x_) for k, x_ in v.get("env", {}).items()})
            try:
                kw = dict(geo, **v.get("kw", {}))

                def step():
                    for t in ttnn.experimental.sparse_push_plan(indices, **kw):
                        ttnn.deallocate(t)
                    return None

                ms, _ = per_iter(step, n, mla)
                out.append(f"  plan {v['name']:20s}: {ms * 1e3:7.1f} us/it")
            except Exception:
                out.append(f"  plan {v['name']}: ERROR " + traceback.format_exc().splitlines()[-1])
            finally:
                for k, x_ in saved.items():
                    if x_ is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = x_
        for kwv in req.get("plan_cmp", []):  # bitwise: PLAN_WORKERS=2 vs 5 outputs for these kwargs
            res = {}
            for wk in ("2", "5"):
                os.environ["PLAN_WORKERS"] = wk
                outs = ttnn.experimental.sparse_push_plan(indices, **dict(geo, **kwv))
                res[wk] = [torch.cat([ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]) for t in outs]
                for t in outs:
                    ttnn.deallocate(t)
            os.environ.pop("PLAN_WORKERS", None)
            same = [bool(torch.equal(a, b)) for a, b in zip(res["2"], res["5"])]
            out.append(f"  plan_cmp {kwv}: outputs equal {same}")
            for i, (a, b) in enumerate(zip(res["2"], res["5"])):
                if not torch.equal(a, b):
                    d = (a != b).nonzero()
                    out.append(
                        f"    out {i} shape {list(a.shape)}: {d.shape[0]} differ, first {d[:4].tolist()} "
                        f"w2 {a[tuple(d[0].tolist())].item()} w5 {b[tuple(d[0].tolist())].item()}; "
                        f"per-dim ranges {[(int(d[:, j].min()), int(d[:, j].max())) for j in range(d.shape[1])]}"
                    )
        if req.get("plan_only"):
            ttnn.deallocate(x)
            ttnn.deallocate(indices)
            ttnn.deallocate(kv.storage)
            del mla, kv, case
            _reset_planner(mesh_device)
            return out
    cap = {}

    def sdpa_wrap(*a, **kw):
        if "q" not in cap:
            g = mla._push_prefetch_grids[0]
            cap.update(
                q=ttnn.clone(a[0], sub_core_grids=g), kv=a[1], idx=ttnn.clone(a[2], sub_core_grids=g), kw=dict(kw)
            )
        return orig_sdpa(*a, **kw)

    orig_bp = mla._beside_prefetch

    def bp_wrap(prefetch, attention):
        cap["prefetch"] = prefetch
        return orig_bp(prefetch, attention)

    mla._beside_prefetch = bp_wrap
    ttnn.transformer.sparse_sdpa = sdpa_wrap
    try:
        free(case.forward(cache))
    finally:
        ttnn.transformer.sparse_sdpa = orig_sdpa
    planner = mla.tt_ccl.sparse_kv_push_planner
    nxt = planner.prefetched.get(layer_idx + 1)
    plan = nxt[0]
    case.prefix_entry = (plan, mla._push_buffer_parity[layer_idx])
    n = int(req.get("n", 8))
    if req.get("rest"):
        out += rest_bench(ns, mla, case, cache, indices, plan, n, req)
        if req.get("rest_only"):
            for k in ("q", "idx"):
                if k in cap:
                    ttnn.deallocate(cap[k])
            ttnn.deallocate(x)
            ttnn.deallocate(indices)
            ttnn.deallocate(kv.storage)
            del mla, kv, case
            _reset_planner(mesh_device)
            return out
    S = cap["q"].shape[2]
    out.append(f"{name}: grid {grid.x}x{grid.y} S={S} q {list(cap['q'].shape)} idx {list(cap['idx'].shape)}")
    attn = lambda: orig_sdpa(cap["q"], cap["kv"], cap["idx"], **cap["kw"])
    try:
        for gname, rects in req.get("sdpa", []):
            kw = dict(cap["kw"], sub_core_grids=_crs(rects))
            ms, tn = per_iter(lambda: orig_sdpa(cap["q"], cap["kv"], cap["idx"], **kw), n, mla)
            out.append(f"  sdpa {gname:14s} cores {_ncores(rects):3d}: {ms * 1e3:7.1f} us/it")
        for sp in req.get("splits", []):
            skp.SCRATCH_SPLIT = {"key": sp["name"], "attn": _crs(sp["attn"]), "kvd": _crs(sp["kvd"])}
            if sp.get("rest"):
                skp.SCRATCH_SPLIT["rest"] = _crs(sp["rest"])
            qr = mla.indexer_indices_shape()[2]
            mla._push_prefetch_grids = planner.grids(qr)
            mla._push_prefetch_manager = planner.prefetch_manager(qr)
            plan.recorded = False
            res = []
            try:
                for mode in sp.get("modes", ["pre", "corun"]):

                    def fresh(f):  # the full layer's pre-send: the first dispatch on a new plan (exchange + record)
                        def g():
                            plan.exchanged = False
                            plan.recorded = False
                            return f()

                        return g

                    if mode == "pre_x":
                        ms, _ = per_iter(fresh(lambda: (cap["prefetch"](), None)[1]), n, mla)
                    elif mode == "corun_x":
                        ms, _ = per_iter(fresh(lambda: mla._beside_prefetch(cap["prefetch"], attn)), n, mla)
                    elif mode == "pre":
                        ms, _ = per_iter(lambda: (cap["prefetch"](), None)[1], n, mla)
                    elif mode == "sdpa":
                        kw = dict(cap["kw"], sub_core_grids=_crs(sp["attn"]))
                        ms, _ = per_iter(lambda: orig_sdpa(cap["q"], cap["kv"], cap["idx"], **kw), n, mla)
                    elif mode == "corun":
                        ms, _ = per_iter(lambda: mla._beside_prefetch(cap["prefetch"], attn), n, mla)
                    elif mode == "layer":
                        ms, _ = per_iter(lambda: case.forward(cache), max(2, n // 4), mla)
                    res.append(f"{mode} {ms * 1e3:7.1f}")
            except Exception:
                res.append("ERROR " + traceback.format_exc().splitlines()[-1])
            out.append(
                f"  split {sp['name']:14s} attn {_ncores(sp['attn']):3d} kvd {_ncores(sp['kvd']):3d}: "
                + " | ".join(res)
                + " us/it"
            )
            with open(f"{q}/partial.txt", "w") as f:
                f.write("\n".join(out) + "\n")
    finally:
        skp.SCRATCH_SPLIT = None
        for k in ("q", "idx"):
            if k in cap:
                ttnn.deallocate(cap[k])
        ttnn.deallocate(x)
        ttnn.deallocate(indices)
        ttnn.deallocate(kv.storage)
        del mla, kv, case
        _reset_planner(mesh_device)
    return out


def rest_bench(ns, mla, case, cache, indices, plan, n, req):
    """The shared layer's REST dispatch alone (traced, per iteration), its rows and bytes, and an empty REST."""
    from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_push import SparseKvPushPart as Part

    mesh_device = ns["mesh_device"]
    per_iter = ns["per_iter"]
    out = []
    calls = []
    orig = mla._kv_send

    def wrap(*a, **k):
        calls.append((a, k))
        return orig(*a, **k)

    mla._kv_send = wrap
    try:
        ttnn.deallocate(case.forward(cache))
    finally:
        mla._kv_send = orig
    parts = [c[0][3].name for c in calls]
    rest = next(c for c in calls if c[0][3] == Part.REST)
    # rows: each chip's plan header, per owner: totals and prefix counts
    nd = mesh_device.get_num_devices()
    tabs = [ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(plan.table)]
    tot = torch.stack([t[32 : 32 + nd] for t in tabs]).long()
    pre = torch.stack([t[64 : 64 + nd] for t in tabs]).long()
    restm = tot - pre  # [consumer, owner]
    eye = torch.eye(nd, dtype=torch.bool)
    remote_in = restm.masked_fill(eye, 0).sum(1)  # rows a chip receives
    remote_out = restm.masked_fill(eye, 0).sum(0)  # rows a chip sends
    local = restm.diagonal()
    page = mla._push_page_bytes
    out.append(
        f"  calls {parts}; REST rows/chip: in max {int(remote_in.max())} mean {remote_in.float().mean():.0f}, "
        f"out max {int(remote_out.max())}, local mean {local.float().mean():.0f}; prefix rows/chip mean "
        f"{pre.sum(1).float().mean():.0f}; page {page} B; REST out max {int(remote_out.max()) * page / 1e3:.0f} KB "
        f"= {int(remote_out.max()) * page / 100e3:.1f} us at 100 GB/s egress"
    )
    a, k = rest
    if req.get("stats") and req.get("stats_empty"):  # the REST of a plan whose indices are all in the prefix
        host = torch.cat([ttnn.to_torch(t) for t in ttnn.get_device_tensors(indices)])
        host = (host.long() % cache).to(torch.int32)
        idx2 = ttnn.from_torch(
            host,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
        )
        plan2 = mla._sparse_push_plan(idx2, cache, None)
        a = list(a)
        a[2] = plan2
        pa = list(a)
        pa[3] = Part.PREFIX
        orig(*pa, **k)
        ttnn.synchronize_device(mesh_device)
    if req.get("stats"):  # eager calls for the KVD_STATS prints: REST, then an empty REST
        import sys

        TracedStep = ns["TracedStep"]
        with TracedStep(
            mesh_device,
            lambda: (orig(*a, **k), None)[1],
            attach=mla.set_trace_controller,
            detach=lambda: mla.set_trace_controller(None),
        ) as tr:
            tr.capture()
            for _ in range(int(req.get("stats_reps", 3))):
                ttnn.synchronize_device(mesh_device)
                import time as _t

                _t.sleep(0.01)
                tr.replay()
        return out
    if req.get("rest_env"):  # variants: env (read at program build) -> REST time, and output vs the default
        pre_a = list(a)
        pre_a[3] = Part.PREFIX
        outbuf = a[1]

        def result():
            host = ttnn.to_torch(outbuf, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
            return host

        def poison_and_run():
            hz = ttnn.from_torch(
                torch.full(tuple(ttnn.to_torch(ttnn.get_device_tensors(outbuf)[0]).shape), 7.0).repeat(
                    mesh_device.get_num_devices(), *([1] * (len(outbuf.shape) - 1))
                ),
                dtype=outbuf.dtype,
                layout=outbuf.layout,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
            )
            ttnn.copy_host_to_device_tensor(hz, outbuf)
            orig(*pre_a, **k)
            orig(*a, **k)
            ttnn.synchronize_device(mesh_device)
            return result()

        ref = None
        for v in [{}] + req["rest_env"]:
            saved = {kk: os.environ.get(kk) for kk in v}
            os.environ.update({kk: str(x) for kk, x in v.items()})
            mesh_device.disable_and_clear_program_cache()
            mesh_device.enable_program_cache()
            try:
                orig(*a, **k)
                ttnn.synchronize_device(mesh_device)
                same = "n/a"
                ms, _ = per_iter(lambda: (orig(*a, **k), None)[1], n, mla)
                out.append(f"  REST {v or 'default'}: {ms * 1e3:.1f} us/it, output equal {same}")
            except Exception:
                out.append(
                    f"  REST {v}: ERROR "
                    + " | ".join(l for l in traceback.format_exc().splitlines() if "---" not in l)[-1500:]
                )
            finally:
                for kk, x in saved.items():
                    if x is None:
                        os.environ.pop(kk, None)
                    else:
                        os.environ[kk] = x
        mesh_device.disable_and_clear_program_cache()
        mesh_device.enable_program_cache()
        return out
    ms, _ = per_iter(lambda: (orig(*a, **k), None)[1], n, mla)
    out.append(f"  REST alone: {ms * 1e3:.1f} us/it")
    lay, _ = per_iter(lambda: case.forward(cache), max(2, n // 4), mla)
    out.append(f"  shared layer: {lay * 1e3:.1f} us/it")
    # an empty REST: every index in the prefix (rows below the chunk start)
    if req.get("rest_empty", True):
        host = torch.cat([ttnn.to_torch(t) for t in ttnn.get_device_tensors(indices)])
        host = (host.long() % cache).to(torch.int32)
        idx2 = ttnn.from_torch(
            host,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
        )
        plan2 = mla._sparse_push_plan(idx2, cache, None)
        a2 = list(a)
        a2[2] = plan2
        pa = list(a2)
        pa[3] = Part.PREFIX
        orig(*pa, **k)  # (records; REST then replays, as after a pre-send)
        ms2, _ = per_iter(lambda: (orig(*a2, **k), None)[1], n, mla)
        out.append(f"  REST empty (all indices in the prefix): {ms2 * 1e3:.1f} us/it")
        ttnn.deallocate(idx2)
    return out
