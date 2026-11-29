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
                q=ttnn.clone(a[0], sub_core_grids=g, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                q_l1=a[0].memory_config().buffer_type == ttnn.BufferType.L1,
                kv=a[1],
                idx=ttnn.clone(a[2], sub_core_grids=g),
                kw=dict(kw),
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
    # (the q clone stays in DRAM: an L1 clone would shrink the dispatch's CBs, a later L1 move clashes with them)
    planner = mla.tt_ccl.sparse_kv_push_planner
    nxt = planner.prefetched.get(layer_idx + 1)
    plan = nxt[0]
    case.prefix_entry = (plan, mla._push_buffer_parity[layer_idx])
    n = int(req.get("n", 8))
    if req.get("stats_corun"):  # KVD_STATS prints: the pre-send (routed) alone, then beside SDPA; 2 replays each
        TracedStep = ns["TracedStep"]
        attn = lambda: sdpa_q(orig_sdpa, cap, cap["kw"])

        def fresh(f):
            def g_():
                plan.exchanged = False
                plan.recorded = False
                return f()

            return g_

        def in_mgr():
            with mla._sub_device_manager(mla._push_prefetch_manager):
                cap["prefetch"]()
            return None

        import time as _t

        for tag, step in (
            ("alone", fresh(in_mgr)),
            ("corun", fresh(lambda: mla._beside_prefetch(cap["prefetch"], attn))),
        ):
            with TracedStep(
                mesh_device, step, attach=mla.set_trace_controller, detach=lambda: mla.set_trace_controller(None)
            ) as tr:
                tr.capture()
                for _ in range(2):
                    ttnn.synchronize_device(mesh_device)
                    _t.sleep(0.05)
                    tr.replay()
            ttnn.synchronize_device(mesh_device)
            _t.sleep(0.5)
        out.append("  stats_corun done (alone x2 then corun x2, after the compile and capture calls)")
    if req.get("abl"):  # DRAM ablations: per env variant, the pre-send alone (routed, in the manager), SDPA, co-run
        attn = lambda: sdpa_q(orig_sdpa, cap, cap["kw"])

        def fresh(f):
            def g_():
                plan.exchanged = False
                plan.recorded = False
                return f()

            return g_

        def in_mgr():
            with mla._sub_device_manager(mla._push_prefetch_manager):
                cap["prefetch"]()
            return None

        def in_mgr_attn():
            with mla._sub_device_manager(mla._push_prefetch_manager):
                return attn()

        if req.get("abl_rest"):  # the shared layer's REST call (a forward with the pre-sent prefix)
            calls_ = []
            o_ks = mla._kv_send

            def ks_(*a__, **k__):
                calls_.append((a__, k__))
                return o_ks(*a__, **k__)

            mla._kv_send = ks_
            try:
                ttnn.deallocate(case.forward(cache))
            finally:
                mla._kv_send = o_ks
            cap["rest_call"] = next(c_ for c_ in calls_ if c_[0][3].name == "REST")
        ms, _ = per_iter(with_q(cap, in_mgr_attn), n, mla)
        out.append(f"  ABL SDPA alone (in the manager, incl. the q move)            {ms * 1e3:8.1f}")
        for v in req["abl"]:
            saved = {kk: os.environ.get(kk) for kk in v}
            os.environ.update({kk: str(x_) for kk, x_ in v.items()})
            mesh_device.disable_and_clear_program_cache()
            mesh_device.enable_program_cache()
            try:
                c_, _ = per_iter(
                    with_q(cap, fresh(lambda: mla._beside_prefetch(cap["prefetch"], attn)), req.get("pad_kb", 80)),
                    n,
                    mla,
                )
                a_, _ = per_iter(fresh(in_mgr), n, mla)
                rp_ = None
                if req.get("abl_replay"):  # the pre-send alone, replayed (the record the routed calls left)
                    rp_, _ = per_iter(in_mgr, n, mla)
                r_ = None
                if req.get("abl_rest"):  # the shared layer's REST alone (replayed)
                    ra, rk = cap["rest_call"]
                    r_, _ = per_iter(lambda: (mla._kv_send(*ra, **rk), None)[1], n, mla)
                out.append(
                    f"  ABL {str(v or 'default'):40s} pre-send {a_ * 1e3:7.1f}"
                    + (f"  replayed {rp_ * 1e3:7.1f}" if rp_ is not None else "")
                    + f"  co-run {c_ * 1e3:7.1f}"
                    + (f"  REST {r_ * 1e3:7.1f}" if r_ is not None else "")
                )
            except Exception:
                out.append(f"  ABL {v}: ERROR " + traceback.format_exc().splitlines()[-1])
            finally:
                for kk, x_ in saved.items():
                    if x_ is None:
                        os.environ.pop(kk, None)
                    else:
                        os.environ[kk] = x_
        mesh_device.disable_and_clear_program_cache()
        mesh_device.enable_program_cache()
    if req.get("l1probe"):  # what holds L1 when the pre-send's program is built

        def mv():
            m = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1)
            blocks = sorted((int(b["address"]), int(b["size"])) for b in m.block_table if b["allocated"] == "yes")
            return f"{len(blocks)} blocks, lowest {hex(blocks[0][0]) if blocks else None}, big: " + str(
                [(hex(a_), s_) for a_, s_ in blocks if s_ >= 1024]
            )

        out.append(f"  L1 after warm forward: {mv()}")
        out.append(
            f"  q {list(cap['q'].shape)} idx {list(cap['idx'].shape)} idx mem {cap['idx'].memory_config().buffer_type}"
        )
        out.append(f"  sdpa kw memory_config: {cap['kw'].get('memory_config')}; q mem {cap['q'].memory_config()}")
        seen = []
        orig_ks = mla._kv_send

        def ks(*a, **k):
            if a[3].name == "PREFIX" and not seen:
                seen.append(1)
                out.append(f"  L1 at the pre-send call: {mv()}")
            return orig_ks(*a, **k)

        mla._kv_send = ks
        try:
            ttnn.deallocate(case.forward(cache))
        finally:
            mla._kv_send = orig_ks
    if req.get("ladder2"):
        out += ladder2(ns, mla, case, cache, indices, plan, n, req, cap)
    if req.get("ladder"):
        out += ladder(ns, mla, case, cache, indices, plan, n, req, cap)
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
    if cap.get("q_l1"):
        out.append(
            f"  (harness q move DRAM->L1 before each SDPA: {q_copy_us(ns, cap, n, mla) * 1e3:.1f} us, included below)"
        )
    attn = lambda: sdpa_q(orig_sdpa, cap, cap["kw"])
    try:
        for gname, rects in req.get("sdpa", []):
            kw = dict(cap["kw"], sub_core_grids=_crs(rects))
            ms, tn = per_iter(lambda: sdpa_q(orig_sdpa, cap, kw), n, mla)
            out.append(f"  sdpa {gname:14s} cores {_ncores(rects):3d}: {ms * 1e3:7.1f} us/it")
        for sp in req.get("splits", []):
            skp.SCRATCH_SPLIT = (
                None if sp.get("default") else {"key": sp["name"], "attn": _crs(sp["attn"]), "kvd": _crs(sp["kvd"])}
            )
            if sp.get("rest") and skp.SCRATCH_SPLIT is not None:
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
                        ms, _ = per_iter(
                            with_q(
                                cap, fresh(lambda: mla._beside_prefetch(cap["prefetch"], attn)), req.get("pad_kb", 80)
                            ),
                            n,
                            mla,
                        )
                    elif mode == "pre":
                        ms, _ = per_iter(lambda: (cap["prefetch"](), None)[1], n, mla)
                    elif mode == "sdpa":
                        kw = dict(cap["kw"], sub_core_grids=_crs(sp["attn"])) if "attn" in sp else dict(cap["kw"])
                        if "attn" not in sp:  # (the model's attention grid: sub-device 0 of its manager)

                            def in_mgr_sdpa():
                                with mla._sub_device_manager(mla._push_prefetch_manager):
                                    return sdpa_q(orig_sdpa, cap, kw)

                            ms, _ = per_iter(with_q(cap, in_mgr_sdpa), n, mla)
                        else:
                            ms, _ = per_iter(lambda: sdpa_q(orig_sdpa, cap, kw), n, mla)
                    elif mode == "corun":
                        ms, _ = per_iter(with_q(cap, lambda: mla._beside_prefetch(cap["prefetch"], attn)), n, mla)
                    elif mode == "layer":
                        ms, _ = per_iter(lambda: case.forward(cache), max(2, n // 4), mla)
                    res.append(f"{mode} {ms * 1e3:7.1f}")
            except Exception:
                res.append(
                    "ERROR " + " | ".join(l_ for l_ in traceback.format_exc().splitlines() if "---" not in l_)[-900:]
                )
            out.append(
                f"  split {sp['name']:14s} attn {_ncores(sp.get('attn', [])):3d} kvd {_ncores(sp.get('kvd', [])):3d}: "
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
    pre_out = pre.masked_fill(eye, 0).sum(0)
    if req.get("save_counts"):  # per (consumer, owner) totals and prefix counts, for offline link bounds
        torch.save(
            {"tot": tot, "pre": pre, "mesh": tuple(mesh_device.shape), "page": page, "cache": cache},
            f"{req['save_counts']}_{tuple(mesh_device.shape)[0]}x{tuple(mesh_device.shape)[1]}_c{cache}_{int(tot.sum())}.pt",
        )
    out.append(
        f"  ROWS rest_out_max {int(remote_out.max())} rest_in_max {int(remote_in.max())} "
        f"prefix_out_max {int(pre_out.max())} prefix_in_max {int(pre.masked_fill(eye, 0).sum(1).max())} page {page}"
    )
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


def ladder(ns, mla, case, cache, indices, plan, n, req, cap):
    """One change at a time from the standalone op's config to the model's pre-send (PREFIX), traced, alone."""
    from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_push import SparseKvPushPart as Part

    mesh_device, per_iter = ns["mesh_device"], ns["per_iter"]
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
    a, k = next(c for c in calls if c[0][3] == Part.PREFIX)
    storage, model_out, mplan, _, slot = a[:5]
    stripe, max_rows = mplan.stripe_chunk, mplan.max_rows
    g = mesh_device.compute_with_storage_grid_size()
    rows_grid = lambda r0, r1: ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, r0), ttnn.CoreCoord(g.x - 1, r1))])
    allg = rows_grid(0, g.y - 1)
    sems = lambda: [ttnn.create_global_semaphore(mesh_device, allg, 0, ttnn.BufferType.L1) for _ in range(4)]
    nd = mesh_device.get_num_devices()
    slot_bytes = ttnn._ttnn.operations.experimental.sparse_kv_push_inbox_slot_bytes(max_rows, stripe, nd)
    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    inbox_l1 = ttnn.from_torch(
        torch.zeros(1, 1, nd, slot_bytes // 4, dtype=torch.int32),
        dtype=ttnn.uint32,
        mesh_mapper=rep,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    width = storage.shape[-1]
    dense = ttnn.empty(
        [1, 1, max_rows, width],
        dtype=storage.dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    page_bytes = mla._push_page_bytes
    t_nc, _ = ttnn.experimental.sparse_push_plan(
        indices, stripe_chunk=stripe, max_rows=max_rows, page_bytes=page_bytes, chunk_start=cache, owner_major=True
    )
    spec = ttnn.experimental.sparse_kv_dispatch_replay_spec(mesh_device, max_rows, stripe)
    gen = [5000]

    def rung(name, *, out_t, table, inbox, grid, part, routed, rank=None, single=False):
        s4 = sems()
        rb = ttnn.allocate_tensor_on_device(spec, mesh_device)
        gen[0] += 1
        base = dict(
            output_tensor=out_t,
            table=table,
            inbox=inbox,
            stripe_chunk=stripe,
            max_rows=max_rows,
            fence_semaphore=s4[0],
            arrived_semaphore=s4[1],
            credit_semaphore=s4[2],
            inbox_semaphore=s4[3],
            num_links=mla.ccl_num_links,
            core_grid=grid,
            part=part,
            sp_axis=mla.sp_axis,
            single_program=single,
            replay_buffer=rb,
            replay_generation=gen[0],
            **slot,
        )
        if rank is not None:
            base["rank_table"] = rank
        call = lambda **kk: ttnn.experimental.sparse_kv_dispatch(storage, **dict(base, **kk))
        call(replay=1, skip_exchange=False)  # exchange + record
        ttnn.synchronize_device(mesh_device)
        if routed:
            f = lambda: (call(replay=1, skip_exchange=False), None)[1]
        else:
            f = lambda: (call(replay=2, skip_exchange=True), None)[1]
        try:
            ms, _ = per_iter(f, n, mla)
            out.append(f"  RUNG {name:44s} {ms * 1e3:8.1f} us/it")
        except Exception:
            out.append(f"  RUNG {name}: ERROR " + traceback.format_exc().splitlines()[-1])

    g4, g3 = rows_grid(0, 3), rows_grid(0, 2)
    rung(
        "1a standalone ALL replayed, 4 rows, dense, L1 inbox",
        out_t=dense,
        table=t_nc,
        inbox=inbox_l1,
        grid=g4,
        part=0,
        routed=False,
    )
    rung(
        "1 standalone PREFIX replayed, 4 rows, dense, L1 inbox",
        out_t=dense,
        table=t_nc,
        inbox=inbox_l1,
        grid=g4,
        part=1,
        routed=False,
    )
    rung("2 + routed (exchange + record)", out_t=dense, table=t_nc, inbox=inbox_l1, grid=g4, part=1, routed=True)
    rung(
        "3 + compact landing (rank table)",
        out_t=model_out,
        table=mplan.table,
        inbox=inbox_l1,
        grid=g4,
        part=1,
        routed=True,
        rank=mplan.rank_table,
    )
    rung(
        "3b + DRAM inbox (the model's)",
        out_t=model_out,
        table=mplan.table,
        inbox=mplan.inbox,
        grid=g4,
        part=1,
        routed=True,
        rank=mplan.rank_table,
    )
    rung(
        "4 + top 3 rows (36 cores)",
        out_t=model_out,
        table=mplan.table,
        inbox=mplan.inbox,
        grid=g3,
        part=1,
        routed=True,
        rank=mplan.rank_table,
    )
    rung(
        "4r (same, replayed)",
        out_t=model_out,
        table=mplan.table,
        inbox=mplan.inbox,
        grid=g3,
        part=1,
        routed=False,
        rank=mplan.rank_table,
    )

    def fresh(f):
        def g_():
            plan.exchanged = False
            plan.recorded = False
            return f()

        return g_

    ms, _ = per_iter(fresh(lambda: (cap["prefetch"](), None)[1]), n, mla)
    out.append(f"  RUNG {'5 model pre-send call (routed), alone':44s} {ms * 1e3:8.1f} us/it")
    ms, _ = per_iter(lambda: (cap["prefetch"](), None)[1], n, mla)
    out.append(f"  RUNG {'5r model pre-send call (replayed), alone':44s} {ms * 1e3:8.1f} us/it")

    def in_mgr():
        with mla._sub_device_manager(mla._push_prefetch_manager):
            cap["prefetch"]()
        return None

    ms, _ = per_iter(fresh(in_mgr), n, mla)
    out.append(f"  RUNG {'5m + sub-device manager (routed)':44s} {ms * 1e3:8.1f} us/it")
    attn = lambda: sdpa_q(ns["orig_sdpa"], cap, cap["kw"])
    ms, _ = per_iter(attn, n, mla)
    out.append(f"  RUNG {'   SDPA alone':44s} {ms * 1e3:8.1f} us/it")
    ms, _ = per_iter(fresh(lambda: mla._beside_prefetch(cap["prefetch"], attn)), n, mla)
    out.append(f"  RUNG {'6 + SDPA beside (co-run, routed)':44s} {ms * 1e3:8.1f} us/it")
    ttnn.deallocate(dense)
    return out


def ladder2(ns, mla, case, cache, indices, plan, n, req, cap):
    """The 75 us between the model's routed pre-send and the standalone routed + record: swap one model input at a
    time into a standalone-style call (routed + record, compact, top 3 rows), traced, alone."""
    from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_push import SparseKvPushPart as Part

    mesh_device, per_iter = ns["mesh_device"], ns["per_iter"]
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
    a, k = next(c for c in calls if c[0][3] == Part.PREFIX)
    storage, model_out, mplan, _, slot = a[:5]
    stripe, max_rows = mplan.stripe_chunk, mplan.max_rows
    g = mesh_device.compute_with_storage_grid_size()
    allg = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    g3 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, 2))])
    nd = mesh_device.get_num_devices()
    width = storage.shape[-1]
    # standalone inputs
    sa_cache = ttnn.from_torch(
        torch.zeros(1, 1, max_rows, width, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=2),
    )
    if storage.dtype != ttnn.bfloat16:
        sa_cache = ttnn.typecast(sa_cache, storage.dtype)
    page_bytes = mla._push_page_bytes
    sa_table, _, sa_rank = ttnn.experimental.sparse_push_plan(
        indices,
        stripe_chunk=stripe,
        max_rows=max_rows,
        page_bytes=page_bytes,
        chunk_start=cache,
        owner_major=True,
        rank_table=True,
    )
    slot_bytes = ttnn._ttnn.operations.experimental.sparse_kv_push_inbox_slot_bytes(max_rows, stripe, nd)
    sa_inbox = ttnn.from_torch(
        torch.zeros(1, 1, nd, slot_bytes // 4, dtype=torch.int32),
        dtype=ttnn.uint32,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    sa_out = ttnn.experimental.sparse_kv_push_create_output_buffer(
        mesh_device,
        distinct_rows=model_out.shape[2] and stripe * cap["idx"].shape[-1],
        max_rows=max_rows,
        stripe_chunk=stripe,
        row_width=width,
        dtype=storage.dtype,
    )
    sa_sems = [ttnn.create_global_semaphore(mesh_device, allg, 0, ttnn.BufferType.L1) for _ in range(4)]
    spec = ttnn.experimental.sparse_kv_dispatch_replay_spec(mesh_device, max_rows, stripe)
    model_sems = mla._push.dispatch_semaphores(grid_key=(False, mla.indexer_indices_shape()[2], None))
    gen = [7000]

    def rung(name, *, cache_t, slot_kw, table, rank, inbox, out_t, sems, grid=g3):
        rb = ttnn.allocate_tensor_on_device(spec, mesh_device)
        gen[0] += 1
        base = dict(
            output_tensor=out_t,
            table=table,
            inbox=inbox,
            stripe_chunk=stripe,
            max_rows=max_rows,
            fence_semaphore=sems[0],
            arrived_semaphore=sems[1],
            credit_semaphore=sems[2],
            inbox_semaphore=sems[3],
            num_links=mla.ccl_num_links,
            core_grid=grid,
            part=1,
            sp_axis=mla.sp_axis,
            rank_table=rank,
            replay_buffer=rb,
            replay_generation=gen[0],
            **slot_kw,
        )
        f = lambda: (ttnn.experimental.sparse_kv_dispatch(cache_t, **dict(base, replay=1, skip_exchange=False)), None)[
            1
        ]
        f()
        ttnn.synchronize_device(mesh_device)
        try:
            ms, _ = per_iter(f, n, mla)
            out.append(f"  RUNG2 {name:52s} {ms * 1e3:8.1f} us/it")
        except Exception:
            out.append(f"  RUNG2 {name}: ERROR " + traceback.format_exc().splitlines()[-1])

    sa_slot = dict(batch_index=0)
    rung(
        "standalone (own cache, plan, L1 inbox, out, sems)",
        cache_t=sa_cache,
        slot_kw=sa_slot,
        table=sa_table,
        rank=sa_rank,
        inbox=sa_inbox,
        out_t=sa_out,
        sems=sa_sems,
    )
    rung(
        "+ model cache + slot kwargs",
        cache_t=storage,
        slot_kw=slot,
        table=sa_table,
        rank=sa_rank,
        inbox=sa_inbox,
        out_t=sa_out,
        sems=sa_sems,
    )
    rung(
        "+ model plan (table, rank)",
        cache_t=storage,
        slot_kw=slot,
        table=mplan.table,
        rank=mplan.rank_table,
        inbox=sa_inbox,
        out_t=sa_out,
        sems=sa_sems,
    )
    rung(
        "+ model DRAM inbox",
        cache_t=storage,
        slot_kw=slot,
        table=mplan.table,
        rank=mplan.rank_table,
        inbox=mplan.inbox,
        out_t=sa_out,
        sems=sa_sems,
    )
    rung(
        "+ model push buffer",
        cache_t=storage,
        slot_kw=slot,
        table=mplan.table,
        rank=mplan.rank_table,
        inbox=mplan.inbox,
        out_t=model_out,
        sems=sa_sems,
    )
    rung(
        "+ model semaphores",
        cache_t=storage,
        slot_kw=slot,
        table=mplan.table,
        rank=mplan.rank_table,
        inbox=mplan.inbox,
        out_t=model_out,
        sems=model_sems,
    )
    rung(
        "+ model grid (dispatch_grids)",
        cache_t=storage,
        slot_kw=slot,
        table=mplan.table,
        rank=mplan.rank_table,
        inbox=mplan.inbox,
        out_t=model_out,
        sems=model_sems,
        grid=mla._push.grids(mla.indexer_indices_shape()[2])[1],
    )

    def fresh(f):
        def g_():
            plan.exchanged = False
            plan.recorded = False
            return f()

        return g_

    ms, _ = per_iter(fresh(lambda: (cap["prefetch"](), None)[1]), n, mla)
    out.append(f"  RUNG2 {'model pre-send call (routed + record)':52s} {ms * 1e3:8.1f} us/it")
    out.append(f"  (slot kwargs: { {kk: (type(v).__name__) for kk, v in slot.items()} })")
    return out


def sdpa_q(sdpa, cap, kw):
    """sparse_sdpa as the model runs it: q in L1 when the model's is (moved from the DRAM clone just before, freed
    after: it takes the model's q address, so the dispatch's programs, built beside the model's q, see the same L1)."""
    if cap.get("q_cur") is not None:  # (moved by with_q, outside a sub-device manager)
        return sdpa(cap["q_cur"], cap["kv"], cap["idx"], **kw)
    if cap.get("q_l1"):
        q = ttnn.to_memory_config(cap["q"], ttnn.L1_MEMORY_CONFIG)
        out = sdpa(q, cap["kv"], cap["idx"], **kw)
        ttnn.deallocate(q)
        return out
    return sdpa(cap["q"], cap["kv"], cap["idx"], **kw)


def q_copy_us(ns, cap, n, mla):
    """the harness's q move (DRAM -> L1) alone: subtract from SDPA-alone and co-run times."""

    def f():
        q = ttnn.to_memory_config(cap["q"], ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(q)
        return None

    return ns["per_iter"](f, n, mla)[0]


def with_q(cap, f, pad_kb=0):
    """f with the model's q moved to L1 first (outside any sub-device manager), freed after. pad_kb: an L1 pad a bank
    as well, for the full layer's extra live L1 (its routed pre-send builds at pool 3 in the model)."""

    def g():
        if not cap.get("q_l1"):
            return f()
        cap["q_cur"] = ttnn.to_memory_config(cap["q"], ttnn.L1_MEMORY_CONFIG)
        pad = None
        if pad_kb:
            dev = cap["q"].device()
            pad = ttnn.empty(
                [1, 1, pad_kb * 120 // 2, 1024],
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        try:
            return f()
        finally:
            if pad is not None:
                ttnn.deallocate(pad)
            ttnn.deallocate(cap["q_cur"])
            cap["q_cur"] = None

    return g
