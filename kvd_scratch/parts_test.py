@run_for_blackhole()
@pytest.mark.timeout(1200)
@pytest.mark.parametrize(
    "device_params, fabric",
    [(_fabric_params(f), f) for f in _FABRICS],
    ids=list(_FABRICS),
    indirect=["device_params"],
)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("split_slabs", [0, 3, 8], ids=["split0", "split_mid", "split_end"])
def test_dispatch_parts(mesh_device, fabric, split_slabs):
    """part=PREFIX sends exactly the needed rows of blocks before the plan's split block, REST the others: each alone
    into a poisoned buffer (its rows exact, the other part's rows still poison), then PREFIX + REST == ALL."""
    n = mesh_device.get_num_devices()
    slabs = 8
    max_rows = slabs * n * STRIPE
    cache, width, dtype = _cache(mesh_device, 1, max_rows, "fp8", seed=7)
    d = Dispatch(mesh_device, max_rows, width, dtype)
    common = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    rng = np.random.default_rng(11)
    natural = np.stack([rng.integers(0, max_rows, size=(STRIPE, TOPK)) for _ in range(n)])
    natural[:, :, 1024:] = max_rows
    idx = ttnn.from_torch(
        torch.from_numpy(natural.reshape(1, 1, n * STRIPE, TOPK).astype(np.int32)),
        dtype=ttnn.uint32,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=2),
        **common,
    )
    chunk_start = split_slabs * n * STRIPE
    table = d.plan(idx, chunk_start=chunk_start)
    split_block = chunk_start // STRIPE
    poison = ttnn.from_torch(
        torch.full((1, 1, max_rows, width), 3.0, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        **common,
    )
    poison = poison if dtype == ttnn.bfloat16 else ttnn.typecast(poison, dtype)
    as_bf16 = lambda t: t if t.dtype == ttnn.bfloat16 else ttnn.typecast(t, ttnn.bfloat16)
    cache_all = ttnn.to_torch(as_bf16(cache), mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2))[0, 0]
    cache_bits = _as_bits(cache_all.to(torch.float32))

    def page(g):
        return (g // STRIPE % n) * (max_rows // n) + (g // STRIPE // n) * STRIPE + g % STRIPE

    def check(sent, label):
        outs = ttnn.get_device_tensors(as_bf16(d.output))
        for i in range(n):
            need = np.unique(natural[i].ravel())
            need = need[(need >= 0) & (need < max_rows)]
            prefix = need // STRIPE < split_block
            got = _as_bits(ttnn.to_torch(outs[i])[0, 0].to(torch.float32))
            for sel, name in ((prefix, "PREFIX"), (~prefix, "REST")):
                pages = torch.from_numpy(page(need[sel]).astype(np.int64))
                if pages.numel() == 0:
                    continue
                exact = (got[pages] == cache_bits[pages]).all(dim=1)
                if name in sent:
                    assert bool(exact.all()), f"{label} chip {i}: {int((~exact).sum())} {name} rows wrong"
                else:
                    assert not bool(exact.any()), f"{label} chip {i}: {int(exact.sum())} {name} rows sent by mistake"

    for parts in (("PREFIX",), ("REST",), ("PREFIX", "REST"), ("ALL",)):
        ttnn.copy(poison, d.output)
        for name in parts:
            d(cache, table, part={"ALL": 0, "PREFIX": 1, "REST": 2}[name])
        ttnn.synchronize_device(mesh_device)
        sent = {"PREFIX", "REST"} if parts in (("ALL",), ("PREFIX", "REST")) else set(parts)
        check(sent, "+".join(parts))
        logger.info(f"{fabric} split {split_slabs}: {'+'.join(parts)} exact")
