"""Device-to-device copy of a slot's served history rows into another slot (pfpc; P_XCONV): byte-exact, no host round trip, no re-encode.
The host path (compress[l].by_config()[n].to_host / load_host) re-encodes the fp8 row192 index keys and is NOT bit-exact (T1a/t1c [M .46]).
INDEX_K_SOURCE=served (the default, tt/index_keys.py): the indexer decodes the served rows each chunk, there is no private per-slot copy, so copying the served bytes is the whole state of the history configs.
Rows: tokens [0, p) live in the first ceil(p / chunk) x stripe / ratio local rows of every chip's slab (block-cyclic by chunk); the rows of the last, partial chunk beyond p are copied too (the restart rewrites them)."""


def copy_prefix_d2d(kv, src_slot, dst_slot, p, chunk=5120):
    from models.demos.deepseek_v41_flash_d_p.tt.page_copy import page_copy

    con = kv.contract
    src, dst = con.slabs(src_slot), con.slabs(dst_slot)
    nrows = 0
    for c in con.configs:
        if c.get("snapshot"):  # the window snapshot is rewritten by the last chunk; the ring comes from the host checkpoint
            continue
        n = -(-int(p) // chunk) * c["stripe"] // c["ratio"]
        for layer in c["alloc"]:
            s, d = src[layer][c["name"]], dst[layer][c["name"]]
            assert s.rows == d.rows and s.width == d.width, (layer, c["name"])
            page_copy(s.tensor, d.tensor, s.batch * s.rows, d.batch * d.rows, n)
            nrows += n
    return nrows


def copy_prefix_kv(src_kv, src_slot, dst_kv, dst_slot, p, chunk=5120):
    """copy_prefix_d2d across two engine-cache allocations (pfrate 12-01, two slot classes: a small slot's rows [0, p) into a large slot, or the reverse for xconv): same configs,
    widths and per-chunk row layout; the slabs may differ in length (rows), the copied rows must fit both. -> rows copied"""
    from models.demos.deepseek_v41_flash_d_p.tt.page_copy import page_copy

    cs, cd = src_kv.contract, dst_kv.contract
    src, dst = cs.slabs(src_slot), cd.slabs(dst_slot)
    nrows = 0
    for c, c2 in zip(cs.configs, cd.configs):
        assert c["name"] == c2["name"] and c.get("snapshot") == c2.get("snapshot"), (c["name"], c2["name"])
        if c.get("snapshot"):
            continue
        n = -(-int(p) // chunk) * c["stripe"] // c["ratio"]
        for layer in c["alloc"]:
            s, d = src[layer][c["name"]], dst[layer][c["name"]]
            assert s.width == d.width and n <= s.rows and n <= d.rows, (layer, c["name"], n, s.rows, d.rows)
            page_copy(s.tensor, d.tensor, s.batch * s.rows, d.batch * d.rows, n)
            nrows += n
    return nrows


def bump_versions(state):
    """the slot state's caches saw a write: invalidate the indexer / attention memos keyed on the cache version"""
    for comp in state.compress.values():
        for t in comp.by_config().values():
            t.version += 1
