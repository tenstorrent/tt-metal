# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DFly2 drafter's conversion made by the start's prepare step (serve/prepare_on_start.py, HY4_DFLY2_WEIGHTS), on
the host: no device. A small checkpoint shaped like tencent/Hy4 (config.json, index, embedding, shard 245 of a small
random drafter: fused/dfly2 tests' test_weights_host helpers); the real weights.convert, check and verify with the
small config, its dense containers and hidden halves (full-dims layouts) stubbed by files of the real names.

test_plan_the_drafter       the DFly2 form (dfly2 in the model's arguments) with HY4_DFLY2_WEIGHTS and a checkpoint
                            with a drafter: one item; the plain form, the variable unset, the preview (no shard 245):
                            none (a line says why)
test_missing_is_converted_and_verified
                            an empty directory: converted under the root's lock, checked part by part and verified
                            (full hashes) by the builder; a second start only checks (no builder, no lock file, fast)
test_torn_is_converted_again
                            a conversion without stamp.json (stopped), or one whose record lacks a part: converted again
test_foreign_is_refused     a stamp of another revision, backbone or configuration, or tables of another embedding:
                            refused with the difference, never converted over (with HY4_PREPARE_EXPERTS=rebuild and
                            check-only too), every byte left as it was
test_stale_only_with_rebuild
                            a stamp of another format (this tree's): refused unless HY4_PREPARE_EXPERTS=rebuild, then
                            converted again
test_check_only             BoardEngine.open's call and HY4_PREPARE_EXPERTS=0 with no drafter: an error that names the
                            variable, the directory and the command; nothing written
test_two_starts             two starts at once: one converts, the other waits for the lock and converts nothing
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from models.experimental.hy4_preview.fused.dfly2 import weights as WT
from models.experimental.hy4_preview.fused.dfly2.tests import test_weights_host as TW
from models.experimental.hy4_preview.fused.serve import prepare_on_start as P
from models.experimental.hy4_preview.fused.serve.tests.test_prepare_on_start import Done, write_layer
from models.experimental.hy4_preview.reference import dfly2 as D

ARGS = {"layers": 4, "shared_layers": [1], "dfly2": "bf16", "block_max": 7}
REVISION = "d" * 40


@pytest.fixture
def small(monkeypatch):
    """The small drafter's config wherever the step reads tencent/Hy4's config.json; the full-dims parts stubbed."""
    monkeypatch.setattr(D.Dfly2Config, "from_hf", staticmethod(lambda config: TW.small_cfg()))

    def dense(out, source, i):
        item = P.Item("dense", str(WT.dense_root(out)), WT.DRAFT_SLOTS[i])
        write_layer(item)
        return {"bytes": 8 * len(item.files())}

    def halves(out, parts, chips=range(WT.CHIPS)):
        for name in WT.HALVES:
            for chip in chips:
                path = WT.half_path(out, name, chip)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"h" * 16)
        return 16 * len(WT.HALVES) * len(chips)

    monkeypatch.setattr(WT, "prepare_dense", dense)
    monkeypatch.setattr(WT, "prepare_halves", halves)


def checkpoint(root: Path, config=None, seed=3) -> Path:
    embedding, _ = TW.tables(seed)
    return TW.small_checkpoint(root, TW.small_model(), embedding, config=config)


@pytest.fixture
def env(tmp_path, small):
    home = tmp_path / "tt-metal"
    (home / P.MOCK_DESC).parent.mkdir(parents=True)
    (home / P.MOCK_DESC).write_text("")
    model = checkpoint(tmp_path / "Hy4")
    return {
        "TT_METAL_HOME": str(home),
        "HY4_HF_MODEL": str(model),
        "HY4_HF_REVISION": REVISION,
        "HY4_ROPE_PAIRING": "interleaved",
        "HY4_DFLY2_WEIGHTS": str(tmp_path / "dfly2"),
    }


class Converter:
    """Stand-in for ``_spawn``: the builder's work (build_drafter) in this process, in the child's environment."""

    def __init__(self, delay=0.0):
        self.built, self.delay = [], delay

    def __call__(self, item, cenv):
        assert item.kind == "dfly2" and cenv["TT_METAL_MOCK_CLUSTER_DESC_PATH"].endswith("blackhole_galaxy.yaml")
        self.built.append(item)
        time.sleep(self.delay)
        with P._environ(cenv):
            P.build_drafter(item)
        return Done()


def snapshot(directory: Path) -> dict:
    """Every file under ``directory``: its bytes, inode and mtime (the lock file's bytes are none)."""
    return {
        str(p.relative_to(directory)): (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def drafter_items(env, args=ARGS):
    return [item for item in P.plan(args, env) if item.kind == "dfly2"]


def test_plan_the_drafter(env, tmp_path, capsys):
    assert drafter_items(env) == [P.Item("dfly2", env["HY4_DFLY2_WEIGHTS"], 0)]
    assert P.drafter_shard(env) == Path(env["HY4_HF_MODEL"]) / WT.SHARD_FILE
    assert drafter_items(env, {**ARGS, "dfly2_mechanical": True})[0].mechanical
    # the plain form (no dfly2), the variable unset: not looked at
    assert drafter_items(env, {k: v for k, v in ARGS.items() if k != "dfly2"}) == []
    assert drafter_items({k: v for k, v in env.items() if k != "HY4_DFLY2_WEIGHTS"}) == []
    # the preview: no shard 245 in its index, no HY4_DFLY_SHARD
    preview = tmp_path / "preview"
    preview.mkdir()
    (preview / "config.json").write_text(json.dumps(TW.PREVIEW_CONFIG))
    (preview / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {WT.EMBEDDING: "a.safetensors"}}))
    assert drafter_items({**env, "HY4_HF_MODEL": str(preview)}) == []
    assert "HY4_DFLY2_WEIGHTS not looked at: no drafter" in capsys.readouterr().out
    # HY4_DFLY_SHARD names the shard whatever the index says
    shard = Path(env["HY4_HF_MODEL"]) / WT.SHARD_FILE
    assert P.drafter_shard({**env, "HY4_HF_MODEL": str(preview), WT.SHARD_ENV: str(shard)}) == shard


def test_plain_and_preview_are_untouched(env, tmp_path):
    """The plain form and the preview's launch: the drafter's directory is not created, read or locked."""
    out = Path(env["HY4_DFLY2_WEIGHTS"])
    builder = Converter()
    plain = {k: v for k, v in ARGS.items() if k != "dfly2"}
    assert P.ensure(plain, env=env, build=builder) == [] and builder.built == []
    preview = tmp_path / "preview"
    preview.mkdir()
    (preview / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    assert P.ensure(ARGS, env={**env, "HY4_HF_MODEL": str(preview)}, build=builder) == [] and builder.built == []
    assert not out.exists()


def test_missing_is_converted_and_verified(env, capsys):
    out = Path(env["HY4_DFLY2_WEIGHTS"])
    out.mkdir()  # (an empty directory, as the launcher asks for)
    builder = Converter()
    built = P.ensure(ARGS, env=env, build=builder)
    assert [i.kind for i in built] == ["dfly2"] and len(builder.built) == 1
    logged = capsys.readouterr().out
    assert "the drafter -> " in logged and "verified in" in logged and "embedding_sha256, shard_sha256 equal" in logged
    assert "HY4_PREPARE expert files complete: the drafter's conversion built" in logged
    record = json.loads((out / WT.STAMP_FILE).read_text())
    assert record["complete"] and record["parts"] == sorted(WT.PARTS) and record["stamp"]["configuration"] == "hy4"
    assert record["stamp"]["backbone"]["revision"] == REVISION and record["full"]["shard_sha256"]
    want, emb = P.drafter_want(env)
    assert record["stamp"] == want and P.drafter_state(built[0], lambda: (want, emb)) == "complete"
    # the files are what weights.py's own checks and loaders take
    with P._environ(env):
        WT.verify(out, P.drafter_shard(env), WT.read_embedding())
        assert set(WT.load_tables(out, want)) == set(WT.TABLES)
    # a second start only checks: no builder, nothing written (not even a lock), about a second
    before = snapshot(out)
    t0 = time.time()
    assert P.ensure(ARGS, env=env, build=builder) == [] and P.ensure(ARGS, env=env, check_only=True) == []
    assert time.time() - t0 < 10 and len(builder.built) == 1 and snapshot(out) == before
    assert "and the drafter's conversion checked in" in capsys.readouterr().out
    # the lock of the first start is in the directory; nothing else of the step's
    assert sorted(p.name for p in out.iterdir()) == sorted([P.LOCK, WT.STAMP_FILE, *WT.PARTS])


def test_torn_is_converted_again(env, expect_error):
    out = Path(env["HY4_DFLY2_WEIGHTS"])
    builder = Converter()
    P.ensure(ARGS, env=env, build=builder)
    item = drafter_items(env)[0]
    (out / WT.STAMP_FILE).unlink()  # (a conversion that stopped before its stamp)
    assert P.state(item) == "incomplete: no stamp.json (a conversion that did not finish)"
    with expect_error(P.PrepareError, "HY4_DFLY2_WEIGHTS=.*incomplete"):
        P.ensure(ARGS, env=env, check_only=True)
    assert P.ensure(ARGS, env=env, build=builder) == [item] and len(builder.built) == 2
    record = json.loads((out / WT.STAMP_FILE).read_text())
    (out / WT.STAMP_FILE).write_text(json.dumps(dict(record, parts=["dense", "tables"])))
    assert P.drafter_state(item, lambda: P.drafter_want(env)).startswith("incomplete: no halves in the record")
    (out / WT.STAMP_FILE).write_text(json.dumps(dict(record, complete=False)))
    assert P.drafter_state(item) == "incomplete: the conversion did not finish"
    (out / WT.STAMP_FILE).write_text(json.dumps(record))
    WT.half_path(out, "down", 7).unlink()
    assert P.drafter_state(item) == "incomplete: no halves/down/chip07"
    assert P.ensure(ARGS, env=env, build=builder) == [item] and len(builder.built) == 3
    assert P.drafter_state(item, lambda: P.drafter_want(env)) == "complete"


def edit_stamp(out: Path, **fields):
    record = json.loads((out / WT.STAMP_FILE).read_text())
    for path, value in fields.items():
        node = record
        *head, last = path.split("__")
        for k in head:
            node = node[k]
        node[last] = value
    (out / WT.STAMP_FILE).write_text(json.dumps(record))


@pytest.mark.parametrize(
    "field, value, says",
    [
        ("stamp__drafter__revision", "e" * 40, "'drafter': {'revision': ('" + "e" * 40),
        ("stamp__backbone__name", "tencent/Hy4-preview", "'backbone': {'name': ('tencent/Hy4-preview'"),
        ("stamp__configuration", "mechanical", "'configuration': ('mechanical', 'hy4')"),
        ("stamp__drafter__shard__sample_sha256", "0" * 32, "'shard': {'sample_sha256': ('" + "0" * 32),
        ("embedding__sha", "0" * 32, "tables of another embedding"),
    ],
)
def test_foreign_is_refused(env, field, value, says, expect_error):
    out = Path(env["HY4_DFLY2_WEIGHTS"])
    builder = Converter()
    P.ensure(ARGS, env=env, build=builder)
    edit_stamp(out, **{field: value})
    item = drafter_items(env)[0]
    assert P.drafter_state(item, lambda: P.drafter_want(env)).startswith("foreign:")
    before = snapshot(out)
    for switch, check_only in (("1", False), ("rebuild", False), ("0", False), ("1", True)):
        with expect_error(P.PrepareError, "never converted over") as error:
            P.ensure(ARGS, env={**env, P.SWITCH: switch}, build=builder, check_only=check_only)
        text = str(error.value)
        assert "never converted over, not even with HY4_PREPARE_EXPERTS=rebuild" in text and says in text, text
        assert f"HY4_DFLY2_WEIGHTS={out}: foreign:" in text
    assert len(builder.built) == 1 and snapshot(out) == before


def test_stale_only_with_rebuild(env, expect_error):
    out = Path(env["HY4_DFLY2_WEIGHTS"])
    builder = Converter()
    P.ensure(ARGS, env=env, build=builder)
    edit_stamp(out, stamp__format=WT.FORMAT - 1)
    item = drafter_items(env)[0]
    assert P.drafter_state(item, lambda: P.drafter_want(env)) == f"stale: {{'format': ({WT.FORMAT - 1}, {WT.FORMAT})}}"
    before = snapshot(out)
    with expect_error(P.PrepareError, "not built again in place unless") as error:
        P.ensure(ARGS, env=env, build=builder)
    assert f"HY4_DFLY2_WEIGHTS={out}: the drafter's conversion: stale: {{'format'" in str(error.value)
    assert snapshot(out) == before and len(builder.built) == 1
    assert P.ensure(ARGS, env={**env, P.SWITCH: "rebuild"}, build=builder) == [item] and len(builder.built) == 2
    assert P.drafter_state(item, lambda: P.drafter_want(env)) == "complete"


def test_check_only(env, expect_error):
    out = Path(env["HY4_DFLY2_WEIGHTS"])
    builder = Converter()
    for e, check_only in (({**env, P.SWITCH: "0"}, False), (env, True)):
        with expect_error(P.PrepareError, "missing or incomplete") as error:
            P.ensure(ARGS, env=e, build=builder, check_only=check_only)
        text = str(error.value)
        assert f"HY4_DFLY2_WEIGHTS={out}: the drafter's conversion (missing)" in text, text
        assert f"python -m models.experimental.hy4_preview.fused.dfly2.weights --out {out}" in text
        assert "HY4_PREPARE_EXPERTS=1 HY4_DFLY2_WEIGHTS=" in text  # (the command that makes all of them)
    assert builder.built == [] and not out.exists()


def test_two_starts(env):
    """Two starts at once: the second waits for the first's lock of the directory, then finds the drafter complete."""
    builder = Converter(delay=1.0)
    results = {}

    def start(n):
        results[n] = P.ensure(ARGS, env=env, build=builder)

    threads = [threading.Thread(target=start, args=(n,)) for n in range(2)]
    for t in threads:
        t.start()
        time.sleep(0.3)
    for t in threads:
        t.join(60)
    assert len(builder.built) == 1 and sorted(len(r) for r in results.values()) == [0, 1]
    assert P.drafter_state(drafter_items(env)[0], lambda: P.drafter_want(env)) == "complete"
