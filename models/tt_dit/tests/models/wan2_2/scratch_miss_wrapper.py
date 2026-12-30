# Runs pytest with the given args and prints every ttnn op call that adds program cache entries,
# with the tt_dit frames of its Python stack. Fed to python on stdin: `python - <pytest args>`.
import sys
import traceback

import pytest
import ttnn
import ttnn.decorators

meshes = []
_open = ttnn.open_mesh_device


def _open_and_keep(*args, **kwargs):
    mesh = _open(*args, **kwargs)
    meshes.append(mesh)
    return mesh


ttnn.open_mesh_device = _open_and_keep


def _entries():
    return meshes[-1].num_program_cache_entries() if meshes else 0


def _wrap(cls):
    call = cls.__call__

    def watched(self, *args, **kwargs):
        before = _entries()
        out = call(self, *args, **kwargs)
        after = _entries()
        if after > before:
            frames = [f for f in traceback.extract_stack()[:-1] if "models/tt_dit" in f.filename]
            where = " <- ".join(f"{f.filename.split('models/tt_dit/')[-1]}:{f.lineno}" for f in frames[::-1][:4])
            shapes = [tuple(a.shape) for a in args if isinstance(a, ttnn.Tensor)]
            print(f"MISS +{after - before} total {after} {getattr(self, 'python_fully_qualified_name', self)} {shapes} {where}", flush=True)
        return out

    cls.__call__ = watched


for name in ("FastOperation", "Operation"):
    cls = getattr(ttnn.decorators, name, None)
    if cls is not None:
        _wrap(cls)

sys.exit(pytest.main(sys.argv[1:]))
