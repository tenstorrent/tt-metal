# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Cell ``pytest``: ANY one-chip test function of the candidate's tree, run as it is on the window's open device.

Nothing is resident and nothing is re-implemented: the test file is loaded from the CANDIDATE's root as a fresh
module at every request and its function is called with the device (and ``args``); it builds its inputs and its
references itself, as in a cold job. What the request saves is the process: Python, the ttnn import, the device
open and close, and every stock program the test's reference chains already put into the program cache. The verdict
is the test's own: it passes when the function returns, fails on its AssertionError.

Options (``--opt``):
    test=<file relative to the root>::<function>     e.g. models/demos/deepseek_v3_d_p/tests/hy4/test_hy4_sliced_cell.py::test_sliced_cell
    env=K=V;K=V          environment the test file reads when it is loaded (HY4_PF_CELL_REPLAYS=50;...), set for the
                         request only
    args=k=v;k=v         keyword arguments of the function besides the device (a parametrized test: rows=128); integers
                         where they parse
    modules=a.b.c;...    modules of the CANDIDATE to put in place of the server's while the test is loaded and runs
                         (the files the candidate may edit: models.demos.deepseek_v3_d_p.tt.hy4.shared_experts);
                         each is loaded from the root as a fresh module (so its ``Path(__file__).parent / "kernels"``
                         is the candidate's) and is what ``from <package> import <name>`` gives the test
    kernels=glob;glob    more files of the bundle (a stock op's kernel directory under ttnn/cpp, resolved through the
                         cwd = the root): their content decides with the default bundle (tt/hy4/*.py, tt/hy4/kernels/*,
                         tests/hy4/*.py) when the program cache is cleared
Only the fixture ``device`` exists (the window's: one chip, 32 MB trace region); a test's ``device_params``
parametrization is not applied. The test's log lines (loguru, INFO and above) come back unchanged; the client prints
them as they are, so a spec's metric regex stays the test's.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys

from .. import core

HY4 = "models/demos/deepseek_v3_d_p"


class PyTest:
    name = "pytest"
    profile = "chip"
    kind = "cwd"
    bundle = (f"{HY4}/tt/hy4/*.py", f"{HY4}/tt/hy4/kernels/*", f"{HY4}/tests/hy4/*.py")
    defaults = dict(test="", env="", args="", modules="", kernels="")
    serial = 0

    @staticmethod
    def bundle_for(opts: dict):
        return PyTest.bundle + tuple(opts["kernels"])

    @staticmethod
    def parse(opts: dict) -> dict:
        out = dict(PyTest.defaults)
        out.update(opts)
        pairs = lambda text: dict(kv.split("=", 1) for kv in str(text).split(";") if kv)  # noqa: E731
        out["env"] = pairs(out["env"])
        out["args"] = {k: int(v) if v.lstrip("-").isdigit() else v for k, v in pairs(out["args"]).items()}
        out["modules"] = [m for m in str(out["modules"]).split(";") if m]
        out["kernels"] = [g for g in str(out["kernels"]).split(";") if g]
        path, _, func = str(out["test"]).partition("::")
        assert path and func, "test=<file relative to the root>::<function>"
        assert not os.path.isabs(path) and ".." not in path.split("/"), f"{path}: relative to the candidate's root"
        out["path"], out["func"] = path, func
        return out

    def setup(self, session, opts):
        pass

    def teardown(self):
        pass

    def run(self, session, candidate, mode, opts, scope, result):
        from loguru import logger

        lines, replaced, saved_env = [], [], {k: os.environ.get(k) for k in opts["env"]}
        sink = logger.add(lambda message: lines.append(message.record["message"]), level="INFO")
        os.environ.update(opts["env"])
        try:
            for dotted in opts["modules"]:
                rel = dotted.replace(".", "/") + ".py"
                assert os.path.isfile(candidate.path(rel)), f"{dotted}: no {rel} under the candidate's root"
                parent, _, leaf = dotted.rpartition(".")
                package = importlib.import_module(parent)
                replaced.append((dotted, sys.modules.get(dotted), package, leaf, getattr(package, leaf, None)))
                spec = importlib.util.spec_from_file_location(dotted, candidate.path(rel))
                mod = importlib.util.module_from_spec(spec)
                sys.modules[dotted] = mod
                spec.loader.exec_module(mod)
                setattr(package, leaf, mod)
            PyTest.serial += 1
            spec = importlib.util.spec_from_file_location(
                f"hy4_fast_pytest_{PyTest.serial}", candidate.path(opts["path"])
            )
            test = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(test)
            fn = getattr(test, opts["func"])
            fn(session.device, **opts["args"])
            result.check(dict(name=opts["test"], tag="pytest", equal=True, of=1, n=0, line=f"{opts['test']}: passed"))
        except AssertionError as e:
            text = str(e).split("\n")[0][:600]
            result.check(
                dict(name=opts["test"], tag="pytest", equal=False, of=1, n=1, line=f"{opts['test']}: FAILED: {text}")
            )
        finally:
            logger.remove(sink)
            for dotted, old_module, package, leaf, old_attr in reversed(replaced):
                if old_module is None:
                    sys.modules.pop(dotted, None)
                else:
                    sys.modules[dotted] = old_module
                if old_attr is None:
                    if hasattr(package, leaf):
                        delattr(package, leaf)
                else:
                    setattr(package, leaf, old_attr)
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            result.extra["raw"] = lines[-400:]
            if core.MOCK and not result.checks:
                result.note(f"{opts['test']}: did not return on the mock")
