# SPDX-License-Identifier: Apache-2.0
"""Local Bfp2_b CB constructor for the expert operand experiment."""

import importlib.util
import os
import re
import shlex
import subprocess
from functools import cache
from pathlib import Path


def compile_bridge(output, root):
    """Use the same headers, ABI defines and nanobind archive as the checkout."""
    build = (root / "build").resolve()
    config = (build / "build.ninja").read_text()
    target = "build ttnn/CMakeFiles/ttnn.dir/cpp/ttnn-nanobind/program_spec.cpp.o:"
    block = config.split(target, 1)[1].split("\n\n", 1)[0]
    opts = {k: shlex.split(v) for k, v in re.findall(r"^  (INCLUDES|DEFINES) = (.*)$", block, re.M)}
    compiler = re.search(r"^CMAKE_CXX_COMPILER:[^=]+=(.+)$", (build / "CMakeCache.txt").read_text(), re.M)
    subprocess.run(
        [
            compiler[1],
            "-std=c++20",
            "-fPIC",
            "-shared",
            "-fvisibility=hidden",
            "-Os",
            "-DNDEBUG",
            *opts["DEFINES"],
            *opts["INCLUDES"],
            str(Path(__file__).with_suffix(".cpp").resolve()),
            str(build / "ttnn/libnanobind-static-abi3.a"),
            "-o",
            str(output.resolve()),
        ],
        check=True,
        cwd=build,
    )


@cache
def bridge():
    # Each board job has a private working directory.
    path = Path.cwd() / "_nemo_expert_format.so"
    compile_bridge(path, Path(os.environ["TT_METAL_HOME"]))
    spec = importlib.util.spec_from_file_location("_nemo_expert_format", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    compile_bridge(Path(__file__).resolve().parents[1] / ".work/descriptor.so", Path.cwd())
