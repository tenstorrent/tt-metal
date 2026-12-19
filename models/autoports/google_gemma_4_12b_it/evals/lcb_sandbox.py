"""In-container LiveCodeBench grader: runs ONE model-generated program against its tests. Never run on the host.

lcb_grade.py starts it as `python -I /opt/lcb/lcb_sandbox.py` inside a python:3.11-slim container (no network,
read-only root, tmpfs workdir, memory/CPU/pids limits, non-root, no capabilities) and pipes one JSON job to stdin:
  {"code": str, "inputs": [str], "outputs": [str], "fn_name": str | null, "timeout": int, "nonce": str}
It prints one line `<nonce>{"results": [...], "metadata": {...}}` to the real stdout (the last such line counts;
the program's own prints may come before it).

Port of LiveCodeBench lcb_runner/evaluation/testing_util.py and compute_code_generation_metrics.check_correctness
(github.com/LiveCodeBench/LiveCodeBench @ 28fef95e, MIT licence): same import header, same stdin mock (with
sys.stdin.buffer), same __main__ unwrapping and wrapped_function, same comparisons (stdin: per line after strip, then
as Decimals; functional: == after tuple -> list), same per-test SIGALRM timeout, early exit on the first failure,
same reliability_guard, same global timeout (timeout + 1) x n_tests + 5 s with every test -1 when it fires, and
sys.set_int_max_str_digits(50000). Result codes: True pass, -1 global timeout, -2 wrong answer, -3 time limit,
-4 runtime/compile error. Only difference: results come back over a pipe instead of a multiprocessing.Manager list.
"""

import ast
import faulthandler
import json
import multiprocessing
import os
import platform
import signal
import sys
import time
from decimal import Decimal
from io import StringIO
from types import ModuleType
from unittest.mock import mock_open, patch

if os.path.isdir("/opt/lcbdeps"):  # numpy for the program (the official runner's environment has it)
    sys.path.insert(0, "/opt/lcbdeps")
try:
    import numpy as np  # noqa: F401  (testing_util imports it: the program's `import numpy` is then free)
except ImportError:
    np = None

import_string = "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"


def truncatefn(s, length=300):
    if not isinstance(s, str):
        s = str(s)
    if len(s) <= length:
        return s
    return s[: length // 2] + "...(truncated) ..." + s[-length // 2 :]


class TimeoutException(Exception):
    pass


def timeout_handler(signum, frame):
    print("timeout occured: alarm went off")
    raise TimeoutException


class Capturing(list):
    def __enter__(self):
        self._stdout = sys.stdout
        sys.stdout = self._stringio = StringIO()
        self._stringio.close = lambda x: 1
        return self

    def __exit__(self, *args):
        self.append(self._stringio.getvalue())
        del self._stringio
        sys.stdout = self._stdout


class MockStdinWithBuffer:
    def __init__(self, inputs: str):
        self.inputs = inputs
        self._stringio = StringIO(inputs)
        self.buffer = MockBuffer(inputs)

    def read(self, *args):
        return self.inputs

    def readline(self, *args):
        return self._stringio.readline(*args)

    def readlines(self, *args):
        return self.inputs.split("\n")

    def __getattr__(self, name):
        return getattr(self._stringio, name)


class MockBuffer:
    def __init__(self, inputs: str):
        self.inputs = inputs.encode("utf-8")

    def read(self, *args):
        return self.inputs

    def readline(self, *args):
        return self.inputs.split(b"\n")[0] + b"\n"


def clean_if_name(code: str) -> str:
    try:
        astree = ast.parse(code)
        last_block = astree.body[-1]
        if isinstance(last_block, ast.If):
            condition = last_block.test
            if ast.unparse(condition).strip() == "__name__ == '__main__'":
                code = ast.unparse(astree.body[:-1]) + "\n" + ast.unparse(last_block.body)
    except Exception:
        pass
    return code


def make_function(code: str) -> str:
    try:
        import_stmts = []
        all_other_stmts = []
        astree = ast.parse(code)
        for stmt in astree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                import_stmts.append(stmt)
            else:
                all_other_stmts.append(stmt)
        function_ast = ast.FunctionDef(
            name="wrapped_function",
            args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=all_other_stmts,
            decorator_list=[],
            lineno=-1,
        )
        return import_string + "\n" + ast.unparse(import_stmts) + "\n" + ast.unparse(function_ast)
    except Exception:
        return code


def call_method(method, inputs):
    if isinstance(inputs, list):
        inputs = "\n".join(inputs)
    inputs_line_iterator = iter(inputs.split("\n"))
    mock_stdin = MockStdinWithBuffer(inputs)

    @patch("builtins.open", mock_open(read_data=inputs))
    @patch("sys.stdin", mock_stdin)
    @patch("sys.stdin.readline", lambda *args: next(inputs_line_iterator))
    @patch("sys.stdin.readlines", lambda *args: inputs.split("\n"))
    @patch("sys.stdin.read", lambda *args: inputs)
    def _inner_call_method(_method):
        try:
            return _method()
        except SystemExit:
            pass

    return _inner_call_method(method)


def get_function(compiled_sol, fn_name: str):
    try:
        assert hasattr(compiled_sol, fn_name)
        return getattr(compiled_sol, fn_name)
    except Exception:
        return


def compile_code(code: str, timeout: int):
    signal.alarm(timeout)
    try:
        tmp_sol = ModuleType("tmp_sol", "")
        exec(code, tmp_sol.__dict__)
        if "class Solution" in code:
            compiled_sol = tmp_sol.Solution()
        else:
            compiled_sol = tmp_sol
        assert compiled_sol is not None
    finally:
        signal.alarm(0)
    return compiled_sol


def convert_line_to_decimals(line: str):
    try:
        decimal_line = [Decimal(elem) for elem in line.split()]
    except Exception:
        return False, []
    return True, decimal_line


def get_stripped_lines(val: str):
    val = val.strip()
    return [val_line.strip() for val_line in val.split("\n")]


def grade_call_based(code: str, all_inputs: list, all_outputs: list, fn_name: str, timeout: int):
    code = import_string + "\n\n" + code
    compiled_sol = compile_code(code, timeout)
    if compiled_sol is None:
        return
    method = get_function(compiled_sol, fn_name)
    if method is None:
        return
    all_inputs = [[json.loads(line) for line in inputs.split("\n")] for inputs in all_inputs]
    all_outputs = [json.loads(output) for output in all_outputs]
    total_execution = 0
    all_results = []
    for idx, (gt_inp, gt_out) in enumerate(zip(all_inputs, all_outputs)):
        signal.alarm(timeout)
        faulthandler.enable()
        try:
            start = time.time()
            prediction = method(*gt_inp)
            total_execution += time.time() - start
            signal.alarm(0)
            if isinstance(prediction, tuple):
                prediction = list(prediction)
            tmp_result = prediction == gt_out
            all_results.append(tmp_result)
            if not tmp_result:
                return all_results, {
                    "output": truncatefn(prediction),
                    "inputs": truncatefn(gt_inp),
                    "expected": truncatefn(gt_out),
                    "error_code": -2,
                    "error_message": "Wrong Answer",
                }
        except Exception as e:
            signal.alarm(0)
            if "timeoutexception" in repr(e).lower():
                all_results.append(-3)
                return all_results, {
                    "error": repr(e),
                    "error_code": -3,
                    "error_message": "Time Limit Exceeded",
                    "inputs": truncatefn(gt_inp),
                    "expected": truncatefn(gt_out),
                }
            all_results.append(-4)
            return all_results, {
                "error": repr(e),
                "error_code": -4,
                "error_message": "Runtime Error",
                "inputs": truncatefn(gt_inp),
                "expected": truncatefn(gt_out),
            }
        finally:
            signal.alarm(0)
            faulthandler.disable()
    return all_results, {"execution time": total_execution}


def grade_stdio(code: str, all_inputs: list, all_outputs: list, timeout: int):
    code = clean_if_name(code)
    code = make_function(code)
    compiled_sol = compile_code(code, timeout)
    if compiled_sol is None:
        return
    method = get_function(compiled_sol, "wrapped_function")
    if method is None:
        return
    all_results = []
    total_execution_time = 0
    for idx, (gt_inp, gt_out) in enumerate(zip(all_inputs, all_outputs)):
        signal.alarm(timeout)
        faulthandler.enable()
        signal.alarm(timeout)
        with Capturing() as captured_output:
            try:
                start = time.time()
                call_method(method, gt_inp)
                total_execution_time += time.time() - start
                signal.alarm(0)
            except Exception as e:
                signal.alarm(0)
                if "timeoutexception" in repr(e).lower():
                    all_results.append(-3)
                    return all_results, {
                        "error": repr(e),
                        "error_code": -3,
                        "error_message": "Time Limit Exceeded",
                        "inputs": truncatefn(gt_inp),
                        "expected": truncatefn(gt_out),
                    }
                all_results.append(-4)
                return all_results, {
                    "error": repr(e),
                    "error_code": -4,
                    "error_message": "Runtime Error",
                    "inputs": truncatefn(gt_inp),
                    "expected": truncatefn(gt_out),
                }
            finally:
                signal.alarm(0)
                faulthandler.disable()
        prediction = captured_output[0]
        stripped_prediction_lines = get_stripped_lines(prediction)
        stripped_gt_out_lines = get_stripped_lines(gt_out)
        WA_send_args = {
            "output": truncatefn(prediction),
            "inputs": truncatefn(gt_inp),
            "expected": truncatefn(gt_out),
            "error_code": -2,
        }
        if len(stripped_prediction_lines) != len(stripped_gt_out_lines):
            all_results.append(-2)
            WA_send_args["error_message"] = "Wrong answer: mismatched output length"
            return all_results, WA_send_args
        for output_line_idx, (pl, gl) in enumerate(zip(stripped_prediction_lines, stripped_gt_out_lines)):
            WA_send_args[
                "error_message"
            ] = f"Wrong answer at output_line_idx={output_line_idx}: {truncatefn(pl)} != {truncatefn(gl)}"
            if pl == gl:
                continue
            success, dp = convert_line_to_decimals(pl)
            if not success:
                all_results.append(-2)
                return all_results, WA_send_args
            success, dg = convert_line_to_decimals(gl)
            if not success:
                all_results.append(-2)
                return all_results, WA_send_args
            if dp == dg:
                continue
            all_results.append(-2)
            return all_results, WA_send_args
        all_results.append(True)
    return all_results, {"execution time": total_execution_time}


def reliability_guard(maximum_memory_bytes=None):
    """Official reliability_guard (not a sandbox: the container is)."""
    if maximum_memory_bytes is not None:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
        resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
        if not platform.uname().system == "Darwin":
            resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))
    faulthandler.disable()
    import builtins

    builtins.quit = None
    os.environ["OMP_NUM_THREADS"] = "1"
    for name in (
        "kill system putenv remove removedirs rmdir fchdir setuid fork forkpty killpg rename renames truncate "
        "replace unlink fchmod fchown chmod chown chroot lchflags lchmod lchown getcwd chdir"
    ).split():
        setattr(os, name, None)
    import shutil

    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None
    import subprocess

    subprocess.Popen = None
    builtins.help = None  # official: __builtins__["help"] = None (a dict there, a module here)
    for m in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
        sys.modules[m] = None


def run_test(job: dict):
    signal.signal(signal.SIGALRM, timeout_handler)
    reliability_guard()
    timeout = job["timeout"]
    fn = job.get("fn_name")
    grade = grade_call_based if fn is not None else grade_stdio
    kw = {"fn_name": fn} if fn is not None else {}
    signal.alarm(timeout)
    try:
        results, metadata = grade(
            code=job["code"], all_inputs=job["inputs"], all_outputs=job["outputs"], timeout=timeout, **kw
        )  # unpacked inside the try, as official: a None (no method / no Solution) is a -4
        return results, metadata
    except Exception as e:
        return [-4], {"error_code": -4, "error_message": f"Error during testing: {e}"}
    finally:
        signal.alarm(0)


def _child(job, conn):
    try:
        res, meta = run_test(job)
    except BaseException as e:  # noqa: BLE001  (official: a crash here is a TestRunnerError, -5)
        res, meta = [-4], {"error_code": -5, "error_message": f"TestRunnerError: {e!r}"}
    fixed = []
    for e in res:  # official evaluate_generations_by_problem: numpy scalars -> python
        if np is not None and isinstance(e, np.ndarray):
            e = e.item(0)
        if np is not None and isinstance(e, np.bool_):
            e = bool(e)
        if not isinstance(e, (bool, int)):
            e = bool(e)
        fixed.append(e)
    conn.send((fixed, json.loads(json.dumps(meta, default=str))))
    conn.close()


def main():
    sys.set_int_max_str_digits(50000)
    real_out = sys.stdout
    job = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    n = len(job["inputs"])
    ctx = multiprocessing.get_context("fork")
    rd, wr = ctx.Pipe(duplex=False)
    t0 = time.time()
    p = ctx.Process(target=_child, args=(job, wr))
    p.start()
    wr.close()
    global_timeout = (job["timeout"] + 1) * n + 5
    got = None
    try:
        if rd.poll(global_timeout):
            got = rd.recv()
    except (EOFError, OSError):
        got = None
    p.join(timeout=1)
    if p.is_alive():
        p.kill()
        p.join(timeout=5)
    if got is None:
        out = {"results": [-1] * n, "metadata": {"error_code": -1, "error_message": "global timeout or crash"}}
    else:
        out = {"results": got[0], "metadata": got[1]}
    out["exitcode"] = p.exitcode
    out["wall_s"] = round(time.time() - t0, 3)
    real_out.write("\n" + job["nonce"] + json.dumps(out) + "\n")
    real_out.flush()


if __name__ == "__main__":
    main()
