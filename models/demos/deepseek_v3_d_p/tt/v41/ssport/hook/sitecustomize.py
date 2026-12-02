# ssport hook (tt-blaze DS41F prefill port, 12-02): loaded by every Python process of ssinghal's 0.25.0 server image when
# /ssport is on PYTHONPATH and SSPORT_HOOK=1. It patches ONLY the process that imports their vLLM model module: after
# DeepseekV41ForCausalLM.initialize_vllm_model returns, it keeps the model object and starts a localhost-only control
# port (SSPORT_PORT, default 18990) that executes Python snippets in that process (namespace: M = the model, plus any
# globals a snippet leaves behind). Used to read the KV pool and develop the export to our ring's contract without a
# 36-minute reboot per try. Snippets are only sent while the server is idle.
import os
import sys

if os.environ.get("SSPORT_HOOK") == "1":
    import contextlib
    import importlib.abc
    import importlib.machinery
    import io
    import socket
    import threading
    import time
    import traceback

    TARGET = "models.demos.blackhole.deepseek_v41_flash.tt.generator_vllm"
    NS = {"__name__": "ssport_ns"}
    _started = [False]

    def _log(msg):
        try:
            with open(os.environ.get("SSPORT_LOG", "/tmp/ssport_hook.log"), "a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} pid {os.getpid()} {msg}\n")
        except Exception:
            pass

    def _serve(port):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(4)
        _log(f"control port {port} listening")
        while True:
            c, _ = srv.accept()
            try:
                buf = b""
                while not buf.endswith(b"\n#<<END>>\n"):
                    d = c.recv(1 << 20)
                    if not d:
                        break
                    buf += d
                code = buf.decode()[: -len("\n#<<END>>\n")] if buf.endswith(b"\n#<<END>>\n") else buf.decode()
                out = io.StringIO()
                t0 = time.time()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    try:
                        exec(compile(code, "<ssport>", "exec"), NS)
                    except BaseException:
                        traceback.print_exc()
                out.write(f"\n[ssport] {time.time() - t0:.2f} s\n")
                c.sendall(out.getvalue().encode())
            except Exception as e:
                _log(f"control error {e!r}")
            finally:
                c.close()

    def _patch(mod):
        cls = getattr(mod, "DeepseekV41ForCausalLM", None)
        if cls is None:
            _log("no DeepseekV41ForCausalLM")
            return
        orig = cls.initialize_vllm_model

        def wrapped(*a, **k):
            m = orig.__func__(*a, **k) if hasattr(orig, "__func__") else orig(*a, **k)
            NS["M"] = m
            if not _started[0]:
                _started[0] = True
                threading.Thread(
                    target=_serve, args=(int(os.environ.get("SSPORT_PORT", "18990")),), daemon=True
                ).start()
                import ssport_live

                ssport_live.start_data_port()
            _log("model captured")
            return m

        cls.initialize_vllm_model = classmethod(wrapped) if hasattr(orig, "__func__") else wrapped
        _log("patched initialize_vllm_model")
        import ssport_live

        ssport_live.install(cls)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != TARGET:
                return None
            for f in sys.meta_path:
                if f is self:
                    continue
                spec = f.find_spec(name, path, target) if hasattr(f, "find_spec") else None
                if spec is not None:
                    real = spec.loader

                    class _L(importlib.abc.Loader):
                        def create_module(self, s):
                            return real.create_module(s)

                        def exec_module(self, module):
                            real.exec_module(module)
                            _patch(module)

                    spec.loader = _L()
                    return spec
            return None

    sys.meta_path.insert(0, _Finder())
