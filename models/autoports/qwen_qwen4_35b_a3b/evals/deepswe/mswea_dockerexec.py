"""mini-swe-agent environment: run each action inside an existing task container with `docker exec`.

Used by pier_hostagent.py (mini-swe-agent process on the host, commands in the Pier task container). It mirrors
what mini-swe-agent's LocalEnvironment does when Pier runs the agent inside the container:
- `/bin/sh -c <command>` (LocalEnvironment: Popen(shell=True)), in the agent's cwd, as the agent's user;
- environment = the container's process env + mini.yaml's environment.env + the variables Pier sets for the agent
  process (MSWEA_*, LITELLM_LOCAL_MODEL_COST_MAP) + PATH with ~/.local/bin first (Pier sources ~/.local/bin/env);
  the egress-proxy variables are not set because the container has no network at all (network_mode none);
- per-command timeout (30 s default): the command runs under coreutils `timeout -s KILL`, which kills the
  command's whole process group, as LocalEnvironment's killpg does; the result carries the same TimeoutExpired
  exception_info text.
Template variables (system/release/version/machine from platform.uname()) are the host's, which the container
shares (same kernel), so the rendered prompts are the ones the in-container agent would get.
"""
import subprocess
import time
from typing import Any

from minisweagent.environments.local import LocalEnvironment, LocalEnvironmentConfig


class DockerExecEnvironmentConfig(LocalEnvironmentConfig):
    container: str
    user: str = ""
    path: str = ""


class DockerExecEnvironment(LocalEnvironment):
    def __init__(self, **kwargs):
        super().__init__(config_class=DockerExecEnvironmentConfig, **kwargs)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        command = action.get("command", "")
        cwd = cwd or self.config.cwd
        timeout = timeout or self.config.timeout
        argv = ["docker", "exec"]
        if cwd:
            argv += ["-w", cwd]
        if self.config.user:
            argv += ["-u", self.config.user]
        env = dict(self.config.env)
        if self.config.path:
            env["PATH"] = self.config.path
        for k, v in env.items():
            argv += ["-e", f"{k}={v}"]
        argv += [self.config.container, "timeout", "-s", "KILL", str(timeout), "/bin/sh", "-c", command]
        t0 = time.time()
        try:
            p = subprocess.run(
                argv,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout + 60,
            )
            if p.returncode == 137 and time.time() - t0 >= timeout - 0.5:
                raise subprocess.TimeoutExpired(command, timeout, output=p.stdout)
            output = {"output": p.stdout, "returncode": p.returncode, "exception_info": ""}
        except Exception as e:
            raw_output = getattr(e, "output", None)
            raw_output = (
                raw_output.decode("utf-8", errors="replace") if isinstance(raw_output, bytes) else (raw_output or "")
            )
            output = {
                "output": raw_output,
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
        self._check_finished(output)
        return output
