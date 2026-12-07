"""Pier agent: Pier's mini-swe-agent, with the mini-swe-agent process on the host instead of in the task container.

Why: this host's firewall (iptables `tk-evals-block`: INPUT and DOCKER-USER drop new connections from docker0/br-*
to the host and the local network) stops any container, including Pier's per-trial squid egress proxy, from
reaching the LLM server on the host. We do not loosen that. Instead the agent process runs on the host (it reaches
the server over loopback) and executes each bash action inside the task container with `docker exec`
(mswea_dockerexec.py), the architecture mini-swe-agent uses for SWE-bench.

What stays as in Pier's MiniSweAgent (and so as on the DeepSWE leaderboard):
- the task image with Pier's agent-install layers (apt curl/build-essential/git, uv, mini-swe-agent 2.4.6 under the
  agent user): install_spec() is inherited, so the container has the same tools on PATH;
- the same CLI and configs: `mini-swe-agent --yolo --model=... --task=<instruction> -c mini.yaml -c
  agent.cost_limit=0 -c <custom yaml> --exit-immediately`, mini-swe-agent 2.4.6 (host venv), same trajectory file
  and ATIF conversion (populate_context_post_run inherited), non-zero exit -> NonZeroAgentExitCodeError;
- commands run as the agent's default user, in its working directory, with mini.yaml's env and Pier's MSWEA_* /
  LITELLM_* variables and ~/.local/bin on PATH (mswea_dockerexec.py).
What differs:
- the task container has no network at all (network_allowlist() is empty, so Pier sets network_mode none): stricter
  than the leaderboard's squid allowlist, which admitted only the LLM host; no HTTP(S)_PROXY variables;
- the agent's Python process and its litellm client use host CPU/RAM, not the container's 2 CPU / 8 GB.

Use: pier run --agent-import-path pier_hostagent:HostMiniSweAgent (PYTHONPATH=this dir; env MSWEA_HOST_PYTHON = the
mini-swe-agent venv's python, MSWEA_GLOBAL_CONFIG_DIR = an empty dir so the host user's mini config is not read).
"""
import asyncio
import os
import shlex
import signal

import yaml
from pier.agents.installed.base import NonZeroAgentExitCodeError
from pier.agents.installed.mini_swe_agent import MiniSweAgent
from pier.models.agent.network import NetworkAllowlist

HERE = os.path.dirname(os.path.abspath(__file__))


class HostMiniSweAgent(MiniSweAgent):
    def network_allowlist(self) -> NetworkAllowlist:
        return NetworkAllowlist()  # no egress proxy: the container gets network_mode none

    async def run(self, instruction, environment, context) -> None:
        run_model_name = self._run_model_name
        if not run_model_name or "/" not in run_model_name:
            raise ValueError("Model name must be in the format provider/model_name")
        # what the in-container agent process would see: its container, user, cwd, PATH after ~/.local/bin/env
        probe = await environment.exec(
            command='hostname; id -un; pwd; . "$HOME/.local/bin/env" >/dev/null 2>&1; echo "$PATH"'
        )
        lines = (probe.stdout or "").strip().splitlines()
        if probe.return_code != 0 or len(lines) < 4:
            raise RuntimeError(f"container probe failed: rc={probe.return_code} {probe.stdout!r} {probe.stderr!r}")
        container, user, cwd, path = lines[-4:]
        pier_env = {
            "LITELLM_LOCAL_MODEL_COST_MAP": "true",
            "MSWEA_CONFIGURED": "true",
            "MSWEA_COST_TRACKING": "ignore_errors",
            "MSWEA_API_KEY": self._get_env("MSWEA_API_KEY") or "EMPTY",
            **(self._extra_env or {}),  # pier --ae KEY=VALUE: the in-container agent process env, inherited by commands
        }
        env_cfg = {
            "environment": {
                "environment_class": "mswea_dockerexec.DockerExecEnvironment",
                "container": container,
                "user": user,
                "cwd": cwd,
                "path": path,
                "env": pier_env,
            }
        }
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        custom = self.logs_dir / "host-custom.yaml"
        custom.write_text(self._config_yaml or "")
        envyaml = self.logs_dir / "host-environment.yaml"
        envyaml.write_text(yaml.safe_dump(env_cfg))
        config_flags = shlex.split(self._build_config_flags(custom_config_path=str(custom)))
        argv = [
            os.environ["MSWEA_HOST_PYTHON"],
            "-m",
            "minisweagent.run.mini",
            "--yolo",
            f"--model={run_model_name}",
            f"--task={instruction}",
            f"--output={self.logs_dir / 'mini-swe-agent.trajectory.json'}",
            *config_flags,
            "-c",
            str(envyaml),
            "--exit-immediately",
        ]
        penv = dict(os.environ, **pier_env)
        penv["PYTHONPATH"] = HERE
        penv.setdefault("MSWEA_GLOBAL_CONFIG_DIR", str(self.logs_dir / "mswea-global"))
        (self.logs_dir / "host-cmd.txt").write_text(" ".join(shlex.quote(a) for a in argv) + "\n")
        with open(self.logs_dir / "mini-swe-agent.txt", "wb") as out:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=out,
                stderr=asyncio.subprocess.STDOUT,
                env=penv,
                start_new_session=True,
            )
            try:
                rc = await proc.wait()
            finally:
                if proc.returncode is None:  # agent timeout or cancel: stop the host process group
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await proc.wait()
        if rc != 0:
            tail = (self.logs_dir / "mini-swe-agent.txt").read_text(errors="replace")[-2000:]
            raise NonZeroAgentExitCodeError(f"host mini-swe-agent exit {rc}\n{tail}")
