"""Harbor agent: mini-swe-agent (v2, tool-calling bash, default interactive config `mini.yaml`, yolo, exit immediately) running
on the HOST, with every command executed in the task container through Harbor's environment.exec.

Why host-side: this host's firewall (iptables rules tagged tk-evals-block) drops NEW connections from docker bridges to the host
and the LAN, so an agent installed inside the task container (Harbor's built-in `mini-swe-agent`, `vibe`) cannot reach the model
server. Running the agent loop on the host keeps the model traffic on the host, as our SWE-bench eval does.

What it mirrors from an in-container `mini-swe-agent --yolo --exit-immediately -c mini` run (Harbor's installed agent, which AA's
Intelligence Index TB 4.1 / TB-Science setups describe as "mini-swe-agent, default interactive config and prompts, native bash
tool, no compaction"):
- the same agent class (InteractiveAgent, mode yolo, confirm_exit false), config file (mini.yaml), model class (litellm, tool
  calling) and templates; cost limit 0; step limit per eval (AA: 500 for TB 4.1, 1000 for TB-Science);
- LocalEnvironment semantics: each command runs as `sh -c` in a fresh subshell in the container's working directory, stdout and
  stderr merged, PAGER/MANPAGER/LESS/PIP_PROGRESS_BAR/TQDM_DISABLE set, a per-command timeout (mini default 30 s) that kills the
  command's process group and returns the same "An error occurred while executing the command: ..." observation, and
  submission on `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`;
- the template's system information comes from `uname` in the container (not the host).
Differences (recorded in config.json): the agent process runs on the host, so `os.environ` of the template vars is the host's
(the default templates use only system/release/version/machine); the timeout is enforced with coreutils `timeout` in the container.

  PYTHONPATH=evals/agentic harbor run ... -a mswea_host_agent:HostMiniSweAgent -m openai/<served name>
  --ak api_base=http://127.0.0.1:PORT/v1 --ak step_limit=500 --ak reasoning_effort=max
"""
from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field

import minisweagent
from minisweagent.agents.interactive import InteractiveAgent
from minisweagent.config import builtin_config_dir
from minisweagent.exceptions import Submitted
from minisweagent.models import get_model
from minisweagent.utils.serialize import recursive_merge

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.mini_swe_agent import _message_usage, convert_and_save_trajectory
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


class Cancelled(Exception):
    """Raised inside the agent thread once Harbor cancelled the trial (agent timeout)."""


class HostMiniSweOptions(AgentOptions):
    api_base: str = Field(description="OpenAI-compatible base URL reachable from the HOST, e.g. http://127.0.0.1:8001/v1")
    api_key: str = Field(default="EMPTY")
    step_limit: int = Field(default=0, description="0 = mini default (unlimited); AA: 500 (TB 4.1), 1000 (TB-Science)")
    cmd_timeout: int = Field(default=30, description="per-command timeout in s (mini LocalEnvironment default 30)")
    temperature: float = Field(default=1.0)
    top_p: float = Field(default=1.0)
    min_p: float = Field(default=0.005)
    call_timeout: int = Field(default=3600, description="LLM call timeout in s (Harbor's installed agent uses 3600)")
    max_tokens: int | None = Field(default=None)


class HarborExecEnvironment:
    """mini-swe-agent Environment that runs commands in the Harbor task container (LocalEnvironment semantics)."""

    def __init__(self, environment: BaseEnvironment, loop: asyncio.AbstractEventLoop, *, timeout: int, env: dict,
                 uname: dict, has_timeout: bool, cancelled: threading.Event, log):
        self.h_env, self.loop, self.timeout, self.env = environment, loop, timeout, env
        self.uname, self.has_timeout, self.cancelled, self.log = uname, has_timeout, cancelled, log
        self.config = {"cwd": "", "env": env, "timeout": timeout}

    def _exec(self, command: str, timeout_sec: int):
        fut = asyncio.run_coroutine_threadsafe(self.h_env.exec(command, env=self.env, timeout_sec=timeout_sec), self.loop)
        return fut.result()

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        if self.cancelled.is_set():
            raise Cancelled()
        command = action.get("command", "")
        t = timeout or self.timeout
        if cwd:
            command_in = f"cd {shlex.quote(cwd)} && {command}"
        else:
            command_in = command
        wrapped = (f"timeout -k 2 {t} sh -c {shlex.quote(command_in)} 2>&1" if self.has_timeout
                   else f"sh -c {shlex.quote(command_in)} 2>&1")
        try:
            r = self._exec(wrapped, t + 60)
            out = (r.stdout or "") + (r.stderr or "")
            if self.has_timeout and r.return_code in (124, 137):
                # what LocalEnvironment returns when subprocess.TimeoutExpired fires
                e = subprocess.TimeoutExpired(command, t, output=out)
                output = {"output": out, "returncode": -1,
                          "exception_info": f"An error occurred while executing the command: {e}",
                          "extra": {"exception_type": "TimeoutExpired", "exception": str(e)}}
            else:
                output = {"output": out, "returncode": r.return_code, "exception_info": ""}
        except Exception as e:  # noqa: BLE001 - mirrors LocalEnvironment
            output = {"output": "", "returncode": -1,
                      "exception_info": f"An error occurred while executing the command: {e}",
                      "extra": {"exception_type": type(e).__name__, "exception": str(e)}}
        self._check_finished(output)
        return output

    def _check_finished(self, output: dict):
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            submission = "".join(lines[1:])
            raise Submitted({"role": "exit", "content": submission,
                             "extra": {"exit_status": "Submitted", "submission": submission}})

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config, self.uname, kwargs)

    def serialize(self) -> dict:
        return {"info": {"config": {"environment": self.config,
                                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}"}}}


class HostMiniSweAgent(BaseAgent):
    capabilities = AgentCapabilities(reasoning_effort=True, atif=True)
    options_model = HostMiniSweOptions
    options: HostMiniSweOptions

    @staticmethod
    def name() -> str:
        return "mini-swe-agent-host"

    def version(self) -> str | None:
        return minisweagent.__version__

    async def setup(self, environment: BaseEnvironment) -> None:
        r = await environment.exec("uname -s; uname -n; uname -r; uname -v; uname -m; command -v timeout || echo NO_TIMEOUT",
                                   timeout_sec=60)
        lines = (r.stdout or "").splitlines()
        self._uname = dict(zip(["system", "node", "release", "version", "machine"], (lines + [""] * 5)[:5]))
        self._has_timeout = bool(lines) and "NO_TIMEOUT" not in lines[-1]
        if not self._has_timeout:
            self.logger.warning("no coreutils `timeout` in the container: per-command timeout enforced by harbor exec only")

    @property
    def _traj_path(self) -> Path:
        return self.logs_dir / "mini-swe-agent.trajectory.json"

    def _build(self, environment, loop, cancelled):
        cfg = yaml.safe_load((builtin_config_dir / "mini.yaml").read_text())
        o = self.options
        model_name = self.model_name if self.model_name.startswith("openai/") else "openai/" + self.model_name
        extra_body = {"min_p": o.min_p}
        if o.reasoning_effort:
            extra_body["reasoning_effort"] = o.reasoning_effort
        mk = {"api_base": o.api_base, "api_key": o.api_key, "temperature": o.temperature, "top_p": o.top_p,
              "timeout": o.call_timeout, "extra_body": extra_body, **({"max_tokens": o.max_tokens} if o.max_tokens else {})}
        model_cfg = recursive_merge(cfg.get("model", {}), {"model_name": model_name, "model_class": "litellm",
                                                           "cost_tracking": "ignore_errors", "model_kwargs": mk})
        model = get_model(config=model_cfg)
        orig_query = model.query

        def query(*a, **k):  # stop promptly after Harbor cancelled the trial
            if cancelled.is_set():
                raise Cancelled()
            return orig_query(*a, **k)
        model.query = query
        env = HarborExecEnvironment(environment, loop, timeout=o.cmd_timeout, env=dict(cfg.get("environment", {}).get("env", {})),
                                    uname=self._uname, has_timeout=self._has_timeout, cancelled=cancelled, log=self.logger)
        agent_cfg = recursive_merge(cfg.get("agent", {}), {"mode": "yolo", "confirm_exit": False, "cost_limit": 0,
                                                           "step_limit": o.step_limit, "output_path": self._traj_path})
        self._run_config = {"model": {k: v for k, v in model_cfg.items() if k != "model_kwargs"} | {
            "model_kwargs": {k: v for k, v in mk.items() if k != "api_key"}},
            "agent": {k: str(v) for k, v in agent_cfg.items() if k not in ("system_template", "instance_template")},
            "environment": env.config, "uname": self._uname, "mini_swe_agent": minisweagent.__version__}
        (self.logs_dir / "host_agent_config.json").write_text(json.dumps(self._run_config, indent=1, default=str))
        return InteractiveAgent(model, env, **agent_cfg)

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        loop = asyncio.get_running_loop()
        cancelled = threading.Event()
        agent = self._build(environment, loop, cancelled)
        try:
            result = await asyncio.to_thread(agent.run, instruction)
            (self.logs_dir / "exit_status.json").write_text(json.dumps(result, default=str)[:100000])
        except asyncio.CancelledError:
            cancelled.set()
            raise
        finally:
            try:
                agent.save(self._traj_path)
            except Exception:  # noqa: BLE001
                pass
            self.populate_context_post_run(context)

    def populate_context_post_run(self, context: AgentContext) -> None:
        if not self._traj_path.exists():
            return
        try:
            traj = json.loads(self._traj_path.read_text())
        except Exception:  # noqa: BLE001
            return
        n_in = n_out = n_cache = 0
        for m in traj.get("messages") or []:
            u = _message_usage(m)
            n_cache += u["prompt_tokens_details"].get("cached_tokens") or 0
            n_in += u["prompt_tokens"]
            n_out += u["completion_tokens"]
        context.n_input_tokens, context.n_output_tokens, context.n_cache_tokens = n_in, n_out, n_cache
        try:
            convert_and_save_trajectory(mini_swe_agent_trajectory_path=self._traj_path,
                                        atif_trajectory_path=self.logs_dir / "trajectory.json",
                                        session_id=self.session_id or str(uuid.uuid4()))
        except Exception:  # noqa: BLE001
            pass
