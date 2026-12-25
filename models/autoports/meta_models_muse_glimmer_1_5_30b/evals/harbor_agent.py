# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Harbor's own mini-swe-agent with its dependencies pinned and the agent's diff kept.

Harbor pins mini-swe-agent but takes the newest litellm at every trial, and litellm decides whether past
reasoning reaches the server. Nothing about the prompt, the loop or the tool changes here.
"""
import shlex

from harbor.agents.installed.mini_swe_agent import MiniSweAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

MINI_SWE_AGENT = "2.4.6"
LITELLM = "1.114.2"
UV = "0.9.26"
EXCLUDE_NEWER = "2026-12-22T00:00:00Z"

# The whole diff against the task's starting commit, committed or not (DeepSWE asks for a commit, SWE-bench Pro
# does not). SWE-bench Pro is graded again from this file on a clean image.
CAPTURE = r"""
base=$(cat /logs/agent/.base 2>/dev/null) || exit 0
cd "$(cat /logs/agent/.repo)" && git add -A 2>/dev/null; git diff --cached --binary "$base" > /logs/agent/model.patch
git reset -q; true
"""
RECORD_BASE = r"""
mkdir -p /logs/agent
for d in /app /testbed; do
  if r=$(git -C $d rev-parse --show-toplevel 2>/dev/null); then
    echo "$r" > /logs/agent/.repo; git -C "$r" rev-parse HEAD > /logs/agent/.base; break
  fi
done; true
"""


class PinnedMiniSwe(MiniSweAgent):
    def __init__(self, *args, version: str | None = None, **kwargs):
        super().__init__(*args, version=version or MINI_SWE_AGENT, **kwargs)

    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(environment, ("curl", "bash", "build_tools", "git"))
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                f"command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/{UV}/install.sh | sh; "
                'export PATH="$HOME/.local/bin:$PATH"; '
                f"uv tool install --python 3.12 --exclude-newer {EXCLUDE_NEWER} mini-swe-agent=={self._version} "
                f"--with 'litellm[mcp]=={LITELLM}' --with orjson --with fastapi && mini-swe-agent --help >/dev/null"
            ),
        )

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        await environment.exec(command=f"bash -c {shlex.quote(RECORD_BASE)}", user="root", timeout_sec=60)
        try:
            await super().run(instruction, environment, context)
        finally:
            try:
                await environment.exec(command=f"bash -c {shlex.quote(CAPTURE)}", user="root", timeout_sec=300)
            except Exception as e:
                self.logger.warning(f"model.patch not captured: {e}")
