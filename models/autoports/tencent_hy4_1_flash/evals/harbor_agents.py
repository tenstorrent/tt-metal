# SPDX-License-Identifier: Apache-2.0
"""Harbor's mini-swe-agent, plus saving the agent's diff so the official SWE-bench Pro evaluator can grade it in a
fresh container. Used with --agent harbor_agents:PatchMiniSweAgent (evals/ on PYTHONPATH)."""

from harbor.agents.installed.mini_swe_agent import MiniSweAgent

# A scratch index, so the task's repository and its index are left exactly as the agent left them.
DIFF = (
    "cd /app && base=$(cat /logs/agent/base_commit) && export GIT_INDEX_FILE=/tmp/eval-diff-index && "
    'git read-tree "$base" && git add -A && git diff --cached --binary "$base" > /logs/agent/model.patch'
)


class PatchMiniSweAgent(MiniSweAgent):
    async def run(self, instruction, environment, context):
        await self.exec_as_agent(environment, command="mkdir -p /logs/agent && cd /app && git rev-parse HEAD > /logs/agent/base_commit")
        try:
            await super().run(instruction, environment, context)
        finally:  # also after the agent's wall-time limit: the work done so far is graded
            await self.exec_as_agent(environment, command=DIFF)
