"""Pier extension: let the per-trial egress proxy reach our local LLM server port.

Pier (0.3.1) runs a squid egress proxy per trial for `no-network` tasks: the task container sits on an
internal network and reaches only the allowlisted domains (here: the host of OPENAI_BASE_URL / api_base)
through squid. squid's config admits only ports 80 and 443 ("http_access deny !Safe_ports"). On this
host, 80 and 443 are taken by another service, and our vLLM server listens on 8000. This module adds
the LLM port(s) to Safe_ports (env PIER_LLM_PORTS, default "8000") and raises squid read_timeout
from 15 to 240 min (long non-streamed calls, held while the server restarts); nothing else changes: the task
container still has no route out, and squid still admits only the allowlisted host.

Use: pier run ... --environment-import-path pier_ext:DockerEnvironmentLLMPort   (with PYTHONPATH=M/evals)
"""
import os
import re

import pier.environments.agent_setup as _setup
from pier.environments.docker.docker import DockerEnvironment

_orig = _setup.squid_bootstrap_command


def _squid_bootstrap_command() -> str:
    ports = [p.strip() for p in os.environ.get("PIER_LLM_PORTS", "8000").split(",") if p.strip()]
    s = _orig()
    anchor = "acl Safe_ports port 80 443\n"
    assert anchor in s, "pier squid config changed; re-check pier_ext"
    s = s.replace(anchor, anchor + "".join(f"acl Safe_ports port {p}\n" for p in ports))
    # squid's default read_timeout (15 min) would cut a non-streamed model call that thinks longer
    # than that at a slow served decode rate; the relay (llm_proxy.py) and the agent call timeout govern instead.
    s = s.replace("cache deny all\n", "cache deny all\nread_timeout 240 minutes\nrequest_timeout 240 minutes\n")
    return s


_setup.squid_bootstrap_command = _squid_bootstrap_command


class DockerEnvironmentLLMPort(DockerEnvironment):
    pass


# The agent install (uv tool install mini-swe-agent, ~170 MB of wheels) runs inside every task image build. On a slow
# link shared with 4 concurrent image pulls, uv's default 30 s HTTP timeout failed a trial (swe-full-fused12c,
# yaegi-go-embed-directives: pyarrow "network timeout"). Same packages and versions; only the download patience changes.
import pier.agents.installed.mini_swe_agent as _msa  # noqa: E402

_orig_install_spec = _msa.MiniSweAgent.install_spec


def _install_spec(self):
    spec = _orig_install_spec(self)
    for step in spec.steps:
        if step.user == "agent":
            step.env = {**(step.env or {}), "UV_HTTP_TIMEOUT": "900", "UV_HTTP_RETRIES": "8"}
            # the link to PyPI also drops connections mid-transfer (TLS close_notify, mnamer-daemon-watch-lifecycle):
            # retry the install itself; uv keeps finished downloads in its cache, so a retry resumes
            m = re.search(r"^uv tool install (\S+)$", step.run, re.M)
            assert m, "pier mini-swe-agent install step changed; re-check pier_ext"
            pkg = m.group(1)
            # the uv installer's GitHub download resets too (prometheus-transactional-reload-status): retry it as well
            u = re.search(r"^curl -LsSf (\S+) \| sh$", step.run, re.M)
            assert u, "pier mini-swe-agent install step changed; re-check pier_ext"
            step.run = step.run.replace(
                u.group(0),
                f'for i in 1 2 3 4 5 6; do curl -LsSf {u.group(1)} | sh && break; echo "uv download attempt $i failed" >&2; '
                f"[ $i = 6 ] && exit 1; sleep 20; done",
            )
            step.run = step.run.replace(
                m.group(0),
                f'for i in 1 2 3 4 5 6; do uv tool install {pkg} && break; echo "uv install attempt $i failed" >&2; '
                f"[ $i = 6 ] && exit 1; sleep 20; done",
            )
    return spec


_msa.MiniSweAgent.install_spec = _install_spec
