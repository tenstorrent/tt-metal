# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Hands the trained LoRA to the game server as files."""

from __future__ import annotations

import logging
import shlex
import subprocess
from pathlib import Path
from typing import Any, List

from ttml.formats.peft import export_peft

from .client import GameServerClient
from .specs import LoraSyncSpec

logger = logging.getLogger(__name__)

# BatchMode: fail instead of asking for a password in the middle of a run.
_SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30"]


class LoraSync:
    """Saves each LoRA version, copies it to the server's machine and has the server load it.

    Every version gets its own folder, ``<adapter_dir>/v<version>``. The server may still be playing games with an
    older version, so its files must not change. Old folders are kept on both machines.
    """

    def __init__(self, spec: LoraSyncSpec, client: GameServerClient, hf_spec: Any) -> None:
        """``hf_spec`` is the one of the model ``ttml.models.from_hf`` built; it maps the weights to their HF names."""
        self._spec = spec
        self._client = client
        self._hf_spec = hf_spec
        self._adapter_dir = Path(spec.adapter_dir).resolve()

    def check(self) -> None:
        """Fail before training starts when the server's machine cannot be reached or has no rsync."""
        if self._spec.sync_to is not None:
            host, remote_dir = self._spec.sync_to.split(":", 1)
            self._run([*_SSH, host, f"mkdir -p {shlex.quote(remote_dir)} && rsync --version"])

    def publish(self, model: Any, version: int) -> None:
        """Save the LoRA of ``model`` as ``version`` and return once the server plays new games with it."""
        name = f"v{version}"
        local_dir = self._adapter_dir / name
        export_peft(model, self._hf_spec, local_dir, base_model_name_or_path=self._spec.base_model)
        if self._spec.sync_to is None:
            server_dir = str(local_dir)
        else:
            self._run(["rsync", "-a", "-e", shlex.join(_SSH), f"{local_dir}/", f"{self._spec.sync_to}/{name}/"])
            server_dir = f"{self._spec.sync_to.split(':', 1)[1]}/{name}"
        # Only now are all the files there.
        self._client.load_lora(version, server_dir)
        logger.info("The game server now plays with LoRA version %d", version)

    def _run(self, command: List[str]) -> None:
        try:
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=self._spec.copy_timeout_s)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"{command[0]} to {self._spec.sync_to} failed: {e.stderr.strip()[-500:]}") from e
        except subprocess.TimeoutExpired as e:
            raise TimeoutError(
                f"{command[0]} to {self._spec.sync_to} took longer than {self._spec.copy_timeout_s:g} s."
            ) from e
