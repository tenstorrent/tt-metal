# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Cross-rank weight transport (``WeightBridge`` ABC + ``HostWeightBridge``).

MPI tags here must stay disjoint from the rollout RPC tags in
``utils.mpi_rollout`` (and from the fabric MPI tag range) so all protocols
can share one MPI context without crosstalk.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import List, Optional

import ttnn
from ttnn import distributed_context_recv_bytes as _mpi_recv_bytes
from ttnn import distributed_context_send_bytes as _mpi_send_bytes

from .transport import recv_frame, send_frame
from .weight_wire import build_manifest, entry_messages, read_manifest, receive_entries


SENDER_RANK: int = 0
RECEIVER_RANK: int = 1

TTML_RANK: int = SENDER_RANK
TTT_RANK: int = RECEIVER_RANK

_ROLE_SENDER: str = "sender"
_ROLE_RECEIVER: str = "receiver"

_MANIFEST_LEN_TAG: int = 22101
_MANIFEST_BODY_TAG: int = 22102
# Per-direction handshake tags so a send cannot self-match the same rank's recv.
_HANDSHAKE_TAG_FROM_SENDER: int = 22103
_HANDSHAKE_TAG_FROM_RECEIVER: int = 22104
_WEIGHT_LEN_TAG: int = 22105
_WEIGHT_BLOB_TAG: int = 22106

_HANDSHAKE_PAYLOAD: bytes = b"ready"


def _require_distributed_context(owner: str) -> int:
    if not ttnn.distributed_context_is_initialized():
        raise RuntimeError(
            f"{owner}: ttnn distributed context is not initialized. "
            "Call ttnn.init_distributed_context() (receiver) or "
            "AutoContext.get_instance().initialize_distributed_context(*sys.argv) "
            "(sender) before constructing the bridge."
        )
    return int(ttnn.distributed_context_get_rank())


def _check_role_rank(owner: str, role: str, local_rank: int) -> None:
    if role not in (_ROLE_SENDER, _ROLE_RECEIVER):
        raise ValueError(f"{owner}: role must be {_ROLE_SENDER!r} or {_ROLE_RECEIVER!r}, got {role!r}")
    expected = SENDER_RANK if role == _ROLE_SENDER else RECEIVER_RANK
    if local_rank != expected:
        raise RuntimeError(f"{owner}: role={role!r} but local MPI rank is {local_rank} (expected {expected}).")


def _handshake(role: str, peer_rank: int) -> None:
    """Two-rank barrier: sender sends then waits for the ack; receiver recvs first
    then acks -- recv-first on one side avoids deadlock if send_bytes is blocking."""
    if role == _ROLE_SENDER:
        _mpi_send_bytes(_HANDSHAKE_PAYLOAD, peer_rank, _HANDSHAKE_TAG_FROM_SENDER)
        _mpi_recv_bytes(len(_HANDSHAKE_PAYLOAD), peer_rank, _HANDSHAKE_TAG_FROM_RECEIVER)
    else:
        _mpi_recv_bytes(len(_HANDSHAKE_PAYLOAD), peer_rank, _HANDSHAKE_TAG_FROM_SENDER)
        _mpi_send_bytes(_HANDSHAKE_PAYLOAD, peer_rank, _HANDSHAKE_TAG_FROM_RECEIVER)


class WeightBridge(ABC):
    """Cross-rank transport for an HF-keyed weight dict in the format of WEIGHT_TRANSFER.md §4.

    Lifecycle: construct -> ``connect()`` (both ranks) -> ``send_weights``
    (sender) / ``receive_weights`` (receiver), paired the same number of
    times -> ``barrier()``.
    """

    @abstractmethod
    def connect(self) -> None:
        """Handshake with the peer and open any transport. Both ranks call once."""

    @abstractmethod
    def send_weights(self, weights: dict[str, "ttnn.Tensor"]) -> None:
        """Sender only: send the weight dict to the receiver."""

    @abstractmethod
    def receive_weights(self) -> List[dict[str, "ttnn.Tensor"]]:
        """Receiver only: return one weight dict per submesh target."""

    @abstractmethod
    def barrier(self) -> None:
        """Two-rank fence so the sender keeps its source tensors alive until drained."""


class HostWeightBridge(WeightBridge):
    """Move weights via host: ``torch.save`` over MPI, then re-upload to each target.

    No fabric; the cost is a host/PCIe round-trip of ~model size per target.
    """

    def __init__(
        self,
        *,
        role: str,
        peer_rank: int,
        mesh: Optional["ttnn.MeshDevice"] = None,
        submeshes: Optional[List["ttnn.MeshDevice"]] = None,
    ) -> None:
        local_rank = _require_distributed_context("HostWeightBridge")
        _check_role_rank("HostWeightBridge", role, local_rank)
        self._role = role
        self._peer_rank = int(peer_rank)
        if role == _ROLE_SENDER:
            if mesh is None:
                raise ValueError("HostWeightBridge.init_sender requires a mesh (the [1, N] sender mesh).")
            self._mesh = mesh
            self._targets: Optional[List[ttnn.MeshDevice]] = None
        else:
            if not submeshes:
                raise ValueError("HostWeightBridge.init_receiver requires a non-empty submeshes list.")
            self._mesh = mesh  # signature parity; unused by the host path
            self._targets = list(submeshes)

    @classmethod
    def init_sender(cls, *, mesh: "ttnn.MeshDevice", peer_rank: int) -> "HostWeightBridge":
        return cls(role=_ROLE_SENDER, peer_rank=peer_rank, mesh=mesh)

    @classmethod
    def init_receiver(
        cls, *, mesh: "ttnn.MeshDevice", peer_rank: int, submeshes: List["ttnn.MeshDevice"]
    ) -> "HostWeightBridge":
        return cls(role=_ROLE_RECEIVER, peer_rank=peer_rank, mesh=mesh, submeshes=submeshes)

    def connect(self) -> None:
        _handshake(self._role, self._peer_rank)

    def send_weights(self, weights: dict[str, "ttnn.Tensor"]) -> None:
        if self._role != _ROLE_SENDER:
            raise RuntimeError("HostWeightBridge.send_weights called on a receiver.")
        manifest = build_manifest(weights, self._mesh.shape)
        body = json.dumps(manifest).encode("utf-8")
        send_frame(_mpi_send_bytes, body, self._peer_rank, _MANIFEST_LEN_TAG, _MANIFEST_BODY_TAG)
        for entry in manifest["entries"]:
            for blob in entry_messages(weights[entry["key"]], entry):
                send_frame(_mpi_send_bytes, blob, self._peer_rank, _WEIGHT_LEN_TAG, _WEIGHT_BLOB_TAG)

    def receive_weights(self) -> List[dict[str, "ttnn.Tensor"]]:
        if self._role != _ROLE_RECEIVER:
            raise RuntimeError("HostWeightBridge.receive_weights called on a sender.")
        body = recv_frame(_mpi_recv_bytes, self._peer_rank, _MANIFEST_LEN_TAG, _MANIFEST_BODY_TAG)
        manifest = read_manifest(body, self._targets)
        recv = lambda: recv_frame(_mpi_recv_bytes, self._peer_rank, _WEIGHT_LEN_TAG, _WEIGHT_BLOB_TAG)
        dicts: List[dict[str, ttnn.Tensor]] = [{} for _ in self._targets]
        for entry, hosts in receive_entries(manifest, recv, self._targets):
            for d, host, target in zip(dicts, hosts, self._targets):
                d[entry["key"]] = host.to(target, ttnn.DRAM_MEMORY_CONFIG)
        return dicts

    def barrier(self) -> None:
        _handshake(self._role, self._peer_rank)
