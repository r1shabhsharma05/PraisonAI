"""Per-device sign-in for the gateway's ``/ws`` endpoint.

With ``gateway.auth.device_identity: required`` a client also proves that it
holds the Ed25519 key of a device listed in ``gateway.auth.devices``. This adds
to the token or trusted-proxy sign-in and grants nothing by itself. ``required``
covers ``/ws`` only: HTTP routes keep their token check.

``cryptography`` is optional (``pip install "praisonai-bot[device-identity]"``)
and is imported inside the functions that need it.
"""

from __future__ import annotations

import base64
import logging
import os
import secrets
import tempfile
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from praisonaiagents.gateway.protocols import (
    ConnectErrorCode,
    ConnectRecoveryStep,
    DeviceAuth,
    HelloError,
    device_id_from_public_key,
)

logger = logging.getLogger(__name__)

CHALLENGE_TTL = 120.0
MAX_CHALLENGES = 1024
# Marks a refusal that approving the device would resolve.
APPROVE_DEVICE = "approve_device"
_INSTALL_HINT = (
    'Device identity needs the "cryptography" package: '
    'pip install "praisonai-bot[device-identity]"'
)


def require_cryptography() -> None:
    """Raise ``ImportError`` with the install command if ``cryptography`` is missing."""
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519  # noqa: F401
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc


def _publish_key(path: str, pem: bytes) -> None:
    """Write ``pem`` to ``path`` so that no reader sees a partial file.

    A key that another client published first is kept.
    """
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, mode=0o700, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".device-key-", dir=directory)  # mode 0600
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(pem)
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
        except OSError:  # a filesystem without hard links
            from praisonaiagents.session.store import FileLock

            with FileLock(path):  # freed by the system if its holder dies
                if not os.path.exists(path):
                    os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_or_create_device_key(path: Any) -> Any:
    """Return the Ed25519 private key in ``path``, writing a new one if there is none.

    A new file is readable by its owner only (mode 0600).
    """
    require_cryptography()
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    path = os.path.expanduser(os.fspath(path))
    if not os.path.exists(path):
        key = Ed25519PrivateKey.generate()
        pem = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        _publish_key(path, pem)
    with open(path, "rb") as source:
        data = source.read()
    try:
        key = serialization.load_pem_private_key(data, password=None)
    except TypeError as exc:  # the file is encrypted
        raise ValueError(f"{path}: an encrypted device key is not supported") from exc
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError(f"{path} does not hold an Ed25519 private key")
    return key


def sign_challenge(key: Any, nonce: str, agent_id: str) -> DeviceAuth:
    """Answer the gateway's ``nonce`` for ``agent_id`` with ``key``."""
    from cryptography.hazmat.primitives import serialization

    public_key = base64.b64encode(
        key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
    ).decode("ascii")
    proof = DeviceAuth(
        device_id=device_id_from_public_key(public_key),
        public_key=public_key,
        signature="",
        signed_at=int(time.time()),
        nonce=nonce,
    )
    proof.signature = base64.b64encode(key.sign(proof.signing_payload(agent_id))).decode("ascii")
    return proof


class DeviceIdentity:
    """``DeviceIdentityProtocol`` over a fixed list of approved device ids.

    Challenges are single-use, expire after ``ttl`` seconds and are limited to
    ``max_challenges``; the oldest is dropped to make room.
    """

    def __init__(
        self,
        devices: Iterable[str] = (),
        *,
        ttl: float = CHALLENGE_TTL,
        max_challenges: int = MAX_CHALLENGES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        require_cryptography()
        self._ttl = ttl
        self._max_challenges = max(1, max_challenges)
        self._clock = clock
        self._challenges: "OrderedDict[str, float]" = OrderedDict()  # nonce -> expiry
        self._last_seen: Dict[str, float] = {}
        self.approve_only(devices)

    def approve_only(self, devices: Iterable[str]) -> None:
        """Replace the approved device ids."""
        self._approved = {str(d) for d in devices}

    def is_approved(self, device_id: str) -> bool:
        return device_id in self._approved

    def issue_challenge(self) -> str:
        now = self._clock()
        while self._challenges and (
            len(self._challenges) >= self._max_challenges
            or next(iter(self._challenges.values())) <= now
        ):
            self._challenges.popitem(last=False)
        nonce = secrets.token_urlsafe(32)
        self._challenges[nonce] = now + self._ttl
        return nonce

    def discard_challenge(self, nonce: str) -> None:
        self._challenges.pop(nonce, None)

    def verify(self, device: DeviceAuth, *, agent_id: str) -> Optional[str]:
        """Return ``"operator"`` for a valid proof from an approved device, else ``None``.

        The nonce is used up whatever the result. The role adds no scopes.
        """
        require_cryptography()
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        expires = self._challenges.pop(device.nonce, None)
        if expires is None or expires <= self._clock() or not isinstance(agent_id, str):
            return None
        try:
            if device_id_from_public_key(device.public_key) != device.device_id:
                return None
            if not self.is_approved(device.device_id):
                return None
            public_key = Ed25519PublicKey.from_public_bytes(
                base64.b64decode(device.public_key, validate=True)
            )
            public_key.verify(
                base64.b64decode(device.signature, validate=True),
                device.signing_payload(agent_id),
            )
        except (InvalidSignature, ValueError, TypeError):
            return None
        self._last_seen[device.device_id] = time.time()
        return "operator"

    def list_devices(self) -> List[Dict[str, Any]]:
        return [
            {
                "device_id": device_id,
                "role": "operator",
                "approved_via": "config",
                "last_seen": self._last_seen.get(device_id),
            }
            for device_id in sorted(self._approved)
        ]

    def revoke(self, device_id: str) -> bool:
        """Drop one id until the next :meth:`approve_only`; the config is the lasting store."""
        if device_id not in self._approved:
            return False
        self._approved.discard(device_id)
        return True


class DeviceGate:
    """Which ``/ws`` connections of one gateway have proven an approved device."""

    def __init__(self, identity: Optional[DeviceIdentity] = None) -> None:
        self.identity = identity or DeviceIdentity()
        # client_id -> the nonce offered to it; "" once a proof was tried.
        self._nonces: Dict[str, str] = {}
        self._proven: Dict[str, str] = {}  # client_id -> device_id

    def device_of(self, client_id: str) -> Optional[str]:
        """The approved device ``client_id`` has proven, or ``None``."""
        device_id = self._proven.get(client_id)
        return device_id if device_id and self.identity.is_approved(device_id) else None

    def clients_without(self, devices: Iterable[str]) -> List[str]:
        """Clients that proved a device which is not in ``devices``."""
        approved = set(devices)
        return [c for c, device_id in self._proven.items() if device_id not in approved]

    def forget(self, client_id: str) -> None:
        self._proven.pop(client_id, None)
        nonce = self._nonces.pop(client_id, None)
        if nonce:
            self.identity.discard_challenge(nonce)

    def refusal(
        self, client_id: str, msg_type: Any, frame: Mapping[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """``None`` to let ``frame`` in, else the frame to answer it with.

        Each ``hello`` and ``join`` needs its own proof. Every other frame needs
        a connection that has proven a device which is still approved.
        """
        if msg_type not in ("hello", "join"):
            if self.device_of(client_id):
                return None
            return {"type": "error", "code": "unauthorized", "message": "Device proof required"}
        proof = frame.get("device")
        if proof is not None and self._proves(client_id, proof, frame.get("agent_id")):
            return None
        if client_id not in self._nonces:
            self._nonces[client_id] = self.identity.issue_challenge()
        answer = HelloError(
            code=ConnectErrorCode.AUTH_UNAUTHORIZED,
            message="Device proof required" if proof is None else "Device proof refused",
            next_step=ConnectRecoveryStep.REPAIR,
            next_action=APPROVE_DEVICE,
        ).to_dict()
        if self._nonces[client_id]:
            answer["device_nonce"] = self._nonces[client_id]
        return answer

    def _proves(self, client_id: str, proof: Any, agent_id: Any) -> bool:
        """Check a proof against the nonce offered to this connection, once."""
        nonce = self._nonces.get(client_id)
        if not nonce:
            return False
        self._nonces[client_id] = ""
        try:
            from praisonaiagents.gateway.protocols import decode_device

            device = decode_device(proof)
            if device.nonce != nonce or not self.identity.verify(device, agent_id=agent_id):
                # The id matches its public key, so it is safe to log.
                logger.warning("Refused device proof for device %s", device.device_id)
                return False
        except Exception as exc:  # anything unreadable is a refusal
            logger.warning("Refused an unreadable device proof (%s)", type(exc).__name__)
            return False
        finally:
            self.identity.discard_challenge(nonce)
        self._proven[client_id] = device.device_id
        del self._nonces[client_id]
        return True
