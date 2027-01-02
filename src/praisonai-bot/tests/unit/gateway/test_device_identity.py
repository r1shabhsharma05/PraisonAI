"""Per-device sign-in on ``/ws``: ``gateway.auth.device_identity`` and ``devices``."""

import asyncio
import json
import os
import stat
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import yaml

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from praisonai_bot.gateway.server import WebSocketGateway
from praisonaiagents.gateway.config import (
    GatewayConfig,
    SessionConfig,
    TrustedProxyAuthConfig,
)

TOKEN = "shared-token-0123456789"
OTHER_ID = "ab" * 32
PROXY_HEADERS = {"Origin": "https://gw.example.com", "X-Operator-Id": "alice@example.com"}


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")


class _Agent:
    name = "a"

    def __init__(self):
        self.runs = []

    async def achat(self, content, **kwargs):
        self.runs.append(content)
        return "done"


class _WS:
    """The server's side of one client socket."""

    code = None

    def __init__(self):
        self.sent = asyncio.Queue()

    async def send_json(self, data):
        self.sent.put_nowait(data)

    async def close(self, code=None, reason=None):
        self.code = code


def _device(tmp_path, name="device.key"):
    """A device key and its id."""
    pytest.importorskip("cryptography")
    from praisonai_bot.gateway.device_identity import (
        load_or_create_device_key,
        sign_challenge,
    )

    key = load_or_create_device_key(tmp_path / name)
    return key, sign_challenge(key, "n", "a").device_id


def _proof(key, nonce, agent_id="a"):
    from dataclasses import asdict

    from praisonai_bot.gateway.device_identity import sign_challenge

    return asdict(sign_challenge(key, nonce, agent_id))


def _gateway(devices=None, **config):
    if devices is not None:
        config.update(device_identity="required", devices=list(devices))
    gateway = WebSocketGateway(config=GatewayConfig(
        auth_token=TOKEN, session_config=SessionConfig(persist=False), **config,
    ))
    gateway.register_agent(_Agent(), agent_id="a")
    gateway.register_agent(_Agent(), agent_id="b")
    return gateway


def _connect(gateway, client_id="c1"):
    sock = _WS()
    gateway.add_client(client_id, sock)
    gateway._client_scopes[client_id] = gateway.config.resolve_scopes(TOKEN)
    return sock


async def _send(gateway, sock, frame, client_id="c1"):
    """Handle one frame; return (the refused flag, the first answer)."""
    refused = await gateway._handle_client_message(client_id, frame)
    return refused, await asyncio.wait_for(sock.sent.get(), 2)


HELLO = {"type": "hello", "agent_id": "a"}
JOIN = {"type": "join", "agent_id": "a"}


async def _sign_in(gateway, sock, key, frame=HELLO, client_id="c1"):
    _, challenge = await _send(gateway, sock, dict(frame), client_id)
    proof = _proof(key, challenge["device_nonce"], frame["agent_id"])
    return await _send(gateway, sock, {**frame, "device": proof}, client_id)


@pytest.mark.parametrize("frame,ok", [(HELLO, "hello_ok"), (JOIN, "joined")])
async def test_approved_device_connects_on_both_handshakes(tmp_path, frame, ok):
    key, device_id = _device(tmp_path)
    gateway = _gateway([device_id])
    sock = _connect(gateway)

    refused, challenge = await _send(gateway, sock, dict(frame))
    assert refused is True
    assert (challenge["type"], challenge["code"]) == ("hello_error", "auth_unauthorized")
    assert not gateway._sessions and not gateway._client_sessions

    proof = _proof(key, challenge["device_nonce"])
    refused, reply = await _send(gateway, sock, {**frame, "device": proof})
    assert not refused
    assert reply["type"] == ok
    assert list(gateway._sessions) == [reply["session_id"]]


@pytest.mark.parametrize("frame", [HELLO, JOIN])
@pytest.mark.parametrize("case", [
    "unknown", "removed", "wrong_key", "other_agent", "used_nonce", "expired_nonce",
    "foreign_nonce", "not_a_mapping", "spoofed_id",
])
async def test_other_proofs_are_refused(tmp_path, frame, case):
    key, device_id = _device(tmp_path)
    stranger, stranger_id = _device(tmp_path, "stranger.key")
    gateway = _gateway([device_id])
    sock = _connect(gateway)
    _, challenge = await _send(gateway, sock, dict(frame))
    nonce = challenge["device_nonce"]
    proof = _proof(key, nonce)

    if case == "unknown":
        proof = _proof(stranger, nonce)
    elif case == "removed":
        gateway.config.devices = [stranger_id]
    elif case == "wrong_key":
        proof = {**proof, "signature": _proof(stranger, nonce)["signature"]}
    elif case == "other_agent":
        proof = _proof(key, nonce, "b")
    elif case == "used_nonce":
        first = _connect(gateway, "first")
        _, other = await _send(gateway, first, dict(frame), "first")
        used = _proof(key, other["device_nonce"])
        _, reply = await _send(gateway, first, {**frame, "device": used}, "first")
        assert reply["type"] in ("hello_ok", "joined")
        proof = used
    elif case == "expired_nonce":
        identity = gateway._device_gate.identity
        identity._clock = lambda: float("inf")
    elif case == "foreign_nonce":
        second = _connect(gateway, "second")
        _, other = await _send(gateway, second, dict(frame), "second")
        proof = _proof(key, other["device_nonce"])
    elif case == "not_a_mapping":
        proof = "yes"
    elif case == "spoofed_id":
        proof = {**_proof(stranger, nonce), "device_id": device_id}

    before = set(gateway._sessions)
    refused, reply = await _send(gateway, sock, {**frame, "device": proof})
    assert refused is True
    assert reply["type"] == "hello_error"
    assert "device_nonce" not in reply  # one try per connection
    assert set(gateway._sessions) == before
    assert "c1" not in gateway._client_sessions

    # Even a good proof for that nonce no longer helps on this connection.
    refused, reply = await _send(gateway, sock, {**frame, "device": _proof(key, nonce)})
    assert refused is True and reply["type"] == "hello_error"


async def test_each_handshake_needs_its_own_proof(tmp_path):
    key, device_id = _device(tmp_path)
    gateway = _gateway([device_id])
    sock = _connect(gateway)
    _, reply = await _sign_in(gateway, sock, key)
    assert reply["type"] == "hello_ok"

    refused, reply = await _send(gateway, sock, {"type": "hello", "agent_id": "b"})
    assert refused is True and reply["device_nonce"]


@pytest.mark.parametrize("frame", [
    {"type": "message", "content": "hi"},
    {"content": "hi"},
    {"type": "abort"},
    {"type": "message_abort"},
    {"type": "server_reply", "request_id": "r", "value": "allow"},
    {"type": "leave"},
])
async def test_other_frames_need_a_proven_connection(tmp_path, frame):
    _key, device_id = _device(tmp_path)
    gateway = _gateway([device_id])
    sock = _connect(gateway, "owner")
    session = gateway.create_session("a", "owner", "s1", visibility="shared")
    # Bound without a handshake, as ``attach`` does for a member.
    other = _connect(gateway)
    gateway.attach(session.session_id, "c1", role="member")

    refused, reply = await _send(gateway, other, frame)
    assert refused is True
    assert reply["code"] == "unauthorized"
    assert gateway._agents["a"].runs == [] and "s1" in gateway._sessions
    assert sock.code is None


async def test_unproven_client_gets_no_broadcast(tmp_path):
    from praisonaiagents.gateway import EventType, GatewayEvent

    key, device_id = _device(tmp_path)
    gateway = _gateway([device_id])
    proven, unproven = _connect(gateway), _connect(gateway, "c2")
    await _sign_in(gateway, proven, key)
    await gateway.broadcast(GatewayEvent(type=EventType.MESSAGE, data={"x": 1}))
    assert (await asyncio.wait_for(proven.sent.get(), 2))["data"] == {"x": 1}
    assert unproven.sent.empty() and gateway._client_conns["c2"]._queue.empty()


async def test_disconnect_forgets_the_proof(tmp_path):
    key, device_id = _device(tmp_path)
    gateway = _gateway([device_id])
    sock = _connect(gateway)
    await _sign_in(gateway, sock, key)
    await gateway._teardown_client_conn("c1")
    assert gateway._device_gate.device_of("c1") is None


async def test_challenges_are_limited(tmp_path):
    pytest.importorskip("cryptography")
    from praisonai_bot.gateway.device_identity import DeviceIdentity, sign_challenge

    key, device_id = _device(tmp_path)
    identity = DeviceIdentity([device_id], max_challenges=2)
    nonces = [identity.issue_challenge() for _ in range(3)]
    assert len(identity._challenges) == 2
    assert identity.verify(sign_challenge(key, nonces[0], "a"), agent_id="a") is None
    assert identity.verify(sign_challenge(key, nonces[2], "a"), agent_id="a") == "operator"
    assert identity.verify(sign_challenge(key, nonces[2], "a"), agent_id="a") is None
    assert [d["device_id"] for d in identity.list_devices()] == [device_id]
    assert identity.revoke(device_id) and not identity.revoke(device_id)
    assert identity.verify(sign_challenge(key, nonces[1], "a"), agent_id="a") is None


def test_device_key_is_private_and_reused(tmp_path):
    _key, first = _device(tmp_path, "sub/device.key")
    _key, again = _device(tmp_path, "sub/device.key")
    assert first == again
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(tmp_path / "sub" / "device.key").st_mode) == 0o600


def test_device_key_file_must_hold_a_key(tmp_path):
    pytest.importorskip("cryptography")
    from praisonai_bot.gateway.device_identity import load_or_create_device_key

    (tmp_path / "bad.key").write_text("not a key")
    with pytest.raises(ValueError):
        load_or_create_device_key(tmp_path / "bad.key")


def test_missing_cryptography_stops_a_required_gateway(monkeypatch):
    monkeypatch.setitem(sys.modules, "cryptography.hazmat.primitives.asymmetric", None)
    monkeypatch.setitem(sys.modules, "cryptography.hazmat.primitives.asymmetric.ed25519", None)
    with pytest.raises(ImportError, match=r"praisonai-bot\[device-identity\]"):
        _gateway([OTHER_ID])


# ── Default mode ────────────────────────────────────────────────────────


@pytest.mark.parametrize("frame,ok", [(HELLO, "hello_ok"), (JOIN, "joined")])
async def test_default_mode_is_unchanged(monkeypatch, frame, ok):
    # Importing either would raise here.
    monkeypatch.setitem(sys.modules, "praisonai_bot.gateway.device_identity", None)
    monkeypatch.setitem(sys.modules, "cryptography", None)
    gateway = _gateway()
    sock = _connect(gateway)
    refused, reply = await _send(gateway, sock, {**frame, "device": "ignored"})
    assert not refused and reply["type"] == ok
    assert "device_nonce" not in reply
    assert gateway._device_gate is None


# ── Configuration ───────────────────────────────────────────────────────


@pytest.mark.parametrize("auth", [
    {"device_identity": "optional"},
    {"device_identity": True},
    {"device_identity": ""},
    {"device_identity": "required"},
    {"device_identity": "required", "devices": []},
    {"device_identity": "required", "devices": [""]},
    {"devices": OTHER_ID},
])
def test_invalid_config_is_refused_at_start(tmp_path, auth):
    path = tmp_path / "gateway.yaml"
    path.write_text(yaml.safe_dump({
        "gateway": {"auth": auth}, "agents": {"a": {"instructions": "x"}}, "channels": {"local": {}},
    }))
    with pytest.raises(ValueError):
        asyncio.run(_gateway().start_with_config(str(path)))
    with pytest.raises(ValueError):
        WebSocketGateway.from_config_file(str(path))


def test_from_config_file_reads_the_keys(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    monkeypatch.setenv("DEVICE_ID", OTHER_ID)
    path = tmp_path / "gateway.yaml"
    path.write_text(yaml.safe_dump(
        {"gateway": {"auth": {"device_identity": "required", "devices": ["${DEVICE_ID}"]}}}
    ))
    config = WebSocketGateway.from_config_file(str(path)).config
    assert (config.device_identity, config.devices) == ("required", [OTHER_ID])


@pytest.mark.parametrize("written,mode", [("off", "off"), ("required", "required")])
def test_start_with_config_reads_the_keys(monkeypatch, tmp_path, written, mode):
    pytest.importorskip("cryptography")
    path = tmp_path / "gateway.yaml"
    # ``off`` unquoted, as an operator writes it: YAML reads it as false.
    path.write_text(
        f"gateway:\n  auth:\n    device_identity: {written}\n    devices: ['{OTHER_ID}']\n"
        "agents:\n  a:\n    instructions: x\nchannels:\n  local: {}\n"
    )
    gateway = _gateway()
    monkeypatch.setattr(gateway, "start", AsyncMock())
    monkeypatch.setattr(gateway, "_watch_config", AsyncMock())
    monkeypatch.setattr(gateway, "_create_agents_from_config", lambda *a, **k: None)
    asyncio.run(gateway.start_with_config(str(path)))
    assert (gateway.config.device_identity, gateway.config.devices) == (mode, [OTHER_ID])


def test_listing_devices_does_not_turn_off_a_python_requirement(tmp_path):
    pytest.importorskip("cryptography")
    gateway = _gateway([OTHER_ID])
    policy = gateway._yaml_device_policy({"auth": {"devices": ["cd" * 32]}})
    assert policy == ("required", ["cd" * 32])


# ── Reload ──────────────────────────────────────────────────────────────


def _write(path, auth):
    path.write_text(yaml.safe_dump({
        "gateway": {"auth": auth} if auth else {},
        "agents": {"a": {"instructions": "x"}},
        "channels": {"local": {}},
    }))


async def _loaded(monkeypatch, tmp_path, auth):
    gateway = _gateway()
    for name in ("start_channels", "stop_channels"):
        monkeypatch.setattr(gateway, name, AsyncMock())
    monkeypatch.setattr(
        gateway, "_create_agents_from_config",
        lambda *a, **k: gateway.register_agent(_Agent(), agent_id="a"),
    )
    gateway._channel_bots["local"] = object()  # or a full restart counts as failed
    path = tmp_path / "gateway.yaml"
    _write(path, auth)
    await gateway.reload_config(str(path))
    return gateway, path


async def test_reload_closes_only_the_removed_device(monkeypatch, tmp_path):
    key, device_id = _device(tmp_path)
    other_key, other_id = _device(tmp_path, "other.key")
    auth = {"device_identity": "required", "devices": [device_id, other_id]}
    gateway, path = await _loaded(monkeypatch, tmp_path, auth)
    gone, kept = _connect(gateway, "gone"), _connect(gateway, "kept")
    pending = _connect(gateway, "pending")
    for sock, device_key, client_id in ((gone, key, "gone"), (kept, other_key, "kept")):
        _, reply = await _sign_in(gateway, sock, device_key, client_id=client_id)
        assert reply["type"] == "hello_ok"

    _write(path, {**auth, "devices": [other_id]})
    await gateway.reload_config(str(path))

    assert gone.code is not None and kept.code is None and pending.code is None
    assert "gone" not in gateway._client_sessions and "kept" in gateway._client_sessions
    assert gateway.config.devices == [other_id]
    # A frame that still arrives from the closed socket opens nothing.
    assert await gateway._handle_client_message("gone", dict(HELLO)) is True
    assert "gone" not in gateway._client_sessions


async def test_reload_that_requires_devices_closes_every_client(monkeypatch, tmp_path):
    _key, device_id = _device(tmp_path)
    gateway, path = await _loaded(monkeypatch, tmp_path, None)
    sock = _connect(gateway)
    await _send(gateway, sock, dict(HELLO))

    _write(path, {"device_identity": "required", "devices": [device_id]})
    await gateway.reload_config(str(path))
    assert sock.code is not None
    assert gateway.config.device_identity == "required"

    _write(path, None)
    await gateway.reload_config(str(path))
    assert gateway.config.device_identity == "off" and gateway.config.devices == []
    again = _connect(gateway, "c2")
    _, reply = await _send(gateway, again, dict(HELLO), "c2")
    assert reply["type"] == "hello_ok"


async def test_reload_with_an_empty_list_is_rejected(monkeypatch, tmp_path):
    key, device_id = _device(tmp_path)
    auth = {"device_identity": "required", "devices": [device_id]}
    gateway, path = await _loaded(monkeypatch, tmp_path, auth)
    sock = _connect(gateway)
    await _sign_in(gateway, sock, key)

    statuses = []
    monkeypatch.setattr(gateway, "_record_reload_status", lambda status, **kw: statuses.append(status))
    _write(path, {**auth, "devices": []})
    await gateway.reload_config(str(path))
    assert statuses == ["failed"]
    assert gateway.config.devices == [device_id] and sock.code is None


async def test_removal_applies_when_the_rest_of_the_reload_fails(monkeypatch, tmp_path):
    key, device_id = _device(tmp_path)
    auth = {"device_identity": "required", "devices": [device_id, OTHER_ID]}
    gateway, path = await _loaded(monkeypatch, tmp_path, auth)
    sock = _connect(gateway)
    await _sign_in(gateway, sock, key)

    report = SimpleNamespace(ok=False, failures=["bad agent"], candidate=None)
    monkeypatch.setattr(gateway, "_validate_candidate", Mock(return_value=report))
    _write(path, {**auth, "devices": [OTHER_ID, "cd" * 32]})
    await gateway.reload_config(str(path))

    assert sock.code is not None
    assert gateway.config.devices == [OTHER_ID]  # the addition waits for a good reload


# ── Over the real endpoint, with sign-in ────────────────────────────────


async def _app(monkeypatch, config):
    manager_cls = __import__(
        "praisonai_bot.gateway.exec_approval", fromlist=["ExecApprovalManager"]
    ).ExecApprovalManager
    manager = manager_cls(durable=False)
    monkeypatch.setattr(
        "praisonai_bot.gateway.exec_approval.get_exec_approval_manager", lambda: manager
    )
    monkeypatch.setattr(
        "praisonai_bot.gateway.port_utils.check_port_available", lambda *a: (True, None)
    )
    lock = SimpleNamespace(acquire_lock=Mock(return_value=True), release_lock=Mock())
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock)
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture(uvicorn_config):
        server.app = uvicorn_config.app
        return server

    monkeypatch.setattr("uvicorn.Server", capture)
    gateway = WebSocketGateway(config=config)
    gateway.register_agent(_Agent(), agent_id="a")
    await gateway.start()
    return server.app


def _config(device_id, **sign_in):
    return GatewayConfig(
        host="0.0.0.0", bind_host="0.0.0.0", allowed_origins=["https://gw.example.com"],
        session_config=SessionConfig(persist=False),
        device_identity="required", devices=[device_id], **sign_in,
    )


def _behind_proxy(app):
    async def peer(scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            scope = {**scope, "client": ("10.0.0.5", 54321)}
        await app(scope, receive, send)

    return peer


@pytest.mark.parametrize("sign_in", ["token", "trusted_proxy"])
async def test_the_proof_comes_on_top_of_sign_in(monkeypatch, tmp_path, sign_in):
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    key, device_id = _device(tmp_path)
    if sign_in == "token":
        headers = {"Origin": "https://gw.example.com", "Authorization": f"Bearer {TOKEN}"}
        app = await _app(monkeypatch, _config(device_id, auth_token=TOKEN))
    else:
        monkeypatch.delenv("GATEWAY_AUTH_TOKEN")
        headers = PROXY_HEADERS
        app = _behind_proxy(await _app(monkeypatch, _config(
            device_id, trusted_proxies=["10.0.0.0/8"],
            trusted_proxy_auth=TrustedProxyAuthConfig(scopes_by_user={"alice@example.com": ["read"]}),
        )))

    with TestClient(app) as client:
        with pytest.raises(WebSocketDisconnect):  # the proof does not replace sign-in
            with client.websocket_connect("/ws", headers={"Origin": headers["Origin"]}) as ws:
                ws.receive_json()
                ws.receive_json()
        with client.websocket_connect("/ws", headers=headers) as ws:
            ws.send_json(HELLO)
            challenge = ws.receive_json()
            assert challenge["code"] == "auth_unauthorized"
            ws.send_json({**HELLO, "device": _proof(key, challenge["device_nonce"])})
            assert ws.receive_json()["type"] == "hello_ok"
            if sign_in == "trusted_proxy":  # the proof added no scope
                ws.send_json({"type": "message", "content": "hi"})
                assert ws.receive_json()["code"] == "insufficient_scope"


# ── The bundled client against the server, without a network ────────────


class _ClientSocket:
    """What ``websockets.connect`` returns, wired to one gateway client."""

    def __init__(self, gateway):
        self.gateway, self.server = gateway, _connect(gateway)
        self.sent, self.closed = [], False

    async def send(self, data):
        frame = json.loads(data)
        self.sent.append(frame)
        await self.gateway._handle_client_message("c1", frame)

    async def recv(self):
        return json.dumps(await self.server.sent.get())

    async def close(self):
        self.closed = True


async def _client_connect(monkeypatch, gateway, **kwargs):
    pytest.importorskip("websockets")
    from praisonai_bot.gateway import client as client_module

    wire = {}

    async def connect(url, **_):
        wire["socket"] = _ClientSocket(gateway)
        return wire["socket"]

    monkeypatch.setattr(client_module.websockets, "connect", connect)
    client = client_module.GatewayClient("ws://127.0.0.1:1/ws", "a", **kwargs)
    await client._connect_once()
    return client, wire["socket"]


async def test_client_signs_and_connects(monkeypatch, tmp_path):
    _key, device_id = _device(tmp_path)
    gateway = _gateway([device_id])
    client, socket = await _client_connect(monkeypatch, gateway, device_key=str(tmp_path / "device.key"))
    assert client.is_connected and client._session_id in gateway._sessions
    assert [f["type"] for f in socket.sent] == ["hello", "hello"]
    assert "device" not in socket.sent[0]


async def test_client_shows_the_id_to_approve(monkeypatch, tmp_path):
    from praisonai_bot.gateway.client import GatewayConnectError

    pytest.importorskip("cryptography")
    gateway = _gateway([OTHER_ID])
    with pytest.raises(GatewayConnectError) as refused:
        await _client_connect(monkeypatch, gateway, device_key=str(tmp_path / "new.key"))
    _key, device_id = _device(tmp_path, "new.key")
    assert device_id in str(refused.value)
    assert not gateway._sessions


async def test_client_without_a_key_says_how_to_set_one(monkeypatch):
    from praisonai_bot.gateway.client import GatewayConnectError

    pytest.importorskip("cryptography")
    with pytest.raises(GatewayConnectError, match="device_key"):
        await _client_connect(monkeypatch, _gateway([OTHER_ID]))


async def test_client_with_a_key_sends_nothing_extra_by_default(monkeypatch, tmp_path):
    client, socket = await _client_connect(monkeypatch, _gateway(), device_key=str(tmp_path / "unused.key"))
    assert client.is_connected and len(socket.sent) == 1 and "device" not in socket.sent[0]
    assert not (tmp_path / "unused.key").exists()


def test_schema_accepts_the_keys():
    from praisonai_bot.bots._config_schema import GatewayAuthSchema

    assert GatewayAuthSchema(device_identity=False).device_identity == "off"
    assert GatewayAuthSchema(device_identity="required", devices=[OTHER_ID]).devices == [OTHER_ID]
    with pytest.raises(ValueError):
        GatewayAuthSchema(device_identity="optional")


async def test_push_frames_need_a_proven_connection(tmp_path):
    from praisonaiagents.gateway.config import DeliveryConfig, PushConfig

    key, device_id = _device(tmp_path)
    push = PushConfig(enabled=True, delivery=DeliveryConfig(store_backend="memory"))
    gateway = _gateway([device_id], push=push)
    gateway._start_push()
    sock = _connect(gateway)
    frame = {"type": "channel.subscribe", "channel": "news"}

    refused, answer = await _send(gateway, sock, dict(frame))
    assert (refused, answer["code"]) == (True, "unauthorized")
    assert gateway._channel_mgr.list_channels() == []

    await _sign_in(gateway, sock, key)
    _, answer = await _send(gateway, sock, {"type": "channel.list"})
    assert answer["type"] == "channel.list"
    await gateway._stop_push()


@pytest.mark.parametrize("links", [True, False])
def test_device_key_is_published_whole(tmp_path, monkeypatch, links):
    pytest.importorskip("cryptography")
    from praisonai_bot.gateway import device_identity

    if not links:
        monkeypatch.setattr(device_identity.os, "link", Mock(side_effect=PermissionError()))
    path = tmp_path / "keys" / "device.key"
    first = device_identity.load_or_create_device_key(path)
    again = device_identity.load_or_create_device_key(path)
    assert first.private_bytes_raw() == again.private_bytes_raw()
    assert not [n for n in os.listdir(path.parent) if n.startswith(".device-key-")]


def test_a_client_that_loses_the_race_reads_the_winning_key(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    from praisonai_bot.gateway import device_identity

    winner, _ = _device(tmp_path, "winner.key")
    path = tmp_path / "device.key"
    link = os.link

    def lose(source, target):
        link(tmp_path / "winner.key", target)
        link(source, target)

    monkeypatch.setattr(device_identity.os, "link", lose)
    key = device_identity.load_or_create_device_key(path)
    assert key.private_bytes_raw() == winner.private_bytes_raw()


@pytest.mark.asyncio
async def test_no_removed_device_waits_behind_another_close(tmp_path):
    (first, first_id), (second, second_id) = _device(tmp_path, "1.key"), _device(tmp_path, "2.key")
    gateway = _gateway([first_id, second_id])
    socks = {}
    for client_id, key in (("c1", first), ("c2", second)):
        socks[client_id] = _connect(gateway, client_id)
        await _sign_in(gateway, socks[client_id], key, client_id=client_id)
    seen = []

    async def close_slowly(code=None, reason=None):
        seen.append(sorted(gateway._clients))
        await asyncio.sleep(0)

    for sock in socks.values():
        sock.close = close_slowly
    assert await gateway._apply_device_policy(("required", [OTHER_ID])) == 2
    assert seen == [[], []]


@pytest.mark.asyncio
async def test_reverting_a_rejected_reload_restores_its_devices(monkeypatch, tmp_path):
    _, first_id = _device(tmp_path, "1.key")
    auth = {"device_identity": "required", "devices": [first_id, OTHER_ID]}
    gateway, path = await _loaded(monkeypatch, tmp_path, auth)
    await gateway._apply_device_policy(("required", [OTHER_ID]), revoke_only=True)
    assert gateway.config.devices == [OTHER_ID]
    await gateway.reload_config(str(path))
    assert gateway.config.devices == [first_id, OTHER_ID]


def test_two_creators_without_hard_links_get_one_key(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    from concurrent.futures import ThreadPoolExecutor

    from praisonai_bot.gateway import device_identity

    monkeypatch.setattr(device_identity.os, "link", Mock(side_effect=PermissionError()))
    path = str(tmp_path / "device.key")
    exists = os.path.exists

    def slow_exists(asked):
        found = exists(asked)
        if asked == path:
            time.sleep(0.2)  # both creators see no key before either publishes
        return found

    monkeypatch.setattr(device_identity.os.path, "exists", slow_exists)
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(device_identity.load_or_create_device_key, [path, path])
    assert first.private_bytes_raw() == second.private_bytes_raw()
