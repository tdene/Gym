# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import fcntl
import http.client
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from aiohttp import ClientSession, UnixConnector
from fastapi import FastAPI, Request

import nemo_gym.server_runtime.unix_socket_listener as unix_socket_listener
from nemo_gym import PARENT_DIR
from nemo_gym.server_runtime.base_server import KeepaliveHttpToolsProtocol
from nemo_gym.server_runtime.request_handling.session_routing import (
    _FORWARDED_SCOPE_KEY,
    SESSION_OWNER_HEADER,
    SessionKind,
    SessionOwners,
    install_session_routing,
    serve_private_socket,
)
from nemo_gym.server_runtime.unix_socket_listener import (
    MAX_SOCKET_PATH_BYTES,
    UnixSocketDirError,
    UnixSocketServer,
    bind_worker_socket,
    port_socket_dir,
    prepare_port_socket_dir,
    run_with_unix_sockets,
)
from nemo_gym.server_runtime.uvicorn_reuse_port import _ReusePortUvicornConfig, _ReusePortWorker


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="relies on how Linux queues and balances connections")

PORT = 8610

PID_APP = """
import json
import os

SERVED = 0

async def app(scope, receive, send):
    global SERVED
    SERVED += 1
    body = json.dumps({"pid": os.getpid(), "client": scope.get("client"), "served": SERVED}).encode()
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": body})
"""


@pytest.fixture
def run_dir() -> Iterator[Path]:
    """A run's directory under /tmp: AF_UNIX paths are limited to about 100 bytes, and pytest's can be longer."""
    path = Path(tempfile.mkdtemp(prefix="ngus-", dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _mode(path: Path | str) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def _stale_socket_file(path: Path) -> None:
    """A socket file whose listener is gone: bound, then closed without unlinking."""
    with socket.socket(socket.AF_UNIX) as gone:
        gone.bind(str(path))


def _refuses(path: Path | str) -> bool:
    with socket.socket(socket.AF_UNIX) as probe:
        try:
            probe.connect(str(path))
        except ConnectionRefusedError:
            return True
    return False


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _socket_files(port_dir: Path) -> list[str]:
    try:
        return sorted(name for name in os.listdir(port_dir) if name.endswith(".sock"))
    except FileNotFoundError:
        return []


def _prepared(run_dir: Path | str, port: int = PORT) -> str:
    """The port directory, prepared as at a server's start, with its lock given back at once."""
    port_dir, lock = prepare_port_socket_dir(str(run_dir), port)
    os.close(lock)
    return port_dir


def _locked(port_dir: Path | str) -> bool:
    """Whether another open descriptor holds the exclusive lock of ``port_dir``."""
    descriptor = os.open(port_dir, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(descriptor)
    return False


# --- the port directory


def test_the_port_directory_is_made_private_one_level_below_the_runs_directory(run_dir: Path) -> None:
    port_dir = _prepared(run_dir)

    assert port_dir == port_socket_dir(str(run_dir), PORT) == str(run_dir / "8610")
    assert _mode(port_dir) == 0o700
    assert os.listdir(run_dir) == ["8610"]


def test_a_start_locks_the_port_directory_and_a_second_start_is_refused_by_name_and_removes_nothing(
    run_dir: Path,
) -> None:
    port_dir, lock = prepare_port_socket_dir(str(run_dir), PORT)
    try:
        assert _locked(port_dir)
        # A worker of the first start, between its bind and its listen: its file refuses a connection.
        _stale_socket_file(Path(port_dir) / "111.sock")

        with pytest.raises(UnixSocketDirError, match=f"the port directory {port_dir} is locked"):
            prepare_port_socket_dir(str(run_dir), PORT)

        assert os.listdir(port_dir) == ["111.sock"]
    finally:
        os.close(lock)

    # The lock goes with the descriptor that held it, as it goes with a process that ended.
    assert not _locked(port_dir)
    assert _prepared(run_dir) == port_dir
    assert os.listdir(port_dir) == []


def test_a_start_that_fails_under_the_lock_gives_the_lock_back(run_dir: Path) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(port_dir / "333.sock"))
        server.listen()

        with pytest.raises(UnixSocketDirError, match="accepts connections"):
            prepare_port_socket_dir(str(run_dir), PORT)

    assert not _locked(port_dir)


def test_a_start_whose_port_directory_was_replaced_before_its_lock_is_refused_by_name_and_removes_nothing(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    port_dir = run_dir / "8610"
    # Left by an earlier server of the port, empty and unlocked.
    port_dir.mkdir(mode=0o700)
    flock = fcntl.flock
    this_start: list[int] = []
    other_start: dict = {}

    def replaced_meanwhile(descriptor: int, operation: int) -> None:
        if not this_start:
            # This start has opened the directory and is about to lock it. In between, a stop removes the
            # directory, which nobody holds, and another start for the port makes it anew, takes its lock, and one
            # of its workers binds its file, which refuses a connection until the worker listens.
            this_start.append(descriptor)
            port_dir.rmdir()
            port_dir.mkdir(mode=0o700)
            other_start["lock"] = os.open(port_dir, os.O_RDONLY | os.O_DIRECTORY)
            flock(other_start["lock"], fcntl.LOCK_EX | fcntl.LOCK_NB)
            other_start["worker"] = socket.socket(socket.AF_UNIX)
            other_start["worker"].bind(str(port_dir / "777.sock"))
        flock(descriptor, operation)

    monkeypatch.setattr(unix_socket_listener.fcntl, "flock", replaced_meanwhile)
    try:
        with pytest.raises(UnixSocketDirError, match=f"the port directory {port_dir} was removed or replaced"):
            prepare_port_socket_dir(str(run_dir), PORT)

        # The lock it was granted is on the removed directory, and it gave that back.
        with pytest.raises(OSError):
            os.fstat(this_start[0])
        # The directory at the path belongs to the other start: its file is still there, and so is its lock.
        assert os.listdir(port_dir) == ["777.sock"]
        assert _locked(port_dir)
    finally:
        other_start["worker"].close()
        os.close(other_start["lock"])


def test_a_start_whose_port_directory_was_removed_before_its_lock_is_refused_by_name(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    port_dir = run_dir / "8610"
    flock = fcntl.flock

    def removed_meanwhile(descriptor: int, operation: int) -> None:
        # A stop removes the directory between this start's open of it and its lock.
        if port_dir.exists():
            port_dir.rmdir()
        flock(descriptor, operation)

    monkeypatch.setattr(unix_socket_listener.fcntl, "flock", removed_meanwhile)

    with pytest.raises(UnixSocketDirError, match=f"the port directory {port_dir} was removed or replaced"):
        prepare_port_socket_dir(str(run_dir), PORT)

    assert os.listdir(run_dir) == []


def test_a_missing_runs_directory_is_refused_by_name_and_not_created(run_dir: Path) -> None:
    missing = run_dir / "never-made"

    with pytest.raises(UnixSocketDirError, match=f"{missing} does not exist"):
        prepare_port_socket_dir(str(missing), PORT)

    assert not missing.exists()


def test_a_relative_runs_directory_is_refused(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(run_dir)

    with pytest.raises(UnixSocketDirError, match="must be an absolute path, got 'sockets'"):
        prepare_port_socket_dir("sockets", PORT)

    assert os.listdir(run_dir) == []


def test_a_runs_directory_of_another_user_is_refused_by_name(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(unix_socket_listener.os, "geteuid", lambda: os.getuid() + 1)

    with pytest.raises(UnixSocketDirError, match=f"{run_dir} belongs to user {os.getuid()}"):
        prepare_port_socket_dir(str(run_dir), PORT)

    assert os.listdir(run_dir) == []


def test_a_port_directory_of_another_user_is_refused_by_name(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    _stale_socket_file(port_dir / "1.sock")
    lstat = os.lstat

    def another_users(path: str) -> object:
        info = lstat(path)
        if path != str(port_dir):
            return info
        return SimpleNamespace(st_mode=info.st_mode, st_uid=info.st_uid + 1)

    monkeypatch.setattr(unix_socket_listener.os, "lstat", another_users)

    with pytest.raises(UnixSocketDirError, match=f"{port_dir} belongs to user"):
        prepare_port_socket_dir(str(run_dir), PORT)

    # Refused before anything in it was looked at.
    assert (port_dir / "1.sock").exists()


@pytest.mark.parametrize("mode", [0o750, 0o755, 0o777])
def test_a_runs_directory_with_another_mode_is_refused_by_name_and_left_as_it_is(run_dir: Path, mode: int) -> None:
    os.chmod(run_dir, mode)

    with pytest.raises(UnixSocketDirError, match=f"{run_dir} has mode {mode:04o}, not 0700"):
        prepare_port_socket_dir(str(run_dir), PORT)

    # Whoever starts the run makes its directory: a server neither changes it nor makes anything in it.
    assert _mode(run_dir) == mode
    assert os.listdir(run_dir) == []


def test_a_runs_directory_that_carries_its_parents_set_group_id_bit_is_private_and_taken(run_dir: Path) -> None:
    os.chmod(run_dir, 0o2700)
    if _mode(run_dir) != 0o2700:
        pytest.skip("this file system does not keep a set-group-ID bit on a directory")

    port_dir, lock = prepare_port_socket_dir(str(run_dir), PORT)
    os.close(lock)

    # Only its owner can enter it: the bit says which group new entries get, not who gets in. It is left as it is.
    assert _mode(run_dir) == 0o2700
    assert _mode(port_dir) & 0o777 == 0o700


def test_a_port_directory_with_another_mode_is_given_0700(run_dir: Path) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    os.chmod(port_dir, 0o775)

    _prepared(run_dir)

    assert _mode(port_dir) == 0o700
    assert _mode(run_dir) == 0o700


def test_a_port_directory_that_cannot_be_given_0700_is_refused_by_name(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    os.chmod(port_dir, 0o755)

    def refuse(path: str, mode: int) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(unix_socket_listener.os, "chmod", refuse)

    with pytest.raises(UnixSocketDirError, match=f"{port_dir} has mode 0755 and cannot be given mode 0700"):
        prepare_port_socket_dir(str(run_dir), PORT)


@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_a_runs_directory_that_is_no_directory_is_refused(run_dir: Path, kind: str) -> None:
    target = run_dir / "real"
    target.mkdir(mode=0o700)
    path = run_dir / kind
    if kind == "file":
        path.write_text("")
    else:
        path.symlink_to(target)

    with pytest.raises(UnixSocketDirError, match=f"{path} is not a directory"):
        prepare_port_socket_dir(str(path), PORT)

    assert os.listdir(target) == []


def test_socket_files_that_refuse_a_connection_are_removed_and_other_files_are_left(run_dir: Path) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    _stale_socket_file(port_dir / "111.sock")
    _stale_socket_file(port_dir / "222.sock")
    (port_dir / "notes.txt").write_text("not a socket file")

    _prepared(run_dir)

    assert os.listdir(port_dir) == ["notes.txt"]


def test_a_socket_file_that_accepts_a_connection_fails_the_start_by_name_and_is_kept(run_dir: Path) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    live = port_dir / "333.sock"
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(live))
        server.listen()

        with pytest.raises(UnixSocketDirError, match=f"{live} accepts connections: a server still listens"):
            prepare_port_socket_dir(str(run_dir), PORT)

        # Still the same listener's file: a connection reaches it.
        assert not _refuses(live)


@linux_only
def test_a_listener_whose_accept_queue_is_full_fails_the_start_at_once_and_is_kept(run_dir: Path) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    full = port_dir / "444.sock"
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(full))
        server.listen(0)
        held = []
        try:
            while True:
                client = socket.socket(socket.AF_UNIX)
                client.setblocking(False)
                try:
                    client.connect(str(full))
                except BlockingIOError:
                    client.close()
                    break
                held.append(client)
            started = time.monotonic()

            with pytest.raises(UnixSocketDirError, match=f"{full} did not refuse a connection"):
                prepare_port_socket_dir(str(run_dir), PORT)

            assert time.monotonic() - started < 1
            assert full.exists()
        finally:
            for client in held:
                client.close()


def _run_dir_for_longest_path(run_dir: Path, path_bytes: int) -> Path:
    """A run's directory whose longest worker path, for a seven-digit process ID, has ``path_bytes`` bytes."""
    padding = path_bytes - len(os.fsencode(run_dir)) - len("/") - len(f"/{PORT}/4194304.sock")
    path = run_dir / ("d" * padding)
    path.mkdir(mode=0o700)
    return path


def test_a_worker_path_longer_than_an_address_holds_fails_the_start_and_names_the_whole_path(run_dir: Path) -> None:
    too_long = _run_dir_for_longest_path(run_dir, MAX_SOCKET_PATH_BYTES + 1)
    longest = f"{too_long}/{PORT}/4194304.sock"

    with pytest.raises(UnixSocketDirError) as refusal:
        prepare_port_socket_dir(str(too_long), PORT)

    assert longest in str(refusal.value)
    assert f"{MAX_SOCKET_PATH_BYTES + 1} bytes" in str(refusal.value)
    # Nothing was cut to fit, and nothing was made.
    assert os.listdir(too_long) == []


def test_the_longest_worker_path_an_address_holds_is_accepted_and_binds(run_dir: Path) -> None:
    fits = _run_dir_for_longest_path(run_dir, MAX_SOCKET_PATH_BYTES)

    port_dir = _prepared(fits)

    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(os.path.join(port_dir, "4194304.sock"))


# --- a worker's socket file


def test_a_worker_binds_a_file_named_after_its_process_with_mode_0600_that_does_not_listen_yet(run_dir: Path) -> None:
    port_dir = _prepared(run_dir)

    sock = bind_worker_socket(port_dir)
    try:
        path = os.path.join(port_dir, f"{os.getpid()}.sock")
        assert sock.getsockname() == path
        assert _mode(path) == 0o600
        assert _refuses(path)
    finally:
        sock.close()


def test_a_stale_file_at_the_workers_own_path_is_replaced_and_no_other_file_is_touched(run_dir: Path) -> None:
    port_dir = Path(_prepared(run_dir))
    own = port_dir / f"{os.getpid()}.sock"
    # Left by an earlier process that had this process's ID. A bind to a path that exists fails.
    _stale_socket_file(own)
    _stale_socket_file(port_dir / "another-worker.sock")

    sock = bind_worker_socket(str(port_dir))
    try:
        sock.listen()
        assert not _refuses(own)
        assert (port_dir / "another-worker.sock").exists()
    finally:
        sock.close()


def test_a_worker_that_cannot_bind_its_file_names_the_file(run_dir: Path) -> None:
    gone = run_dir / "8610"

    with pytest.raises(UnixSocketDirError, match=f"cannot bind the socket file {gone}/{os.getpid()}.sock"):
        bind_worker_socket(str(gone))


# --- one process that serves on both listeners


class _App:
    """Answers with the peer address and routing mark of each request's scope, and counts the requests."""

    def __init__(self) -> None:
        self.served = 0

    async def __call__(self, scope: dict, receive: object, send: object) -> None:
        self.served += 1
        body = json.dumps(
            {"client": scope.get("client"), "forwarded": scope.get(_FORWARDED_SCOPE_KEY), "served": self.served}
        ).encode()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})


def _server(app: object, run_dir: Path, *, port: int = 0, **config: object) -> UnixSocketServer:
    """A server as uvicorn.Server.serve prepares it, short of installing signal handlers."""
    config.setdefault("lifespan", "off")
    uvicorn_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None, **config)
    uvicorn_config.load()
    server = UnixSocketServer(config=uvicorn_config, unix_socket_dir=str(run_dir))
    server.lifespan = uvicorn_config.lifespan_class(uvicorn_config)
    return server


def _tcp_port(server: UnixSocketServer) -> int:
    return server.servers[0].sockets[0].getsockname()[1]


def _socket_path(server: UnixSocketServer, run_dir: Path) -> Path:
    return run_dir / str(_tcp_port(server)) / f"{os.getpid()}.sock"


async def _get_tcp(port: int, target: str = "/", *, headers: dict | None = None) -> dict:
    async with (
        ClientSession() as session,
        session.get(f"http://127.0.0.1:{port}{target}", headers=headers) as response,
    ):
        return await response.json()


async def _get_unix(path: Path | str, target: str = "/", *, headers: dict | None = None) -> dict:
    async with (
        ClientSession(connector=UnixConnector(str(path))) as session,
        session.get(f"http://localhost{target}", headers=headers) as response,
    ):
        return await response.json()


async def test_a_server_serves_the_same_app_on_its_tcp_port_and_on_its_socket_file(run_dir: Path) -> None:
    app = _App()
    server = _server(app, run_dir)
    await server.startup()
    try:
        path = _socket_path(server, run_dir)
        assert _mode(path.parent) == 0o700
        assert _mode(path) == 0o600

        over_tcp = await _get_tcp(_tcp_port(server))
        over_unix = await _get_unix(path)

        # One app and one server state: the count runs on across the listeners.
        assert (over_tcp["served"], over_unix["served"]) == (1, 2)
        assert server.server_state.total_requests == 2
        assert over_tcp["client"][0] == "127.0.0.1"
        # A Unix peer has no address.
        assert over_unix["client"] is None
    finally:
        await server.shutdown()


async def test_a_request_on_the_socket_file_is_not_marked_as_forwarded_by_session_routing(run_dir: Path) -> None:
    app = _App()
    server = _server(app, run_dir)
    await server.startup()
    private = run_dir / "private.sock"
    try:
        async with serve_private_socket(app, str(private)):
            on_private_socket = await _get_unix(private)
        on_socket_file = await _get_unix(_socket_path(server, run_dir))
        on_tcp = await _get_tcp(_tcp_port(server))
    finally:
        await server.shutdown()

    # Session routing handles a marked request where it arrives. One on the socket file is routed like one on TCP.
    assert on_private_socket["forwarded"] is True
    assert on_socket_file["forwarded"] is None
    assert on_tcp["forwarded"] is None


_SESSION_HEADER = "x-test-session"


class _HoldsItsSessions:
    """A server that acquires each of its sessions itself and keeps every one of them."""

    def holds_session(self, session_id: str) -> bool:
        return True

    def use_session_owners(self, owners: SessionOwners) -> None:
        pass


def _routed_worker(label: str, socket_dir: Path) -> FastAPI:
    """One worker of a multi-worker server with session routing, whose requests name their session in a header.

    It answers with its label, with whether the request reached it over its private socket, and with the peer
    address.
    """
    app = FastAPI()

    @app.get("/whoami")
    async def whoami(request: Request) -> dict:
        return {
            "worker": label,
            "forwarded": bool(request.scope.get(_FORWARDED_SCOPE_KEY)),
            "client": request.scope.get("client"),
        }

    install_session_routing(
        app,
        kind=SessionKind(cookie_key=None, id_field=None, seed_path=None, close_path=None, cookie_session=False),
        socket_dir=str(socket_dir),
        session_cookie="unused",
        secret_key="unused",
        session_header=_SESSION_HEADER,
        session_from_header=lambda value: value,
        session_holder=_HoldsItsSessions(),
    )
    return app


async def test_a_request_on_the_socket_file_for_a_session_of_another_worker_is_forwarded_to_that_worker(
    run_dir: Path,
) -> None:
    # Session routing's own directory, with the workers' private sockets and the owner files.
    private = run_dir / "private"
    private.mkdir()
    owner, other = _routed_worker("owner", private), _routed_worker("other", private)
    owner_id = owner.state.nemo_gym_routing_id
    assert owner.state.nemo_gym_session_owners.acquire("s") == owner_id
    # A caller's turn lands on the socket file of the worker that does not own the session.
    server = _server(other, run_dir, lifespan="on")
    # The owner serves its private socket for as long as its lifespan runs.
    async with owner.router.lifespan_context(owner):
        await server.startup()
        try:
            path = _socket_path(server, run_dir)
            on_socket_file = await _get_unix(path, "/whoami", headers={_SESSION_HEADER: "s"})
            on_tcp = await _get_tcp(_tcp_port(server), "/whoami", headers={_SESSION_HEADER: "s"})
            # A request without a session that belongs to one worker, as an agent's call to itself does.
            names_its_worker = await _get_unix(path, "/whoami", headers={SESSION_OWNER_HEADER: owner_id})
            belongs_to_nobody = await _get_unix(path, "/whoami")
        finally:
            await server.shutdown()

    # Routed exactly as on TCP: forwarded once, over the owner's private socket, and handled there.
    handled_by_owner = {"worker": "owner", "forwarded": True, "client": None}
    assert on_socket_file == on_tcp == names_its_worker == handled_by_owner
    assert belongs_to_nobody == {"worker": "other", "forwarded": False, "client": None}


async def test_the_protocol_gym_servers_use_serves_a_connection_on_the_socket_file(run_dir: Path) -> None:
    # It sets TCP keepalive on each connection it accepts, which a Unix socket does not take.
    server = _server(_App(), run_dir, http=partial(KeepaliveHttpToolsProtocol, keepalive=(42, 7, 2)))
    await server.startup()
    try:
        assert (await _get_unix(_socket_path(server, run_dir)))["served"] == 1
        assert (await _get_tcp(_tcp_port(server)))["served"] == 2
    finally:
        await server.shutdown()


async def test_the_socket_file_listens_with_the_backlog_of_the_tcp_listener(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()
    create_unix_server = loop.create_unix_server
    listening: dict = {}

    async def record(protocol_factory: object, **kwargs: object) -> object:
        listening.update(kwargs)
        return await create_unix_server(protocol_factory, **kwargs)

    monkeypatch.setattr(loop, "create_unix_server", record)
    server = _server(_App(), run_dir, backlog=77)
    await server.startup()
    try:
        assert listening["backlog"] == 77 == server.config.backlog
        assert listening["sock"].getsockname() == str(_socket_path(server, run_dir))
    finally:
        await server.shutdown()


@linux_only
async def test_the_kernel_queues_as_many_connections_on_the_socket_file_as_the_backlog_asks(run_dir: Path) -> None:
    server = _server(_App(), run_dir, backlog=5)
    await server.startup()
    held: list[socket.socket] = []
    try:
        path = str(_socket_path(server, run_dir))
        # The server accepts nothing while this test gives the event loop no turn. Linux then takes one connection
        # more than the backlog a listener asked for, and answers the next one "try again".
        while len(held) < 64:
            client = socket.socket(socket.AF_UNIX)
            client.setblocking(False)
            try:
                client.connect(path)
            except BlockingIOError:
                client.close()
                break
            held.append(client)
    finally:
        for client in held:
            client.close()
        await server.shutdown()

    assert len(held) == 5 + 1


async def test_shutdown_removes_the_socket_file_and_leaves_the_port_directory_unlocked(run_dir: Path) -> None:
    server = _server(_App(), run_dir)
    await server.startup()
    path = _socket_path(server, run_dir)
    assert path.exists()
    # The one process of a single-worker server holds the lock while it serves.
    assert _locked(path.parent)

    await server.shutdown()

    assert os.listdir(path.parent) == []
    assert not _locked(path.parent)


async def test_a_server_that_shut_down_can_be_started_again_on_its_port(run_dir: Path) -> None:
    port = _free_port()
    for _ in range(2):
        server = _server(_App(), run_dir, port=port)
        await server.startup()
        try:
            assert (await _get_unix(_socket_path(server, run_dir)))["served"] == 1
        finally:
            await server.shutdown()


async def test_the_tcp_port_is_bound_before_the_port_directory_is_touched(run_dir: Path) -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        port_dir = run_dir / str(port)
        port_dir.mkdir()
        _stale_socket_file(port_dir / "left-by-the-ports-server.sock")
        server = _server(_App(), run_dir, port=port)

        with pytest.raises(SystemExit):
            await server.startup()

    # A server that does not get the port leaves the directory of the server that holds it alone.
    assert os.listdir(port_dir) == ["left-by-the-ports-server.sock"]


async def test_a_start_that_cannot_use_the_runs_directory_fails_and_closes_its_tcp_listener(run_dir: Path) -> None:
    missing = run_dir / "never-made"
    port = _free_port()
    server = _server(_App(), missing, port=port)

    with pytest.raises(SystemExit) as exit_info:
        await server.startup()

    assert exit_info.value.code == unix_socket_listener.STARTUP_FAILURE
    assert not missing.exists()
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", port)) != 0


@linux_only
async def test_a_second_start_for_a_port_whose_server_runs_is_refused_by_the_lock_and_removes_nothing(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: list[object] = []
    monkeypatch.setattr(unix_socket_listener.LOG, "error", logged.append)
    first = _server(_App(), run_dir)
    await first.startup()
    try:
        port = _tcp_port(first)
        port_dir = run_dir / str(port)
        # A file of the first server that refuses a connection, as a worker's does between its bind and its listen.
        _stale_socket_file(port_dir / "starting-worker.sock")
        # The same port on another address of the node: its TCP bind succeeds.
        second = uvicorn.Config(_App(), host="127.0.0.2", port=port, lifespan="off", log_config=None)
        second.load()
        server = UnixSocketServer(config=second, unix_socket_dir=str(run_dir))
        server.lifespan = second.lifespan_class(second)

        with pytest.raises(SystemExit) as exit_info:
            await server.startup()

        assert exit_info.value.code == unix_socket_listener.STARTUP_FAILURE
        assert f"the port directory {port_dir} is locked" in str(logged[-1])
        # Nothing of the first server was removed, and its file still answers.
        assert _socket_files(port_dir) == [f"{os.getpid()}.sock", "starting-worker.sock"]
        assert (await _get_unix(_socket_path(first, run_dir)))["client"] is None
        # The second start's TCP listener is gone with it.
        with socket.socket() as probe:
            assert probe.connect_ex(("127.0.0.2", port)) != 0
    finally:
        await first.shutdown()


async def test_a_worker_handed_its_sockets_binds_its_file_under_its_main_process_lock_and_clears_nothing(
    run_dir: Path,
) -> None:
    # As in a worker of a multi-worker server: the main process bound the port, prepared the directory and holds
    # its lock while its workers run.
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        port_dir, main_process_lock = prepare_port_socket_dir(str(run_dir), bound.getsockname()[1])
        try:
            _stale_socket_file(Path(port_dir) / "killed-worker.sock")
            server = _server(_App(), run_dir)

            await server.startup(sockets=[bound])
            try:
                assert _socket_files(Path(port_dir)) == [f"{os.getpid()}.sock", "killed-worker.sock"]
            finally:
                await server.shutdown(sockets=[bound])
            # A worker that ends removes its own file only, and the lock stays with the main process.
            assert _socket_files(Path(port_dir)) == ["killed-worker.sock"]
            assert _locked(port_dir)
        finally:
            os.close(main_process_lock)


# --- how the workers of a multi-worker server are built


class _RecordingSupervisor:
    """Stands in for uvicorn's Multiprocess: records how it was built, and at the time its workers would run,
    whether the port directory is locked."""

    built: list[dict] = []

    def run(self) -> None:
        [built] = self.built
        config = built["config"]
        port_dir = port_socket_dir(config.nemo_gym_unix_socket_dir, built["sockets"][0].getsockname()[1])
        built["locked_while_workers_run"] = _locked(port_dir)


class _SupervisorWithTarget(_RecordingSupervisor):
    """Uvicorn's Multiprocess in versions that run a target in each worker."""

    def __init__(self, config: object, target: object, sockets: list) -> None:
        self.built.append({"config": config, "target": target, "sockets": sockets})


class _SupervisorWithoutTarget(_RecordingSupervisor):
    """Uvicorn's Multiprocess in versions that build each worker's server inside its Process (0.51 and later)."""

    def __init__(self, config: object, sockets: list) -> None:
        self.built.append({"config": config, "sockets": sockets})


@linux_only
@pytest.mark.parametrize("reuse_port", [False, True])
@pytest.mark.parametrize("supervisor", [_SupervisorWithTarget, _SupervisorWithoutTarget])
def test_workers_serve_socket_files_whichever_way_uvicorn_builds_them(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch, supervisor: type, reuse_port: bool
) -> None:
    # The swap below replaces uvicorn's Process class; monkeypatch puts the original back afterwards.
    monkeypatch.setattr(
        unix_socket_listener.uvicorn_multiprocess, "Process", unix_socket_listener.uvicorn_multiprocess.Process
    )
    monkeypatch.setattr(unix_socket_listener, "Multiprocess", supervisor)
    monkeypatch.setattr(supervisor, "built", [])
    port = _free_port()

    run_with_unix_sockets(
        unix_socket_dir=str(run_dir), reuse_port=reuse_port, app="pid_app:app", host="127.0.0.1", port=port, workers=2
    )

    [built] = supervisor.built
    try:
        # The main process bound the port and prepared its directory before any worker was started. It holds the
        # directory's lock while its workers run, and no longer once they have ended.
        assert built["sockets"][0].getsockname()[1] == port
        assert _mode(run_dir / str(port)) == 0o700
        assert built["locked_while_workers_run"]
        assert not _locked(run_dir / str(port))
        # Uvicorn hands the config to every worker, and a worker finds the run's directory on it.
        assert built["config"].nemo_gym_unix_socket_dir == str(run_dir)
        assert isinstance(built["config"], _ReusePortUvicornConfig) is reuse_port
        if supervisor is _SupervisorWithTarget:
            worker = built["target"].__self__
        else:
            assert unix_socket_listener.uvicorn_multiprocess.Process is unix_socket_listener._UnixSocketProcess
            # Without uvicorn's __init__, which would start the worker subprocess.
            process = object.__new__(unix_socket_listener._UnixSocketProcess)
            process.config = built["config"]
            process._server = None
            worker = process.server
            assert process.server is worker
        assert isinstance(worker, UnixSocketServer)
        assert isinstance(worker, _ReusePortWorker) is reuse_port
        assert worker.config is built["config"]
    finally:
        for sock in built["sockets"]:
            sock.close()


def test_the_main_process_fails_before_starting_workers_when_the_runs_directory_is_missing(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def started(*args: object, **kwargs: object) -> None:
        pytest.fail("workers were started without a port directory")

    monkeypatch.setattr(unix_socket_listener, "Multiprocess", started)
    port = _free_port()

    with pytest.raises(SystemExit) as exit_info:
        run_with_unix_sockets(
            unix_socket_dir=str(run_dir / "never-made"), app="pid_app:app", host="127.0.0.1", port=port, workers=2
        )

    assert exit_info.value.code == unix_socket_listener.STARTUP_FAILURE
    # The port it bound first is free again.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))


def test_reuse_port_is_refused_for_a_single_worker_server(run_dir: Path) -> None:
    if not unix_socket_listener.reuse_port_supported():
        pytest.skip("SO_REUSEPORT load balancing is Linux-only")
    with pytest.raises(ValueError, match="multi-worker"):
        run_with_unix_sockets(
            unix_socket_dir=str(run_dir), reuse_port=True, app="pid_app:app", host="127.0.0.1", port=1, workers=1
        )


def test_an_app_object_is_refused_for_a_multi_worker_server(run_dir: Path) -> None:
    with pytest.raises(ValueError, match="import string"):
        run_with_unix_sockets(
            unix_socket_dir=str(run_dir), app=object(), host="127.0.0.1", port=_free_port(), workers=4
        )


def test_reuse_port_off_linux_is_refused_before_binding(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(unix_socket_listener, "reuse_port_supported", lambda: False)

    with pytest.raises(RuntimeError, match="needs Linux"):
        run_with_unix_sockets(
            unix_socket_dir=str(run_dir), reuse_port=True, app="pid_app:app", host="127.0.0.1", port=1, workers=4
        )

    assert os.listdir(run_dir) == []


def test_importing_the_servers_and_the_client_loads_no_unix_socket_module() -> None:
    # A run without unix_socket_dir differs in nothing, down to the modules its processes load.
    loaded = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import nemo_gym.client.http_client; import nemo_gym.server_runtime.base_server; "
            "import nemo_gym.server_runtime.registry_server; "
            "print(sorted(name for name in sys.modules if 'unix_socket' in name))",
        ],
        cwd=str(PARENT_DIR),
        capture_output=True,
        text=True,
        check=True,
    )

    assert loaded.stdout.strip() == "[]"


# --- real servers, started as a Gym server starts them


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str) -> None:
        super().__init__("localhost", timeout=5)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(5)
        self.sock.connect(self._path)


def _get(connection: http.client.HTTPConnection) -> dict:
    try:
        connection.request("GET", "/")
        return json.loads(connection.getresponse().read())
    finally:
        connection.close()


def _start_server(
    tmp_path: Path, run_dir: Path, port: int, *, workers: int, reuse_port: bool = False, host: str = "127.0.0.1"
) -> subprocess.Popen:
    (tmp_path / "pid_app.py").write_text(PID_APP)
    return subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from nemo_gym.server_runtime.unix_socket_listener import run_with_unix_sockets; "
            f"run_with_unix_sockets(unix_socket_dir={str(run_dir)!r}, reuse_port={reuse_port}, app='pid_app:app', "
            f"host={host!r}, port={port}, workers={workers}, lifespan='off', log_level='warning')",
        ],
        cwd=str(PARENT_DIR),
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(PARENT_DIR)])},
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


def _stop_server(server: subprocess.Popen) -> None:
    # Kill the whole session, so workers never outlive a main process that failed to stop them.
    try:
        os.killpg(server.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    server.wait(timeout=30)


def _wait_for(condition: object, timeout: float = 60) -> object:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.1)
    return condition()


def _answering_files(port_dir: Path, count: int) -> list[str]:
    """The names of the socket files in ``port_dir`` once there are ``count`` and each accepts a connection."""

    def ready() -> list[str] | None:
        files = [name for name in _socket_files(port_dir) if not _refuses(port_dir / name)]
        return files if len(files) == count else None

    return _wait_for(ready) or []


@linux_only
@pytest.mark.parametrize("reuse_port", [False, True])
def test_each_worker_of_a_multi_worker_server_serves_its_own_file(
    tmp_path: Path, run_dir: Path, reuse_port: bool
) -> None:
    port = _free_port()
    port_dir = run_dir / str(port)
    server = _start_server(tmp_path, run_dir, port, workers=3, reuse_port=reuse_port)
    try:
        files = _answering_files(port_dir, 3)
        assert len(files) == 3, _socket_files(port_dir)
        pids = [int(name.removesuffix(".sock")) for name in files]
        # The main process only starts the workers: it has no file.
        assert server.pid not in pids
        for name, pid in zip(files, pids):
            assert _get(_UnixHTTPConnection(str(port_dir / name)))["pid"] == pid
            assert _mode(port_dir / name) == 0o600
        assert _mode(port_dir) == 0o700
        # The TCP port is served by the same workers.
        assert {_get(http.client.HTTPConnection("127.0.0.1", port, timeout=5))["pid"] for _ in range(40)} <= set(pids)

        # A worker that Uvicorn starts again binds a new file and clears nothing else.
        killed = pids[0]
        os.kill(killed, signal.SIGKILL)
        replacement = _wait_for(lambda: [name for name in _socket_files(port_dir) if name not in files])
        assert replacement, _socket_files(port_dir)
        assert (port_dir / f"{killed}.sock").exists() and _refuses(port_dir / f"{killed}.sock")
        assert _wait_for(lambda: not _refuses(port_dir / replacement[0]))
        new_pid = int(replacement[0].removesuffix(".sock"))
        assert _get(_UnixHTTPConnection(str(port_dir / replacement[0])))["pid"] == new_pid

        # Workers that shut down remove their files; the killed worker's stays until the next start.
        server.terminate()
        assert server.wait(timeout=30) == 0
        assert _socket_files(port_dir) == [f"{killed}.sock"]
    finally:
        _stop_server(server)


@linux_only
def test_the_next_start_on_a_port_removes_the_files_killed_workers_left(tmp_path: Path, run_dir: Path) -> None:
    port = _free_port()
    port_dir = run_dir / str(port)
    first = _start_server(tmp_path, run_dir, port, workers=2)
    try:
        left = _answering_files(port_dir, 2)
        assert len(left) == 2
    finally:
        _stop_server(first)
    assert _socket_files(port_dir) == left and all(_refuses(port_dir / name) for name in left)

    second = _start_server(tmp_path, run_dir, port, workers=1)
    try:
        assert _answering_files(port_dir, 1) == [f"{second.pid}.sock"]
        assert _socket_files(port_dir) == [f"{second.pid}.sock"]
    finally:
        _stop_server(second)


@linux_only
@pytest.mark.parametrize("workers", [1, 2])
def test_a_second_server_for_a_port_on_another_address_exits_and_names_the_locked_directory(
    tmp_path: Path, run_dir: Path, workers: int
) -> None:
    port = _free_port()
    port_dir = run_dir / str(port)
    first = _start_server(tmp_path, run_dir, port, workers=workers)
    try:
        files = _answering_files(port_dir, workers)
        assert len(files) == workers

        second = _start_server(tmp_path, run_dir, port, workers=2, host="127.0.0.2")
        try:
            _, stderr = second.communicate(timeout=60)
        finally:
            _stop_server(second)

        assert second.returncode == unix_socket_listener.STARTUP_FAILURE
        assert f"the port directory {port_dir} is locked" in stderr
        # The first server's files were not removed and still answer.
        assert _socket_files(port_dir) == files
        for name in files:
            assert _get(_UnixHTTPConnection(str(port_dir / name)))["pid"] == int(name.removesuffix(".sock"))
    finally:
        _stop_server(first)


@linux_only
def test_workers_that_outlived_their_main_process_fail_the_next_start_by_file_name(
    tmp_path: Path, run_dir: Path
) -> None:
    port = _free_port()
    port_dir = run_dir / str(port)
    first = _start_server(tmp_path, run_dir, port, workers=2)
    try:
        files = _answering_files(port_dir, 2)
        assert len(files) == 2

        # Only the main process: the kernel releases its lock, and its workers keep serving.
        os.kill(first.pid, signal.SIGKILL)
        first.wait(timeout=30)
        assert not _locked(port_dir)

        # The port is still taken on the first address; on another address of the node the TCP bind succeeds.
        second = _start_server(tmp_path, run_dir, port, workers=2, host="127.0.0.2")
        try:
            _, stderr = second.communicate(timeout=60)
        finally:
            _stop_server(second)

        assert second.returncode == unix_socket_listener.STARTUP_FAILURE
        assert f"{port_dir / files[0]} accepts connections" in stderr
        assert _socket_files(port_dir) == files
        for name in files:
            assert _get(_UnixHTTPConnection(str(port_dir / name)))["pid"] == int(name.removesuffix(".sock"))
    finally:
        try:
            os.killpg(first.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
