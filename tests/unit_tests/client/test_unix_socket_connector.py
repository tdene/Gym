# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import errno
import inspect
import io
import itertools
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path

import pytest
import uvicorn
from aiohttp import (
    ClientConnectionError,
    ClientConnectorError,
    ClientError,
    ClientOSError,
    ClientSession,
    ClientTimeout,
    ConnectionTimeoutError,
    TCPConnector,
)

import nemo_gym.client.unix_socket_connector as unix_socket_connector
from nemo_gym.client.http_client import ConnectionRetryWindow, is_unsent_connection_failure, request
from nemo_gym.client.openai_client import NeMoGymAsyncOpenAI
from nemo_gym.client.unix_socket_connector import (
    UnixSocketTCPConnector,
    connect_to_port_socket,
    is_this_nodes_address,
)
from nemo_gym.server_runtime.unix_socket_listener import UnixSocketServer


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="relies on how Linux queues Unix socket connections")


@pytest.fixture
def run_dir() -> Iterator[Path]:
    """A run's directory under /tmp: AF_UNIX paths are limited to about 100 bytes, and pytest's can be longer."""
    path = Path(tempfile.mkdtemp(prefix="ngus-", dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def first_turns(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Each test starts as a process that has not connected yet and has not read the node's settings."""
    monkeypatch.setattr(unix_socket_connector, "_turns", defaultdict(lambda: itertools.count(os.getpid())))
    reading = unix_socket_connector._any_address_binds
    reading.cache_clear()
    yield
    reading.cache_clear()


def _listen(path: Path, backlog: int = 64) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(path))
    sock.listen(backlog)
    return sock


def _stale_socket_file(path: Path) -> None:
    """A socket file whose listener is gone: bound, then closed without unlinking."""
    with socket.socket(socket.AF_UNIX) as gone:
        gone.bind(str(path))


def _fill_accept_queue(path: Path) -> list[socket.socket]:
    """Connections nobody accepts, until the listener at ``path`` takes no more."""
    held = []
    while True:
        client = socket.socket(socket.AF_UNIX)
        client.setblocking(False)
        try:
            client.connect(str(path))
        except BlockingIOError:
            client.close()
            return held
        held.append(client)


def _full_file(path: Path) -> list[socket.socket]:
    """A socket file whose listener's accept queue is full: the listener, and the connections that fill it."""
    listener = _listen(path, backlog=0)
    return [listener, *_fill_accept_queue(path)]


def _accept_all(listener: socket.socket) -> int:
    """Accept and close every connection that waits in ``listener``'s queue; how many there were."""
    listener.setblocking(False)
    count = 0
    while True:
        try:
            listener.accept()[0].close()
        except BlockingIOError:
            return count
        count += 1


def _connected_to(sock: socket.socket) -> str:
    try:
        return os.path.basename(sock.getpeername())
    finally:
        sock.close()


def _taken(port_dir: Path, turns: range, listeners: list[socket.socket]) -> dict[str, int]:
    """How many of ``turns`` connected to each file. Nobody accepts here, so the queues are emptied in between."""
    counts: dict[str, int] = {}
    for turn in turns:
        name = _connected_to(connect_to_port_socket(str(port_dir), turn))
        counts[name] = counts.get(name, 0) + 1
        for listener in listeners:
            _accept_all(listener)
    return counts


# --- which addresses are this node's


@pytest.mark.parametrize("any_address_binds", [False, True])
@pytest.mark.parametrize("address", ["127.0.0.1", "127.44.55.66", "::1"])
def test_a_loopback_address_is_this_nodes(
    address: str, any_address_binds: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def bind(*args: object, **kwargs: object) -> None:
        pytest.fail("a loopback address needs no bind to be known as this node's")

    monkeypatch.setattr(unix_socket_connector.socket, "socket", bind)
    monkeypatch.setattr(unix_socket_connector, "_any_address_binds", lambda version: any_address_binds)

    assert is_this_nodes_address(address)


class _Bindable:
    """Stands in for a socket: binds what ``bindable`` holds and refuses anything else, as a node does."""

    bindable: set[str] = set()
    bound: list[tuple] = []

    def __init__(self, family: int, kind: int) -> None:
        self.family = family

    def __enter__(self) -> "_Bindable":
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def bind(self, address: tuple) -> None:
        self.bound.append((self.family, address))
        if address[0] not in self.bindable:
            raise OSError(errno.EADDRNOTAVAIL, "Cannot assign requested address")


@pytest.mark.parametrize(("address", "family"), [("10.20.30.40", socket.AF_INET), ("2001:db8::7", socket.AF_INET6)])
def test_an_address_is_this_nodes_exactly_when_a_socket_can_be_bound_to_it(
    address: str, family: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_Bindable, "bound", [])
    monkeypatch.setattr(unix_socket_connector.socket, "socket", _Bindable)
    monkeypatch.setattr(unix_socket_connector, "_any_address_binds", lambda version: False)

    monkeypatch.setattr(_Bindable, "bindable", {address})
    assert is_this_nodes_address(address)
    monkeypatch.setattr(_Bindable, "bindable", set())
    assert not is_this_nodes_address(address)

    # Bound to any port, in the address's own family.
    assert _Bindable.bound == [(family, (address, 0))] * 2


@pytest.mark.parametrize(("address", "version"), [("10.20.30.40", 4), ("2001:db8::7", 6)])
def test_where_a_socket_binds_to_any_address_only_a_loopback_address_is_this_nodes(
    address: str, version: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []

    def any_address_binds(ip_version: int) -> bool:
        asked.append(ip_version)
        return True

    monkeypatch.setattr(unix_socket_connector, "_any_address_binds", any_address_binds)
    monkeypatch.setattr(_Bindable, "bound", [])
    monkeypatch.setattr(_Bindable, "bindable", {address})
    monkeypatch.setattr(unix_socket_connector.socket, "socket", _Bindable)

    # A bind would succeed there, as it does for another node's address: so none is tried, and the host of
    # such an address is dialled over TCP.
    assert not is_this_nodes_address(address)
    assert _Bindable.bound == []
    # The setting of the address's own IP version decides.
    assert asked == [version]


def test_an_ipv4_mapped_address_is_taken_by_its_ipv4_part(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []
    binds_any = {4: False, 6: False}

    def any_address_binds(ip_version: int) -> bool:
        asked.append(ip_version)
        return binds_any[ip_version]

    monkeypatch.setattr(unix_socket_connector, "_any_address_binds", any_address_binds)
    monkeypatch.setattr(_Bindable, "bound", [])
    monkeypatch.setattr(_Bindable, "bindable", {"10.20.30.40"})
    monkeypatch.setattr(unix_socket_connector.socket, "socket", _Bindable)

    # As the kernel takes it: bound in the IPv4 family, under the IPv4 setting.
    assert is_this_nodes_address("::ffff:10.20.30.40")
    assert not is_this_nodes_address("::ffff:10.20.30.41")
    assert _Bindable.bound == [(socket.AF_INET, ("10.20.30.40", 0)), (socket.AF_INET, ("10.20.30.41", 0))]
    assert asked == [4, 4]
    assert is_this_nodes_address("::ffff:127.0.0.1")

    # Where the node binds any IPv4 address, a mapped one says nothing either, whatever the IPv6 setting.
    binds_any[4] = True
    monkeypatch.setattr(_Bindable, "bound", [])
    assert not is_this_nodes_address("::ffff:10.20.30.40")
    assert _Bindable.bound == []
    assert is_this_nodes_address("::ffff:127.0.0.1")


def test_whether_a_socket_binds_to_any_address_is_read_once_per_process_and_is_off_when_it_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = {"/proc/sys/net/ipv4/ip_nonlocal_bind": "1\n", "/proc/sys/net/ipv6/ip_nonlocal_bind": "0\n"}
    read = []

    def open_setting(path: str, **kwargs: object) -> io.StringIO:
        read.append(path)
        if path not in settings:
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", path)
        return io.StringIO(settings[path])

    # The module's own name for open(), so that only its reading of the setting is stood in.
    monkeypatch.setattr(unix_socket_connector, "open", open_setting, raising=False)
    any_address_binds = unix_socket_connector._any_address_binds

    assert [any_address_binds(4), any_address_binds(6), any_address_binds(4), any_address_binds(6)] == [
        True,
        False,
        True,
        False,
    ]
    assert read == ["/proc/sys/net/ipv4/ip_nonlocal_bind", "/proc/sys/net/ipv6/ip_nonlocal_bind"]

    # A system without the setting.
    any_address_binds.cache_clear()
    settings.clear()
    assert not any_address_binds(4)
    assert not any_address_binds(6)


@pytest.mark.parametrize("address", ["192.0.2.1", "2001:db8::7"])
def test_an_address_no_node_has_is_not_this_nodes(address: str) -> None:
    # Nothing stood in. These addresses are set aside for documentation, so no node has them: a real bind to one
    # fails, and where a socket binds to any address the node's setting says so.
    assert not is_this_nodes_address(address)


def test_what_is_no_address_is_not_this_nodes() -> None:
    assert not is_this_nodes_address("gym-node-17")


# --- one round over the files of a port directory


def test_new_connections_take_the_sorted_files_in_turn(run_dir: Path) -> None:
    names = ["100.sock", "20.sock", "300.sock"]
    listeners = [_listen(run_dir / name) for name in names]
    (run_dir / "notes.txt").write_text("not a socket file")
    try:
        taken = [_connected_to(connect_to_port_socket(str(run_dir), turn)) for turn in range(7)]
    finally:
        for listener in listeners:
            listener.close()

    # Sorted as names, so "20.sock" is not first; turn modulo the count picks the file.
    assert taken == [names[turn % 3] for turn in range(7)]


def test_a_process_starts_at_its_process_id_modulo_the_count(run_dir: Path) -> None:
    port_dir = str(run_dir)

    assert next(unix_socket_connector._turns[port_dir]) == os.getpid()
    assert next(unix_socket_connector._turns[port_dir]) == os.getpid() + 1
    # Each port directory has its own turns.
    assert next(unix_socket_connector._turns[port_dir + "/other"]) == os.getpid()


def test_the_socket_handed_back_is_connected_and_does_not_block(run_dir: Path) -> None:
    with _listen(run_dir / "1.sock"):
        sock = connect_to_port_socket(str(run_dir), 0)
        try:
            assert not sock.getblocking()
            assert sock.getpeername() == str(run_dir / "1.sock")
        finally:
            sock.close()


def test_the_directory_is_listed_at_each_connection(run_dir: Path) -> None:
    with _listen(run_dir / "1.sock"):
        assert _connected_to(connect_to_port_socket(str(run_dir), 1)) == "1.sock"
        # A worker that started later.
        with _listen(run_dir / "2.sock"):
            assert _connected_to(connect_to_port_socket(str(run_dir), 1)) == "2.sock"


def test_a_file_that_refuses_is_passed_over_and_its_turns_go_evenly_to_the_others(run_dir: Path) -> None:
    listeners = [_listen(run_dir / name) for name in ("1.sock", "3.sock", "4.sock")]
    _stale_socket_file(run_dir / "2.sock")
    try:
        counts = _taken(run_dir, range(120), listeners)
    finally:
        for listener in listeners:
            listener.close()

    assert counts == {"1.sock": 40, "3.sock": 40, "4.sock": 40}
    # A caller removes nothing: the directory belongs to the server.
    assert (run_dir / "2.sock").exists()


def test_after_a_refusal_the_directory_is_listed_again(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _stale_socket_file(run_dir / "1.sock")
    listdir = os.listdir
    listings: list[list[str]] = []
    started_meanwhile: list[socket.socket] = []

    def listed(path: str) -> list[str]:
        names = listdir(path)
        listings.append(sorted(names))
        if len(listings) == 1:
            # A worker binds and listens right after this caller's first listing.
            started_meanwhile.append(_listen(run_dir / "2.sock"))
        return names

    monkeypatch.setattr(unix_socket_connector.os, "listdir", listed)
    try:
        assert _connected_to(connect_to_port_socket(str(run_dir), 0)) == "2.sock"
    finally:
        for listener in started_meanwhile:
            listener.close()

    assert listings == [["1.sock"], ["1.sock", "2.sock"]]


@linux_only
def test_a_file_whose_accept_queue_is_full_is_passed_over_at_once_and_its_turns_go_evenly_to_the_others(
    run_dir: Path,
) -> None:
    listeners = [_listen(run_dir / name) for name in ("1.sock", "3.sock", "4.sock")]
    full = _full_file(run_dir / "2.sock")
    started = time.monotonic()
    try:
        counts = _taken(run_dir, range(120), listeners)
    finally:
        for sock in listeners + full:
            sock.close()

    assert counts == {"1.sock": 40, "3.sock": 40, "4.sock": 40}
    # No turn waited for the full file, whose listener never accepted.
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("left_out", ["refuses", pytest.param("is full", marks=linux_only)])
def test_the_turns_of_two_files_that_are_left_out_go_evenly_to_the_others(run_dir: Path, left_out: str) -> None:
    listeners, others = [], []
    for name in ("a.sock", "b.sock", "c.sock", "d.sock", "e.sock", "f.sock"):
        if name not in ("a.sock", "c.sock"):
            listeners.append(_listen(run_dir / name))
        elif left_out == "refuses":
            _stale_socket_file(run_dir / name)
        else:
            others += _full_file(run_dir / name)
    try:
        # A turn picks among six files, the rest of it among the five left, and the rest of that among four:
        # one whole cycle.
        counts = _taken(run_dir, range(6 * 5 * 4), listeners)
    finally:
        for sock in listeners + others:
            sock.close()

    # Not all to the neighbour of a file that is left out, and not more to some than to others.
    assert counts == {"b.sock": 30, "d.sock": 30, "e.sock": 30, "f.sock": 30}


def test_when_every_file_refuses_or_there_is_none_the_connection_is_refused(run_dir: Path) -> None:
    empty = run_dir / "empty"
    empty.mkdir()
    only_stale = run_dir / "stale"
    only_stale.mkdir()
    _stale_socket_file(only_stale / "1.sock")
    _stale_socket_file(only_stale / "2.sock")

    for port_dir in (empty, only_stale, run_dir / "removed-meanwhile"):
        with pytest.raises(ConnectionRefusedError) as refusal:
            connect_to_port_socket(str(port_dir), 0)
        assert refusal.value.errno == errno.ECONNREFUSED
        assert str(port_dir) in refusal.value.strerror


@linux_only
def test_when_no_file_connects_and_the_accept_queue_of_one_is_full_the_round_answers_none_and_leaves_no_socket(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full = _full_file(run_dir / "1.sock") + _full_file(run_dir / "3.sock")
    _stale_socket_file(run_dir / "2.sock")
    made: list[socket.socket] = []

    class Recorded(socket.socket):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(unix_socket_connector.socket, "socket", Recorded)
    try:
        # Not refused: a listener is there, and the caller waits for it. Answered at once, whatever the turn.
        answers = [connect_to_port_socket(str(run_dir), turn) for turn in range(6)]
    finally:
        for sock in full:
            sock.close()

    assert answers == [None] * 6
    # Each round tried the three files, and closed every socket it made.
    assert len(made) == 6 * 3
    assert all(sock.fileno() == -1 for sock in made)


def test_a_connect_reported_as_interrupted_is_tried_again_with_a_new_socket(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[socket.socket] = []

    class InterruptedTwice(socket.socket):
        def connect(self, address: str) -> None:
            made.append(self)
            if len(made) <= 2:
                raise InterruptedError(errno.EINTR, "Interrupted system call")
            super().connect(address)

    with _listen(run_dir / "1.sock"), _listen(run_dir / "2.sock"):
        monkeypatch.setattr(unix_socket_connector.socket, "socket", InterruptedTwice)
        sock = connect_to_port_socket(str(run_dir), 1)
        try:
            # Taken for neither connected nor refused nor full: the same file again, each time with a new socket.
            assert sock is made[2]
            assert sock.getpeername() == str(run_dir / "2.sock")
            assert [interrupted.fileno() for interrupted in made[:2]] == [-1, -1]
        finally:
            sock.close()


def test_an_exception_a_signal_handler_raises_during_a_connect_leaves_no_socket(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Stopped(BaseException):
        """What a signal handler of the process raises, as the default one of SIGINT does."""

    made: list[socket.socket] = []

    class StoppedInConnect(socket.socket):
        def connect(self, address: str) -> None:
            made.append(self)
            raise Stopped()

    with _listen(run_dir / "1.sock"):
        monkeypatch.setattr(unix_socket_connector.socket, "socket", StoppedInConnect)
        with pytest.raises(Stopped):
            connect_to_port_socket(str(run_dir), 0)

    assert [sock.fileno() for sock in made] == [-1]


# --- the connector


class _Listener:
    """A keep-alive HTTP/1.1 server that answers each request with its name and records what reached it."""

    def __init__(self, name: str) -> None:
        self.name = name
        # The TCP port the listener stands for: its own, or the one whose directory holds its file.
        self.port = 0
        self.connections = 0
        self.heads: list[bytes] = []
        self.answering = asyncio.Event()
        self.answering.set()

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        try:
            while True:
                try:
                    self.heads.append(await reader.readuntil(b"\r\n\r\n"))
                except (asyncio.IncompleteReadError, ConnectionError):
                    return
                await self.answering.wait()
                body = self.name.encode()
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
                await writer.drain()
        finally:
            writer.close()


Listen = Callable[..., Awaitable[_Listener]]


@pytest.fixture
async def listen(run_dir: Path) -> AsyncIterator[Listen]:
    """Start listeners: ``listen("tcp")`` on a free TCP port of 127.0.0.1, ``listen("1.sock", port=P)`` on that
    file of port P's directory, which is made when it is missing."""
    servers: list[asyncio.Server] = []

    async def start(name: str, *, port: int | None = None) -> _Listener:
        listener = _Listener(name)
        if port is None:
            server = await asyncio.start_server(listener.handle, "127.0.0.1", 0)
            listener.port = server.sockets[0].getsockname()[1]
        else:
            (run_dir / str(port)).mkdir(exist_ok=True)
            server = await asyncio.start_unix_server(listener.handle, path=str(run_dir / str(port) / name))
            listener.port = port
        servers.append(server)
        return listener

    yield start
    for server in servers:
        server.close()
        server.close_clients()
        await server.wait_closed()


def _connector(run_dir: Path, **kwargs: object) -> UnixSocketTCPConnector:
    kwargs.setdefault("sock_connect_timeout", 5.0)
    return UnixSocketTCPConnector(unix_socket_dir=str(run_dir), **kwargs)


class _Rounds:
    """The rounds a connector went over port directories, and every socket it made in them."""

    def __init__(self) -> None:
        self.port_dirs: list[str] = []
        self.sockets: list[socket.socket] = []


@pytest.fixture
def rounds(monkeypatch: pytest.MonkeyPatch) -> _Rounds:
    recorded = _Rounds()
    plain_socket = socket.socket
    go_round = unix_socket_connector.connect_to_port_socket

    class Recorded(plain_socket):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            recorded.sockets.append(self)

    def recorded_round(port_dir: str, turn: int) -> socket.socket | None:
        recorded.port_dirs.append(port_dir)
        # A round never awaits, so nothing but the round makes a socket while the class is stood in.
        socket.socket = Recorded
        try:
            return go_round(port_dir, turn)
        finally:
            socket.socket = plain_socket

    monkeypatch.setattr(unix_socket_connector, "connect_to_port_socket", recorded_round)
    return recorded


async def _answers(session: ClientSession, url: str, **kwargs: object) -> str:
    async with session.get(url, **kwargs) as response:
        return await response.text()


async def test_a_request_to_a_server_of_this_node_goes_through_its_socket_file(run_dir: Path, listen: Listen) -> None:
    tcp = await listen("tcp")
    unix = await listen("1.sock", port=tcp.port)
    factory_calls = []

    def socket_factory(addr_info: tuple) -> socket.socket:
        factory_calls.append(addr_info)
        return socket.socket(family=addr_info[0], type=addr_info[1], proto=addr_info[2])

    async with ClientSession(connector=_connector(run_dir, socket_factory=socket_factory)) as session:
        answer = await _answers(session, f"http://127.0.0.1:{tcp.port}/v1/responses?x=1")

    assert answer == "1.sock"
    assert tcp.connections == 0
    # Everything above the connection is as over TCP: the request line and the Host header.
    assert unix.heads[0].startswith(b"GET /v1/responses?x=1 HTTP/1.1\r\n")
    assert f"Host: 127.0.0.1:{tcp.port}\r\n".encode() in unix.heads[0]
    # The socket factory sets TCP keepalive and loopback source addresses: not for a Unix connection.
    assert factory_calls == []


async def test_the_client_finds_the_socket_file_a_gym_server_listens_on(run_dir: Path) -> None:
    async def app(scope: dict, receive: object, send: object) -> None:
        # uvicorn gives a connection on a socket file no peer address.
        body = b"socket file" if scope["client"] is None else b"tcp"
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": body})

    config = uvicorn.Config(app, host="127.0.0.1", port=0, lifespan="off", log_config=None)
    config.load()
    server = UnixSocketServer(config=config, unix_socket_dir=str(run_dir))
    server.lifespan = config.lifespan_class(config)
    await server.startup()
    try:
        port = server.servers[0].sockets[0].getsockname()[1]
        async with ClientSession(connector=_connector(run_dir)) as session:
            assert await _answers(session, f"http://127.0.0.1:{port}/") == "socket file"
        # Without the directory's name the same server is reached over TCP.
        async with ClientSession(connector=_connector(run_dir / "another-run")) as session:
            assert await _answers(session, f"http://127.0.0.1:{port}/") == "tcp"
    finally:
        await server.shutdown()


async def test_a_port_without_a_directory_is_dialled_over_tcp_as_before(run_dir: Path, listen: Listen) -> None:
    tcp = await listen("tcp")
    other = await listen("tcp")
    await listen("1.sock", port=other.port)

    async with ClientSession(connector=_connector(run_dir)) as session:
        assert await _answers(session, f"http://127.0.0.1:{tcp.port}/") == "tcp"

    assert tcp.connections == 1


async def test_a_port_directory_means_socket_files_only_with_no_fall_back_to_tcp(
    run_dir: Path, listen: Listen
) -> None:
    tcp = await listen("tcp")
    port_dir = run_dir / str(tcp.port)
    port_dir.mkdir()

    async with ClientSession(connector=_connector(run_dir)) as session:
        # A directory with no file yet: a listener that is still starting.
        with pytest.raises(ClientConnectorError) as no_file:
            await session.get(f"http://127.0.0.1:{tcp.port}/")
        _stale_socket_file(port_dir / "1.sock")
        with pytest.raises(ClientConnectorError) as only_refusing:
            await session.get(f"http://127.0.0.1:{tcp.port}/")

    assert tcp.connections == 0
    for refusal in (no_file, only_refusing):
        assert refusal.value.errno == errno.ECONNREFUSED
        assert str(refusal.value).startswith(f"Cannot connect to host 127.0.0.1:{tcp.port} ssl:default [")
        assert str(port_dir) in str(refusal.value)


async def test_refused_socket_files_raise_what_a_refused_tcp_connection_raises(run_dir: Path, listen: Listen) -> None:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        refused_port = free.getsockname()[1]
    tcp = await listen("tcp")
    (run_dir / str(tcp.port)).mkdir()

    async with ClientSession(connector=_connector(run_dir)) as session:
        with pytest.raises(ClientError) as over_tcp:
            await session.get(f"http://127.0.0.1:{refused_port}/")
        with pytest.raises(ClientError) as over_unix:
            await session.get(f"http://127.0.0.1:{tcp.port}/")

    assert type(over_unix.value) is type(over_tcp.value) is ClientConnectorError
    assert over_unix.value.errno == over_tcp.value.errno == errno.ECONNREFUSED
    assert isinstance(over_unix.value, ClientOSError)
    # So the request was never sent, and callers resend it as they resend one refused over TCP.
    assert is_unsent_connection_failure(over_unix.value)


async def test_gyms_retries_treat_refused_socket_files_like_a_refused_port(
    run_dir: Path, listen: Listen, monkeypatch: pytest.MonkeyPatch
) -> None:
    tcp = await listen("tcp")
    (run_dir / str(tcp.port)).mkdir()
    attempts = []
    create_connection = UnixSocketTCPConnector._create_connection

    async def counted(self: UnixSocketTCPConnector, *args: object) -> object:
        attempts.append(time.monotonic())
        return await create_connection(self, *args)

    monkeypatch.setattr(UnixSocketTCPConnector, "_create_connection", counted)
    async with ClientSession(connector=_connector(run_dir)) as session:
        monkeypatch.setattr("nemo_gym.client.http_client.get_global_aiohttp_client", lambda: session)
        with pytest.raises(ClientConnectorError):
            await request(
                "POST", f"http://127.0.0.1:{tcp.port}/run", _connection_retry_window=ConnectionRetryWindow(1.0)
            )

    # Resent every half second until the window closes, never over TCP.
    assert 2 <= len(attempts) <= 4
    assert tcp.connections == 0


async def test_a_model_client_reaches_an_inference_server_that_offers_socket_files(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Not a Gym server: it names its files as it likes, and here nothing listens for its port on TCP at all.
    (run_dir / "8294").mkdir()
    request_lines = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        await reader.readexactly(int(head.lower().split(b"content-length: ")[1].split(b"\r\n")[0]))
        request_lines.append(head.split(b"\r\n")[0])
        body = b'{"id": "chatcmpl-1", "choices": []}'
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s"
            % (len(body), body)
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_unix_server(handle, path=str(run_dir / "8294" / "replica-0.sock"))
    try:
        async with ClientSession(connector=_connector(run_dir)) as session:
            monkeypatch.setattr("nemo_gym.client.http_client.get_global_aiohttp_client", lambda: session)
            model = NeMoGymAsyncOpenAI(base_url="http://127.0.0.1:8294/v1", api_key="none")
            answer = await model.create_chat_completion(model="m", messages=[{"role": "user", "content": "hi"}])
    finally:
        server.close()

    assert answer["id"] == "chatcmpl-1"
    assert request_lines == [b"POST /v1/chat/completions HTTP/1.1"]


async def test_a_host_that_is_not_this_nodes_is_dialled_over_tcp_and_the_answer_is_kept(
    run_dir: Path, listen: Listen, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A Gym on another node listens on the same port, and this node has a directory for that port.
    tcp = await listen("tcp")
    unix = await listen("1.sock", port=tcp.port)
    tested = []

    def on_another_node(address: str) -> bool:
        tested.append(address)
        return False

    monkeypatch.setattr(unix_socket_connector, "is_this_nodes_address", on_another_node)
    async with ClientSession(connector=_connector(run_dir, force_close=True)) as session:
        answers = [await _answers(session, f"http://127.0.0.1:{tcp.port}/") for _ in range(3)]

    assert answers == ["tcp"] * 3
    assert unix.connections == 0
    assert tested == ["127.0.0.1"]


@pytest.mark.parametrize(
    ("addresses", "answer"), [(["127.0.0.1", "127.0.0.2"], "1.sock"), (["127.0.0.1", "192.0.2.1"], "tcp")]
)
async def test_a_host_is_this_nodes_only_when_every_address_it_resolves_to_is(
    run_dir: Path, listen: Listen, monkeypatch: pytest.MonkeyPatch, addresses: list[str], answer: str
) -> None:
    tcp = await listen("tcp")
    await listen("1.sock", port=tcp.port)

    async def resolve(self: TCPConnector, host: str, port: int, traces: object = None) -> list[dict]:
        assert host == "gym-node"
        return [
            {"hostname": host, "host": address, "port": port, "family": socket.AF_INET, "proto": 0, "flags": 0}
            for address in addresses
        ]

    monkeypatch.setattr(TCPConnector, "_resolve_host", resolve)
    monkeypatch.setattr(unix_socket_connector, "is_this_nodes_address", lambda address: address.startswith("127."))
    async with ClientSession(connector=_connector(run_dir)) as session:
        assert await _answers(session, f"http://gym-node:{tcp.port}/") == answer


async def test_new_connections_go_round_the_socket_files_starting_at_the_process_id(
    run_dir: Path, listen: Listen
) -> None:
    tcp = await listen("tcp")
    names = ["11.sock", "22.sock", "33.sock"]
    for name in names:
        await listen(name, port=tcp.port)

    async with ClientSession(connector=_connector(run_dir, force_close=True)) as session:
        answers = [await _answers(session, f"http://127.0.0.1:{tcp.port}/") for _ in range(7)]

    assert answers == [names[(os.getpid() + turn) % 3] for turn in range(7)]


async def test_a_pooled_connection_stays_on_its_worker_and_the_limit_per_host_holds(
    run_dir: Path, listen: Listen
) -> None:
    tcp = await listen("tcp")
    listeners = [await listen(name, port=tcp.port) for name in ("1.sock", "2.sock")]
    url = f"http://127.0.0.1:{tcp.port}/"

    async with ClientSession(connector=_connector(run_dir, limit=10, limit_per_host=1)) as session:
        first = await _answers(session, url)
        # Keep-alive: the next requests reuse the one connection, so they reach the same worker.
        assert [await _answers(session, url) for _ in range(3)] == [first] * 3

        for listener in listeners:
            listener.answering.clear()
        held = [asyncio.ensure_future(_answers(session, url)) for _ in range(3)]
        await asyncio.sleep(0.3)
        # One connection per host: the other two requests wait for it instead of opening their own.
        connections_while_held = sum(listener.connections for listener in listeners)
        for listener in listeners:
            listener.answering.set()
        assert await asyncio.gather(*held) == [first] * 3

    assert connections_while_held == 1


async def test_a_request_over_tls_is_connected_over_tcp(run_dir: Path, listen: Listen) -> None:
    tcp = await listen("tcp")
    unix = await listen("1.sock", port=tcp.port)

    async with ClientSession(connector=_connector(run_dir)) as session:
        with pytest.raises((ClientError, TimeoutError)):
            await session.get(f"https://127.0.0.1:{tcp.port}/", ssl=False, timeout=ClientTimeout(total=1))

    # The TLS handshake went to the TCP listener, which does not speak TLS and never answers it.
    assert tcp.connections == 1
    assert unix.connections == 0


async def test_a_request_through_a_proxy_is_connected_over_tcp(run_dir: Path, listen: Listen) -> None:
    tcp = await listen("tcp")
    unix = await listen("1.sock", port=tcp.port)
    proxy = await listen("proxy")
    proxy_unix = await listen("1.sock", port=proxy.port)

    async with ClientSession(connector=_connector(run_dir)) as session:
        answer = await _answers(session, f"http://127.0.0.1:{tcp.port}/work", proxy=f"http://127.0.0.1:{proxy.port}")

    # The proxy got the request over TCP, in the form a proxy is sent. No socket file was used: not the
    # server's, although its port has a directory, and not one of the proxy's own port.
    assert answer == "proxy"
    assert proxy.connections == 1
    assert proxy.heads[0].startswith(f"GET http://127.0.0.1:{tcp.port}/work HTTP/1.1\r\n".encode())
    assert (tcp.connections, unix.connections, proxy_unix.connections) == (0, 0, 0)


async def test_the_connector_connects_by_itself_on_the_event_loop_and_gives_the_loop_a_connected_socket(
    run_dir: Path, listen: Listen, monkeypatch: pytest.MonkeyPatch
) -> None:
    tcp = await listen("tcp")
    await listen("1.sock", port=tcp.port)
    loop = asyncio.get_running_loop()
    create_unix_connection = loop.create_unix_connection
    given: list[tuple] = []

    async def record(protocol_factory: object, path: str | None = None, **kwargs: object) -> object:
        sock = kwargs["sock"]
        given.append((path, sock.getpeername(), sock.getblocking()))
        return await create_unix_connection(protocol_factory, path, **kwargs)

    monkeypatch.setattr(loop, "create_unix_connection", record)

    def executor(*args: object) -> None:
        pytest.fail("the connect was handed to an executor")

    monkeypatch.setattr(loop, "run_in_executor", executor)
    go_round = unix_socket_connector.connect_to_port_socket
    on_the_loop = []

    def recorded_round(port_dir: str, turn: int) -> socket.socket | None:
        # Raises off the event loop's thread.
        on_the_loop.append(asyncio.get_running_loop() is loop)
        return go_round(port_dir, turn)

    monkeypatch.setattr(unix_socket_connector, "connect_to_port_socket", recorded_round)
    threads = threading.active_count()

    async with ClientSession(connector=_connector(run_dir)) as session:
        assert await _answers(session, f"http://127.0.0.1:{tcp.port}/") == "1.sock"

    assert on_the_loop == [True]
    # The loop got the connected socket and never the path: given a path, it takes a full accept queue's "try
    # again" for connected.
    assert given == [(None, str(run_dir / str(tcp.port) / "1.sock"), False)]
    assert threading.active_count() == threads


def _serve_one_reply(listener: socket.socket) -> None:
    """Accept one connection and answer its request: what a listener does once it gets to its accept queue."""
    connection, _ = listener.accept()
    with connection:
        head = b""
        while not head.endswith(b"\r\n\r\n"):
            head += connection.recv(4096)
        connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nlate")


@linux_only
async def test_a_file_whose_accept_queue_is_full_sends_a_new_connection_to_another_file_without_a_wait(
    run_dir: Path, listen: Listen, rounds: _Rounds
) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    full = _full_file(port_dir / "1.sock")
    await listen("2.sock", port=8610)
    try:
        async with ClientSession(connector=_connector(run_dir, force_close=True)) as session:
            answers = [await _answers(session, "http://127.0.0.1:8610/") for _ in range(4)]
    finally:
        for sock in full:
            sock.close()

    assert answers == ["2.sock"] * 4
    # One round each: none of the four connections waited and went round again.
    assert rounds.port_dirs == [str(port_dir)] * 4


@linux_only
async def test_a_request_waits_while_every_accept_queue_is_full_and_succeeds_once_a_listener_accepts(
    run_dir: Path, rounds: _Rounds
) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    path = port_dir / "1.sock"
    with _listen(path, backlog=0) as listener:
        held = _fill_accept_queue(path)
        try:
            async with ClientSession(connector=_connector(run_dir)) as session:
                answering = asyncio.ensure_future(_answers(session, "http://127.0.0.1:8610/"))
                await asyncio.sleep(0.3)
                # Neither failed nor taken for connected, which would have failed at the first write.
                assert not answering.done()
                went_round = len(rounds.port_dirs)
                # The listener makes room, then gets to the connection that arrives.
                listener.accept()[0].close()
                await asyncio.to_thread(_serve_one_reply, listener)
                assert await answering == "late"
        finally:
            for client in held:
                client.close()

    # It went round the directory again and again while it waited, each wait longer than the one before, and
    # every socket of a round that found the queue full was closed.
    assert 2 <= went_round <= 8
    assert all(sock.fileno() == -1 for sock in rounds.sockets[:went_round])


@linux_only
@pytest.mark.parametrize(
    "request_timeout", [ClientTimeout(sock_connect=0.5), ClientTimeout(total=None), ClientTimeout(sock_connect=0)]
)
async def test_the_sock_connect_time_bounds_the_wait_for_a_full_accept_queue(
    run_dir: Path, request_timeout: ClientTimeout
) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    full = _full_file(port_dir / "1.sock")
    try:
        # The request's own sock_connect time, or the session's when the request has none: no time at all, or
        # aiohttp's "no limit".
        async with ClientSession(connector=_connector(run_dir, sock_connect_timeout=0.5)) as session:
            started = time.monotonic()
            with pytest.raises(ConnectionTimeoutError) as timeout:
                await session.get("http://127.0.0.1:8610/", timeout=request_timeout)
            elapsed = time.monotonic() - started
    finally:
        for sock in full:
            sock.close()

    assert 0.45 <= elapsed < 3
    # What a TCP handshake that ran out of time raises: the request was never sent.
    assert is_unsent_connection_failure(timeout.value)
    assert "every accept queue is full" in str(timeout.value.__cause__)
    assert str(port_dir) in str(timeout.value.__cause__)


class _Enough(Exception):
    """Ends a wait that a test has seen enough of."""


@linux_only
async def test_each_wait_for_a_full_port_is_drawn_from_the_upper_half_of_a_step_that_doubles_up_to_half_a_second(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    full = _full_file(port_dir / "1.sock")
    draws: list[tuple[float, float]] = []
    waits: list[float] = []

    def top_of_the_range(low: float, high: float) -> float:
        draws.append((low, high))
        return high

    class _Asyncio:
        """The module's ``asyncio`` with a sleep that only notes how long it was asked for."""

        def __getattr__(self, name: str) -> object:
            return getattr(asyncio, name)

        @staticmethod
        async def sleep(seconds: float) -> None:
            waits.append(seconds)
            if len(waits) == 9:
                raise _Enough
            await asyncio.sleep(0)

    monkeypatch.setattr(
        unix_socket_connector, "random", type("_Random", (), {"uniform": staticmethod(top_of_the_range)})
    )
    monkeypatch.setattr(unix_socket_connector, "asyncio", _Asyncio())
    try:
        async with ClientSession(connector=_connector(run_dir, sock_connect_timeout=60.0)) as session:
            with pytest.raises(_Enough):
                await session.get("http://127.0.0.1:8610/")
    finally:
        for sock in full:
            sock.close()

    # 10 ms at first, twice as long each time, never more than half a second; each wait drawn from the upper half.
    steps = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.5, 0.5, 0.5]
    assert draws == [pytest.approx((step / 2, step)) for step in steps]
    assert waits == pytest.approx(steps)


@linux_only
async def test_a_file_that_turns_stale_while_a_caller_waits_ends_the_wait_as_a_refused_connection(
    run_dir: Path, rounds: _Rounds
) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    full = _full_file(port_dir / "1.sock")
    try:
        async with ClientSession(connector=_connector(run_dir)) as session:
            answering = asyncio.ensure_future(_answers(session, "http://127.0.0.1:8610/"))
            await asyncio.sleep(0.2)
            assert not answering.done()
            # The listener dies with its queue: its file stays and refuses from now on.
            for sock in full:
                sock.close()
            with pytest.raises(ClientConnectorError) as refused:
                await answering
    finally:
        for sock in full:
            sock.close()

    assert (port_dir / "1.sock").exists()
    assert is_unsent_connection_failure(refused.value)
    assert refused.value.os_error.errno == errno.ECONNREFUSED
    assert len(rounds.port_dirs) >= 2


@linux_only
async def test_a_port_directory_removed_while_a_caller_waits_ends_the_wait_as_a_refused_connection(
    run_dir: Path, rounds: _Rounds
) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    full = _full_file(port_dir / "1.sock")
    try:
        async with ClientSession(connector=_connector(run_dir)) as session:
            answering = asyncio.ensure_future(_answers(session, "http://127.0.0.1:8610/"))
            await asyncio.sleep(0.2)
            assert not answering.done()
            shutil.rmtree(port_dir)
            # The port had a directory when the connection began: it is not dialled over TCP now.
            with pytest.raises(ClientConnectorError) as refused:
                await answering
    finally:
        for sock in full:
            sock.close()

    assert is_unsent_connection_failure(refused.value)
    assert refused.value.os_error.errno == errno.ECONNREFUSED
    assert str(port_dir) in str(refused.value.os_error)


@linux_only
async def test_a_stale_file_among_full_ones_is_passed_over_and_the_request_waits_for_a_full_one(
    run_dir: Path, rounds: _Rounds
) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    _stale_socket_file(port_dir / "1.sock")
    path = port_dir / "2.sock"
    with _listen(path, backlog=0) as listener:
        held = _fill_accept_queue(path)
        try:
            async with ClientSession(connector=_connector(run_dir)) as session:
                answering = asyncio.ensure_future(_answers(session, "http://127.0.0.1:8610/"))
                await asyncio.sleep(0.2)
                # Not refused, although one file refuses: the other one is only full.
                assert not answering.done()
                listener.accept()[0].close()
                await asyncio.to_thread(_serve_one_reply, listener)
                assert await answering == "late"
        finally:
            for client in held:
                client.close()

    assert len(rounds.port_dirs) >= 2


@linux_only
async def test_a_port_whose_accept_queues_are_all_full_is_logged_once_by_name(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(unix_socket_connector, "_logged_full", set())
    full = []
    for port in ("8610", "8601"):
        (run_dir / port).mkdir()
        full += _full_file(run_dir / port / "1.sock")
    try:
        with caplog.at_level("WARNING", logger=unix_socket_connector.__name__):
            async with ClientSession(connector=_connector(run_dir)) as session:
                for port in ("8610", "8610", "8601"):
                    with pytest.raises(ConnectionTimeoutError):
                        await session.get(f"http://127.0.0.1:{port}/", timeout=ClientTimeout(sock_connect=0.2))
    finally:
        for sock in full:
            sock.close()

    # One line a port, at its first wait: none for the rounds of that wait, none for the second request to it.
    logged = [record.getMessage() for record in caplog.records if record.name == unix_socket_connector.__name__]
    assert len(logged) == 2
    assert f"Every accept queue in {run_dir / '8610'} is full" in logged[0]
    assert f"Every accept queue in {run_dir / '8601'} is full" in logged[1]


@linux_only
async def test_a_caller_that_timed_out_leaves_no_socket(run_dir: Path, rounds: _Rounds) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    full = _full_file(port_dir / "1.sock")
    try:
        async with ClientSession(connector=_connector(run_dir)) as session:
            with pytest.raises(ConnectionTimeoutError):
                await session.get("http://127.0.0.1:8610/", timeout=ClientTimeout(sock_connect=0.3))
            went_round = len(rounds.port_dirs)
            # It is gone: nothing goes round the directory for it any more.
            await asyncio.sleep(0.6)
        listener, *held = full
        for client in held:
            client.close()
        # The listener finds the connections that filled its queue, and none of the caller's.
        waiting_in_queue = _accept_all(listener)
    finally:
        for sock in full:
            sock.close()

    assert went_round >= 2
    assert len(rounds.port_dirs) == went_round
    assert rounds.sockets and all(sock.fileno() == -1 for sock in rounds.sockets)
    assert waiting_in_queue == len(held)


@linux_only
async def test_a_caller_cancelled_while_it_waits_stops_at_once_and_leaves_no_socket(
    run_dir: Path, rounds: _Rounds
) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    full = _full_file(port_dir / "1.sock")
    try:
        async with ClientSession(connector=_connector(run_dir)) as session:
            task = asyncio.ensure_future(session.get("http://127.0.0.1:8610/"))
            await asyncio.sleep(0.3)
            assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            went_round = len(rounds.port_dirs)
            # No thread connects on for it and nothing goes round the directory for it any more.
            await asyncio.sleep(0.6)
        listener, *held = full
        for client in held:
            client.close()
        waiting_in_queue = _accept_all(listener)
    finally:
        for sock in full:
            sock.close()

    assert went_round >= 2
    assert len(rounds.port_dirs) == went_round
    assert all(sock.fileno() == -1 for sock in rounds.sockets)
    # The listener finds the connections that filled its queue, and none of the caller's.
    assert waiting_in_queue == len(held)


@linux_only
async def test_a_connector_closed_while_callers_wait_ends_them_as_aiohttp_ends_a_request_on_a_closed_connector(
    run_dir: Path,
) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    full = _full_file(port_dir / "1.sock")
    try:
        session = ClientSession(connector=_connector(run_dir))
        waiting = [asyncio.ensure_future(session.get("http://127.0.0.1:8610/")) for _ in range(6)]
        await asyncio.sleep(0.2)
        still_waiting = [task.done() for task in waiting]
        await session.close()
        outcomes = await asyncio.wait_for(asyncio.gather(*waiting, return_exceptions=True), 5)
    finally:
        for sock in full:
            sock.close()

    assert still_waiting == [False] * 6
    # Not a cancellation nobody asked for, which a caller's retries and a task group would misread.
    assert [task.cancelled() for task in waiting] == [False] * 6
    assert [type(outcome) for outcome in outcomes] == [ClientConnectionError] * 6
    assert {str(outcome) for outcome in outcomes} == {"Connector is closed."}


@linux_only
async def test_callers_that_wait_for_one_port_go_round_its_directory_together(run_dir: Path, rounds: _Rounds) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    full = _full_file(port_dir / "1.sock") + _full_file(port_dir / "2.sock")
    callers = 200
    try:
        async with ClientSession(
            connector=_connector(run_dir, limit=0), timeout=ClientTimeout(sock_connect=0.25)
        ) as session:
            started = time.monotonic()
            outcomes = await asyncio.gather(
                *(session.get("http://127.0.0.1:8610/") for _ in range(callers)), return_exceptions=True
            )
            elapsed = time.monotonic() - started
    finally:
        for sock in full:
            sock.close()

    assert [type(outcome) for outcome in outcomes] == [ConnectionTimeoutError] * callers
    # A round that found every accept queue full answers for all of them: they made fewer rounds than there were
    # callers, at most one in each shortest wait, and not one or more each.
    assert len(rounds.port_dirs) < callers
    assert len(rounds.port_dirs) <= elapsed / unix_socket_connector._SHORTEST_WAIT_S + 1


@linux_only
async def test_callers_that_wait_for_a_full_port_do_not_hold_up_a_connection_to_another_port(
    run_dir: Path, listen: Listen
) -> None:
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    full = _full_file(port_dir / "1.sock")
    await listen("1.sock", port=8611)
    try:
        async with ClientSession(connector=_connector(run_dir)) as session:
            waiting = [asyncio.ensure_future(session.get("http://127.0.0.1:8610/")) for _ in range(20)]
            await asyncio.sleep(0.2)
            answer = await asyncio.wait_for(_answers(session, "http://127.0.0.1:8611/"), 2)
            still_waiting = [task.done() for task in waiting]
            for task in waiting:
                task.cancel()
            await asyncio.gather(*waiting, return_exceptions=True)
    finally:
        for sock in full:
            sock.close()

    assert answer == "1.sock"
    assert still_waiting == [False] * 20


async def test_a_relative_unix_socket_dir_is_refused() -> None:
    with pytest.raises(ValueError, match="unix_socket_dir must be an absolute path, got 'sockets'"):
        UnixSocketTCPConnector(unix_socket_dir="sockets", sock_connect_timeout=5.0)


def test_the_hand_over_of_the_connected_socket_works_on_uvloop(run_dir: Path) -> None:
    uvloop = pytest.importorskip("uvloop")

    async def answer_through_a_socket_file() -> tuple[str, int]:
        tcp, unix = _Listener("tcp"), _Listener("1.sock")
        tcp_server = await asyncio.start_server(tcp.handle, "127.0.0.1", 0)
        port = tcp_server.sockets[0].getsockname()[1]
        (run_dir / str(port)).mkdir()
        unix_server = await asyncio.start_unix_server(unix.handle, path=str(run_dir / str(port) / "1.sock"))
        try:
            async with ClientSession(connector=_connector(run_dir)) as session:
                first = await _answers(session, f"http://127.0.0.1:{port}/")
                second = await _answers(session, f"http://127.0.0.1:{port}/")
        finally:
            tcp_server.close()
            unix_server.close()
        assert type(asyncio.get_running_loop()).__module__.startswith("uvloop")
        return first + second, unix.connections

    assert asyncio.run(answer_through_a_socket_file(), loop_factory=uvloop.new_event_loop) == ("1.sock1.sock", 1)


@linux_only
def test_the_wait_for_a_full_accept_queue_works_on_uvloop(run_dir: Path) -> None:
    uvloop = pytest.importorskip("uvloop")
    port_dir = run_dir / "8610"
    port_dir.mkdir()
    path = port_dir / "1.sock"

    async def wait_then_connect() -> tuple[str, str]:
        async with ClientSession(connector=_connector(run_dir)) as session:
            try:
                await session.get("http://127.0.0.1:8610/", timeout=ClientTimeout(sock_connect=0.3))
                timed_out = "connected"
            except ConnectionTimeoutError:
                timed_out = "timed out"
            answering = asyncio.ensure_future(_answers(session, "http://127.0.0.1:8610/"))
            await asyncio.sleep(0.1)
            listener.accept()[0].close()
            await asyncio.to_thread(_serve_one_reply, listener)
            assert type(asyncio.get_running_loop()).__module__.startswith("uvloop")
            return timed_out, await answering

    with _listen(path, backlog=0) as listener:
        held = _fill_accept_queue(path)
        try:
            outcome = asyncio.run(wait_then_connect(), loop_factory=uvloop.new_event_loop)
        finally:
            for client in held:
                client.close()

    assert outcome == ("timed out", "late")


# --- the private parts of aiohttp the connector stands on


def test_create_connection_override_matches_aiohttp_signature() -> None:
    base = inspect.signature(TCPConnector._create_connection)
    override = inspect.signature(UnixSocketTCPConnector._create_connection)
    assert list(base.parameters) == list(override.parameters)


def test_aiohttp_resolves_a_host_the_way_the_connector_asks_it_to() -> None:
    parameters = inspect.signature(TCPConnector._resolve_host).parameters
    assert list(parameters)[:3] == ["self", "host", "port"]
    assert all(parameter.default is not inspect.Parameter.empty for parameter in list(parameters.values())[3:])
