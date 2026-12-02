# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connect to the servers of this node through their Unix socket files instead of TCP.

A run names one directory, ``unix_socket_dir``. A server that listens on TCP port P and was given the directory also
listens on socket files in ``<unix_socket_dir>/<P>/``, one per worker
(``nemo_gym.server_runtime.unix_socket_listener``). ``UnixSocketTCPConnector`` opens a new connection for
``http://host:P`` through one of those files when the port directory exists and the host is this node's. Everything
above the connection stays as over TCP: the URL, the Host header, the pool key, the limits per host, keep-alive and
retries.

- A port directory that exists means Unix sockets only for that port: there is no fall-back to TCP. One that does not
  exist means TCP, as without the setting.
- The host is this node's when every address it resolves to is loopback or one a socket can be bound to. A server on
  another node listens on the same port, and its address fails this test. Where the node lets a socket be bound to
  any address (``ip_nonlocal_bind``), only loopback addresses pass. The answer is kept per host.
- The directory is listed at each new connection. The kernel does not spread connections over the listeners of a
  port directory as it does over SO_REUSEPORT sockets, so each new connection takes its turn: the sorted ``*.sock``
  files, round robin per process, starting at the process ID modulo their number.
- The connector connects by itself, without blocking, and gives the connected socket to the event loop. The kernel
  answers such a connect to a Unix socket at once: connected; refused, for a file nobody listens on; or "try again",
  for a listener whose accept queue is full. An event loop that is given the path instead takes "try again" for
  connected, and the first write fails.
- A file that refuses is left out and the directory listed again; when every file refuses or there is none, the
  error is the one a refused TCP connection raises. A file whose accept queue is full is left out as well. When
  every file left is full, the connector waits a moment and goes round the directory again, for as long as the
  ``sock_connect`` time allows, and then raises what a TCP connection raises that ran out of that time.
- A request over TLS or through a proxy is connected over TCP.
- The first time this process finds every accept queue of a port directory full, it logs one warning that names the
  directory; later waits for that port are not logged.
"""

import asyncio
import errno
import functools
import ipaddress
import itertools
import logging
import os
import random
import socket
from collections import defaultdict
from collections.abc import Iterator
from typing import Any

from aiohttp import ClientConnectionError, ClientConnectorError, ClientTimeout, TCPConnector
from aiohttp.client_proto import ResponseHandler
from aiohttp.client_reqrep import ClientRequest
from aiohttp.tracing import Trace


# The wait before going round a port directory again when every accept queue was full. It is short at first, since a
# listener that is only behind empties its whole queue the next time its event loop accepts, and doubles each round
# up to a ceiling that stays below the second a TCP handshake waits before it sends its SYN again. Each wait is drawn
# between half of that and the whole: callers that started together would otherwise all come back at the same
# instant, when only as many as the queues hold get in. So no caller waits less than half the first wait.
_FIRST_WAIT_S = 0.01
_LONGEST_WAIT_S = 0.5
_SHORTEST_WAIT_S = _FIRST_WAIT_S / 2

# The turn of the next new connection to each port directory, for all of this process's connectors.
_turns: defaultdict[str, Iterator[int]] = defaultdict(lambda: itertools.count(os.getpid()))

# The port directories this process has logged as full: one line each, at the first wait, none for the rounds after.
_logged_full: set[str] = set()

logger = logging.getLogger(__name__)


@functools.cache
def _any_address_binds(version: int) -> bool:
    """Whether this node lets a socket be bound to an IPv4 or IPv6 address that is not its own.

    Read once per process from the kernel setting ``ip_nonlocal_bind`` of that IP version. A setting that cannot be
    read, as on a system without it, counts as off.
    """
    try:
        with open(f"/proc/sys/net/ipv{version}/ip_nonlocal_bind", encoding="ascii") as setting:
            return setting.read().strip() == "1"
    except OSError:
        return False


def is_this_nodes_address(address: str) -> bool:
    """Whether ``address`` is loopback or an address of this node, that is, one a socket can be bound to.

    Where the node lets a socket be bound to any address, a bind says nothing, and only a loopback address counts:
    every other host is then dialled over TCP, this node's own among them, never another node's through this node's
    socket files.
    """
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        # The kernel takes an IPv4-mapped address by its IPv4 part, for a bind and for ``ip_nonlocal_bind`` alike.
        return is_this_nodes_address(str(ip.ipv4_mapped))
    if ip.is_loopback:
        return True
    if _any_address_binds(ip.version):
        return False
    try:
        with socket.socket(socket.AF_INET6 if ip.version == 6 else socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((address, 0))
    except OSError:
        return False
    return True


def _connect_without_blocking(path: str) -> socket.socket:
    """Connect a new socket to the listener at ``path`` and return it, connected and non-blocking.

    Raises what the kernel answers at once: ``BlockingIOError`` when the listener's accept queue is full,
    ``ConnectionRefusedError`` when nobody listens on the file, ``FileNotFoundError`` when it is gone.
    """
    while True:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.setblocking(False)
            sock.connect(path)
        except InterruptedError:
            # The kernel answers a connect that does not block without waiting, so no signal interrupts it. Should
            # one ever be reported as interrupted, the state of its socket is unknown: neither connected nor
            # refused nor full is assumed, and the file is tried again with a new socket.
            sock.close()
        except BaseException:
            # Also an exception that a signal handler raised while this ran.
            sock.close()
            raise
        else:
            return sock


def connect_to_port_socket(port_dir: str, turn: int) -> socket.socket | None:
    """Go once round the socket files in ``port_dir`` and return a connected, non-blocking socket.

    Returns None when no file connected and the accept queue of one or more was full: wait, and go round again.
    Never blocks.

    ``turn`` picks the file among the sorted ``*.sock`` names: ``turn`` modulo their number. A file that refuses, or
    that is gone by the time it is connected to, is left out and the directory is listed again; a file whose accept
    queue is full is left out too. The rest of the turn, its quotient by the number of files, then picks among the
    files left in the same way. So the connections that would have gone to a file that is left out go round the
    others, evenly, and not all to its neighbour.

    Raises:
        ConnectionRefusedError: Every file refused, or the directory holds none.
    """
    left_out: set[str] = set()
    found_full = False
    names: list[str] | None = None
    while True:
        if names is None:
            try:
                names = sorted(
                    name for name in os.listdir(port_dir) if name.endswith(".sock") and name not in left_out
                )
            except FileNotFoundError:
                names = []
        if not names:
            break
        turn, index = divmod(turn, len(names))
        name = names.pop(index)
        left_out.add(name)
        try:
            return _connect_without_blocking(os.path.join(port_dir, name))
        except BlockingIOError:
            found_full = True
        except (ConnectionRefusedError, FileNotFoundError):
            names = None
    if found_full:
        return None
    raise ConnectionRefusedError(
        errno.ECONNREFUSED,
        f"Connect call failed: no socket file in {port_dir} accepts a connection ({len(left_out)} refused)",
    )


class UnixSocketTCPConnector(TCPConnector):
    """A ``TCPConnector`` that reaches the servers of its own node through the socket files of their port directories.

    ``unix_socket_dir`` is the run's directory. ``sock_connect_timeout`` is the session's ``sock_connect`` time, in
    seconds: it bounds the wait for a full accept queue of a request that carries no ``sock_connect`` time of its
    own, so that this wait always ends. The remaining arguments are ``TCPConnector``'s. The socket factory, and with
    it the TCP keepalive options and the loopback source addresses, applies to TCP connections only.
    """

    def __init__(self, *, unix_socket_dir: str, sock_connect_timeout: float, **kwargs: Any) -> None:
        if not os.path.isabs(unix_socket_dir):
            raise ValueError(f"unix_socket_dir must be an absolute path, got {unix_socket_dir!r}")
        super().__init__(**kwargs)
        self._unix_socket_dir = unix_socket_dir
        self._sock_connect_timeout = sock_connect_timeout
        self._this_node: dict[str, bool] = {}
        # For each port directory, the loop's time at the last round that found every accept queue full.
        self._found_full: dict[str, float] = {}

    async def _create_connection(
        self, req: ClientRequest, traces: list[Trace], timeout: ClientTimeout
    ) -> ResponseHandler:
        """Open one new connection: through a socket file for a server of this node, over TCP otherwise.

        `test_create_connection_override_matches_aiohttp_signature` fails if aiohttp changes this private method.
        """
        port_dir = await self._port_socket_dir(req)
        if port_dir is None:
            return await super()._create_connection(req, traces, timeout)
        # None, zero and below are aiohttp's "no limit": such a request has no time of its own.
        own = timeout.sock_connect
        bound = own if own is not None and own > 0 else self._sock_connect_timeout
        try:
            sock = await self._connect(port_dir, bound)
            try:
                # The loop is given the connected socket, never the path.
                _, protocol = await self._loop.create_unix_connection(self._factory, sock=sock)
            except BaseException:
                sock.close()
                raise
        except OSError as error:
            if error.errno is None and isinstance(error, asyncio.TimeoutError):
                # What a TCP handshake that ran out of time raises; the session reports it as a connection timeout.
                raise
            # What a refused TCP connection raises, so that callers retry and report it the same way.
            raise ClientConnectorError(req.connection_key, error) from error
        return protocol

    async def _port_socket_dir(self, req: ClientRequest) -> str | None:
        """The directory whose socket files a new connection for ``req`` goes through, or None for TCP."""
        if req.proxy is not None or req.is_ssl():
            return None
        host = req.url.raw_host
        if host is None or self._this_node.get(host) is False:
            return None
        port_dir = os.path.join(self._unix_socket_dir, str(req.port))
        if not os.path.isdir(port_dir):
            return None
        if host not in self._this_node:
            try:
                resolved = await self._resolve_host(host, req.port)
            except Exception:
                # The TCP path resolves the host again and raises what it raises without the setting.
                return None
            self._this_node[host] = bool(resolved) and all(is_this_nodes_address(entry["host"]) for entry in resolved)
        return port_dir if self._this_node[host] else None

    async def _connect(self, port_dir: str, bound: float) -> socket.socket:
        """Connect to a socket file in ``port_dir``, waiting for at most ``bound`` seconds while every file is full.

        The connects themselves run here, on the event loop, and none blocks. Between two rounds that found every
        accept queue full nothing is held: a caller that is cancelled there stops at once and leaves no socket.

        A round that found every queue full answers for every caller of this connector, whatever its turn, so it is
        not made again before the shortest wait has passed: however many callers wait for a port, they go round its
        directory at most that often between them.
        """
        turn = next(_turns[port_dir])
        deadline = self._loop.time() + bound
        wait = _FIRST_WAIT_S
        while True:
            now = self._loop.time()
            found_full = self._found_full.get(port_dir)
            if found_full is None or now - found_full >= _SHORTEST_WAIT_S:
                sock = connect_to_port_socket(port_dir, turn)
                if sock is not None:
                    return sock
                self._found_full[port_dir] = now
                if port_dir not in _logged_full:
                    _logged_full.add(port_dir)
                    logger.warning(
                        "Every accept queue in %s is full: new connections for that port wait, each for at most its "
                        "sock_connect time. Later waits for this port are not logged.",
                        port_dir,
                    )
            remaining = deadline - now
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out after {bound} s connecting to a socket file in {port_dir}: every accept queue is full"
                )
            await asyncio.sleep(min(random.uniform(wait / 2, wait), remaining))
            if self.closed:
                # What a request gets whose connection was still being made when its connector closed.
                raise ClientConnectionError("Connector is closed.")
            wait = min(2 * wait, _LONGEST_WAIT_S)
