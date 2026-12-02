# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve a Gym server on Unix socket files as well as on its TCP port, one file per worker.

A run names one directory, ``unix_socket_dir``. A server that listens on TCP port P then also listens on socket
files in ``<unix_socket_dir>/<P>/``, one ``<process id>.sock`` per worker, so that a caller on the same node can reach
it without a TCP connection. The port is the only thing a caller has to know: it lists the port directory and connects
to one of the files (``nemo_gym.client.unix_socket_connector``).

The TCP listener is bound first and stays as it is: callers on other nodes, sandboxes and health checks use it. Both
listeners serve the same app with the same server state, so a request is handled the same way on either. These socket
files are not the private sockets of session routing, which live in the server's runtime directory and take only
requests another worker has already routed.

The port directory belongs to the server that holds the TCP port:

- The process that starts the server's workers (the main process of a multi-worker server, the only process of a
  single-worker one) prepares it once the TCP port is bound and before a worker serves. It creates the directory with
  mode 0700 and takes its exclusive lock, which it holds for as long as the server runs: a second start for the same
  port on this node is refused. Under the lock it removes the socket files nobody listens on, which workers that
  were killed leave behind, and refuses to start if a file accepts a connection: workers of that port outlived the
  process that started them. It neither creates nor changes ``unix_socket_dir`` itself: whoever starts the run makes
  it, with mode 0700, and a server refuses one that is missing, belongs to another user or has another mode.
- Each worker binds its own file with mode 0600, listens with the backlog of its TCP listener, and removes the file
  when it shuts down. A worker that Uvicorn starts again binds a file of its own and removes nothing else.
"""

import asyncio
import fcntl
import inspect
import logging
import os
import socket
import stat
import sys
from typing import Any

import uvicorn
from uvicorn.main import STARTUP_FAILURE
from uvicorn.supervisors import Multiprocess
from uvicorn.supervisors import multiprocess as uvicorn_multiprocess

from nemo_gym.server_runtime.uvicorn_reuse_port import _ReusePortUvicornConfig, _ReusePortWorker, reuse_port_supported


LOG = logging.getLogger("uvicorn.error")

#: The longest path an AF_UNIX address holds. ``sun_path`` has 108 bytes on Linux and 104 elsewhere, and one of them
#: ends the path.
MAX_SOCKET_PATH_BYTES = 107 if sys.platform == "linux" else 103
# The longest name a worker's socket file can have: a Linux process ID has at most seven digits (PID_MAX_LIMIT, 2**22).
_LONGEST_SOCKET_FILE_NAME = f"{2**22}.sock"


class UnixSocketDirError(Exception):
    """A server cannot listen in the run's Unix socket directory. The message names the directory or the file."""


def port_socket_dir(unix_socket_dir: str, port: int) -> str:
    """The directory that holds the socket files of the server on TCP port ``port``."""
    return os.path.join(unix_socket_dir, str(port))


def prepare_port_socket_dir(unix_socket_dir: str, port: int) -> tuple[str, int]:
    """Make ``<unix_socket_dir>/<port>/`` ready for the socket files of the server that holds TCP port ``port``.

    For the process that starts the server's workers, once the TCP port is bound and before a worker serves. Creates
    the port directory with mode 0700, that level only, takes its exclusive lock without waiting, and then removes
    the socket files in it that refuse a connection. ``unix_socket_dir`` itself is only checked, never changed.

    Returns the port directory and the descriptor that holds its lock. Keep the descriptor open for as long as the
    server runs and close it when the server has ended; the kernel releases the lock of a process that died.

    Raises:
        UnixSocketDirError: ``unix_socket_dir`` is not an absolute path, is missing, is not a directory, belongs to
            another user or does not have mode 0700; the port directory belongs to another user, is not a directory
            or cannot be given mode 0700; a worker's socket path would be longer than an AF_UNIX address holds; the
            port directory is locked, so another server runs or starts for this port on the node; it was removed or
            replaced while this start took its lock; or a socket file in it accepts a connection, so workers of
            this port still serve.
    """
    if not os.path.isabs(unix_socket_dir):
        raise UnixSocketDirError(f"unix_socket_dir must be an absolute path, got {unix_socket_dir!r}")
    port_dir = port_socket_dir(unix_socket_dir, port)
    longest_path = os.path.join(port_dir, _LONGEST_SOCKET_FILE_NAME)
    if len(os.fsencode(longest_path)) > MAX_SOCKET_PATH_BYTES:
        raise UnixSocketDirError(
            f"the socket file {longest_path} of a worker would have a path of {len(os.fsencode(longest_path))} bytes, "
            f"and a Unix socket path holds at most {MAX_SOCKET_PATH_BYTES}: set a shorter unix_socket_dir"
        )
    mode = _own_dir_mode(unix_socket_dir, missing="create it with mode 0700 before the servers start")
    if mode != 0o700:
        # The run's directory belongs to whoever starts the run: a server does not change it.
        raise UnixSocketDirError(
            f"the Unix socket directory {unix_socket_dir} has mode {mode:04o}, not 0700: give it mode 0700 before "
            "the servers start"
        )
    try:
        os.mkdir(port_dir, 0o700)
    except FileExistsError:
        pass
    except OSError as error:
        raise UnixSocketDirError(f"cannot create the port directory {port_dir}: {error}") from error
    mode = _own_dir_mode(port_dir, missing="it was removed while the server started")
    if mode != 0o700:
        try:
            os.chmod(port_dir, 0o700)
        except OSError as error:
            raise UnixSocketDirError(
                f"the port directory {port_dir} has mode {mode:04o} and cannot be given mode 0700: {error}"
            ) from error
    lock = _lock_port_socket_dir(port_dir, port)
    try:
        _remove_stale_socket_files(port_dir, port)
    except BaseException:
        os.close(lock)
        raise
    return port_dir, lock


def _own_dir_mode(path: str, *, missing: str) -> int:
    """The owner, group and other permission bits of ``path``, which is refused unless it is a directory of this user.

    The set-group-ID bit, which a directory takes from its parent, is left out: it does not say who can enter.
    """
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        raise UnixSocketDirError(f"the Unix socket directory {path} does not exist: {missing}") from None
    except OSError as error:
        raise UnixSocketDirError(f"cannot read the Unix socket directory {path}: {error}") from error
    if not stat.S_ISDIR(info.st_mode):
        raise UnixSocketDirError(f"the Unix socket directory {path} is not a directory")
    if info.st_uid != os.geteuid():
        raise UnixSocketDirError(
            f"the Unix socket directory {path} belongs to user {info.st_uid}, not to this server's user "
            f"{os.geteuid()}"
        )
    return stat.S_IMODE(info.st_mode) & 0o777


def _lock_port_socket_dir(port_dir: str, port: int) -> int:
    """Take the exclusive lock of ``port_dir``, without waiting, and return the descriptor that holds it.

    The TCP bind does not keep two starts for one port apart in every case: the port may be bound on two addresses of
    the node, and two servers that give each worker its own SO_REUSEPORT socket can both pass the check of the port
    when they start together. And a worker's file refuses a connection between its bind and its listen. Without the
    lock, one start would then remove the files of the other as stale.

    The lock is taken through a descriptor that was opened before it. If the directory was removed in between, and
    made again by another start, the lock is granted on a directory that is no longer at the path, while the other
    start holds the one that is. So the lock counts only if the directory at the path is still the one the
    descriptor holds.
    """
    lock = os.open(port_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise UnixSocketDirError(
                f"the port directory {port_dir} is locked: another server already runs or starts for port {port} on "
                "this node, and one Unix socket directory holds one server per port"
            ) from None
        if not _is_dir_at(lock, port_dir):
            raise UnixSocketDirError(
                f"the port directory {port_dir} was removed or replaced while this server took its lock: another "
                f"server starts or stops for port {port} on this node, and one Unix socket directory holds one "
                "server per port"
            )
    except BaseException:
        os.close(lock)
        raise
    return lock


def _is_dir_at(descriptor: int, path: str) -> bool:
    """Whether the directory ``descriptor`` was opened on is the one at ``path`` now: the same device and inode."""
    try:
        at_path = os.lstat(path)
    except FileNotFoundError:
        return False
    return os.path.samestat(os.fstat(descriptor), at_path)


def _remove_stale_socket_files(port_dir: str, port: int) -> None:
    """Remove the socket files in ``port_dir`` that refuse a connection, and refuse to start beside one that does not.

    Called under the directory's lock, so no other start is binding files here. A file nobody listens on refuses.
    Any other answer comes from a listener: one that accepts, or one whose accept queue is full, which a connect
    that does not block reports at once. Such workers outlived the process that started them.
    """
    with os.scandir(port_dir) as entries:
        paths = sorted(entry.path for entry in entries if entry.name.endswith(".sock"))
    for path in paths:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.setblocking(False)
            try:
                probe.connect(path)
            except ConnectionRefusedError:
                answer = None
            except FileNotFoundError:
                continue
            except OSError as error:
                answer = f"did not refuse a connection ({error})"
            else:
                answer = "accepts connections"
        if answer is not None:
            raise UnixSocketDirError(
                f"the socket file {path} {answer}: a server still listens for port {port} on this node, and one "
                "Unix socket directory holds one server per port"
            )
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError as error:
            raise UnixSocketDirError(f"cannot remove the stale socket file {path}: {error}") from error


def bind_worker_socket(port_dir: str) -> socket.socket:
    """Bind this process's socket file in ``port_dir``, with mode 0600, and return the socket, not yet listening.

    The file is named after the process ID. A file already at that path is removed first: only a process with this ID
    made it, and that process is gone.

    Raises:
        UnixSocketDirError: The file cannot be bound, for example because the port directory is gone.
    """
    path = os.path.join(port_dir, f"{os.getpid()}.sock")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        sock.bind(path)
        os.chmod(path, 0o600)
    except OSError as error:
        sock.close()
        raise UnixSocketDirError(f"cannot bind the socket file {path}: {error}") from error
    return sock


class UnixSocketServer(uvicorn.Server):
    """A Uvicorn server that also serves on this process's socket file in the directory of its TCP port.

    ``unix_socket_dir`` is the run's directory. It is kept on the config, which Uvicorn hands to every worker, so a
    worker that is built from the config alone finds it there. A server that cannot serve on its socket file does not
    start: it logs the reason and exits as Uvicorn does when a TCP port cannot be bound.
    """

    def __init__(self, config: uvicorn.Config, *, unix_socket_dir: str | None = None) -> None:
        super().__init__(config=config)
        if unix_socket_dir is not None:
            config.nemo_gym_unix_socket_dir = unix_socket_dir
        self._unix_socket_path: str | None = None
        # The descriptor that holds the port directory's lock, in a process that starts the server itself.
        self._port_dir_lock: int | None = None

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        # The TCP listener first, exactly as without the socket file: holding the port is what gives this server
        # the port directory.
        await super().startup(sockets=sockets)
        try:
            # Uvicorn hands a worker the sockets its main process bound. Without them this process bound the port
            # itself: it is the one that starts the server, so it prepares the port directory.
            await self._serve_on_socket_file(prepare_port_dir=sockets is None)
        except (OSError, UnixSocketDirError) as error:
            # Ended as Uvicorn ends a start whose TCP port cannot be bound.
            LOG.error(error)
            self._leave_port_dir()
            for server in self.servers:
                server.close()
            await self.lifespan.shutdown()
            sys.exit(STARTUP_FAILURE)

    async def _serve_on_socket_file(self, *, prepare_port_dir: bool) -> None:
        config = self.config
        unix_socket_dir = config.nemo_gym_unix_socket_dir
        port = self.servers[0].sockets[0].getsockname()[1]
        if prepare_port_dir:
            port_dir, self._port_dir_lock = prepare_port_socket_dir(unix_socket_dir, port)
        else:
            port_dir = port_socket_dir(unix_socket_dir, port)
        sock = bind_worker_socket(port_dir)
        self._unix_socket_path = sock.getsockname()

        def create_protocol(_loop: asyncio.AbstractEventLoop | None = None) -> asyncio.Protocol:
            # Built as uvicorn.Server.startup builds the protocol of its own listeners, so that both serve the same
            # app with the same server state.
            return config.http_protocol_class(
                config=config,
                server_state=self.server_state,
                app_state=self.lifespan.state,
                _loop=_loop,
            )

        try:
            server = await asyncio.get_running_loop().create_unix_server(
                create_protocol, sock=sock, ssl=config.ssl, backlog=config.backlog
            )
        except BaseException:
            sock.close()
            raise
        self.servers.append(server)
        LOG.info("Uvicorn also running on unix socket %s", self._unix_socket_path)

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        await super().shutdown(sockets=sockets)
        # The listener is closed by now, so the file refuses connections and callers pass over it.
        self._leave_port_dir()

    def _leave_port_dir(self) -> None:
        """Remove this process's socket file, then release the port directory's lock if this process holds it."""
        if self._unix_socket_path is not None:
            try:
                os.unlink(self._unix_socket_path)
            except FileNotFoundError:
                pass
            self._unix_socket_path = None
        if self._port_dir_lock is not None:
            os.close(self._port_dir_lock)
            self._port_dir_lock = None


class _ReusePortUnixSocketWorker(UnixSocketServer, _ReusePortWorker):
    """A worker that listens on its own SO_REUSEPORT socket and on its own socket file."""


def _worker_class(config: uvicorn.Config) -> type[UnixSocketServer]:
    return _ReusePortUnixSocketWorker if isinstance(config, _ReusePortUvicornConfig) else UnixSocketServer


class _UnixSocketProcess(uvicorn_multiprocess.Process):
    """A Uvicorn worker process whose server also serves on a socket file, for Uvicorn versions that build each
    worker's server inside its Process."""

    @property
    def server(self) -> uvicorn.Server:
        if self._server is None:
            self._server = _worker_class(self.config)(config=self.config)
        return self._server


def run_with_unix_sockets(*, unix_socket_dir: str, reuse_port: bool = False, **uvicorn_kwargs: Any) -> None:
    """``uvicorn.run`` for a server that also listens on a socket file per worker under ``unix_socket_dir``.

    Takes the keyword arguments of ``uvicorn.run``. With ``reuse_port`` the workers each listen on their own
    SO_REUSEPORT socket as well, as ``run_with_reuse_port`` starts them; like it, that needs Linux, ``workers`` above 1
    and the app as an import string.
    """
    if reuse_port and not reuse_port_supported():
        raise RuntimeError("uvicorn_reuse_port needs Linux, where SO_REUSEPORT spreads connections across sockets")
    config = (_ReusePortUvicornConfig if reuse_port else uvicorn.Config)(**uvicorn_kwargs)
    if config.workers <= 1:
        if reuse_port:
            raise ValueError(f"reuse_port serves a multi-worker server; got workers={config.workers}")
        server = UnixSocketServer(config=config, unix_socket_dir=unix_socket_dir)
        try:
            server.run()
        except KeyboardInterrupt:
            pass
        if not server.started:
            sys.exit(STARTUP_FAILURE)
        return

    if not isinstance(config.app, str):
        raise ValueError("run_with_unix_sockets starts workers by import: pass the app as an import string")
    config.nemo_gym_unix_socket_dir = unix_socket_dir
    sock = config.bind_socket()
    try:
        _, lock = prepare_port_socket_dir(unix_socket_dir, sock.getsockname()[1])
    except (OSError, UnixSocketDirError) as error:
        LOG.error(error)
        sock.close()
        sys.exit(STARTUP_FAILURE)
    try:
        if "target" in inspect.signature(Multiprocess.__init__).parameters:
            # Older Uvicorn runs the target it is given in each worker.
            supervisor = Multiprocess(config, target=_worker_class(config)(config=config).run, sockets=[sock])
        else:
            # Newer Uvicorn builds each worker's server inside its Process, at every place it starts a worker
            # (startup, restarts, scale-up). This main process runs only this server, so swap the class.
            uvicorn_multiprocess.Process = _UnixSocketProcess
            supervisor = Multiprocess(config, sockets=[sock])
        try:
            supervisor.run()
        except KeyboardInterrupt:
            pass
    finally:
        # Held from before the first worker starts until the last one has ended.
        os.close(lock)
