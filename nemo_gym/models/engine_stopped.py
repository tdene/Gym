# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Engine-stopped seconds: how long a rollout's model calls stood open while their inference engine was not serving.

An engine that stops serving for a while (a training framework stops it for its own step) keeps a model call open
without working on it. The engine reports those seconds in two ways: with each chat completion, as
``usage.parked_seconds`` (the engine's own name for the field), and, when it offers a state route, as a running total
that can be read at any time. A model server records both for a rollout, so that an agent server can leave them out
of an activation's time limit (the agent's ``engine_stopped_allowance_seconds``).

A rollout has a record only while an agent server asks for one: the agent starts it before an activation and drops
it after, and calls of a rollout without a record are not recorded. So nothing of an earlier activation, or of an
earlier run that used the same rollout id, is counted, and the record of a finished activation is gone. With several
worker processes the record is a directory of small files on the node's own disk, one file a rollout, which every
worker appends to and reads.

What the record cannot know: an engine that starts again at the same address begins a new total, and the calls it
had open are credited by the old one only as far as it was read.
"""

import asyncio
import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from aiohttp import ClientTimeout

from nemo_gym.client.http_client import request
from nemo_gym.core.episode_context import ROLLOUT_ID_PATTERN


LOG = logging.getLogger(__name__)

# The field of a chat completion's usage that holds the call's engine-stopped seconds. The engine names it.
ENGINE_STOPPED_USAGE_FIELD = "parked_seconds"
# One read of the engine's state: it answers from memory, so a slow answer means the engine cannot be read now.
_STATE_READ_TIMEOUT_S = 5.0
# The least time between two warnings that a call could not be recorded: every call would repeat it.
_UNRECORDED_WARNING_EVERY_S = 60.0
# A rollout's file is `<capture key>.stopped.jsonl`: no longer than the capture files the key's length allows for.
_RECORD_SUFFIX = ".stopped.jsonl"


@dataclass(frozen=True)
class EngineStoppedState:
    """One reading of an engine's stopped state: whether it is stopped, and its stopped seconds in all so far.

    ``read_at`` is when the read was sent, so the engine's total was at least ``total_s`` from then on.
    """

    stopped: bool
    total_s: float
    read_at: float


@dataclass(frozen=True)
class EngineStoppedReading:
    """A rollout's engine-stopped seconds at one moment, since its record was started.

    ``seconds`` is how long the rollout has had a model call open while its engine was stopped: its finished calls,
    and its open calls so far where the engine's state tells. Where the engine has a state, two calls open through
    the same stop count that stop once; without one, each call counts what its reply reports. ``open_calls``
    counts the calls still open. An open call is uncounted when its seconds are not in ``seconds`` yet, because
    they cannot be known before it returns (the engine offers no state route, or it could not be read);
    ``uncounted_open_call_age_s`` is how long ago the first such call opened, None when there is none.
    """

    seconds: float
    open_calls: int
    uncounted_open_call_age_s: float | None

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "seconds": self.seconds,
            "open_calls": self.open_calls,
            "uncounted_open_call_age_s": self.uncounted_open_call_age_s,
        }


def reported_engine_stopped_seconds(reply: Any) -> float | None:
    """The engine-stopped seconds a chat completion reports, or None when it reports none.

    A value that is no finite, nonnegative number is refused with a warning and read as no report.
    """
    usage = reply.get("usage") if isinstance(reply, dict) else None
    value = usage.get(ENGINE_STOPPED_USAGE_FIELD) if isinstance(usage, dict) else None
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        LOG.warning(
            "usage.%s is not a nonnegative number (%r); read as not reported", ENGINE_STOPPED_USAGE_FIELD, value
        )
        return None
    return float(value)


def engine_state_url(base_url: str, path: str) -> str:
    """The engine's state route: ``path`` on the host that ``base_url`` names."""
    parts = urlsplit(base_url)
    return urlunsplit((parts.scheme, parts.netloc, "/" + path.lstrip("/"), "", ""))


async def read_engine_stopped_state(
    url: str, *, timeout_s: float = _STATE_READ_TIMEOUT_S
) -> EngineStoppedState | None:
    """Read ``{"stopped": bool, "stopped_seconds_total": number}`` from the engine, or None when it cannot be read.

    An engine that keeps no such state answers 404, which reads as None like any other failure.
    """
    response = None
    asked_at = monotonic()
    try:
        # Over the control pool: through a stop, the engine's open calls can hold every data connection to it.
        response = await request("GET", url, _control=True, _max_num_tries=1, timeout=ClientTimeout(total=timeout_s))
        if response.status != 200:
            LOG.debug("Engine state not read: %s answered HTTP %s", url, response.status)
            return None
        body = json.loads(await response.text())
        stopped, total = body.get("stopped"), body.get("stopped_seconds_total")
        if not isinstance(stopped, bool) or isinstance(total, bool) or not isinstance(total, (int, float)):
            raise ValueError(f"unexpected body {body!r}")
        if not math.isfinite(total) or total < 0:
            raise ValueError(f"stopped_seconds_total is {total!r}")
        return EngineStoppedState(stopped=stopped, total_s=float(total), read_at=asked_at)
    except Exception as error:
        LOG.debug("Engine state not read from %s: %s: %s", url, type(error).__name__, error)
        return None
    finally:
        # An unread body would keep its connection acquired in the shared pool.
        if response is not None:
            response.close()


def check_rollout_id(rollout_id: str) -> None:
    """Refuse a rollout id that is not one: it names the rollout's file."""
    if not ROLLOUT_ID_PATTERN.fullmatch(rollout_id):
        raise ValueError(f"Invalid rollout id: {rollout_id!r}")


def _process_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


class EngineStoppedLedger:
    """The model calls of each rollout that has a record, as they open and return, with their engine-stopped seconds.

    With ``directory`` the ledger is one append-only file a rollout, shared by every process that names the same
    directory; a line is written whole with one ``write``, so lines of different processes do not mix. Without it
    the ledger lives in this process alone, which a model server with one worker can use.

    A call's opening carries the time of ``time.monotonic``, which the processes of one host share, and the
    process that holds the call: a call whose process is gone is no longer open.
    """

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = directory
        self._memory: dict[str, list[dict[str, Any]]] = {}
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)

    def is_process_shared(self) -> bool:
        return self._directory is not None

    def start(self, rollout_id: str) -> None:
        """Start the rollout's record, empty: what an earlier one held is dropped."""
        if self._directory is None:
            check_rollout_id(rollout_id)
            self._memory[rollout_id] = []
        else:
            self._path(rollout_id).write_bytes(b"")

    def forget(self, rollout_id: str) -> None:
        """Drop the rollout's record; its calls are not recorded from here on."""
        if self._directory is None:
            self._memory.pop(rollout_id, None)
        else:
            self._path(rollout_id).unlink(missing_ok=True)

    def started(self, rollout_id: str) -> bool:
        """Whether the rollout has a record."""
        if self._directory is None:
            return rollout_id in self._memory
        return bool(ROLLOUT_ID_PATTERN.fullmatch(rollout_id)) and self._path(rollout_id).exists()

    def begin(
        self,
        rollout_id: str,
        call_id: str,
        *,
        state_url: str | None,
        total_s: float | None,
        total_age_s: float = 0.0,
    ) -> bool:
        """Record that a call opened; False when the rollout has no record.

        ``total_s`` is the engine's stopped total as last read, when it has a state, and ``total_age_s`` how old
        that reading was.
        """
        begin = {
            "at": monotonic(),
            "pid": os.getpid(),
            "state_url": state_url,
            "total_s": total_s,
            "total_age_s": total_age_s,
        }
        return self._append(rollout_id, {"call": call_id, "begin": begin})

    def end(self, rollout_id: str, call_id: str, *, stopped_s: float | None, total_s: float | None) -> bool:
        """Record that a call returned; False when the rollout has no record.

        ``stopped_s`` is what the engine reported for the call (None for a call that failed), and ``total_s`` the
        engine's stopped total when it returned, where that was read.
        """
        return self._append(rollout_id, {"call": call_id, "end": {"stopped_s": stopped_s, "total_s": total_s}})

    def calls(self, rollout_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
        """The rollout's finished calls and its open ones, or None when it has no record.

        An open call is ``{"at", "pid", "state_url", "total_s", "total_age_s"}``: when it opened, in which process,
        and where on its engine's stopped total (None without a state) by a reading that old. A finished call has
        ``"stopped_s"`` and ``"end_total_s"`` as well. A call that returns without its opening in the record opened
        before the record was started, so it is not this record's. A call whose process is gone is neither open
        nor finished: nothing says how long it stood stopped.
        """
        lines = self._lines(rollout_id)
        if lines is None:
            return None
        opened: dict[str, dict[str, Any]] = {}
        finished: list[dict[str, Any]] = []
        for line in lines:
            call_id = line["call"]
            if "begin" in line:
                opened[call_id] = line["begin"]
                continue
            begin = opened.pop(call_id, None)
            if begin is not None:
                finished.append(
                    {**begin, "stopped_s": line["end"]["stopped_s"], "end_total_s": line["end"]["total_s"]}
                )
        return finished, [begin for begin in opened.values() if _process_is_alive(begin["pid"])]

    def _path(self, rollout_id: str) -> Path:
        check_rollout_id(rollout_id)
        return self._directory / f"{rollout_id}{_RECORD_SUFFIX}"

    def _append(self, rollout_id: str, line: dict[str, Any]) -> bool:
        if self._directory is None:
            record = self._memory.get(rollout_id)
            if record is None:
                return False
            record.append(line)
            return True
        data = (json.dumps(line, separators=(",", ":")) + "\n").encode()
        try:
            # Without O_CREAT: a rollout whose record was dropped stays without one.
            descriptor = os.open(self._path(rollout_id), os.O_WRONLY | os.O_APPEND)
        except FileNotFoundError:
            return False
        try:
            os.write(descriptor, data)
        finally:
            os.close(descriptor)
        return True

    def _lines(self, rollout_id: str) -> list[dict[str, Any]] | None:
        if self._directory is None:
            record = self._memory.get(rollout_id)
            return None if record is None else list(record)
        try:
            text = self._path(rollout_id).read_text()
        except FileNotFoundError:
            return None
        lines = []
        # A last line without its newline is still being written by another process: it counts on the next read.
        for number, line in enumerate(text.split("\n")[:-1], start=1):
            if not line:
                continue
            try:
                lines.append(json.loads(line))
            except ValueError:
                # A write the disk cut short. The call it belonged to stays as the lines around it leave it.
                LOG.warning("Line %d of %s is not a record line; skipped", number, self._path(rollout_id))
        return lines


class EngineStoppedClock:
    """The stopped state of each engine a model server calls.

    ``max_age_s`` is how old a reading may be for a call that opens or returns: an older one is read again first,
    and calls that need the engine read at the same moment share one read, so a model server under load reads each
    engine once an interval for its calls. An engine that could not be read is left alone for ``retry_after_s``
    (one that keeps no state answers every read that way).
    """

    # A call must not wait long for a reading of its own: without one it is credited what its reply reports.
    _CALL_READ_TIMEOUT_S = 1.0

    def __init__(self, *, path: str, max_age_s: float, retry_after_s: float = 30.0) -> None:
        self._path = path
        self._max_age_s = max_age_s
        self._retry_after_s = retry_after_s
        self._states: dict[str, EngineStoppedState] = {}
        self._failed_at: dict[str, float] = {}
        self._call_reads: dict[str, asyncio.Future[EngineStoppedState | None]] = {}

    def state_url(self, base_url: str) -> str:
        return engine_state_url(base_url, self._path)

    async def state_for_call(self, state_url: str) -> EngineStoppedState | None:
        """The engine's state for a call that opens or returns now, or None when the engine gives none.

        A reading at most ``max_age_s`` old is used as it is. The total never falls, so such a reading is a lower
        bound of the total now, short of it by at most the reading's age.
        """
        state = self._states.get(state_url)
        if state is not None and monotonic() - state.read_at <= self._max_age_s:
            return state
        if self._failed_lately(state_url):
            return None
        return await self._shared_read(state_url)

    async def total_for_failed_call(self, state_url: str) -> float | None:
        """The engine's stopped total for a call that returns now without a reply: read now, else as last read."""
        if not self._failed_lately(state_url):
            state = await self.refresh(state_url, timeout_s=self._CALL_READ_TIMEOUT_S)
            if state is not None:
                return state.total_s
        return self.last_total(state_url)

    def last_total(self, state_url: str) -> float | None:
        """The engine's stopped total as last read, or None when it has not been read."""
        state = self._states.get(state_url)
        return None if state is None else state.total_s

    async def refresh(self, state_url: str, *, timeout_s: float = _STATE_READ_TIMEOUT_S) -> EngineStoppedState | None:
        """Read the engine's state now and keep it; None when it cannot be read."""
        state = await read_engine_stopped_state(state_url, timeout_s=timeout_s)
        if state is None:
            self._failed_at[state_url] = monotonic()
            return None
        self._failed_at.pop(state_url, None)
        latest = self._states.get(state_url)
        if latest is None or state.read_at >= latest.read_at:
            self._states[state_url] = state
        return state

    async def _shared_read(self, state_url: str) -> EngineStoppedState | None:
        read = self._call_reads.get(state_url)
        if read is None:
            read = asyncio.ensure_future(self.refresh(state_url, timeout_s=self._CALL_READ_TIMEOUT_S))
            self._call_reads[state_url] = read
            read.add_done_callback(lambda _: self._call_reads.pop(state_url, None))
        # Shielded: a call that is cancelled while it waits leaves the read to the calls that share it.
        return await asyncio.shield(read)

    def _failed_lately(self, state_url: str) -> bool:
        failed_at = self._failed_at.get(state_url)
        return failed_at is not None and monotonic() - failed_at < self._retry_after_s


def _covered(intervals: list[tuple[float, float]]) -> float:
    """The length that ``intervals`` cover together."""
    covered, reached = 0.0, -math.inf
    for start, end in sorted(intervals):
        if end > reached:
            covered += end - max(start, reached)
            reached = end
    return covered


async def rollout_engine_stopped_reading(
    ledger: EngineStoppedLedger, clock: EngineStoppedClock | None, rollout_id: str
) -> EngineStoppedReading | None:
    """The rollout's engine-stopped seconds now, or None when it has no record.

    With a state, a call has a place on its engine's stopped total: from the total when it opened to the total
    when it returned (for an open call, to the total now). Two calls open through the same stop cover the same
    stretch of it, which counts once. A call without such a place (the engine offers no state, or it could not be
    read when the call opened) adds the seconds its reply reported.

    The total at a call's opening is the last one read before it, which can be short of the total then by the
    reading's age. A call that stood stopped is therefore given that much more room past the seconds its reply
    reports, so that its place covers its true one whatever the engine did between the reading and the call. Its
    place also reaches the total read when it returned: a reply reports the last attempt of a call that was sent
    again, and a call that failed reports nothing. A rollout is so credited at most one reading's age too much
    for a stop.
    """
    calls = ledger.calls(rollout_id)
    if calls is None:
        return None
    finished, open_calls = calls
    placed: dict[str, list[tuple[float, float]]] = {}
    seconds = 0.0
    for call in finished:
        start, stopped_s, end_total_s = call["total_s"], call["stopped_s"], call["end_total_s"]
        if start is None:
            seconds += stopped_s or 0.0
            continue
        end = start + stopped_s + call["total_age_s"] if stopped_s else start
        if end_total_s is not None:
            end = max(end, end_total_s)
        if end > start:
            placed.setdefault(call["state_url"], []).append((start, end))
    now = monotonic()
    uncounted_age_s: float | None = None
    totals: dict[str, float | None] = {}
    for call in open_calls:
        state_url, start = call["state_url"], call["total_s"]
        if clock is not None and state_url is not None and start is not None:
            if state_url not in totals:
                # Read for this answer and not shared: whoever asks decides on it whether a harness ends.
                state = await clock.refresh(state_url)
                totals[state_url] = None if state is None else state.total_s
            if totals[state_url] is not None:
                placed.setdefault(state_url, []).append((start, max(totals[state_url], start)))
                continue
        uncounted_age_s = max(uncounted_age_s or 0.0, now - call["at"])
    seconds += sum(_covered(intervals) for intervals in placed.values())
    return EngineStoppedReading(seconds=seconds, open_calls=len(open_calls), uncounted_open_call_age_s=uncounted_age_s)


class EngineStoppedRecorder:
    """A model server's part in engine-stopped seconds: it records the engine calls of a rollout and answers for it.

    ``directory`` is where the workers of the model server share the record; it is required with more than one
    worker and should be on the node's own disk, since every recorded engine call appends two short lines there.
    ``state_path`` is the engine's state route, when it has one: with it a call that is still open is credited what
    it has stood stopped so far, and without it only once it has returned.
    """

    def __init__(
        self, *, directory: str | None, state_path: str | None, state_max_age_s: float, num_workers: int = 1
    ) -> None:
        if num_workers > 1 and directory is None:
            raise ValueError(
                "engine-stopped seconds with num_workers > 1 need engine_stopped_ledger_dir: a directory, on the "
                "node's own disk, that the workers share"
            )
        self._ledger = EngineStoppedLedger(Path(directory) if directory is not None else None)
        self._clock = EngineStoppedClock(path=state_path, max_age_s=state_max_age_s) if state_path else None
        self._warned_at = -math.inf

    @staticmethod
    def check_rollout_id(rollout_id: str) -> None:
        """Raise ``ValueError`` for a rollout id that cannot have a record."""
        check_rollout_id(rollout_id)

    def start(self, rollout_id: str) -> None:
        """Start the rollout's record, empty; its engine calls are recorded from here on."""
        self._ledger.start(rollout_id)

    def forget(self, rollout_id: str) -> None:
        """Drop the rollout's record; its engine calls are not recorded from here on."""
        self._ledger.forget(rollout_id)

    async def call_opened(self, rollout_id: str, *, base_url: str) -> str | None:
        """Record that an engine call of the rollout opens; returns what to close it with.

        None for a rollout without a record, and for a call that cannot be recorded (the directory cannot be
        written, say), which goes on unrecorded with a warning.
        """
        try:
            if not self._ledger.started(rollout_id):
                return None
            call_id = uuid4().hex
            state_url = total_s = None
            total_age_s = 0.0
            if self._clock is not None:
                state_url = self._clock.state_url(base_url)
                state = await self._clock.state_for_call(state_url)
                if state is not None:
                    total_s, total_age_s = state.total_s, max(monotonic() - state.read_at, 0.0)
            recorded = self._ledger.begin(
                rollout_id, call_id, state_url=state_url, total_s=total_s, total_age_s=total_age_s
            )
        except Exception as error:
            self._warn_unrecorded(rollout_id, error)
            return None
        return call_id if recorded else None

    async def call_returned(
        self, rollout_id: str, call_id: str | None, *, base_url: str, reply: dict[str, Any] | None
    ) -> None:
        """Record that the call returned: with ``reply``, or with None when it failed.

        A reply counts what it reports, and nothing when it reports nothing. Where the engine has a state, its
        total goes into the record as well: as last read for a call with a reply, and read now for a call that
        failed, which has no reply to report its stopped seconds.
        """
        if call_id is None:
            return
        try:
            stopped_s = None if reply is None else reported_engine_stopped_seconds(reply) or 0.0
            total_s = None
            state_url = None if self._clock is None else self._clock.state_url(base_url)
            if state_url is not None:
                total_s = self._clock.last_total(state_url)
            try:
                if state_url is not None and reply is None:
                    total_s = await self._clock.total_for_failed_call(state_url)
                elif state_url is not None:
                    state = await self._clock.state_for_call(state_url)
                    if state is not None:
                        total_s = state.total_s
            finally:
                # Also when this wait is cancelled with the call: a call left open in the record would be waited
                # for by whoever reads it.
                self._ledger.end(rollout_id, call_id, stopped_s=stopped_s, total_s=total_s)
        except Exception as error:
            self._warn_unrecorded(rollout_id, error)

    async def reading(self, rollout_id: str) -> EngineStoppedReading | None:
        """The rollout's engine-stopped seconds now, or None when it has no record."""
        return await rollout_engine_stopped_reading(self._ledger, self._clock, rollout_id)

    def _warn_unrecorded(self, rollout_id: str, error: Exception) -> None:
        now = monotonic()
        if now - self._warned_at < _UNRECORDED_WARNING_EVERY_S:
            return
        self._warned_at = now
        LOG.warning(
            "An engine call of rollout %s is not recorded for its engine-stopped seconds (%s: %s); further such "
            "calls are not reported for %.0f s",
            rollout_id,
            type(error).__name__,
            error,
            _UNRECORDED_WARNING_EVERY_S,
        )
