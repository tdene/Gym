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
import asyncio
import json
import logging
import multiprocessing
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from nemo_gym.models import engine_stopped
from nemo_gym.models.engine_stopped import (
    EngineStoppedLedger,
    EngineStoppedRecorder,
    engine_state_url,
    read_engine_stopped_state,
    reported_engine_stopped_seconds,
    rollout_engine_stopped_reading,
)


ENGINE = "http://engine:5000/v1"
STATE_URL = "http://engine:5000/v1/parked_clock"


class Clock:
    def __init__(self) -> None:
        self.t = 5000.0

    def __call__(self) -> float:
        return self.t


class Engine:
    """A stand-in for an engine's state route: what it answers, and how often it was asked."""

    def __init__(self) -> None:
        self.stopped = False
        self.total = 0.0
        self.status = 200
        self.body = None
        self.urls: list[str] = []
        self.options: list[dict] = []
        self.hang = False
        # Set to hold every read until it is set again.
        self.gate: asyncio.Event | None = None
        # A clock to move by this much while a read is under way.
        self.clock: Clock | None = None
        self.read_takes = 0.0

    async def request(self, method, url, **kwargs):
        self.urls.append(url)
        self.options.append(kwargs)
        if self.status is None:
            raise ConnectionError("engine unreachable")
        if self.hang:
            await asyncio.Event().wait()
        if self.gate is not None:
            await self.gate.wait()
        if self.clock is not None:
            self.clock.t += self.read_takes
        engine = self

        class Response:
            status = engine.status

            async def text(self):
                body = {"stopped": engine.stopped, "stopped_seconds_total": engine.total}
                return json.dumps(body if engine.body is None else engine.body)

            def close(self):
                pass

        return Response()


@pytest.fixture
def engine(monkeypatch) -> Engine:
    engine = Engine()
    monkeypatch.setattr(engine_stopped, "request", engine.request)
    return engine


@pytest.fixture
def clock(monkeypatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(engine_stopped, "monotonic", clock)
    return clock


def recorder(*rollouts: str, state: bool, directory: str | None = None) -> EngineStoppedRecorder:
    """A recorder with a record started for each of ``rollouts``."""
    record = EngineStoppedRecorder(
        directory=directory, state_path="/v1/parked_clock" if state else None, state_max_age_s=1.0
    )
    for rollout in rollouts:
        record.start(rollout)
    return record


def reply(seconds: float) -> dict:
    return {"usage": {"prompt_tokens": 7, "parked_seconds": seconds}}


def reading_of(seconds: float, *, open_calls: int = 0, uncounted_age: float | None = None) -> dict:
    return {"seconds": seconds, "open_calls": open_calls, "uncounted_open_call_age_s": uncounted_age}


async def read(ledger: EngineStoppedLedger, rollout: str) -> dict | None:
    reading = await rollout_engine_stopped_reading(ledger, None, rollout)
    return None if reading is None else reading.as_dict()


class TestReportedSeconds:
    @pytest.mark.parametrize("value, expected", [(12.5, 12.5), (3, 3.0), (0, 0.0)])
    def test_a_number_of_seconds_is_read(self, value, expected) -> None:
        assert reported_engine_stopped_seconds({"usage": {"parked_seconds": value}}) == expected

    @pytest.mark.parametrize("reply", [None, {}, {"usage": None}, {"usage": {}}, {"usage": {"prompt_tokens": 3}}])
    def test_a_reply_that_reports_none_reads_as_none(self, reply, caplog) -> None:
        with caplog.at_level(logging.WARNING):
            assert reported_engine_stopped_seconds(reply) is None
        assert not caplog.records

    @pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), "5", True, [5]])
    def test_a_value_that_is_no_nonnegative_number_is_refused_with_a_warning(self, value, caplog) -> None:
        with caplog.at_level(logging.WARNING):
            assert reported_engine_stopped_seconds({"usage": {"parked_seconds": value}}) is None
        assert "usage.parked_seconds is not a nonnegative number" in caplog.text


class TestEngineState:
    def test_the_state_route_is_on_the_host_of_the_engine_url(self) -> None:
        assert engine_state_url("http://engine:5000/v1", "/v1/parked_clock") == STATE_URL
        assert engine_state_url("http://engine:5000/some/prefix/v1?x=1", "parked_clock") == (
            "http://engine:5000/parked_clock"
        )

    async def test_a_state_is_read_and_dated_from_when_it_was_asked_for(self, engine, clock) -> None:
        engine.stopped, engine.total = True, 41.5
        engine.clock, engine.read_takes = clock, 0.3
        state = await read_engine_stopped_state(STATE_URL)
        assert (state.stopped, state.total_s) == (True, 41.5)
        # The engine may have stopped while the read was under way, so the reading is as old as the asking.
        assert (state.read_at, clock.t) == (5000.0, 5000.3)
        assert engine.urls == [STATE_URL]
        # One try, over the control pool: through a stop the engine's open calls can hold every data connection.
        assert engine.options[0]["_control"] is True and engine.options[0]["_max_num_tries"] == 1

    @pytest.mark.parametrize(
        "status, body",
        [
            (404, None),
            (500, None),
            (None, None),
            (200, {"stopped": "yes", "stopped_seconds_total": 5}),
            (200, {"stopped": False, "stopped_seconds_total": -1}),
            (200, {"stopped": False, "stopped_seconds_total": True}),
            (200, {"stopped": False}),
            (200, []),
        ],
    )
    async def test_a_state_that_cannot_be_read_is_none_and_no_error(self, engine, status, body) -> None:
        engine.status, engine.body = status, body
        assert await read_engine_stopped_state(STATE_URL) is None


class TestLedger:
    async def test_a_rollout_has_a_record_only_between_its_start_and_its_drop(self) -> None:
        ledger = EngineStoppedLedger()
        assert not ledger.started("r1") and await read(ledger, "r1") is None
        # Calls of a rollout without a record are not recorded.
        assert ledger.begin("r1", "early", state_url=None, total_s=None) is False
        assert ledger.end("r1", "early", stopped_s=9.0, total_s=None) is False
        ledger.start("r1")
        assert ledger.started("r1") and await read(ledger, "r1") == reading_of(0.0)
        assert ledger.begin("r1", "a", state_url=None, total_s=None) is True
        assert ledger.end("r1", "a", stopped_s=10.0, total_s=None) is True
        assert await read(ledger, "r1") == reading_of(10.0)
        ledger.forget("r1")
        ledger.forget("never-seen")
        assert not ledger.started("r1") and await read(ledger, "r1") is None
        assert ledger.end("r1", "late", stopped_s=9.0, total_s=None) is False
        assert not ledger.started("r1")

    async def test_finished_calls_add_up_and_the_first_open_call_gives_the_uncounted_age(self, clock) -> None:
        ledger = EngineStoppedLedger()
        ledger.start("r1")
        ledger.begin("r1", "a", state_url=None, total_s=None)
        ledger.end("r1", "a", stopped_s=10.0, total_s=None)
        ledger.begin("r1", "failed", state_url=None, total_s=None)
        ledger.end("r1", "failed", stopped_s=None, total_s=None)
        clock.t = 5010.0
        ledger.begin("r1", "c", state_url=None, total_s=None)
        clock.t = 5013.0
        ledger.begin("r1", "d", state_url=None, total_s=None)
        clock.t = 5020.0
        assert await read(ledger, "r1") == reading_of(10.0, open_calls=2, uncounted_age=10.0)
        assert not ledger.is_process_shared()

    async def test_starting_a_record_again_drops_what_it_held(self) -> None:
        ledger = EngineStoppedLedger()
        ledger.start("r1")
        ledger.begin("r1", "a", state_url=None, total_s=None)
        ledger.end("r1", "a", stopped_s=10.0, total_s=None)
        ledger.begin("r1", "open", state_url=None, total_s=None)
        ledger.start("r1")
        assert await read(ledger, "r1") == reading_of(0.0)
        # A call that opened before the record was started is not this record's: its return counts nothing.
        ledger.end("r1", "open", stopped_s=7.0, total_s=None)
        assert await read(ledger, "r1") == reading_of(0.0)

    async def test_several_processes_write_one_rollouts_file_and_give_one_sum(self, tmp_path) -> None:
        ledger = EngineStoppedLedger(tmp_path)
        ledger.start("r1")
        with multiprocessing.get_context("spawn").Pool(4) as pool:
            pool.map_async(_append_calls, [(str(tmp_path), worker) for worker in range(4)]).get(timeout=120)
        assert await read(ledger, "r1") == reading_of(400.0)
        assert ledger.is_process_shared()
        assert [path.name for path in tmp_path.iterdir()] == ["r1.stopped.jsonl"]

    async def test_a_line_still_being_written_counts_on_the_next_read(self, tmp_path) -> None:
        ledger = EngineStoppedLedger(tmp_path)
        ledger.start("r1")
        ledger.begin("r1", "a", state_url=None, total_s=None)
        with open(tmp_path / "r1.stopped.jsonl", "a") as file:
            file.write('{"call":"a","end":{"stopped_s":7')
        reading = await read(ledger, "r1")
        assert (reading["seconds"], reading["open_calls"]) == (0.0, 1)
        with open(tmp_path / "r1.stopped.jsonl", "a") as file:
            file.write('.0,"total_s":null}}\n')
        assert await read(ledger, "r1") == reading_of(7.0)

    async def test_a_line_the_disk_cut_short_is_skipped_with_a_warning(self, tmp_path, caplog) -> None:
        ledger = EngineStoppedLedger(tmp_path)
        ledger.start("r1")
        ledger.begin("r1", "a", state_url=None, total_s=None)
        ledger.end("r1", "a", stopped_s=10.0, total_s=None)
        with open(tmp_path / "r1.stopped.jsonl", "a") as file:
            file.write('{"call":"b","begin":{"at":1.0,"pid"\n')
        ledger.begin("r1", "c", state_url=None, total_s=None)
        ledger.end("r1", "c", stopped_s=5.0, total_s=None)
        with caplog.at_level(logging.WARNING):
            assert await read(ledger, "r1") == reading_of(15.0)
        assert "is not a record line; skipped" in caplog.text

    async def test_a_call_whose_process_is_gone_is_no_longer_open(self, tmp_path, clock) -> None:
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        ledger = EngineStoppedLedger(tmp_path)
        ledger.start("r1")
        ledger.begin("r1", "mine", state_url=None, total_s=None)
        begin = {"at": 4000.0, "pid": gone.pid, "state_url": None, "total_s": None, "total_age_s": 0.0}
        with open(tmp_path / "r1.stopped.jsonl", "a") as file:
            file.write(json.dumps({"call": "of-a-dead-worker", "begin": begin}) + "\n")
        clock.t = 5007.0
        # Only this process's call is open, and it is the one the uncounted age is taken from.
        assert await read(ledger, "r1") == reading_of(0.0, open_calls=1, uncounted_age=7.0)

    def test_dropping_removes_the_rollouts_file_and_no_other(self, tmp_path) -> None:
        ledger = EngineStoppedLedger(tmp_path / "ledger")
        for rollout in ("r1", "r2"):
            ledger.start(rollout)
            ledger.begin(rollout, "a", state_url=None, total_s=None)
        ledger.forget("r1")
        ledger.forget("r1")
        assert [path.name for path in (tmp_path / "ledger").iterdir()] == ["r2.stopped.jsonl"]
        assert not ledger.started("r1") and ledger.started("r2")
        # A call that returns after the drop does not bring the file back.
        assert ledger.end("r1", "a", stopped_s=1.0, total_s=None) is False
        assert [path.name for path in (tmp_path / "ledger").iterdir()] == ["r2.stopped.jsonl"]

    @pytest.mark.parametrize("rollout_id", ["..", ".hidden", "../x", "a/b", "", "a b", "a\n"])
    @pytest.mark.parametrize("shared", [False, True])
    def test_a_rollout_id_that_is_not_one_is_refused(self, tmp_path, rollout_id, shared) -> None:
        ledger = EngineStoppedLedger(tmp_path if shared else None)
        with pytest.raises(ValueError, match="Invalid rollout id"):
            ledger.start(rollout_id)
        assert not ledger.started(rollout_id)
        assert list(tmp_path.iterdir()) == []

    def test_the_longest_rollout_key_still_names_a_file(self, tmp_path) -> None:
        # The capture key's length leaves room for `.capture.incomplete`, the longest of its capture files.
        key = "k" * (255 - len(".capture.incomplete"))
        ledger = EngineStoppedLedger(tmp_path)
        ledger.start(key)
        assert ledger.started(key)


def _append_calls(args: tuple[str, int]) -> None:
    directory, worker = args
    ledger = EngineStoppedLedger(Path(directory))
    for index in range(200):
        ledger.begin("r1", f"w{worker}-{index}", state_url=None, total_s=None)
        ledger.end("r1", f"w{worker}-{index}", stopped_s=0.5, total_s=None)


class TestRecorderWithoutAState:
    async def test_an_open_call_is_uncounted_until_its_reply_reports_its_seconds(self, clock) -> None:
        record = recorder("r1", state=False)
        clock.t = 6000.0
        call = await record.call_opened("r1", base_url=ENGINE)
        clock.t = 6255.0
        assert (await record.reading("r1")).as_dict() == reading_of(0.0, open_calls=1, uncounted_age=255.0)
        await record.call_returned("r1", call, base_url=ENGINE, reply=reply(255.0))
        assert (await record.reading("r1")).as_dict() == reading_of(255.0)

    @pytest.mark.parametrize("returned", [{"usage": {"prompt_tokens": 5}}, {"usage": {"parked_seconds": -3}}, None])
    async def test_a_reply_without_seconds_a_malformed_one_and_a_failed_call_count_zero(
        self, returned, caplog
    ) -> None:
        record = recorder("r1", state=False)
        call = await record.call_opened("r1", base_url=ENGINE)
        with caplog.at_level(logging.WARNING):
            await record.call_returned("r1", call, base_url=ENGINE, reply=returned)
        assert (await record.reading("r1")).as_dict() == reading_of(0.0)
        malformed = returned is not None and "parked_seconds" in returned["usage"]
        assert ("is not a nonnegative number" in caplog.text) == malformed

    async def test_a_rollout_without_a_record_is_not_recorded(self) -> None:
        record = recorder("r1", state=False)
        assert await record.call_opened("r2", base_url=ENGINE) is None
        await record.call_returned("r2", None, base_url=ENGINE, reply=reply(40.0))
        assert await record.reading("r2") is None
        # Nor is a call whose rollout's record was dropped while it was open.
        call = await record.call_opened("r1", base_url=ENGINE)
        record.forget("r1")
        await record.call_returned("r1", call, base_url=ENGINE, reply=reply(40.0))
        assert await record.reading("r1") is None
        record.start("r1")
        assert (await record.reading("r1")).as_dict() == reading_of(0.0)

    async def test_rollouts_are_counted_apart_and_dropped_apart(self) -> None:
        record = recorder("r1", "r2", state=False)
        for rollout, seconds in (("r1", 30.0), ("r2", 50.0)):
            call = await record.call_opened(rollout, base_url=ENGINE)
            await record.call_returned(rollout, call, base_url=ENGINE, reply=reply(seconds))
        assert ((await record.reading("r1")).seconds, (await record.reading("r2")).seconds) == (30.0, 50.0)
        record.forget("r1")
        assert await record.reading("r1") is None
        assert (await record.reading("r2")).seconds == 50.0

    async def test_without_a_state_calls_open_at_the_same_time_each_count_their_own_seconds(self) -> None:
        record = recorder("r1", state=False)
        first = await record.call_opened("r1", base_url=ENGINE)
        second = await record.call_opened("r1", base_url=ENGINE)
        await record.call_returned("r1", first, base_url=ENGINE, reply=reply(100.0))
        await record.call_returned("r1", second, base_url=ENGINE, reply=reply(100.0))
        assert (await record.reading("r1")).as_dict() == reading_of(200.0)

    def test_several_workers_need_a_shared_directory(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="engine_stopped_ledger_dir"):
            EngineStoppedRecorder(directory=None, state_path=None, state_max_age_s=1.0, num_workers=8)
        EngineStoppedRecorder(directory=str(tmp_path), state_path=None, state_max_age_s=1.0, num_workers=8)

    def test_a_rollout_id_is_checked_the_same_with_and_without_a_directory(self, tmp_path) -> None:
        for directory in (None, str(tmp_path)):
            record = recorder(state=False, directory=directory)
            record.check_rollout_id("task-7-0-a1")
            with pytest.raises(ValueError, match="Invalid rollout id"):
                record.check_rollout_id("..")

    async def test_a_call_that_cannot_be_recorded_goes_on_with_one_warning(self, tmp_path, caplog) -> None:
        record = recorder("r1", state=False, directory=str(tmp_path / "ledger"))
        # The directory turns into a file under the record: its rollout looks started, and nothing can be written.
        shutil.rmtree(tmp_path / "ledger")
        (tmp_path / "ledger").mkdir()
        (tmp_path / "ledger" / "r1.stopped.jsonl").mkdir()
        with caplog.at_level(logging.WARNING):
            first = await record.call_opened("r1", base_url=ENGINE)
            second = await record.call_opened("r1", base_url=ENGINE)
            await record.call_returned("r1", first, base_url=ENGINE, reply=reply(5.0))
        assert first is None and second is None
        assert caplog.text.count("is not recorded for its engine-stopped seconds") == 1


class TestRecorderWithAState:
    async def test_an_open_calls_seconds_so_far_are_the_difference_of_two_readings(self, engine, clock) -> None:
        engine.total = 1000.0
        record = recorder("r1", state=True)
        await record.call_opened("r1", base_url=ENGINE)
        assert (await record.reading("r1")).as_dict() == reading_of(0.0, open_calls=1)
        engine.stopped, engine.total = True, 1042.0
        clock.t += 42.0
        assert (await record.reading("r1")).as_dict() == reading_of(42.0, open_calls=1)
        engine.total = 1100.0
        clock.t += 58.0
        assert (await record.reading("r1")).as_dict() == reading_of(100.0, open_calls=1)
        # The engine runs again: the total stands, and so do the call's seconds.
        engine.stopped = False
        clock.t += 30.0
        assert (await record.reading("r1")).as_dict() == reading_of(100.0, open_calls=1)
        assert set(engine.urls) == {STATE_URL}

    async def test_two_calls_open_through_one_stop_count_it_once(self, engine, clock) -> None:
        engine.total = 1000.0
        record = recorder("r1", state=True)
        first = await record.call_opened("r1", base_url=ENGINE)
        second = await record.call_opened("r1", base_url=ENGINE)
        # Two calls that open within a reading's age read the engine once.
        assert len(engine.urls) == 1
        engine.stopped, engine.total = True, 1100.0
        clock.t += 100.0
        assert (await record.reading("r1")).as_dict() == reading_of(100.0, open_calls=2)
        await record.call_returned("r1", first, base_url=ENGINE, reply=reply(100.0))
        await record.call_returned("r1", second, base_url=ENGINE, reply=reply(100.0))
        assert (await record.reading("r1")).as_dict() == reading_of(100.0)

    async def test_calls_that_need_the_engine_read_at_the_same_moment_share_one_read(self, engine, clock) -> None:
        engine.total = 1000.0
        engine.gate = asyncio.Event()
        record = recorder("r1", state=True)
        opening = [asyncio.ensure_future(record.call_opened("r1", base_url=ENGINE)) for _ in range(5)]
        for _ in range(5):
            await asyncio.sleep(0)
        assert len(engine.urls) == 1
        engine.gate.set()
        calls = await asyncio.gather(*opening)
        assert len(engine.urls) == 1 and all(calls) and len(set(calls)) == 5
        assert (await record.reading("r1")).open_calls == 5

    async def test_a_cancelled_call_leaves_the_shared_read_to_the_others(self, engine, clock) -> None:
        engine.total = 1000.0
        engine.gate = asyncio.Event()
        record = recorder("r1", state=True)
        cancelled = asyncio.ensure_future(record.call_opened("r1", base_url=ENGINE))
        other = asyncio.ensure_future(record.call_opened("r1", base_url=ENGINE))
        for _ in range(5):
            await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        engine.gate.set()
        assert await other is not None
        assert len(engine.urls) == 1

    async def test_calls_through_different_stops_add_up_and_one_between_stops_adds_nothing(
        self, engine, clock
    ) -> None:
        engine.total = 1000.0
        record = recorder("r1", state=True)
        first = await record.call_opened("r1", base_url=ENGINE)
        engine.total = 1100.0
        clock.t += 100.0
        await record.call_returned("r1", first, base_url=ENGINE, reply=reply(100.0))
        clock.t += 5.0
        between = await record.call_opened("r1", base_url=ENGINE)
        await record.call_returned("r1", between, base_url=ENGINE, reply=reply(0.0))
        clock.t += 5.0
        second = await record.call_opened("r1", base_url=ENGINE)
        engine.total = 1160.0
        clock.t += 60.0
        assert (await record.reading("r1")).as_dict() == reading_of(160.0, open_calls=1)
        await record.call_returned("r1", second, base_url=ENGINE, reply=reply(60.0))
        assert (await record.reading("r1")).as_dict() == reading_of(160.0)

    async def test_a_call_that_returns_within_a_readings_age_reads_the_engine_no_more(self, engine, clock) -> None:
        record = recorder("r1", state=True)
        call = await record.call_opened("r1", base_url=ENGINE)
        clock.t += 0.5
        reads = len(engine.urls)
        await record.call_returned("r1", call, base_url=ENGINE, reply=reply(0.0))
        assert len(engine.urls) == reads

    async def test_a_failed_call_is_credited_by_the_state_read_when_it_returns(self, engine, clock) -> None:
        engine.total = 2000.0
        record = recorder("r1", state=True)
        call = await record.call_opened("r1", base_url=ENGINE)
        engine.total = 2300.0
        clock.t += 300.0
        reads = len(engine.urls)
        await record.call_returned("r1", call, base_url=ENGINE, reply=None)
        assert len(engine.urls) == reads + 1
        assert (await record.reading("r1")).as_dict() == reading_of(300.0)

    async def test_a_call_sent_again_after_a_stop_is_credited_by_the_state_at_its_return(self, engine, clock) -> None:
        # The model server's client gave up on an attempt that stood through a stop and sent the call again: the
        # reply is the second attempt's and reports nothing of the stop.
        engine.total = 2000.0
        record = recorder("r1", state=True)
        call = await record.call_opened("r1", base_url=ENGINE)
        engine.total = 2200.0
        clock.t += 230.0
        await record.call_returned("r1", call, base_url=ENGINE, reply=reply(0.0))
        assert (await record.reading("r1")).as_dict() == reading_of(200.0)

    async def test_a_failed_call_whose_state_read_is_cancelled_is_still_closed(self, engine, clock) -> None:
        engine.total = 4000.0
        record = recorder("r1", state=True)
        call = await record.call_opened("r1", base_url=ENGINE)
        engine.hang = True
        clock.t += 10.0
        returning = asyncio.ensure_future(record.call_returned("r1", call, base_url=ENGINE, reply=None))
        await asyncio.sleep(0.01)
        returning.cancel()
        with pytest.raises(asyncio.CancelledError):
            await returning
        engine.hang = False
        assert (await record.reading("r1")).open_calls == 0

    async def test_a_call_placed_by_an_older_reading_is_never_credited_too_little(self, engine, clock) -> None:
        engine.total = 3000.0
        record = recorder("r1", state=True)
        first = await record.call_opened("r1", base_url=ENGINE)
        await record.call_returned("r1", first, base_url=ENGINE, reply=reply(0.0))
        # The engine stops right after that reading; a call opens 0.6 s later and takes the reading as it is.
        clock.t += 0.6
        engine.stopped, engine.total = True, 3000.6
        reads = len(engine.urls)
        late = await record.call_opened("r1", base_url=ENGINE)
        assert len(engine.urls) == reads
        clock.t += 50.0
        engine.total = 3050.6
        await record.call_returned("r1", late, base_url=ENGINE, reply=reply(50.0))
        assert 50.0 <= (await record.reading("r1")).seconds <= 50.6 + 1e-9

    async def test_overlapping_calls_one_placed_low_are_not_credited_less_than_their_true_seconds(self) -> None:
        ledger = EngineStoppedLedger()
        ledger.start("r1")
        # A truly covers 100 to 200 of the engine's total and B 150 to 250: 150 s together. B is placed 0.5 s low.
        ledger.begin("r1", "A", state_url=STATE_URL, total_s=100.0, total_age_s=0.0)
        ledger.begin("r1", "B", state_url=STATE_URL, total_s=149.5, total_age_s=0.5)
        ledger.end("r1", "A", stopped_s=100.0, total_s=None)
        ledger.end("r1", "B", stopped_s=100.0, total_s=None)
        assert 150.0 <= (await rollout_engine_stopped_reading(ledger, None, "r1")).seconds <= 150.5

    async def test_a_call_that_reports_zero_adds_nothing_however_old_its_reading(self, engine, clock) -> None:
        engine.total = 3000.0
        record = recorder("r1", state=True)
        for _ in range(3):
            call = await record.call_opened("r1", base_url=ENGINE)
            clock.t += 0.4
            await record.call_returned("r1", call, base_url=ENGINE, reply=reply(0.0))
        assert (await record.reading("r1")).as_dict() == reading_of(0.0)

    async def test_an_engine_without_the_route_gives_the_reply_only_form_and_is_not_asked_at_once_again(
        self, engine, clock
    ) -> None:
        engine.status = 404
        record = recorder("r1", state=True)
        first = await record.call_opened("r1", base_url=ENGINE)
        await record.call_opened("r1", base_url=ENGINE)
        clock.t += 4.0
        assert (await record.reading("r1")).as_dict() == reading_of(0.0, open_calls=2, uncounted_age=4.0)
        assert len(engine.urls) == 1
        await record.call_returned("r1", first, base_url=ENGINE, reply=reply(30.0))
        assert (await record.reading("r1")).as_dict() == reading_of(30.0, open_calls=1, uncounted_age=4.0)
        assert len(engine.urls) == 1

    async def test_an_engine_that_cannot_be_read_now_leaves_its_open_calls_uncounted(self, engine, clock) -> None:
        engine.total = 1000.0
        record = recorder("r1", state=True)
        await record.call_opened("r1", base_url=ENGINE)
        engine.status = None
        clock.t += 20.0
        assert (await record.reading("r1")).as_dict() == reading_of(0.0, open_calls=1, uncounted_age=20.0)
        engine.status, engine.total = 200, 1015.0
        clock.t += 1.0
        assert (await record.reading("r1")).as_dict() == reading_of(15.0, open_calls=1)

    async def test_each_engine_has_its_own_total(self, engine, clock) -> None:
        engine.total = 1000.0
        record = recorder("r1", state=True)
        first = await record.call_opened("r1", base_url=ENGINE)
        other = await record.call_opened("r1", base_url="http://other:5000/v1")
        assert engine.urls == [STATE_URL, "http://other:5000/v1/parked_clock"]
        await record.call_returned("r1", first, base_url=ENGINE, reply=reply(40.0))
        await record.call_returned("r1", other, base_url="http://other:5000/v1", reply=reply(40.0))
        # The same stretch of two engines' totals is two stretches: the engines do not share a total.
        assert (await record.reading("r1")).as_dict() == reading_of(80.0)

    async def test_a_rollout_without_a_record_reads_no_engine(self, engine) -> None:
        record = recorder(state=True)
        assert await record.call_opened("r1", base_url=ENGINE) is None
        assert engine.urls == []
