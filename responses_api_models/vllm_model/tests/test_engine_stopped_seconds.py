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
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from aiohttp import ClientConnectionError
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pytest import MonkeyPatch, approx, raises

import nemo_gym.client.server_client
from nemo_gym.client import NeMoGymAsyncOpenAI, ServerClient
from nemo_gym.core import rollout_context
from nemo_gym.models import engine_stopped
from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig


ENGINE = "http://engine:5000/v1"
NO_CALLS = {"seconds": 0.0, "open_calls": 0, "uncounted_open_call_age_s": None}


def _server(monkeypatch: MonkeyPatch, **settings: Any) -> VLLMModel:
    monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", MagicMock(return_value={}))
    config = VLLMModelConfig(
        host="0.0.0.0",
        port=8081,
        base_url=ENGINE,
        api_key="dummy_key",  # pragma: allowlist secret
        model="dummy_model",
        entrypoint="",
        name="",
        return_token_id_information=False,
        uses_reasoning_parser=False,
        **settings,
    )
    return VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))


def _client() -> MagicMock:
    return MagicMock(spec=NeMoGymAsyncOpenAI, base_url=ENGINE)


async def _reply(seconds: float | None) -> dict[str, Any]:
    usage = {"prompt_tokens": 3} if seconds is None else {"prompt_tokens": 3, "parked_seconds": seconds}
    return {"id": "chatcmpl-1", "choices": [], "usage": usage}


async def _no_record(server: VLLMModel, rollout_id: str) -> bool:
    with raises(HTTPException) as refused:
        await server.engine_stopped_seconds(rollout_id)
    return refused.value.status_code == 404


async def test_engine_stopped_seconds_are_off_by_default(monkeypatch: MonkeyPatch) -> None:
    server = _server(monkeypatch)
    assert server._engine_stopped is None
    with rollout_context("r1"):
        reply = await server._call_endpoint(_client(), _reply(40.0))
    assert reply["usage"]["parked_seconds"] == 40.0
    paths = {route.path for route in server.setup_webserver().routes}
    assert not any("engine_stopped" in path for path in paths)


async def test_the_engine_calls_of_a_rollout_with_a_record_are_recorded_and_answered_for(
    monkeypatch: MonkeyPatch,
) -> None:
    server = _server(monkeypatch, engine_stopped_seconds=True)
    client = _client()
    assert await server.start_engine_stopped_seconds("r1") == {}
    assert await server.start_engine_stopped_seconds("r2") == {}
    with rollout_context("r1"):
        first = await server._call_endpoint(client, _reply(40.0))
        await server._call_endpoint(client, _reply(None))
        await server._call_endpoint(client, _reply(15.5))
    with rollout_context("r2"):
        await server._call_endpoint(client, _reply(7.0))
    # The engine's reply reaches the caller as the engine gave it.
    assert first == await _reply(40.0)
    assert await server.engine_stopped_seconds("r1") == {**NO_CALLS, "seconds": 55.5}
    assert await server.engine_stopped_seconds("r2") == {**NO_CALLS, "seconds": 7.0}


async def test_a_rollout_without_a_record_is_not_recorded_and_answers_404(monkeypatch: MonkeyPatch) -> None:
    server = _server(monkeypatch, engine_stopped_seconds=True)
    with rollout_context("r1"):
        reply = await server._call_endpoint(_client(), _reply(40.0))
    assert reply["usage"]["parked_seconds"] == 40.0
    assert await _no_record(server, "r1")
    # A record started afterwards holds nothing of the calls before it.
    await server.start_engine_stopped_seconds("r1")
    assert await server.engine_stopped_seconds("r1") == NO_CALLS


async def test_a_call_outside_a_rollout_is_not_recorded(monkeypatch: MonkeyPatch) -> None:
    server = _server(monkeypatch, engine_stopped_seconds=True)
    server._engine_stopped = MagicMock(wraps=server._engine_stopped)
    assert (await server._call_endpoint(_client(), _reply(40.0)))["usage"]["parked_seconds"] == 40.0
    server._engine_stopped.call_opened.assert_not_called()


async def test_an_open_call_is_reported_as_open_and_closed_when_it_returns(monkeypatch: MonkeyPatch) -> None:
    server = _server(monkeypatch, engine_stopped_seconds=True)
    await server.start_engine_stopped_seconds("r1")
    release = asyncio.Event()

    async def held() -> dict[str, Any]:
        await release.wait()
        return await _reply(120.0)

    with rollout_context("r1"):
        call = asyncio.create_task(server._call_endpoint(_client(), held()))
    await asyncio.sleep(0.01)
    reading = await server.engine_stopped_seconds("r1")
    assert (reading["seconds"], reading["open_calls"]) == (0.0, 1)
    assert 0 < reading["uncounted_open_call_age_s"] < 60
    release.set()
    await call
    assert await server.engine_stopped_seconds("r1") == {**NO_CALLS, "seconds": 120.0}


async def test_a_failed_call_is_closed_and_its_error_passes_on(monkeypatch: MonkeyPatch) -> None:
    server = _server(monkeypatch, engine_stopped_seconds=True)
    await server.start_engine_stopped_seconds("r1")

    async def failing() -> dict[str, Any]:
        raise ClientConnectionError("engine gone")

    with rollout_context("r1"), raises(ClientConnectionError, match="engine gone"):
        await server._call_endpoint(_client(), failing())
    assert await server.engine_stopped_seconds("r1") == NO_CALLS


async def test_a_cancelled_call_is_closed(monkeypatch: MonkeyPatch) -> None:
    server = _server(monkeypatch, engine_stopped_seconds=True)
    await server.start_engine_stopped_seconds("r1")

    async def never() -> dict[str, Any]:
        await asyncio.Event().wait()
        return {}

    with rollout_context("r1"):
        call = asyncio.create_task(server._call_endpoint(_client(), never()))
    await asyncio.sleep(0.01)
    assert (await server.engine_stopped_seconds("r1"))["open_calls"] == 1
    call.cancel()
    with raises(asyncio.CancelledError):
        await call
    assert await server.engine_stopped_seconds("r1") == NO_CALLS


async def test_an_engine_call_cancelled_before_it_starts_is_closed_unrun(monkeypatch: MonkeyPatch) -> None:
    server = _server(monkeypatch, engine_stopped_seconds=True)
    server._engine_stopped.call_opened = AsyncMock(side_effect=asyncio.CancelledError)
    call = _reply(1.0)
    with rollout_context("r1"), raises(asyncio.CancelledError):
        await server._call_endpoint(_client(), call)
    # Closed, so Python does not report a coroutine that was never awaited.
    assert call.cr_frame is None


async def test_the_engines_state_route_gives_an_open_calls_seconds_so_far(monkeypatch: MonkeyPatch) -> None:
    state = {"stopped": False, "stopped_seconds_total": 1000.0}
    urls = []

    async def read_state(url: str, *, timeout_s: float = 5.0) -> engine_stopped.EngineStoppedState:
        urls.append(url)
        return engine_stopped.EngineStoppedState(
            stopped=state["stopped"], total_s=state["stopped_seconds_total"], read_at=engine_stopped.monotonic()
        )

    monkeypatch.setattr(engine_stopped, "read_engine_stopped_state", read_state)
    server = _server(monkeypatch, engine_stopped_seconds=True, engine_stopped_state_path="/v1/parked_clock")
    await server.start_engine_stopped_seconds("r1")
    release = asyncio.Event()

    async def held() -> dict[str, Any]:
        await release.wait()
        return await _reply(250.0)

    with rollout_context("r1"):
        call = asyncio.create_task(server._call_endpoint(_client(), held()))
    await asyncio.sleep(0.01)
    state.update(stopped=True, stopped_seconds_total=1250.0)
    assert await server.engine_stopped_seconds("r1") == {**NO_CALLS, "seconds": 250.0, "open_calls": 1}
    release.set()
    await call
    # The reading that placed the call was a moment old when the call opened, and the call is given that much room.
    assert await server.engine_stopped_seconds("r1") == {**NO_CALLS, "seconds": approx(250.0, abs=0.5)}
    assert (await server.engine_stopped_seconds("r1"))["seconds"] >= 250.0
    assert set(urls) == {"http://engine:5000/v1/parked_clock"}


async def test_dropping_a_rollouts_record_ends_its_recording(monkeypatch: MonkeyPatch) -> None:
    server = _server(monkeypatch, engine_stopped_seconds=True)
    for rollout in ("r1", "r2"):
        await server.start_engine_stopped_seconds(rollout)
    with rollout_context("r1"):
        await server._call_endpoint(_client(), _reply(40.0))
    with rollout_context("r2"):
        await server._call_endpoint(_client(), _reply(7.0))
    assert await server.forget_engine_stopped_seconds("r1") == {}
    assert await _no_record(server, "r1")
    assert await server.engine_stopped_seconds("r2") == {**NO_CALLS, "seconds": 7.0}
    with rollout_context("r1"):
        await server._call_endpoint(_client(), _reply(9.0))
    assert await _no_record(server, "r1")
    # Started again, the record counts from there.
    await server.start_engine_stopped_seconds("r1")
    with rollout_context("r1"):
        await server._call_endpoint(_client(), _reply(3.0))
    assert await server.engine_stopped_seconds("r1") == {**NO_CALLS, "seconds": 3.0}


async def test_several_workers_share_the_record_in_a_directory(monkeypatch: MonkeyPatch, tmp_path) -> None:
    with raises(ValueError, match="engine_stopped_ledger_dir"):
        _server(monkeypatch, engine_stopped_seconds=True, num_workers=4)
    settings = {"engine_stopped_seconds": True, "num_workers": 4, "engine_stopped_ledger_dir": str(tmp_path)}
    # Two servers stand for two workers of one: each has its own memory and both name the directory.
    one, other = _server(monkeypatch, **settings), _server(monkeypatch, **settings)
    await one.start_engine_stopped_seconds("r1")
    with rollout_context("r1"):
        await one._call_endpoint(_client(), _reply(40.0))
        await other._call_endpoint(_client(), _reply(2.5))
    assert await one.engine_stopped_seconds("r1") == {**NO_CALLS, "seconds": 42.5}
    assert await other.engine_stopped_seconds("r1") == {**NO_CALLS, "seconds": 42.5}
    await other.forget_engine_stopped_seconds("r1")
    assert await _no_record(one, "r1")
    assert list(tmp_path.iterdir()) == []


async def test_a_rollout_id_that_is_not_one_is_refused_with_400(monkeypatch: MonkeyPatch, tmp_path) -> None:
    for settings in ({}, {"engine_stopped_ledger_dir": str(tmp_path)}):
        server = _server(monkeypatch, engine_stopped_seconds=True, **settings)
        handlers = (
            server.start_engine_stopped_seconds,
            server.engine_stopped_seconds,
            server.forget_engine_stopped_seconds,
        )
        for handler in handlers:
            with raises(HTTPException) as refused:
                await handler("..")
            assert refused.value.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_the_routes_answer_over_http(monkeypatch: MonkeyPatch) -> None:
    server = _server(monkeypatch, engine_stopped_seconds=True)
    client = TestClient(server.setup_webserver())
    assert client.get("/engine_stopped_seconds/task-7-0-a1").status_code == 404
    started = client.put("/engine_stopped_seconds/task-7-0-a1")
    assert (started.status_code, started.json()) == (200, {})
    read = client.get("/engine_stopped_seconds/task-7-0-a1")
    assert (read.status_code, read.json()) == (200, NO_CALLS)
    server._engine_stopped.reading = AsyncMock(
        return_value=engine_stopped.EngineStoppedReading(seconds=12.5, open_calls=1, uncounted_open_call_age_s=3.0)
    )
    read = client.get("/engine_stopped_seconds/task-7-0-a1")
    assert read.json() == {"seconds": 12.5, "open_calls": 1, "uncounted_open_call_age_s": 3.0}
    server._engine_stopped.reading.assert_awaited_once_with("task-7-0-a1")
    dropped = client.delete("/engine_stopped_seconds/task-7-0-a1")
    assert (dropped.status_code, dropped.json()) == (200, {})
