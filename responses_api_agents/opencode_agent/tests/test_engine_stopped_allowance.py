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
"""``engine_stopped_allowance_seconds``: the time limit of a sandbox session leaves out engine-stopped seconds."""

import json
import logging
import re
from contextlib import asynccontextmanager
from time import monotonic
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from fastapi.testclient import TestClient

from nemo_gym.agents.utils import sandbox_session
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import (  # noqa: F401
    capture_observations,
    close_body,
    seed,
    setup,
)


# The capture key of the rollout attempt that ``seed`` names, which the session's model calls carry.
ROLLOUT = "opencode-smoke-a2"
# The agent's calls to the Model Server's record, each over the control pool.
START_RECORD, READ_RECORD, DROP_RECORD = (
    call(server_name="policy", url_path=f"/engine_stopped_seconds/{ROLLOUT}", method=method, _control=True)
    for method in ("PUT", "GET", "DELETE")
)


class _Reply:
    """A Model Server reply as the agent reads it."""

    ok = True
    status = 200

    def __init__(self, body: dict[str, Any]) -> None:
        self._body = json.dumps(body).encode()

    async def read(self) -> bytes:
        return self._body


def _reading(seconds: float, *, uncounted_age: float | None = None) -> _Reply:
    open_calls = 0 if uncounted_age is None else 1
    return _Reply({"seconds": seconds, "open_calls": open_calls, "uncounted_open_call_age_s": uncounted_age})


def _with_allowance(
    agent, sandbox, *, allowance: float = 600.0, stopped_seconds: float = 0.0, failing: tuple[str, ...] = ()
) -> None:
    """Set the allowance, on a provider that can end a running harness, with a Model Server that keeps the record.

    The Model Server reads ``stopped_seconds`` for the rollout, and fails the calls of the methods in ``failing``.
    """
    agent.config.engine_stopped_allowance_seconds = allowance
    sandbox.uploads_independent_of_execs = True

    async def request(*, method: str, **_: Any) -> _Reply:
        if method in failing:
            raise RuntimeError("model server down")
        return _reading(stopped_seconds) if method == "GET" else _Reply({})

    agent.server_client.request = AsyncMock(side_effect=request)


def _record_calls(agent) -> list[Any]:
    return [made for made in agent.server_client.request.await_args_list if "engine_stopped" in str(made)]


def _launch_timeout(sandbox) -> float:
    return float(re.search(r"--timeout (\S+) ", sandbox.launch.await_args.kwargs["command"]).group(1))


def _run_session(agent, *, expected_status: str = "completed") -> dict[str, Any]:
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        result = client.post(f"/ng-rollout/{ROLLOUT}/v1/responses", json={"input": "Fix the code"})
        assert result.status_code == 200, result.text
        assert result.json()["status"] == expected_status
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        assert closed.status_code == 200, closed.text
    return result.json()


def test_without_the_setting_the_launch_is_bounded_by_timeout_and_no_record_is_kept(setup):
    agent, sandbox = setup
    _run_session(agent)
    assert 0 < _launch_timeout(sandbox) <= agent.config.timeout
    assert _record_calls(agent) == []


def test_the_allowance_adds_to_the_harness_bound_and_frames_the_activation_with_the_record(setup):
    agent, sandbox = setup
    _with_allowance(agent, sandbox, allowance=600.0)
    _run_session(agent)
    # The supervisor's own bound is what is left of ``timeout`` plus the allowance; the agent keeps the limit.
    assert agent.config.timeout + 600.0 - 5 < _launch_timeout(sandbox) <= agent.config.timeout + 600.0
    # The Model Server's record is started before the activation and dropped after it; a harness that finished
    # before its limit is never read for.
    assert _record_calls(agent) == [START_RECORD, DROP_RECORD]


@pytest.mark.parametrize("stopped_seconds", [0.0, 1.0])
def test_engine_stopped_seconds_are_left_out_of_the_time_limit(setup, tmp_path, monkeypatch, stopped_seconds):
    agent, sandbox = setup
    monkeypatch.setattr(sandbox_session, "_ENGINE_STOPPED_RECHECK_S", 0.02)
    # Long enough for a loaded runner to stage the activation: staging spends the same budget.
    agent.config.timeout = 3
    _with_allowance(agent, sandbox, allowance=30.0, stopped_seconds=stopped_seconds)
    capture_observations(sandbox, tmp_path)
    # The harness runs until its supervisor sees the expire marker, and then ends as at its time limit.
    sandbox.blocked = True
    ended_at = []
    plain_upload = sandbox.upload

    async def upload(source, destination):
        await plain_upload(source, destination)
        if destination.endswith("/expire.request"):
            ended_at.append(monotonic())
            sandbox.result.update(timed_out=True, return_code=-9)
            sandbox.exited.set()

    sandbox.upload = upload
    started_at = monotonic()
    body = _run_session(agent, expected_status="incomplete")
    # The limit of 3 s moved by the seconds the model calls stood stopped, and the harness ended as at a timeout:
    # nothing marks it as a stop somebody asked for.
    assert len(ended_at) == 1 and ended_at[0] - started_at >= 3.0 + stopped_seconds
    assert "ng_rollout_stop" not in (body.get("metadata") or {})
    # Started, read when the limit fell and, if that moved it, once more when it fell again, then dropped.
    readings = [READ_RECORD] * (2 if stopped_seconds else 1)
    assert _record_calls(agent) == [START_RECORD, *readings, DROP_RECORD]


def test_a_record_that_cannot_be_started_leaves_the_activation_without_the_allowance(setup, caplog):
    agent, sandbox = setup
    _with_allowance(agent, sandbox, allowance=600.0, failing=("PUT",))
    with caplog.at_level(logging.WARNING, logger="responses_api_agents.opencode_agent.app"):
        _run_session(agent)
    assert 0 < _launch_timeout(sandbox) <= agent.config.timeout
    assert "runs without its engine-stopped allowance" in caplog.text
    assert "RuntimeError: model server down" in caplog.text
    # Nothing was started, so nothing is dropped afterwards.
    assert _record_calls(agent) == [START_RECORD]


def test_a_record_that_cannot_be_dropped_afterwards_does_not_fail_the_activation(setup):
    agent, sandbox = setup
    _with_allowance(agent, sandbox, allowance=600.0, failing=("DELETE",))
    _run_session(agent)
    assert _record_calls(agent) == [START_RECORD, DROP_RECORD]


async def test_the_model_servers_reading_is_taken_onto_the_agents_clock(setup):
    agent, sandbox = setup
    _with_allowance(agent, sandbox)
    agent.server_client.request = AsyncMock(return_value=_reading(12.5, uncounted_age=30.0))
    before = monotonic()
    reading = await agent._engine_stopped_seconds(ROLLOUT)
    after = monotonic()
    assert reading.seconds == 12.5
    # A call 30 s old when the Model Server answered opened no earlier than 30 s before it was asked.
    assert before - 30.0 <= reading.uncounted_call_opened_at <= after - 30.0
    agent.server_client.request = AsyncMock(return_value=_reading(4.0))
    reading = await agent._engine_stopped_seconds(ROLLOUT)
    assert (reading.seconds, reading.uncounted_call_opened_at) == (4.0, None)
    assert _record_calls(agent) == [READ_RECORD]


class _Participant:
    """A checkpoint participant with no checkpoint in progress, for which every session is open."""

    @asynccontextmanager
    async def seeding(self, session_key: str, episode_id: Any) -> Any:
        yield

    def check_session(self, session_key: str, episode_id: Any) -> None:
        pass

    def answered_from_saved_reply(self, session_key: str, episode_id: Any) -> None:
        pass

    @asynccontextmanager
    async def activation(self, session_key: str, episode_id: Any, *, index: int | None = None) -> Any:
        yield MagicMock()

    async def wait_open(self) -> None:
        pass

    async def close_session(self, session_key: str) -> bool:
        return True


def test_the_allowance_is_refused_for_a_session_that_checkpoints_pause(setup):
    agent, sandbox = setup
    _with_allowance(agent, sandbox)
    agent._checkpoint_participant = _Participant()
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
    assert created.status_code == 422
    assert created.json()["detail"] == (
        "engine_stopped_allowance_seconds is not supported for a session that checkpoints pause"
    )
    sandbox.exec.assert_not_awaited()
    assert _record_calls(agent) == []


def test_the_allowance_is_refused_on_a_provider_whose_uploads_wait_for_the_harness(setup):
    agent, sandbox = setup
    _with_allowance(agent, sandbox)
    sandbox.uploads_independent_of_execs = False
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
    assert created.status_code == 422
    assert created.json()["detail"] == (
        "engine_stopped_allowance_seconds needs a sandbox provider whose file uploads do not wait for the running "
        "harness"
    )
    # Refused before anything ran in the borrowed sandbox, which is handed back.
    sandbox.exec.assert_not_awaited()
    sandbox.disconnect.assert_awaited_once()
    assert _record_calls(agent) == []
