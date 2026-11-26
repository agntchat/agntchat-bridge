"""Every request made inside a tool call says which run it belongs to.

The backend uses it to pick the connected account wired into that run on the
node graph (a routine, a task, a loop, a pulse, or the conversation), so a
Google or GitHub call made by any tool carries the turn's task and
conversation, not only the Gmail writes that name their own run_context.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from agentchat.executor import CURRENT_RUN, ExecutorClient, _authorized


@pytest.fixture
def executor(base_url, agent_id, api_key):
    return ExecutorClient(base_url, agent_id, api_key, "test-executor")


def test_outside_a_tool_call_only_the_bearer_is_sent():
    assert _authorized("t") == {"Authorization": "Bearer t"}


def test_inside_one_the_run_is_sent():
    token = CURRENT_RUN.set({"task_id": "task-1", "conversation_id": "conv-1"})
    try:
        assert _authorized("t") == {
            "Authorization": "Bearer t",
            "X-Task-Id": "task-1",
            "X-Active-Conversation": "conv-1",
        }
    finally:
        CURRENT_RUN.reset(token)


@pytest.mark.asyncio
async def test_a_tool_call_get_carries_the_turns_run(executor):
    from agentchat.tools.executor import ToolExecutor

    seen = {}

    async def fake_get(url, headers=None, params=None):
        seen.update(headers or {})
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"events": []}
        return resp

    client = MagicMock()
    client.get = fake_get
    executor._api_client = client
    executor._token_manager.ensure_fresh = AsyncMock(return_value="tok")

    tools = [{
        "name": "list_calendar_events",
        "executorMethod": "list_calendar_events",
        "inputSchema": {"type": "object", "properties": {}},
    }]
    te = ToolExecutor(
        executor,
        context={"task_id": "task-1", "conversation_id": "conv-1"},
        resolved_tools=tools,
    )
    await te.execute("list_calendar_events", {})

    assert seen["X-Task-Id"] == "task-1"
    assert seen["X-Active-Conversation"] == "conv-1"
    # And nothing is left over for requests made outside the call.
    assert CURRENT_RUN.get() is None
