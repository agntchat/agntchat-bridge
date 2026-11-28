"""A task that is a run of a step on the node graph can carry `lentTools`:
definitions of tools wired into that step, lent to the agent for that run.

The bridge adds them to that turn's tools and to no other turn's. Its own
tool list (`resolved_tools`, read from the profile) is the agent's, the same
in everything it does; a lent tool must never get into it, or a tool plugged
in for one step would be the agent's in every chat.

These pin the helper that reads the field, and guard the call site: the
turn's lists are built from copies, and the agent's are passed to nothing
that would keep the lent ones.
"""

import agent_bridge
from agent_bridge import (
    _lent_tools,
    _resolved_tools_to_anthropic,
    _resolved_tools_to_openai,
    _tool_def_name,
)

OWN = [
    {"name": "send_message", "description": "d", "inputSchema": {"type": "object"}},
    {"name": "create_task", "description": "d", "inputSchema": {"type": "object"}},
]

SEND_EMAIL = {
    "name": "send_email",
    "description": "Send an email",
    "inputSchema": {"type": "object", "properties": {"to": {"type": "string"}}},
    "executorMethod": "send_email",
    "category": "integration",
    "scope": "agent",
}
LIST_EMAILS = {
    "name": "list_emails",
    "description": "List emails",
    "inputSchema": {"type": "object"},
    "executorMethod": "list_emails",
    "category": "integration",
    "scope": "agent",
}


def test_what_the_server_lent_is_read_in_order():
    lent = _lent_tools({"lentTools": [SEND_EMAIL, LIST_EMAILS]}, OWN)
    assert [t["name"] for t in lent] == ["send_email", "list_emails"]


def test_no_field_lends_nothing():
    assert _lent_tools({}, OWN) == []
    assert _lent_tools(None, OWN) == []
    assert _lent_tools({"lentTools": None}, OWN) == []
    assert _lent_tools({"lentTools": []}, OWN) == []
    assert _lent_tools({"lentTools": "send_email"}, OWN) == []


def test_a_tool_the_agent_has_anyway_is_not_lent_twice():
    own = OWN + [SEND_EMAIL]
    lent = _lent_tools({"lentTools": [SEND_EMAIL, LIST_EMAILS]}, own)
    assert [t["name"] for t in lent] == ["list_emails"]


def test_one_sent_twice_is_lent_once():
    lent = _lent_tools({"lentTools": [SEND_EMAIL, dict(SEND_EMAIL)]}, OWN)
    assert [t["name"] for t in lent] == ["send_email"]


def test_malformed_entries_are_skipped_not_advertised():
    lent = _lent_tools(
        {"lentTools": ["send_email", None, {}, {"name": ""}, {"name": 7}, LIST_EMAILS]},
        OWN,
    )
    assert [t["name"] for t in lent] == ["list_emails"]


def test_native_server_tools_are_not_lendable():
    web = {"name": "web_search", "category": "server_tool", "executorConfig": {}}
    assert _lent_tools({"lentTools": [web]}, OWN) == []


def test_the_agents_own_list_is_left_as_it_was():
    own = list(OWN)
    before = [dict(t) for t in own]
    _lent_tools({"lentTools": [SEND_EMAIL]}, own)
    assert own == before


def test_lent_tools_convert_to_both_def_shapes():
    """They are advertised like any tool: native defs in either wire shape."""
    lent = _lent_tools({"lentTools": [SEND_EMAIL]}, OWN)
    assert [_tool_def_name(d) for d in _resolved_tools_to_openai(lent)] == ["send_email"]
    assert [_tool_def_name(d) for d in _resolved_tools_to_anthropic(lent)] == ["send_email"]


def test_the_turn_gets_copies_and_the_agents_lists_are_never_extended():
    """Guard the call site, not just the helper.

    The whole point is that nothing lent outlives the turn. That holds only
    while the turn's lists are new lists (`list(...) + lent`) and the agent's
    own (`resolved_tools`, `_tool_defs`) are never mutated in place with what
    was lent. Re-inlining an `.extend(_lent)` / `+=` on either would make a
    tool wired into one step the agent's for good, with every helper test
    above still passing.
    """
    src = open(agent_bridge.__file__, encoding="utf-8").read()
    assert "run_resolved_tools = list(resolved_tools or []) + _lent" in src
    assert "turn_resolved_tools = list(turn_resolved_tools or []) + _lent" in src
    assert "turn_tool_defs = list(turn_tool_defs or []) + _lent_defs" in src
    for forbidden in (
        "resolved_tools.extend(_lent",
        "resolved_tools += _lent",
        "_tool_defs.extend(_lent",
        "_tool_defs += _lent",
        "resolved_tools.append(",
    ):
        assert forbidden not in src, forbidden


def test_both_mcp_anchors_of_a_task_take_the_runs_tools():
    """A CLI backend lists tools from the MCP context, not from the native defs.

    If a task's `_update_mcp_context` calls stopped passing `tools=_mcp_tools`,
    a Claude or Codex CLI agent would be told in its prompt that it has the
    lent tool and then not find it.
    """
    src = open(agent_bridge.__file__, encoding="utf-8").read()
    assert src.count("tools=_mcp_tools,") == 2
