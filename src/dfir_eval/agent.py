"""The investigation agent: a small ReAct-style loop over the log store.

The agent is given one question (seed alert + prompt) and the two tools:
  * query_logs      -- read the store (see logstore.TOOL_SPEC)
  * submit_answer   -- terminate with a final answer string

It runs until it submits an answer or hits max_steps. The full trajectory is
captured so failures can be diagnosed later ("did it query the wrong surface?
never pivot to network? read the wrong field?") -- that diagnosis is exactly the
Profile-2 skill this project is meant to demonstrate.

For the mock clients the loop is trivial (they submit immediately). For a real
model it drives the genuine tool-use conversation.
"""

from __future__ import annotations

import json
from typing import Any

from .logstore import LogStore, TOOL_SPEC
from .models import ModelClient

SUBMIT_TOOL = {
    "name": "submit_answer",
    "description": "Submit your final answer to the investigation question. "
                   "Provide the single atomic value asked for (e.g. an IP, a "
                   "process name). Call this exactly once when confident.",
    "input_schema": {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    },
}

SYSTEM = (
    "You are a DFIR analyst agent. You investigate a security incident by querying "
    "log surfaces (auth, process, network) and reconstructing what happened. "
    "Start by sampling each surface to learn the schema, then filter and pivot "
    "across surfaces to follow the chain of evidence. Answer only from the logs; "
    "do not guess from prior knowledge. When certain, call submit_answer with the "
    "single value requested."
)


def _render_question(question: dict) -> str:
    return (f"{question['context']}\n\nQUESTION: {question['prompt']}\n"
            "Investigate using query_logs, then call submit_answer.")


def run_agent(model: ModelClient, store: LogStore, question: dict,
              max_steps: int = 12) -> dict:
    """Return {"answer": str|None, "steps": int, "trajectory": [...]}"""
    tools = [TOOL_SPEC, SUBMIT_TOOL]
    trajectory: list[dict] = []

    # We pass a hint field the mocks read; real API ignores unknown keys because
    # we strip non-role messages in AnthropicClient.respond.
    messages: list[dict] = [
        {"role": "user", "content": _render_question(question),
         "_pending_answer_kind": question["answer_kind"]},
    ]

    for step in range(max_steps):
        out = model.respond(messages, tools)
        trajectory.append({"step": step, "text": out.get("text", ""),
                           "tool_calls": out.get("tool_calls", [])})

        tool_calls = out.get("tool_calls", [])
        if not tool_calls:
            # model answered in free text; treat text as the answer of last resort
            return {"answer": out.get("text", "").strip() or None,
                    "steps": step + 1, "trajectory": trajectory}

        # record the assistant turn for the API history
        messages.append({"role": "assistant",
                         "content": out.get("raw").content if out.get("raw") else out.get("text", "")})

        tool_results = []
        for call in tool_calls:
            if call["name"] == "submit_answer":
                ans = str(call["input"].get("answer", "")).strip()
                return {"answer": ans, "steps": step + 1, "trajectory": trajectory}
            if call["name"] == "query_logs":
                try:
                    rows = store.query(**call["input"])
                    content = json.dumps(rows[:20])
                except Exception as e:  # noqa: BLE001 - surface errors back to the agent
                    content = f"ERROR: {e}"
                tool_results.append({"type": "tool_result",
                                     "tool_use_id": call["id"], "content": content})

        messages.append({"role": "user", "content": tool_results,
                         "_pending_answer_kind": question["answer_kind"]})

    return {"answer": None, "steps": max_steps, "trajectory": trajectory}
