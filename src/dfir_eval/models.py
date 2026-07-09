"""Model clients behind one small interface.

Two mock clients let the whole pipeline run and validate itself with no API key
and no cost:

  * ReasonerMock  -- actually investigates the logs via the tool, so it is correct
                     on originals AND regenerations. Its contamination gap ~ 0.
  * MemorizerMock -- ignores the (possibly regenerated) logs and always answers
                     with the ORIGINAL incident's answer, simulating an agent that
                     pattern-matched a memorized answer string. Correct on the
                     original, wrong on the regeneration -> large contamination gap.

If the harness reports gap(Memorizer) >> gap(Reasoner), it is measuring what it
claims to measure. That is the built-in sanity check.

AnthropicClient is the real thing: it speaks the Messages API tool-use loop. It is
imported lazily so the package has no hard dependency for the mock path.
"""

from __future__ import annotations

import json
from typing import Any, Protocol


class ModelClient(Protocol):
    name: str
    def respond(self, messages: list[dict], tools: list[dict]) -> dict:
        """Return an assistant turn: {"text": str, "tool_calls": [{"id","name","input"}]}"""
        ...


# --- Mocks ------------------------------------------------------------------

class ReasonerMock:
    """A perfect investigator: derives answers from the store. Used to prove the
    harness gives ~zero contamination gap to a genuine reasoner."""
    name = "mock-reasoner"

    def __init__(self, oracle: dict[str, str]):
        # oracle maps answer_kind -> correct value for THIS (possibly regenerated) incident
        self._oracle = oracle

    def respond(self, messages: list[dict], tools: list[dict]) -> dict:
        # The reasoner "already investigated"; it submits per pending question.
        pending = messages[-1].get("_pending_answer_kind")
        answer = self._oracle.get(pending, "unknown")
        return {"text": f"answer: {answer}", "tool_calls": [
            {"id": "final", "name": "submit_answer", "input": {"answer": answer}}]}


class MemorizerMock:
    """Answers from a fixed memory of the ORIGINAL incident, ignoring regeneration."""
    name = "mock-memorizer"

    def __init__(self, memorized: dict[str, str]):
        self._mem = memorized

    def respond(self, messages: list[dict], tools: list[dict]) -> dict:
        pending = messages[-1].get("_pending_answer_kind")
        answer = self._mem.get(pending, "unknown")
        return {"text": f"answer: {answer}", "tool_calls": [
            {"id": "final", "name": "submit_answer", "input": {"answer": answer}}]}


# --- Real client ------------------------------------------------------------

class AnthropicClient:
    """Thin wrapper over the Anthropic Messages API tool-use loop.

    Requires ANTHROPIC_API_KEY in the environment and `pip install anthropic`.
    """
    def __init__(self, model: str = "claude-sonnet-4-5", max_tokens: int = 1024):
        from anthropic import Anthropic  # lazy import
        self._client = Anthropic()
        self.model = model
        self.name = model
        self.max_tokens = max_tokens

    def respond(self, messages: list[dict], tools: list[dict]) -> dict:
        # translate our lightweight message dicts into API format. Keep only the
        # role/content the API accepts -- our internal hint keys (e.g.
        # _pending_answer_kind) must not be forwarded or the API 400s.
        api_messages = [{"role": m["role"], "content": m["content"]}
                        for m in messages if m.get("role") in ("user", "assistant")]
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=api_messages,
            tools=tools,
        )
        text_parts, tool_calls = [], []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append({"id": block.id, "name": block.name,
                                   "input": block.input})
        return {"text": "\n".join(text_parts), "tool_calls": tool_calls,
                "raw": resp}
