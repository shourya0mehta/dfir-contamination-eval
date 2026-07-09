"""Port of the DFIR contamination pipeline onto the Inspect AI framework.

This maps the repo's home-grown harness onto Inspect's Dataset / Solver / Scorer
split, exactly the port sketched under *Extending* in the README:

  * ``generate.py``    -> an Inspect **Dataset** (``dfir_dataset``): one ``Sample``
                          per (incident, question), with the incident's logs and
                          the graph-anchored gold answer carried in metadata.
  * ``agent.py``       -> an Inspect **Solver** (``dfir_solver``): the same
                          ReAct-style query_logs / submit_answer tool loop over a
                          per-sample ``LogStore``.
  * ``score.py``       -> an Inspect **Scorer** (``dfir_scorer``): the same
                          deterministic normalized answer match, surfaced as
                          ``accuracy``.

The contamination control becomes **two task variants sharing one scorer**:
``dfir_original`` (samples built from the base incidents) and ``dfir_regenerated``
(samples built from the structure-preserving regenerations). Both use the same
``dfir_solver`` and the same ``dfir_scorer``; the contamination gap is
``accuracy(dfir_original) - accuracy(dfir_regenerated)``.

Run real models with the Inspect CLI, e.g.::

    inspect eval src/dfir_eval/inspect_port.py@dfir_original \
        --model anthropic/claude-sonnet-4-5 -T n=25
    inspect eval src/dfir_eval/inspect_port.py@dfir_regenerated \
        --model anthropic/claude-sonnet-4-5 -T n=25

The two built-in mock providers (``dfir_mock/reasoner`` and
``dfir_mock/memorizer``) reproduce the harness self-validation natively in
Inspect: the reasoner investigates the logs (gap ~ 0), the memorizer regurgitates
the original incident's answers and fails on the regenerations (gap ~ 1). See
``tests/test_inspect_port.py``.

Importing this module requires ``inspect-ai`` (an optional dependency); the core
pipeline and its own self-validation test do not.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    get_model,
    modelapi,
)
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.tool import ToolError, tool

from .agent import SYSTEM, SUBMIT_TOOL, _render_question
from .contaminate import make_pairs
from .generate import generate_dataset
from .logstore import LogStore
from .score import normalize, score_answer

# columns LogStore.query understands; anything else the model emits is dropped
_QUERY_KEYS = ("table", "where", "order_by", "desc", "limit")


# --- Dataset (generate.py -> Inspect Dataset) -------------------------------

def _store_for(logs: dict) -> LogStore:
    """LogStore only reads ``incident.logs``; a namespace shim is enough to rebuild
    it from the (JSON-serialisable) logs we stash in sample metadata."""
    return LogStore(SimpleNamespace(logs=logs))


def _samples_for(incident, condition: str) -> list[Sample]:
    samples = []
    for q in incident.questions:
        samples.append(Sample(
            input=_render_question(q),
            target=q["answer"],
            id=q["qid"],
            metadata={
                "logs": incident.logs,
                "answer_kind": q["answer_kind"],
                "qid": q["qid"],
                "incident_id": incident.incident_id,
                "condition": condition,
            },
        ))
    return samples


def dfir_dataset(condition: str, n: int = 25, variants_per: int = 2,
                 start_seed: int = 0) -> MemoryDataset:
    """One Sample per (incident, question).

    condition="original"     -> the base incidents.
    condition="regenerated"  -> every structure-preserving regeneration.
    """
    pairs = make_pairs(generate_dataset(n, start_seed=start_seed),
                       variants_per=variants_per)
    samples: list[Sample] = []
    for pair in pairs:
        if condition == "original":
            incidents = [pair["original"]]
        elif condition == "regenerated":
            incidents = pair["variants"]
        else:
            raise ValueError(f"condition must be 'original' or 'regenerated', got {condition!r}")
        for inc in incidents:
            samples.extend(_samples_for(inc, condition))
    return MemoryDataset(samples, name=f"dfir-{condition}")


# --- Tools (mirror agent.py's two tools) ------------------------------------

def _query_logs_tool(store: LogStore):
    @tool
    def query_logs():
        async def execute(table: str, where: dict[str, Any] | None = None,
                          order_by: str | None = None, desc: bool = False,
                          limit: int = 20) -> str:
            """Query the incident's log store.

            Surfaces: auth, process, network. Call with no `where` first to sample
            rows and learn the schema, then filter and pivot across surfaces.

            Args:
                table: one of "auth", "process", "network".
                where: exact-match column filters, e.g. {"user": "alice"}.
                order_by: column name to sort by.
                desc: sort descending when true.
                limit: maximum rows to return.
            """
            try:
                rows = store.query(table=table, where=where, order_by=order_by,
                                   desc=desc, limit=limit)
                return json.dumps(rows[:20])
            except Exception as e:  # surface store errors back to the agent
                raise ToolError(str(e))
        return execute
    return query_logs()


def _submit_answer_tool():
    @tool
    def submit_answer():
        async def execute(answer: str) -> str:
            """Submit your final answer to the investigation question.

            Provide the single atomic value asked for (e.g. an IP, a process name).
            Call this exactly once when confident.

            Args:
                answer: the single value requested.
            """
            return answer
        return execute
    return submit_answer()


# --- Solver (agent.py -> Inspect Solver) ------------------------------------

@solver
def dfir_solver(max_steps: int = 12):
    """ReAct-style investigation loop, mirroring agent.run_agent but driven through
    Inspect's model interface so it runs against any Inspect provider."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        store = _store_for(state.metadata["logs"])
        model = get_model()  # the task's active model
        tools = [_query_logs_tool(store), _submit_answer_tool()]

        messages: list = [
            ChatMessageSystem(content=SYSTEM),
            ChatMessageUser(content=state.input_text),
        ]
        answer: str | None = None

        for _ in range(max_steps):
            output = await model.generate(input=messages, tools=tools, tool_choice="auto")
            messages.append(output.message)

            tool_calls = output.message.tool_calls or []
            if not tool_calls:
                answer = (output.completion or "").strip() or None
                break

            submitted: str | None = None
            for call in tool_calls:
                if call.function == "submit_answer":
                    submitted = str(call.arguments.get("answer", "")).strip()
                    messages.append(ChatMessageTool(
                        content=submitted, tool_call_id=call.id, function=call.function))
                elif call.function == "query_logs":
                    args = {k: v for k, v in call.arguments.items() if k in _QUERY_KEYS}
                    try:
                        content = json.dumps(store.query(**args)[:20])
                    except Exception as e:  # noqa: BLE001 - surface back to the agent
                        content = f"ERROR: {e}"
                    messages.append(ChatMessageTool(
                        content=content, tool_call_id=call.id, function=call.function))
                else:
                    messages.append(ChatMessageTool(
                        content=f"ERROR: unknown tool {call.function}",
                        tool_call_id=call.id, function=call.function, error=None))
            if submitted is not None:
                answer = submitted
                break

        state.messages = messages
        state.output = ModelOutput.from_content(model=str(state.model), content=answer or "")
        return state

    return solve


# --- Scorer (score.py -> Inspect Scorer, shared by both variants) -----------

@scorer(metrics=[accuracy(), stderr()])
def dfir_scorer():
    """Deterministic normalized answer match (score.score_answer), reported as
    accuracy. Shared unchanged by dfir_original and dfir_regenerated so the two
    conditions are strictly comparable and their accuracy difference is the gap."""

    async def score(state: TaskState, target: Target) -> Score:
        predicted = state.output.completion if state.output else ""
        value = score_answer(predicted, target.text)
        return Score(
            value=CORRECT if value >= 1.0 else INCORRECT,
            answer=normalize(predicted),
            explanation=f"gold={target.text!r} predicted={predicted!r}",
        )

    return score


# --- Tasks: the contamination pairing as two variants sharing one scorer -----

@task
def dfir_original(n: int = 25, variants_per: int = 2, start_seed: int = 0,
                  max_steps: int = 12) -> Task:
    return Task(
        dataset=dfir_dataset("original", n, variants_per, start_seed),
        solver=dfir_solver(max_steps=max_steps),
        scorer=dfir_scorer(),
        name="dfir_original",
    )


@task
def dfir_regenerated(n: int = 25, variants_per: int = 2, start_seed: int = 0,
                     max_steps: int = 12) -> Task:
    return Task(
        dataset=dfir_dataset("regenerated", n, variants_per, start_seed),
        solver=dfir_solver(max_steps=max_steps),
        scorer=dfir_scorer(),
        name="dfir_regenerated",
    )


# --- Mock providers: the harness self-validation, native to Inspect ---------

def original_answer_memory(n: int = 25, variants_per: int = 2,
                           start_seed: int = 0) -> dict[str, dict[str, str]]:
    """Memory for the memorizer mock: {original seed-alert text -> {answer_kind ->
    answer}}. Keyed on the *original* alert, so it matches original samples and
    misses regenerated ones (whose alert text has been remapped)."""
    mem: dict[str, dict[str, str]] = {}
    for inc in generate_dataset(n, start_seed=start_seed):
        for q in inc.questions:
            mem.setdefault(q["context"], {})[q["answer_kind"]] = q["answer"]
    return mem


def _detect_kind(text: str) -> str:
    t = text.lower()
    if "process" in t:
        return "process"
    if "destination" in t or "exfiltrat" in t:
        return "dest_ip"
    return "src_ip"


def _plan_query(kind: str) -> dict[str, Any]:
    if kind == "src_ip":
        return {"table": "auth", "where": {"logon_type": "remote_interactive"}}
    if kind == "process":
        return {"table": "process"}
    return {"table": "network", "order_by": "bytes_out", "desc": True, "limit": 1}


@modelapi(name="dfir_mock")
def _dfir_mock_provider():
    return DFIRMockAPI


class DFIRMockAPI(ModelAPI):
    """Two deterministic mock agents, selected by model name:

      dfir_mock/reasoner  -- genuinely investigates via query_logs, so it is right
                             on originals AND regenerations -> contamination gap ~ 0.
      dfir_mock/memorizer -- ignores the logs and answers from a fixed memory of the
                             ORIGINAL incidents (pass memory_json=...); right on
                             originals, wrong on regenerations -> gap ~ 1.

    Together they are the built-in proof that the Inspect port measures what it
    claims, exactly like the mock pair in models.py does for the native harness.
    """

    def __init__(self, model_name: str, base_url: str | None = None,
                 api_key: str | None = None, api_key_vars: list[str] | None = None,
                 config: GenerateConfig = GenerateConfig(),
                 memory_json: str = "{}", **kwargs: Any) -> None:
        super().__init__(model_name, base_url, api_key, api_key_vars or [], config)
        self.behavior = model_name  # "reasoner" or "memorizer" (part after the slash)
        self.memory: dict[str, dict[str, str]] = json.loads(memory_json)

    async def generate(self, input, tools, tool_choice, config):  # type: ignore[override]
        user_text = "\n".join(m.text for m in input if m.role == "user")
        kind = _detect_kind(user_text)

        if self.behavior == "memorizer":
            return self._submit(self._recall(user_text, kind))

        # reasoner: first turn issues the query, second turn reads the field
        tool_results = [m for m in input if m.role == "tool"]
        if not tool_results:
            return ModelOutput.for_tool_call(
                model=self.model_name, tool_name="query_logs",
                tool_arguments=_plan_query(kind))
        rows = self._safe_rows(tool_results[-1].text)
        answer = str(rows[0][kind]) if rows and kind in rows[0] else "unknown"
        return self._submit(answer)

    def _recall(self, user_text: str, kind: str) -> str:
        for alert, kinds in self.memory.items():
            if alert and alert in user_text:
                return kinds.get(kind, "unknown")
        return "unknown"

    def _submit(self, answer: str) -> ModelOutput:
        return ModelOutput.for_tool_call(
            model=self.model_name, tool_name="submit_answer",
            tool_arguments={"answer": answer})

    @staticmethod
    def _safe_rows(text: str) -> list[dict]:
        try:
            rows = json.loads(text)
            return rows if isinstance(rows, list) else []
        except (json.JSONDecodeError, TypeError):
            return []


# keep SUBMIT_TOOL referenced so the parallel to agent.py is explicit / importable
__all__ = [
    "dfir_dataset", "dfir_solver", "dfir_scorer", "dfir_original",
    "dfir_regenerated", "original_answer_memory", "DFIRMockAPI", "SUBMIT_TOOL",
]
