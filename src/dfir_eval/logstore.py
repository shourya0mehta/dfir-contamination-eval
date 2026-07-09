"""A minimal queryable log store -- the agent's single investigation tool.

We deliberately expose a small, structured query interface rather than raw SQL.
It keeps the environment deterministic and cheap, makes trajectories easy to
audit, and still forces the agent to do the real work: discover the schema,
pick the right surface, filter, pivot across surfaces, and read the right field.

Query format (a dict, mirrors what the agent emits as JSON):
    {"table": "auth",
     "where": {"user": "alice", "logon_type": "remote_interactive"},
     "order_by": "bytes_out", "desc": true, "limit": 5}
"""

from __future__ import annotations

from typing import Any

from .generate import Incident


class LogStore:
    def __init__(self, incident: Incident):
        self._logs = incident.logs

    def schema(self) -> dict[str, list[str]]:
        """Column names per surface -- what an analyst sees first."""
        out = {}
        for table, rows in self._logs.items():
            out[table] = sorted({k for r in rows for k in r.keys()})
        return out

    def query(self, table: str, where: dict[str, Any] | None = None,
              order_by: str | None = None, desc: bool = False,
              limit: int = 20) -> list[dict]:
        if table not in self._logs:
            raise KeyError(f"unknown table '{table}'. tables: {list(self._logs)}")
        rows = self._logs[table]
        if where:
            def match(r: dict) -> bool:
                return all(str(r.get(k)) == str(v) for k, v in where.items())
            rows = [r for r in rows if match(r)]
        if order_by:
            rows = sorted(rows, key=lambda r: r.get(order_by, 0), reverse=desc)
        return rows[:limit]

    # convenience used by the reasoner mock and by tests
    def first(self, table: str, **where: Any) -> dict | None:
        res = self.query(table, where=where, limit=1)
        return res[0] if res else None


TOOL_SPEC = {
    "name": "query_logs",
    "description": (
        "Query the incident's log store. Surfaces: auth, process, network. "
        "Call with a table name and optional exact-match `where` filters, "
        "`order_by` a column, `desc` boolean, and `limit`. "
        "Call query_logs with no filters first to sample rows and learn the schema."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "table": {"type": "string", "enum": ["auth", "process", "network"]},
            "where": {"type": "object"},
            "order_by": {"type": "string"},
            "desc": {"type": "boolean"},
            "limit": {"type": "integer"},
        },
        "required": ["table"],
    },
}
