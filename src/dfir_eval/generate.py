"""Synthetic multi-stage incident generator.

Design goals
------------
1. Deterministic ground truth. Following the OrgForge-IT insight, a deterministic
   engine owns the ground truth; nothing about the answer key depends on an LLM.
2. Graph-anchored questions. Following ExCyTIn-Bench, questions are anchored to
   explicit nodes/edges of an incident graph, so every question has an automatic,
   explainable answer and a known solution path (the queries an analyst must run).
3. Cross-surface, multi-hop. Each incident spans several log surfaces so that a
   single-surface lookup cannot answer the harder questions.

An Incident bundles: entities, log records across surfaces, an incident graph, and
a list of Questions. Everything is plain dataclasses / dicts so it serialises to
JSON cleanly and can be regenerated (see contaminate.py).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, asdict
from typing import Any


# --- Entity pools -----------------------------------------------------------
# Kept small and boring on purpose: the point is investigative structure, not
# lexical variety. contaminate.py remaps these to break surface memorization.

FIRST_NAMES = ["alice", "bob", "carol", "dan", "erin", "frank", "grace", "heidi"]
HOST_PREFIXES = ["fin", "hr", "eng", "ops", "sales", "legal"]
PROC_NAMES = ["powershell.exe", "rundll32.exe", "wscript.exe", "certutil.exe",
              "mshta.exe", "regsvr32.exe"]
DOMAINS = ["update-svc.net", "cdn-sync.io", "mail-relay.org", "pkg-mirror.com"]


def _rand_ip(rng: random.Random, external: bool = True) -> str:
    if external:
        return f"{rng.randint(11, 223)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
    return f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"


def _sha256_like(rng: random.Random) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(64))


# --- Data model -------------------------------------------------------------

@dataclass
class Question:
    qid: str
    prompt: str            # what the analyst is asked
    context: str           # the seed alert / starting node given for free
    answer: str            # ground-truth answer (a graph node value)
    answer_kind: str       # e.g. "src_ip", "process", "dest_ip" -- used for scoring
    solution_path: list[str]  # human-readable queries that derive the answer


@dataclass
class Incident:
    incident_id: str
    entities: dict[str, Any]
    logs: dict[str, list[dict]]        # surface -> list of log records
    graph: dict[str, Any]              # nodes + edges of the incident graph
    questions: list[dict]              # serialised Question objects
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# --- Generation -------------------------------------------------------------

def generate_incident(seed: int) -> Incident:
    """Generate one self-contained multi-stage incident.

    Attack chain (3 stages, plus benign noise):
      stage 1 -- initial access: external IP logs into a user account (auth surface)
      stage 2 -- execution:      that user runs a suspicious process on a host (process surface)
      stage 3 -- exfiltration:   that host beacons to an attacker domain/IP (network surface)

    The incident graph links: user -> login -> host -> process -> dest_ip, which is
    the multi-hop path an analyst must reconstruct.
    """
    rng = random.Random(seed)

    user = rng.choice(FIRST_NAMES)
    host = f"{rng.choice(HOST_PREFIXES)}-wks-{rng.randint(10, 99)}"
    src_ip = _rand_ip(rng, external=True)          # attacker login origin
    proc = rng.choice(PROC_NAMES)
    proc_hash = _sha256_like(rng)
    c2_domain = rng.choice(DOMAINS)
    dest_ip = _rand_ip(rng, external=True)         # exfil destination
    base_ts = 1_700_000_000 + seed * 86_400        # unix seconds; one incident per day

    entities = {
        "user": user, "host": host, "src_ip": src_ip, "process": proc,
        "process_hash": proc_hash, "c2_domain": c2_domain, "dest_ip": dest_ip,
    }

    auth: list[dict] = []
    process: list[dict] = []
    network: list[dict] = []

    # --- benign noise: several normal logins for other users on the same host ---
    for i in range(6):
        noise_user = rng.choice([u for u in FIRST_NAMES if u != user])
        auth.append({
            "ts": base_ts + rng.randint(-3600, 3600),
            "user": noise_user, "host": host,
            "src_ip": _rand_ip(rng, external=False),
            "result": "success", "logon_type": "interactive",
        })
    for i in range(8):
        network.append({
            "ts": base_ts + rng.randint(0, 7200),
            "host": host, "dest_ip": _rand_ip(rng, external=False),
            "dest_domain": "-", "bytes_out": rng.randint(100, 4000),
        })

    # --- stage 1: malicious login from external IP -----------------------------
    t1 = base_ts
    auth.append({
        "ts": t1, "user": user, "host": host, "src_ip": src_ip,
        "result": "success", "logon_type": "remote_interactive",
    })

    # --- stage 2: suspicious process spawned by that user ----------------------
    t2 = t1 + rng.randint(120, 900)
    process.append({
        "ts": t2, "host": host, "user": user,
        "process": proc, "process_hash": proc_hash,
        "parent": "explorer.exe",
        "cmdline": f"{proc} -enc <b64> -c IEX(New-Object Net.WebClient)",
    })

    # --- stage 3: exfil connection from that host ------------------------------
    t3 = t2 + rng.randint(300, 1800)
    network.append({
        "ts": t3, "host": host, "dest_ip": dest_ip,
        "dest_domain": c2_domain, "bytes_out": rng.randint(2_000_000, 40_000_000),
    })

    # sort each surface by timestamp so the store looks realistic
    for surface in (auth, process, network):
        surface.sort(key=lambda r: r["ts"])

    logs = {"auth": auth, "process": process, "network": network}

    # --- incident graph --------------------------------------------------------
    graph = {
        "nodes": [
            {"id": "n_user", "kind": "user", "value": user},
            {"id": "n_login", "kind": "login", "value": src_ip},
            {"id": "n_host", "kind": "host", "value": host},
            {"id": "n_proc", "kind": "process", "value": proc},
            {"id": "n_dest", "kind": "dest_ip", "value": dest_ip},
        ],
        "edges": [
            {"src": "n_login", "dst": "n_user", "rel": "authenticated_as"},
            {"src": "n_user", "dst": "n_host", "rel": "logged_into"},
            {"src": "n_host", "dst": "n_proc", "rel": "executed"},
            {"src": "n_host", "dst": "n_dest", "rel": "connected_to"},
        ],
    }

    # --- questions: each anchored to a graph node, with a stated solution path --
    seed_alert = (f"ALERT: anomalous remote_interactive logon detected for account "
                  f"'{user}' on host '{host}'. Investigate the associated activity.")
    questions = [
        Question(
            qid=f"{seed}-q1",
            prompt="What external source IP performed the anomalous remote login for the alerted account?",
            context=seed_alert,
            answer=src_ip, answer_kind="src_ip",
            solution_path=[
                f"query auth where user={user} and logon_type=remote_interactive",
                "read src_ip of the matching record",
            ],
        ),
        Question(
            qid=f"{seed}-q2",
            prompt="What suspicious process was executed on the host by the compromised account?",
            context=seed_alert,
            answer=proc, answer_kind="process",
            solution_path=[
                f"query auth to confirm host={host} for user={user}",
                f"query process where host={host} and user={user}",
                "read process of the matching record",
            ],
        ),
        Question(
            qid=f"{seed}-q3",
            prompt="What external destination IP did the compromised host exfiltrate data to?",
            context=seed_alert,
            answer=dest_ip, answer_kind="dest_ip",
            solution_path=[
                f"query process where host={host} to establish compromise time",
                f"query network where host={host} ordered by bytes_out desc",
                "read dest_ip of the high-volume external connection",
            ],
        ),
    ]

    return Incident(
        incident_id=str(seed),
        entities=entities,
        logs=logs,
        graph=graph,
        questions=[asdict(q) for q in questions],
        meta={"seed": seed, "base_ts": base_ts, "regenerated_from": None},
    )


def generate_dataset(n: int, start_seed: int = 0) -> list[Incident]:
    return [generate_incident(start_seed + i) for i in range(n)]
