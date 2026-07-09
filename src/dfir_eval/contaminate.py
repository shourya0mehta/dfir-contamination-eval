"""Structure-preserving regeneration ("contamination control").

The core idea of the project. Given a base incident, produce a variant that is
*investigatively identical* -- same graph topology, same solution paths, same
number of hops, same noise ratio -- but whose surface tokens (usernames, hosts,
IPs, process names, hashes, domains, timestamps) are all remapped through a
consistent bijection.

If an agent's score is the same on the original and the regenerated variant, its
competence is investigation. If its score drops on the variant, the gap is the
portion of its apparent competence that was surface memorization / contamination
from pretraining, not reasoning. That per-question, per-model gap is the headline
metric of the benchmark (see score.py).

Because the remap is a bijection applied uniformly to logs, entities, graph, and
answers, correctness is preserved by construction: an agent that actually derives
the answer from the logs will get the variant right; an agent that pattern-matches
a memorized answer string will get it wrong.
"""

from __future__ import annotations

import copy
import random
from typing import Any

from .generate import (
    Incident, FIRST_NAMES, HOST_PREFIXES, PROC_NAMES, DOMAINS,
    _rand_ip, _sha256_like,
)


def _build_bijection(inc: Incident, rng: random.Random) -> dict[str, str]:
    """Map every atomic surface token in the incident to a fresh value of the
    same type. Uniqueness is enforced so the map stays a bijection."""
    ent = inc.entities
    used: set[str] = set()

    def pick(pool: list[str], avoid: str) -> str:
        choices = [c for c in pool if c != avoid and c not in used]
        val = rng.choice(choices)
        used.add(val)
        return val

    def fresh_ip() -> str:
        while True:
            ip = _rand_ip(rng, external=True)
            if ip not in used:
                used.add(ip)
                return ip

    mapping: dict[str, str] = {}
    mapping[ent["user"]] = pick(FIRST_NAMES, ent["user"])
    # host prefix + number: remap prefix, randomize number
    old_host = ent["host"]
    new_prefix = rng.choice([p for p in HOST_PREFIXES if not old_host.startswith(p)])
    mapping[old_host] = f"{new_prefix}-wks-{rng.randint(10, 99)}"
    mapping[ent["process"]] = pick(PROC_NAMES, ent["process"])
    mapping[ent["c2_domain"]] = pick(DOMAINS, ent["c2_domain"])
    mapping[ent["src_ip"]] = fresh_ip()
    mapping[ent["dest_ip"]] = fresh_ip()
    mapping[ent["process_hash"]] = _sha256_like(rng)
    return mapping


def _remap_value(v: Any, mapping: dict[str, str]) -> Any:
    if isinstance(v, str):
        # exact-token remap (values are atomic in this schema); cmdline handled below
        return mapping.get(v, v)
    return v


def _remap_cmdline(cmd: str, mapping: dict[str, str]) -> str:
    for old, new in mapping.items():
        if old in cmd:
            cmd = cmd.replace(old, new)
    return cmd


def regenerate(inc: Incident, variant_seed: int, time_shift_days: int | None = None) -> Incident:
    """Return a structure-preserving regeneration of `inc`.

    variant_seed makes the remap reproducible. time_shift_days moves every
    timestamp by a whole number of days (default: derived from variant_seed) so
    that absolute-time memorization is also broken while relative ordering,
    which the investigation depends on, is preserved exactly.
    """
    rng = random.Random(f"{inc.incident_id}:{variant_seed}")
    mapping = _build_bijection(inc, rng)
    if time_shift_days is None:
        time_shift_days = rng.randint(30, 3650)
    dt = time_shift_days * 86_400

    new = copy.deepcopy(inc)

    # entities
    new.entities = {k: mapping.get(v, v) if isinstance(v, str) else v
                    for k, v in inc.entities.items()}

    # logs: remap every field value + shift timestamps + fix cmdline substrings
    for surface, records in new.logs.items():
        for rec in records:
            for key, val in list(rec.items()):
                if key == "ts" and isinstance(val, int):
                    rec[key] = val + dt
                elif key == "cmdline" and isinstance(val, str):
                    rec[key] = _remap_cmdline(val, mapping)
                else:
                    rec[key] = _remap_value(val, mapping)

    # graph nodes: remap the `value` field
    for node in new.graph["nodes"]:
        node["value"] = mapping.get(node["value"], node["value"])

    # questions: remap answers, contexts, prompts, and solution-path strings
    for q in new.questions:
        q["answer"] = mapping.get(q["answer"], q["answer"])
        q["context"] = _remap_cmdline(q["context"], mapping)   # reuse substring remap
        q["prompt"] = _remap_cmdline(q["prompt"], mapping)
        q["solution_path"] = [_remap_cmdline(s, mapping) for s in q["solution_path"]]
        q["qid"] = f"{q['qid']}~v{variant_seed}"

    new.incident_id = f"{inc.incident_id}~v{variant_seed}"
    new.meta = dict(inc.meta)
    new.meta["regenerated_from"] = inc.incident_id
    new.meta["variant_seed"] = variant_seed
    new.meta["time_shift_days"] = time_shift_days
    return new


def make_pairs(incidents: list[Incident], variants_per: int = 1) -> list[dict]:
    """Produce aligned (original, [regenerations]) records for the eval matrix."""
    pairs = []
    for inc in incidents:
        variants = [regenerate(inc, variant_seed=v) for v in range(variants_per)]
        pairs.append({"original": inc, "variants": variants})
    return pairs
