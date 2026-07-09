"""Scoring and the contamination-gap metric.

Per question we do normalized answer matching against the graph-anchored ground
truth (see generate.py). We keep it deterministic by default (no LLM judge on the
critical path) because the answers are atomic values; an optional LLM-judge hook is
left as an extension point and its effect on the leaderboard is exactly one of the
rigor questions the README flags.

The headline metric is the CONTAMINATION GAP:

    gap = reward(original) - mean(reward(regenerations))

A gap near zero means the measured competence survives structure-preserving
regeneration -> it is investigation. A large positive gap means a chunk of the
apparent competence was surface memorization that the regeneration stripped away.
We report the gap per model and bootstrap a confidence interval over incidents.
"""

from __future__ import annotations

import random
import re
from statistics import mean


def normalize(s: str | None) -> str:
    if s is None:
        return ""
    s = s.strip().lower()
    # pull an IP if present; agents often answer in a sentence
    ip = re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", s)
    if ip:
        return ip.group(0)
    # else strip surrounding punctuation/quotes
    return re.sub(r"^[\s'\"`]+|[\s'\"`.]+$", "", s)


def score_answer(predicted: str | None, gold: str) -> float:
    """1.0 exact (normalized) match, else 0.0. Extendable to partial credit."""
    p, g = normalize(predicted), normalize(gold)
    if not p:
        return 0.0
    if p == g:
        return 1.0
    # accept the gold value appearing as a token inside a longer answer
    if g and g in p.split():
        return 1.0
    return 0.0


def reward_over_questions(results: list[dict]) -> float:
    """results: list of {"score": float}. Mean reward in [0,1]."""
    if not results:
        return 0.0
    return mean(r["score"] for r in results)


def contamination_gap(original_reward: float, variant_rewards: list[float]) -> float:
    if not variant_rewards:
        return 0.0
    return original_reward - mean(variant_rewards)


def bootstrap_ci(values: list[float], n: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of `values`."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = []
    k = len(values)
    for _ in range(n):
        sample = [values[rng.randrange(k)] for _ in range(k)]
        means.append(mean(sample))
    means.sort()
    lo = means[int((alpha / 2) * n)]
    hi = means[int((1 - alpha / 2) * n)]
    return (lo, hi)


def summarize(per_incident: list[dict]) -> dict:
    """per_incident: [{"orig_reward": float, "variant_rewards": [float,...]}]
    Returns aggregate rewards + gap with a bootstrap CI over incidents."""
    orig = [x["orig_reward"] for x in per_incident]
    var = [mean(x["variant_rewards"]) if x["variant_rewards"] else 0.0
           for x in per_incident]
    gaps = [o - v for o, v in zip(orig, var)]
    lo, hi = bootstrap_ci(gaps)
    return {
        "n_incidents": len(per_incident),
        "reward_original": round(mean(orig), 4) if orig else 0.0,
        "reward_regenerated": round(mean(var), 4) if var else 0.0,
        "contamination_gap": round(mean(gaps), 4) if gaps else 0.0,
        "gap_ci95": [round(lo, 4), round(hi, 4)],
    }
