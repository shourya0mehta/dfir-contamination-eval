"""Eval-matrix orchestration: models x {original, regenerations} x questions.

For each incident we build a LogStore for the original and for every regeneration,
run each model's agent on every question, score the answer against that incident's
ground truth, then aggregate into per-model rewards and the contamination gap.

Trajectories are retained in the raw results so a failure can be opened up and
diagnosed later. Everything serialises to JSON.
"""

from __future__ import annotations

import json
from typing import Callable

from .agent import run_agent
from .contaminate import make_pairs
from .logstore import LogStore
from .score import score_answer, reward_over_questions, summarize


def _oracle_for(incident) -> dict:
    """answer_kind -> gold value, used to build mock clients that 'know' this incident."""
    return {q["answer_kind"]: q["answer"] for q in incident.questions}


def evaluate(pairs: list[dict],
             model_factories: dict[str, Callable[[dict, dict], object]],
             max_steps: int = 12) -> dict:
    """pairs: output of contaminate.make_pairs.
    model_factories: name -> fn(this_incident_oracle, original_incident_oracle) -> ModelClient.
      (The oracle args let the mocks be constructed correctly; real-model factories
       ignore them.)
    """
    results = {"models": {}, "raw": []}

    for name, factory in model_factories.items():
        per_incident = []
        for pair in pairs:
            orig = pair["original"]
            orig_oracle = _oracle_for(orig)

            # --- original condition ---
            model = factory(orig_oracle, orig_oracle)
            store = LogStore(orig)
            q_results = []
            for q in orig.questions:
                out = run_agent(model, store, q, max_steps=max_steps)
                s = score_answer(out["answer"], q["answer"])
                q_results.append({"qid": q["qid"], "score": s,
                                  "predicted": out["answer"], "gold": q["answer"],
                                  "steps": out["steps"]})
            orig_reward = reward_over_questions(q_results)

            # --- regenerated conditions ---
            variant_rewards = []
            variant_records = []
            for var in pair["variants"]:
                var_oracle = _oracle_for(var)
                vmodel = factory(var_oracle, orig_oracle)
                vstore = LogStore(var)
                vq_results = []
                for q in var.questions:
                    out = run_agent(vmodel, vstore, q, max_steps=max_steps)
                    s = score_answer(out["answer"], q["answer"])
                    vq_results.append({"qid": q["qid"], "score": s,
                                       "predicted": out["answer"], "gold": q["answer"],
                                       "steps": out["steps"]})
                vr = reward_over_questions(vq_results)
                variant_rewards.append(vr)
                variant_records.append({"incident_id": var.incident_id,
                                        "reward": vr, "questions": vq_results})

            per_incident.append({"orig_reward": orig_reward,
                                 "variant_rewards": variant_rewards})
            results["raw"].append({
                "model": name, "incident_id": orig.incident_id,
                "original": {"reward": orig_reward, "questions": q_results},
                "variants": variant_records,
            })

        results["models"][name] = summarize(per_incident)

    return results


def save(results: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def print_leaderboard(results: dict) -> None:
    print(f"\n{'model':<18} {'orig':>7} {'regen':>7} {'gap':>7}  {'gap 95% CI':>18}")
    print("-" * 62)
    for name, m in results["models"].items():
        ci = m["gap_ci95"]
        print(f"{name:<18} {m['reward_original']:>7.3f} "
              f"{m['reward_regenerated']:>7.3f} {m['contamination_gap']:>7.3f}  "
              f"[{ci[0]:>6.3f}, {ci[1]:>6.3f}]")
    print()
