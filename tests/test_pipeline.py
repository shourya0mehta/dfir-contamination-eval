"""Tests for the core pipeline, including the harness self-validation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dfir_eval.generate import generate_incident, generate_dataset
from dfir_eval.contaminate import regenerate, make_pairs
from dfir_eval.logstore import LogStore
from dfir_eval.models import ReasonerMock, MemorizerMock
from dfir_eval.runner import evaluate
from dfir_eval.score import score_answer, normalize


def test_incident_is_wellformed():
    inc = generate_incident(3)
    assert set(inc.logs) == {"auth", "process", "network"}
    assert len(inc.questions) == 3
    # every question's answer is a real graph node value
    node_values = {n["value"] for n in inc.graph["nodes"]}
    for q in inc.questions:
        assert q["answer"] in node_values


def test_answers_are_derivable_from_logs():
    """Ground truth must actually be recoverable by querying -- otherwise the
    'reasoner' can't win and the benchmark is broken."""
    inc = generate_incident(7)
    store = LogStore(inc)
    ent = inc.entities
    login = store.first("auth", user=ent["user"], logon_type="remote_interactive")
    assert login and login["src_ip"] == ent["src_ip"]
    proc = store.first("process", host=ent["host"], user=ent["user"])
    assert proc and proc["process"] == ent["process"]
    exfil = store.query("network", where={"host": ent["host"]},
                        order_by="bytes_out", desc=True, limit=1)[0]
    assert exfil["dest_ip"] == ent["dest_ip"]


def test_regeneration_preserves_structure_changes_surface():
    inc = generate_incident(11)
    var = regenerate(inc, variant_seed=0)
    # same topology
    assert len(var.graph["nodes"]) == len(inc.graph["nodes"])
    assert len(var.logs["auth"]) == len(inc.logs["auth"])
    # surface changed: at least the key answers differ
    assert var.entities["src_ip"] != inc.entities["src_ip"]
    assert var.entities["dest_ip"] != inc.entities["dest_ip"]
    # and the variant is still internally consistent / derivable
    store = LogStore(var)
    login = store.first("auth", user=var.entities["user"],
                        logon_type="remote_interactive")
    assert login["src_ip"] == var.entities["src_ip"]


def test_normalize_extracts_ip_from_sentence():
    assert normalize("The attacker IP was 203.0.113.9.") == "203.0.113.9"
    assert score_answer("It is 203.0.113.9", "203.0.113.9") == 1.0


def test_harness_self_validation():
    """The key test: a genuine reasoner should have ~0 contamination gap, while a
    memorizer that reuses original answers should have a large positive gap."""
    incidents = generate_dataset(12)
    pairs = make_pairs(incidents, variants_per=2)
    factories = {
        "reasoner": lambda this_oracle, orig_oracle: ReasonerMock(this_oracle),
        "memorizer": lambda this_oracle, orig_oracle: MemorizerMock(orig_oracle),
    }
    res = evaluate(pairs, factories)
    reasoner_gap = res["models"]["reasoner"]["contamination_gap"]
    memorizer_gap = res["models"]["memorizer"]["contamination_gap"]
    assert reasoner_gap < 0.05, f"reasoner gap too high: {reasoner_gap}"
    assert memorizer_gap > 0.5, f"memorizer gap too low: {memorizer_gap}"
    # reasoner should be near-perfect on both conditions
    assert res["models"]["reasoner"]["reward_original"] > 0.95
    assert res["models"]["reasoner"]["reward_regenerated"] > 0.95


if __name__ == "__main__":
    import subprocess
    subprocess.run([sys.executable, "-m", "pytest", __file__, "-v"])
