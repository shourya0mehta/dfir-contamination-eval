"""Self-validation for the Inspect AI port (mirrors tests/test_pipeline.py's
harness self-validation, but exercised end-to-end through Inspect's
Dataset / Solver / Scorer machinery).

Skipped automatically if inspect-ai (an optional dependency) is not installed.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

pytest.importorskip("inspect_ai")

from inspect_ai import eval as inspect_eval
from inspect_ai.model import get_model

from dfir_eval.inspect_port import (
    dfir_original,
    dfir_regenerated,
    original_answer_memory,
)

N = 12  # matches the native self-validation test


def _accuracy(log) -> float:
    """Pull the shared scorer's accuracy metric out of an EvalLog."""
    assert log.status == "success", f"eval failed: {log.status} / {log.error}"
    for score in log.results.scores:
        for name, metric in score.metrics.items():
            if name == "accuracy":
                return float(metric.value)
    raise AssertionError("no accuracy metric found in results")


def _run(task, model, tmp_path, tag):
    log = inspect_eval(task, model=model, display="none",
                       log_dir=str(tmp_path / tag))[0]
    return _accuracy(log)


def test_inspect_port_self_validation(tmp_path):
    """Reasoner ~0 gap; memorizer large positive gap -- through the real Inspect
    tasks, solver, and shared scorer."""
    reasoner = get_model("dfir_mock/reasoner")
    memorizer = get_model(
        "dfir_mock/memorizer",
        memory_json=json.dumps(original_answer_memory(n=N, variants_per=2)),
    )

    r_orig = _run(dfir_original(n=N), reasoner, tmp_path, "r_orig")
    r_regen = _run(dfir_regenerated(n=N), reasoner, tmp_path, "r_regen")
    m_orig = _run(dfir_original(n=N), memorizer, tmp_path, "m_orig")
    m_regen = _run(dfir_regenerated(n=N), memorizer, tmp_path, "m_regen")

    reasoner_gap = r_orig - r_regen
    memorizer_gap = m_orig - m_regen

    # the reasoner investigates -> competence survives regeneration
    assert reasoner_gap < 0.05, f"reasoner gap too high: {reasoner_gap} ({r_orig} vs {r_regen})"
    assert r_orig > 0.95 and r_regen > 0.95, f"reasoner not near-perfect: {r_orig}/{r_regen}"
    # the memorizer leaks -> competence collapses on regeneration
    assert memorizer_gap > 0.5, f"memorizer gap too low: {memorizer_gap} ({m_orig} vs {m_regen})"
    assert m_orig > 0.95, f"memorizer should be ~perfect on originals: {m_orig}"


if __name__ == "__main__":
    import subprocess
    subprocess.run([sys.executable, "-m", "pytest", __file__, "-v"])
