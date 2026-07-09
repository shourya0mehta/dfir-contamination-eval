"""Run the Inspect AI port and report the contamination gap.

Parity with scripts/run_eval.py, but on the Inspect harness: it runs the two
task variants (dfir_original, dfir_regenerated) that share one scorer and prints
orig / regen accuracy and their difference (the gap).

    # built-in mock self-validation (no API key, no cost)
    python scripts/inspect_eval.py --model dfir_mock/reasoner  --n 12
    python scripts/inspect_eval.py --model dfir_mock/memorizer --n 12

    # a real model through Inspect (needs ANTHROPIC_API_KEY)
    python scripts/inspect_eval.py --model anthropic/claude-sonnet-4-5 --n 25

The mock providers are registered in dfir_eval.inspect_port and only exist once
that module is imported, so they work here (Python API) but not via the bare
`inspect eval` CLI; use real provider strings with the CLI.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inspect_ai import eval as inspect_eval
from inspect_ai.model import get_model

from dfir_eval.inspect_port import (
    dfir_original, dfir_regenerated, original_answer_memory,
)


def _accuracy(log) -> float:
    for score in log.results.scores:
        for name, metric in score.metrics.items():
            if name == "accuracy":
                return float(metric.value)
    return float("nan")


def _resolve_model(name, n, variants_per, start_seed):
    """Mock names need in-process construction (the memorizer needs its memory);
    everything else is a normal Inspect provider string passed straight through."""
    if name in ("dfir_mock/reasoner", "reasoner"):
        return get_model("dfir_mock/reasoner")
    if name in ("dfir_mock/memorizer", "memorizer"):
        mem = original_answer_memory(n=n, variants_per=variants_per, start_seed=start_seed)
        return get_model("dfir_mock/memorizer", memory_json=json.dumps(mem))
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dfir_mock/reasoner")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--display", default="rich", help="inspect display: rich|plain|none")
    ap.add_argument("--log-dir", default="results/inspect-logs")
    args = ap.parse_args()

    model = _resolve_model(args.model, args.n, args.variants, args.start_seed)
    common = dict(n=args.n, variants_per=args.variants,
                  start_seed=args.start_seed, max_steps=args.max_steps)

    orig = inspect_eval(dfir_original(**common), model=model,
                        display=args.display, log_dir=f"{args.log_dir}/original")[0]
    regen = inspect_eval(dfir_regenerated(**common), model=model,
                         display=args.display, log_dir=f"{args.log_dir}/regenerated")[0]

    o, r = _accuracy(orig), _accuracy(regen)
    print(f"\n{'model':<30}{'orig':>8}{'regen':>8}{'gap':>8}")
    print("-" * 54)
    print(f"{args.model:<30}{o:>8.3f}{r:>8.3f}{o - r:>8.3f}")
    print(f"\ninspect logs -> {args.log_dir}/{{original,regenerated}}")


if __name__ == "__main__":
    main()
