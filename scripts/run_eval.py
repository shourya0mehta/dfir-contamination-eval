"""Run the contamination-controlled evaluation.

By default runs the two MOCK models (no API key, no cost) so the pipeline
validates itself: the memorizer should show a large contamination gap and the
reasoner a near-zero gap.

    python scripts/run_eval.py --n 25 --variants 2

To evaluate real models, pass --models and set ANTHROPIC_API_KEY:

    ANTHROPIC_API_KEY=sk-... python scripts/run_eval.py \
        --n 25 --variants 2 --models claude-sonnet-4-5 claude-haiku-4-5-20251001
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dfir_eval.generate import generate_dataset
from dfir_eval.contaminate import make_pairs
from dfir_eval.models import ReasonerMock, MemorizerMock
from dfir_eval.runner import evaluate, save, print_leaderboard


def build_factories(model_names, include_mocks):
    factories = {}

    if include_mocks:
        # reasoner: built with THIS incident's oracle -> always correct
        factories["mock-reasoner"] = lambda this_oracle, orig_oracle: ReasonerMock(this_oracle)
        # memorizer: built with the ORIGINAL incident's oracle -> wrong on variants
        factories["mock-memorizer"] = lambda this_oracle, orig_oracle: MemorizerMock(orig_oracle)

    for name in model_names or []:
        def make(name):
            def factory(this_oracle, orig_oracle):
                from dfir_eval.models import AnthropicClient
                return AnthropicClient(model=name)
            return factory
        factories[name] = make(name)

    return factories


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--models", nargs="*", default=[],
                    help="real model IDs (requires ANTHROPIC_API_KEY)")
    ap.add_argument("--no-mocks", action="store_true",
                    help="skip the built-in mock sanity models")
    ap.add_argument("--out", type=str, default="results/results.json")
    args = ap.parse_args()

    incidents = generate_dataset(args.n, start_seed=args.start_seed)
    pairs = make_pairs(incidents, variants_per=args.variants)

    factories = build_factories(args.models, include_mocks=not args.no_mocks)
    if not factories:
        print("nothing to run: pass --models or drop --no-mocks")
        return

    results = evaluate(pairs, factories, max_steps=args.max_steps)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(results, str(out))
    print_leaderboard(results)
    print(f"full results (with trajectories) -> {out}")


if __name__ == "__main__":
    main()
