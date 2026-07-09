"""Build a dataset of incidents + structure-preserving regenerations and save to JSON.

Usage:
    python scripts/build_dataset.py --n 25 --variants 2 --out results/dataset.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dfir_eval.generate import generate_dataset
from dfir_eval.contaminate import make_pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25, help="number of base incidents")
    ap.add_argument("--variants", type=int, default=2, help="regenerations per incident")
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/dataset.json")
    args = ap.parse_args()

    incidents = generate_dataset(args.n, start_seed=args.start_seed)
    pairs = make_pairs(incidents, variants_per=args.variants)

    serialisable = [{
        "original": p["original"].to_dict(),
        "variants": [v.to_dict() for v in p["variants"]],
    } for p in pairs]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(serialisable, indent=2))
    n_q = sum(len(p["original"].questions) for p in pairs)
    print(f"wrote {len(pairs)} incident pairs ({args.variants} variants each, "
          f"{n_q} base questions) -> {out}")


if __name__ == "__main__":
    main()
