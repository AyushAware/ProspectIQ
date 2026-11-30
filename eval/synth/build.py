"""Build the synthetic prospectus corpus: `uv run python -m eval.synth.build --n 25`."""

from __future__ import annotations

import argparse
from pathlib import Path

from eval.synth.company import generate_company
from eval.synth.render import build
from prospectiq.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=25, help="number of prospectuses")
    parser.add_argument("--seed", type=int, default=1000, help="first seed")
    parser.add_argument("--out", type=Path, default=get_settings().synthetic_dir)
    args = parser.parse_args()
    for seed in range(args.seed, args.seed + args.n):
        pdf, _ = build(generate_company(seed), args.out)
        print(pdf)


if __name__ == "__main__":
    main()
