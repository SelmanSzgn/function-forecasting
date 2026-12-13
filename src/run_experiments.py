"""Run all the experiments of the paper (external step, several hours).

From the root of the repository:

    python -m src.run_experiments                 # 3 horizons x 2 scenarios
    python -m src.run_experiments --horizons 60   # a subset
    python -m src.run_experiments --test          # quick check, a few minutes

The results are written to src/results/cycling/H<H>_<scenario>/, read by
main.qmd. The --test option writes to src/results/_test/ instead and
must not be used for the paper.
"""

import argparse

from .benchmark import HORIZONS, RESULTS_DIR, SCENARIOS, run


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--horizons", type=int, nargs="+",
                        default=list(HORIZONS))
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS),
                        default=list(SCENARIOS))
    parser.add_argument("--test", action="store_true",
                        help="1 split, 2 configurations per model, H=30")
    args = parser.parse_args()

    if args.test:
        for scenario in SCENARIOS:
            run(30, scenario, n_splits=1, n_trials=2,
                results_dir=RESULTS_DIR.parent / "_test")
        return
    for H in args.horizons:
        for scenario in args.scenarios:
            run(H, scenario)


if __name__ == "__main__":
    main()
