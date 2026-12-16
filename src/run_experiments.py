"""Run the experiments of the paper (external step, several hours).

From the root of the repository:

    python -m src.run_experiments                       # cycling data
    python -m src.run_experiments --dataset synthetic   # synthetic data
    python -m src.run_experiments --dataset all         # both
    python -m src.run_experiments --horizons 60         # a subset
    python -m src.run_experiments --test                # quick check, a few minutes

Each dataset is run for the 3 horizons and the 2 scenarios. The results are
written to src/results/<dataset>/H<H>_<scenario>/, read by main.qmd. The
--test option writes to src/results/_test/<dataset>/ instead and must not be
used for the paper.
"""

import argparse

from .benchmark import DATASETS, HORIZONS, RESULTS_ROOT, run


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=list(DATASETS) + ["all"],
                        default="cycling")
    parser.add_argument("--horizons", type=int, nargs="+",
                        default=list(HORIZONS))
    parser.add_argument("--scenarios", nargs="+", choices=["without", "with"],
                        default=["without", "with"])
    parser.add_argument("--test", action="store_true",
                        help="1 split, 2 configurations per model, H=30")
    args = parser.parse_args()

    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        if args.test:
            for scenario in args.scenarios:
                run(30, scenario, dataset, n_splits=1, n_trials=2,
                    results_dir=RESULTS_ROOT / "_test" / dataset)
            continue
        for H in args.horizons:
            for scenario in args.scenarios:
                run(H, scenario, dataset)


if __name__ == "__main__":
    main()
