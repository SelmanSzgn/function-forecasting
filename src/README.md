# Experiments (external step)

Code of the experiments of the paper. The benchmark takes several hours,
so it is run outside the document: `main.qmd` only reads its results.

## Structure

```
data/cycling.Rdata    cycling sessions (216 sessions, 30 min, 1 Hz)
data.py               loading and cleaning
models/               one class (fit / predict) per method
benchmark.py          options, splits, random search, test metrics
run_experiments.py    runs the 3 horizons x 2 scenarios of the paper
results/cycling/      outputs, one folder per horizon and scenario
```

## Usage

From the root of the repository, with the environment of
`environment.yml` activated:

```
python -m src.run_experiments --test   # quick check (a few minutes)
python -m src.run_experiments          # all experiments of the paper
```

Each run writes `src/results/cycling/H<H>_<scenario>/` (for instance
`H060_with`):

- `metrics.csv`: one row per split and method (test RMSE and MAE,
  validation RMSE, selected hyperparameters, times);
- `predictions.npz`: test forecasts, observed futures and pasts;
- `settings.json`: options, grids, duration, machine and package versions;
- `log.txt`: the full log of the random search.

The `--test` option writes to `src/results/_test/`, which is not used by
the paper.

## Protocol

1. Cleaning: values outside physical bounds are replaced by linear
   interpolation.
2. For each of the 10 random train / validation / test splits (70 / 15 /
   15 %), each variable is standardized with the training statistics.
3. For each method, at most 100 configurations of its grid are drawn
   without replacement; each one is fitted on the training set and the
   one with the lowest validation RMSE is kept.
4. Test RMSE and MAE are computed in watts. The splits and the random
   search are seeded, so that they are the same for all methods and
   scenarios.

## Adding a method

Write a class with `fit(past, future, s, t)` and `predict(past)` in
`models/`, where `past` has shape `(n, p + 1, T)` (channel 0: past of the
target) and `future` has shape `(n, H)`. Then add an entry to `MODELS` in
`benchmark.py`.
