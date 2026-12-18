# Experiments (external step)

Code of the experiments of the paper, on the cycling data and on synthetic
data. The benchmark takes several hours, so it is run outside the document:
`main.qmd` only reads its results.

In the code, the method called FunCast in the paper is named `FoF`
(`models/functional_regression.py`), and the method of Goldberg et al., called
BLUP in the paper, is named `Goldberg`.

## Structure

```
data/cycling.Rdata    cycling sessions (216 sessions, 30 min, 1 Hz)
data.py               cycling data (loading, cleaning) and synthetic data
models/               one class (fit / predict) per method
benchmark.py          options, splits, random search, test metrics
run_experiments.py    runs the 3 horizons x 2 scenarios of each dataset
results/<dataset>/    outputs (cycling, synthetic), one folder per horizon
                      and scenario
```

## Usage

From the root of the repository, with the environment of
`environment.yml` activated:

```
python -m src.run_experiments --test                 # quick check (a few minutes)
python -m src.run_experiments                        # cycling data
python -m src.run_experiments --dataset synthetic    # synthetic data
python -m src.run_experiments --dataset all          # both
```

Each run writes `src/results/<dataset>/H<H>_<scenario>/` (for instance
`src/results/synthetic/H060_with/`):

- `metrics.csv`: one row per split and method (test RMSE and MAE,
  validation RMSE, selected hyperparameters, times);
- `predictions.npz`: test forecasts, observed futures and pasts;
- `settings.json`: options, grids, duration, machine and package versions;
- `log.txt`: the full log of the random search.

The `--test` option writes to `src/results/_test/<dataset>/`, which is not
used by the paper.

## Synthetic data

The synthetic trajectories follow a concurrent linear model on
`[0, T + max H)`, adapted from the simulation design of Tamo Tchomgui et al.
(Advances in Data Analysis and Classification, 2026, section 5.1), with time
rescaled to `u = t / (T + max H)`:

    X(t)  = eta_0(u) + eta_1(u) Z1(t) + eta_2(u) Z2(t) + eta_3(u) Z3(t) + noise,
    Zl(t) = xi_1 + log(10 + u) ** xi_2 + xi_3 sin(2 pi u / xi_4),

with xi_1, xi_2, xi_3 ~ U[-2, 2] and xi_4 ~ U[0.25, 1], drawn for each
trajectory and covariate. The functional parameters `eta_l` are fixed (the
constants of the article). The target and the covariates are observed with
a Gaussian white noise (standard deviations 1 and 0.25). The curves are
drawn once with a fixed seed and cut to `[0, T + H)` for each horizon, so
that all the horizons and scenarios use the same trajectories. The generator
is in `data.py` and its options in `SYNTHETIC` in `benchmark.py`.

## Protocol

1. Cleaning (cycling data only): values outside physical bounds are
   replaced by linear interpolation.
2. For each of the 10 random train / validation / test splits (70 / 15 /
   15 %), each variable is standardized with the training statistics (for
   the target, computed jointly on its past and its future).
3. For each method, at most 100 configurations of its grid are drawn
   without replacement; each one is fitted on the training set and the
   one with the lowest validation RMSE is kept.
4. Test RMSE and MAE are computed on the original scale (in watts for the
   cycling data). The splits and the random search are seeded, so that they
   are the same for all methods and scenarios.


