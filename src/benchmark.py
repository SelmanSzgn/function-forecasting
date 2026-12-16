"""Benchmark: random splits, random search on validation, test metrics.

One call to `run` handles one dataset (cycling or synthetic), one forecast
horizon H and one scenario (without or with covariates) and writes its
results to a fixed folder, src/results/<dataset>/H<H>_<scenario>/:
metrics.csv (one row per split and model), predictions.npz (test
forecasts), settings.json (options, machine, package versions), log.txt.
"""

import json
import logging
import os
import platform
import time
import zlib
from datetime import datetime
from importlib.metadata import version
from math import prod
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_cycling, load_synthetic
from .models.functional_regression import FunctionalRegression
from .models.goldberg import Goldberg
from .models.mean_curve import MeanCurve
from .models.mlp import MLP
from .models.persistence import Persistence
from .models.ridge import Ridge
from .models.xgboost_model import XGBoost

# ---------------------------------------------------------------- options
ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT / "results"
RESULTS_DIR = RESULTS_ROOT / "cycling"
SEED = 0
N_SPLITS = 10
FRACTIONS = (0.7, 0.15, 0.15)  # train, validation, test
N_TRIALS = 100  # random search budget per model and split
HORIZONS = (30, 60, 120)
SCENARIOS = {"without": [], "with": ["SLOPE", "HR", "KPH"]}

CYCLING = dict(
    path=ROOT / "data" / "cycling.Rdata",
    target="WATTS",
    start=1200,
    T=240,
    bounds={"WATTS": (0, 2000), "HR": (30, 220), "KPH": (0, 100),
            "SLOPE": (-25, 25), "CAD": (0, 200)},
)

# Synthetic data (concurrent model of data.py), drawn once on [0, T + max H)
SYNTHETIC = dict(
    n=300,
    T=240,
    duration=240 + max(HORIZONS),
    seed=1,
    noise_target=1.0,
    noise_covariates=0.25,
)
DATASETS = {
    "cycling": SCENARIOS,
    "synthetic": {"without": [], "with": ["Z1", "Z2", "Z3"]},
}

# p = number of predictors (past of the target + covariates)
MODELS = {
    "Persistence": (Persistence, lambda p: {}),
    "Mean curve": (MeanCurve, lambda p: {}),
    "FoF": (FunctionalRegression, lambda p: dict(
        K=[5, 10, 15],
        q=[15, 30, 60],
        h=[40, 80, 120],
        lam=[1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7],
    )),
    "Goldberg": (Goldberg, lambda p: dict(
        N=[10, 20, 40],
        p=[1, 2, 4, 8],
        sigma2=[1e-2, 1e-1, 1, 1e1, 1e2],
    )),
    "Ridge": (Ridge, lambda p: dict(
        alpha=[1e2, 1e3, 1e4, 1e5, 1e6, 1e7],
    )),
    "XGBoost": (XGBoost, lambda p: dict(
        n_estimators=[50, 100, 200],
        max_depth=[1, 2, 3],
        learning_rate=[0.01, 0.03],
    )),
    "MLP": (MLP, lambda p: dict(
        width=[32, 128],
        depth=[1, 2],
        alpha=[1e-2, 1, 1e2],
        learning_rate=[1e-3, 1e-2],
    )),
}
PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "xgboost", "rdata"]
# ------------------------------------------------------------------------


def rmse(y, y_hat):
    return float(np.sqrt(np.mean((y - y_hat) ** 2)))


def mae(y, y_hat):
    return float(np.mean(np.abs(y - y_hat)))


def random_search(params, n_trials, rng):
    size = prod(len(v) for v in params.values())
    for i in rng.choice(size, min(n_trials, size), replace=False):
        config = {}
        for key, values in params.items():
            i, r = divmod(int(i), len(values))
            config[key] = values[r]
        yield config


def standardize(past, future, train):
    mean = past[train].mean(axis=(0, 2))
    sd = past[train].std(axis=(0, 2))
    target = np.concatenate([past[train, 0], future[train]], axis=1)
    mean[0], sd[0] = target.mean(), target.std()
    past_std = (past - mean[:, None]) / sd[:, None]
    return past_std, (future - mean[0]) / sd[0], mean[0], sd[0]


def output_dir(H, scenario, dataset="cycling", results_dir=None):
    if results_dir is None:
        results_dir = RESULTS_ROOT / dataset
    return Path(results_dir) / f"H{H:03d}_{scenario}"


def load(dataset, H, scenario):
    """Data of one dataset, horizon and scenario, and their settings."""
    covariates = DATASETS[dataset][scenario]
    if dataset == "cycling":
        data = dict(CYCLING, H=H, covariates=covariates)
        return load_cycling(**data), data
    data = dict(SYNTHETIC, H=H, covariates=covariates)
    return load_synthetic(**data), data


def machine_info():
    return dict(
        platform=platform.platform(), processor=platform.processor(),
        cpu_count=os.cpu_count(), python=platform.python_version(),
        packages={p: version(p) for p in PACKAGES},
    )


def run(H, scenario, dataset="cycling", n_splits=N_SPLITS, n_trials=N_TRIALS,
        models=MODELS, results_dir=None, verbose=True):
    """Run the benchmark for one dataset ("cycling" or "synthetic"), horizon
    H and scenario ("without" or "with" covariates). Returns the metrics as
    a DataFrame."""
    out = output_dir(H, scenario, dataset, results_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    log = logging.getLogger(f"benchmark.{dataset}.{out.name}")
    log.setLevel(logging.INFO)
    log.propagate = False
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers = [logging.FileHandler(out / "log.txt", mode="w")]
    if verbose:
        handlers.append(logging.StreamHandler())
    for handler in handlers:
        handler.setFormatter(fmt)
        log.addHandler(handler)
    start_all = time.perf_counter()

    (past, future, s, t), data = load(dataset, H, scenario)
    n, n_pred = past.shape[:2]
    log.info(f"{dataset}, H={H}, scenario {scenario}: n={n}, predictors={n_pred}, "
             f"T={len(s)}, H={len(t)}, splits={n_splits}, "
             f"models={list(models)}")
    rng = np.random.default_rng(SEED)
    n_train = int(FRACTIONS[0] * n)
    n_val = int(FRACTIONS[1] * n)
    rows, preds = [], {"s": s, "t": t}

    for split in range(n_splits):
        perm = rng.permutation(n)
        tr, va = perm[:n_train], perm[n_train:n_train + n_val]
        te = perm[n_train + n_val:]
        log.info(f"split {split + 1}/{n_splits}: train={len(tr)}, "
                 f"val={len(va)}, test={len(te)}")
        x, y, mean, sd = standardize(past, future, tr)
        preds[f"{split}_test_index"] = te
        preds[f"{split}_true"] = future[te]
        preds[f"{split}_past"] = past[te, 0]

        for name, (model_class, param_grid) in models.items():
            seed = [SEED, split, zlib.crc32(name.encode())]
            configs = list(random_search(param_grid(n_pred), n_trials,
                                         np.random.default_rng(seed)))
            log.info(f"  {name}: random search, {len(configs)} configs")
            best = None
            start = time.perf_counter()
            for params in configs:
                tic = time.perf_counter()
                model = model_class(**params).fit(x[tr], y[tr], s, t)
                fit_time = time.perf_counter() - tic
                val = rmse(future[va], model.predict(x[va]) * sd + mean)
                log.info(f"    val RMSE {val:.4g} ({fit_time:.1f}s) "
                         f"{params}")
                if best is None or val < best[0]:
                    best = (val, params, model, fit_time)
            search_time = time.perf_counter() - start
            val, params, model, fit_time = best

            tic = time.perf_counter()
            y_hat = model.predict(x[te]) * sd + mean
            predict_time = time.perf_counter() - tic
            preds[f"{split}_{name}"] = y_hat
            rows.append(dict(
                dataset=dataset, H=H, scenario=scenario, split=split, model=name,
                rmse=rmse(future[te], y_hat), mae=mae(future[te], y_hat),
                val_rmse=val, fit_time=fit_time, predict_time=predict_time,
                search_time=search_time, params=json.dumps(params),
            ))
            log.info(f"  {name}: test RMSE {rows[-1]['rmse']:.4g}, "
                     f"MAE {rows[-1]['mae']:.4g}, val RMSE {val:.4g}, "
                     f"search {search_time:.1f}s, params {params}")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics.csv", index=False)
    np.savez_compressed(out / "predictions.npz", **preds)
    settings = dict(
        dataset=dataset, H=H, scenario=scenario, started=started,
        saved=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        duration_s=round(time.perf_counter() - start_all),
        n_curves=n, n_predictors=n_pred, T=len(s),
        seed=SEED, n_splits=n_splits, fractions=FRACTIONS,
        n_trials=n_trials, models=list(models),
        data=data, grids={k: g(n_pred) for k, (_, g) in models.items()},
        machine=machine_info(),
    )
    with open(out / "settings.json", "w") as f:
        json.dump(settings, f, indent=1, default=str)
    log.info(f"done in {settings['duration_s']}s, results saved to {out}")
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    return metrics
