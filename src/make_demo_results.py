from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)

rows = []
for dataset, shift in [("dataset_A", 0.0), ("dataset_B", -0.1)]:
    for method, base in [("ridge", 0.60), ("random_forest", 0.70), ("xgboost", 0.74)]:
        for run in range(30):
            rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "run": run,
                    "score": base + shift + rng.normal(0, 0.03),
                }
            )

out_dir = Path("src") / "results"
out_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out_dir / "benchmark_metrics.csv", index=False)
print(f"Wrote {out_dir / 'benchmark_metrics.csv'} (demo values, to be replaced)")
