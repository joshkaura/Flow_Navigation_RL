"""Log results/results_1M.json to an MLflow server: uv run --with mlflow python scripts/log_mlflow.py"""

import json
import sys
from pathlib import Path

import mlflow

mlflow.set_tracking_uri(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5050")
mlflow.set_experiment("flow-navigation-rl")
res = json.loads(Path("results/results_1M.json").read_text())
for method, fams in res.items():
    with mlflow.start_run(run_name=method):
        for fam, v in fams.items():
            if fam == "subset":
                continue
            for i, s in enumerate(v["success"]):
                mlflow.log_metric(f"success_{fam}", s, step=i)
