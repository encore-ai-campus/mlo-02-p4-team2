"""Run Registry operations with the worker's MLflow virtual environment."""

import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_mlflow(*args: str, module: str) -> dict:
    default_python = Path.home() / ".venvs" / "bosch-mlflow" / "bin" / "python"
    python = Path(os.environ.get("BOSCH_MLFLOW_PYTHON", default_python)).expanduser()
    if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"Set BOSCH_MLFLOW_PYTHON to an executable Python path: {python}")
    if not os.getenv("MLFLOW_TRACKING_URI", "").startswith(("http://", "https://")):
        raise ValueError("Set MLFLOW_TRACKING_URI to the shared HTTP(S) MLflow server.")
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    env["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
    result = subprocess.run(
        [str(python), "-m", module, *args],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"MLflow operation failed:\n{result.stderr[-5000:]}")
    return json.loads(result.stdout)
