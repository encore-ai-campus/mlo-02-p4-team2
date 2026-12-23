"""Run candidate training separately for each Bosch serving checkpoint."""

import csv
import hashlib
import json
import logging
import os
import subprocess
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

from airflow.sdk import Param, dag, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException
from bosch_training_targets import MODEL_NAMES, TRAINING_TARGETS

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_SCHEMA = REPO_ROOT / "results/top_two/histgb-10-rf-09-handoff/schema/feature_columns.json"
LOG = logging.getLogger(__name__)


def csv_header(value: str) -> tuple[Path, list[str]]:
    path = Path(value).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"Expected an absolute path to a CSV file: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return path.resolve(), next(csv.reader(stream), [])


def make_training_dag(checkpoint: str):
    dag_id, registry_model, feature_count = TRAINING_TARGETS[checkpoint]

    @dag(
        dag_id=dag_id,
        description=f"Train, verify and register a Bosch candidate for {checkpoint}.",
        schedule=None,
        catchup=False,
        max_active_runs=1,
        tags=["bosch", "training", checkpoint],
        params={
            "numeric_csv": Param(type="string", minLength=1, description="Absolute path to train_numeric.csv."),
            "date_csv": Param(type="string", minLength=1, description="Absolute path to train_date.csv."),
            "model": Param("histgb", enum=[*MODEL_NAMES, "both"], description="Model configuration to retrain."),
        },
    )
    def train_checkpoint():
        inputs = check_inputs()
        register_mlflow_candidate(verify_artifacts(inputs, retrain(inputs)))

    @task(retries=0, multiple_outputs=False)
    def check_inputs() -> dict:
        params = get_current_context()["params"]
        numeric_path, numeric_columns = csv_header(params["numeric_csv"])
        date_path, date_columns = csv_header(params["date_csv"])
        features = json.loads(RAW_SCHEMA.read_text(encoding="utf-8"))["columns"]
        if numeric_path == date_path or numeric_columns != ["Id", *features, "Response"]:
            raise ValueError("The numeric CSV must match the saved feature order and be separate from the date CSV.")
        if len(date_columns) < 2 or date_columns[0] != "Id":
            raise ValueError("The date CSV must start with Id and include at least one date column.")

        default_python = Path.home() / ".venvs" / "bosch-training" / "bin" / "python"
        training_python = Path(os.environ.get("BOSCH_TRAINING_PYTHON", default_python)).expanduser()
        if not training_python.is_absolute() or not training_python.is_file() or not os.access(training_python, os.X_OK):
            raise ValueError(f"Training Python is not executable: {training_python}")

        LOG.info("Checked raw CSV headers for %s training (%d model features)", checkpoint, feature_count)
        return {
            "numeric_csv": str(numeric_path),
            "date_csv": str(date_path),
            "model": params["model"],
            "training_python": str(training_python),
        }

    @task(retries=1, retry_delay=timedelta(seconds=30), multiple_outputs=False)
    def retrain(inputs: dict) -> dict:
        ti = get_current_context()["ti"]
        airflow_home = Path(os.environ.get("AIRFLOW_HOME", Path.home() / "airflow")).expanduser().resolve()
        run_key = hashlib.sha256(ti.run_id.encode("utf-8")).hexdigest()[:20]
        run_dir = airflow_home / "bosch-training" / checkpoint / run_key
        run_dir.mkdir(parents=True, exist_ok=True)
        attempt_dir = Path(mkdtemp(prefix=f"try-{ti.try_number:02d}-", dir=run_dir))
        artifacts_dir = attempt_dir / "artifacts"
        log_path = attempt_dir / "training.log"
        command = [
            inputs["training_python"], "-m", "pipelines.checkpoint_training",
            "--numeric", inputs["numeric_csv"],
            "--dates", inputs["date_csv"],
            "--checkpoint", checkpoint,
            "--model", inputs["model"],
            "--output-dir", str(artifacts_dir),
        ]

        LOG.info("Training %s, attempt %d, output %s", ti.run_id, ti.try_number, artifacts_dir)
        with log_path.open("x", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"Retraining exited with status {result.returncode}. See {log_path}")

        return {"output_dir": str(artifacts_dir), "try_number": ti.try_number, "training_log": str(log_path)}

    @task(retries=0)
    def verify_artifacts(inputs: dict, trained: dict) -> str:
        models = MODEL_NAMES if inputs["model"] == "both" else (inputs["model"],)
        output_dir = Path(trained["output_dir"])
        command = [
            inputs["training_python"], "-m", "pipelines.verify_training_artifacts",
            str(output_dir), str(feature_count), *models, "--checkpoint", checkpoint,
        ]
        result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", check=False)
        if result.returncode != 0:
            raise RuntimeError(f"Artifact verification failed in {output_dir}:\n{result.stderr.strip()}")

        context = get_current_context()
        manifest = {
            "checkpoint": checkpoint,
            "dag_id": dag_id,
            "run_id": context["ti"].run_id,
            "training_try_number": trained["try_number"],
            "training_log": trained["training_log"],
            "numeric_csv": inputs["numeric_csv"],
            "date_csv": inputs["date_csv"],
            "models": list(models),
            "feature_count": feature_count,
            **json.loads(result.stdout),
        }
        data_batch = (context["dag_run"].conf or {}).get("data_batch")
        if data_batch is not None:
            manifest["data_batch"] = data_batch
        manifest_path = output_dir / "manifest.json"
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_dir, delete_on_close=False) as staged:
            json.dump(manifest, staged, ensure_ascii=False, indent=2)
            staged.write("\n")
            staged.close()
            Path(staged.name).replace(manifest_path)
        LOG.info("Verified %s; manifest saved at %s", ", ".join(manifest["files"]), manifest_path)
        return str(manifest_path)

    @task(retries=1, retry_delay=timedelta(seconds=30), multiple_outputs=False)
    def register_mlflow_candidate(manifest_path: str) -> dict:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

        run_id = get_current_context()["ti"].run_id
        if manifest["run_id"] != run_id or manifest["dag_id"] != dag_id or manifest["checkpoint"] != checkpoint:
            raise AirflowFailException("The verified manifest belongs to a different Airflow run.")

        default_python = Path.home() / ".venvs" / "bosch-mlflow" / "bin" / "python"
        mlflow_python = Path(os.environ.get("BOSCH_MLFLOW_PYTHON", default_python)).expanduser()
        if not mlflow_python.is_absolute() or not mlflow_python.is_file() or not os.access(mlflow_python, os.X_OK):
            raise AirflowFailException(f"MLflow Python is not executable: {mlflow_python}")

        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
        command = [
            str(mlflow_python), "-m", "tools.mlflow.register_candidate",
            "--manifest", manifest_path, "--tracking-uri", tracking_uri,
        ]
        registrations = {}
        for algorithm in manifest["models"]:
            result = subprocess.run(
                [*command, "--model", algorithm], cwd=REPO_ROOT,
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(f"MLflow candidate registration failed for {run_id}/{algorithm}:\n{result.stderr.strip()}")
            registration = json.loads(result.stdout)
            if (registration["airflow_run_id"], registration["registered_model"], registration["algorithm"]) != (
                run_id, registry_model, algorithm
            ):
                raise AirflowFailException("MLflow returned a candidate linked to a different run, checkpoint or algorithm.")
            LOG.info("MLflow candidate registration %s", json.dumps(registration, sort_keys=True))
            registrations[algorithm] = registration

        # 기존 XCom의 등록 정보는 유지하고 알고리즘별 결과를 함께 반환한다.
        return {**registrations[manifest["models"][0]], "registrations": registrations}

    return train_checkpoint()


l3_entry_training_dag = make_training_dag("l3_entry")
l3_mid_training_dag = make_training_dag("l3_mid")
