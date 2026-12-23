"""Apply a manually approved L3 model evaluation and verify serving."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
from airflow.sdk import BaseHook, Param, dag, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException
from bosch_mlflow_runtime import run_mlflow


@dag(
    dag_id="bosch_model_promotion",
    description="Apply an approved L3 evaluation and verify the FastAPI serving version.",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["bosch", "mlflow", "promotion"],
    params={
        "evaluation_run_id": Param(type="string", minLength=1, description="Passing bosch_model_evaluation Run ID."),
        "approve": Param(False, type="boolean", description="Explicit approval to change the serving Champion."),
    },
)
def bosch_model_promotion():
    @task(retries=0, multiple_outputs=False)
    def promote_and_verify() -> dict:
        context = get_current_context()
        params = context["params"]
        if params["approve"] is not True:
            raise AirflowFailException("Explicit approval is required to change the serving Champion.")

        evaluation_id = params["evaluation_run_id"]
        key = hashlib.sha256(evaluation_id.encode("utf-8")).hexdigest()[:20]
        home = Path(os.getenv("AIRFLOW_HOME", Path.home() / "airflow")).expanduser().resolve()
        report_path = home / "bosch-model-evaluation" / key / "promotion-evaluation.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("airflow_run_id") != evaluation_id or report.get("eligible") is not True:
            raise AirflowFailException("The requested evaluation run did not pass.")

        connection = BaseHook.get_connection("bosch_serving_api")
        scheme = connection.schema or "http"
        if scheme not in {"http", "https"} or not connection.host:
            raise AirflowFailException("Set the HTTP(S) host on Airflow Connection bosch_serving_api.")
        endpoint = httpx.URL(scheme=scheme, host=connection.host, port=connection.port)
        result = run_mlflow(
            "--report", str(report_path), "--serving-url", str(endpoint), module="tools.mlflow.promote_checkpoint",
        )
        run_id = context["ti"].run_id
        run_key = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:20]
        folder = home / "bosch-model-promotion" / run_key
        folder.mkdir(parents=True, exist_ok=True)
        log_path = folder / "promotion.json"
        result = {**result, "airflow_run_id": run_id, "report_path": str(log_path)}
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete_on_close=False) as staged:
            json.dump(result, staged, indent=2, allow_nan=False)
            staged.write("\n")
            staged.close()
            Path(staged.name).replace(log_path)
        return result

    promote_and_verify()


model_promotion_dag = bosch_model_promotion()
