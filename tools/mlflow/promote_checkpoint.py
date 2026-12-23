"""Apply an approved checkpoint evaluation to the Registry and FastAPI."""

import argparse
import json
import os
from functools import partial
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

import mlflow
from mlflow import MlflowClient

from pipelines.dags.bosch_training_targets import TRAINING_TARGETS


def request_api(url: str, token: str, method: str, path: str) -> dict:
    endpoint = urlsplit(url)
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
        raise ValueError("FastAPI must have an HTTP(S) serving address.")
    connection_type = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
    connection = connection_type(endpoint.hostname, endpoint.port, timeout=60)
    try:
        connection.request(method, endpoint.path.rstrip("/") + path, headers={"X-Reload-Token": token})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"FastAPI {method} {path} returned HTTP {response.status}.")
        return json.load(response)
    except (HTTPException, OSError) as error:
        raise RuntimeError(f"FastAPI {method} {path} failed ({type(error).__name__}).") from error
    finally:
        connection.close()


def served_identity(api: Callable[[str, str], dict], model_name: str) -> tuple[str, str | None]:
    response = api("GET", "/model")
    model = response.get("models", {}).get(model_name, {})
    return str(model.get("version")), model.get("run_id")


def promote(report: dict, api: Callable[[str, str], dict], registry: MlflowClient) -> dict:
    checkpoint = report.get("checkpoint")
    if checkpoint not in TRAINING_TARGETS or report.get("eligible") is not True:
        raise ValueError("Promotion requires a passing operational checkpoint evaluation.")
    model_name = TRAINING_TARGETS[checkpoint][1]
    baseline, candidate = (report["models"][role] for role in ("champion", "challenger"))
    if any(item.get("registered_model") != model_name for item in (baseline, candidate)):
        raise ValueError("The evaluation report contains versions from a different Registry model.")
    previous = str(baseline["version"]), baseline["mlflow_run_id"]
    approved = str(candidate["version"]), candidate["mlflow_run_id"]
    if previous[0] == approved[0]:
        raise ValueError("The evaluated Champion and candidate must be different versions.")
    rollback_version = registry.get_model_version(model_name, previous[0])
    if rollback_version.status != "READY" or rollback_version.run_id != previous[1]:
        raise ValueError("The evaluated Champion is no longer available for rollback.")
    version = registry.get_model_version(model_name, approved[0])
    if (version.status != "READY" or version.run_id != approved[1]
            or version.tags.get("checkpoint") != checkpoint or version.tags.get("lifecycle") != "candidate"
            or float(version.tags["recheck_threshold"]) != candidate["threshold"]):
        raise ValueError("The approved version no longer matches the evaluated candidate.")

    result = {
        "evaluation_run_id": report["airflow_run_id"], "checkpoint": checkpoint, "registered_model": model_name,
        "previous_version": previous[0], "previous_mlflow_run_id": previous[1],
        "version": approved[0], "mlflow_run_id": approved[1],
    }
    current = registry.get_model_version_by_alias(model_name, "champion")
    current_identity = str(current.version), current.run_id
    served = served_identity(api, model_name)
    if current_identity == approved and served == approved:
        return {**result, "reused": True}
    if current_identity not in (previous, approved) or served not in (previous, approved):
        raise RuntimeError("The Champion or served version changed since evaluation; re-evaluate before promotion.")
    if current_identity == previous and served != previous:
        raise RuntimeError("The serving endpoint must first load the current Champion.")

    try:
        if current_identity == previous:
            registry.set_registered_model_alias(model_name, "champion", approved[0])
        api("POST", "/reload")
        current = registry.get_model_version_by_alias(model_name, "champion")
        if (str(current.version), current.run_id) != approved or served_identity(api, model_name) != approved:
            raise RuntimeError("The expected candidate did not become the Registry Champion and serving version.")
    except Exception as failure:
        try:
            current = registry.get_model_version_by_alias(model_name, "champion")
            current_identity = str(current.version), current.run_id
            if current_identity == approved:
                registry.set_registered_model_alias(model_name, "champion", previous[0])
            elif current_identity != previous:
                raise RuntimeError("The Champion changed during promotion; inspect the Registry and serving state.")
            if served_identity(api, model_name) != previous:
                api("POST", "/reload")
            if served_identity(api, model_name) != previous:
                raise RuntimeError("FastAPI did not reload the previous Champion.")
        except Exception as rollback_error:
            raise RuntimeError(f"Promotion failed and rollback could not be verified: {rollback_error}") from failure
        raise RuntimeError(f"Promotion failed; previous Champion and serving version restored. {failure}") from failure

    return {**result, "reused": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--serving-url", required=True)
    args = parser.parse_args()
    token = os.environ["BOSCH_SERVING_RELOAD_TOKEN"]
    if not token:
        raise ValueError("Set BOSCH_SERVING_RELOAD_TOKEN for promotion.")
    tracking = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking)
    mlflow.set_registry_uri(tracking)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    result = promote(report, partial(request_api, args.serving_url, token), MlflowClient())
    print(json.dumps(result, allow_nan=False))
