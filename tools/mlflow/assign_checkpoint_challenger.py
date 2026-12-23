"""Assign the Challenger alias from a passing L3 evaluation."""

import argparse
import json
import os
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from pipelines.dags.bosch_training_targets import TRAINING_TARGETS
from tools.mlflow.evaluate_checkpoint import model_identity


def assign_challenger(report: dict, client: MlflowClient) -> dict:
    checkpoint = report.get("checkpoint")
    if checkpoint not in TRAINING_TARGETS or report.get("eligible") is not True:
        raise ValueError("Challenger assignment requires a passing operational checkpoint evaluation.")

    model_name = TRAINING_TARGETS[checkpoint][1]
    baseline, candidate = (report["models"][role] for role in ("champion", "challenger"))
    if any(item["registered_model"] != model_name for item in (baseline, candidate)):
        raise ValueError("The evaluation contains versions from a different Registry model.")
    current = client.get_model_version_by_alias(model_name, "champion")
    version = client.get_model_version(model_name, candidate["version"])
    if model_identity(current, checkpoint) != baseline:
        raise ValueError("The current Champion changed since evaluation; evaluate the candidate again.")
    if (
        model_identity(version, checkpoint) != candidate or candidate["version"] == baseline["version"]
        or version.tags.get("checkpoint") != checkpoint or version.tags.get("lifecycle") != "candidate"
    ):
        raise ValueError("The evaluated version no longer matches a candidate for this checkpoint.")

    aliases = client.get_registered_model(model_name).aliases
    previous = aliases.get("challenger")
    changed = previous != candidate["version"]
    if aliases.get("champion") != baseline["version"]:
        raise ValueError("The Champion changed since evaluation; evaluate the candidate again.")
    if changed:
        if previous != report["challenger_before"]:
            raise ValueError("The Challenger changed since evaluation; evaluate the candidate again.")
        client.set_registered_model_alias(model_name, "challenger", candidate["version"])
        assigned = client.get_model_version_by_alias(model_name, "challenger")
        if model_identity(assigned, checkpoint) != candidate:
            raise RuntimeError("MLflow did not return the expected Challenger version after assignment.")

    return {
        "status": "assigned" if changed else "already_assigned",
        "evaluation_run_id": report["airflow_run_id"],
        "registered_model": model_name,
        "checkpoint": checkpoint,
        "champion_version": baseline["version"],
        "challenger_version": candidate["version"],
        "mlflow_run_id": candidate["mlflow_run_id"],
        "previous_challenger_version": report["challenger_before"],
        "changed": changed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_registry_uri(os.environ["MLFLOW_TRACKING_URI"])
    report = json.loads(args.report.read_text(encoding="utf-8"))
    print(json.dumps(assign_challenger(report, MlflowClient())))
