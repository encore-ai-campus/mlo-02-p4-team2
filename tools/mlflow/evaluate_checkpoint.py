"""Evaluate a pinned operational candidate and its current Champion."""

import argparse
import hashlib
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow.sklearn
import numpy as np
from mlflow import MlflowClient

from experiments.top_two.l3_mid.train import scores_of
from pipelines.checkpoint_training import evaluation, feature_columns, prepare_matrix
from pipelines.dags.bosch_training_targets import TRAINING_TARGETS


def model_identity(model, checkpoint: str) -> dict:
    if model.status != "READY" or not model.run_id:
        raise ValueError("The model version must be READY and linked to a Tracking Run.")
    tags = model.tags or {}
    if tags.get("checkpoint", checkpoint) != checkpoint:
        raise ValueError("Registry checkpoint tag does not match the selected checkpoint.")
    threshold = float(tags["recheck_threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("The model must have a valid recheck_threshold.")
    return {
        "registered_model": model.name, "version": str(model.version), "mlflow_run_id": model.run_id,
        "uri": f"models:/{model.name}/{model.version}", "threshold": threshold,
    }


def evaluate_checkpoint(checkpoint: str, candidate_number: str, numeric: Path, dates: Path) -> dict:
    client = MlflowClient()
    model_name = TRAINING_TARGETS[checkpoint][1]
    challenger_before = client.get_registered_model(model_name).aliases.get("challenger")
    champion = client.get_model_version_by_alias(model_name, "champion")
    challenger = client.get_model_version(model_name, candidate_number)
    if str(champion.version) == str(challenger.version):
        raise ValueError("Select a candidate version different from the current Champion.")
    if challenger.tags.get("checkpoint") != checkpoint or challenger.tags.get("lifecycle") != "candidate":
        raise ValueError("The selected version must be a registered candidate for this checkpoint.")
    pair = {
        "champion": model_identity(champion, checkpoint),
        "challenger": model_identity(challenger, checkpoint),
    }
    columns = feature_columns(checkpoint)
    with TemporaryDirectory(prefix="bosch-checkpoint-evaluation-") as work:
        matrix, labels, split = prepare_matrix(numeric, dates, checkpoint, columns, Path(work))
        test = split["splits"]["Test"]
        values = matrix[test["start"]:test["stop"]]
        truth = labels[test["start"]:test["stop"]]
        if not 0 < test["positive"] < test["count"]:
            raise ValueError("The evaluation split must contain both Response classes.")
        metrics = {}
        for role, identity in pair.items():
            model = mlflow.sklearn.load_model(identity["uri"])
            if model.n_features_in_ != len(columns) or list(model.classes_) != [0, 1]:
                raise ValueError(f"The {role} model is incompatible with the checkpoint feature schema.")
            scores = np.round(scores_of(model, values), 6)
            metrics[role] = evaluation(truth, scores, identity["threshold"])
        feature_hash = hashlib.sha256()
        for start in range(0, len(values), 8192):
            feature_hash.update(np.ascontiguousarray(values[start:start + 8192], dtype="<f4"))
        del values, matrix
    return {
        "checkpoint": checkpoint, "models": pair, "metrics": metrics, "challenger_before": challenger_before,
        "data": {
            "split": "chronological_checkpoint_test", "parts": test["count"], "positive_parts": test["positive"],
            "feature_count": len(columns), "chronological_ids_sha256": test["ids_sha256"],
            "features_sha256": feature_hash.hexdigest(), "labels_sha256": hashlib.sha256(truth).hexdigest(),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=TRAINING_TARGETS, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--numeric", type=Path, required=True)
    parser.add_argument("--dates", type=Path, required=True)
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_registry_uri(os.environ["MLFLOW_TRACKING_URI"])
    with redirect_stdout(sys.stderr):
        result = evaluate_checkpoint(args.checkpoint, args.version, args.numeric, args.dates)
    print(json.dumps(result, allow_nan=False))
