"""Airflow에서 검증을 마친 모델을 MLflow 후보로 등록한다.

Airflow의 manifest.json에서 학습 실행과 산출물을 확인한 뒤, MLflow Tracking에
평가 지표와 산출물을 저장하고 Registry에 같은 Tracking Run을 가리키는 버전을 만든다.
"""

import argparse
import hashlib
import json
import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path

import joblib
import mlflow.sklearn
import numpy as np
from mlflow import MlflowClient
from mlflow.models import infer_signature

from pipelines.dags.bosch_training_targets import MODEL_NAMES, TRAINING_TARGETS
from pipelines.verify_training_artifacts import verify_output

HANDOFF = Path(__file__).resolve().parents[2] / "results" / "top_two" / "histgb-10-rf-09-handoff"
FEATURE_SCHEMA = HANDOFF / "schema" / "feature_columns.json"
EXPERIMENT_NAME = "bosch-airflow-training"
# 전체 공정의 수치 특성을 쓰는 실험 모델이므로 L3 진입 서빙 모델과 이름을 구분한다.
MODEL_NAME = "bosch-histgb-full-numeric"
MANIFEST_ARTIFACT = "airflow/manifest.json"
# 모델별로 서빙에서 필요한 skops 타입만 허용한다.
TRUSTED_MODEL_TYPES = {
    "histgb": ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
    "random_forest": ["sklearn.tree._tree.Tree"],
}


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def register_candidate(manifest_path: Path, tracking_uri: str, algorithm: str = "histgb") -> dict:
    """완료 기록을 검증하고 새 후보 또는 일치하는 기존 버전의 정보를 반환한다."""
    manifest_path = manifest_path.resolve()
    if manifest_path.name != "manifest.json":
        raise ValueError("Use the manifest.json created by verify_artifacts.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = manifest["models"]
    if algorithm not in models or not set(models) <= set(MODEL_NAMES):
        raise ValueError(f"The manifest must cover the requested verified model: {algorithm}.")

    output_dir = manifest_path.parent
    checkpoint = manifest.get("checkpoint")
    if checkpoint is None:
        if algorithm != "histgb":
            raise ValueError("Legacy full-process manifests support HistGB registration only.")
        dag_id, model_name, schema = "bosch_model_training", MODEL_NAME, FEATURE_SCHEMA
        input_contract = "bosch_full_numeric"
    else:
        if checkpoint not in TRAINING_TARGETS:
            raise ValueError(f"Unsupported training checkpoint: {checkpoint}")
        dag_id, model_name, expected_count = TRAINING_TARGETS[checkpoint]
        if manifest.get("dag_id") != dag_id or manifest["feature_count"] != expected_count:
            raise ValueError("The model training manifest does not match the checkpoint DAG.")
        schema = output_dir / "feature_columns.json"
        input_contract = f"bosch_{checkpoint}"
    feature_count = len(json.loads(schema.read_text(encoding="utf-8"))["columns"])
    if feature_count != manifest["feature_count"]:
        raise ValueError("The manifest feature count differs from the saved feature schema.")

    # 등록 시점에도 파일 목록과 분할 건수가 Airflow의 완료 기록과 일치하는지 검사한다.
    verified = verify_output(output_dir, feature_count, models, checkpoint)
    if set(verified["files"]) != set(manifest["files"]) or verified["split_counts"] != manifest["split_counts"]:
        raise ValueError("The files or split counts differ from the verified manifest.")

    model_path = output_dir / f"{algorithm}_retrained.joblib"
    # 같은 태그를 Tracking Run과 Registry 버전에 저장해 어느 쪽에서든 학습 실행을 찾을 수 있다.
    tags = {
        "lifecycle": "candidate",
        "algorithm": algorithm,
        "input_contract": input_contract,
        "airflow_dag_id": dag_id,
        "airflow_run_id": manifest["run_id"],
        "airflow_try_number": str(manifest["training_try_number"]),
        "airflow_manifest_artifact": MANIFEST_ARTIFACT,
        "airflow_manifest_sha256": file_sha256(manifest_path),
        "source_model_sha256": file_sha256(model_path),
    }
    if checkpoint is not None:
        thresholds = verified["recheck_thresholds"]
        if thresholds != manifest.get("recheck_thresholds"):
            raise ValueError("The recheck thresholds differ from the verified manifest.")
        tags.update(checkpoint=checkpoint, recheck_threshold=str(thresholds[algorithm]))

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient()
    # 완료 기록과 원본 모델의 해시가 모두 같을 때 기존 버전을 재사용한다.
    versions = client.search_model_versions(f"name = '{model_name}'")
    for candidate in versions:
        if candidate.tags.get("algorithm", "histgb") == algorithm and all(
            candidate.tags.get(key) == tags[key] for key in ("airflow_manifest_sha256", "source_model_sha256")
        ):
            return registration_details(candidate, reused=True)

    metrics_path = output_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))[algorithm]
    config = json.loads((HANDOFF / "training" / "selected_configs.json").read_text(encoding="utf-8"))
    params = {
        "feature_count": feature_count,
        "input_dtype": "float32",
        "missing_values": "native_nan",
        "decision_threshold": float(tags["recheck_threshold"]) if checkpoint is not None else config["threshold"],
        "positive_class": config["positive_label"],
        "scikit_learn_version": version("scikit-learn"),
    }
    model = joblib.load(model_path)
    # 합성 입력으로 입력 배열의 형태와 클래스 확률의 형태를 MLflow 규격에 저장한다.
    example = np.zeros((2, feature_count), dtype=np.float32)
    example[1, :] = 1
    signature = infer_signature(example, model.predict_proba(example))
    requirements = (HANDOFF / "training" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    requirements += [f"mlflow=={mlflow.__version__}", f"skops=={version('skops')}"]

    experiment = mlflow.set_experiment(EXPERIMENT_NAME)
    # Tracking Run 하나에 평가 지표, Airflow 완료 기록, 모델을 함께 묶는다.
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=manifest["run_id"], tags=tags):
        mlflow.log_params(params)
        mlflow.log_metrics({
            f"{split.lower()}_{key}": value
            for split, scores in metrics.items()
            for key, value in scores.items()
            if value is not None
        })
        for artifact in (manifest_path, metrics_path, output_dir / "split.json", schema):
            mlflow.log_artifact(str(artifact), artifact_path="airflow")
        logged = mlflow.sklearn.log_model(
            sk_model=model,
            name=algorithm,
            serialization_format="skops",
            skops_trusted_types=TRUSTED_MODEL_TYPES[algorithm],
            signature=signature,
            input_example=example,
            pyfunc_predict_fn="predict_proba",
            pip_requirements=requirements,
            metadata={**params, "feature_schema_artifact": "airflow/feature_columns.json"},
        )
        # 이미 기록한 모델 URI로 등록하므로 Registry 버전에 출처인 Tracking Run이 연결된다.
        candidate = mlflow.register_model(logged.model_uri, model_name, tags=tags)
    return registration_details(candidate, reused=False)


def registration_details(candidate, *, reused: bool) -> dict:
    """Registry가 준비를 마친 버전만 등록 결과로 반환한다."""
    if candidate.status != "READY":
        raise RuntimeError(f"Candidate version {candidate.version} has registry status {candidate.status}.")
    return {
        "registered_model": candidate.name,
        "algorithm": candidate.tags.get("algorithm", "histgb"),
        "version": candidate.version,
        "status": candidate.status,
        "mlflow_run_id": candidate.run_id,
        "airflow_run_id": candidate.tags["airflow_run_id"],
        "manifest_artifact": candidate.tags["airflow_manifest_artifact"],
        "reused": reused,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Verified Airflow manifest.json.")
    parser.add_argument("--tracking-uri", required=True, help="MLflow Tracking and Registry server URI.")
    parser.add_argument("--model", choices=MODEL_NAMES, default="histgb", help="Verified algorithm to register.")
    args = parser.parse_args()
    # Airflow가 결과 JSON 하나를 읽도록 MLflow의 진행 메시지는 stderr로 보낸다.
    with redirect_stdout(sys.stderr):
        registration = register_candidate(args.manifest, args.tracking_uri, args.model)
    print(json.dumps(registration))
