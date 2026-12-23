"""학습용 Bosch CSV를 검증하고 배치당 한 번 학습 DAG를 호출한다."""

import csv
import errno
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from airflow.providers.standard.operators.trigger_dagrun import DagIsPaused, TriggerDagRunOperator
from airflow.sdk import Param, dag, get_current_context, task
from bosch_training_targets import MODEL_NAMES, TRAINING_TARGETS

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURE_SCHEMA = REPO_ROOT / "results/top_two/histgb-10-rf-09-handoff/schema/feature_columns.json"
LOG = logging.getLogger(__name__)


def notify_trigger_failure(context: dict) -> None:
    webhook = os.getenv("ALERT_WEBHOOK_OPS")
    if not webhook:
        LOG.warning("Training trigger alert skipped because ALERT_WEBHOOK_OPS is unset.")
        return

    task = context["ti"]
    error = context.get("exception")
    batch_id = task.xcom_pull(task_ids="prepare_training_batch", key="batch_id")
    target = task.xcom_pull(task_ids="prepare_training_batch", key="target_dag_id")
    reason = type(error).__name__
    action = "Airflow에서 호출 태스크 로그를 확인하세요."
    if isinstance(error, DagIsPaused):
        reason = f"{reason} · {target} 일시정지"
        action = "재학습 DAG의 일시정지 상태를 확인한 뒤 재처리 여부를 결정하세요."

    lines = [
        f"[운영 실패] 재학습 호출 실패 · {reason}",
        f"대상 DAG {target or '확인 불가'}",
        f"Run {task.dag_id} / {task.run_id}",
        f"배치 ID {batch_id or '확인 불가'}",
        action,
    ]
    base_url = os.getenv("AIRFLOW__API__BASE_URL", "").rstrip("/")
    if base_url:
        dag_id = quote(task.dag_id, safe="")
        run_id = quote(task.run_id, safe="")
        lines.append(f"{base_url}/dags/{dag_id}/runs/{run_id}")

    try:
        request = Request(
            webhook,
            data=json.dumps({"text": "\n".join(lines)}, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "DiscordBot (https://github.com/encore-ai-campus/mlo-02-p4-team2, 1.0)",
            },
            method="POST",
        )
        with urlopen(request, timeout=5):
            LOG.info("Training trigger alert delivered for run %s", task.run_id)
    except HTTPError as error:
        LOG.warning("Training trigger alert delivery failed with HTTP %s for run %s", error.code, task.run_id)
    except (OSError, ValueError) as error:
        LOG.warning("Training trigger alert delivery failed (%s) for run %s", type(error).__name__, task.run_id)


def source_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"Expected an absolute path to a readable CSV: {path}")
    return path.resolve()


def file_state(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def snapshot_csv(source: Path, target: Path) -> dict:
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as reader, target.open("xb") as writer:
        while data := reader.read(1024 * 1024):
            digest.update(data)
            writer.write(data)
            size += len(data)
    return {"source": str(source), "bytes": size, "sha256": digest.hexdigest()}


def csv_parts(path: Path, expected_header: list[str] | None = None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if expected_header is not None:
            if header != expected_header:
                raise ValueError("The numeric CSV must match the saved feature order and end with Response.")
        elif len(header) < 2 or header[0] != "Id":
            raise ValueError("The date CSV must start with Id and contain at least one date column.")
        for row in reader:
            location = f"{path.name}:{reader.line_num}"
            if len(row) != len(header):
                raise ValueError(f"Incorrect column count in {location}.")
            try:
                part_id = int(row[0])
            except ValueError as error:
                raise ValueError(f"A valid integer Id is required in {location}.") from error
            yield location, part_id, row


def validate_pair(numeric: Path, dates: Path) -> dict:
    features = json.loads(FEATURE_SCHEMA.read_text(encoding="utf-8"))["columns"]
    part_ids = set()
    defects = 0
    for location, part_id, row in csv_parts(numeric, ["Id", *features, "Response"]):
        if part_id in part_ids:
            raise ValueError(f"Duplicate Id {part_id} in {location}.")
        try:
            response = int(row[-1])
        except ValueError as error:
            raise ValueError(f"Response must be 0 or 1 in {location}.") from error
        if response not in (0, 1):
            raise ValueError(f"Response must be 0 or 1 in {location}.")
        part_ids.add(part_id)
        defects += response

    row_count = len(part_ids)
    if not 0 < defects < row_count:
        raise ValueError("The batch must contain rows for both Response classes.")
    for location, part_id, _ in csv_parts(dates):
        if part_id not in part_ids:
            raise ValueError(f"Unexpected or repeated Id {part_id} in {location}.")
        part_ids.remove(part_id)
    if part_ids:
        raise ValueError(f"The date CSV is missing {len(part_ids)} numeric CSV Ids.")
    return {"row_count": row_count, "defect_count": defects, "feature_count": len(features)}


def prepare_batch(numeric_csv: str, date_csv: str, storage: Path) -> dict:
    sources = {
        "train_numeric.csv": source_path(numeric_csv),
        "train_date.csv": source_path(date_csv),
    }
    if sources["train_numeric.csv"].samefile(sources["train_date.csv"]):
        raise ValueError("The numeric and date inputs must be separate files.")
    before = {name: file_state(path) for name, path in sources.items()}
    storage.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".preparing-", dir=storage) as temporary:
        staged = Path(temporary) / "batch"
        staged.mkdir()
        files = {name: snapshot_csv(path, staged / name) for name, path in sources.items()}
        if before != {name: file_state(path) for name, path in sources.items()}:
            raise ValueError("A source CSV changed while the batch was copied. Submit the completed files again.")

        # 경로가 달라도 두 CSV의 내용이 같으면 같은 학습 실행 ID를 사용한다.
        digests = ":".join(file["sha256"] for file in files.values())
        batch_id = hashlib.sha256(digests.encode("ascii")).hexdigest()
        target = storage / batch_id
        if not target.exists():
            counts = validate_pair(staged / "train_numeric.csv", staged / "train_date.csv")
            manifest = {"batch_id": batch_id, **counts, "files": files}
            (staged / "batch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            for path in staged.iterdir():
                path.chmod(0o440)
            # 검증과 기록이 끝난 디렉터리만 공개해 학습이 중간 파일을 읽지 않게 한다.
            try:
                staged.rename(target)
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise

        manifest_path = target / "batch_manifest.json"
        ready = json.loads(manifest_path.read_text(encoding="utf-8"))
        if ready["batch_id"] != batch_id or any(
            ready["files"][name]["sha256"] != file["sha256"] or (target / name).stat().st_size != file["bytes"]
            for name, file in files.items()
        ):
            raise ValueError(f"Published batch does not match its recorded fingerprints: {target}")

    return {
        "batch_id": batch_id,
        "manifest_path": str(manifest_path),
        "numeric_csv": str(target / "train_numeric.csv"),
        "date_csv": str(target / "train_date.csv"),
        "training_run_id": f"batch__{batch_id}",
    }


@dag(
    dag_id="bosch_training_data",
    description="Validate a labeled Bosch CSV batch and dispatch its training run once.",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["bosch", "training"],
    params={
        "numeric_csv": Param(type="string", minLength=1, description="Absolute path to a completed numeric CSV."),
        "date_csv": Param(type="string", minLength=1, description="Absolute path to a completed date CSV."),
        "checkpoint": Param(type="string", enum=list(TRAINING_TARGETS), description="Serving checkpoint to retrain."),
        "model": Param("histgb", enum=[*MODEL_NAMES, "both"], description="Model configuration."),
    },
)
def bosch_training_data():
    @task(retries=0, multiple_outputs=True)
    def prepare_training_batch() -> dict:
        params = get_current_context()["params"]
        checkpoint = params["checkpoint"]
        target_dag_id = TRAINING_TARGETS[checkpoint][0]
        airflow_home = Path(os.getenv("AIRFLOW_HOME", Path.home() / "airflow")).expanduser().resolve()
        batch = prepare_batch(params["numeric_csv"], params["date_csv"], airflow_home / "bosch-training-batches")
        LOG.info("Prepared batch %s for %s run %s", batch["manifest_path"], target_dag_id, batch["training_run_id"])
        return {**batch, "model": params["model"], "target_dag_id": target_dag_id}

    batch = prepare_training_batch()
    TriggerDagRunOperator(
        task_id="trigger_training",
        # Airflow records trigger dependencies before resolving templates, so the DAG ID must be a string.
        trigger_dag_id=str(batch["target_dag_id"]),
        trigger_run_id=batch["training_run_id"],
        conf={
            "numeric_csv": batch["numeric_csv"],
            "date_csv": batch["date_csv"],
            "model": batch["model"],
            "data_batch": {"batch_id": batch["batch_id"], "manifest_path": batch["manifest_path"]},
        },
        logical_date=None,
        reset_dag_run=False,
        skip_when_already_exists=True,
        fail_when_dag_is_paused=True,
        on_failure_callback=notify_trigger_failure,
    )


training_data_dag = bosch_training_data()
