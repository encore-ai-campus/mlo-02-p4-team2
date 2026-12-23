"""배치 준비와 학습 DAG의 실패·정체를 찾아 로컬 점검 기록을 남긴다."""

import hashlib
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import httpx
from airflow.sdk import BaseHook, Param, dag, get_current_context, task
from bosch_training_targets import TRAINING_TARGETS

CONNECTION_ID = "bosch_health_api"
TRAINING_DATA_DAG_ID = "bosch_training_data"
MONITORED_DAGS = (TRAINING_DATA_DAG_ID, *(target[0] for target in TRAINING_TARGETS.values()))
LOG = logging.getLogger(__name__)


def get_json(client: httpx.Client, path: str, **params) -> dict:
    response = client.get(f"/api/v2{path}", params=params)
    response.raise_for_status()
    return response.json()


def optional_detail(client: httpx.Client, path: str, **params) -> dict:
    try:
        return get_json(client, path, **params)
    except (httpx.HTTPError, ValueError) as error:
        LOG.warning("Could not read optional failure detail at %s: %s", path, error)
        return {}


def list_records(client: httpx.Client, path: str, key: str, **filters):
    offset = 0
    while True:
        page = get_json(client, path, limit=100, offset=offset, **filters)
        records = page[key]
        yield from records
        offset += len(records)
        if not records or offset >= page["total_entries"]:
            return


def failure_details(client: httpx.Client, path: str, dag_id: str) -> list[dict]:
    failures = []
    for item in list_records(client, path + "/taskInstances", "task_instances", state="failed"):
        if item["state"] != "failed":
            continue
        detail = {
            "task_id": item["task_id"],
            "try_number": item["try_number"],
            "map_index": item.get("map_index", -1),
        }
        if dag_id == TRAINING_DATA_DAG_ID and item["task_id"] == "trigger_training":
            tasks_path = f"{path}/taskInstances"
            batch = optional_detail(client, f"{tasks_path}/prepare_training_batch/xcomEntries/batch_id")
            if isinstance(batch.get("value"), str):
                detail["batch_id"] = batch["value"]
            log = optional_detail(
                client, f"{tasks_path}/trigger_training/logs/{item['try_number']}",
                full_content="true", map_index=detail["map_index"],
            )
            entries = log.get("content")
            if isinstance(entries, list) and any(
                error.get("exc_type") == "DagIsPaused"
                for entry in entries
                if isinstance(entry, dict)
                for error in entry.get("error_detail") or ()
                if isinstance(error, dict)
            ):
                detail["reason"] = "target_dag_paused"
                target = optional_detail(client, f"{tasks_path}/prepare_training_batch/xcomEntries/target_dag_id")
                if target.get("value") in MONITORED_DAGS[1:]:
                    detail["target_dag_id"] = target["value"]
        failures.append(detail)
    # DAG가 시간 초과 등으로 실패한 경우에도 실행 단위로 기록한다.
    return failures or [{}]


def stalled_since(run: dict, now: datetime, limit: timedelta) -> str | None:
    if run["state"] == "running":
        timestamps = [run.get("start_date")]
    elif run["state"] == "queued":
        timestamps = [run.get("queued_at"), run.get("run_after")]
    else:
        return None
    times = [datetime.fromisoformat(value) for value in timestamps if value]
    if times:
        started = max(times)
        if now - started >= limit:
            return started.isoformat()
    return None


def run_details(dag_id: str, run: dict) -> dict:
    batch = (run.get("conf") or {}).get("data_batch")
    batch_id = batch.get("batch_id") if isinstance(batch, dict) else None
    return {"dag_id": dag_id, "run_id": run["dag_run_id"], "batch_id": batch_id}


def inspect_dag(client: httpx.Client, dag_id: str, now: datetime, lookback: timedelta, stale: timedelta) -> dict:
    path = f"/dags/{dag_id}/dagRuns"
    latest = get_json(client, path, state="success", order_by="-end_date", limit=1)["dag_runs"]
    last_success = {**run_details(dag_id, latest[0]), "end_date": latest[0]["end_date"]} if latest else None
    findings = []
    for run in list_records(
        client, path, "dag_runs", state="failed", end_date_gte=(now - lookback).isoformat(), end_date_lte=now.isoformat(),
    ):
        run_path = f"{path}/{quote(run['dag_run_id'], safe='')}"
        for task in failure_details(client, run_path, dag_id):
            findings.append({"kind": "failed", **run_details(dag_id, run), **task})

    for run in list_records(client, path, "dag_runs", state=["queued", "running"]):
        since = stalled_since(run, now, stale)
        if since is not None:
            findings.append({"kind": "stalled", **run_details(dag_id, run), "state": run["state"], "since": since})
    return {"dag_id": dag_id, "latest_success": last_success, "findings": findings}


def publish_finding(directory: Path, finding: dict) -> bool:
    # 학습 실행과 태스크 시도가 같으면 여러 번 점검해도 같은 기록을 가리킨다.
    signature = [finding.get(key) for key in ("kind", "dag_id", "run_id", "task_id", "map_index", "try_number", "state", "since")]
    event_id = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    target = directory / f"{event_id}.json"
    if target.exists():
        return False
    with TemporaryDirectory(prefix=".finding-", dir=directory) as temporary:
        staged = Path(temporary) / "finding.json"
        staged.write_text(json.dumps(finding, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            # 완성된 파일을 한 번만 공개해 병렬 점검이나 재시도에도 덮어쓰지 않는다.
            os.link(staged, target)
        except FileExistsError:
            return False
    return True


@dag(
    dag_id="bosch_pipeline_health",
    description="Inspect recent training failures and stalled runs.",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["bosch", "monitoring"],
    params={
        "lookback_hours": Param(24, type="integer", minimum=1, description="Lookback for finished failures."),
        "stale_minutes": Param(15, type="integer", minimum=1, description="Age before an active run is reported as stalled."),
    },
)
def bosch_pipeline_health():
    @task(retries=1, retry_delay=timedelta(seconds=30), multiple_outputs=False)
    def inspect_pipeline() -> dict:
        context = get_current_context()
        params = context["params"]
        connection = BaseHook.get_connection(CONNECTION_ID)
        scheme = connection.schema or "http"
        base_url = f"{scheme}://{connection.host}"
        if connection.port is not None:
            base_url += f":{connection.port}"
        now = datetime.now(timezone.utc)
        lookback = timedelta(hours=params["lookback_hours"])
        stale = timedelta(minutes=params["stale_minutes"])

        with httpx.Client(base_url=base_url, timeout=10) as client:
            session = client.post("/auth/token", json={"username": connection.login, "password": connection.password})
            session.raise_for_status()
            client.headers["Authorization"] = f"Bearer {session.json()['access_token']}"
            dags = [inspect_dag(client, dag_id, now, lookback, stale) for dag_id in MONITORED_DAGS]

        home = Path(os.getenv("AIRFLOW_HOME", Path.home() / "airflow")).expanduser().resolve()
        findings_dir = home / "bosch-pipeline-health" / "findings"
        findings_dir.mkdir(parents=True, exist_ok=True)
        monitor_run_id = context["ti"].run_id
        new = 0
        total = 0
        for dag in dags:
            for finding in dag["findings"]:
                total += 1
                new += int(publish_finding(findings_dir, {**finding, "first_seen_at": now.isoformat(), "monitor_run_id": monitor_run_id}))
        summary = {"finding_count": total, "new_count": new, "existing_count": total - new, "dags": dags}
        LOG.info("Pipeline health %s", json.dumps(summary, ensure_ascii=False))
        return summary

    inspect_pipeline()


pipeline_health_dag = bosch_pipeline_health()
