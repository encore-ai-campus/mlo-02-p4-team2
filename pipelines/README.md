# Bosch 운영 모델 재학습 DAG

Airflow의 운영 재학습 DAG는 지점별로 수동 실행합니다. CSV 입력을 확인하고 [지점별 학습 스크립트](checkpoint_training.py)에서 부품별 판정 시각을 계산한 뒤, 그 시각 전에 측정이 끝난 값으로 학습합니다. 데이터는 판정 시각과 부품 ID 순으로 Train 60%, Validation 20%, Test 20%로 분할합니다. Validation 상위 5% 점수를 재검사 기준으로 정하고 같은 기준을 Test에 적용합니다.

| 지점 | 재학습 DAG | 모델 입력 | MLflow 후보 등록 대상 |
|---|---|---|---|
| `l3_entry` · L3 진입 직전 | `bosch_l3_entry_training` | L3 첫 관측 전 L0~L2 측정값 723열 | `bosch-l3-risk` |
| `l3_mid` · L3 중간 | `bosch_l3_mid_training` | 968열 중 L3 중간 도달 전에 측정이 끝난 값 | `bosch-l3-mid-risk` |

두 DAG 모두 표에 적힌 입력 스키마를 확인한 뒤 [등록 스크립트](../tools/mlflow/register_candidate.py)로 학습한 모델을 해당 Registry에 후보로 등록합니다. HistGB와 랜덤포레스트는 각각 별도 모델 버전과 MLflow Run으로 기록합니다. 등록 시 `algorithm`, `checkpoint`, 모델별 `recheck_threshold` 태그를 남깁니다. 서빙 버전 교체는 팀 승인 절차에서 진행합니다. Airflow DAG 폴더는 이 저장소의 `pipelines/dags`를 가리켜야 합니다.

## 학습 환경 준비

Airflow가 실행되는 Linux 환경에서 학습용 Python 3.12 가상환경을 만듭니다. 아래 명령은 저장소 루트에서 실행합니다.

```bash
python3 -m venv ~/.venvs/bosch-training
~/.venvs/bosch-training/bin/python -m pip install \
  -r results/top_two/histgb-10-rf-09-handoff/training/requirements.txt
```

다른 위치에 학습 환경을 만들었다면 Airflow를 시작하는 셸에서 `BOSCH_TRAINING_PYTHON`을 해당 가상환경의 `bin/python` 절대 경로로 설정합니다.

## MLflow 환경 준비

학습한 모델을 후보로 등록할 때 사용하는 별도 Python 3.12 가상환경을 저장소 루트에서 준비합니다.

```bash
python3 -m venv ~/.venvs/bosch-mlflow
~/.venvs/bosch-mlflow/bin/python -m pip install -r tools/mlflow/requirements.txt
```

로컬 MLflow를 사용하는 경우 별도 터미널에서 서버를 실행합니다.

```bash
mkdir -p "$HOME/bosch-mlflow/artifacts"
~/.venvs/bosch-mlflow/bin/mlflow server --host 127.0.0.1 --port 5000 --workers 1 \
  --backend-store-uri "sqlite:///$HOME/bosch-mlflow/mlflow.db" \
  --artifacts-destination "$HOME/bosch-mlflow/artifacts"
```

기본 접속 주소는 `http://127.0.0.1:5000`입니다. 다른 서버에 연결할 때는 Airflow를 시작하는 셸에서 `MLFLOW_TRACKING_URI`를 설정합니다. 등록용 Python의 경로를 바꿀 때는 같은 셸에서 `BOSCH_MLFLOW_PYTHON`에 가상환경의 `bin/python` 절대 경로를 지정합니다.

## 수동 실행과 결과 확인

Airflow UI에서 원하는 지점의 학습 DAG를 활성화하고 **Trigger Dag**를 선택합니다.

- `numeric_csv`와 `date_csv`에는 Airflow에서 읽을 수 있는 원본 CSV의 절대 경로를 입력합니다. WSL에서는 Windows의 `C:` 드라이브를 `/mnt/c/` 아래에서 찾을 수 있습니다.
- `model`은 `histgb`(기본값), `random_forest`, `both` 중에서 선택합니다.
- 실행 결과 경로는 `retrain` 태스크 로그에서 볼 수 있습니다. `$AIRFLOW_HOME/bosch-training/<checkpoint>/`(기본 `~/airflow/bosch-training/<checkpoint>/`) 아래에 실행별 폴더와 `try-01-*`, `try-02-*` 같은 시도별 폴더가 생깁니다. 각 시도의 `training.log`는 해당 시도 폴더에 남습니다.
- 재학습이 실패하면 Airflow가 30초 뒤 한 번 더 시도합니다. `verify_artifacts` 로그에 기록된 `manifest.json`에는 검증을 끝낸 모델, 산출물 목록, 분할별 건수가 들어 있습니다.
- `register_mlflow_candidate`는 산출물 검증 후 학습한 모델을 등록합니다. `model=both`라면 같은 지점의 Registry에 HistGB와 랜덤포레스트가 순서대로 별도 후보 버전으로 등록됩니다.
- 등록 태스크 로그와 XCom의 `registrations`에서 모델별 MLflow Run ID와 Registry 버전을 확인할 수 있습니다. 같은 모델의 `manifest.json`과 모델 파일 해시가 모두 일치하는 버전은 재사용합니다. 먼저 등록한 모델이 있어도 등록 태스크를 재실행하면 남은 모델만 새 버전으로 등록합니다.

## 새 학습 데이터 배치 제출

새 CSV 쌍을 받으면 `bosch_training_data`와 대상 학습 DAG를 활성화한 뒤, `bosch_training_data`를 수동 실행합니다. `numeric_csv`와 `date_csv`에 원본 CSV의 절대 경로를 넣고 `checkpoint`에 `l3_entry` 또는 `l3_mid`를 지정합니다. 같은 배치로 두 지점을 학습하려면 지점별로 한 번씩 제출합니다.

1. `prepare_training_batch`가 두 CSV의 헤더, 부품 `Id`의 중복과 일치 여부, 각 부품의 `Response` 값(`0` 또는 `1`)을 검사합니다. 준비가 끝난 CSV 사본과 건수·SHA-256은 `$AIRFLOW_HOME/bosch-training-batches/<batch_id>/`에 보관합니다. `AIRFLOW_HOME`의 기본 경로는 `~/airflow`입니다.
2. `trigger_training`은 검증된 CSV 사본을 선택한 지점의 학습 DAG에 전달하고 `batch__<batch_id>` Run을 생성합니다. 배치 ID는 두 CSV의 내용으로 계산합니다. 같은 지점에 같은 배치를 다시 제출하면 `trigger_training`이 `skipped`로 끝납니다. 대상 DAG가 일시정지 상태라면 호출 태스크가 실패하고 상위 Run에 로그가 남습니다. 전체 공정 재학습 DAG를 대신해 위 두 지점 DAG를 사용하며, 이전 배치 Run을 이관하려면 지점을 명시해 다시 제출합니다.
3. 학습 Run의 `manifest.json`에서 `data_batch`를 확인하면 어떤 배치와 `batch_manifest.json`을 사용했는지 추적할 수 있습니다. 입력 오류는 준비 DAG의 로그에 남습니다.

이미 같은 원본 CSV로 L3 중간 학습을 실행한 뒤 RF 후보를 추가로 만들려면, `bosch_l3_mid_training`을 직접 수동 실행합니다. 같은 CSV 경로와 `model=random_forest`를 지정하면 별도 학습 Run으로 등록됩니다. 이 경로에서도 L3 중간 시각 이후 측정값을 마스킹합니다.

### 재학습 호출 실패 알림

`trigger_training`이 최종 실패하면 지정된 알림 수신 주소에 `{"text": "알림 내용"}` 형식의 JSON을 HTTP POST로 전송합니다. 메시지에는 대상 DAG, Airflow Run ID, 배치 ID, 실패 사유가 포함됩니다. 대상 DAG가 일시정지 상태였다면 `DagIsPaused`를 표시합니다. 성공하거나 중복 배치로 건너뛴 실행은 발송 대상에서 제외됩니다.

팀에서 사용할 알림 채널을 정한 뒤, 이 JSON 형식을 처리할 수 있는 웹훅이나 중계 서비스의 주소를 `ALERT_WEBHOOK_OPS`로 설정합니다. Kubernetes에서는 주소를 Secret으로 관리하고 Airflow 태스크 실행 환경에 주입합니다. `AIRFLOW__API__BASE_URL`에 팀원이 접속하는 Airflow 주소를 지정하면 메시지에 Run 링크가 포함됩니다. 수신 주소 미설정이나 전송 실패는 Airflow 로그에 기록합니다.

## 학습 파이프라인 상태 점검

`bosch_pipeline_health`는 `bosch_training_data`, `bosch_l3_entry_training`, `bosch_l3_mid_training`의 최근 실패, 오래 대기하거나 실행 중인 Run, 마지막 성공 Run을 조회합니다. Airflow Connection `bosch_health_api`에 이 DAG들의 Run, 태스크 로그, XCom을 읽을 수 있는 계정을 설정합니다. 로컬 Simple Auth 환경에서는 연결 유형을 HTTP로 지정하고 Host `127.0.0.1`, Schema `http`, Port `8080`과 계정의 Login, Password를 입력합니다.

Connection을 설정한 후 `bosch_pipeline_health`를 수동 실행하면 최근 24시간의 실패와 15분 이상 정체된 Run을 확인합니다. 실행 화면에서 `lookback_hours`와 `stale_minutes`를 바꿀 수 있습니다. `trigger_training`이 실패하면 배치 준비 태스크의 XCom에서 배치 ID를 조회합니다. 호출 로그에서 `DagIsPaused`가 확인되면 `reason=target_dag_paused`와 대상 DAG ID를 기록합니다. XCom 또는 로그 조회가 실패하면 확인 가능한 Run ID와 태스크 정보로 점검을 계속합니다.

기록은 태스크 로그와 XCom에서 확인할 수 있습니다. 새 점검 기록은 `$AIRFLOW_HOME/bosch-pipeline-health/findings/`에 한 번만 저장되므로 같은 실패를 다시 확인해도 기존 파일을 유지합니다. 재학습 DAG의 일시정지 해제와 실패 Run 재처리는 운영자가 관리합니다. FastAPI 및 Evidently 점검 등 재학습 결과에 의존하지 않는 DAG는 각자의 실행 조건에 따라 진행합니다.

Airflow Run 이력과 태스크 로그의 보존 기간은 메타데이터 DB와 로그 저장소의 정리 정책을 따릅니다. Kubernetes에서 점검 JSON을 Pod 재시작 후에도 보존하려면 여러 점검 실행이 동일한 영구 볼륨의 `findings/` 디렉터리를 사용해야 합니다.

## FastAPI 서빙 점검

Airflow Connection `bosch_serving_api`를 `Generic` 유형으로 만듭니다. `Host`, `Schema`, `Port`에는 Airflow 태스크가 접속할 수 있는 FastAPI 주소를 넣습니다. 같은 WSL에서 [FastAPI](../serving/README_predict.md)를 8000번 포트에 실행했다면 `127.0.0.1`, `http`, `8000`을 각각 입력합니다.

`bosch_fastapi_check`의 일시정지를 해제한 뒤 수동 실행합니다.

1. `check_health`는 `GET /health`가 HTTP 200과 `status=ok`를 반환하는지 확인합니다. 실패하면 10초 후 한 번 더 시도합니다.
2. `check_model`은 `GET /model`에서 기본 모델의 이름·버전·MLflow Run ID를 읽어 `/health`와 비교합니다. 예측 시험에서 기본 모델 외의 모델을 쓸 때는 `prediction_model`에 해당 Registry 모델 이름을 넣습니다.
3. `check_prediction`은 `prediction_request`를 제출했을 때만 `POST /predict`를 한 번 호출합니다. 부품 번호, 예측 지점, 모델 버전, 위험 점수, 기준 점수와 `PASS`/`RECHECK` 판정을 비교합니다. 입력이 없으면 이 태스크만 `skipped`로 끝납니다. 모델과 예측 결과 요약은 태스크 로그와 XCom에서 확인할 수 있습니다.

예측은 `HOLD`나 `RECHECK` 응답에 따라 알림을 보낼 수 있으므로, 아래 예시는 알림 웹훅을 비활성화한 검증용 FastAPI에 제출합니다. 예측 시험에는 재검사 기준 점수가 설정된 모델이 필요합니다.

```json
{
  "prediction_request": {
    "part_id": 1234,
    "checkpoint": "l3_entry",
    "cutoff": 1360.52,
    "records": {
      "L0_S0_D1": 1300.1,
      "L0_S0_F0": 0.03
    }
  }
}
```

사용할 수 있는 예측 지점은 [FastAPI 요청 계약](../serving/README_predict.md)의 `prior_line_end`, `l3_entry`, `l3_mid`입니다. 968열 HistGB 모델의 전체 Test 데이터 재평가는 이 API 점검과 별도로 수행합니다.

## Evidently 리플레이 점검

`bosch_drift_check`는 FastAPI에 시험 요청을 보내는 리플레이 Job 완료 후, 해당 리플레이의 **L3 진입 부품 전체**를 Evidently Job 한 번으로 점검합니다. Airflow에서 수동으로 실행합니다. 리플레이는 FastAPI 알림을 보낼 수 있으므로 알림 웹훅을 비활성화한 검증 환경에서 실행합니다.

1. `run_replay`는 `monitoring` 네임스페이스에서 리플레이 Job을 실행합니다. 결과를 `/shared/feed/replay/airflow/<run_key>/<리플레이시각>/`에 저장합니다. `run_key`는 Airflow Run ID에서 계산합니다.
2. `run_evidently`는 이번 Run 전용 리플레이 폴더를 읽어 이미 완료된 다른 리플레이가 섞이는 것을 막습니다. 결과는 `/shared/drift/airflow-runs/<run_key>/replay-runs/<리플레이시각>/latest_summary.json`과 `windows/l3_entry-full-replay/report.html`에 저장됩니다. 동일 Airflow Run의 재시도는 기존 Job 이름과 결과 경로를 재사용합니다.
3. `read_drift_summary`는 결과 PVC를 읽기 전용으로 연결한 Pod에서 `latest_summary.json`을 읽고 XCom과 태스크 로그에 요약을 남깁니다. `findings`의 `normal`, `drift`, `missing`, `insufficient_data`로 결과를 확인합니다. 데이터 부족과 결측 알림은 함께 나올 수 있습니다. L3 진입 부품이 0건이면 Evidently가 요약 파일을 생성하지 않으므로 `no_l3_entries`와 `insufficient_data`를 기록합니다. 실행 오류나 대상 파일 불일치는 태스크 실패로 표시합니다.

[Evidently 준비 절차](../monitoring/drift/README.md#쿠버네티스-job)에 따라 리플레이 입력, 기준 Parquet, 최신 이미지, PVC를 준비합니다. Airflow 환경에 Kubernetes provider를 설치하고 `kubernetes_default` Connection을 설정합니다. 연결 계정에 `monitoring`에서 Job 생성·상태 조회와 Pod 생성·조회·로그 읽기·삭제 권한이 필요합니다. `findings`는 점검 결과를 보고하며 재학습 시작은 라벨이 준비된 CSV를 받는 `bosch_training_data`에서 진행합니다.

## MLflow Champion과 Challenger 평가

운영 모델은 `checkpoint=l3_entry` 또는 `l3_mid`와 평가할 `candidate_version`을 지정합니다. 해당 지점의 현행 Champion과 후보를 같은 부품에서 채점합니다. 각 버전의 `recheck_threshold` 태그를 사용하며, 판정 시각 이후 측정값을 마스킹한 시간순 Test 구간을 평가합니다. 이 구간은 학습에 사용하지 않은 데이터로 준비합니다.

두 옵션을 비워 실행하면 아래 기존 전체 공정 실험 절차를 사용합니다.

`bosch_model_evaluation`은 전체 공정 968열 실험의 `bosch-f1-tuning`에 설정된 두 별칭을 읽고, 평가가 끝날 때까지 같은 모델 버전을 사용합니다. 공용 서버를 가리키도록 Airflow를 시작하는 셸에 `MLFLOW_TRACKING_URI`를 설정하고, 앞의 MLflow 환경 준비 절차에 따른 Python을 사용합니다.

1. DAG의 일시정지를 해제한 뒤 수동 실행합니다. `numeric_csv`와 `date_csv`에는 정답 `Response`가 포함된 원본 `train_numeric.csv`와 `train_date.csv`의 절대 경로를 넣습니다.
2. `resolve_model_pair`는 두 별칭의 버전과 MLflow Run ID를 고정합니다. `evaluate_same_test`는 마지막 유효 공정 시각과 부품 `Id`로 정렬한 60:20:20 분할에서 원래 [잠근 Test 구간](../results/top_two/histgb-10-rf-09-handoff/training/original_split.json)의 ID 해시를 확인합니다. 두 모델이 동일한 행을 예측하고, 각 모델에 저장된 전처리와 등록 시 기록한 판정 기준 `0.5`를 사용합니다.
3. `check_promotion_criteria`는 Challenger의 F1 개선, Recall 하락 허용 범위, 추가 오탐 허용 건수를 각각 확인합니다. 기본값은 F1 개선 필수, Recall 하락 0, 오탐 증가 0입니다. 팀 기준을 적용하려면 실행 매개변수 `min_f1_gain`, `max_recall_drop`, `max_extra_false_positives`를 지정합니다. F1과 Recall 차이는 0~1 척도의 절대 차이입니다.

판정은 `check_promotion_criteria`의 XCom과 `$AIRFLOW_HOME/bosch-model-evaluation/<run_key>/promotion-evaluation.json`에서 확인합니다. 보고서에는 모델 버전과 Run ID, 평가 데이터 해시, 혼동행렬, 지표 차이, 조건별 통과 여부가 담깁니다.

L3 평가는 `eligible=true`일 때 `update_challenger_alias`에서 평가한 버전에 `challenger`를 지정합니다. 기준 미달이면 기존 별칭을 유지합니다. 평가 중 Champion 또는 Challenger가 다른 버전으로 변경됐다면 평가를 다시 실행합니다. 별칭 변경 결과는 이 태스크의 로그와 XCom에 남습니다. `champion` 전환은 아래 승인 절차에서 진행합니다.

이 Test 구간은 팀이 기존 실험 비교에 사용한 고정 구간입니다. 이후 모델로 같은 점수를 반복 비교할 수 있으며, 운영 승격을 확정할 때는 별도로 정답이 확보된 기간에서 성능을 확인합니다.

## 지점별 Champion 전환

지점별 평가가 `eligible=true`이고 팀 승인을 받으면 `bosch_model_promotion`을 수동 실행합니다. `evaluation_run_id`에 평가 DAG의 Run ID를 넣고 `approve=true`를 지정합니다.

- 평가와 전환 태스크가 동일한 `AIRFLOW_HOME`의 평가 파일에 접근할 수 있어야 합니다. `bosch_serving_api` Connection은 현재 단일 FastAPI 인스턴스를 가리켜야 합니다. FastAPI의 `RELOAD_TOKEN`과 일치하는 값을 Airflow의 `BOSCH_SERVING_RELOAD_TOKEN`에 Secret으로 주입합니다.
- 전환 태스크는 `champion`을 승인된 버전으로 옮기고 `POST /reload`를 호출한 뒤 `GET /model`에서 해당 지점의 버전과 MLflow Run ID를 확인합니다. 재로딩이나 검증이 실패하면 이전 Champion 별칭을 복원하고 서빙 버전을 재확인합니다.
- 이 절차는 기존 Champion에서 후보로 교체하는 경우를 지원합니다. 후보가 기준을 충족하지 못했거나 평가 이후 Champion이 다른 버전으로 바뀌면 전환을 중단합니다. 성공 기록은 XCom과 `$AIRFLOW_HOME/bosch-model-promotion/<run_key>/promotion.json`에 남습니다.
