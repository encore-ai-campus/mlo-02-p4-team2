# Docker Desktop 쿠버네티스 배포와 모니터링

통합 PC에 올린 구성(MLflow, FastAPI, Prometheus·Grafana, Airflow, Evidently)을 **다른 PC에서도 이 저장소만 보고 다시 만들 수 있도록** 설치 순서대로 적었습니다. Docker Desktop의 Kubernetes를 켜고, 저장소 루트에서 PowerShell을 열어 실행합니다.

## 0. 준비물

- **도구**: Docker Desktop(Kubernetes 켜기), `kubectl`, Helm 3.19 이상.
- **원본 CSV**: 저장소에 없습니다. [Kaggle Bosch 대회 데이터](https://www.kaggle.com/c/bosch-production-line-performance/data)에서 각자 받아 한 폴더에 풉니다. `<폴더>\train_numeric.csv`와 `<폴더>\train_numeric.csv\train_numeric.csv` 두 모양 모두 읽습니다. 재학습에는 `train_numeric`·`train_date`, Kaggle test 일괄 채점에는 `test_numeric`·`test_date`·`test_categorical`이 필요합니다.
- **PC마다 바꿀 경로**: 아래 파일에는 통합 PC의 경로가 적혀 있습니다. Docker Desktop에서 `C:\Users\<이름>\...`는 `/run/desktop/mnt/host/c/Users/<이름>/...`로 적습니다.

  | 파일 | 바꿀 곳 |
  |---|---|
  | [airflow/values.yaml](airflow/values.yaml) | `scheduler.extraVolumes`의 `hostPath.path` (원본 CSV 폴더) |
  | [k8s/bosch-test-batch-score.yaml](k8s/bosch-test-batch-score.yaml) | `hostPath` 세 곳 (원본 CSV 폴더, 저장소 클론, 결과 폴더) |
  | [mlflow/values.yaml](mlflow/values.yaml) | `192.168.0.28:15000` 두 곳 (다른 PC에서 이 PC의 MLflow 화면에 접속하게 할 때만) |

- **메모리**: 118만 행 전체 재학습은 메모리를 많이 씁니다. 통합 PC는 `%UserProfile%\.wslconfig`에서 Docker Desktop(WSL2) 메모리를 22GB로 두었습니다.
- **로컬 이미지**: 팀이 만든 이미지 네 개는 레지스트리에 올리지 않았고, 설정이 PC 안의 이미지를 찾습니다. 설치 전에 빌드합니다.

  ```powershell
  docker build -f .\serving\Dockerfile -t bosch-serving:7110cfe .
  docker build -f .\deploy\airflow\Dockerfile -t bosch-airflow:3.2.2-std1.14.0-train .
  docker build -f .\tools\replay.Dockerfile -t bosch-replay:local .
  docker build -t bosch-evidently-drift:local .\monitoring\drift
  ```

## 1. 네임스페이스 준비

```powershell
foreach ($ns in 'mlops', 'airflow', 'serving', 'monitoring') {
  kubectl --context docker-desktop create namespace $ns --dry-run=client -o yaml |
    kubectl --context docker-desktop apply -f -
}
```

## 2. MLflow 설치와 운영 모델 등록

[MLflow 설치 안내](mlflow/설치_안내.md)의 1\~5번으로 PostgreSQL과 MLflow를 올리고, 6번으로 운영 모델을 등록합니다. FastAPI는 `bosch-l3-risk`의 `champion` 버전을 불러오므로, **이 모델이 등록돼 있지 않으면 FastAPI가 떠도 `/health`가 503이고 예측이 되지 않습니다.**

## 3. FastAPI 배포 확인

[배포 설정](k8s/bosch-serving.yaml)은 `serving`에 `bosch-serving` Deployment와 Service를 만들고, FastAPI가 클러스터 내부의 `http://mlflow.mlops.svc.cluster.local:5000`을 사용하도록 설정합니다.

배포 설정의 이미지는 `bosch-serving:7110cfe`입니다. 설정에 `imagePullPolicy: Never`가 지정되어 있으므로 PC의 Docker Desktop에 `image` 항목과 같은 이름과 태그의 이미지가 있어야 합니다(0번에서 빌드). serving 코드를 고쳐 새로 빌드할 경우 아래처럼 커밋 해시를 태그로 쓰고, YAML의 `image`에 같은 태그를 적습니다.

```powershell
$tag = git rev-parse --short HEAD
docker build -f .\serving\Dockerfile -t "bosch-serving:$tag" .
```

```powershell
kubectl --context docker-desktop apply -f .\deploy\k8s\bosch-serving.yaml
kubectl --context docker-desktop -n serving get deployment/bosch-serving service/bosch-serving
kubectl --context docker-desktop -n serving port-forward deployment/bosch-serving 18000:8000
```

포트 포워딩을 켜 둔 채 `http://127.0.0.1:18000/docs`에서 API 문서를 확인합니다. `http://127.0.0.1:18000/health`가 `200`을 반환하면 모델을 불러와 요청을 받을 준비가 된 상태입니다.

## 4. Prometheus와 Grafana 설치 및 확인

```powershell
helm upgrade --install team-monitoring oci://ghcr.io/prometheus-community/charts/kube-prometheus-stack `
  --version 96.2.1 --kube-context docker-desktop --namespace monitoring `
  --set-string prometheus-node-exporter.hostRootFsMount.mountPropagation=None `
  --wait --timeout 15m
kubectl --context docker-desktop -n monitoring port-forward svc/team-monitoring-grafana 3000:80
```

`mountPropagation=None`은 Docker Desktop에서 node-exporter가 시작되도록 적용한 설정입니다. `http://127.0.0.1:3000`에서 Grafana에 로그인하고 `Node Exporter / Nodes` 대시보드에서 CPU와 메모리 그래프를 확인합니다. 로그인 이름은 `admin`이고, 비밀번호는 설치할 때 만들어진 Secret에서 읽습니다.

```powershell
$encoded = kubectl --context docker-desktop -n monitoring get secret team-monitoring-grafana -o jsonpath='{.data.admin-password}'
[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($encoded))
```

### 팀 대시보드와 수집 설정 적용

[k8s/app-monitoring](k8s/app-monitoring/)에는 ServiceMonitor 네 개(Airflow, MLflow, FastAPI, Evidently), Evidently 결과를 지표로 내보내는 exporter, Grafana 대시보드가 들어 있습니다. exporter가 Evidently 결과 저장 공간을 읽으므로 저장 공간을 먼저 만듭니다.

```powershell
kubectl --context docker-desktop apply -f .\deploy\k8s\evidently-volumes.yaml
kubectl --context docker-desktop apply -k .\deploy\k8s\app-monitoring
kubectl --context docker-desktop -n monitoring get servicemonitor bosch-airflow bosch-mlflow bosch-serving bosch-evidently
```

Grafana에 `Bosch Airflow · Evidently · MLflow · FastAPI` 대시보드가 생깁니다. ServiceMonitor는 `release: team-monitoring` 라벨로 연결되므로 위 Helm 릴리스 이름을 바꾸면 수집되지 않습니다.

## 5. Airflow 설치

[airflow/values.yaml](airflow/values.yaml)은 0번에서 빌드한 `bosch-airflow` 이미지를 쓰고, DAG는 이 저장소 `main`의 `pipelines/dags`를 git-sync로 가져옵니다. 설치 전에 0번 표대로 원본 CSV 폴더 경로를 고칩니다. 그 폴더가 없으면 스케줄러 Pod가 뜨지 않습니다.

```powershell
# 재학습 호출 실패 알림용 Secret. values.yaml이 참조하므로 설치 전에 만든다.
# 웹훅이 없으면 url= 뒤를 비워도 된다(알림만 건너뛴다).
kubectl --context docker-desktop -n airflow create secret generic bosch-alert-webhook --from-literal=url=<디스코드 웹훅 주소>/slack

helm repo add apache-airflow https://airflow.apache.org
helm repo update
helm upgrade --install airflow apache-airflow/airflow --version 1.22.0 `
  --kube-context docker-desktop --namespace airflow `
  --values .\deploy\airflow\values.yaml --wait --timeout 15m

# bosch_drift_check DAG가 monitoring 네임스페이스에 Job을 만들 권한
kubectl --context docker-desktop apply -f .\deploy\airflow\monitoring-rbac.yaml

kubectl --context docker-desktop -n airflow port-forward svc/airflow-api-server 8080:8080
```

- 릴리스 이름은 `airflow`로 둡니다. 권한 설정의 서비스 계정(`airflow-scheduler`)과 ServiceMonitor가 이 이름을 기준으로 합니다.
- `http://127.0.0.1:8080`에서 DAG 7개가 보이면 설치가 끝난 것입니다. DAG는 모두 일시정지 상태로 시작하고 수동으로 실행합니다. 실행 방법과 입력값은 [pipelines/README.md](../pipelines/README.md)에 있습니다.
- 재학습 DAG에 넣는 CSV 경로는 Pod 안 경로입니다. 예: `/opt/airflow/bosch-data/train_numeric.csv/train_numeric.csv`

## 6. Evidently 입력 파일

`bosch_drift_check` DAG와 [드리프트 Job](k8s/evidently-drift-job.yaml)은 저장 공간에 아래 두 가지가 있어야 동작합니다. 자동으로 만들어지지 않으므로 한 번 복사해 둡니다.

| 저장 공간 안 경로 | 내용 | 만드는 방법 |
|---|---|---|
| `/shared/drift/reference/l3_entry.parquet` | 학습 구간 기준 부품 2,000건 | [monitoring/drift/README.md](../monitoring/drift/README.md)의 `prepare_reference.py` |
| `/shared/feed/input/` | 리플레이 요청(`expected.json`과 요청 JSON) | `python -m bosch_analysis.sample_requests --data-dir <원본 CSV 폴더>` → `data\analysis\sample_requests` |

```powershell
# 두 저장 공간을 잠깐 연결한 Pod를 띄워 복사하고 지운다.
@'
apiVersion: v1
kind: Pod
metadata:
  name: evidently-copy
  namespace: monitoring
spec:
  restartPolicy: Never
  securityContext: {runAsUser: 10001, runAsGroup: 10001, fsGroup: 10001}
  containers:
    - name: copy
      image: bosch-evidently-drift:local
      imagePullPolicy: Never
      command: ["sleep", "3600"]
      volumeMounts:
        - {name: feed, mountPath: /shared/feed}
        - {name: drift, mountPath: /shared/drift}
  volumes:
    - {name: feed, persistentVolumeClaim: {claimName: evidently-feed}}
    - {name: drift, persistentVolumeClaim: {claimName: evidently-drift}}
'@ | kubectl --context docker-desktop apply -f -
kubectl --context docker-desktop -n monitoring wait --for=condition=Ready pod/evidently-copy --timeout=2m
kubectl --context docker-desktop -n monitoring exec evidently-copy -- mkdir -p /shared/drift/reference
kubectl --context docker-desktop -n monitoring cp .\data\drift\reference\l3_entry.parquet evidently-copy:/shared/drift/reference/l3_entry.parquet
kubectl --context docker-desktop -n monitoring cp .\data\analysis\sample_requests evidently-copy:/shared/feed/input
kubectl --context docker-desktop -n monitoring delete pod evidently-copy
```

`/shared/feed/input`이 이미 있으면 그 안에 `sample_requests` 폴더가 한 겹 더 생기므로, 빈 저장 공간에 처음 한 번만 복사합니다.
