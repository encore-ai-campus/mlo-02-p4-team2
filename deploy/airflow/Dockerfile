# 통합 PC Airflow 이미지: 공식 3.2.2 + Standard Provider 1.14.0 + 재학습용 가상환경 2개
# 빌드 (저장소 맨 위 폴더에서):
#   docker build -f deploy/airflow/Dockerfile -t bosch-airflow:3.2.2-std1.14.0-train .
FROM apache/airflow:3.2.2
RUN pip install --no-cache-dir "apache-airflow==3.2.2" "apache-airflow-providers-standard==1.14.0"

# 지점별 재학습 DAG가 BOSCH_TRAINING_PYTHON, BOSCH_MLFLOW_PYTHON으로 찾는 파이썬
COPY results/top_two/histgb-10-rf-09-handoff/training/requirements.txt /opt/bosch-req/training.txt
COPY tools/mlflow/requirements.txt /opt/bosch-req/mlflow.txt
RUN sed "s#^-r .*#-r /opt/bosch-req/training.txt#" /opt/bosch-req/mlflow.txt > /tmp/mlflow-req.txt \
 && python -m venv /opt/airflow/venvs/bosch-training \
 && /opt/airflow/venvs/bosch-training/bin/pip install --no-cache-dir -r /opt/bosch-req/training.txt \
 && python -m venv /opt/airflow/venvs/bosch-mlflow \
 && /opt/airflow/venvs/bosch-mlflow/bin/pip install --no-cache-dir -r /tmp/mlflow-req.txt
