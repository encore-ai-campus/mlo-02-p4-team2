# Bosch 불량 위험 예측 API 이미지. 담당: 박은서 (배포 YAML은 황유민 님)
#
# 빌드 (저장소 맨 위 폴더에서):
#   docker build -f serving/Dockerfile -t bosch-serving:$(git rev-parse --short HEAD) .
# 로컬 실행:
#   docker run -p 8000:8000 -e MLFLOW_TRACKING_URI=http://<mlflow 주소> bosch-serving:<태그>
#
# 쿠버네티스에서 넣을 환경 변수
#   MLFLOW_TRACKING_URI  (필수) 모델 창고 주소
#   MODEL_NAME=bosch-l3-risk, MODEL_ALIAS=champion   (기본값)
#   CHECKPOINT_MODELS    지점별 모델 이름을 바꿀 때 (예: l3_entry=bosch-histgb-full-numeric). 그 이름을 MODEL_NAMES에도 넣기
#   FEATURE_SCHEMA       측정값 열 순서 파일 (기본: 아래에서 복사하는 feature_columns.json)
#   RECHECK_THRESHOLD    모델 태그 recheck_threshold 가 없을 때만 쓰는 재검사 기준 점수
#   ALERT_WEBHOOK_RISK, ALERT_WEBHOOK_OPS   알림 채널 주소 (Secret으로)
#   ALERT_LOG=/app/logs/alerts.jsonl, HOLD_LOG=/app/logs/holds.jsonl   (기본값)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true
WORKDIR /app

COPY serving/requirements.txt serving/requirements.txt
RUN pip install --no-cache-dir -r serving/requirements.txt

# 입력 인코딩은 학습과 같은 함수(bosch_retrain/common.py tree_inputs)를 쓴다
COPY bosch_retrain/common.py bosch_retrain/
# 측정값 열 방식(HistGB 968열 / L3 진입 전 723열)의 열 순서
COPY results/top_two/histgb-10-rf-09-handoff/schema/feature_columns.json results/top_two/histgb-10-rf-09-handoff/schema/
COPY serving/ serving/
RUN mkdir -p logs && useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8000
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
