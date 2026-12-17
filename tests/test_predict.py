"""예측 기능 /predict 시험 (S1 응답 모양, S2 거절, S3 HOLD). 담당: 박은서.

실행: python -m pytest tests/test_predict.py -q   (MLflow 없이 model_store 에 시험용 모델을 직접 넣는다)
"""
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from serving import model_store, predict
from tests.predict_cases import GOOD, HOLD_CASES, MID, OK_CASES, REJECT_CASES, make_model, with_


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ALERT_LOG", str(tmp_path / "alerts.jsonl"))
    monkeypatch.setenv("HOLD_LOG", str(tmp_path / "holds.jsonl"))
    monkeypatch.delenv("ALERT_WEBHOOK_RISK", raising=False)
    model_store._state.update(model=make_model(), version=5, threshold=0.5, run_id="run-test")
    app = FastAPI()
    app.include_router(predict.router)
    c = TestClient(app)
    c.logs = lambda name: [json.loads(x) for x in (tmp_path / name).read_text().splitlines()] \
        if (tmp_path / name).exists() else []
    yield c
    model_store._state.update(model=None, version=None, threshold=None, run_id=None)


def test_response_follows_contract(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert body["part_id"] == "1234" and body["checkpoint"] == "l3_entry" and body["cutoff"] == "1360.52"
    assert 0 <= body["score"] <= 1 and body["threshold"] == 0.5 and body["model_version"] == 5
    assert body["decision"] in ("RECHECK", "PASS") and body["decision_label"] in ("재검사", "통과")
    assert body["reason"] and body["predicted_at"]


def test_same_input_same_score(client):
    assert client.post("/predict", json=GOOD).json()["score"] == client.post("/predict", json=GOOD).json()["score"]


def test_threshold_decides_and_recheck_is_alerted(client):
    model_store._state["threshold"] = 0.0  # 모든 점수가 기준 이상
    assert client.post("/predict", json=GOOD).json()["decision"] == "RECHECK"
    model_store._state["threshold"] = 1.01
    assert client.post("/predict", json=GOOD).json()["decision"] == "PASS"
    kinds = [a["kind"] for a in client.logs("alerts.jsonl")]
    assert kinds == ["defect_risk"]  # 통과는 알리지 않음


def test_no_threshold_is_hold(client):
    model_store._state["threshold"] = None
    body = client.post("/predict", json=GOOD).json()
    assert body["decision"] == "HOLD" and "기준 점수" in body["reason"]


def test_no_model_is_503(client):
    model_store._state["model"] = None
    assert client.post("/predict", json=GOOD).status_code == 503


def test_mid_model_not_connected_is_503(client):
    """model_store.bundle(name=...) 지원(12/17) 뒤로는 그 지점 모델을 못 불러왔으면 '모델 없음' 약속대로 503."""
    r = client.post("/predict", json=MID)
    assert r.status_code == 503 and "bosch-l3-mid-risk" in r.json()["detail"]["message"]


def test_mid_model_used_when_model_store_supports_name(client, monkeypatch):
    mid = model_store.Loaded(make_model(seed=1), 2, 0.5, "run-mid")
    main = model_store.Loaded(make_model(), 5, 0.5, "run-main")
    monkeypatch.setattr(model_store, "bundle", lambda name="bosch-l3-risk": mid if name == "bosch-l3-mid-risk" else main)
    assert client.post("/predict", json=MID).json()["model_version"] == 2
    assert client.post("/predict", json=GOOD).json()["model_version"] == 5


def test_build_row_matches_training_encoding():
    """기록 -> 입력 한 줄이 학습 인코딩과 같은지: 스테이션 날짜 개수·상대 시각, 빈칸 0 + 관측여부."""
    from tests.predict_cases import SPEC
    row = predict.build_row(GOOD["records"], SPEC).toarray()[0]
    names = SPEC["process_names"] + SPEC["numeric_names"]
    value = dict(zip(names, row[:len(names)]))
    assert value["L0_S0_count"] == 2 and value["L0_S0_first_offset"] == 0
    assert value["L1_S24_count"] == 1 and value["L1_S24_last_offset"] == pytest.approx(40.1, abs=1e-4)
    assert value["L3_S29_count"] == 0 and value["L3_S29_first_offset"] == 0  # 빈칸은 0
    assert value["L0_S0_F0"] == pytest.approx(0.03) and value["L0_S0_F2"] == 0
    observed = row[len(names):]
    indicator_names = [n for n in SPEC["process_names"] if not n.endswith("_count")] + SPEC["numeric_names"]
    seen = dict(zip(indicator_names, observed))
    assert seen["L0_S0_first_offset"] == 1 and seen["L3_S29_first_offset"] == 0
    assert seen["L0_S0_F0"] == 1 and seen["L0_S0_F2"] == 0


def test_fake_model_without_column_list_still_scores(client):
    """김형준 님 가짜 모델(열 3개, 열 목록 없음)로도 연결 시험이 되게 한다."""
    from sklearn.linear_model import LogisticRegression
    import numpy as np
    model_store._state["model"] = LogisticRegression().fit(np.random.default_rng(0).normal(size=(50, 3)),
                                                           [0, 1] * 25)
    body = client.post("/predict", json=GOOD).json()
    assert body["decision"] in ("RECHECK", "PASS") and "간이 입력" in body["reason"]


@pytest.mark.parametrize("name,body,field", REJECT_CASES, ids=[c[0] for c in REJECT_CASES])
def test_bad_request_is_rejected_with_reason(client, name, body, field):
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    out = r.json()
    assert "score" not in out
    assert any(p["field"] == field and p["reason"] for p in out["problems"]), out
    assert client.logs("alerts.jsonl") == []


@pytest.mark.parametrize("name,body,words", HOLD_CASES, ids=[c[0] for c in HOLD_CASES])
def test_feed_error_is_hold_and_logged(client, name, body, words):
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    out = r.json()
    assert out["decision"] == "HOLD" and out["score"] is None and words in out["reason"], out
    holds = client.logs("holds.jsonl")
    assert len(holds) == 1 and holds[0]["action"].startswith("판정 보류") and holds[0]["part_id"] == "1234"
    assert [a["kind"] for a in client.logs("alerts.jsonl")] == ["defect_hold"]


@pytest.mark.parametrize("name,body", OK_CASES, ids=[c[0] for c in OK_CASES])
def test_normal_blanks_are_scored(client, name, body):
    r = client.post("/predict", json=body)
    assert r.status_code == 200, r.json()
    assert r.json()["decision"] in ("RECHECK", "PASS"), r.json()
    assert client.logs("holds.jsonl") == []


def test_broken_json_is_rejected(client):
    r = client.post("/predict", content=b'{"part_id": 4,', headers={"content-type": "application/json"})
    assert r.status_code == 422 and r.json()["problems"][0]["field"] == "(요청 전체)"


# ---------------------------------------------------------------------------
# 전체 수치 열 방식 (모델 5개 비교 1위 HistGradientBoosting 같은 모델, 12/17 추가)
# ---------------------------------------------------------------------------

FULL_COLS = ["L0_S0_F0", "L0_S0_F2", "L1_S24_F1", "L3_S29_F3"]


@pytest.fixture()
def full_numeric_model(tmp_path, monkeypatch):
    """열 4개짜리 작은 HistGradientBoosting + 그 열 순서 파일. 진짜는 968열(feature_columns.json)."""
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    schema = tmp_path / "feature_columns.json"
    schema.write_text(json.dumps({"columns": FULL_COLS}))
    monkeypatch.setenv("FEATURE_SCHEMA", str(schema))
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, len(FULL_COLS))).astype("float32")
    x[rng.random(x.shape) < 0.5] = np.nan
    y = (np.nan_to_num(x[:, 0]) > 0.5).astype(int)
    model = HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(x, y)
    model_store._state["model"] = model
    return model


def test_full_numeric_model_uses_columns_in_order_with_nan(client, full_numeric_model):
    import numpy as np
    spec = predict.feature_spec(full_numeric_model)
    assert spec["kind"] == "numeric" and spec["numeric_names"] == FULL_COLS
    row = predict.build_full_numeric_row(GOOD["records"], FULL_COLS)[0]
    assert row[0] == pytest.approx(0.03) and np.isnan(row[1])  # null -> NaN (0 이 아님)
    assert row[2] == pytest.approx(-0.1) and np.isnan(row[3])  # 없는 열 -> NaN
    expected = round(float(full_numeric_model.predict_proba(row.reshape(1, -1))[:, 1][0]), 6)
    body = client.post("/predict", json=GOOD).json()
    assert body["score"] == expected and body["decision"] in ("RECHECK", "PASS")
    assert "간이 입력" not in body["reason"] and "L3 칸이 비어" in body["reason"]  # L3 열을 쓰는 모델 + L3 진입 전


def test_before_l3_model_picks_l0_to_l2_columns(client, tmp_path, monkeypatch):
    """L3 진입 전 모델(723열)은 전체 열 목록에서 L3_ 를 뺀 순서를 쓰고, 주의 문구가 없다."""
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    schema = tmp_path / "cols.json"
    schema.write_text(json.dumps({"columns": FULL_COLS}))
    monkeypatch.setenv("FEATURE_SCHEMA", str(schema))
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 3)).astype("float32")
    model = HistGradientBoostingClassifier(max_iter=10, random_state=0).fit(x, (x[:, 0] > 0).astype(int))
    model_store._state["model"] = model
    spec = predict.feature_spec(model)
    assert spec["columns_set"] == "before_l3" and spec["numeric_names"] == FULL_COLS[:3]
    body = client.post("/predict", json=GOOD).json()
    assert body["decision"] in ("RECHECK", "PASS") and "L3 칸" not in body["reason"]


def test_full_numeric_model_unknown_measure_is_hold(client, full_numeric_model):
    body = client.post("/predict", json=with_(records={**GOOD["records"], "L0_S0_F99": 1.0})).json()
    assert body["decision"] == "HOLD" and "모델이 모르는 열" in body["reason"]


def test_checkpoint_models_can_be_renamed_by_env(monkeypatch):
    monkeypatch.setenv("CHECKPOINT_MODELS", "l3_entry=bosch-histgb-full-numeric, prior_line_end=bosch-histgb-full-numeric,"
                                            "unknown=x")
    got = predict.checkpoint_models()
    assert got == {"prior_line_end": "bosch-histgb-full-numeric", "l3_entry": "bosch-histgb-full-numeric",
                   "l3_mid": "bosch-l3-mid-risk"}
    monkeypatch.delenv("CHECKPOINT_MODELS")
    assert predict.checkpoint_models() == predict.DEFAULT_MODEL_FOR_CHECKPOINT


HANDOFF_HISTGB = predict.REPO_ROOT / "results/top_two/histgb-10-rf-09-handoff/models/hist-10.joblib"


# 진짜 원본 열 이름으로 만든 L3 진입 요청 (GOOD 의 L1_S24_F1 은 실제 968열에 없는 시험용 이름)
REAL_L3_ENTRY = {"part_id": 1234, "checkpoint": "l3_entry", "cutoff": 1360.52,
                 "records": {"L0_S0_D1": 1300.1, "L0_S0_F0": 0.03, "L0_S0_F2": None,
                             "L1_S24_D677": 1340.2, "L1_S24_F679": 0.0}}
PRE_L3_HISTGB = predict.REPO_ROOT / "results/top_two/pre-l3-histgb-05-rf-03/models/hist-5.joblib"


@pytest.mark.parametrize("path,n,columns_set", [(HANDOFF_HISTGB, 968, "all"), (PRE_L3_HISTGB, 723, "before_l3")],
                         ids=["histgb10_968", "pre_l3_histgb05_723"])
def test_team_models_score_real_request(client, monkeypatch, path, n, columns_set):
    """저장소의 실제 팀 모델 파일(HistGB #10 968열, L3 진입 전 HistGB #05 723열)로 /predict 가 점수를 내는지."""
    import joblib
    if not path.exists():
        pytest.skip(f"모델 파일이 없음: {path.name}")
    monkeypatch.delenv("FEATURE_SCHEMA", raising=False)
    model_store._state["model"] = joblib.load(path)
    spec = predict.feature_spec(model_store._state["model"])
    assert spec["columns_set"] == columns_set and len(spec["numeric_names"]) == n
    body = client.post("/predict", json=REAL_L3_ENTRY).json()
    assert 0 <= body["score"] <= 1 and body["decision"] in ("RECHECK", "PASS"), body
    assert ("L3 칸이 비어" in body["reason"]) == (columns_set == "all")
