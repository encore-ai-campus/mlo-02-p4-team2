"""재검사 기준 점수 도구 시험. 담당: 박은서."""
import json

import numpy as np
import pytest

from tools.top5_threshold import main, summarize, top_rate_threshold


def test_top_five_percent_threshold():
    scores = np.arange(100) / 100  # 0.00 ~ 0.99
    assert top_rate_threshold(scores, 0.05) == pytest.approx(0.95)  # 0.95~0.99 다섯 개가 재검사
    with pytest.raises(ValueError):
        top_rate_threshold(scores, 0)


def test_summary_counts_recall():
    scores = np.arange(100) / 100
    labels = np.zeros(100, dtype=int)
    labels[[99, 97, 10]] = 1  # 불량 3개 중 2개가 상위 5% 안
    out = summarize(scores, labels, 0.05)
    assert out["rechecked"] == 5 and out["caught"] == 2 and out["recall"] == pytest.approx(0.6667, abs=1e-4)


def test_cli_uses_validation_rows_only(tmp_path):
    from sklearn.ensemble import HistGradientBoostingClassifier
    import joblib
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 3)).astype("float32")
    y = (x[:, 0] > 1.2).astype("uint8")
    model = HistGradientBoostingClassifier(max_iter=10, random_state=0).fit(x[:600], y[:600])
    np.save(tmp_path / "m.npy", x)
    np.save(tmp_path / "y.npy", y)
    joblib.dump(model, tmp_path / "model.joblib")
    (tmp_path / "split.json").write_text(json.dumps({"splits": {"Validation": {"start": 600, "stop": 800}}}))
    main(["--matrix", str(tmp_path / "m.npy"), "--response", str(tmp_path / "y.npy"),
          "--split", str(tmp_path / "split.json"), "--model", str(tmp_path / "model.joblib"),
          "--out", str(tmp_path / "out.json")])
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["parts"] == 200 and out["rechecked"] >= 10 and out["defects"] == int(y[600:800].sum())
