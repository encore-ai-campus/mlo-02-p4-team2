"""재검사 기준 점수 정하기: Validation 부품 중 위험 점수 상위 5%를 재검사로 보내는 점수. 담당: 박은서.

팀 기준(상위 5% 재검사 재현율)을 서빙에 옮기는 도구다. 확률 0.5 대신 이 점수를 기준으로 쓰면
"부품 100개 중 위험 점수가 높은 5개를 재검사"하는 판정이 된다. Test 구간은 쓰지 않는다(마지막 확인용).

입력은 L3 진입 전 실험(experiments/top_two/pre_l3)이 만든 시간순 배열을 그대로 쓴다.
    data/pre_l3/<실행 폴더>/sorted_numeric.npy   L3 진입 시각 순으로 정렬한 측정값 (723열, 늦은 기록은 NaN)
    data/pre_l3/<실행 폴더>/response.npy         정답 (같은 순서)
    split.json                                   Train/Validation/Test 경계 (splits.Validation.start/stop)

실행 (저장소 맨 위 폴더에서, 원본 데이터가 있는 PC):
    python -m tools.top5_threshold --matrix data/pre_l3/retrain-001/sorted_numeric.npy ^
        --response data/pre_l3/retrain-001/response.npy ^
        --split results/top_two/pre-l3-histgb-05-rf-03/split.json ^
        --model results/top_two/pre-l3-histgb-05-rf-03/models/hist-5.joblib

결과 JSON 의 threshold 를 배포 환경 변수 RECHECK_THRESHOLD 에 넣거나,
MLflow 모델 버전 태그 recheck_threshold 로 남긴다(model_store 가 태그를 먼저 본다).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def top_rate_threshold(scores: np.ndarray, rate: float) -> float:
    """점수 높은 순으로 rate 비율(올림)에 들어가는 마지막 부품의 점수. 이 점수 이상이면 재검사."""
    if not 0 < rate <= 1:
        raise ValueError("rate 는 0보다 크고 1 이하여야 합니다")
    k = max(1, int(np.ceil(len(scores) * rate)))
    return float(np.sort(scores)[::-1][k - 1])


def summarize(scores: np.ndarray, labels: np.ndarray, rate: float) -> dict:
    threshold = top_rate_threshold(scores, rate)
    flagged = scores >= threshold
    positive = labels == 1
    tp = int(np.count_nonzero(flagged & positive))
    return {
        "rate": rate,
        "threshold": round(threshold, 6),
        "parts": int(len(scores)),
        "rechecked": int(np.count_nonzero(flagged)),  # 같은 점수가 겹치면 5%보다 조금 많을 수 있다
        "defects": int(np.count_nonzero(positive)),
        "caught": tp,
        "recall": round(tp / max(1, int(np.count_nonzero(positive))), 4),  # 재현율: 실제 불량 중 재검사로 보낸 비율
        "precision": round(tp / max(1, int(np.count_nonzero(flagged))), 4),  # 정밀도: 재검사 보낸 것 중 진짜 불량
    }


def score_rows(model, matrix, start: int, stop: int, batch: int = 50_000) -> np.ndarray:
    out = [model.predict_proba(np.asarray(matrix[i:min(i + batch, stop)], dtype=np.float32))[:, 1]
           for i in range(start, stop, batch)]
    return np.concatenate(out) if out else np.empty(0)


def main(argv=None):
    import joblib

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--matrix", type=Path, required=True)
    ap.add_argument("--response", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True, help="splits.Validation.start/stop 가 있는 split.json")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--rate", type=float, default=0.05, help="재검사로 보낼 비율 (기본 0.05 = 상위 5%%)")
    ap.add_argument("--out", type=Path, help="결과 JSON 저장 위치 (없으면 화면에만)")
    args = ap.parse_args(argv)

    val = json.loads(args.split.read_text(encoding="utf-8"))["splits"]["Validation"]
    start, stop = int(val["start"]), int(val["stop"])
    matrix = np.load(args.matrix, mmap_mode="r")
    labels = np.load(args.response)[start:stop]
    model = joblib.load(args.model)
    if matrix.shape[1] != model.n_features_in_:
        raise SystemExit(f"열 수가 다릅니다: 배열 {matrix.shape[1]}열, 모델 {model.n_features_in_}열")
    result = summarize(score_rows(model, matrix, start, stop), labels, args.rate)
    result.update(model=args.model.name, split="Validation", start=start, stop=stop)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
