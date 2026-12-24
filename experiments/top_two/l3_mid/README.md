# L3 중간 지점 불량 예측 (`l3_mid`)

[L3 진입 전 실험](../pre_l3/)에서 고른 설정(HistGB #05, 랜덤포레스트 #03 · NaN 유지)을 가져와, 두 모델을 **L3 중간 지점**에서 다시 학습했습니다. `#05`·`#03`은 L3 진입 전 실험에서 비교한 10개 설정 중 고른 설정의 번호입니다. FastAPI의 `l3_mid` 지점(`bosch-l3-mid-risk`)에 연결할 모델이며, 12월 23일에 HistGB를 `bosch-l3-mid-risk` v1(`champion`)로 등록했습니다.

12월 23일에는 L3 중간 값으로도 설정을 10개씩 다시 비교했고, 재검사 5% 운영에서 더 나은 설정이 없어 이 설정을 유지했습니다. 결과는 [메인 README](../../../README.md#l3-중간에서-설정-다시-비교-1223)에 있습니다. 비교 코드는 [`tune_l3_mid.py`](tune_l3_mid.py), 후보별 결과와 재실행 방법은 [`results/top_two/l3-mid-tuning-20261223/`](../../../results/top_two/l3-mid-tuning-20261223/)에 있습니다.

## 지점과 입력

- **L3 중간 지점** = 부품이 L3 주 경로 S33~S37 또는 보조 경로 S43~S51 중 한 곳에 처음 도착한 시각입니다. [`bosch_analysis/checkpoints.py`](../../../bosch_analysis/checkpoints.py)의 `l3_mid` 정의와 같습니다.
- **입력** = 측정값 968열(L0~L3, [열 순서](../../../results/top_two/l3-mid-histgb-05-rf-03/schema/feature_columns.json)). 스테이션의 마지막 날짜가 지점 시각보다 앞설 때만 그 스테이션 측정값을 쓰고, 나머지는 `NaN`입니다([L3 진입 전 실험](../pre_l3/prepare.py)과 같은 규칙). 그래서 L0~L2에 더해 L3 앞부분(S29~S32, S39~S41) 측정값이 들어갑니다.
- 지점 이후 스테이션 열(93개)은 늘 비어 있어 모델 앞 단계에서 빼고 875열만 학습합니다. 모델 파일은 968열을 그대로 받으므로 FastAPI는 기존 968열 방식으로 처리합니다.
- **분할** = 지점 스테이션에 기록이 있는 1,181,282건을 지점 시각·부품 Id 순으로 정렬해 Train 60% / Validation 20% / Test 20%. Test는 train 파일의 마지막 20% 구간입니다.
- 두 모델 모두 `random_state=42`, scikit-learn 1.9.1. 재검사 기준 점수는 Validation 상위 5%로 정했습니다([`tools/top5_threshold.py`](../../../tools/top5_threshold.py)와 같은 규칙).

## 결과

| 모델 | 재검사 기준 점수 | Validation 상위 5% 재현율 | Test 재현율 (같은 기준 점수) | Validation F1@0.5 | Validation AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| **L3 중간 HistGB #05** | 0.093341 | **22.1%** (159/721) | **12.9%** (124/964) | 0.0358 | 0.0201 |
| L3 중간 랜덤포레스트 #03 | 0.128048 | 23.0% (166/721) | 8.7% (84/964) | 0.0214 | 0.0137 |
| 참고: L3 진입 HistGB #05 (운영 champion) | 0.100627 | 8.0% (58/721) | 3.2% (31/964) | 0.0314 | 0.0140 |

- 참고 행은 운영 중인 L3 진입 모델 파일(`pre-l3-histgb-05-rf-03/models/hist-5.joblib`)이 **같은 부품**을 L3 진입 시점 입력(723열)으로 채점한 결과입니다. 그 모델의 학습 구간이 이 표의 Validation 시작과 조금 겹칠 수 있습니다.
- 확률 0.5 기준에서는 세 모델 모두 Test 불량을 하나도 잡지 못했습니다. 상위 5% 재검사 기준에서는 L3 앞부분 측정값을 더한 L3 중간 모델이 L3 진입 모델보다 불량을 약 4배 더 찾습니다.
- **추천: HistGB #05.** 팀 선택 기준(Validation F1@0.5, 같으면 재현율)과 AP 모두 HistGB가 높습니다. 랜덤포레스트는 Validation 상위 5% 재현율이 7건 더 많지만 Test에서는 점수 분포가 달라져 재검사 대상이 1.9%로 줄었습니다.
- 확인: HistGB 파일을 FastAPI `POST /predict`(`checkpoint=l3_mid`)에 연결해 원본 CSV에서 만든 요청 5건을 보냈고, 응답 점수가 학습 데이터로 직접 계산한 점수와 모두 같았습니다. skops로 저장·로드할 때 신뢰 타입은 기존 HistGB와 같은 `TreePredictor` 하나입니다.

모델·지표·분할: [`results/top_two/l3-mid-histgb-05-rf-03/`](../../../results/top_two/l3-mid-histgb-05-rf-03/)

## 다시 실행하기

저장소 루트에서 실행합니다. 메모리 15GB 환경에서 돌렸습니다(학습용 배열은 `data/l3_mid/`에 디스크로 저장, 약 8GB).

```bash
python -m pip install 'scikit-learn==1.9.1' numpy pandas joblib
python experiments/top_two/l3_mid/prepare.py --data-dir <train_numeric.csv·train_date.csv 폴더> --out data/l3_mid
python experiments/top_two/l3_mid/train.py --prepared data/l3_mid --output data/l3_mid/run-001
```

`--data-dir`에는 Kaggle 압축을 푼 폴더를 그대로 넣어도 됩니다(`train_date.csv/train_date.csv` 형태도 읽습니다). 표 만들기는 약 4분, 두 모델 학습과 채점은 약 3분 걸렸습니다(4코어).

## MLflow 등록 시 참고

- 등록 이름 `bosch-l3-mid-risk`, 모델 버전 태그 `recheck_threshold=0.093341`.
- 운영 별칭(`champion`) 지정은 팀 확인 뒤에 합니다.
