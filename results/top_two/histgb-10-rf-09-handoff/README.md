# 공정 전체 값 세부 튜닝 모델 기록

> 이 폴더는 **공정이 모두 끝난 뒤의 측정값 968열**로 HistGB와 랜덤포레스트를 세부 튜닝한 기록입니다. **예측 API가 쓰는 모델이 아닙니다.** 예측 API는 판정 지점별로 다시 학습한 [L3 진입 전](../pre-l3-histgb-05-rf-03/)·[L3 중간](../l3-mid-histgb-05-rf-03/) 모델을 씁니다.
>
> - 여기서 고른 설정은 L3 진입 전 설정 비교의 출발점이 됐습니다. `#10`·`#09`는 이 튜닝에서 비교한 설정 중 고른 것의 번호입니다.
> - 입력 열 순서 파일([feature_columns.json](schema/feature_columns.json))은 예측 API와 재학습 DAG가 함께 씁니다.
> - 폴더 이름은 코드와 빌드 파일이 경로로 쓰고 있어 그대로 둡니다.

## Test 평가에 사용한 모델

| 모델 | 파일 | Validation F1 | Test F1 | Test 혼동행렬 |
|---|---|---:|---:|---|
| HistGB #10 | [hist-10.joblib](models/hist-10.joblib) | 0.1767 | 0.0847 | TP 81, FN 887, FP 864, TN 234801 |
| 랜덤포레스트 #09 | [forest-9.joblib](models/forest-9.joblib) | 0.1739 | 0.0834 | TP 76, FN 892, FP 779, TN 234886 |

저장된 두 파일로 Test를 다시 예측해 기존 결과와 대조했습니다. [검증 결과와 파일 해시](verification.json), [최종 파라미터 전체](training/selected_configs.json)

## 입력과 전처리

- [feature_columns.json](schema/feature_columns.json)의 `columns`에 **968개 입력 열과 순서**를 적었습니다. 두 모델은 NumPy 배열로 학습해서 모델 파일 자체에 열 이름이 들어 있지 않습니다.
- 원본 `train_numeric.csv`의 헤더에서 `Id`와 `Response`를 빼고, 남은 열을 원래 순서 그대로 `float32`로 입력합니다. `train_date.csv`는 시간순 분할에 사용했습니다.
- **HistGB**는 결측값(`NaN`) 그대로 입력합니다.
- **랜덤포레스트**는 [forest_fill.npy](schema/forest_fill.npy)에 저장된 열별 값으로 `NaN`을 채웁니다. 원래 Train 구간에서 계산한 열별 최솟값에서 1을 뺀 값입니다. Train에서 관측값이 없는 열의 대체값은 `-1`로 정했고, 이번 Train에서 그런 열은 0개였습니다. [열 이름·순번과 대체값 CSV](schema/forest_fill_by_column.csv)
- 두 모델 모두 스케일링 없이, 클래스 `1`의 예측 확률이 `0.5` 이상이면 불량으로 판정했습니다.

## 원본 CSV로 두 설정 재학습

[환경 요구 사항](training/requirements.txt)은 실제 확인에 사용한 라이브러리 버전입니다. Windows PowerShell에서는 아래처럼 실행할 수 있습니다.

```powershell
python -m pip install -r .\training\requirements.txt
python .\training\retrain_selected.py --numeric ".\data\train_numeric.csv" --dates ".\data\train_date.csv" --output-dir ".\runs\retrain-001" --model both
```

원본 CSV는 팀이 보관하는 파일 경로로 바꿔 주세요. 새로 학습할 때는 `--output-dir`에 새 폴더를 지정합니다. `--model histgb` 또는 `--model random_forest`로 하나씩 실행할 수 있습니다. 작업 폴더에는 수 GB의 임시 배열을 만들 공간이 필요합니다.

재학습 코드는 두 CSV를 `Id`로 결합하고, 마지막 유효 공정 시각과 `Id` 순서로 정렬한 뒤 60:20:20으로 나눕니다. 랜덤포레스트 대체값은 **재학습에 쓰는 새 Train 구간**에서 다시 계산해 새 모델과 함께 저장합니다. 원래 실험의 `random_state`는 `None`이라 재학습 소수점 점수는 달라질 수 있습니다. [기존 시간 분할 기록](training/original_split.json)

그때 직접 썼던 탐색 코드는 [training/original](training/original/)에 있습니다. `top_two/tune.py`는 옆 폴더의 `f1_final/search.py`에서 평가 함수를 가져옵니다. 새로 붙이는 Airflow 학습 단계에서는 원본 CSV를 받는 `retrain_selected.py`를 사용할 수 있습니다.

## MLflow와 FastAPI 연결 시 확인할 점

MLflow에는 모델 버전과 함께 **열 순서·전처리·임계값**을 남기세요. 랜덤포레스트는 등록된 모델을 호출할 때 고정 대체값을 먼저 적용해야 당시 점수가 재현됩니다. 현재 FastAPI의 L3 진입 입력과 이번 실험의 **전체 968개 수치 열**은 입력 조건이 달라요. 팀 공유 Registry에서는 먼저 후보 버전으로 올리고, 실제 요청이 같은 열 순서와 전처리를 적용하는지 확인한 뒤 운영 별칭을 붙일 수 있습니다.

