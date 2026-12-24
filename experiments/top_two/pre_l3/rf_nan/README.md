# L3 진입 전 랜덤포레스트 · NaN 유지

L3 진입 전 확보할 수 있는 L0~L2 측정값 723개로 랜덤포레스트를 학습했습니다. [L3 진입 전 설정 비교](../README.md)에서 고른 랜덤포레스트 설정(10개 중 `#03`)을 사용하고 난수 시드는 42로 고정했습니다. 학습, 검증, 최종 평가에 모두 결측값을 `NaN`으로 전달했습니다. 불량 판정 임계값은 기존 실험과 같은 `0.5`입니다.

검증 불량 F1은 **0.0258**이며, 불량 10건을 검출했고 정상 41건을 오탐했습니다. 최종 Test에서는 모든 부품을 정상으로 판정했고, 불량 F1은 **0.0000**입니다.

| 파일 | 내용 |
|---|---|
| [학습 결과 PDF](../../../../reports/top_two/L3_진입전_랜덤포레스트_NaN_재학습.pdf) | 학습 설정, 검증·Test 성능과 혼동행렬 |
| [모델 파일](../../../../results/top_two/pre-l3-rf-nan/models/random-forest-pre-l3-nan.joblib) | 실제 학습 및 평가에 사용한 모델 |
| [학습 설정](../../../../results/top_two/pre-l3-rf-nan/config.json) | 하이퍼파라미터, 난수 시드, 임계값, 라이브러리 버전 |
| [평가 결과](../../../../results/top_two/pre-l3-rf-nan/metrics.json), [데이터 분할](../../../../results/top_two/pre-l3-rf-nan/split.json) | 평가 지표, 모델 SHA-256, 시간순 분할과 부품 ID 해시 |
| [입력 열 순서](../../../../results/top_two/pre-l3-rf-nan/schema/feature_columns.json) | FastAPI에 넘길 L0~L2 측정값 723개와 입력 순서 |
| `train_rf_nan.py`, `requirements.txt` | 재학습 코드와 실행 환경 |

## 다시 실행하기

팀 저장소의 [L3 진입 전 데이터 준비 안내](../README.md)에 있는 `CheckpointCsv.cs` 및 `prepare.py` 절차로 `sorted_numeric.npy`, `response.npy`, `split.json`을 만듭니다. `--prepared`에 해당 폴더를, `--numeric`에 원본 수치형 학습 CSV 경로를 입력합니다. 원본과 같은 분할인지 확인하려면 기존 `split.json`을 `--expected-split`으로 전달합니다. 저장소 루트에서 아래 명령을 실행합니다.

```powershell
python -m pip install -r .\experiments\top_two\pre_l3\rf_nan\requirements.txt
python .\experiments\top_two\pre_l3\rf_nan\train_rf_nan.py --prepared $preparedDir --numeric $numericCsv --expected-split .\results\top_two\pre-l3-rf-nan\split.json --output .\data\pre_l3\rf-nan-rerun --jobs 4
```

예측할 때는 표의 입력 열 순서를 따릅니다. 측정값이 없으면 `NaN`으로 둡니다.
