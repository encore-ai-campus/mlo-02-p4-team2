# L3 진입 전 불량 예측 실험

L3에서 처음 관측된 시각을 진입 시각으로 사용했습니다. 그보다 앞서 측정을 마친 L0~L2 스테이션의 수치 열 723개를 사용했습니다. L3 관측 시각이 없는 부품 589건을 제외하고, 남은 부품을 시간순으로 Train 60%, Validation 20%, Test 20%로 나눴습니다.

HistGB와 랜덤포레스트에서 각각 10개 설정을 비교했습니다. 불량 판정 임계값은 `0.5`로 고정했고, Validation 불량 F1로 각 모델의 설정을 선택했습니다. F1이 같으면 불량 재현율이 높은 설정을 우선했습니다. `#05`·`#03`은 이 실험에서 비교한 10개 설정 중 고른 설정의 번호입니다. 비교의 출발점(`#01`)은 [공정 전체 값 세부 튜닝](../../../results/top_two/histgb-10-rf-09-handoff/)에서 고른 설정(그 기록의 `#10`·`#09`)입니다.

| 모델별 최고 조합 | Validation 불량 F1 | Test 불량 F1 | Test 불량 검출 |
| --- | ---: | ---: | ---: |
| HistGB #05 | 0.0313 | 0.0000 | 0 / 965건 |
| 랜덤포레스트 #03 | 0.0265 | 0.0000 | 0 / 965건 |

두 모델은 임계값 0.5에서 Test의 모든 부품을 정상으로 분류했습니다. 그래서 운영에서는 0.5 대신 Validation 점수 상위 5%를 재검사로 보내는 기준 점수를 씁니다(HistGB `0.100595`, Test 불량 31 / 965건). HistGB 파일(`hist-5.joblib`)은 MLflow `bosch-l3-risk` v1(`champion`)로 등록돼 예측 API의 L3 진입 전 지점이 씁니다. 자세한 결과는 [메인 README](../../../README.md#l3-진입-전-실험)에 있습니다. 랜덤포레스트를 다시 평가할 때는 함께 제공하는 `fill.npy`로 빈칸을 대체하고, HistGB는 빈칸을 유지합니다.

- [튜닝 보고서](../../../reports/top_two/L3_진입전_불량예측_F1_튜닝.pdf)
- [분할·검증 순위·최종 결과·모델 파일](../../../results/top_two/pre-l3-histgb-05-rf-03/)

## 저장된 결과로 PDF 다시 만들기

저장소 루트에서 실행합니다. PDF 생성에는 Windows의 맑은 고딕 글꼴을 사용합니다.

```powershell
python -m pip install pymupdf
python .\experiments\top_two\pre_l3\report.py
```

보고서 코드는 `results/top_two/pre-l3-histgb-05-rf-03/`의 `split.json`, `validation_locked.json`, `results.json`을 읽습니다. 새 PDF는 `data/pre_l3/`에 생성됩니다.

## 원본 데이터부터 다시 실행하기

Windows PowerShell 7에서 아래 명령을 실행합니다. 원본 CSV 경로는 PC에 맞게 바꿉니다. 새 실험마다 새 `$runDir`을 지정합니다. 중간 배열과 재학습 결과는 Git에서 제외된 `data/`에 생성됩니다.

```powershell
python -m pip install 'scikit-learn==1.9.1' numpy joblib pymupdf

$study = '.\experiments\top_two\pre_l3'
$raw = 'C:\Users\Playdata\Desktop\4차 프로젝트'
$dates = Join-Path $raw 'train_date.csv\train_date.csv'
$numeric = Join-Path $raw 'train_numeric.csv\train_numeric.csv'
$runDir = (New-Item -ItemType Directory -Path '.\data\pre_l3\retrain-001').FullName

Add-Type -Path "$study\CheckpointCsv.cs"
[CheckpointCsv]::Export($dates, (Join-Path $runDir 'date.bin'), $true)
New-Item -ItemType File -Path (Join-Path $runDir 'date.ready') | Out-Null
[CheckpointCsv]::Export($numeric, (Join-Path $runDir 'numeric.bin'), $false)
New-Item -ItemType File -Path (Join-Path $runDir 'numeric.ready') | Out-Null

python "$study\prepare.py" --numeric $numeric --run-dir $runDir
python "$study\tune.py" hist --run-dir $runDir
python "$study\tune.py" forest --run-dir $runDir
python "$study\tune.py" finish --run-dir $runDir
python "$study\report.py" --results-dir $runDir --output (Join-Path $runDir 'review.pdf')
```

`finish`는 두 모델의 Validation 순위를 확정한 뒤 각 모델 1위 조합을 Test에서 평가합니다. 모델의 난수 시드를 고정하지 않았으므로 재학습 결과는 저장된 실험과 달라질 수 있습니다.
