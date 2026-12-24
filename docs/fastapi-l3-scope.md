# FastAPI 예측 지점과 전체 공정 모델의 범위

PR #1 병합 커밋 `27c88c8`(2026-12-18, KST) 기준으로 정리했습니다.

> 2026-12-18 시점의 검토 메모입니다. 본문의 `#10`은 공정 전체 값 세부 튜닝에서, `#05`는 L3 진입 전 설정 비교에서 고른 설정의 번호입니다. 그 뒤 12월 23일에 `l3_mid` 지점 모델(`bosch-l3-mid-risk` v1)이 등록됐습니다. 지금 상태는 [메인 README](../README.md#판정-시점-l3-진입-전과-l3-중간)에 있습니다.

**현재 `POST /predict`가 받는 예측 지점은 L3 직전 라인 종료, L3 진입, L3 중간입니다.** PR #1은 L3 수치 열까지 포함하는 968열 모델을 연결할 수 있게 했습니다. PR 병합 전후로 요청에 허용되는 세 지점은 같습니다. [PR #1](https://github.com/encore-ai-campus/mlo-02-p4-team2/pull/1) · [예측 지점 정의](../serving/predict.py#L78)

## 어느 코드에서 L3 주변으로 제한되는가

제한을 결정하는 파일은 **`serving/predict.py`**입니다. 코드 주석에 따르면 지점과 기본 모델의 매핑은 12월 14일에 정한 요청 규약을 따릅니다. [지점별 기본 모델](../serving/predict.py#L53)

| 코드 위치 | 구현과 동작 |
| --- | --- |
| [`serving/predict.py:78`](../serving/predict.py#L78), [`serving/predict.py:104`](../serving/predict.py#L104) | `Checkpoint = Literal["prior_line_end", "l3_entry", "l3_mid"]`를 선언하고, `PredictRequest.checkpoint`의 타입으로 사용합니다. `checkpoint="final"`처럼 목록에 없는 값을 보내면 HTTP 422가 반환됩니다. |
| [`serving/predict.py:56`](../serving/predict.py#L56), [`serving/predict.py:63`](../serving/predict.py#L63) | `prior_line_end`와 `l3_entry`는 기본으로 `bosch-l3-risk`에, `l3_mid`는 `bosch-l3-mid-risk`에 연결됩니다. `CHECKPOINT_MODELS`는 `point.strip() in out` 조건을 통과한 기존 지점의 모델 이름을 바꿉니다. `l3_mid=bosch-histgb-full-numeric`은 적용되고 `final=bosch-histgb-full-numeric`은 무시됩니다. |
| [`serving/predict.py:120`](../serving/predict.py#L120), [`serving/predict.py:159`](../serving/predict.py#L159), [`serving/predict.py:389`](../serving/predict.py#L389) | 요청의 `cutoff`와 같거나 뒤인 시각 기록이 있으면 422입니다. `prior_line_end`와 `l3_entry`에 유효한 L3 시각이나 측정값이 들어오면 HTTP 200과 함께 `HOLD`를 반환합니다. 968열 모델을 연결해도 이 검사는 적용됩니다. |
| [`serving/predict.py:205`](../serving/predict.py#L205), [`serving/model_store.py:62`](../serving/model_store.py#L62) | 지점에 지정된 모델을 MLflow 설정에서 찾아 씁니다. 예를 들어 `l3_mid`가 허용되는 요청이라도 매핑된 모델을 불러오지 못했으면 HTTP 503을 반환합니다. |
| [`tools/replay.py:37`](../tools/replay.py#L37), [`tools/replay.py:98`](../tools/replay.py#L98) | CSV 리플레이도 같은 세 지점을 사용합니다. CSV에서 부품을 고르는 함수는 L3 날짜 컬럼에 기록이 있는 부품만 고릅니다. 따라서 현재 리플레이는 L3를 지나지 않는 부품까지 포함한 전체 생산 경로를 검증하지 않습니다. |

## 팀원이 말한 ‘전체 공정’의 의미

PR 설명에는 **‘측정값 전체’**라고 적혀 있습니다. 여기서 968열은 `train_numeric.csv`에서 `Id`와 정답 `Response`를 제외한 수치 측정값 전체로, L0부터 L3까지의 열을 포함합니다. MLflow 등록 코드도 이 모델을 전체 공정의 수치 특성을 사용하는 실험 모델로 설명하며, L3 진입용 모델과 이름을 구분합니다. 팀원이 남긴 PR과 메모에서 확인되는 ‘전체’는 이 **모델의 입력 범위**입니다. [PR #1](https://github.com/encore-ai-campus/mlo-02-p4-team2/pull/1) · [968열 모델 인계 문서](../results/top_two/histgb-10-rf-09-handoff/README.md#L15) · [MLflow 후보 등록 코드](../tools/mlflow/register_candidate.py#L26)

- **HistGB #10 · 968열** — `feature_columns.json` 순서대로 L0~L3 수치 열을 입력에 배치합니다.
- **HistGB #05 · 723열** — 같은 목록에서 `L3_`로 시작하는 열을 빼고 L0~L2를 원래 순서대로 사용합니다. 팀원 메모에서 `l3_entry` 운영용으로 정한 모델입니다.
- **API에서의 처리** — 모델의 `n_features_in_`으로 두 입력 구성을 구분합니다. 측정값이 빠졌거나 `null`이면 해당 칸에 `NaN`을 넣습니다. 968열 모델을 L3 진입 전 지점에 연결하면 L3 입력은 비어 있고, 응답의 판정 이유에 주의 문구가 붙습니다.

[열 순서 파일](../results/top_two/histgb-10-rf-09-handoff/schema/feature_columns.json) · [입력 구성 선택](../serving/predict.py#L241) · [NaN 처리](../serving/predict.py#L271) · [L3 진입 전 주의 문구](../serving/predict.py#L398)

## 팀원 메모와 로컬 확인 결과

- 메모의 운영 계획은 `l3_entry`에 HistGB #05를 `bosch-l3-risk@champion`으로 연결하고 기준 점수 `0.100595`를 사용하는 것입니다. 실제 모델 파일과 팀 테스트에 있는 예제 요청으로 로컬 실행했을 때 점수는 `0.061300`, 판정은 `PASS`였습니다. MLflow 버전에 `recheck_threshold` 태그가 있으면 환경 변수 `RECHECK_THRESHOLD`보다 우선합니다. [예제 요청](../tests/test_predict.py#L212) · [기준 점수 로딩](../serving/model_store.py#L57)
- 로컬 MLflow에서는 968열 모델을 `l3_mid`에 매핑한 뒤 L3 측정값이 포함된 예제 요청으로 점수가 반환되는 것을 확인했습니다. 기본 이름으로 모델을 등록하지 않은 상태의 `l3_mid`는 503이었고, `final`은 422였습니다. 이 확인은 API 연결과 응답 동작을 대상으로 했습니다. `l3_mid` 판정 성능, 팀 MLflow 등록·배포 상태, 공유된 723열 JSON과의 순서 일치, `0.100595`의 검증 데이터 재산출은 확인 범위에 포함되지 않았습니다.

팀에서 변경 범위를 설명할 때는 **“L3 관련 세 예측 지점에서 모델을 선택할 수 있고, 전체 공정 수치 열로 학습한 968열 모델을 연결할 수 있다”**라고 표현하면 됩니다. 공정별 또는 최종 공정 예측까지 제공하려면 요청 지점 목록과 지점별 모델 매핑을 확장하고, 각 시점에서 실제로 관측 가능한 입력만 사용해 성능을 검증해야 합니다.
