"""L3 중간(l3_mid) 지점에서 설정 다시 비교 (2026-12-23 실행).

L3 진입 전 튜닝(experiments/top_two/pre_l3/tune.py)의 후보 목록, 주변 후보 규칙, 선택 기준을 그대로 가져와
L3 중간 데이터(experiments/top_two/l3_mid/prepare.py 로 만든 표)에 적용한다. prepare.py 와 train.py 는 고치지 않는다.
계획과 선택 기준은 결과를 보기 전에 적어 두었다: results/top_two/l3-mid-tuning-20261223/plan.md

저장소 루트에서 차례로 실행한다. --prepared 는 prepare.py 가 만든 폴더, --output 은 중간 파일과 결과를 둘 폴더다.

    python experiments/top_two/l3_mid/tune_l3_mid.py arrays --prepared data/l3_mid --output data/l3_mid/tune-001
    python experiments/top_two/l3_mid/tune_l3_mid.py check  --prepared data/l3_mid --output data/l3_mid/tune-001
    python experiments/top_two/l3_mid/tune_l3_mid.py hist   --prepared data/l3_mid --output data/l3_mid/tune-001
    python experiments/top_two/l3_mid/tune_l3_mid.py forest --prepared data/l3_mid --output data/l3_mid/tune-001
    python experiments/top_two/l3_mid/tune_l3_mid.py finish --prepared data/l3_mid --output data/l3_mid/tune-001
    python experiments/top_two/l3_mid/tune_l3_mid.py test   --prepared data/l3_mid --output data/l3_mid/tune-001

arrays: Train 에 값이 있는 열만 모은 학습용 배열 만들기 / check: 지금 설정을 한 번 학습해 저장소 결과와 같은지 확인 /
hist, forest: 알고리즘마다 설정 10개 / finish: Validation 순위 굳히기 / test: 지금 설정과 고른 설정만 Test 한 번 채점
"""

import os

THREADS = 6
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import psutil
import sklearn
from numpy.lib.format import open_memmap
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data" / "l3_mid"            # --prepared 로 바꿈
RUN = REPO / "data" / "l3_mid" / "tune-001"  # --output 으로 바꿈
sys.path.insert(0, str(REPO / "experiments" / "top_two" / "pre_l3"))
import tune as pre_l3  # noqa: E402  L3 진입 전 튜닝 코드 (MODELS, local_candidates, normalize, signature)
from search import summarize_confusion, validation_key  # noqa: E402  팀 선택 기준 함수

SEED = 42
THRESHOLD = 0.5
RATE = 0.05
COUNT = 10
BATCH = 50_000
NEED_GB = {"hist": 8.0, "forest": 5.0}
# 지금 운영/저장소 설정 (experiments/top_two/l3_mid/train.py 의 MODELS 와 같음)
CURRENT = {
    "hist": dict(class_weight={0: 1, 1: 10}, learning_rate=0.09, max_leaf_nodes=38, min_samples_leaf=80,
                 l2_regularization=0.3, max_iter=180),
    "forest": dict(class_weight={0: 1, 1: 18}, max_depth=13, min_samples_leaf=17, max_features=40,
                   n_estimators=80),
}
# 저장소 results/top_two/l3-mid-histgb-05-rf-03/results.json 의 Validation 값 (재현 확인용)
PUBLISHED = {
    "hist": dict(tp05=15, fp05=102, top5_tp=159, top5_threshold=0.093341),
    "forest": dict(tp05=8, fp05=18, top5_tp=166, top5_threshold=0.128048),
}
REPO_NAME = {"hist": "histgb", "forest": "random_forest"}


def log(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    pending = Path(path).with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def free_gb():
    return round(psutil.virtual_memory().available / 2**30, 1)


def peak_bytes():
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss)  # peak_wset 은 Windows 에만 있다


def wait_for_memory(key):
    """다른 서비스(Airflow 재학습 등)와 겹치지 않게, 여유 메모리가 충분할 때만 학습을 시작한다."""
    for _ in range(40):
        if free_gb() >= NEED_GB[key]:
            return
        log(f"여유 메모리 {free_gb()}GB < {NEED_GB[key]}GB, 30초 기다림")
        time.sleep(30)
    raise SystemExit(f"여유 메모리가 20분 동안 {NEED_GB[key]}GB 아래라서 멈춤")


def load():
    split = read(DATA / "split.json")["splits"]
    part = {k: slice(v["start"], v["stop"]) for k, v in split.items()}
    x = np.load(DATA / "x_l3_mid.npy", mmap_mode="r")
    y = np.load(DATA / "response.npy")
    return split, part, x, y


def make_arrays():
    split, part, x, y = load()
    published = read(REPO / "results/top_two/l3-mid-histgb-05-rf-03/split.json")
    published = published.get("splits", published)
    for name in ("Train", "Validation", "Test"):
        assert split[name]["ids_sha256"] == published[name]["ids_sha256"], f"{name} 분할이 저장소와 다름"
        assert split[name]["positive"] == published[name]["positive"]
    log("분할의 부품 Id 해시가 저장소 split.json 과 같음")
    train = part["Train"]
    seen = np.zeros(x.shape[1], dtype=bool)
    for a in range(train.start, train.stop, BATCH):
        seen |= np.isfinite(x[a:min(a + BATCH, train.stop)]).any(axis=0)
    used = np.flatnonzero(seen)
    log(f"Train 에 값이 있는 열 {len(used)}개")
    assert len(used) == 875
    np.save(RUN / "used_columns.npy", used)
    rows = train.stop - train.start
    for name, dtype in (("hist_train.npy", np.float64), ("forest_train.npy", np.float32)):
        out = open_memmap(RUN / (name + ".partial"), mode="w+", dtype=dtype, shape=(rows, len(used)))
        for a in range(train.start, train.stop, BATCH):
            b = min(a + BATCH, train.stop)
            out[a - train.start:b - train.start] = x[a:b][:, used]
        out.flush()
        del out
        (RUN / (name + ".partial")).replace(RUN / name)
        log(f"{name} 저장")


def scores_of(model, x, rows, used):
    out = np.empty(rows.stop - rows.start, dtype=np.float64)
    index = list(model.classes_).index(1)
    for a in range(rows.start, rows.stop, BATCH):
        b = min(a + BATCH, rows.stop)
        out[a - rows.start:b - rows.start] = model.predict_proba(np.ascontiguousarray(x[a:b][:, used]))[:, index]
    return out


def top_rate_threshold(scores, rate=RATE):
    """experiments/top_two/l3_mid/train.py, tools/top5_threshold.py 와 같은 규칙."""
    k = max(1, int(np.ceil(len(scores) * rate)))
    return float(np.sort(scores)[::-1][k - 1])


def measure(y, s, recheck_threshold):
    actual = y == 1
    positives = int(actual.sum())
    flag = s >= THRESHOLD
    tp = int((flag & actual).sum()); fp = int((flag & ~actual).sum())
    at_half = summarize_confusion(tp, positives - tp, fp, len(y) - positives - fp)
    flag = s >= recheck_threshold
    tp = int((flag & actual).sum()); fp = int((flag & ~actual).sum())
    flagged = int(flag.sum())
    recheck = dict(threshold=round(recheck_threshold, 6), flagged=flagged, tp=tp, fp=fp,
                   rate=round(flagged / len(y), 5), recall=round(tp / positives, 4),
                   random_expected_tp=round(flagged * positives / len(y), 1))
    return dict(rows=int(len(y)), positive=positives, at_0_5=at_half, recheck=recheck,
                average_precision=round(float(average_precision_score(y, s)), 5),
                roc_auc=round(float(roc_auc_score(y, s)), 4))


def train_matrix(key):
    if key == "hist":
        return np.load(RUN / "hist_train.npy", mmap_mode="r")
    return np.load(RUN / "forest_train.npy")


def fit(key, params, train, y_train):
    spec = pre_l3.MODELS[key]
    fixed = {"n_jobs": THREADS} if key == "forest" else {}
    wait_for_memory(key)
    return spec["estimator"](**fixed, **pre_l3.normalize(params), random_state=SEED).fit(train, y_train)


def describe(key, params):
    p = pre_l3.normalize(params)
    w = p["class_weight"][1]
    if key == "hist":
        return (f"불량 가중치 {w}, 잎 {p['max_leaf_nodes']}개, 잎 최소 {p['min_samples_leaf']}건, "
                f"학습률 {p['learning_rate']}, L2 {p['l2_regularization']}, 최대 반복 {p['max_iter']}")
    return (f"불량 가중치 {w}, 깊이 {p['max_depth']}, 잎 최소 {p['min_samples_leaf']}건, "
            f"분기 열 {p['max_features']}, 나무 {p['n_estimators']}그루")


def run_candidate(key, name, params, train, x, y, part, used):
    began = time.perf_counter()
    before = free_gb()
    model = fit(key, params, train, y[part["Train"]])
    fit_seconds = round(time.perf_counter() - began, 1)
    s_val = scores_of(model, x, part["Validation"], used)
    cut = top_rate_threshold(s_val)
    joblib.dump(model, RUN / f"{name}.joblib")
    np.save(RUN / f"{name}-validation-scores.npy", s_val)
    item = dict(params=pre_l3.normalize(params), setting=describe(key, params),
                is_current=pre_l3.signature(params) == pre_l3.signature(CURRENT[key]),
                artifact=f"{name}.joblib", fit_seconds=fit_seconds,
                validation=measure(y[part["Validation"]], s_val, cut),
                free_gb_before=before, free_gb_after=free_gb(),
                peak_process_gb=round(peak_bytes() / 2**30, 1))
    if key == "hist":
        item["fitted_iterations"] = int(model.n_iter_)
    item["seconds"] = round(time.perf_counter() - began, 1)
    del model
    gc.collect()
    return item


def check():
    """지금 설정을 한 번 학습해 저장소에 올라온 Validation 결과와 같은지, 얼마나 걸리는지 확인."""
    split, part, x, y = load()
    used = np.load(RUN / "used_columns.npy")
    out = read(RUN / "check.json") if (RUN / "check.json").exists() else {}
    for key in ("hist", "forest"):
        if key in out:
            continue
        train = train_matrix(key)
        item = run_candidate(key, f"check-{key}", CURRENT[key], train, x, y, part, used)
        v, want = item["validation"], PUBLISHED[key]
        got = dict(tp05=v["at_0_5"]["tp"], fp05=v["at_0_5"]["fp"], top5_tp=v["recheck"]["tp"],
                   top5_threshold=v["recheck"]["threshold"])
        item["matches_repo_results"] = got == want
        out[key] = item
        write(RUN / "check.json", out)
        log(f"{key} 지금 설정: {got} / 저장소 {want} / 같음={got == want} / 학습 {item['fit_seconds']}초, "
            f"전체 {item['seconds']}초, 프로세스 최대 {item['peak_process_gb']}GB, 여유 {item['free_gb_after']}GB")
        del train
        gc.collect()


CRITERION = "Validation F1(0.5). 같으면 재현율이 높은 쪽, 그래도 같으면 먼저 돌린 쪽 (L3 직전 튜닝과 같음)"


def order(candidate):
    """선택 기준: L3 진입 전 튜닝(pre_l3/tune.py 의 candidate_order)과 같다.

    2026-12-23 17:34 에 상위 5% 검출 수(아래 top5_order)로 바꿨다가 17:36 에 되돌렸다.
    기록: results/top_two/l3-mid-tuning-20261223/plan.md 의 '기준 변경 기록'.
    """
    return (*validation_key(candidate["validation"]["at_0_5"]), -candidate["id"])


def top5_order(candidate):
    """참고용: Validation 상위 5% 재검사 검출 수, 같으면 AP, 같으면 먼저 돌린 쪽."""
    v = candidate["validation"]
    return (v["recheck"]["tp"], v["average_precision"], -candidate["id"])


def winner(rows):
    rows = [c for c in rows if c["validation"]["at_0_5"]["f1"] is not None]
    return max(rows, key=order, default=None)


def search(key):
    split, part, x, y = load()
    used = np.load(RUN / "used_columns.npy")
    family = pre_l3.MODELS[key]
    path = RUN / f"{key}.json"
    entry = read(path) if path.exists() else dict(
        key=key, model=family["label"], estimator=family["estimator"].__name__, seed=SEED,
        state="running", attempts=[], refinement=None)
    if entry["state"] == "complete":
        return
    train = train_matrix(key)
    candidates = [family["anchor"], *({**family["anchor"], **change} for change in family["broad"])]

    def attempt(index, params):
        phase = "기준" if index == 1 else "초기" if index <= 6 else "주변"
        log(f"{key} {index}/{COUNT} {phase} {describe(key, params)}")
        item = dict(id=index, phase=phase,
                    **run_candidate(key, f"{key}-{index}", params, train, x, y, part, used))
        entry["attempts"].append(item)
        write(path, entry)
        v = item["validation"]
        log(f"{key} {index} 0.5 판정 검출 {v['at_0_5']['tp']} 오탐 {v['at_0_5']['fp']} F1 {v['at_0_5']['f1']:.4f} / "
            f"상위5% 검출 {v['recheck']['tp']} / AP {v['average_precision']} ({item['seconds']}초, 여유 {item['free_gb_after']}GB)")

    for index, params in enumerate(candidates, start=1):
        if len(entry["attempts"]) < index:
            attempt(index, params)
    if entry["refinement"] is None:
        leader = winner(entry["attempts"])
        if leader is None:
            raise RuntimeError(f"{key}: 앞 6개 모두 0.5 판정으로 F1 을 계산할 수 없음")
        entry["refinement"] = dict(anchor=leader["id"],
                                   candidates=pre_l3.local_candidates(key, leader["params"], candidates))
        write(path, entry)
    candidates += entry["refinement"]["candidates"]
    assert len(candidates) == COUNT and len({pre_l3.signature(p) for p in candidates}) == COUNT
    for index, params in enumerate(candidates[6:], start=7):
        if len(entry["attempts"]) < index:
            attempt(index, params)
    entry["state"] = "complete"
    write(path, entry)


def finish():
    families = [read(RUN / f"{key}.json") for key in ("hist", "forest")]
    assert all(f["state"] == "complete" and len(f["attempts"]) == COUNT for f in families)
    for family in families:
        ranked = sorted((c for c in family["attempts"] if c["validation"]["at_0_5"]["f1"] is not None),
                        key=order, reverse=True)
        family["criterion"] = CRITERION
        family["ranking"] = [c["id"] for c in ranked]
        family["chosen"] = ranked[0]["id"]
        family["current"] = next(c["id"] for c in family["attempts"] if c["is_current"])
        family["ranking_by_top5_reference"] = [c["id"] for c in sorted(
            family["attempts"], key=top5_order, reverse=True)]
        chosen = RUN / ranked[0]["artifact"]
        family["chosen_sha256"] = hashlib.sha256(chosen.read_bytes()).hexdigest()
        log(f"{family['key']}: 고른 설정 {family['chosen']}번째({ranked[0]['setting']}), 지금 설정 {family['current']}번째, "
            f"참고 상위5% 검출 1위 {family['ranking_by_top5_reference'][0]}번째")
    write(RUN / "validation_locked.json", dict(
        families=families, threshold=THRESHOLD, rate=RATE, seed=SEED, sklearn=sklearn.__version__,
        locked_at=time.strftime("%Y-%m-%d %H:%M:%S")))
    log("Validation 순위와 고른 설정을 validation_locked.json 으로 굳힘")


def test():
    locked = read(RUN / "validation_locked.json")
    split, part, x, y = load()
    used = np.load(RUN / "used_columns.npy")
    y_test = y[part["Test"]]
    for family in locked["families"]:
        key = family["key"]
        by_id = {c["id"]: c for c in family["attempts"]}
        family["test"] = {}
        kept = {}
        for role, index in (("current", family["current"]), ("chosen", family["chosen"])):
            if role == "chosen" and index == family["current"]:
                family["test"]["chosen"] = "지금 설정과 같음"
                continue
            candidate = by_id[index]
            model = joblib.load(RUN / candidate["artifact"])
            s = scores_of(model, x, part["Test"], used)
            np.save(RUN / f"{key}-{index}-test-scores.npy", s)
            cut = top_rate_threshold(np.load(RUN / f"{key}-{index}-validation-scores.npy"))
            family["test"][role] = dict(id=index, setting=candidate["setting"], **measure(y_test, s, cut))
            kept[role] = (s >= cut) & (y_test == 1)
            log(f"{key} Test {role} {json.dumps(family['test'][role], ensure_ascii=False)}")
        if len(kept) == 2:
            only_chosen = int((kept["chosen"] & ~kept["current"]).sum())
            only_current = int((kept["current"] & ~kept["chosen"]).sum())
            gap = only_chosen - only_current
            se = (only_chosen + only_current) ** 0.5
            family["test"]["paired"] = dict(only_chosen=only_chosen, only_current=only_current, difference=gap,
                                            standard_error=round(se, 2), z=round(gap / se, 2) if se else None)
            log(f"{key} 짝 비교 {family['test']['paired']}")
    write(RUN / "results.json", locked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("arrays", "check", "hist", "forest", "finish", "test"))
    parser.add_argument("--prepared", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=RUN)
    args = parser.parse_args()
    stage, DATA, RUN = args.stage, args.prepared, args.output
    RUN.mkdir(parents=True, exist_ok=True)
    log(f"{stage} 시작, 여유 메모리 {free_gb()}GB, 스레드 {THREADS}")
    {"arrays": make_arrays, "check": check, "finish": finish, "test": test}.get(stage, lambda: search(stage))()
    log(f"{stage} 끝")
