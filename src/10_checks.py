"""5차시: 최종 모델을 정하기 전 확인 실험 3가지 (Test 는 쓰지 않는다).
① 누수 실험   ② 시간 순서로 나눠 보기   ③ 5겹 교차검증
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from common import (CAT_FEATURES, TARGET, load_train_valid, make_features, make_model_pipeline,
                    recall_at_k)

CANDIDATES = ["로지스틱 회귀", "랜덤포레스트"]  # 순위표 1·2위 (Valid 1건 차이)

print("[이 스크립트가 하는 일]")
print("1. ① 누수 실험: 화재 조사 후에야 아는 열(발화원인·최초착화물·재산피해)을 넣으면 점수가 얼마나 '가짜로' 오르는지 본다.")
print("2. ② 시간 분할: Train+Valid 를 합쳐 1~8월로 학습, 9~12월로 평가해 '앞으로 올 화재'에도 통하는지 본다.")
print("3. ③ 5겹 교차검증: Train 을 5조각으로 나눠 5번 채점하고, 로지스틱과 랜덤포레스트의 평균±표준편차를 비교한다.\n")

train, valid = load_train_valid()


def scores(y, s):
    """Recall@10% 와 PR-AUC 를 한 번에."""
    return recall_at_k(y, s), average_precision_score(y, s)


# ---------------------------------------------------------------- ① 누수 실험
# 조사 후 열: 범주형 6개 + 재산피해(숫자). 정답 쪽 열(사망·부상·인명피해)은 정답 그 자체라 넣지 않는다.
POST_CAT = ["발화열원대분류", "발화열원소분류", "발화요인대분류", "발화요인소분류", "최초착화물대분류", "최초착화물소분류"]
POST_NUM = ["재산피해소계"]


def leak_pipeline() -> Pipeline:
    """신고 시점 열 + 조사 후 열을 모두 쓰는 로지스틱 회귀 (실험용, 실제로는 쓰면 안 됨)."""
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)
    # 재산피해는 0원~수억 원으로 차이가 너무 커서 log(1+x) 로 줄인 뒤 크기를 맞춘다
    num = Pipeline([("로그", FunctionTransformer(np.log1p)), ("크기맞춤", StandardScaler())])
    pre = ColumnTransformer([("범주", cat, CAT_FEATURES + POST_CAT), ("숫자", num, POST_NUM)])
    return Pipeline([("전처리", pre), ("모델", LogisticRegression(max_iter=1000))])


def leak_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[CAT_FEATURES + POST_CAT].astype(str)
    X[POST_NUM[0]] = df[POST_NUM[0]].astype(float)
    return X


y_tr, y_va = train[TARGET], valid[TARGET]
clean = make_model_pipeline("로지스틱 회귀").fit(make_features(train), y_tr)
leak = leak_pipeline().fit(leak_features(train), y_tr)
r_c, p_c = scores(y_va, clean.predict_proba(make_features(valid))[:, 1])
r_l, p_l = scores(y_va, leak.predict_proba(leak_features(valid))[:, 1])
print("=== ① 누수 실험 (로지스틱 회귀, Valid) ===")
print(f"신고 시점 열만      Recall@10% {r_c:.3f}  PR-AUC {p_c:.3f}")
print(f"조사 후 열까지 넣음  Recall@10% {r_l:.3f}  PR-AUC {p_l:.3f}")
print(f"→ Recall@10% 가 {r_l - r_c:+.3f} 바뀜. 하지만 이 열들은 신고 받을 때는 알 수 없어서 실제로는 못 쓴다.\n")


# ---------------------------------------------------------------- ② 시간 분할
both = pd.concat([train, valid], ignore_index=True)  # Test 행은 쓰지 않는다
early, late = both[both["월"] <= 8], both[both["월"] >= 9]
print("=== ② 시간 분할 (Train+Valid 안에서: 1~8월 학습 → 9~12월 평가) ===")
print(f"학습 {len(early)}건 (인명피해 {early[TARGET].mean():.3f}), 평가 {len(late)}건 (인명피해 {late[TARGET].mean():.3f})")
for name in CANDIDATES:
    pipe = make_model_pipeline(name).fit(make_features(early), early[TARGET])
    r, p = scores(late[TARGET], pipe.predict_proba(make_features(late))[:, 1])
    print(f"{name:<8} Recall@10% {r:.3f}  PR-AUC {p:.3f}")
print("(비교: 무작위로 나눈 Valid 에서는 로지스틱 0.227 / 랜덤포레스트 0.224)\n")


# ---------------------------------------------------------------- ③ 5겹 교차검증
# Train 을 5조각으로 나눠, 4조각으로 학습하고 남은 1조각으로 채점하기를 5번 반복한다.
# 한 번의 Valid 점수는 운이 섞이지만, 5번의 평균과 흔들림(표준편차)을 보면 더 믿을 만하다.
print("=== ③ 5겹 층화 교차검증 (Train 22,568건) ===")
X_all, y_all = make_features(train), train[TARGET].to_numpy()
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv = {name: [] for name in CANDIDATES}
for i, (a, b) in enumerate(folds.split(X_all, y_all), start=1):
    for name in CANDIDATES:
        pipe = make_model_pipeline(name).fit(X_all.iloc[a], y_all[a])  # 전처리 기준도 4조각으로만 배운다
        cv[name].append(scores(y_all[b], pipe.predict_proba(X_all.iloc[b])[:, 1]))

rows = []
for name in CANDIDATES:
    arr = np.array(cv[name])
    print(f"{name:<8} 조각별 Recall@10%: " + ", ".join(f"{v:.3f}" for v in arr[:, 0]))
    rows.append({"모델": name, "Recall@10% 평균": arr[:, 0].mean(), "Recall@10% 표준편차": arr[:, 0].std(ddof=1),
                 "PR-AUC 평균": arr[:, 1].mean(), "PR-AUC 표준편차": arr[:, 1].std(ddof=1)})
res = pd.DataFrame(rows)
print("\n" + res.to_string(index=False, float_format="%.3f"))

diff = rows[0]["Recall@10% 평균"] - rows[1]["Recall@10% 평균"]
print(f"\n로지스틱 − 랜덤포레스트 Recall@10% 평균 차이 = {diff:+.3f} "
      f"(두 모델 표준편차 {rows[0]['Recall@10% 표준편차']:.3f}, {rows[1]['Recall@10% 표준편차']:.3f})")
