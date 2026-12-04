"""5차시: 최종 판정 — Test 를 딱 한 번 쓴다.
data/test.csv 를 읽는 파일은 이것 하나뿐이다. 여기서 나온 점수를 보고 모델을 다시 고르면 안 된다.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

from common import (FIG_DIR, TARGET, TEST_PATH, human_rule, load_train_valid, make_features,
                    make_model_pipeline, precision_at_k, recall_at_k, rule_to_scores)

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

FINAL_MODEL = "로지스틱 회귀"  # 4차시 학생 선택, 5차시 10_checks 로 확인

print("[이 스크립트가 하는 일]")
print(f"1. 최종 모델({FINAL_MODEL})을 Train+Valid 전체로 다시 학습한다. (설정은 그대로, 데이터만 늘림)")
print("2. 한 번도 안 본 Test 에 점수를 매겨 Recall@10%·정밀도·PR-AUC 를 잰다. 비교용으로 사람 규칙·무작위도 같이 잰다.")
print("3. 상위 10%를 '추가 출동'으로 보고 혼동행렬을 그려 figures/confusion_matrix.png 로 저장한다.\n")

train, valid = load_train_valid()
both = pd.concat([train, valid], ignore_index=True)
test = pd.read_csv(TEST_PATH, encoding="utf-8-sig")  # ← 프로젝트에서 Test 를 읽는 유일한 줄
y_te = test[TARGET].to_numpy()
k = int(len(test) * 0.10)
print(f"Test {len(test)}건, 인명피해 {y_te.sum()}건 ({y_te.mean():.3f}), 추가 출동 K = {k}건\n")

pipe = make_model_pipeline(FINAL_MODEL).fit(make_features(both), both[TARGET])
s_model = pipe.predict_proba(make_features(test))[:, 1]
s_rule = rule_to_scores(human_rule(test))
s_rand = np.random.default_rng(42).random(len(test))

rows = []
for name, s in [(FINAL_MODEL, s_model), ("사람 규칙", s_rule), ("아무것도 안 함(무작위)", s_rand)]:
    rows.append({"방법": name, "Test Recall@10%": recall_at_k(y_te, s), "Test 정밀도@10%": precision_at_k(y_te, s),
                 "Test PR-AUC": average_precision_score(y_te, s)})
res = pd.DataFrame(rows)
print("=== 최종 판정 (Test, 한 번만) ===")
print(res.to_string(index=False, float_format="%.3f"))
print("(비교: Valid 에서 로지스틱 0.227, 5겹 교차검증 평균 0.207±0.025)\n")

# ---------------------------------------------------------------- 혼동행렬
# 점수 상위 k건 = 추가 출동(양성 예측). 로지스틱 점수는 동점이 거의 없어 순서대로 k건을 고른다.
pred = np.zeros(len(test), dtype=int)
pred[np.argsort(-s_model, kind="stable")[:k]] = 1
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
print("=== 혼동행렬 (상위 10% = 추가 출동) ===")
print(f"추가 출동했고 실제 인명피해(맞힘)   TP = {tp}")
print(f"추가 출동했는데 인명피해 없음(헛출동) FP = {fp}")
print(f"출동 안 했는데 인명피해(놓침)       FN = {fn}")
print(f"출동 안 했고 인명피해 없음          TN = {tn}")
print(f"검산: TP/(TP+FN) = {tp / (tp + fn):.3f} (= Recall@10%), TP/(TP+FP) = {tp / (tp + fp):.3f} (= 정밀도@10%)")

cm = np.array([[tn, fp], [fn, tp]])
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.imshow(cm, cmap="Oranges")
labels = [["출동 안 함 · 피해 없음", "헛출동"], ["놓침", "맞힘"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]:,}건", ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
ax.set_xticks([0, 1], ["추가 출동 안 함", "추가 출동 (상위 10%)"])
ax.set_yticks([0, 1], ["실제 피해 없음", "실제 인명피해"])
ax.set_title(f"혼동행렬 — {FINAL_MODEL}, Test {len(test):,}건")
fig.tight_layout()
out = FIG_DIR / "confusion_matrix.png"
fig.savefig(out, dpi=150)
print(f"\n저장: {out.relative_to(FIG_DIR.parent)}")
