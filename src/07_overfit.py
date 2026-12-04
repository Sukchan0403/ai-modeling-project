"""4차시: 과적합 실험 — 결정트리 max_depth 를 1~20 으로 바꾸며 Train·Valid 점수 비교."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import FIG_DIR, TARGET, load_train_valid, make_features, make_preprocessor, recall_at_k

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

print("[이 스크립트가 하는 일]")
print("1. 결정트리의 깊이(max_depth)만 1부터 20까지 바꾸며 Train 으로 학습한다.")
print("   (다른 설정은 기본값: min_samples_leaf=1. 순위표의 결정트리(min_samples_leaf=20)와 달라서 숫자가 다르다)")
print("2. 깊이마다 Train 과 Valid 의 Recall@10%, PR-AUC 를 잰다.")
print("3. 두 점수를 나란히 그려 figures/overfit_depth.png 로 저장한다.\n")

train, valid = load_train_valid()
X_tr, y_tr = make_features(train), train[TARGET]
X_va, y_va = make_features(valid), valid[TARGET]

rows = []
for depth in range(1, 21):
    pipe = Pipeline([("전처리", make_preprocessor()),
                     ("모델", DecisionTreeClassifier(max_depth=depth, random_state=42))])
    pipe.fit(X_tr, y_tr)
    s_tr, s_va = pipe.predict_proba(X_tr)[:, 1], pipe.predict_proba(X_va)[:, 1]
    rows.append({"깊이": depth,
                 "train_recall@10": recall_at_k(y_tr, s_tr), "valid_recall@10": recall_at_k(y_va, s_va),
                 "train_pr_auc": average_precision_score(y_tr, s_tr),
                 "valid_pr_auc": average_precision_score(y_va, s_va)})
res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))

best = res.loc[res["valid_recall@10"].idxmax()]
print(f"\nValid Recall@10% 최고: 깊이 {int(best['깊이'])} → {best['valid_recall@10']:.3f} "
      f"(Train {best['train_recall@10']:.3f})")
last = res.iloc[-1]
print(f"깊이 20: Train {last['train_recall@10']:.3f} / Valid {last['valid_recall@10']:.3f} "
      f"→ 차이 {last['train_recall@10'] - last['valid_recall@10']:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, metric, title in [(axes[0], "recall@10", "Recall@10% (1순위 지표)"), (axes[1], "pr_auc", "PR-AUC (2순위 지표)")]:
    ax.plot(res["깊이"], res[f"train_{metric}"], "o-", color="#3b6fd9", label="Train")
    ax.plot(res["깊이"], res[f"valid_{metric}"], "o-", color="#d9603b", label="Valid")
    best_d = int(res.loc[res[f"valid_{metric}"].idxmax(), "깊이"])  # 그래프마다 자기 지표 기준 최고 깊이
    ax.axvline(best_d, color="gray", ls="--", lw=1, label=f"Valid 최고 (깊이 {best_d})")
    ax.set_xlabel("결정트리 최대 깊이 (max_depth)")
    ax.set_title(title)
    ax.set_xticks(range(1, 21, 2))
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("과적합 실험: 나무가 깊어질수록 Train 과 Valid 가 벌어진다")
fig.tight_layout()
out = FIG_DIR / "overfit_depth.png"
fig.savefig(out, dpi=150)
print(f"\n저장: {out.relative_to(FIG_DIR.parent)}")
