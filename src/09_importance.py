"""4차시: 모델이 어떤 열을 보고 판단했는지 — 순열 중요도 (Valid)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from common import CAT_FEATURES, FIG_DIR, TARGET, load_train_valid, make_features, make_model_pipeline

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

CANDIDATES = ["로지스틱 회귀", "랜덤포레스트"]

print("[이 스크립트가 하는 일]")
print("1. 최종 후보 2개(로지스틱 회귀, 랜덤포레스트)를 Train 으로 학습한다.")
print("2. Valid 에서 열 하나씩 값을 마구 섞어 보고, PR-AUC 가 얼마나 떨어지는지 잰다(10번 반복 평균).")
print("   많이 떨어질수록 모델이 그 열에 많이 기댄 것이다. → figures/importance.png\n")

train, valid = load_train_valid()
X_tr, y_tr = make_features(train), train[TARGET]
X_va, y_va = make_features(valid), valid[TARGET]

table = {}
for name in CANDIDATES:
    pipe = make_model_pipeline(name).fit(X_tr, y_tr)
    r = permutation_importance(pipe, X_va, y_va, scoring="average_precision", n_repeats=10, random_state=42)
    table[(name, "평균")] = pd.Series(r.importances_mean, index=CAT_FEATURES)
    table[(name, "표준편차")] = pd.Series(r.importances_std, index=CAT_FEATURES)
res = pd.DataFrame(table)
res = res.sort_values((CANDIDATES[0], "평균"), ascending=False)
print("PR-AUC 감소량 (클수록 중요)")
print(res.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, sharex=True)  # 두 모델을 같은 눈금으로 비교
order = res.index[::-1]
for ax, name, color in zip(axes, CANDIDATES, ["#d9603b", "#3b6fd9"]):
    ax.barh(order, res.loc[order, (name, "평균")], xerr=res.loc[order, (name, "표준편차")], color=color)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(name)
    ax.set_xlabel("열을 섞었을 때 Valid PR-AUC 감소량")
    ax.grid(axis="x", alpha=0.3)
fig.suptitle("순열 중요도: 모델이 많이 기댄 열")
fig.tight_layout()
out = FIG_DIR / "importance.png"
fig.savefig(out, dpi=150)
print(f"\n저장: {out.relative_to(FIG_DIR.parent)}")
