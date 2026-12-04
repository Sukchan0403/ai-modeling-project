"""4차시: 출동 기준(K, 상위 몇 %를 추가 출동시킬지)을 옮기며 정밀도·재현율 보기."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG_DIR, TARGET, load_train_valid, make_features, make_model_pipeline, precision_at_k, recall_at_k

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

CANDIDATES = ["로지스틱 회귀", "랜덤포레스트"]  # 순위표 1·2위

print("[이 스크립트가 하는 일]")
print("1. 순위표 1·2위 모델(로지스틱 회귀, 랜덤포레스트)을 Train 으로 학습한다.")
print("2. Valid 에서 K(추가 출동 비율)를 1%~30%로 옮기며 재현율(놓치지 않은 비율)과 정밀도(헛출동 아닌 비율)를 잰다.")
print("3. 곡선을 figures/threshold_k.png 로 저장하고 주요 K 값의 숫자를 출력한다.\n")

train, valid = load_train_valid()
X_tr, y_tr = make_features(train), train[TARGET]
X_va, y_va = make_features(valid), valid[TARGET].to_numpy()

fracs = np.arange(1, 31) / 100
rows = []
for name in CANDIDATES:
    pipe = make_model_pipeline(name).fit(X_tr, y_tr)
    s_va = pipe.predict_proba(X_va)[:, 1]
    for f in fracs:
        rows.append({"모델": name, "K(%)": round(f * 100), "출동 건수": int(len(y_va) * f),
                     "재현율": recall_at_k(y_va, s_va, f), "정밀도": precision_at_k(y_va, s_va, f)})
res = pd.DataFrame(rows)

show = res[res["K(%)"].isin([5, 10, 15, 20, 30])]
print(show.round(3).to_string(index=False))
print(f"\n(참고) Valid 전체 인명피해 비율 = {y_va.mean():.3f} → 무작위로 고르면 정밀도가 이 정도")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
colors = {"로지스틱 회귀": "#d9603b", "랜덤포레스트": "#3b6fd9"}
for name, g in res.groupby("모델"):
    axes[0].plot(g["K(%)"], g["재현율"], "-", color=colors[name], label=name)
    axes[1].plot(g["K(%)"], g["정밀도"], "-", color=colors[name], label=name)
axes[0].plot(fracs * 100, fracs, ":", color="gray", label="무작위")
axes[1].axhline(y_va.mean(), ls=":", color="gray", label="무작위")
for ax, t in [(axes[0], "재현율 (인명피해 화재 중 출동 목록에 든 비율)"), (axes[1], "정밀도 (출동 목록 중 실제 인명피해 비율)")]:
    ax.axvline(10, color="black", ls="--", lw=1, label="K=10% (우리 기준)")
    ax.set_xlabel("추가 출동 비율 K (%)")
    ax.set_title(t)
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("K를 키우면 놓치는 건 줄지만 헛출동은 늘어난다 (Valid)")
fig.tight_layout()
out = FIG_DIR / "threshold_k.png"
fig.savefig(out, dpi=150)
print(f"\n저장: {out.relative_to(FIG_DIR.parent)}")
