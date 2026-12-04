"""3차시: 순위표 막대그래프 (scoreboard.csv → figures/scoreboard_bar.png)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import FIG_DIR, SCOREBOARD_PATH

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

print("[이 스크립트가 하는 일]")
print("1. scoreboard.csv 를 읽는다.")
print("2. 모델별 Valid Recall@10% 를 가로 막대로 그리고, 무작위 기준선을 점선으로 표시한다.")
print("3. figures/scoreboard_bar.png 로 저장하고 순위표를 출력한다.\n")

board = pd.read_csv(SCOREBOARD_PATH, encoding="utf-8-sig").sort_values("valid_recall@10")
print(board.sort_values("valid_recall@10", ascending=False).to_string(index=False, float_format="%.3f"), "\n")

colors = ["#999999" if m in ("아무것도 안 함(무작위)", "사람 규칙") else "#d9603b" for m in board["모델"]]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(board["모델"], board["valid_recall@10"], color=colors)
for i, v in enumerate(board["valid_recall@10"]):
    ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
rand = board.loc[board["모델"] == "아무것도 안 함(무작위)", "valid_recall@10"]
if len(rand):
    ax.axvline(rand.iloc[0], color="gray", linestyle="--", label="무작위 기준선")
    ax.legend(loc="lower right")
ax.set_xlim(0, max(board["valid_recall@10"]) * 1.15)
ax.set_xlabel("Valid Recall@10% (상위 10% 안에 담은 인명피해 화재의 비율)")
ax.set_title("모델 순위표 (회색 = 기준선)")
fig.tight_layout()
FIG_DIR.mkdir(exist_ok=True)
fig.savefig(FIG_DIR / "scoreboard_bar.png", dpi=150)
print("저장: figures/scoreboard_bar.png")
