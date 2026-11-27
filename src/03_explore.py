"""2차시: 탐색 그래프 2개 (Train만 사용)."""
import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import pandas as pd

from common import FIG_DIR, TARGET, TRAIN_PATH

plt.rcParams["font.family"] = "AppleGothic"  # 맥 기본 한글 글꼴
plt.rcParams["axes.unicode_minus"] = False

print("[이 스크립트가 하는 일]")
print("1. Train만 읽는다. (Valid·Test를 보면 그 데이터의 답을 미리 엿보는 셈이라서)")
print("2. 그림 1: 장소대분류별 인명피해율, 그림 2: 시간대(0~23시)별 인명피해율과 건수.")
print("3. 그림은 figures/ 에 저장하고, 그림에 쓴 숫자를 화면에도 출력한다.\n")

train = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
FIG_DIR.mkdir(exist_ok=True)
overall = train[TARGET].mean()
print(f"Train 전체 인명피해율: {overall:.3f}\n")

# ---------------------------------------------------------------- 그림 1: 장소대분류별
place = (train.groupby("장소대분류")[TARGET].agg(건수="size", 인명피해율="mean")
         .sort_values("인명피해율"))
print("=== 장소대분류별 (인명피해율 낮은 순) ===")
print(place.round(3).to_string(), "\n")

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(place.index, place["인명피해율"], color="#d9603b")
for i, (rate, n) in enumerate(zip(place["인명피해율"], place["건수"])):
    ax.text(rate + 0.002, i, f"{n}건", va="center", fontsize=9)  # 막대 옆에 건수
ax.axvline(overall, color="gray", linestyle="--", label=f"전체 평균 {overall:.3f}")
ax.set_xlabel("인명피해율 (사상자 1명 이상인 화재의 비율)")
ax.set_title("장소대분류별 인명피해율 (Train)")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(FIG_DIR / "eda_place_rate.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 그림 2: 시간대별
hour = train.groupby("시")[TARGET].agg(건수="size", 인명피해율="mean")
print("=== 시간대별 ===")
print(hour.round(3).to_string(), "\n")

fig, ax1 = plt.subplots(figsize=(9, 5))
ax2 = ax1.twinx()  # 오른쪽 축: 화재 건수
ax2.bar(hour.index, hour["건수"], color="#cccccc", label="화재 건수")
ax1.plot(hour.index, hour["인명피해율"], color="#d9603b", marker="o", label="인명피해율")
ax1.axhline(overall, color="gray", linestyle="--", label=f"전체 평균 {overall:.3f}")
ax1.set_zorder(ax2.get_zorder() + 1)  # 선이 막대 위에 보이도록
ax1.patch.set_visible(False)
ax1.set_xticks(range(24))
ax1.set_xlabel("발생 시각 (시)")
ax1.set_ylabel("인명피해율")
ax2.set_ylabel("화재 건수")
ax1.set_title("시간대별 인명피해율과 화재 건수 (Train)")
lines = ax1.get_legend_handles_labels()
bars = ax2.get_legend_handles_labels()
ax1.legend(lines[0] + bars[0], lines[1] + bars[1], loc="upper right")
fig.tight_layout()
fig.savefig(FIG_DIR / "eda_hour_rate.png", dpi=150)
plt.close(fig)

print("저장: figures/eda_place_rate.png, figures/eda_hour_rate.png")
