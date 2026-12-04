"""3차시: 기준선 2개 — 아무것도 안 함(무작위)과 사람 규칙."""
import numpy as np
import pandas as pd

from common import TARGET, TRAIN_PATH, VALID_PATH, rule_to_scores, score_row, update_scoreboard

print("[이 스크립트가 하는 일]")
print("1. 무작위 점수로 상위 10%를 고르는 '아무것도 안 함' 기준선을 잰다.")
print("2. 학생이 정한 사람 규칙(주거 + 새벽 0~6시)으로 상위 10%를 고르는 기준선을 잰다.")
print("3. 두 결과를 scoreboard.csv 에 한 줄씩 남긴다.\n")

train = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
valid = pd.read_csv(VALID_PATH, encoding="utf-8-sig")
y_tr, y_va = train[TARGET].to_numpy(), valid[TARGET].to_numpy()


# ---------------------------------------------------------------- 기준선 1: 아무것도 안 함
# 정보를 하나도 안 쓰고 무작위로 10%를 고르면, 인명피해 화재도 약 10%만 담긴다
rng = np.random.default_rng(42)
row = score_row("아무것도 안 함(무작위)", y_tr, rng.random(len(train)), y_va, rng.random(len(valid)),
                note="무작위 점수(seed 42). 학습이 없어 Train 값은 과적합 신호 아님")
update_scoreboard(row)
print(f"무작위: Valid Recall@10% = {row['valid_recall@10']:.3f}")


# ---------------------------------------------------------------- 기준선 2: 사람 규칙
def human_rule(df: pd.DataFrame) -> np.ndarray:
    """학생 규칙: '주거면서 새벽 0~6시면 추가 출동' (6시대 포함)."""
    return ((df["장소대분류"] == "주거") & (df["시"].between(0, 6))).to_numpy()


hit_tr, hit_va = human_rule(train), human_rule(valid)
k_tr, k_va = int(len(train) * 0.10), int(len(valid) * 0.10)
print(f"\n사람 규칙에 걸린 화재: Train {hit_tr.sum()}건 (K={k_tr}), Valid {hit_va.sum()}건 (K={k_va})")
print(f"걸린 화재 중 실제 인명피해 비율(Valid): {y_va[hit_va].mean():.3f}")
row = score_row("사람 규칙", y_tr, rule_to_scores(hit_tr), y_va, rule_to_scores(hit_va),
                note=f"주거+0~6시, Valid 걸린 {hit_va.sum()}건 → {k_va}건으로 무작위 맞춤. 학습이 없어 Train 값은 과적합 신호 아님")
board = update_scoreboard(row)
print(f"사람 규칙: Valid Recall@10% = {row['valid_recall@10']:.3f}\n")
print(board.to_string(index=False, float_format="%.3f"))
