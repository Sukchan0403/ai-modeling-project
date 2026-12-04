"""3차시: 모델 4개(로지스틱·결정트리·랜덤포레스트·부스팅)를 같은 Valid로 채점."""
import pandas as pd

from common import (MODEL_SPECS, SCOREBOARD_PATH, TARGET, load_train_valid, make_features,
                    make_model_pipeline, score_row, update_scoreboard)

print("[이 스크립트가 하는 일]")
print("1. 모델 4개를 각각 '전처리 + 모델' Pipeline 으로 묶어 Train 으로만 학습한다.")
print("2. Train 과 Valid 에 위험 점수를 매겨 상위 10% 안에 인명피해 화재가 몇 %인지 잰다.")
print("3. 결과를 scoreboard.csv 에 한 줄씩 남기고 전체 순위표를 출력한다.\n")

train, valid = load_train_valid()
X_tr, y_tr = make_features(train), train[TARGET]
X_va, y_va = make_features(valid), valid[TARGET]

for name, (_, note) in MODEL_SPECS.items():
    pipe = make_model_pipeline(name)  # 설정은 common.py 의 MODEL_SPECS
    pipe.fit(X_tr, y_tr)  # 전처리 기준도 모델도 Train 으로만 배운다
    s_tr = pipe.predict_proba(X_tr)[:, 1]
    s_va = pipe.predict_proba(X_va)[:, 1]
    row = score_row(name, y_tr, s_tr, y_va, s_va, note=note)
    update_scoreboard(row)
    print(f"{name:<12} Train {row['train_recall@10']:.3f}  Valid {row['valid_recall@10']:.3f}  "
          f"PR-AUC {row['valid_pr_auc']:.3f}")

print("\n=== 순위표 (Valid Recall@10% 높은 순) ===")
board = pd.read_csv(SCOREBOARD_PATH, encoding="utf-8-sig")
print(board.to_string(index=False, float_format="%.3f"))
