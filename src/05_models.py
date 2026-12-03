"""3차시: 모델 4개(로지스틱·결정트리·랜덤포레스트·부스팅)를 같은 Valid로 채점."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from common import (CAT_FEATURES, SCOREBOARD_PATH, TARGET, TRAIN_PATH, VALID_PATH, make_features,
                    make_preprocessor, score_row, update_scoreboard)

print("[이 스크립트가 하는 일]")
print("1. 모델 4개를 각각 '전처리 + 모델' Pipeline 으로 묶어 Train 으로만 학습한다.")
print("2. Train 과 Valid 에 위험 점수를 매겨 상위 10% 안에 인명피해 화재가 몇 %인지 잰다.")
print("3. 결과를 scoreboard.csv 에 한 줄씩 남기고 전체 순위표를 출력한다.\n")

train = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
valid = pd.read_csv(VALID_PATH, encoding="utf-8-sig")
X_tr, y_tr = make_features(train), train[TARGET]
X_va, y_va = make_features(valid), valid[TARGET]


def dense_preprocessor() -> ColumnTransformer:
    """HistGradientBoosting 은 빈칸이 많은(희소) 행렬을 못 받아서, 일반 행렬로 내보내는 전처리."""
    enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)
    return ColumnTransformer([("범주", enc, CAT_FEATURES)])


models = {
    "로지스틱 회귀": (make_preprocessor(), LogisticRegression(max_iter=1000),
                 "max_iter=1000"),
    "결정트리": (make_preprocessor(), DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42),
             "max_depth=6, min_samples_leaf=20"),
    "랜덤포레스트": (make_preprocessor(),
               RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=42),
               "n_estimators=300, min_samples_leaf=5"),
    "부스팅(HistGB)": (dense_preprocessor(), HistGradientBoostingClassifier(random_state=42),
                     "기본값"),
}

for name, (pre, model, note) in models.items():
    pipe = Pipeline([("전처리", pre), ("모델", model)])
    pipe.fit(X_tr, y_tr)  # 전처리 기준도 모델도 Train 으로만 배운다
    s_tr = pipe.predict_proba(X_tr)[:, 1]
    s_va = pipe.predict_proba(X_va)[:, 1]
    row = score_row(name, y_tr, s_tr, y_va, s_va, note=note)
    update_scoreboard(row)
    print(f"{name:<12} Train {row['train_recall@10']:.3f}  Valid {row['valid_recall@10']:.3f}  "
          f"PR-AUC {row['valid_pr_auc']:.3f}")

print("\n=== 순위표 (Valid Recall@10% 높은 순) ===")
board = pd.read_csv(SCOREBOARD_PATH, encoding="utf-8-sig")
print(board.round(3).to_string(index=False))
