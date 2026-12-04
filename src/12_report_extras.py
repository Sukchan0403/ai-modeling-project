"""보고서용 추가 숫자 (Valid 만 사용, Test 는 쓰지 않는다).
양식 3장 표의 정밀도·재현율·F1·AUC, 4장의 임계값, 5장의 '틀린 사례'와 로지스틱 계수를 뽑는다.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import (MODEL_SPECS, TARGET, human_rule, load_train_valid, make_features, make_model_pipeline,
                    precision_at_k, recall_at_k, rule_to_scores)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

print("[이 스크립트가 하는 일]")
print("1. 기준선 2개와 모델 4개의 Valid 점수를 다시 만들어 정밀도·재현율·F1(모두 상위 10% 기준)·ROC-AUC·PR-AUC 를 낸다.")
print("2. 최종 모델(로지스틱)의 '상위 10% 경계 확률'(임계값)과 계수가 큰 범주를 보여 준다.")
print("3. Valid 에서 크게 틀린 사례(헛출동·놓침)를 골라 보여 준다.\n")

train, valid = load_train_valid()
X_tr, y_tr = make_features(train), train[TARGET]
X_va, y_va = make_features(valid), valid[TARGET].to_numpy()

# 04_baselines.py 와 같은 순서로 난수를 뽑아야 같은 점수가 나온다
rng = np.random.default_rng(42)
rng.random(len(train))
valid_scores = {"아무것도 안 함(무작위)": rng.random(len(valid)),
                "사람 규칙": rule_to_scores(human_rule(valid))}
pipes = {}
for name in MODEL_SPECS:
    pipes[name] = make_model_pipeline(name).fit(X_tr, y_tr)
    valid_scores[name] = pipes[name].predict_proba(X_va)[:, 1]

rows = []
for name, s in valid_scores.items():
    p, r = precision_at_k(y_va, s), recall_at_k(y_va, s)
    rows.append({"모델": name, "정밀도@10%": p, "재현율@10%": r, "F1@10%": 2 * p * r / (p + r),
                 "ROC-AUC": roc_auc_score(y_va, s), "PR-AUC": average_precision_score(y_va, s)})
table = pd.DataFrame(rows).sort_values("재현율@10%", ascending=False)
print("=== 양식 3장 표 (Valid 7,523건, 상위 10% = 752건) ===")
print(table.to_string(index=False, float_format="%.3f"))

# ---------------------------------------------------------------- 임계값
s_log = valid_scores["로지스틱 회귀"]
k = int(len(valid) * 0.10)
cut = np.sort(s_log)[::-1][k - 1]
print(f"\n=== 임계값 (로지스틱, Valid) ===")
print(f"상위 10%({k}건)의 경계 확률 = {cut:.3f}  → 예측 확률이 약 {cut:.3f} 이상이면 추가 출동")
print(f"(참고: 기본 임계값 0.5 를 쓰면 출동 대상 = {(s_log >= 0.5).sum()}건 → 아무도 출동하지 않음)")

# ---------------------------------------------------------------- 로지스틱 계수
pre = pipes["로지스틱 회귀"].named_steps["전처리"]
coef = pd.Series(pipes["로지스틱 회귀"].named_steps["모델"].coef_[0], index=pre.get_feature_names_out())
coef.index = coef.index.str.replace("범주__", "")
print("\n=== 로지스틱 계수: 위험을 올리는 범주 Top 8 / 낮추는 범주 Top 5 ===")
print(coef.sort_values(ascending=False).head(8).round(3).to_string())
print("...")
print(coef.sort_values().head(5).round(3).to_string())

# ---------------------------------------------------------------- 틀린 사례
show_cols = ["시", "요일", "월", "시도", "화재유형", "장소대분류", "장소중분류", "장소소분류"]
why_cols = ["발화요인대분류", "최초착화물대분류", "인명피해(명)소계"]  # 조사 후 정보: 설명용으로만 본다
v = valid.assign(위험점수=s_log)
fp = v[v[TARGET] == 0].nlargest(2, "위험점수")
fn = v[v[TARGET] == 1].nsmallest(2, "위험점수")
print("\n=== 틀린 사례 ① 헛출동: 점수는 가장 높은데 인명피해 없음 ===")
print(fp[show_cols + why_cols + ["위험점수"]].to_string(index=False))
print("\n=== 틀린 사례 ② 놓침: 인명피해가 났는데 점수가 가장 낮음 ===")
print(fn[show_cols + why_cols + ["위험점수"]].to_string(index=False))
print("(발화요인·최초착화물·인명피해는 조사 후 정보라 모델은 못 봤다. 왜 틀렸는지 설명할 때만 본다)")
