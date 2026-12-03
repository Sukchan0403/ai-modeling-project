# 3차시 (기준선 2개 · 모델 4개 · 순위표) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 기준선 2개(무작위, 학생 규칙)와 모델 4개를 같은 Valid로 채점해 `scoreboard.csv` 와 순위표 막대그래프를 만든다.

**Architecture:** 채점·기록 함수를 `src/common.py` 에 추가(`score_row`, `update_scoreboard`). `04_baselines.py`, `05_models.py` 가 행을 쓰고 `06_scoreboard_plot.py` 가 그림을 그린다. 모든 모델은 `Pipeline([make_preprocessor(), 모델])` 로 Train에서만 fit.

**Tech Stack:** Python 3.12.12, pandas 3.0.2, scikit-learn 1.8.0, matplotlib 3.11.2

**Spec:** `docs/superpowers/specs/2026-11-27-fire-casualty-design.md`

## Global Constraints

- `PY=/Users/iseogchan/projects/ai-modeling/.venv/bin/python`, 저장소 루트에서 실행.
- 읽는 파일: `data/train.csv`, `data/valid.csv` 만. test.csv 금지.
- `random_state=42`. K = Valid 7,523건의 10% = 752건.
- scoreboard.csv 열(이 순서): `모델, train_recall@10, valid_recall@10, valid_precision@10, valid_pr_auc, 비고`. 같은 모델 이름이면 덮어쓰기. 저장 시 `valid_recall@10` 내림차순. 인코딩 utf-8-sig. 숫자 소수 넷째 자리 반올림.
- PR-AUC = `sklearn.metrics.average_precision_score`.
- 모델 이름(행 이름, 정확히): `아무것도 안 함(무작위)`, `사람 규칙`, `로지스틱 회귀`, `결정트리`, `랜덤포레스트`, `부스팅(HistGB)`.
- 모델 기본값: `LogisticRegression(max_iter=1000)`, `DecisionTreeClassifier(max_depth=6, min_samples_leaf=20)`, `RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1)`, `HistGradientBoostingClassifier()` — 모두 `random_state=42`(로지스틱 제외). HistGB는 희소 행렬을 받지 못하므로 그 Pipeline에서만 `OneHotEncoder(sparse_output=False)`. 기본값은 비고에 적는다.
- 실행 전 학생의 사람 규칙과 예상 순위가 `ai_log.md` 에 있어야 한다.
- 주석·출력 한국어. 커밋 끝 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. 같은 모델을 두 번 돌려도 scoreboard에 줄이 늘지 않음 → `test_update_scoreboard_overwrites`.
2. 규칙에 걸린 건수가 K보다 많거나 적어도 정확히 752건을 고름 → `test_rule_scores_fill_to_k`.
3. 무작위 기준선 Recall@10% ≈ 0.10 (0.05~0.15) → Task 2 출력 확인.
4. 전처리 fit이 Train에서만 → 모든 모델이 `Pipeline.fit(X_train, y_train)` 한 번만, 코드 검토.
5. scoreboard.csv 를 엑셀/판다스로 열었을 때 한글 정상 → utf-8-sig, Task 3에서 다시 읽어 확인.

---

### Task 1: 채점·기록 함수

**Files:** Modify `src/common.py`, `tests/check_common.py`

**Interfaces — Produces:**
- `SCOREBOARD_PATH = ROOT / "scoreboard.csv"`
- `rule_to_scores(hit: np.ndarray, k: int, seed: int = 42) -> np.ndarray` — 규칙에 걸린 행(hit=True)에 점수 1 + 0~1 무작위 작은 값, 안 걸린 행엔 0~1 무작위 작은 값만 → 상위 k 를 뽑으면 걸린 건 우선, 남거나 모자라면 무작위로 맞춰짐.
- `score_row(name, y_train, s_train, y_valid, s_valid, note="") -> dict` — scoreboard 한 줄 (train 은 recall@10 만).
- `update_scoreboard(row: dict, path=SCOREBOARD_PATH) -> pd.DataFrame`

- [ ] **Step 1: 검사 작성**

```python
def test_rule_scores_fill_to_k():
    hit = np.array([True] * 30 + [False] * 70)
    s = rule_to_scores(hit, k=10)
    top = np.argsort(-s, kind="stable")[:10]
    assert hit[top].all()                  # 걸린 게 많으면 걸린 것 중에서만 10개
    hit2 = np.array([True] * 3 + [False] * 97)
    top2 = np.argsort(-rule_to_scores(hit2, k=10), kind="stable")[:10]
    assert hit2[top2].sum() == 3           # 모자라면 걸린 3개 + 나머지 무작위 7개

def test_update_scoreboard_overwrites(tmp=ROOT / "data" / "_tmp_board.csv"):
    row = {"모델": "A", "train_recall@10": 0.1, "valid_recall@10": 0.2,
           "valid_precision@10": 0.3, "valid_pr_auc": 0.4, "비고": ""}
    update_scoreboard(row, tmp); board = update_scoreboard({**row, "valid_recall@10": 0.5}, tmp)
    tmp.unlink()
    assert len(board) == 1 and board.loc[0, "valid_recall@10"] == 0.5
```

- [ ] **Step 2:** `$PY tests/check_common.py` → Expected: `ImportError` (rule_to_scores 없음)
- [ ] **Step 3:** 구현 → **Step 4:** `모든 검사 통과` → **Step 5:** 커밋 `feat: 순위표 기록·규칙 점수 함수 추가`

### Task 2: `04_baselines.py`

- [ ] **Step 1:** 3줄 안내 출력. 무작위 기준선: `np.random.default_rng(42)` 로 train·valid 점수. 사람 규칙: `ai_log.md` 에 학생이 적은 규칙을 함수 `human_rule(df) -> np.ndarray[bool]` 로 옮김(조건을 주석에 학생 문장 그대로). 걸린 건수(Train·Valid)와 K 대비를 출력, 비고에 "걸린 n건 → 752건으로 무작위 맞춤".
- [ ] **Step 2:** Run `$PY src/04_baselines.py` → Expected: 무작위 valid_recall@10 0.05~0.15, scoreboard.csv 2줄.
- [ ] **Step 3:** 커밋 `feat: 기준선 2개(무작위, 사람 규칙)`

### Task 3: `05_models.py`, `06_scoreboard_plot.py`, README·ai_log

- [ ] **Step 1:** `05_models.py` — 모델 4개 각각 Pipeline fit(Train) → `predict_proba[:,1]` 로 train·valid 점수 → `update_scoreboard`. 끝에 scoreboard 전체 출력(소수 셋째 자리).
- [ ] **Step 2:** Run → Expected: scoreboard 6줄, 로지스틱 포함, 모든 valid_recall@10 이 0~1.
- [ ] **Step 3:** `06_scoreboard_plot.py` — `figures/scoreboard_bar.png`: 6줄의 valid_recall@10 가로 막대(높은 순), 무작위 기준선 점선, 막대 끝에 값. 다시 읽은 scoreboard 를 출력해 한글 확인.
- [ ] **Step 4:** 그림 Read 로 확인, README 실행 순서에 04~06 추가, `ai_log.md` 결과 칸에 실제 순위 기입(학생 예상 칸은 건드리지 않음).
- [ ] **Step 5:** 커밋 `feat: 모델 4개 비교와 순위표 막대그래프`
