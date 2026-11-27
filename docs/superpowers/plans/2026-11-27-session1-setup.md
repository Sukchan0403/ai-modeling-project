# 1차시 마무리 (저장소 정리 · 규칙 파일 · 공통 모듈 · 데이터 카드) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 1차시 산출물(주제 카드 + `CLAUDE.md`)과 이후 차시가 공통으로 쓸 `src/common.py`, 데이터 카드를 저장소에 올린다.

**Architecture:** 저장소 루트 `/Users/iseogchan/projects/ai-modeling-project`. 단계별 스크립트는 `src/NN_*.py`, 공통 경로·열 목록·특성 파생·지표·전처리는 `src/common.py` 한 곳에 둔다. 테스트는 pytest 없이 `assert` 를 쓰는 `tests/check_common.py` 를 `python` 으로 실행한다.

**Tech Stack:** Python 3.12.12 (수업 가상환경 `/Users/iseogchan/projects/ai-modeling/.venv`), pandas 3.0.2, numpy 2.4.4, scikit-learn 1.8.0

**Spec:** `docs/superpowers/specs/2026-11-27-fire-casualty-design.md`

## Global Constraints

- 파이썬 실행은 항상 `/Users/iseogchan/projects/ai-modeling/.venv/bin/python` (아래 `PY` 로 표기), 작업 위치는 저장소 루트.
- 원본: `data/raw/소방청_연간화재통계_20241231.csv`, 인코딩 `cp949`.
- 정답: `y = (인명피해(명)소계 >= 1)`.
- 특성(신고 시점): `시`, `요일`, `월`(모두 `일시` 에서 파생), `시도`, `화재유형`, `장소대분류`, `장소중분류`, `장소소분류`. 모두 범주형으로 원-핫.
- 누수 열(특성 금지): `인명피해(명)소계`, `사망`, `부상`, `재산피해소계`, `발화열원대분류`, `발화열원소분류`, `발화요인대분류`, `발화요인소분류`, `최초착화물대분류`, `최초착화물소분류`. `일시`, `시_군_구` 도 특성에 넣지 않는다.
- `random_state=42`. K = 평가 덩어리 행 수의 10%.
- 주석·출력 문구는 한국어, 고등학생 수준. 새 라이브러리 설치 금지.
- `data/test.csv` 는 이 계획에서 만들지도 읽지도 않는다.
- 커밋 메시지 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. 테스트용 Valid에 Train에 없던 장소소분류가 나와도 전처리가 에러 없이 "기타"로 처리해야 한다 → Task 3 `test_unseen_category`.
2. 점수가 모두 같을 때(동점) Recall@K가 매번 같은 값이어야 한다(재현성) → Task 3 `test_recall_at_k_ties_stable`.
3. `make_features` 결과에 누수 열이 하나라도 섞이면 안 된다 → Task 3 `test_no_leak_columns`.
4. 다른 폴더에서 스크립트를 실행해도 데이터 경로가 맞아야 한다(짝 재현) → 경로는 `Path(__file__)` 기준, Task 4 검증 단계에서 루트 밖에서 실행.
5. 인명피해가 2명 이상인 화재도 정답 1이어야 한다(`== 1` 실수) → Task 3 `test_add_target`.

---

### Task 1: 저장소 정리 (이전 주제 파일 삭제, .gitignore, requirements.txt, 원본 CSV 커밋)

**Files:**
- Delete: `data/raw/kyrbs2025.sas7bdat`, `data/guide/` (청소년건강행태조사 지침서 2개)
- Modify: `.gitignore`
- Create: `requirements.txt`

- [ ] **Step 1:** `data/raw/kyrbs2025.sas7bdat` 와 `data/guide/` 를 지운다(원본은 `~/Downloads` 에 남아 있음을 확인 후).
- [ ] **Step 2:** `.gitignore` 의 `data/` 줄을 다음으로 바꾼다: `data/*` , `!data/raw/`, `data/raw/*`, `!data/raw/소방청_연간화재통계_20241231.csv`. (분할 파일 `data/train.csv` 등은 계속 무시)
- [ ] **Step 3:** `requirements.txt` 에 정확히 다음 5줄: `numpy==2.4.4`, `pandas==3.0.2`, `scikit-learn==1.8.0`, `matplotlib==3.11.2`, `shap==0.52.0`.
- [ ] **Step 4: 검증**
  Run: `git check-ignore -v data/train.csv; git status --short`
  Expected: `data/train.csv` 는 무시됨으로 표시, status 에 `data/raw/소방청_연간화재통계_20241231.csv` 와 `requirements.txt`, `.gitignore` 가 보이고 kyrbs·guide 는 안 보임. (`git -c core.quotepath=false` 로 한글 확인)
- [ ] **Step 5: 커밋** — `chore: 이전 주제 파일 정리, 화재 원본 CSV와 requirements.txt 추가`

### Task 2: 규칙·기록 파일 (CLAUDE.md, topic_card.md, ai_log.md)

**Files:**
- Create: `CLAUDE.md` — 설계서 7절 코드 블록 내용을 그대로.
- Create: `topic_card.md` — 설계서 2절(학생 확정 주제 카드) 그대로, 제목 `# 주제 카드`.
- Create: `ai_log.md` — 제목 `# AI 사용 기록`, 한 줄 설명("요청마다 한 줄. '내 예상'은 실행 전에 적는다."), 표 머리 `| 시각 | 요청 요약 | 내 예상 | 결과 | 내가 확인·수정한 것 |` 와 구분선, 그리고 오늘 기록 1줄: `| 1차시 | 데이터 크기·열·정답 비율 확인 | (학생이 적기) | 37,614건 × 17열, 인명피해 4.6% | (학생이 적기) |`.

- [ ] **Step 1:** 세 파일 작성.
- [ ] **Step 2: 검증** — Run: `grep -c "test.csv" CLAUDE.md && grep "Recall@10%" CLAUDE.md topic_card.md` → 각 파일에서 1줄 이상.
- [ ] **Step 3: 커밋** — `docs: CLAUDE.md, 주제 카드, ai_log 틀 추가`

### Task 3: 공통 모듈 `src/common.py`

**Files:**
- Create: `src/common.py`
- Test: `tests/check_common.py` (pytest 없이 `PY tests/check_common.py` 로 실행, 맨 끝에 `print("모든 검사 통과")`)

**Interfaces:**
- Produces (이후 모든 스크립트가 씀):
  - `ROOT: Path` (= `Path(__file__).resolve().parents[1]`), `RAW_PATH: Path`, `DATA_DIR: Path`, `FIG_DIR: Path` (`ROOT/"figures"`)
  - `TARGET = "y"`, `CAT_FEATURES: list[str]` = `["시", "요일", "월", "시도", "화재유형", "장소대분류", "장소중분류", "장소소분류"]`, `LEAK_COLS: list[str]` (Global Constraints 의 누수 열 10개)
  - `load_raw() -> pd.DataFrame` — cp949 로 읽기
  - `add_target(df) -> pd.DataFrame` — 복사본에 `y`(int 0/1) 추가
  - `add_time_features(df) -> pd.DataFrame` — 복사본에 `시`(0~23), `요일`(월=0~일=6), `월`(1~12) 추가
  - `prepare(df) -> pd.DataFrame` — `add_target` + `add_time_features`
  - `make_features(df) -> pd.DataFrame` — `CAT_FEATURES` 열만, 값은 문자열(`astype(str)`)
  - `recall_at_k(y_true, scores, frac=0.10) -> float`, `precision_at_k(y_true, scores, frac=0.10) -> float` — `k = int(len(y_true) * frac)`, 점수 내림차순 `np.argsort(-scores, kind="stable")` 상위 k
  - `make_preprocessor(min_frequency: int = 20) -> ColumnTransformer` — `CAT_FEATURES` 에 `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency)`

- [ ] **Step 1: 실패하는 검사 작성** (`tests/check_common.py`, 각 함수 정의 후 맨 아래에서 순서대로 호출)

```python
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from common import *

def test_add_target():
    df = pd.DataFrame({"인명피해(명)소계": [0, 1, 3]})
    assert add_target(df)["y"].tolist() == [0, 1, 1]

def test_time_features():
    df = pd.DataFrame({"일시": ["2024-01-01 00:04:00", "2024-12-31 23:54:00"]})
    out = add_time_features(df)
    assert out["시"].tolist() == [0, 23]
    assert out["요일"].tolist() == [0, 1]   # 2024-01-01 월요일, 2024-12-31 화요일
    assert out["월"].tolist() == [1, 12]

def test_recall_at_k():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    s = np.arange(10)[::-1].astype(float)        # 맨 앞 점수가 가장 높음
    assert recall_at_k(y, s, frac=0.1) == 0.5     # k=1, 정답 2개 중 1개
    assert precision_at_k(y, s, frac=0.2) == 0.5  # k=2, 2개 중 1개

def test_recall_at_k_ties_stable():
    y = np.array([0, 1] * 50); s = np.zeros(100)
    assert recall_at_k(y, s) == recall_at_k(y, s)

def test_no_leak_columns():
    df = prepare(load_raw().head(200))
    X = make_features(df)
    assert list(X.columns) == CAT_FEATURES
    assert not set(X.columns) & set(LEAK_COLS + ["y", "일시", "시_군_구"])

def test_unseen_category():
    df = prepare(load_raw().head(2000))
    pre = make_preprocessor().fit(make_features(df))
    new = make_features(df.head(1)).assign(장소소분류="처음보는장소")
    assert pre.transform(new).shape[0] == 1
```

- [ ] **Step 2:** Run: `PY tests/check_common.py` → Expected: `ModuleNotFoundError: No module named 'common'`
- [ ] **Step 3:** `src/common.py` 를 위 Interfaces 대로 구현(한국어 주석).
- [ ] **Step 4:** Run: `PY tests/check_common.py` → Expected: `모든 검사 통과`
- [ ] **Step 5: 커밋** — `feat: 공통 모듈(경로·특성·Recall@K·전처리)과 검사 추가`

### Task 4: `src/01_look.py` 와 `data_card.md`, README 갱신, 푸시

**Files:**
- Create: `src/01_look.py`, `data_card.md`
- Modify: `README.md` (실행 방법 절)

**Interfaces:** Consumes `load_raw`, `prepare`, `CAT_FEATURES`, `LEAK_COLS` from Task 3.

- [ ] **Step 1:** `01_look.py` — 실행 전 할 일 3줄을 화면에 먼저 출력한 뒤 다음을 출력(비율은 소수 셋째 자리): 행·열 수, 기간(최소~최대 일시), 결측 합계, 정답 후보 3개(인명피해·부상·사망 ≥1)의 건수와 비율, 특성 열별 범주 수, 누수 열 목록, 화재유형·장소대분류 상위 값과 각 인명피해율.
- [ ] **Step 2: 검증** — Run: `cd /tmp && PY /Users/iseogchan/projects/ai-modeling-project/src/01_look.py` (루트 밖 실행) → Expected: `37614` 행 `17` 열, 기간 `2024-01-01 00:04:00 ~ 2024-12-31 23:54:00`, 결측 `0`, 인명피해 비율 `0.046`, 부상 `0.041`, 사망 `0.007`, 장소소분류 범주 수 `320`.
- [ ] **Step 3:** `data_card.md` — 출처(공공데이터포털 15060386, 이용허락 제한 없음), 크기·기간·인코딩, 정답 정의와 비율 표, 특성/누수/정답 열 3구분 표, Step 2 출력에서 옮긴 숫자. 맨 아래 "분할 후 크기·양성 비율: 2차시에 추가" 한 줄.
- [ ] **Step 4:** `README.md` 의 "데이터 받기" 절을 "원본 CSV는 저장소에 포함됨(이용허락 제한 없음)"으로 바꾸고, "실행 방법" 절에 가상환경 준비(`pip install -r requirements.txt`)와 `python src/01_look.py`, `python tests/check_common.py` 를 적는다.
- [ ] **Step 5: 커밋 후 푸시** — `docs: 데이터 카드와 01_look.py 추가` → `git push`
