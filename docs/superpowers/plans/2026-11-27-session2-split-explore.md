# 2차시 (데이터 분할 · 탐색 그래프) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 원본을 Train/Valid/Test(60/20/20, 층화)로 나눠 저장하고, Train만으로 탐색 그래프 2개를 그린다.

**Architecture:** `src/common.py` 에 분할 함수 `split_data` 를 추가하고 `src/02_split.py` 가 호출해 CSV 3개를 쓴다. `src/03_explore.py` 는 `data/train.csv` 만 읽는다. 검사는 `tests/check_common.py` 에 추가.

**Tech Stack:** Python 3.12.12, pandas 3.0.2, scikit-learn 1.8.0, matplotlib 3.11.2 (가상환경 `/Users/iseogchan/projects/ai-modeling/.venv`)

**Spec:** `docs/superpowers/specs/2026-11-27-fire-casualty-design.md`

## Global Constraints

- 실행: `PY=/Users/iseogchan/projects/ai-modeling/.venv/bin/python`, 저장소 루트에서.
- 분할: `train_test_split` 두 번, `stratify=y`, `random_state=42`. 먼저 Test 20% 떼고, 남은 80%에서 Valid 25%(= 전체 20%).
- 저장: `data/train.csv`, `data/valid.csv`, `data/test.csv` (utf-8-sig, 원본 17열 + `y`·`시`·`요일`·`월`, 인덱스 미포함). `.gitignore` 로 무시됨.
- **`data/test.csv` 는 쓰기만 하고 이 계획의 어떤 코드도 읽지 않는다.**
- 탐색 그래프는 Train만 사용. 그림 글꼴 `AppleGothic`, `axes.unicode_minus=False`, 저장 위치 `figures/`.
- 실험 스크립트 실행 전 학생 예상이 `ai_log.md` 에 있어야 한다(CLAUDE.md).
- 주석·출력 한국어. 새 라이브러리 금지. 커밋 끝 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. 세 덩어리가 겹치지 않고 합치면 원본 37,614건 그대로 → `test_split_disjoint_and_complete`.
2. 세 덩어리 양성 비율이 0.046 근처(±0.002) → `test_split_stratified`.
3. 같은 시드로 두 번 나누면 똑같다(짝 재현) → `test_split_reproducible`.
4. 탐색 스크립트가 test.csv·valid.csv 를 읽지 않음 → Task 2 검증에서 `grep`.
5. 그래프 한글이 깨지지 않음 → 그림을 열어 눈으로 확인.

---

### Task 1: 분할 함수, 동점 검사 수정, `02_split.py`

**Files:**
- Modify: `src/common.py` (끝에 분할 절 추가), `tests/check_common.py`
- Create: `src/02_split.py`

**Interfaces:**
- Produces: `split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]` (train, valid, test; `df` 는 `prepare` 를 거친 것), 상수 `TRAIN_PATH`, `VALID_PATH`, `TEST_PATH` (`DATA_DIR / "train.csv"` 등)

- [ ] **Step 1: 검사 추가·수정** (`tests/check_common.py`, `__main__` 에도 호출 추가)

```python
def test_recall_at_k_ties_stable():   # 기존 것을 교체: 동점이면 앞쪽 행부터 고른다
    y = np.array([1, 0] * 50); s = np.zeros(100)
    assert recall_at_k(y, s) == 0.1    # 상위 10행 = 1이 5개, 전체 1은 50개

def test_split_disjoint_and_complete():
    tr, va, te = split_data(prepare(load_raw()))
    assert len(tr) + len(va) + len(te) == 37614
    assert not (set(tr.index) & set(va.index) | set(tr.index) & set(te.index) | set(va.index) & set(te.index))

def test_split_stratified():
    for part in split_data(prepare(load_raw())):
        assert abs(part["y"].mean() - 0.046) < 0.002

def test_split_reproducible():
    a = split_data(prepare(load_raw()))[0].index
    b = split_data(prepare(load_raw()))[0].index
    assert list(a) == list(b)
```

- [ ] **Step 2:** Run `$PY tests/check_common.py` → Expected: `ImportError: cannot import name 'split_data'` (새 동점 검사는 지금 코드로도 통과해야 함 — 0.1이 아니면 Recall 함수 문제)
- [ ] **Step 3:** `split_data` 와 경로 상수 구현.
- [ ] **Step 4:** Run `$PY tests/check_common.py` → Expected: `모든 검사 통과`
- [ ] **Step 5:** `src/02_split.py` — 3줄 안내 출력 → `split_data` → 세 CSV 저장 → 덩어리별 건수, 양성 건수, 양성 비율(소수 셋째 자리) 표 출력.
- [ ] **Step 6:** Run `$PY src/02_split.py` → Expected: Train 22,568 / Valid 7,523 / Test 7,523 (합 37,614), 비율 모두 `0.046`.
- [ ] **Step 7:** 커밋 `feat: 층화 분할(60/20/20)과 02_split.py 추가, 동점 검사 수정`

### Task 2: `03_explore.py` 탐색 그래프 2개, 데이터 카드·README 갱신

**Files:**
- Create: `src/03_explore.py`
- Modify: `data_card.md` ("분할 후" 절), `README.md` (실행 순서)

**Interfaces:** Consumes `TRAIN_PATH`, `FIG_DIR` (Task 1, 1차시)

- [ ] **Step 1:** `03_explore.py` — 3줄 안내 출력, `TRAIN_PATH` 만 읽음.
  - 그림 1 `figures/eda_place_rate.png`: 장소대분류별 인명피해율 가로 막대(높은 순), 막대 옆에 건수 표기, 전체 평균 세로 점선.
  - 그림 2 `figures/eda_hour_rate.png`: 시(0~23)별 인명피해율 선그래프 + 시간대별 건수 막대(보조 축), 전체 평균 가로 점선.
  - 각 그림의 숫자 표를 화면에도 출력(소수 셋째 자리).
- [ ] **Step 2: 검증** — Run `$PY src/03_explore.py && ls figures && grep -nE "test|valid" src/03_explore.py` → Expected: png 2개, grep 결과 없음. 그림 2장을 Read 로 열어 한글·축 확인.
- [ ] **Step 3:** `data_card.md` 분할 표(Step 6 숫자) 추가, `README.md` 실행 순서에 `02_split.py`, `03_explore.py` 추가.
- [ ] **Step 4:** 커밋 `feat: 탐색 그래프 2개(03_explore.py), 데이터 카드 분할 결과 추가` → 푸시
