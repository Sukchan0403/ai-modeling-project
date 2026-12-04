"""여러 스크립트가 같이 쓰는 것들: 경로, 열 목록, 특성 만들기, 점수 계산, 전처리."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------- 경로
# 이 파일 위치를 기준으로 잡아서, 어느 폴더에서 실행해도 같은 파일을 찾는다
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "소방청_연간화재통계_20241231.csv"
FIG_DIR = ROOT / "figures"

# ---------------------------------------------------------------- 열 목록
TARGET = "y"  # 인명피해가 1명 이상이면 1

# 119 신고가 들어온 순간 알 수 있는 정보만 특성으로 쓴다 (모두 범주형)
CAT_FEATURES = ["시", "요일", "월", "시도", "화재유형", "장소대분류", "장소중분류", "장소소분류"]

# 특성으로 쓰면 안 되는 열: 정답 그 자체이거나, 화재 조사가 끝나야 알 수 있는 정보
LEAK_COLS = [
    "인명피해(명)소계", "사망", "부상", "재산피해소계",
    "발화열원대분류", "발화열원소분류", "발화요인대분류", "발화요인소분류",
    "최초착화물대분류", "최초착화물소분류",
]


# ---------------------------------------------------------------- 데이터 준비
def load_raw() -> pd.DataFrame:
    """원본 CSV 읽기. 한글 윈도우 인코딩(cp949)으로 저장돼 있다."""
    return pd.read_csv(RAW_PATH, encoding="cp949")


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """정답 열 y 추가: 다치거나 숨진 사람이 1명 이상이면 1, 아니면 0."""
    df = df.copy()
    df[TARGET] = (df["인명피해(명)소계"] >= 1).astype(int)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """일시에서 시(0~23), 요일(월=0 ~ 일=6), 월(1~12)을 뽑는다."""
    df = df.copy()
    t = pd.to_datetime(df["일시"])
    df["시"] = t.dt.hour
    df["요일"] = t.dt.dayofweek
    df["월"] = t.dt.month
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """정답 열과 시간 특성을 한 번에 붙인다."""
    return add_time_features(add_target(df))


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """모델에 넣을 특성 열만 골라낸다. 숫자(시·요일·월)도 범주로 다루려고 글자로 바꾼다."""
    return df[CAT_FEATURES].astype(str)


# ---------------------------------------------------------------- 점수 계산
def _hits_at_k(y_true, scores, frac: float):
    """상위 k개(k = 행 수 × frac)에 담긴 정답(1)의 개수를 돌려준다.
    점수가 같은 행이 k 경계에 걸리면(동점), 그중 몇 개를 고를지는 정할 근거가 없다.
    그래서 '동점 묶음에서 무작위로 고른다면 평균적으로 몇 개가 맞나'(기댓값)를 쓴다.
    → 파일 순서 같은 우연에 점수가 흔들리지 않고, 매번 같은 값이 나온다."""
    y_true = np.asarray(y_true, dtype=float)
    scores = np.asarray(scores, dtype=float)
    k = int(len(y_true) * frac)
    if k == 0:
        return 0.0, 0
    cut = np.sort(scores)[::-1][k - 1]          # k번째로 높은 점수 = 경계 점수
    above = scores > cut                         # 경계보다 확실히 높은 행은 다 뽑힌다
    tied = scores == cut                         # 경계 점수와 같은 동점 묶음
    need = k - above.sum()                       # 동점 묶음에서 더 뽑아야 하는 개수
    hits = y_true[above].sum() + need * y_true[tied].mean()
    return float(hits), k


def recall_at_k(y_true, scores, frac: float = 0.10) -> float:
    """상위 frac(기본 10%) 안에 실제 인명피해 화재를 몇 %나 담았나."""
    hits, _ = _hits_at_k(y_true, scores, frac)
    return float(hits / np.asarray(y_true).sum())


def precision_at_k(y_true, scores, frac: float = 0.10) -> float:
    """상위 frac(기본 10%)로 고른 화재 중 실제 인명피해 화재의 비율."""
    hits, k = _hits_at_k(y_true, scores, frac)
    return float(hits / k) if k else 0.0


# ---------------------------------------------------------------- 전처리
def make_preprocessor(min_frequency: int = 20) -> ColumnTransformer:
    """범주를 0/1 열로 바꾸는 전처리. Train에서 min_frequency번보다 적게 나온 범주와
    처음 보는 범주는 '기타' 칸 하나로 묶는다. fit은 반드시 Train으로만 한다."""
    encoder = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency)
    return ColumnTransformer([("범주", encoder, CAT_FEATURES)])


# ---------------------------------------------------------------- 분할
TRAIN_PATH = DATA_DIR / "train.csv"
VALID_PATH = DATA_DIR / "valid.csv"
TEST_PATH = DATA_DIR / "test.csv"  # 최종 판정(11_final_test.py)에서만 읽는다


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train 60% / Valid 20% / Test 20%로 나눈다. 인명피해 비율이 세 덩어리에 똑같이
    들어가도록 층화(stratify)하고, random_state=42로 고정한다. df는 prepare()를 거친 것."""
    # 1) 먼저 Test 20%를 떼어 놓는다
    rest, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=42)
    # 2) 남은 80% 중 25%를 Valid로 → 전체의 20%
    train, valid = train_test_split(rest, test_size=0.25, stratify=rest[TARGET], random_state=42)
    return train, valid, test


# ---------------------------------------------------------------- 순위표
SCOREBOARD_PATH = ROOT / "scoreboard.csv"
BOARD_COLS = ["모델", "train_recall@10", "valid_recall@10", "valid_precision@10", "valid_pr_auc", "비고"]


def human_rule(df: pd.DataFrame) -> np.ndarray:
    """학생 규칙: '주거면서 새벽 0~6시면 추가 출동' (6시대 포함)."""
    return ((df["장소대분류"] == "주거") & (df["시"].between(0, 6))).to_numpy()


def rule_to_scores(hit: np.ndarray, seed: int = 42) -> np.ndarray:
    """사람 규칙(걸림/안 걸림)을 점수로 바꾼다. 걸린 화재는 1점 + 작은 무작위 값,
    안 걸린 화재는 작은 무작위 값만 준다. 그래서 recall_at_k 가 상위 k개를 고르면 걸린 화재가 먼저 뽑히고,
    걸린 게 k보다 많으면 그중 무작위로, 모자라면 나머지를 무작위로 채우게 된다."""
    rng = np.random.default_rng(seed)
    hit = np.asarray(hit, dtype=bool)
    return hit.astype(float) + rng.random(len(hit)) * 0.5


def score_row(name, y_train, s_train, y_valid, s_valid, note: str = "") -> dict:
    """순위표 한 줄 만들기. Train은 과적합을 보려고 Recall@10%만, Valid는 지표 3개."""
    return {
        "모델": name,
        # 소수 넷째 자리로 맞춰 두어야 화면 출력과 scoreboard.csv 숫자가 똑같다
        "train_recall@10": round(recall_at_k(y_train, s_train), 4),
        "valid_recall@10": round(recall_at_k(y_valid, s_valid), 4),
        "valid_precision@10": round(precision_at_k(y_valid, s_valid), 4),
        "valid_pr_auc": round(float(average_precision_score(y_valid, s_valid)), 4),
        "비고": note,
    }


def update_scoreboard(row: dict, path: Path = SCOREBOARD_PATH) -> pd.DataFrame:
    """scoreboard.csv에 한 줄 기록. 같은 모델 이름이 있으면 덮어쓰고, Valid Recall@10% 높은 순으로 저장."""
    board = pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame(columns=BOARD_COLS)
    board = board[board["모델"] != row["모델"]]
    board = pd.concat([board, pd.DataFrame([row])], ignore_index=True)[BOARD_COLS]
    board = board.sort_values("valid_recall@10", ascending=False, ignore_index=True)
    board = board.round(4)
    board.to_csv(path, index=False, encoding="utf-8-sig")
    return board


def load_train_valid():
    """Train·Valid 만 읽는다 (Test 는 절대 여기서 읽지 않는다)."""
    train = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
    valid = pd.read_csv(VALID_PATH, encoding="utf-8-sig")
    return train, valid


def dense_preprocessor(min_frequency: int = 20) -> ColumnTransformer:
    """HistGradientBoosting 은 빈칸이 많은(희소) 행렬을 못 받아서, 일반 행렬로 내보내는 전처리."""
    enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency, sparse_output=False)
    return ColumnTransformer([("범주", enc, CAT_FEATURES)])


# 3차시에 쓴 모델 4개의 설정. 이름 → (모델 만드는 함수, 비고)
MODEL_SPECS = {
    "로지스틱 회귀": (lambda: LogisticRegression(max_iter=1000), "max_iter=1000"),
    "결정트리": (lambda: DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42),
             "max_depth=6, min_samples_leaf=20"),
    "랜덤포레스트": (lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=42),
               "n_estimators=300, min_samples_leaf=5"),
    "부스팅(HistGB)": (lambda: HistGradientBoostingClassifier(random_state=42), "기본값"),
}


def make_model_pipeline(name: str) -> Pipeline:
    """'전처리 + 모델'을 한 Pipeline 으로 묶는다. fit 하면 전처리 기준도 Train 에서만 배운다."""
    pre = dense_preprocessor() if name == "부스팅(HistGB)" else make_preprocessor()
    return Pipeline([("전처리", pre), ("모델", MODEL_SPECS[name][0]())])
