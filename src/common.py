"""여러 스크립트가 같이 쓰는 것들: 경로, 열 목록, 특성 만들기, 점수 계산, 전처리."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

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
def _top_k(y_true, scores, frac: float):
    """점수가 높은 순서로 상위 k개의 정답을 돌려준다. 동점이면 원래 순서를 지켜서 매번 같은 결과가 나온다."""
    y_true = np.asarray(y_true)
    k = int(len(y_true) * frac)
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    return y_true[order[:k]], k


def recall_at_k(y_true, scores, frac: float = 0.10) -> float:
    """상위 frac(기본 10%) 안에 실제 인명피해 화재를 몇 %나 담았나."""
    top, _ = _top_k(y_true, scores, frac)
    return float(top.sum() / np.asarray(y_true).sum())


def precision_at_k(y_true, scores, frac: float = 0.10) -> float:
    """상위 frac(기본 10%)로 고른 화재 중 실제 인명피해 화재의 비율."""
    top, k = _top_k(y_true, scores, frac)
    return float(top.sum() / k)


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
