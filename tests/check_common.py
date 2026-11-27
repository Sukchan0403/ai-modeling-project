"""src/common.py 검사. pytest 없이 실행: python tests/check_common.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from common import (CAT_FEATURES, LEAK_COLS, add_target, add_time_features, load_raw,
                    make_features, make_preprocessor, precision_at_k, prepare, recall_at_k)


def test_add_target():
    # 2명 이상 다친 화재도 정답 1이어야 한다
    df = pd.DataFrame({"인명피해(명)소계": [0, 1, 3]})
    assert add_target(df)["y"].tolist() == [0, 1, 1]


def test_time_features():
    df = pd.DataFrame({"일시": ["2024-01-01 00:04:00", "2024-12-31 23:54:00"]})
    out = add_time_features(df)
    assert out["시"].tolist() == [0, 23]
    assert out["요일"].tolist() == [0, 1]  # 2024-01-01 월요일, 2024-12-31 화요일
    assert out["월"].tolist() == [1, 12]


def test_recall_at_k():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    s = np.arange(10)[::-1].astype(float)  # 맨 앞 점수가 가장 높음
    assert recall_at_k(y, s, frac=0.1) == 0.5  # k=1, 정답 2개 중 1개
    assert precision_at_k(y, s, frac=0.2) == 0.5  # k=2, 2개 중 1개


def test_recall_at_k_ties_stable():
    # 점수가 모두 같아도 매번 같은 값이 나와야 한다(재현성)
    y = np.array([0, 1] * 50)
    s = np.zeros(100)
    assert recall_at_k(y, s) == recall_at_k(y, s)


def test_no_leak_columns():
    df = prepare(load_raw().head(200))
    X = make_features(df)
    assert list(X.columns) == CAT_FEATURES
    assert not set(X.columns) & set(LEAK_COLS + ["y", "일시", "시_군_구"])


def test_unseen_category():
    # Train에 없던 장소가 나와도 에러 없이 처리해야 한다
    df = prepare(load_raw().head(2000))
    pre = make_preprocessor().fit(make_features(df))
    new = make_features(df.head(1)).assign(장소소분류="처음보는장소")
    assert pre.transform(new).shape[0] == 1


if __name__ == "__main__":
    test_add_target()
    test_time_features()
    test_recall_at_k()
    test_recall_at_k_ties_stable()
    test_no_leak_columns()
    test_unseen_category()
    print("모든 검사 통과")
