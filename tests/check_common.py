"""src/common.py 검사. pytest 없이 실행: python tests/check_common.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from common import (CAT_FEATURES, LEAK_COLS, add_target, add_time_features, load_raw,
                    make_features, make_preprocessor, precision_at_k, prepare, recall_at_k,
                    split_data, ROOT, rule_to_scores, update_scoreboard)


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
    # 점수가 모두 같으면 순서와 상관없이 '동점 묶음에서 무작위로 뽑을 때의 평균'을 쓴다
    y = np.array([1, 0] * 50)
    s = np.zeros(100)
    assert recall_at_k(y, s) == 0.1  # 10개를 뽑으면 평균 5개가 1, 전체 1은 50개
    # 1이 앞에 몰려 있어도 결과가 같아야 한다(파일 순서에 흔들리지 않음)
    y2 = np.array([1] * 50 + [0] * 50)
    assert recall_at_k(y2, s) == 0.1


def test_recall_at_k_partial_tie():
    # 0.9 두 개는 확실히 뽑히고, 남은 1자리는 0.5 동점 4개(1이 2개) 중에서 → 평균 0.5개
    y = np.array([1, 0, 1, 1, 0, 0] + [0] * 24)
    s = np.array([0.9, 0.9, 0.5, 0.5, 0.5, 0.5] + [0.1] * 24)
    assert abs(recall_at_k(y, s, frac=0.10) - (1 + 0.5) / 3) < 1e-12


def test_split_disjoint_and_complete():
    # 세 덩어리가 겹치지 않고, 합치면 원본 그대로
    tr, va, te = split_data(prepare(load_raw()))
    assert len(tr) + len(va) + len(te) == 37614
    a, b, c = set(tr.index), set(va.index), set(te.index)
    assert not (a & b or a & c or b & c)


def test_split_stratified():
    # 층화했으므로 세 덩어리의 인명피해 비율이 전체(0.046)와 거의 같다
    for part in split_data(prepare(load_raw())):
        assert abs(part["y"].mean() - 0.046) < 0.002


def test_split_reproducible():
    # 같은 random_state면 두 번 나눠도 똑같다(짝 재현)
    a = split_data(prepare(load_raw()))[0].index
    b = split_data(prepare(load_raw()))[0].index
    assert list(a) == list(b)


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


def test_rule_scores_fill_to_k():
    # 규칙에 걸린 게 K보다 많으면 걸린 것 중에서만 K개를 고른다
    hit = np.array([True] * 30 + [False] * 70)
    top = np.argsort(-rule_to_scores(hit), kind="stable")[:10]
    assert hit[top].all()
    # 모자라면 걸린 3개를 모두 넣고 나머지 7개는 무작위로 채운다
    hit2 = np.array([True] * 3 + [False] * 97)
    top2 = np.argsort(-rule_to_scores(hit2), kind="stable")[:10]
    assert hit2[top2].sum() == 3


def test_update_scoreboard_overwrites():
    # 같은 모델을 다시 돌리면 줄이 늘지 않고 덮어쓴다
    tmp = ROOT / "data" / "_tmp_board.csv"
    row = {"모델": "A", "train_recall@10": 0.1, "valid_recall@10": 0.2,
           "valid_precision@10": 0.3, "valid_pr_auc": 0.4, "비고": ""}
    update_scoreboard(row, tmp)
    board = update_scoreboard({**row, "valid_recall@10": 0.5}, tmp)
    tmp.unlink()
    assert len(board) == 1 and board.loc[0, "valid_recall@10"] == 0.5


if __name__ == "__main__":
    test_add_target()
    test_time_features()
    test_recall_at_k()
    test_recall_at_k_ties_stable()
    test_recall_at_k_partial_tie()
    test_no_leak_columns()
    test_unseen_category()
    test_split_disjoint_and_complete()
    test_split_stratified()
    test_split_reproducible()
    test_rule_scores_fill_to_k()
    test_update_scoreboard_overwrites()
    print("모든 검사 통과")
